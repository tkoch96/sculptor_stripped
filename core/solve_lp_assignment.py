"""LP objective implementations.

All objectives SCULPTOR optimizes against are implemented here as
`solve_lp_assignment_<name>(sas, routed_through_ingress, obj, **kwargs)`
functions. Named objectives are registered in `generic_lp_functions`
near the bottom of the file; `avg_latency` is the default handled by
`solve_generic_lp` when no registered function matches:

  - avg_latency        baseline; minimize traffic-weighted avg user latency
  - per_site_cost      avg_latency + alpha * sum(active site cost)
  - joint_priority     HPrio LP solved first (strict-priority semantics),
                       bulk traffic fills in around it

Each function returns a dict with at least:
  objective     final LP value (the soft-bounded benefit scalar)
  solved        solver status (2 = optimal) or False
  paths_by_ug   {ug_index: [(poppi, vol_pct), ...]} -- how each UG routes
  lats_by_ug    np.ndarray of per-UG latencies (NO_ROUTE_LATENCY marks
                users with no feasible path)

`solve_generic_lp_with_failure_catch` is the public wrapper that all
callers use. It dispatches via `generic_lp_functions[obj]` and catches
solver exceptions to return a no-route sentinel rather than crashing the
training loop on transient infeasibility.

`solve_generic_lp_persistent` (in path_distribution_computer.py) is the
hot-path version used by the gradient probes -- it reuses a persistent
LP model rather than rebuilding from scratch for each call.

Adding a new objective: see README.md "Adding new things" -> "A new
objective function".
"""
import os as _os
import numpy as np,  scipy, time, math
from helpers.helpers import *
from scipy.sparse import csr_matrix
import core.gpshim as gp  # gurobipy-subset facade; SCULPTOR_LP_BACKEND=highs(default)|gurobi
gp.setParam("OutputFlag", 0)

def _apply_capacity_headroom(arr, sas=None):
	"""Multiply capacities by (1 - SCULPTOR_CAPACITY_HEADROOM env var, default 0).
	Used to leave headroom in LP capacity constraints so that a single popp
	failure can be absorbed without re-running the LP. When set >0 this replaces
	the SGD-based resilience benefit gradient entirely (both the gradient and
	the value short-circuit automatically; see sparse_advertisements_v3.py).

	Only applies when sas._in_training is True (set/cleared in
	Sparse_Advertisement_Solver.solve around the gradient loop) -- otherwise the
	eval phase would solve every solution's LP under reduced caps, shifting the
	"optimal" reference for ALL solutions (sparse, painter, anyopt, ...).
	"""
	if not getattr(sas, '_in_training', False):
		return arr
	h = float(os.environ.get('SCULPTOR_CAPACITY_HEADROOM', '0'))
	return arr * (1.0 - h)

def NO_PATH_INGRESS(sas):
	return sas.n_popps

def get_paths_by_ug(sas, routed_through_ingress, want_paths_by_ug=True):
	# want_paths_by_ug=False (the persistent-LP hot loop, which discards
	# the dict) takes a BATCHED path: flat name->index gather, np.unique
	# dedupe, one global lexsort by (ug-name rank, latency) instead of
	# per-path list appends and a per-ug fromiter/argsort storm. Output
	# order matches the dict path except on exact-latency ties, where set
	# iteration order is unreproducible; ties resolve to ascending popp
	# index instead.
	if not want_paths_by_ug and getattr(sas, 'lat_matrix', None) is not None:
		return _get_paths_by_ug_batched(sas, routed_through_ingress)
	sas._paths_arrays = None
	return _get_paths_by_ug_dict(sas, routed_through_ingress)


def _get_paths_by_ug_batched(sas, routed_through_ingress):
	n_popp = sas.n_popps
	# array pass-through: the sampler stashes the (ug_idx, popp_idx)
	# arrays each realization dict was BUILT from; an identity match
	# skips the name->index reconversion (the dominant cost otherwise)
	u_all = p_all = None
	for entry in getattr(sas, '_rti_flat', ()) or ():
		if entry[0] is routed_through_ingress:
			_, u_all, p_all = entry
			break
	if u_all is None:
		from operator import itemgetter
		popp_to_ind = sas.popp_to_ind
		ug_to_ind = sas.whole_deployment_ug_to_ind
		ugs_flat, popps_flat = [], []
		for prefixi in sorted(routed_through_ingress):
			d = routed_through_ingress[prefixi]
			ugs_flat.extend(d.keys())
			popps_flat.extend(d.values())
		n = len(ugs_flat)
		if n:
			u_all = np.asarray(itemgetter(*ugs_flat)(ug_to_ind)
							   if n > 1 else [ug_to_ind[ugs_flat[0]]],
							   dtype=np.int64)
			try:
				p_all = np.asarray(itemgetter(*popps_flat)(popp_to_ind)
								   if n > 1 else [popp_to_ind[popps_flat[0]]],
								   dtype=np.int64)
			except (KeyError, TypeError):   # None ingress present (rare)
				p_all = np.fromiter(
					(-1 if p is None else popp_to_ind[p]
					 for p in popps_flat), dtype=np.int64, count=n)
		else:
			u_all = p_all = np.zeros(0, dtype=np.int64)
	if u_all.shape[0]:
		valid = p_all >= 0
		key = u_all[valid] * (n_popp + 1) + p_all[valid]
		uniq = np.unique(key)              # sorted (u, p), deduped
		uu = uniq // (n_popp + 1)
		pp = uniq % (n_popp + 1)
	else:
		uu = pp = np.zeros(0, dtype=np.int64)
	# rank of each ug INDEX under sorted-by-name order: the dict path
	# sorts available_paths by the ug TUPLE, not the index
	rank = getattr(sas, '_ug_name_rank', None)
	if rank is None:
		_order = sorted(range(len(sas.whole_deployment_ugs)),
						key=lambda i: sas.whole_deployment_ugs[i])
		rank = np.empty(len(_order), dtype=np.int64)
		rank[_order] = np.arange(len(_order))
		sas._ug_name_rank = rank
	if uu.shape[0]:
		lat = sas.lat_matrix[pp, uu]
		order = np.lexsort((lat, rank[uu]))   # stable; ties -> pp asc
		uu, pp = uu[order], pp[order]
	ugs_list = sas.whole_deployment_ugs
	if uu.shape[0]:
		from operator import itemgetter
		_names = itemgetter(*uu.tolist())(ugs_list) if uu.shape[0] > 1 \
			else [ugs_list[int(uu[0])]]
		available_paths = list(zip(_names, pp.tolist()))
	else:
		available_paths = []
	# no-path tail, in whole_deployment_ugs order (matches the dict path)
	present = np.zeros(len(ugs_list), dtype=bool)
	present[uu] = True
	no_path_inds = np.where(~present)[0]
	_npi = NO_PATH_INGRESS(sas)
	for i in no_path_inds:
		if not sas.simulated:
			print("UG {} has no path, clients: {}".format(
				ugs_list[i], sas.ug_to_ip.get(ugs_list[i])))
		available_paths.append((ugs_list[i], _npi))
	if no_path_inds.shape[0]:
		uu = np.concatenate([uu, no_path_inds])
		pp = np.concatenate([pp, np.full(no_path_inds.shape[0], _npi,
										 dtype=np.int64)])
	# stash for _path_obj_coeffs' vectorized pricing (same order)
	sas._paths_arrays = (uu, pp, len(available_paths))
	return available_paths, None


def _get_paths_by_ug_dict(sas, routed_through_ingress):
	## sas is Sparse_Advertisement_Solver (i.e., deployment) object
	## routed_through_ingress is one possible realization of routes. it is a dictionary maping prefixes -> user -> ingress
	## returns available paths which is a list of all (users, ingresses)
	## returns paths_by_ug which is a dictionary mapping ug -> [list of ingresses]

	### Returns structured paths for downstream use
	## availa
	paths_by_ug = {}
	# Iterate the rti dict's own items instead of scanning every UG per
	# prefix (n_prefixes x n_ugs dict .get()s to find entries the dict
	# already enumerates). Dict iteration order is insertion order, which
	# need not match whole_deployment_ugs order; per-UG path lists are
	# order-normalized by the ranking below, so the output is unaffected.
	popp_to_ind = sas.popp_to_ind
	for prefixi in sorted(routed_through_ingress):
		for ug, ingress in routed_through_ingress[prefixi].items():
			if ingress is None:
				continue
			poppi = popp_to_ind[ingress]
			try:
				paths_by_ug[ug].append(poppi)
			except KeyError:
				paths_by_ug[ug] = [poppi]
	ugs_with_no_path = get_difference(list(sas.whole_deployment_ugs), list(paths_by_ug))
	for ug in ugs_with_no_path:
		if not sas.simulated:
			print("UG {} has no path, clients: {}".format(ug, sas.ug_to_ip.get(ug)))
	### As an approximation, only consider the best N paths per UG. Otherwise computation is too expensive
	all_ug_lat_ingresses = {}
	N_KEEP = -1
	_lm = getattr(sas, 'lat_matrix', None)
	for ug in sorted(paths_by_ug):
		# paths_by_ug can contain a popp the UG has no perf entry for;
		# missing == NO_ROUTE by codebase convention. The dense lat_matrix
		# encodes exactly that and is faster than the dict chain; the dict
		# fallback keeps non-lat_matrix callers working.
		if _lm is not None:
			_u = sas.whole_deployment_ug_to_ind[ug]
			# one vectorized gather + argsort instead of a Python key
			# callback per element: numpy SCALAR indexing (_lm[el, _u])
			# costs ~300ns/lookup; the fancy-indexed column gather is one
			# C loop (stable order kept)
			_opts = np.fromiter(set(paths_by_ug[ug]), dtype=np.int64)
			sorted_options = _opts[np.argsort(_lm[_opts, _u],
											  kind='stable')].tolist()
		else:
			_perf = sas.whole_deployment_ug_perfs[ug]
			sorted_options = sorted(set(paths_by_ug[ug]),
									key=lambda el: _perf.get(
										sas.popps[el], NO_ROUTE_LATENCY))
		if N_KEEP >= 0:
			keep_options = sorted_options[0:N_KEEP]
		else:
			keep_options = sorted_options
		for poppi in keep_options:
			all_ug_lat_ingresses[ug,poppi] = None
	from operator import itemgetter
	available_paths = sorted(all_ug_lat_ingresses, key=itemgetter(0))

	for ug in ugs_with_no_path:
		available_paths.append((ug, NO_PATH_INGRESS(sas)))

	return available_paths, paths_by_ug

def _get_paths_by_ug(sas, adv, **kwargs):
	## First, get winning ingresses from available prefixes and the priority model
	## (i.e., assumes that we're doing actual routing)
	routed_through_ingress, _ = sas.calculate_ground_truth_ingress(adv, **kwargs)
	## subroutine to structure these outputs
	available_paths, paths_by_ug = get_paths_by_ug(sas, routed_through_ingress)
	return routed_through_ingress, available_paths, paths_by_ug

def get_obj_fn(model, minimizer_weight, opt_var, obj, n_paths, sas, using_mlu=False):
	# model -> LP model (gpshim)
	# minimizer weight -> usually latencies
	# obj -> specify which objective you want
	if obj == 'avg_latency' or obj == "per_site_cost":
		obj_fn = minimizer_weight @ opt_var
		obj_norm = np.sum(sas.whole_deployment_ug_vols)
		model.Params.MIPGap = .01 ## allow a little slack
	elif obj == 'squaring':
		if using_mlu:
			obj_fn = minimizer_weight[0] * opt_var[0] + minimizer_weight[1:] @ (opt_var[1:] * opt_var[1:])
		else:
			obj_fn = minimizer_weight @ (opt_var * opt_var)
		obj_norm = np.sum(sas.whole_deployment_ug_vols * sas.whole_deployment_ug_vols)
	elif obj == 'square_rooting':
		sqrtx = model.addMVar(n_paths, name='sqrtx', lb=0)
		if using_mlu:
			model.addConstr(sqrtx * sqrtx == opt_var[1:])
			obj_fn = minimizer_weight[0] * opt_var[0] + minimizer_weight[1:] @ sqrtx
		else:
			model.addConstr(sqrtx * sqrtx == opt_var)
			obj_fn = minimizer_weight @ sqrtx
		obj_norm = np.sum(np.sqrt(sas.whole_deployment_ug_vols))
		### We need to be lax in our convergence criteria or this just takes
		### way too long 
		model.Params.MIPGap = .05 
	else:
		raise ValueError("Objective {} not implemented in solve_lp_assignment".format(obj))
	return model, opt_var, obj_fn, obj_norm

def obj_round(v):
	"""SCULPTOR_OBJ_ROUND=<d>: quantize objective scalars to d decimals.
	Purpose: bound solver jitter -- LP solutions among degenerate optima
	differ between engines by <1e-9 in objective but perturb
	solution-derived scalars; rounding every objective the algorithm
	consumes bounds that channel below the quantum so tie-break jitter
	cannot flip decisions. Unset = off."""
	d = os.environ.get('SCULPTOR_OBJ_ROUND')
	if d is None or v is None:
		return v
	try:
		return round(float(v), int(d))
	except (TypeError, ValueError):
		return v


def _ug_max_lat_arr(sas):
	"""Per-user max REAL path latency, aligned with whole_deployment_ugs.
	The base of the user-specific penalty prices:
	no-route = NO_ROUTE_PENALTY_MULT * max_lat(user), congested =
	CONGESTED_PENALTY_MULT * max_lat(user). Marker entries excluded; a
	user with no real path at all falls back to MAX_LATENCY. Cached per
	perfs object identity (perfs are replaced, not mutated, on
	deployment updates)."""
	perfs = getattr(sas, 'whole_deployment_ug_perfs', None)
	key = id(perfs)
	c = getattr(sas, '_ugmaxlat_cache', None)
	if c is not None and c[0] == key:
		return c[1]
	arr = np.array([
		max((l for l in (perfs.get(ug, {}) if perfs else {}).values()
			 if l < NO_ROUTE_LATENCY), default=MAX_LATENCY)
		for ug in sas.whole_deployment_ugs], dtype=float)
	sas._ugmaxlat_cache = (key, arr)
	return arr


def _all_stranded_price(sas):
	"""Objective price for a fully-unroutable state: the vol-weighted mean
	of the per-user no-route prices. Bounded, deployment-scaled."""
	try:
		mx = _ug_max_lat_arr(sas)
		vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float)
		return float(NO_ROUTE_PENALTY_MULT * np.sum(mx * vols)
					 / max(np.sum(vols), 1e-9))
	except Exception:
		return NO_ROUTE_PENALTY_MS


def _soft_bounded_objective(sas, lats_by_ug_arr, fraction_congested_volume,
		legacy_objective):
	"""Congestion-aware SOFT BOUNDED scalar (see also
	path_distribution_computer): -(avg routed latency + bounded penalty *
	frac(congested+noroute)). ONE helper for every objective return site,
	so every path prices congestion identically.

	BAD volume is derived FROM lats_by_ug_arr, not from the caller's
	congestion accounting: the sentinel marks BOTH congested and NO-ROUTE
	volume, and fraction_congested_volume misses the no-route class --
	stranded volume would otherwise leak sentinel-scale latency into the
	"routed" average. Per-UG bad weight =
	clip((lat-200)/(NO_ROUTE-200), 0, 1): exact 1 for pure-sentinel UGs,
	~0 for real latencies, proportional for blended-average UGs.
	fraction_congested_volume only splits the bad volume into its
	congested and no-route shares.
	SCULPTOR_CONGESTION_AWARE_OBJ=0 returns the raw model objective."""
	if _os.environ.get('SCULPTOR_CONGESTION_AWARE_OBJ', '1') == '0':
		return obj_round(legacy_objective)
	vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float)
	lats = np.asarray(lats_by_ug_arr, dtype=float).flatten()
	_tv = float(np.sum(vols))
	_S = float(np.sum(lats * vols))
	_bad_w = np.clip((lats - 200.0) / max(NO_ROUTE_LATENCY - 200.0, 1.0),
					 0.0, 1.0)
	_B = float(np.sum(_bad_w * vols))
	_R = max(0.0, _S - NO_ROUTE_LATENCY * _B)
	_routed_v = max(_tv - _B, 1e-9)
	# Two-tier bounded pricing: bad volume splits into a congested share
	# (the caller's accounting, capped by what the lats actually mark
	# bad) priced CONGESTED_PENALTY_MULT x the user's max latency, and a
	# no-route share priced NO_ROUTE_PENALTY_MULT x it -- high enough to
	# dominate real latencies, low enough that gradients stay on the
	# latency scale (the marker latency never enters scalars).
	_fb = _B / _tv
	_fc = min(max(float(fraction_congested_volume or 0.0), 0.0), _fb)
	_fnr = _fb - _fc
	# per-user pricing: the bad volume's vol-weighted mean max-latency is
	# the price base; the no-route share pays NO_ROUTE_PENALTY_MULT x it,
	# the congested share CONGESTED_PENALTY_MULT x it.
	_mx = _ug_max_lat_arr(sas)
	_mean_mx_bad = (float(np.sum(_bad_w * vols * _mx)) / _B) if _B > 0 \
		else 0.0
	return obj_round(-1 * (_R / _routed_v
						   + _mean_mx_bad * (NO_ROUTE_PENALTY_MULT * _fnr
											 + CONGESTED_PENALTY_MULT * _fc)
						   / max(_fb, 1e-12) * _fb))


def _is_avg_latency_obj(obj):
	# True when the LP is solving plain avg_latency -- the ONLY case where
	# the soft-bounded latency scalar may REPLACE the model objective.
	# Hard objectives (frac_beyond, MLU, priority, ...) keep their own
	# model.objVal: overriding them with a latency scalar destroys their
	# semantics.
	name = getattr(obj, 'obj', obj)
	return name == 'avg_latency'


def _joint_unsolved_ret(sas):
	"""Unsolved joint LP: full sentinel-shaped dict. A bare
	{'solved': False, 'objective': None} would crash every consumer that
	reads paths_by_ug/lats_by_ug, and objective=None poisons histograms.
	Mirrors the persistent path's no-route sentinel."""
	n_ug = sas.whole_deployment_n_ug
	# objective is the bounded PRICE (not the marker): an all-stranded
	# state costs NO_ROUTE_PENALTY_MS, so gradient consumers see a deep
	# but finite-scale value with slope back to feasibility. lats keep
	# the NO_ROUTE_LATENCY marker for downstream infeasibility DETECTION.
	return {'solved': False,
			'objective': _all_stranded_price(sas),
			'raw_solution': {},
			'paths_by_ug': {},
			'bulk_paths_by_ug': {},
			'lats_by_ug': np.full(n_ug, NO_ROUTE_LATENCY, dtype=float),
			'available_paths': [],
			'vols_by_poppi': {},
			'fraction_congested_volume': 1.0,
			'fraction_congested_volume_with_bulk': 1.0}


def solve_joint_latency_bulk_download(sas, routed_through_ingress, obj, **kwargs):
	## minimizes average latency for low latency traffic and (sorta) amount of congested low latency traffic


	# no_persistent: this function consumes avg_latency_ret['raw_solution'],
	# a path-aligned array only the NON-persistent LP returns; the worker's
	# persistent ret has a different shape.
	avg_latency_ret = solve_generic_lp_with_failure_catch(sas, routed_through_ingress, 'avg_latency', no_persistent=True)
	if not avg_latency_ret['solved']:
		print("Didn't even solve low latency allocation ... ")
		# return unsolved so callers can handle it (never exit the process
		# here: that dies silently with rc=0)
		return _joint_unsolved_ret(sas)


	available_paths, paths_by_ug = get_paths_by_ug(sas, routed_through_ingress)
	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 ### number of popps + 1 representing a "no route" ingress

	available_latencies = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			available_latencies[i] = NO_ROUTE_LATENCY
		else:
			available_latencies[i] = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
	
	### Set up capacity constraint matrix
	n_entries_cap_constraint = n_paths
	cap_constraint_data = np.ones((n_entries_cap_constraint))
	cap_constraint_row = np.zeros((n_entries_cap_constraint))
	cap_constraint_col = np.zeros((n_entries_cap_constraint))

	### Set up volume conservation matrix
	n_entries_vol_conservation = n_paths
	vol_conservation_data = np.ones((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	## caps is usualy link capaciites, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])])


	for pli in range(n_paths):
		poppi = available_paths[pli][1]
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		
		cap_constraint_row[pli] = poppi
		cap_constraint_col[pli] = pli

		vol_conservation_row[pli] = ugi
		vol_conservation_col[pli] = pli

	cap_constraint_A = csr_matrix((cap_constraint_data, (cap_constraint_row, cap_constraint_col)), shape=(n_popps, n_paths))
	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_paths))

	### Solve for volume on each popp,user
	ts = time.time()

	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	# When every UG places bulk (e.g. log-compressed volumes) the solver
	# can need well over 15 s here (status 9 = limit hit). Default 180 s;
	# SCULPTOR_JOINT_LP_TIME_LIMIT overrides. gpshim keeps the solver's
	# feasible point at a limit instead of failing.
	model.Params.TimeLimit = float(_os.environ.get('SCULPTOR_JOINT_LP_TIME_LIMIT', '180'))
	model.Params.Threads = N_WORKERS_GENERIC
		
	#### Low latency 
	x = avg_latency_ret['raw_solution']
	if len(x) > n_paths: ## cut off the MLU index
		x = x[1:]


	#### Bulk traffic + per-UG stranded-bulk slack, as ONE stacked var
	# z = [b (n_paths) | slack (n_ug)] -- gpshim's matrix exprs only add
	# constants, so the slack rides in block matrices instead of a
	# second MVar.
	#
	# STRANDED-BULK SLACK: stage-1 prices congestion softly and may
	# legally pack x beyond stage-2's wall; a hard equality would then
	# make the WHOLE LP infeasible (status 3) for ordinary advertisements.
	# Bulk a user can't place rides slack priced at DOM x the user's own
	# no-route rate -- a last resort only; the LP stays feasible and the
	# objective continuous in the advertisement.
	n_ug = sas.whole_deployment_n_ug
	z = model.addMVar(n_paths + n_ug, name='bulk_and_stranded', lb=0)
	significances = cap_constraint_A @ x

	bulk_conservation_b = sas.whole_deployment_ug_bulk_vols
	from scipy.sparse import hstack as _sp_hstack, identity as _sp_eye
	_cons_A = _sp_hstack([volume_conservation_A,
						  _sp_eye(n_ug, format='csr')], format='csr')
	model.addConstr(_cons_A @ z == bulk_conservation_b)
	## another constraint could be like bulk oversubscription is at most N X normal capacity, where N can be 10 or something
	## bulk_cap_limit: bulk may oversubscribe a link by at most this factor
	## of its capacity. Default 100.0 (effectively unconstrained); override
	## via kwargs['bulk_cap_limit'] from the objective spec.
	bulk_cap_limit = kwargs.get('bulk_cap_limit', 100.0)
	# RESIDUAL wall: bind only bulk's ADDITION. Charging x against the
	# wall would turn stage-1's (allowed) congestion into a stage-2
	# infeasibility.
	_residual = np.maximum(bulk_cap_limit * caps - cap_constraint_A @ x, 0.0)
	_wall_A = _sp_hstack([cap_constraint_A,
						  csr_matrix((n_popps, n_ug))], format='csr')
	model.addConstr(_wall_A @ z <= _residual)

	# objective, linearized over z: (capA b) . sig + slack_cost . slack
	# (dropped constants don't move the argmin).
	# slack dominance: stranding must always lose to congested placement.
	_ugmax = _ug_max_lat_arr(sas)
	_slack_cost = (NO_ROUTE_PENALTY_MULT * _ugmax
				   * float(_os.environ.get('SCULPTOR_BULK_SLACK_DOM', '1e3')))
	_obj_coefs = np.concatenate([cap_constraint_A.T @ significances,
								 _slack_cost])
	obj_fn = _obj_coefs @ z

	model.setObjective(obj_fn)
	model.optimize()

	##### !!!!!!!!!!!!!!!!!!
	## Distribution is the AMOUNT OF VOLUME (NOT PERCENT) placed on each path
	## a path is specified by a <user, popp>
	##### !!!!!!!!!!!!!!!!!!

	if model.status != 2: ## 2 is optimal
		print("Didnt solve (joint bulk LP status {}; {} paths, {} ugs, bulk total {:.3g}, caps total {:.3g}, wall limit {})".format(
			model.status, n_paths, n_ug, float(np.sum(bulk_conservation_b)), float(np.sum(caps)), bulk_cap_limit), flush=True)
		# never exit the process here; return unsolved
		return _joint_unsolved_ret(sas)
	low_latency_path_distribution = x
	_zX = np.asarray(z.X).flatten()
	bulk_path_distribution = _zX[:n_paths]
	_stranded_bulk = _zX[n_paths:]


	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	for (ug,poppi),vol_amt in zip(available_paths, low_latency_path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue # no path
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	bulk_lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug)) ## assumes we're assigning bulk traffic && low latency traffic
	# stranded bulk keeps the marker in lats (detection), never a price
	bulk_lats_by_ug_arr[_stranded_bulk > 1e-9] = NO_ROUTE_LATENCY
	bulk_paths_by_ug = {}
	bulk_vols_by_poppi = {poppi:vols_by_poppi[poppi] for poppi in range(sas.n_popps)} ## start with the low-latency allocation
	for (ug,poppi),vol_amt in zip(available_paths, bulk_path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			bulk_lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue # no path
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_bulk_vol[ug]
			bulk_vols_by_poppi[poppi] += vol_amt
			try:
				bulk_paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				bulk_paths_by_ug[ugi] = [(poppi, vol_pct)]

	# Convert to poppi utilizations (without bulk traffic)
	vols_by_poppi = {poppi:round(v/float(caps[poppi]),2) for poppi,v in vols_by_poppi.items()}
	# Convert to poppi utilizations (with bulk traffic)
	bulk_vols_by_poppi = {poppi:round(v/float(caps[poppi]),2) for poppi,v in bulk_vols_by_poppi.items()}

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			popp = sas.popps[poppi]
			if vols_by_poppi.get(poppi, 0) > 1:
				these_lats.append((NO_ROUTE_LATENCY, vol))
				congested_volume += vol
			else:
				these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat

	bulk_lats_by_ug = {} ## latency-sensitive latency, except preload all the links with bulk traffic
	all_volume_with_bulk, congested_volume_with_bulk = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			popp = sas.popps[poppi]
			if bulk_vols_by_poppi.get(poppi,0) > 1:
				these_lats.append((NO_ROUTE_LATENCY, sas.whole_deployment_ug_vols[ugi] * vol))
				congested_volume_with_bulk += (sas.whole_deployment_ug_vols[ugi] * vol)
			else:				
				these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], sas.whole_deployment_ug_vols[ugi] * vol))
			cum_vol += (sas.whole_deployment_ug_vols[ugi] * vol)
			all_volume_with_bulk += (sas.whole_deployment_ug_vols[ugi] * vol)
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		bulk_lats_by_ug[ug] = avg_lat
	for ug,lat in bulk_lats_by_ug.items():
		bulk_lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat

	fraction_congested_volume = congested_volume / all_volume
	fraction_congested_volume_with_bulk = congested_volume_with_bulk / all_volume_with_bulk


	## Actual objective value incorporates both average latency and bulk traffic
	# multiply by -1: objectives are framed as benefits (higher is better)

	## we can return whatever nonsense we want to

	random_ug = sas.whole_deployment_ugs[0]
	# print("{} {} {} {} ".format(ug,sas.whole_deployment_ug_to_vol[random_ug],
	# 	fraction_congested_volume_with_bulk))


	if (_os.environ.get('SCULPTOR_CONGESTION_AWARE_OBJ', '1') != '0'
			and _is_avg_latency_obj(obj)):
		objective_val = _soft_bounded_objective(
			sas, lats_by_ug_arr, fraction_congested_volume,
			-1 * (np.dot(available_latencies,x) / np.sum(sas.whole_deployment_ug_vols) + ALPHA_BULK * congested_volume_with_bulk / np.sum(sas.whole_deployment_ug_vols)))
	elif ALPHA_BULK > 1:
		objective_val = -1 * (1.0 / ALPHA_BULK * np.dot(available_latencies,x) / np.sum(sas.whole_deployment_ug_vols) + congested_volume_with_bulk / np.sum(sas.whole_deployment_ug_vols))
	else:
		objective_val = -1 * (np.dot(available_latencies,x) / np.sum(sas.whole_deployment_ug_vols) + ALPHA_BULK * congested_volume_with_bulk / np.sum(sas.whole_deployment_ug_vols))

	return {
		"objective": objective_val,
		"solved": model.status,
		"raw_low_latency_solution": x,
		"raw_bulk_traffic_solution": bulk_path_distribution,
		"paths_by_ug": paths_by_ug,
		"lats_by_ug" : lats_by_ug_arr,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
		"bulk_paths_by_ug": bulk_paths_by_ug,
		"bulk_lats_by_ug" : bulk_lats_by_ug_arr,
		"bulk_vols_by_poppi": bulk_vols_by_poppi,
		"fraction_congested_volume_with_bulk": fraction_congested_volume_with_bulk,
	}

def solve_lp_assignment_with_site_cost_with_failure_catch(sas, routed_through_ingress, obj, site_cost_alpha=DEFAULT_SITE_COST, **kwargs):
	### Minimizes f(w) subject to capacity and volume constraints
	### w is the amount of volume to place on each path where a path is a <user, routed ingress>
	### Incorporates Site Cost into the minimization objective.

	verb = False
	# Try solving strictly first
	ret = solve_lp_assignment_with_site_cost(sas, routed_through_ingress, obj, site_cost_alpha=site_cost_alpha, **kwargs)
	if ret['solved']:
		if kwargs.get('smallverb') or verb:
			print("Solved Generic LP without MLU")
		return ret
	elif kwargs.get('smallverb') or verb:
		print("Failed to solve non-MLU problem")

	# --- Fallback: MLU Minimization ---
	
	ugs = sas.whole_deployment_ugs
	available_paths, paths_by_ug = get_paths_by_ug(sas, routed_through_ingress)

	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 

	## caps is usually link capacities, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])]).flatten()

	### upper bound A for enforcing utilization
	n_entries_util = n_popps + n_paths
	util_data = np.zeros((n_entries_util))
	util_row = np.zeros((n_entries_util))
	util_col = np.zeros((n_entries_util))

	for i in range(n_popps): ## set the entire first column to -1 (Variable Y)
		util_data[i] = -1 
		util_row[i] = i
		util_col[i] = 0

	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			util_data[n_popps+i] = 1 / 1000000.0 ## very high "capacity" for no path
		else:
			util_data[n_popps+i] = 1 / caps[poppi]
		util_row[n_popps+i] = poppi
		util_col[n_popps+i] = 1 + i

	A_util = csr_matrix((util_data, (util_row, util_col)), shape=(n_popps, 1+n_paths))
	b_ub = np.zeros((n_popps)).flatten()    

	### Set up volume conservation matrix
	n_entries_vol_conservation = 1+n_paths
	vol_conservation_data = np.zeros((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	for pli in range(n_paths):
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		vol_conservation_row[1+pli] = ugi
		vol_conservation_col[1+pli] = 1 + pli
		vol_conservation_data[1+pli] = 1

	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_entries_vol_conservation))
	conservation_b = sas.whole_deployment_ug_vols.flatten()

	## optimization variable is [Y,v]
	## Y is dummy upper bound variable, v is percent of volume UG places on path
	
	# --- COMBINED OBJECTIVE CALCULATION ---
	# Weight = Latency + (site_cost_alpha * Site_Cost)
	weighted_available_metrics = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			# No route: penalty latency, 0 site cost
			weighted_available_metrics[i] = NO_ROUTE_LATENCY
		else:
			lat = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
			pop, _ = sas.popps[poppi]
			site_cost = sas.site_costs[pop]
			weighted_available_metrics[i] = lat + (site_cost_alpha * site_cost)
			
	## ALPHA defined in constants ;; tradeoff between minimizing MLU and minimizing (latency + cost)
	dummy_minimizer = np.concatenate([np.array([1.0 / ALPHA]), weighted_available_metrics]).flatten()

	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.Threads = N_WORKERS_GENERIC
	model.Params.TimeLimit = 3.0 
	x = model.addMVar(1 + n_paths, name='volume_each_path', lb=0)

	# Pass using_mlu=True so get_obj_fn handles the Y variable correctly
	model, x, obj_fn, obj_norm = get_obj_fn(model, dummy_minimizer, x, obj, n_paths, sas, using_mlu=True)

	model.setObjective(obj_fn)
	model.addConstr(A_util @ x <= b_ub)
	model.addConstr(volume_conservation_A @ x == conservation_b)
	model.optimize()

	if model.status != 2:
		print("Infeasible problem, exiting")
		exit(0)
		return {'solved': False}

	## Distribution is the amount of volume (not percent) placed on each path
	distribution = x.X
	path_distribution = distribution[1:]

	## Compute paths by ug
	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	
	for (ug,poppi),vol_amt in zip(available_paths, path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue 
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	vols_by_poppi = {poppi:v/float(caps[poppi]) for poppi,v in vols_by_poppi.items()}
	inundated_popps = {poppi:None for poppi,v in vols_by_poppi.items() if v > 1}

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			try:
				inundated_popps[poppi]
				if kwargs.get('really_bad_fail',False):
					these_lats.append((NO_ROUTE_LATENCY*100, vol))
				else:
					these_lats.append((NO_ROUTE_LATENCY, vol))
				congested_volume += sas.whole_deployment_ug_vols[ugi] * vol
			except KeyError:
				popp = sas.popps[poppi]
				these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat


	fraction_congested_volume = congested_volume / all_volume

	# Congestion-aware objective. This MLU fallback must NOT report
	# -model.objVal/obj_norm, in which over-capacity volume is priced at
	# its REAL (small) latency -- while the lats_by_ug array the same call
	# returns charges NO_ROUTE_LATENCY for exactly that volume. Same LP,
	# two incompatible summaries, and the optimizer exploits the gap:
	# shedding users IMPROVES the scalar it optimizes. The scalar instead
	# comes from lats_by_ug_arr, which has the intended semantics: true
	# latency for uncongested volume, the no-route penalty
	# (NO_ROUTE_LATENCY, env-tunable via SCULPTOR_NO_ROUTE_LATENCY for
	# training) for congested volume -- so training and evaluation are
	# the same number by construction.
	# SCULPTOR_CONGESTION_AWARE_OBJ=0 returns the raw model scalar.
	# Soft-bounded scalar via the ONE helper (bad volume derived from
	# lats: congested AND no-route; see _soft_bounded_objective).
	_objective = _soft_bounded_objective(
		sas, lats_by_ug_arr, fraction_congested_volume,
		-1 * model.objVal / obj_norm)

	return {
		"objective": _objective,
		"legacy_objective": -1 * model.objVal / obj_norm,
		"raw_solution": x.X,
		"paths_by_ug": paths_by_ug,
		"lats_by_ug" : lats_by_ug_arr,
		"solved": model.status,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
	}

def solve_lp_assignment_with_site_cost(sas, routed_through_ingress, obj, site_cost_alpha=DEFAULT_SITE_COST, **kwargs):
	### Minimizes (alpha * site_cost + average latency) subject to not inundating a link,
	### but could fail if there's not enough aggregate capacity
	available_paths, paths_by_ug = get_paths_by_ug(sas, routed_through_ingress)
	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 

	# --- COMBINED OBJECTIVE CALCULATION ---
	# We construct 'available_metrics' to include both latency and site cost
	available_metrics = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			# NO_ROUTE_LATENCY + 0 cost
			available_metrics[i] = NO_ROUTE_LATENCY
		else:
			lat = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
			pop, _ = sas.popps[poppi]
			site_cost = sas.site_costs[pop]
			available_metrics[i] = lat + (site_cost_alpha * site_cost)
	
	### Set up capacity constraint matrix
	n_entries_cap_constraint = n_paths
	cap_constraint_data = np.ones((n_entries_cap_constraint))
	cap_constraint_row = np.zeros((n_entries_cap_constraint))
	cap_constraint_col = np.zeros((n_entries_cap_constraint))

	### Set up volume conservation matrix
	n_entries_vol_conservation = n_paths
	vol_conservation_data = np.ones((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	## caps is usually link capacities, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])])

	conservation_b = sas.whole_deployment_ug_vols

	for pli in range(n_paths):
		poppi = available_paths[pli][1]
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		
		cap_constraint_row[pli] = poppi
		cap_constraint_col[pli] = pli

		vol_conservation_row[pli] = ugi
		vol_conservation_col[pli] = pli

	cap_constraint_A = csr_matrix((cap_constraint_data, (cap_constraint_row, cap_constraint_col)), shape=(n_popps, n_paths))
	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_paths))

	### Solve for volume on each popp,user
	ts = time.time()

	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.TimeLimit = 15.0 
	model.Params.Threads = N_WORKERS_GENERIC
	
	x = model.addMVar(n_paths, name='volume_each_path', lb=0)
	
	# We pass the combined metrics (Latency + Cost) to get_obj_fn
	model, x, obj_fn, obj_norm = get_obj_fn(model, available_metrics, x, obj, n_paths, sas, using_mlu=False)

	model.addConstr(cap_constraint_A @ x <= caps)
	model.addConstr(volume_conservation_A @ x == conservation_b)
	model.setObjective(obj_fn)
	model.optimize()

	if model.status != 2: ## 2 is optimal
		return {'solved': False}
	path_distribution = x.X

	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	
	for (ug,poppi),vol_amt in zip(available_paths, path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue 
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	# Convert to poppi utilizations
	vols_by_poppi = {poppi:round(v/float(caps[poppi]),2) for poppi,v in vols_by_poppi.items()}

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			popp = sas.popps[poppi]
			these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat

	fraction_congested_volume = congested_volume / all_volume

	return {
		"objective": -1 * model.objVal / obj_norm,
		"raw_solution": x.X,
		"paths_by_ug": paths_by_ug,
		"lats_by_ug" : lats_by_ug_arr,
		"available_paths": available_paths,
		"solved": model.status,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
	}


generic_lp_functions = {
	'joint_latency_bulk_download': solve_joint_latency_bulk_download,
	# joint_priority IS the strict-priority LP above (HPrio latency LP
	# first, bulk fills around it).
	'joint_priority': solve_joint_latency_bulk_download,
	'per_site_cost': solve_lp_assignment_with_site_cost_with_failure_catch,
}

## Objectives that solve_generic_lp_persistent (in path_distribution_computer.py)
## knows how to handle. Routing these through the persistent LP model warm-
## starts the simplex basis across consecutive calls; this is the main reason
## the persistent model exists.
_PERSISTENT_GUROBI_OBJECTIVES = ('avg_latency', 'per_site_cost')


def solve_min_mlu(sas, routed_through_ingress):
	"""THE canonical 'MLU of an advertisement' (one implementation so
	bugs get fixed in one place): best-achievable peak link utilization
	given the advertisement's ingress options. LP: min Y s.t. every
	routable UG's volume splits across its per-prefix winner popps and
	every link load <= Y*cap. Monotone in the option sets, so
	one-per-peering is a hard floor (<= 1/scale by the
	anycast-provisioning argument: caps = anycast_load*scale makes the
	anycast split feasible under opp). Deliberately NOT built on
	get_paths_by_ug -- the min-Y fallback's path construction drops
	most paths; this reads routed_through_ingress ({prefix: {ug: popp}})
	directly. UGs with no ingress under any prefix are excluded here;
	callers charge them separately (bounded stranding penalty, never the
	sentinel latency).
	Returns (mlu, routable_vol_frac); mlu is None if nothing routes.
	Consumers: core/hard_objectives.py solve_lp_max_util."""
	from scipy.sparse import lil_matrix
	cand = {}
	for _pref, ug_to_popp in routed_through_ingress.items():
		for ug, popp in ug_to_popp.items():
			cand.setdefault(ug, set()).add(sas.popp_to_ind[popp])
	vols_arr = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
	vols = {u: float(v) for u, v in zip(sas.whole_deployment_ugs, vols_arr)}
	ugs = [u for u in sas.whole_deployment_ugs if cand.get(u)]
	total_v = float(vols_arr.sum())
	if not ugs or total_v <= 0:
		return None, 0.0
	routable_v = float(sum(vols[u] for u in ugs))
	caps = np.asarray(sas.link_capacities_arr, dtype=float).flatten()[:sas.n_popps]
	idx = [(u, p) for u in ugs for p in sorted(cand[u])]
	nx = len(idx)
	A_eq = lil_matrix((len(ugs), nx + 1))
	b_eq = np.array([vols[u] for u in ugs])
	urow = {u: r for r, u in enumerate(ugs)}
	A_ub = lil_matrix((sas.n_popps, nx + 1))
	for j, (u, p) in enumerate(idx):
		A_eq[urow[u], j] = 1.0
		A_ub[p, j] = 1.0
	for i in range(sas.n_popps):
		A_ub[i, nx] = -max(float(caps[i]), 1e-9)
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.TimeLimit = float(os.environ.get('SCULPTOR_MIN_MLU_TIMELIMIT', '15'))
	model.Params.Threads = N_WORKERS_GENERIC
	z = model.addMVar(nx + 1, lb=0)
	model.addConstr(A_eq.tocsr() @ z == b_eq)
	model.addConstr(A_ub.tocsr() @ z <= np.zeros(sas.n_popps))
	model.setObjective(z[nx].sum(), gp.GRB.MINIMIZE)
	model.optimize()
	if model.status != gp.GRB.OPTIMAL:
		raise RuntimeError('solve_min_mlu: gurobi status {}'.format(model.status))
	return float(z.X[nx]), routable_v / total_v


def solve_min_hinge_excess(sas, routed_through_ingress, best_lats_by_ug,
		x_ms=10.0, over_penalty=1000.0):
	"""Capability twin of solve_min_mlu for the frac-beyond objective
	(invariant: NOTHING may score better than one-per-peering). The
	frac-beyond of the LATENCY-optimal split is an assignment-derived
	metric a constrained advertisement can legitimately beat opp on
	(opp's richer options let the latency LP push more marginal users
	past the threshold). This LP optimizes the metric itself:
	min sum(vol * max(0, path_lat - (best_u + x_ms))) -- per-path hinge
	costs are CONSTANTS, so it is a plain LP -- with soft capacity
	(elastic overflow at a bounded over_penalty per unit volume, never
	the sentinel latency). Monotone in the option set => opp is an exact
	floor. Returns (excess_per_unit_vol, lats_by_ug_proxy, frac_beyond)
	where frac_beyond is the fraction of volume routed on beyond-
	threshold paths in the optimal split (display component)."""
	from scipy.sparse import lil_matrix
	cand = {}
	for _pref, ug_to_popp in routed_through_ingress.items():
		for ug, popp in ug_to_popp.items():
			cand.setdefault(ug, set()).add(sas.popp_to_ind[popp])
	vols_arr = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
	ug_list = list(sas.whole_deployment_ugs)
	vols = {u: float(v) for u, v in zip(ug_list, vols_arr)}
	best = {u: float(b) for u, b in zip(
		ug_list, np.asarray(best_lats_by_ug, dtype=float).flatten())}
	ugs = [u for u in ug_list if cand.get(u)]
	total_v = float(vols_arr.sum())
	if not ugs or total_v <= 0:
		return None, None, None
	caps = np.asarray(sas.link_capacities_arr, dtype=float).flatten()[:sas.n_popps]
	idx, cost = [], []
	for u in ugs:
		for p in sorted(cand[u]):
			idx.append((u, p))
			lat = float(sas.whole_deployment_ug_perfs[u][sas.popps[p]])
			cost.append(max(0.0, lat - (best[u] + float(x_ms))))
	nx = len(idx)
	# vars: x paths, then per-popp overflow o
	nv = nx + sas.n_popps
	A_eq = lil_matrix((len(ugs), nv))
	b_eq = np.array([vols[u] for u in ugs])
	urow = {u: r for r, u in enumerate(ugs)}
	A_ub = lil_matrix((sas.n_popps, nv))
	for j, (u, p) in enumerate(idx):
		A_eq[urow[u], j] = 1.0
		A_ub[p, j] = 1.0
	for i in range(sas.n_popps):
		A_ub[i, nx + i] = -1.0
	b_ub = np.maximum(caps, 1e-9)
	c = np.concatenate([np.asarray(cost), np.full(sas.n_popps,
												  float(over_penalty))])
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.TimeLimit = 15.0
	model.Params.Threads = N_WORKERS_GENERIC
	z = model.addMVar(nv, lb=0)
	model.addConstr(A_eq.tocsr() @ z == b_eq)
	model.addConstr(A_ub.tocsr() @ z <= b_ub)
	model.setObjective(c @ z, gp.GRB.MINIMIZE)
	model.optimize()
	if model.status != gp.GRB.OPTIMAL:
		raise RuntimeError('solve_min_hinge_excess: gurobi status {}'.format(
			model.status))
	x = z.X[:nx]
	# FULL objective per unit volume -- hinge PLUS the overflow penalty:
	# reporting only dot(cost, x) would drop the elastic-overflow term the
	# LP actually minimizes, so an advertisement that crams all volume
	# onto few overloaded links would show near-zero "excess" (hinge 0,
	# overflow hidden) and beat opp, which honestly spreads onto
	# worse-but-uncongested paths. Monotonicity (opp = exact floor) holds
	# for c@z, not for its hinge half.
	overflow = z.X[nx:]
	excess = (float(np.dot(np.asarray(cost), x))
			  + float(over_penalty) * float(np.sum(overflow))) / total_v
	beyond_v = float(np.sum([x[j] for j, cst in enumerate(cost) if cst > 0]))
	# UNROUTED volume is charged, not excused: UGs with no candidate route
	# under the adv are excluded from the LP while total_v stays in the
	# denominator, so without this a blackholing advertisement would score
	# BELOW one-per-peering (and training would learn to exploit the
	# hole). Charge each unrouted UG the sentinel-latency hinge -- the same
	# formula a sentinel-latency path would pay -- keeping opp an exact
	# floor.
	unrouted = [u for u in ug_list if not cand.get(u)]
	if unrouted:
		sentinel = float(os.environ.get(
			'SCULPTOR_HINGE_NOROUTE_MS', str(NO_ROUTE_LATENCY)))
		excess += float(sum(
			vols[u] * max(0.0, sentinel - (best[u] + float(x_ms)))
			for u in unrouted)) / total_v
		beyond_v += float(sum(vols[u] for u in unrouted))
	return excess, None, beyond_v / total_v


def _can_use_persistent_gurobi(sas):
	"""True iff `sas` is a worker with an initialized persistent LP model.

	When sas is the main-thread Optimal_Adv_Wrapper, it has neither the method
	nor `self.model` / `self.var_pool` -- so we have to build a fresh model.
	"""
	return (hasattr(sas, 'solve_generic_lp_persistent')
			and hasattr(sas, 'model')
			and hasattr(sas, 'var_pool'))


def _enforce_bounded_objective(ret, where, sas=None):
	"""Objective-contract enforcement, applied at the LP dispatch choke
	points so EVERY objective method inherits it:
	  (a) a no-route/unsolved state prices at NO_ROUTE_PENALTY_MS;
	  (b) nothing marker-scale (NO_ROUTE_LATENCY) ever leaves as an
	      objective SCALAR -- markers live only in lats arrays.
	Non-finite or absent objectives on unsolved returns become the bounded
	no-route price; marker-scale magnitudes are clamped to it LOUDLY (a
	clamp firing means some site still prices with the marker -- fix it)."""
	if not isinstance(ret, dict):
		return ret
	o = ret.get('objective')
	_price = _all_stranded_price(sas) if sas is not None else NO_ROUTE_PENALTY_MS
	if o is None or not np.isfinite(o):
		ret['objective'] = _price
		return ret
	if abs(o) >= 0.5 * NO_ROUTE_LATENCY:
		print('[objective-contract] CLAMP at {}: objective {} is marker-'
			  'scale; pricing as no-route ({}). A clamp here means some '
			  'return site still uses NO_ROUTE_LATENCY as a price.'.format(
				  where, o, _price), flush=True)
		ret['objective'] = _price if o > 0 else -_price
	return ret


def _solve_generic_lp_with_failure_catch_impl(sas, routed_through_ingress, obj, **kwargs):
	### Minmizes f(w) subject to capacity and volume constraints
	### w is the amount of volume to place on each path where a path is a <user, routed ingress>

	## Prefer the worker's persistent LP model for objectives it supports.
	## This is the path that warm-starts across calls and is dramatically
	## faster on the MC inner loop (same adv, varying routing realization).
	## Falls through to a fresh model if (a) sas isn't a worker, (b) the
	## persistent solve returns unsolved, or (c) it raises.
	# force_mlu=True (pure-MLU objective): skip the primary formulations
	# and go straight to the MLU-MINIMIZING fallback LP -- callers that
	# want the best achievable peak utilization (not the utilization of a
	# latency-optimal split, which pins at ~1.0).
	if (obj in _PERSISTENT_GUROBI_OBJECTIVES and _can_use_persistent_gurobi(sas)
		and not kwargs.get('no_persistent') and not kwargs.get('force_mlu')):
		try:
			ret = sas.solve_generic_lp_persistent(
				routed_through_ingress, obj, **kwargs)
			if ret.get('solved'):
				if kwargs.get('smallverb'):
					print("Solved {} via persistent Gurobi".format(obj))
				return ret
			# Unsolved -> fall through to the fresh-model MLU path below.
		except Exception as e:
			print("Persistent Gurobi solve raised ({}); "
				  "falling back to scipy".format(e))

	if not kwargs.get('force_mlu'):
		try:
			return generic_lp_functions[obj](sas, routed_through_ingress, obj, **kwargs)
		except KeyError:
			pass

	verb = False
	if not kwargs.get('force_mlu'):
		ret = solve_generic_lp(sas, routed_through_ingress, obj, **kwargs)
		if ret['solved']:
			if kwargs.get('smallverb') or verb:
				print("Solved Generic LP without MLU")
			return ret
	elif kwargs.get('smallverb') or verb:
		print("Failed to solve non-MLU problem")

	ugs = sas.whole_deployment_ugs
	available_paths, paths_by_ug = get_paths_by_ug(sas, routed_through_ingress)

	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 ### number of popps + 1 representing a "no route" ingress

	## caps is usualy link capaciites, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])]).flatten()

	### upper bound A for enforcing utilization
	n_entries_util = n_popps + n_paths
	util_data = np.zeros((n_entries_util))
	util_row = np.zeros((n_entries_util))
	util_col = np.zeros((n_entries_util))
	# ### Indicator for mapping paths to links
	#### (For max link usage, maybe useful in the future but maybe not)
	for i in range(n_popps): ## set the entire first column to -1
		util_data[i] = -1 
		util_row[i] = i
		util_col[i] = 0

	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			util_data[n_popps+i] = 1 / 1000000.0 ## very high "capacity" for no path
		else:
			util_data[n_popps+i] = 1 / caps[poppi]
		util_row[n_popps+i] = poppi
		util_col[n_popps+i] = 1 + i

		# # indicator that path i is for ingress poppi

	A_util = csr_matrix((util_data, (util_row, util_col)), shape=(n_popps, 1+n_paths))
	b_ub = np.zeros((n_popps)).flatten()	
	
	# A_volume_to_link = csr_matrix((vol_to_link_data, (vol_to_link_row, vol_to_link_col)), shape=(n_popps, n_paths))

	### Set up volume conservation matrix
	n_entries_vol_conservation = 1+n_paths
	vol_conservation_data = np.zeros((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	for pli in range(n_paths):
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		vol_conservation_row[1+pli] = ugi
		vol_conservation_col[1+pli] = 1 + pli
		vol_conservation_data[1+pli] = 1

	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_entries_vol_conservation))
	conservation_b = sas.whole_deployment_ug_vols.flatten()


	## optimization variable is [Y,v]
	## Y is dummy upper bound variable, v is percent of volume UG places on path
	## 1 -> upper bound on utilization, small numbers -> path distributions
	weighted_available_latencies = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			weighted_available_latencies[i] = NO_ROUTE_LATENCY
		else:
			weighted_available_latencies[i] = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
	## ALPHA defined in constants ;; tradeoff between minimizing MLU and minimizing latency
	dummy_minimizer = np.concatenate([np.array([1.0 / ALPHA]),weighted_available_latencies]).flatten()


	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.Threads = N_WORKERS_GENERIC
	model.Params.TimeLimit = 3.0 # seconds, should be approx. double what it takes for a LP
	x = model.addMVar(1 + n_paths, name='volume_each_path', lb=0)

	model, x, obj_fn, obj_norm = get_obj_fn(model, dummy_minimizer, x, obj, n_paths, sas, using_mlu=True)

	model.setObjective(obj_fn)
	model.addConstr(A_util @ x <= b_ub)
	model.addConstr(volume_conservation_A @ x == conservation_b)
	model.optimize()

	if model.status != 2:
		### infeasible problem, likely no route for some users
		print("Infeasible problem, exiting")
		exit(0)
		return {
			'solved': False,
		}

	## Distribution is the amount of volume (not percent) placed on each path
	## a path is specified by a <user, popp>
	distribution = x.X
	path_distribution = distribution[1:]

	## Compute paths by ug
	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	for (ug,poppi),vol_amt in zip(available_paths, path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue # no path
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	vols_by_poppi = {poppi:v/float(caps[poppi]) for poppi,v in vols_by_poppi.items()}
	inundated_popps = {poppi:None for poppi,v in vols_by_poppi.items() if v > 1}
	# print("Inundated popps {} ({}), \n vols by poppi: {}".format(inundated_popps, list([sas.popps[poppi] for poppi in inundated_popps]), vols_by_poppi))

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			try:
				inundated_popps[poppi]
				if kwargs.get('really_bad_fail',False):
					these_lats.append((NO_ROUTE_LATENCY*100, vol))
				else:
					these_lats.append((NO_ROUTE_LATENCY, vol))
				# if not sas.simulated:
				congested_volume += sas.whole_deployment_ug_vols[ugi] * vol
			except KeyError:
				popp = sas.popps[poppi]
				these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat


	fraction_congested_volume = congested_volume / all_volume

	# Congestion-aware objective. This MLU fallback must NOT report
	# -model.objVal/obj_norm, in which over-capacity volume is priced at
	# its REAL (small) latency -- while the lats_by_ug array the same call
	# returns charges NO_ROUTE_LATENCY for exactly that volume. Same LP,
	# two incompatible summaries, and the optimizer exploits the gap:
	# shedding users IMPROVES the scalar it optimizes. The scalar instead
	# comes from lats_by_ug_arr, which has the intended semantics: true
	# latency for uncongested volume, the no-route penalty
	# (NO_ROUTE_LATENCY, env-tunable via SCULPTOR_NO_ROUTE_LATENCY for
	# training) for congested volume -- so training and evaluation are
	# the same number by construction.
	# SCULPTOR_CONGESTION_AWARE_OBJ=0 returns the raw model scalar.
	# Soft-bounded scalar via the ONE helper (bad volume derived from
	# lats: congested AND no-route; see _soft_bounded_objective).
	_objective = _soft_bounded_objective(
		sas, lats_by_ug_arr, fraction_congested_volume,
		-1 * model.objVal / obj_norm)

	return {
		"objective": _objective,
		"legacy_objective": -1 * model.objVal / obj_norm,
		"raw_solution": x.X,
		"paths_by_ug": paths_by_ug,
		"lats_by_ug" : lats_by_ug_arr,
		"solved": model.status,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
		# "routed_through_ingress": routed_through_ingress,
	}


def solve_generic_lp_with_failure_catch(sas, routed_through_ingress, obj, **kwargs):
	"""Public dispatcher = impl + the bounded-objective contract. All
	worker/gradient objective evaluations flow through here (the persistent
	LP covers avg_latency/per_site_cost/max_util inline and enforces
	the same contract at its own return sites)."""
	return _enforce_bounded_objective(
		_solve_generic_lp_with_failure_catch_impl(
			sas, routed_through_ingress, obj, **kwargs),
		'failure_catch:{}'.format(getattr(obj, 'obj', obj)), sas=sas)

def solve_generic_lp(sas, routed_through_ingress, obj, **kwargs):
	### Minimizes average latency subject to not inundating a link,
	### but could fail if there's not enough aggregate capacity

	available_paths, paths_by_ug = get_paths_by_ug(sas, routed_through_ingress)
	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 ### number of popps + 1 representing a "no route" ingress

	available_latencies = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			available_latencies[i] = NO_ROUTE_LATENCY
		else:
			available_latencies[i] = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
	
	### Set up capacity constraint matrix
	n_entries_cap_constraint = n_paths
	cap_constraint_data = np.ones((n_entries_cap_constraint))
	cap_constraint_row = np.zeros((n_entries_cap_constraint))
	cap_constraint_col = np.zeros((n_entries_cap_constraint))

	### Set up volume conservation matrix
	n_entries_vol_conservation = n_paths
	vol_conservation_data = np.ones((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	## caps is usualy link capaciites, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])])

	conservation_b = sas.whole_deployment_ug_vols

	for pli in range(n_paths):
		poppi = available_paths[pli][1]
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		
		cap_constraint_row[pli] = poppi
		cap_constraint_col[pli] = pli

		vol_conservation_row[pli] = ugi
		vol_conservation_col[pli] = pli

	cap_constraint_A = csr_matrix((cap_constraint_data, (cap_constraint_row, cap_constraint_col)), shape=(n_popps, n_paths))
	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_paths))

	### Solve for volume on each popp,user
	ts = time.time()

	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.TimeLimit = 15.0 # seconds, should be approx. double what it takes for a LP
	model.Params.Threads = N_WORKERS_GENERIC
	
	x = model.addMVar(n_paths, name='volume_each_path', lb=0)
	model, x, obj_fn, obj_norm = get_obj_fn(model, available_latencies, x, obj, n_paths, sas, using_mlu=False)

	model.addConstr(cap_constraint_A @ x <= caps)
	model.addConstr(volume_conservation_A @ x == conservation_b)
	model.setObjective(obj_fn)
	model.optimize()


	##### !!!!!!!!!!!!!!!!!!
	## Distribution is the AMOUNT OF VOLUME (NOT PERCENT) placed on each path
	## a path is specified by a <user, popp>
	##### !!!!!!!!!!!!!!!!!!

	if model.status != 2: ## 2 is optimal
		return {'solved': False}
	path_distribution = x.X

	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	for (ug,poppi),vol_amt in zip(available_paths, path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue # no path
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	# Convert to poppi utilizations
	vols_by_poppi = {poppi:round(v/float(caps[poppi]),2) for poppi,v in vols_by_poppi.items()}

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			popp = sas.popps[poppi]
			these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat

	fraction_congested_volume = congested_volume / all_volume

	return {
		"objective": (_soft_bounded_objective(
			sas, lats_by_ug_arr, fraction_congested_volume,
			-1 * model.objVal / obj_norm)
			if _is_avg_latency_obj(obj) else -1 * model.objVal / obj_norm),
		"raw_solution": x.X,
		"paths_by_ug": paths_by_ug,
		"lats_by_ug" : lats_by_ug_arr,
		"available_paths": available_paths,
		"solved": model.status,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
	}


def solve_lp_with_failure_catch(sas, adv, **kwargs):
	### minimizes average latency, but if that fails it instead 
	### minimizes MLU
	verb = False
	ret_min_latency = solve_lp_assignment(sas, adv, **kwargs)
	if ret_min_latency['solved']:
		if kwargs.get('smallverb') or verb:
			print("Solved LP just minimizing latency")
		return ret_min_latency
	elif kwargs.get('smallverb') or verb:
		print("Failed to solve min latency problem.")

	if np.sum(adv.flatten()) == 0:
		print("No solution because no active advertisements")
		return {'solved': False}
	ugs = sas.whole_deployment_ugs

	## get vector of latency of all users to all (available) ingresses
	routed_through_ingress, available_paths, paths_by_ug = _get_paths_by_ug(sas, adv, **kwargs)
	# if not sas.simulated:

	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 ### number of popps + 1 representing a "no route" ingress

	## caps is usualy link capaciites, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])]).flatten()

	## optimization variable is [Y,v]
	## Y is dummy upper bound variable, v is percent of volume UG places on path
	## 1 -> upper bound on utilization, small numbers -> path distributions
	weighted_available_latencies = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			weighted_available_latencies[i] = NO_ROUTE_LATENCY
		else:
			weighted_available_latencies[i] = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
	## ALPHA defined in constants ;; tradeoff between minimizing MLU and minimizing latency
	dummy_minimizer = np.concatenate([np.array([1]), ALPHA * weighted_available_latencies]).flatten()

	### upper bound A for enforcing utilization
	n_entries_util = n_popps + n_paths
	util_data = np.zeros((n_entries_util))
	util_row = np.zeros((n_entries_util))
	util_col = np.zeros((n_entries_util))
	for i in range(n_popps): ## set the entire first column to -1
		util_data[i] = -1 
		util_row[i] = i
		util_col[i] = 0
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			util_data[n_popps+i] = 1 / 1000000.0 ## very high "capacity" for no path
		else:
			util_data[n_popps+i] = 1 / caps[poppi]
		util_row[n_popps+i] = poppi
		util_col[n_popps+i] = 1 + i
	A_util = csr_matrix((util_data, (util_row, util_col)), shape=(n_popps, 1+n_paths))
	b_ub = np.zeros((n_popps)).flatten()	


	### Set up volume conservation matrix
	n_entries_vol_conservation = 1+n_paths
	vol_conservation_data = np.zeros((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	for pli in range(n_paths):
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		vol_conservation_row[1+pli] = ugi
		vol_conservation_col[1+pli] = 1 + pli
		vol_conservation_data[1+pli] = 1

	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_entries_vol_conservation))
	conservation_b = sas.whole_deployment_ug_vols.flatten()

	# res = scipy.optimize.linprog(dummy_minimizer, 
	# 	method='highs-ds')

	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.Threads = 1
	x = model.addMVar(1 + n_paths, name='volume_each_path', lb=0)
	model.setObjective(x @ dummy_minimizer)
	model.addConstr(A_util @ x <= b_ub)
	model.addConstr(volume_conservation_A @ x == conservation_b)
	model.optimize()


	if model.status != 2:
		### infeasible problem, likely no route for some users
		print("Infeasible problem, exiting")
		exit(0)
		return {
			'solved': False,
		}

	## Distribution is the amount of volume (not percent) placed on each path
	## a path is specified by a <user, popp>
	distribution = x.X
	path_distribution = distribution[1:]

	## Compute paths by ug
	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	for (ug,poppi),vol_amt in zip(available_paths, path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue # no path
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	vols_by_poppi = {poppi:v/float(caps[poppi]) for poppi,v in vols_by_poppi.items()}
	inundated_popps = {poppi:None for poppi,v in vols_by_poppi.items() if v > 1}
	# print("Inundated popps {} ({}), \n vols by poppi: {}".format(inundated_popps, list([sas.popps[poppi] for poppi in inundated_popps]), vols_by_poppi))

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			try:
				inundated_popps[poppi]
				if kwargs.get('really_bad_fail',False):
					these_lats.append((NO_ROUTE_LATENCY*100, vol))
				else:
					these_lats.append((NO_ROUTE_LATENCY, vol))
				# if not sas.simulated:
				congested_volume += sas.whole_deployment_ug_vols[ugi] * vol
			except KeyError:
				popp = sas.popps[poppi]
				these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat


	fraction_congested_volume = congested_volume / all_volume

	obj_norm = np.sum(np.sqrt(sas.whole_deployment_ug_vols))

	return {
		"objective": _soft_bounded_objective(sas, lats_by_ug_arr, fraction_congested_volume, -1 * model.objVal / obj_norm),
		"raw_solution": x.X,
		"paths_by_ug": paths_by_ug,
		"available_paths": available_paths,
		"lats_by_ug" : lats_by_ug_arr,
		"solved": model.status,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
		# "routed_through_ingress": routed_through_ingress,
	}

def solve_lp_assignment(sas, adv, verb=False, **kwargs):
	### Minimizes average latency subject to not inundating a link,
	### but could fail if there's not enough aggregate capacity
	if np.sum(adv.flatten()) == 0:
		return {'solved': False}


	ugs = sas.whole_deployment_ugs

	routed_through_ingress, available_paths, paths_by_ug = _get_paths_by_ug(sas, adv, **kwargs)
	n_paths = len(available_paths)
	n_popps = sas.n_popps + 1 ### number of popps + 1 representing a "no route" ingress

	available_latencies = np.ones(n_paths)
	for i,(ug,poppi) in enumerate(available_paths):
		if poppi == NO_PATH_INGRESS(sas):
			available_latencies[i] = NO_ROUTE_LATENCY
		else:
			available_latencies[i] = sas.whole_deployment_ug_perfs[ug][sas.popps[poppi]]
	
	### Set up capacity constraint matrix
	n_entries_cap_constraint = n_paths
	cap_constraint_data = np.ones((n_entries_cap_constraint))
	cap_constraint_row = np.zeros((n_entries_cap_constraint))
	cap_constraint_col = np.zeros((n_entries_cap_constraint))

	### Set up volume conservation matrix
	n_entries_vol_conservation = n_paths
	vol_conservation_data = np.ones((n_entries_vol_conservation))
	vol_conservation_row = np.zeros((n_entries_vol_conservation))
	vol_conservation_col = np.zeros((n_entries_vol_conservation))

	## caps is usualy link capaciites, but then very "large" for users with no route
	caps = np.concatenate([_apply_capacity_headroom(sas.link_capacities_arr.flatten(), sas), np.array([100000])])

	conservation_b = sas.whole_deployment_ug_vols

	for pli in range(n_paths):
		poppi = available_paths[pli][1]
		ugi = sas.whole_deployment_ug_to_ind[available_paths[pli][0]]
		
		cap_constraint_row[pli] = poppi
		cap_constraint_col[pli] = pli

		vol_conservation_row[pli] = ugi
		vol_conservation_col[pli] = pli

	cap_constraint_A = csr_matrix((cap_constraint_data, (cap_constraint_row, cap_constraint_col)), shape=(n_popps, n_paths))
	volume_conservation_A = csr_matrix((vol_conservation_data, (vol_conservation_row, vol_conservation_col)), shape=(sas.whole_deployment_n_ug, n_paths))

	### Solve for volume on each popp,user
	ts = time.time()

	### LP solve
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.Threads = 1
	x = model.addMVar(n_paths, name='volume_each_path', lb=0)
	model.setObjective(x @ available_latencies)
	model.addConstr(cap_constraint_A @ x <= caps)
	model.addConstr(volume_conservation_A @ x == conservation_b)
	model.optimize()

	##### !!!!!!!!!!!!!!!!!!
	## Distribution is the AMOUNT OF VOLUME (NOT PERCENT) placed on each path
	## a path is specified by a <user, popp>
	##### !!!!!!!!!!!!!!!!!!

	if model.status != 2: ## 2 is optimal
		return {'solved': False}
	path_distribution = x.X

	lats_by_ug_arr = np.zeros((sas.whole_deployment_n_ug))
	paths_by_ug = {}
	vols_by_poppi = {poppi:0 for poppi in range(sas.n_popps)}
	for (ug,poppi),vol_amt in zip(available_paths, path_distribution):
		if poppi == NO_PATH_INGRESS(sas): 
			lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = NO_ROUTE_LATENCY
			continue # no path
		if vol_amt > 0:
			ugi = sas.whole_deployment_ug_to_ind[ug]
			vol_pct = vol_amt / sas.whole_deployment_ug_to_vol[ug]
			vols_by_poppi[poppi] += vol_amt
			try:
				paths_by_ug[ugi].append((poppi, vol_pct))
			except KeyError:
				paths_by_ug[ugi] = [(poppi, vol_pct)]

	# Convert to poppi utilizations
	vols_by_poppi = {poppi:round(v/float(caps[poppi]),2) for poppi,v in vols_by_poppi.items()}

	#### Inundated popps here happen due to numerical precision errors, not a big deal
	# 	print("Weird that this is happening. Inundated popps {} ({}), \n caps/vols by poppi: {} // {}".format(inundated_popps, list([sas.popps[poppi] for poppi in inundated_popps]),
	# 		list([caps[poppi] for poppi in inundated_popps]), vols_by_poppi))
	# 			continue # no path
	# 		if poppi not in inundated_popps: continue
	# 			try:
	# 			except KeyError:

	lats_by_ug = {}
	all_volume, congested_volume = 0, 0
	for ugi, pathvols in paths_by_ug.items():
		ug = sas.whole_deployment_ugs[ugi]
		these_lats = []
		cum_vol = 0
		for poppi,vol in pathvols:
			popp = sas.popps[poppi]
			these_lats.append((sas.whole_deployment_ug_perfs[ug][popp], vol))
			cum_vol += vol
			all_volume += sas.whole_deployment_ug_vols[ugi]
		avg_lat = np.sum([el[0] * el[1] for el in these_lats]) / cum_vol
		lats_by_ug[ug] = avg_lat
	for ug,lat in lats_by_ug.items():
		lats_by_ug_arr[sas.whole_deployment_ug_to_ind[ug]] = lat

	fraction_congested_volume = congested_volume / all_volume

	obj_norm = np.sum(sas.whole_deployment_ug_vols)

	return {
		"objective": _soft_bounded_objective(sas, lats_by_ug_arr, fraction_congested_volume, -1 * model.objVal / obj_norm),
		"raw_solution": x.X,
		"available_latencies": available_latencies,
		"available_paths": available_paths,
		"paths_by_ug": paths_by_ug,
		"lats_by_ug" : lats_by_ug_arr,
		"solved": model.status,
		"vols_by_poppi": vols_by_poppi,
		"fraction_congested_volume": fraction_congested_volume,
		# "routed_through_ingress": routed_through_ingress,
	}

# Optional extension objectives (core/hard_objectives.py):
# SCULPTOR_XOBJS=1 registers them into generic_lp_functions at import
# time -- in EVERY process importing this module (driver AND Ray
# workers), which the runtime register() alone cannot guarantee. Module
# tail so the circular import (hard_objectives.py imports from here)
# resolves against a fully-initialized namespace.
if _os.environ.get('SCULPTOR_XOBJS', '0') == '1':
	try:
		from core import hard_objectives as _xobjs
		_xobjs.register()
		print('[xobjs] extension objectives registered: {}'.format(
			sorted(_xobjs.REGISTERED_OBJECTIVES)))
	except Exception as _xe:
		print('[xobjs] registration FAILED: {}'.format(_xe))

