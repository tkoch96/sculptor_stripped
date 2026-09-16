"""Post-training evaluation phase implementations.

After `compare_different_solutions` produces per-strategy advertisement
matrices, the eval phases simulate each strategy under various scenarios
and record the result in the `metrics` dict that `evaluate_all_metrics`
serializes to disk.

Phases implemented here:
  - `assess_failure_resilience`     popp-failure and pop-failure latency,
                                     congestion, no-route fractions
  - flash-crowd assessment           per-traffic-multiplier latency
  - diurnal scenarios                latency under time-of-day load shifts
  - capacity-modification scenarios  modeling-assumption sweeps (mostly
                                     unused)

Result shape: each phase writes into
`metrics[phase_name][random_iter][solution_type]`. See the relevant
function for the per-phase nested dict shape.

The phases use `sas.solve_lp_with_failure_catch(adv, ...)` which is the
public LP-solving entry point on Sparse_Advertisement_Eval. That call
goes through `solve_lp_assignment.solve_generic_lp_with_failure_catch`.
"""
import tqdm, numpy as np, os, copy
from helpers.constants import *
gamma = 4
capacity = True
N_TO_SIM = 1
#### NOTE -- need to make sure lambduh decreases with the problem size
#### or else the latency gains won't be significant enough to get a signal through
lambduh = 0
global_soln_types = ['sparse', 'anyopt', 'painter', 'anycast', 'one_per_pop', 'one_per_peering']

def _run_tag_suffix():
	# SCULPTOR_RUN_TAG namespaces the metrics pickle so parallel A/B runs at
	# the same dpsize don't cross-contaminate (e.g. one run loading another
	# run's compare_rets and skipping its own training loop). Empty by default
	# so existing single-run workflows are unchanged.
	tag = os.environ.get('SCULPTOR_RUN_TAG', '')
	return '_' + tag if tag else ''

global_performance_metrics_fn =  lambda dps : os.path.join(CACHE_DIR, 'popp_failure_latency_comparison_{}{}.pkl'.format(dps, _run_tag_suffix()))

### Default metrics for performance evaluations
default_metrics = {
	# bisected critical intensities (per sim: {solution: value}). MUST be in
	# this schema: the loader in eval_all_solution_types deletes any pickle
	# key not listed here.
	'bisect_critical_flash': {i:{} for i in range(N_TO_SIM)},
	'bisect_critical_diurnal': {i:{} for i in range(N_TO_SIM)},
	'save_run_dir': {i:None for i in range(N_TO_SIM)},
	'compare_rets': {i:None for i in range(N_TO_SIM)},
	'adv': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'adv_representation': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'deployment': {i:None for i in range(N_TO_SIM)},
	'ug_to_vol': {i:None for i in range(N_TO_SIM)},
	'settings': {i:None for i in range(N_TO_SIM)},
	'pct_volume_within_latency': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_latency_optimal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_latency_before': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_latency_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_latency_penalty_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_congestion': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_congestion_penalty': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_latency_optimal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_latency_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_latency_penalty_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_latency_before': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_congestion': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_congestion_penalty': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},

	'popp_failures_high_cap_latency_optimal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_high_cap_latency_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_high_cap_latency_optimal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_high_cap_latency_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},


	'popp_failures_sticky_latency_optimal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_sticky_latency_before': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_sticky_latency_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'popp_failures_sticky_congestion': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_sticky_latency_optimal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_sticky_latency_optimal_specific': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_sticky_latency_before': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'pop_failures_sticky_congestion': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},

	'latencies': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'latencies_penalty': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'best_latencies': {i:None for i in range(N_TO_SIM)},
	'resilience_to_congestion': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'prefix_withdrawals': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'fraction_congested_volume': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
	'diurnal': {i:{k:[] for k in global_soln_types} for i in range(N_TO_SIM)},
}
# Per-objective suite keys (metrics[key][sim][strategy] = float), declared
# on each ObjectivePlugin (core/objective_registry.py). Listing them here
# keeps them across resumes -- the loader in eval_all_solution_types deletes
# any pickle key absent from this schema.
from core.objective_registry import default_metric_keys as _objective_metric_keys
for _k in _objective_metric_keys():
	default_metrics.setdefault(_k, {i: {} for i in range(N_TO_SIM)})

def check_calced_everything(metrics, random_iter, k_of_interest):
	havent_calced_everything = False
	soln_types = list(metrics['latencies'][random_iter])
	for solution in soln_types:
		if metrics[k_of_interest][random_iter][solution]  == \
			default_metrics[k_of_interest][0][solution]:
			havent_calced_everything = True
			break
	return havent_calced_everything


def precompute_one_per_peering_failure_lps(sas, which='popps', **kwargs):
	"""LP-solve every failure scenario under a one-per-peering advertisement.

	The result depends ONLY on (which, failed_popp_or_pop), not on the
	strategy being evaluated. So we compute these reference LPs once per
	failure-eval pass and share them across all 6 strategies, instead
	of recomputing inside every assess_failure_resilience call.

	This roughly halves the failure-eval LP work: without it every failure
	scenario is solved once more per strategy for the OPP reference, in
	addition to the strategy-specific LP. With this dedup, OPP-ref LPs run
	once and the per-strategy work is half.

	Returns dict {iteri: lp_result} where lp_result is the light_result
	form (just lats_by_ug + fraction_congested_volume + paths_by_ug;
	paths_by_ug is unused for OPP-refs but kept by the worker default).
	"""
	if which == 'popps':
		iterover = sas.popps
	else: # pops
		iterover = sas.pops
	dep = sas.output_deployment()
	call_args = []
	for iteri in iterover:
		one_per_peer_adv = np.eye(sas.n_popps)
		if which == 'popps':
			one_per_peer_adv[sas.popp_to_ind[iteri],:] = 0
		else:
			for popp in sas.popps:
				if popp[0] == iteri:
					one_per_peer_adv[sas.popp_to_ind[popp],:] = 0
		call_args.append((one_per_peer_adv, dep, False))
	# Use the same light_result + cache_res=False discipline as
	# assess_failure_resilience.
	lp_rets = sas.solve_lp_with_failure_catch_mp(
		call_args, cache_res=False, light_result=True, **kwargs)
	return {iteri: lp_rets[i] for i, iteri in enumerate(iterover)}


def _all_users_bucket_tuples(sas, ug_vols, ug_inds, old_lats, this_soln, best_lats, element, caps):
	"""Per-scenario aggregate of the ALL-USERS failure view as at most three
	synthetic (best-new, vol, ug, element, best, new) tuples, one per VOLUME
	bucket, so get_failure_metric_arr's volume-weighted stats over them are
	the scenario's exact all-users numbers:
	  good      : routed volume on links within capacity -- carries the latency
	              of the non-congested traffic (per-path latency, not the
	              per-ug NO_ROUTE blend the LP writes into lats_by_ug)
	  congested : routed volume on links the LP left over capacity (its own
	              rule: round(load / cap, 2) > 1 on headroom-applied caps)
	  noroute   : volume of users with NO path at all (absent from paths_by_ug)
	'congested' and 'noroute' are disjoint: congested traffic HAS a route on
	an overloaded link, no-route traffic has none. The ug field is
	('__all_users__', bucket) so get_failure_metric_arr can tell them apart
	(the legacy per-ug tuples mark both with the NO_ROUTE sentinel). The
	'best' (one-per-peering reference) latency of a bucket is the
	volume-weighted mean over its users, kept strictly below the sentinel so
	no bucket is dropped as 'reference congested' (the all-users view is
	unconditional). Returns [(tuple_optimal, tuple_before), ...]."""
	lats = np.asarray(this_soln['lats_by_ug'], dtype=float)
	paths_by_ug = this_soln.get('paths_by_ug') or {}
	bestp = np.asarray(best_lats, dtype=float)
	oldp = np.asarray(old_lats, dtype=float)
	ug_perfs = sas.whole_deployment_ug_perfs
	ugs_wd = sas.whole_deployment_ugs
	vols_wd = np.asarray(sas.whole_deployment_ug_vols, dtype=float)
	popps = sas.popps
	# link loads exactly as the LP computes vols_by_poppi (low-latency traffic)
	load = np.zeros(sas.n_popps)
	for ugi, pathvols in paths_by_ug.items():
		v = vols_wd[ugi]
		for poppi, pct in pathvols:
			load[poppi] += pct * v
	cong_link = np.round(load / np.asarray(caps, dtype=float)[:sas.n_popps], 2) > 1
	acc = {b: [0.0, 0.0, 0.0, 0.0] for b in ('good', 'congested', 'noroute')}  # vol, sum v*new, sum v*best, sum v*old
	for i in ug_inds:
		v = vols_wd[i]
		pv = paths_by_ug.get(i)
		if not pv:
			a = acc['noroute']
			a[0] += v; a[1] += v * NO_ROUTE_LATENCY; a[2] += v * bestp[i]; a[3] += v * oldp[i]
			continue
		ug = ugs_wd[i]
		perfs = ug_perfs[ug]
		for poppi, pct in pv:
			pvol = pct * v
			if pvol <= 0:
				continue
			if cong_link[poppi]:
				a = acc['congested']; lat = NO_ROUTE_LATENCY
			else:
				a = acc['good']; lat = float(perfs[popps[poppi]])
			a[0] += pvol; a[1] += pvol * lat; a[2] += pvol * bestp[i]; a[3] += pvol * oldp[i]
	out = []
	for name, (vol, s_new, s_best, s_old) in acc.items():
		if vol <= 0:
			continue
		n = NO_ROUTE_LATENCY if name != 'good' else s_new / vol
		b = min(s_best / vol, NO_ROUTE_LATENCY - 1.0)
		o = s_old / vol
		key = ('__all_users__', name)
		out.append(((b - n, vol, key, element, b, n), (o - n, vol, key, element, b, n)))
	return out

def assess_failure_resilience(sas, adv, which='popps', opp_ref_results=None, **kwargs):
	ret = {redirection_mode: {'congestion_delta': [], 'latency_delta_optimal': [], 'latency_delta_before': [], 'latency_delta_specific': []}
		for redirection_mode in ['sticky', 'mutable']}
	if which == 'popps':
		iterover = sas.popps
	else: # pops
		iterover = sas.pops
	call_args = []
	dep = sas.output_deployment()
	_, ug_catchments = sas.calculate_user_choice(adv)
	iteri_to_ugs = {}

	use_penalty = kwargs.get('penalty', False)

	# If the caller didn't precompute one-per-peering reference LPs (the
	# fast path used by the failure-eval phase loop), compute them inline
	# so this function remains correct for one-off callers. Strategy-loop
	# callers pass opp_ref_results=precompute_one_per_peering_failure_lps(...)
	# to amortize the work across all 6 strategies.
	have_precomputed_opp = opp_ref_results is not None
	if not have_precomputed_opp and not use_penalty:
		opp_ref_results = precompute_one_per_peering_failure_lps(
			sas, which=which, **{k: v for k, v in kwargs.items() if k != 'penalty'})

	for ugi in ug_catchments:
		ug = sas.ugs[ugi]
		for iteri,v in ug_catchments[ugi]:
			iteri = sas.popps[iteri]
			if which == 'popps':
				try:
					iteri_to_ugs[iteri].append((ug,v))
				except KeyError:
					iteri_to_ugs[iteri] = [(ug,v)]
			else:
				try:
					iteri_to_ugs[iteri[0]].append((ug,v))
				except KeyError:
					iteri_to_ugs[iteri[0]] = [(ug,v)]

	# Per-scenario strategy-specific call_args. With opp_ref_results, we
	# emit ONE call per scenario (the failed-strategy adv). The legacy
	# path (use_penalty + no precompute) emits two interleaved calls.
	for i,iteri in enumerate(iterover):
		adv_cpy = np.copy(adv)
		if which == 'popps':
			adv_cpy[sas.popp_to_ind[iteri],:] = 0
		else:
			these_popps = np.array([sas.popp_to_ind[popp] for popp in sas.popps if popp[0] == iteri])
			adv_cpy = np.copy(adv)
			adv_cpy[these_popps,:] = 0
		## latency experienced by these UGs compared to optimal
		if use_penalty:
			# Legacy two-call-per-scenario penalty path. Not used by the
			# failure-eval phase loop in eval_all_solution_types.py.
			opt_adv = np.eye(sas.n_popps)
			if which == 'popps':
				opt_adv[sas.popp_to_ind[iteri],:] = 0
			else:
				these_popps = np.array([sas.popp_to_ind[popp] for popp in sas.popps if popp[0] == iteri])
				opt_adv[these_popps,:] = 0
			call_args.append((adv_cpy, opt_adv, dep, False))
			one_per_peer_adv = np.eye(sas.n_popps)
			if which == 'popps':
				one_per_peer_adv[sas.popp_to_ind[iteri],:] = 0
			else:
				for popp in sas.popps:
					if popp[0] == iteri:
						one_per_peer_adv[sas.popp_to_ind[popp],:] = 0
			call_args.append((one_per_peer_adv, dep, False))
		else:
			# Fast path: only failed-strategy adv per scenario. The OPP-ref
			# result comes from opp_ref_results (precomputed once, shared
			# across all strategies in the phase loop).
			call_args.append((adv_cpy, dep, False))

	base_soln = sas.solve_lp_with_failure_catch(adv)
	base_user_latencies = base_soln['lats_by_ug']

	# See assess_failure_resilience header / clear_lp_caches docstring for
	# why cache_res=False and light_result=True here.
	lp_rets = sas.solve_lp_with_failure_catch_mp(call_args, cache_res=False, light_result=True, **kwargs)

	ug_inds = np.array([sas.whole_deployment_ug_to_ind[ug] for ug in sas.ugs], dtype=int)
	ug_vols = np.array([sas.ug_to_vol[ug] for ug in sas.ugs], dtype=float)
	from core.solve_lp_assignment import _apply_capacity_headroom
	_caps_headroom = _apply_capacity_headroom(np.asarray(sas.link_capacities_arr, dtype=float).flatten(), sas)

	for i,iteri in enumerate(iterover):

		## latency experienced by these UGs compared to optimal
		if use_penalty:
			this_soln = lp_rets[i*2]
			best_soln = lp_rets[i*2+1]
		else:
			this_soln = lp_rets[i]
			best_soln = opp_ref_results[iteri]
		user_latencies = this_soln['lats_by_ug']
		## best user latencies is not necessarily just lowest latency
		## need to factor in capacity
		best_user_latencies = best_soln['lats_by_ug']

		ret['mutable']['congestion_delta'].append(this_soln['fraction_congested_volume'] - best_soln['fraction_congested_volume'])
		ret['sticky']['congestion_delta'].append(this_soln['fraction_congested_volume'] - best_soln['fraction_congested_volume']) # tmp

		these_ugs = {ug: fracv for ug,fracv in iteri_to_ugs.get(iteri,[])}
		for ug in sas.ugs:
			#### Mutable decisions
			old_perf = base_user_latencies[sas.ug_to_ind[ug]]
			new_perf = user_latencies[sas.ug_to_ind[ug]]
			best_perf = best_user_latencies[sas.ug_to_ind[ug]]
			### Too much data to store per (ug, scenario): the ALL-USERS families
			### are filled with per-scenario bucket aggregates below the loop.
			try:
				fracv = these_ugs[ug]
				ret['mutable']['latency_delta_specific'].append((best_perf - new_perf,
					fracv*sas.ug_to_vol[ug], ug, iteri, best_perf, new_perf,
					this_soln['paths_by_ug'][sas.ug_to_ind[ug]] ))
			except KeyError:
				pass

		# ALL-USERS view: (i) latency of the non-congested traffic and (ii)
		# % congested traffic over EVERY user in every failure scenario. One
		# tuple per (ug, scenario) is too much data to store
		# (n_ugs x n_scenarios), so each scenario contributes at most four
		# volume-weighted bucket tuples that get_failure_metric_arr classifies
		# exactly like it would the per-ug tuples (same stats, ~1e-4 the size).
		for tup, tup_before in _all_users_bucket_tuples(
				sas, ug_vols, ug_inds, base_user_latencies, this_soln, best_user_latencies, iteri, _caps_headroom):
			ret['mutable']['latency_delta_optimal'].append(tup)
			ret['mutable']['latency_delta_before'].append(tup_before)


			# #### Sticky (DNS) decisions
			
			# 		if poppi is not None:
			# 		else:
			# 	new_latency = np.min(possible_new_latencies) # optimistically assume the lucky prefix was assigned

			# ret['sticky']['latency_delta_optimal'].append((best_perf - new_perf, 
			# 	sas.ug_to_vol[ug], ug, iteri, best_perf, new_perf))
			# ret['sticky']['latency_delta_before'].append((old_perf - new_perf, 
			# 	sas.ug_to_vol[ug], ug, iteri, best_perf, new_perf))
			# try:
			# 	ret['sticky']['latency_delta_specific'].append((best_perf - new_perf,
			# 		fracv*sas.ug_to_vol[ug], ug, iteri, best_perf, new_perf))
			# except KeyError:
			# 	pass


	return ret


def get_inflated_metro_deployments(sas, X_vals, Y_vals):
	""" Gets deployments with modified user volumes and/or link capacities."""
	#### X_vals: how much to inflate each metro by
	#### Y_vals: overprovisioning rate for the links
	#### we want to see how our ability to withstand flash crowds varies as we increase the global capacity of the deployment
	from core.deployment_setup import get_link_capacities
	ret = {Y_val: {X_val: {} for X_val in X_vals} for Y_val in Y_vals}
	deployment = sas.output_deployment(copykeys=None)
	vol_by_metro = {}
	for metro,asn in sas.ugs:
		try:
			vol_by_metro[metro] += sas.ug_to_vol[(metro,asn)]
		except KeyError:
			vol_by_metro[metro] = sas.ug_to_vol[(metro,asn)]
	for Y in tqdm.tqdm(Y_vals, desc='populating multiprocessing call args...'):
		for X in X_vals:
			for metro in vol_by_metro:
				# minimally copy the deployment to not cause memory errors
				quick_deployment = sas.output_deployment(copykeys=['ug_to_vol','whole_deployment_ug_to_vol','link_capacities'])
				## modify global link capacities
				new_link_capacities = get_link_capacities(quick_deployment, scale_factor=Y, verb=False)
				quick_deployment['link_capacities'] = new_link_capacities

				## modify volume in a specific metro
				for ug,v in quick_deployment['ug_to_vol'].items():
					if ug[0] == metro:
						quick_deployment['ug_to_vol'][ug] = v * (1 + X/100)
						quick_deployment['whole_deployment_ug_to_vol'][ug] = v * (1 + X/100)
				ret[Y][X][metro] = quick_deployment
	return ret


def metro_to_diurnal_factor(metro, hour):
	def diurnal_factor(hour_of_day):
		## From https://dl.acm.org/doi/pdf/10.1145/3341301.3359655
		## linear interpolation of purple line in figure 1
		if hour_of_day < 2:
			return 0.6
		elif hour_of_day < 6:
			return 0.1 * hour_of_day + 0.4
		elif hour_of_day < 10:
			return -0.225 * hour_of_day + 2.35
		elif hour_of_day < 14:
			return 0.1
		elif hour_of_day < 20:
			return 0.5/6 * hour_of_day - 16/15
		else:
			return 0.6

	## A deterministic, varied timezone derived from the metro identifier so
	## each metro peaks at a different time of day.
	import hashlib
	# stable across runs and interpreter invocations (Python's builtin hash() isn't)
	h = int(hashlib.md5(str(metro).encode()).hexdigest()[:8], 16)
	tz = (h % 24) - 12
	hour_of_day = (tz + 12 + hour) % 24
	return diurnal_factor(hour_of_day)

def get_diurnal_deployments(sas, diurnal_intensities):
	"""Gets deployments with modified user volumes and/or link capacities modeling a diurnal pattern."""
	ret = {intensity: {hour:{} for hour in range(24)} for intensity in diurnal_intensities}
	metros = list(sorted(list(set(metro for metro,asn in sas.ugs))))
	for intensity in diurnal_intensities:
		for hour in range(24): ## for each hour of the day
			# minimally copy the deployment to not cause memory errors
			quick_deployment = sas.output_deployment(copykeys=['ug_to_vol','whole_deployment_ug_to_vol'])
			for metro in metros:
				multiplier = (1 + intensity/100) * metro_to_diurnal_factor(metro, hour)
				## modify volume in this metro according to a diurnal pattern
				for ug,v in quick_deployment['ug_to_vol'].items():
					if ug[0] == metro:
						quick_deployment['ug_to_vol'][ug] = v * multiplier
						quick_deployment['whole_deployment_ug_to_vol'][ug] = v * multiplier
			ret[intensity][hour]['None'] = quick_deployment
	return ret


def bisect_critical_intensities(sas, adv_by_key, make_deps, lo, hi,
                                rel_tol=0.05, abs_tol=0.1, max_rounds=12,
                                cong_eps=1e-4,
                                cong_key='fraction_congested_volume',
                                reference_key='one_per_peering',
                                label='bisect'):
    """Reference-first parallel bisection for critical congestion
    intensity:

      (a) bisect the REFERENCE (one-per-peering, the optimal routing)
          alone over [lo, hi] -- each round is one midpoint, i.e. one
          batch of n_scenarios LPs (24 hours for diurnal);
      (b) opp's critical is an upper bound for every other solution, so
          the rest bisect over [lo, opp_crit] -- first midpoint is
          ~opp_crit/2 -- with every unresolved solution's midpoint
          batched into one solve_lp_with_failure_catch_mp call per
          round. The halved range plus the shared bound lands the whole
          thing in ~10 rounds.

    adv_by_key: {key: advertisement}
    make_deps(v): list of scenario deployments at intensity v (metros
        for a flash surge, hours for a diurnal multiplier)
    Returns {key: critical_intensity}. Floor/ceiling semantics:
    congested already at lo -> lo; never congested at hi -> hi; a
    non-reference solution that survives opp_crit returns opp_crit
    (a tie with optimal at this tolerance).
    """
    def _batch(points):
        # points: [(key, v)] -> {(key, v): congested_bool}
        call_args = []
        spans = []
        for k, v in points:
            deps = make_deps(v)
            a = threshold_a(adv_by_key[k])
            start = len(call_args)
            call_args.extend((a, d, True) for d in deps)
            spans.append((k, v, start, len(call_args)))
        rets = sas.solve_lp_with_failure_catch_mp(call_args)
        out = {}
        for k, v, i0, i1 in spans:
            fr = 0.0
            for r in rets[i0:i1]:
                try:
                    fr = max(fr, float(r.get(cong_key) or 0.0))
                except (TypeError, AttributeError):
                    pass
            out[(k, v)] = fr > cong_eps
        for k, v, i0, i1 in spans:
            frs = []
            for r in rets[i0:i1]:
                try:
                    frs.append(float(r.get(cong_key) or 0.0))
                except (TypeError, AttributeError):
                    frs.append(-1.0)
            print('[{}] eval {} @ {:.3f}: max_cong={:.4f} over {} scenarios -> {}'.format(
                label, k, v, max(frs) if frs else -1.0, i1 - i0,
                'CONGESTED' if out[(k, v)] else 'ok'), flush=True)
        return out

    def _run(keys, k_lo, k_hi, probe_hi=True):
        print('[{}] search over [{:.3f}, {:.3f}] for {}'.format(
            label, float(k_lo), float(k_hi), keys), flush=True)
        bracket = {k: [float(k_lo), float(k_hi)] for k in keys}
        resolved = {}
        # probe_hi=False in phase B: congested-at-opp_crit is the trivial
        # expected result for a suboptimal solution, so skip that batch and
        # go straight to the opp_crit/2 midpoint. A solution that in fact
        # never congests converges to ~k_hi anyway.
        probes = [(k, float(k_lo)) for k in keys]
        if probe_hi:
            probes += [(k, float(k_hi)) for k in keys]
        ends = _batch(probes)
        for k in keys:
            if ends[(k, float(k_lo))]:
                resolved[k] = float(k_lo)   # congested at the floor
                print('[{}] {} congested at floor {:.3f} -> floor'.format(
                    label, k, float(k_lo)), flush=True)
            elif probe_hi and not ends[(k, float(k_hi))]:
                resolved[k] = float(k_hi)   # never congests in range
                print('[{}] {} never congests up to {:.3f} -> ceiling'.format(
                    label, k, float(k_hi)), flush=True)
        for _round in range(max_rounds):
            # stop width: max(abs_tol, rel_tol*lo) -- no point resolving
            # an intensity multiplier below +/-0.25 absolute
            todo = [k for k in keys if k not in resolved
                    and bracket[k][1] - bracket[k][0] >
                    max(abs_tol, rel_tol * max(abs(bracket[k][0]), 1e-9))]
            if not todo:
                break
            mids = [(k, 0.5 * (bracket[k][0] + bracket[k][1]))
                    for k in todo]
            print('[{}] round {}: midpoints {}'.format(label, _round + 1,
                {k: round(v, 3) for k, v in mids}), flush=True)
            res = _batch(mids)
            for k, v in mids:
                if res[(k, v)]:
                    bracket[k][1] = v
                else:
                    bracket[k][0] = v
                print('[{}]   {} bracket -> [{:.3f}, {:.3f}]'.format(
                    label, k, bracket[k][0], bracket[k][1]), flush=True)
        for k in keys:
            if k not in resolved:
                resolved[k] = 0.5 * (bracket[k][0] + bracket[k][1])
        return resolved

    keys = list(adv_by_key)
    if reference_key not in adv_by_key or len(keys) == 1:
        return _run(keys, lo, hi)
    print('[{}] PHASE A: bisect reference {} alone'.format(
        label, reference_key), flush=True)
    ref_crit = _run([reference_key], lo, hi)[reference_key]
    print('[{}] PHASE A done: {} critical = {:.3f}; PHASE B caps everyone at it'.format(
        label, reference_key, ref_crit), flush=True)
    others = [k for k in keys if k != reference_key]
    out = _run(others, lo, max(ref_crit, float(lo) * (1 + rel_tol)),
               probe_hi=False)
    out[reference_key] = ref_crit
    return out
