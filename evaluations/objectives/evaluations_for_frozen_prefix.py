"""Evaluation for the frozen_prefix objective.

The question this suite answers: with the user->prefix allocation FROZEN
(no reactive DNS re-steering after a failure -- BGP fallback within the
pinned prefix is the only adaptation), how do the solution types compare
on the three failure metrics, kept distinct:

  frozen_fail_latency_by_strategy    ms, routed & uncongested volume
  frozen_fail_cong_by_strategy       fraction on over-capacity popps
  frozen_fail_no_route_by_strategy   fraction stranded (pinned prefix has
                                     no surviving popp)

Every strategy's advertisement is pinned by the SAME rule (the frozen_prefix
LP's own allocation) and swept over single-popp failures. The
One-per-peering row is additionally scored as the REACTIVE-OPTIMAL anchor
(`reactive_*` keys: assignment re-optimized after each failure on the
full-availability advertisement), because frozen one-per-peering has no
backup on any prefix (a single popp each) and strands users -- its frozen
numbers are still recorded under the frozen_* keys. The paper table's
'frozen_anchor' extractor shows the reactive numbers on that row.

All LPs are driver-side on the sim's own deployment; no worker pool.
"""
from evaluations.objectives._objective_eval_base import (
    score_all_strategies_multi,
    announce, objective_value_scorer)

import os
import numpy as np
from helpers.constants import NO_ROUTE_LATENCY
from helpers.helpers import threshold_a

OBJECTIVES = ('frozen_prefix',)


# ---- frozen failure metrics (used by _score below)
def _scenarios(sas, which, cap):
	n_popps = sas.n_popps
	if which == 'popps':
		scen = [[i] for i in range(n_popps)]
	elif which == 'pops':
		pop_to_inds = {}
		for pi, (pop, _) in enumerate(sas.popps):
			pop_to_inds.setdefault(pop, []).append(pi)
		scen = list(pop_to_inds.values())
	else:
		raise ValueError("which must be 'popps' or 'pops', got {!r}".format(which))
	if cap and 0 < cap < len(scen):
		step = max(1, len(scen) // cap)
		scen = scen[::step][:cap]
	return scen


def pin_pairs(sas, adv, routed_through_ingress, pin_kill_popps=None):
	"""[(ug, prefix_i, vol)] -- the frozen_prefix LP's allocation for adv."""
	from core.frozen_prefix import solve_lp_frozen_prefix, default_kill_popps, site_groups
	from core.objective_registry import lp_kwargs_for
	levers = lp_kwargs_for('frozen_prefix')   # the objective's own tunables
	if pin_kill_popps is None:
		pin_n = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_PIN_N_FAIL', '0'))
		pin_kill_popps = (default_kill_popps(sas.n_popps, pin_n) if pin_n > 0
						  else list(range(sas.n_popps)))
		# an objective trained against site failures is pinned against
		# EVERY site failure too
		if float(levers.get('frozen_site_fail_frac', 0.0) or 0.0) > 0:
			pin_kill_popps = list(pin_kill_popps) + site_groups(sas)
	levers = {k: v for k, v in levers.items() if k not in ('frozen_n_fail',)}
	# one pin per strategy per sim: let the exhaustive model finish (the
	# registry's frozen_time_limit is the TRAINING-probe cap, not this)
	levers['frozen_time_limit'] = float(os.environ.get('SCULPTOR_FROZEN_PREFIX_PIN_TIME_LIMIT', '1800'))
	ret = solve_lp_frozen_prefix(sas, routed_through_ingress, 'frozen_prefix',
								 adv=adv, frozen_kill_popps=list(pin_kill_popps),
								 **levers)
	if not ret.get('solved'):
		raise ValueError('frozen_prefix pin LP unsolved')
	return ret.get('frozen_prefix_pairs') or []


def frozen_failure_metrics(sas, adv, which='popps', pairs=None,
						   routed_through_ingress=None, pin_kill_popps=None,
						   eval_n_fail=None, use_gti=False, steady_only=False):
	"""use_gti=True forces the per-failure calculate_ground_truth_ingress
	path (exact but O(n_popps) Python ingress recomputations: hours on
	large deployments). Default: single-popp failures use
	core.frozen_prefix.frozen_fallbacks -- the same exact BGP-fallback
	rule, vectorized once per prefix column. Site ('pops') failures still
	use the gti path."""
	adv = threshold_a(np.asarray(adv, dtype=float))
	popp_to_ind = sas.popp_to_ind
	ug_perfs = sas.whole_deployment_ug_perfs
	caps = np.asarray(sas.link_capacities_arr, dtype=float).flatten()
	n_popps = sas.n_popps
	total_vol = float(sum(sas.whole_deployment_ug_to_vol.values())) or 1.0
	if eval_n_fail is None:
		eval_n_fail = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_EVAL_N_FAIL', '0'))

	if routed_through_ingress is None:
		routed_through_ingress, _ = sas.calculate_ground_truth_ingress(adv)
	if pairs is None:
		pairs = pin_pairs(sas, adv, routed_through_ingress, pin_kill_popps)

	# entry arrays (one per (ug, prefix) share)
	e_ug = [p[0] for p in pairs]
	e_prefix = np.asarray([int(p[1]) for p in pairs], dtype=int)
	e_vol = np.asarray([float(p[2]) for p in pairs], dtype=float)
	n_e = len(e_ug)
	e_popp = np.full(n_e, -1, dtype=int)
	e_lat = np.zeros(n_e)
	for i in range(n_e):
		popp_tuple = routed_through_ingress.get(e_prefix[i], {}).get(e_ug[i])
		pi = popp_to_ind.get(popp_tuple) if popp_tuple is not None else None
		if pi is None:
			continue
		lat = ug_perfs.get(e_ug[i], {}).get(popp_tuple, NO_ROUTE_LATENCY)
		if lat >= NO_ROUTE_LATENCY:
			continue
		e_popp[i] = pi
		e_lat[i] = float(lat)
	unroutable_vol = max(0.0, total_vol - float(e_vol.sum()))

	def _score(w_popp, w_lat, subset=None, masks=False):
		"""(latency of routed non-congested volume, congested fraction,
		no-route fraction). subset: index array restricting the accounting to
		those pairs (the 'affected' view: the users whose pinned prefix was
		on the failed link/site); fractions are then of the subset's volume
		and no-route excludes the never-routable volume."""
		live = w_popp >= 0
		loads = np.bincount(w_popp[live], weights=e_vol[live], minlength=n_popps)
		cong_popp = loads > caps + 1e-9
		on_cong = live & cong_popp[np.clip(w_popp, 0, None)]
		good = live & ~on_cong
		if subset is not None:
			m = np.zeros(n_e, dtype=bool); m[subset] = True
			live, on_cong, good = live & m, on_cong & m, good & m
			denom = float(e_vol[m].sum()) or 1.0
			nr_vol = float(e_vol[m & ~live].sum())
		else:
			denom = total_vol
			nr_vol = float(e_vol[~live].sum()) + unroutable_vol
		cong_vol = float(e_vol[on_cong].sum())
		gv = float(e_vol[good].sum())
		lat = float(np.sum(e_vol[good] * w_lat[good]) / gv) if gv > 0 else float('nan')
		if masks:
			return lat, cong_vol / denom, nr_vol / denom, good, live
		return lat, cong_vol / denom, nr_vol / denom

	steady_lat, steady_cong, steady_nr = _score(e_popp, e_lat)
	if steady_only:
		# reactive_optimal_metrics prices one re-optimized scenario this way;
		# the entry arrays let it score the affected-users subset too.
		_, _, _, good, live = _score(e_popp, e_lat, masks=True)
		return {'steady_latency_ms': steady_lat, 'steady_frac_cong': steady_cong,
				'steady_frac_no_route': steady_nr, 'n_pairs': n_e,
				'entries': (e_ug, e_popp, e_lat, e_vol, good, live)}

	# Vectorized single-popp path: every pair has exactly one fallback
	# (the best remaining ingress in its prefix when its winner dies), so
	# the whole sweep is a per-prefix top-2 computation plus bincounts.
	fb = None
	if which == 'popps' and not use_gti and n_e:
		from core.frozen_prefix import frozen_fallbacks
		ug_to_ind = sas.whole_deployment_ug_to_ind
		e_ugi = np.asarray([ug_to_ind[u] for u in e_ug], dtype=int)
		fb = frozen_fallbacks(sas, adv, e_prefix, e_ugi, e_popp)
		fb_lat = np.zeros(n_e)
		for i in np.where(fb >= 0)[0]:
			lat = ug_perfs.get(e_ug[i], {}).get(sas.popps[fb[i]], NO_ROUTE_LATENCY)
			if lat >= NO_ROUTE_LATENCY:
				fb[i] = -1
			else:
				fb_lat[i] = float(lat)
		fb[e_popp < 0] = -1          # unrouted entries stay unrouted

	lats, congs, nrs = [], [], []
	alats, acongs, anrs = [], [], []      # affected-users view
	for killed in _scenarios(sas, which, eval_n_fail):
		killed_set = set(int(k) for k in killed)
		w_popp = e_popp.copy()
		w_lat = e_lat.copy()
		affected = np.where(np.isin(e_popp, list(killed_set)))[0]
		if len(affected) and fb is not None:
			w_popp[affected] = fb[affected]
			w_lat[affected] = np.where(fb[affected] >= 0, fb_lat[affected], 0.0)
		elif len(affected):
			a_fail = adv.copy()
			for k in killed_set:
				a_fail[k, :] = 0
			fail_rti, _ = sas.calculate_ground_truth_ingress(a_fail)
			for i in affected:
				popp_tuple = fail_rti.get(e_prefix[i], {}).get(e_ug[i])
				pi = popp_to_ind.get(popp_tuple) if popp_tuple is not None else None
				if pi is None or pi in killed_set:
					w_popp[i] = -1; w_lat[i] = 0.0
					continue
				lat = ug_perfs.get(e_ug[i], {}).get(popp_tuple, NO_ROUTE_LATENCY)
				if lat >= NO_ROUTE_LATENCY:
					w_popp[i] = -1; w_lat[i] = 0.0
				else:
					w_popp[i] = pi; w_lat[i] = float(lat)
		l, c, nr = _score(w_popp, w_lat)
		lats.append(l); congs.append(c); nrs.append(nr)
		if len(affected):
			al, ac, anr = _score(w_popp, w_lat, subset=affected)
			alats.append(al); acongs.append(ac); anrs.append(anr)

	return {
		'steady_latency_ms': steady_lat,
		'steady_frac_cong': steady_cong,
		'steady_frac_no_route': steady_nr,
		'fail_latency_ms': float(np.nanmean(lats)) if lats else float('nan'),
		'fail_frac_cong': float(np.mean(congs)) if congs else 0.0,
		'fail_frac_no_route': float(np.mean(nrs)) if nrs else 0.0,
		'worst_frac_cong': float(np.max(congs)) if congs else 0.0,
		'worst_frac_no_route': float(np.max(nrs)) if nrs else 0.0,
		'n_failures': len(lats),
		'n_pairs': n_e,
		# affected users only (their pinned prefix was on the failed element)
		'fail_affected_latency_ms': float(np.nanmean(alats)) if alats else float('nan'),
		'fail_affected_frac_cong': float(np.mean(acongs)) if acongs else 0.0,
		'fail_affected_frac_no_route': float(np.mean(anrs)) if anrs else 0.0,
	}


def reactive_optimal_metrics(sas, adv=None, which='popps', n_fail=None):
	"""Upper anchor: the user->prefix assignment RE-OPTIMIZED after each
	failure on a full-availability advertisement (one-per-peering by
	default). Same three metrics, same accounting as frozen_failure_metrics:
	every scenario's surviving advertisement is pinned by the frozen LP with
	an EMPTY kill set (no failure hedging -- the assignment is chosen for
	that scenario alone) and scored with _score (latency of the routed
	non-congested volume; a link over capacity congests all of its volume;
	no-route = the unroutable volume). Scenarios are deliberately NOT priced
	with the avg_latency failure-catch LP: its fallback marks congested
	users with the NO_ROUTE sentinel, which would count congested volume as
	stranded too."""
	n_popps = sas.n_popps
	if adv is None:
		adv = np.eye(n_popps)
	adv = threshold_a(np.asarray(adv, dtype=float))
	if n_fail is None:
		n_fail = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_ANCHOR_N_FAIL', '50'))

	def _steady(a):
		if a.sum() == 0:
			return float('nan'), 1.0, 1.0, None
		m = frozen_failure_metrics(sas, a, pin_kill_popps=[], steady_only=True)
		return m['steady_latency_ms'], m['steady_frac_cong'], m['steady_frac_no_route'], m['entries']

	def _affected(base_entries, killed_set, entries):
		# The users whose STEADY-STATE pinned ingress was on the failed element
		# (the same population frozen_failure_metrics' affected view scores),
		# weighted by that volume; scored on their RE-OPTIMIZED entries:
		# latency = volume-weighted mean of their routed non-congested volume,
		# congested / no-route = fractions of their volume on over-capacity
		# links / left unrouted (unroutable users count as no-route).
		b_ug, b_popp, _, b_vol, _, _ = base_entries
		w = {}
		for i in range(len(b_ug)):
			if b_popp[i] in killed_set:
				w[b_ug[i]] = w.get(b_ug[i], 0.0) + float(b_vol[i])
		if not w:
			return None
		if entries is None:
			return float('nan'), 1.0, 1.0
		e_ug, e_popp, e_lat, e_vol, good, live = entries
		tot = {u: 0.0 for u in w}; gvol = {u: 0.0 for u in w}; glat = {u: 0.0 for u in w}
		cvol = {u: 0.0 for u in w}
		for i in range(len(e_ug)):
			u = e_ug[i]
			if u not in w:
				continue
			v = float(e_vol[i])
			tot[u] += v
			if good[i]:
				gvol[u] += v; glat[u] += v * float(e_lat[i])
			elif live[i]:
				cvol[u] += v
		W = float(sum(w.values()))
		ug_vol = sas.whole_deployment_ug_to_vol
		lat_num = lat_den = 0.0
		cong = nr = 0.0
		for u, wu in w.items():
			full = float(ug_vol.get(u, tot[u])) or 1.0
			if gvol[u] > 0:
				lat_num += wu * (glat[u] / gvol[u]); lat_den += wu
			cong += wu * cvol[u] / full
			nr += wu * max(0.0, full - gvol[u] - cvol[u]) / full
		return ((lat_num / lat_den) if lat_den > 0 else float('nan'), cong / W, nr / W)

	steady = _steady(adv)
	base_entries = steady[3]
	lats, congs, nrs = [], [], []
	alats, acongs, anrs = [], [], []
	for killed in _scenarios(sas, which, n_fail):
		killed_set = set(int(k) for k in killed)
		a = adv.copy()
		for k in killed_set:
			a[k, :] = 0
		try:
			l, c, nr, entries = _steady(a)
		except ValueError:          # pin LP unsolved for this scenario
			l, c, nr, entries = float('nan'), 1.0, 1.0, None
		lats.append(l); congs.append(c); nrs.append(nr)
		if base_entries is not None:
			aff = _affected(base_entries, killed_set, entries)
			if aff is not None:
				alats.append(aff[0]); acongs.append(aff[1]); anrs.append(aff[2])
	return {
		'fail_affected_latency_ms': float(np.nanmean(alats)) if alats and not all(np.isnan(alats)) else float('nan'),
		'fail_affected_frac_cong': float(np.mean(acongs)) if acongs else 0.0,
		'fail_affected_frac_no_route': float(np.mean(anrs)) if anrs else 0.0,
		'steady_latency_ms': steady[0],
		'steady_frac_cong': steady[1],
		'steady_frac_no_route': steady[2],
		'fail_latency_ms': float(np.nanmean(lats)) if lats else float('nan'),
		'fail_frac_cong': float(np.mean(congs)) if congs else 0.0,
		'fail_frac_no_route': float(np.mean(nrs)) if nrs else 0.0,
		'worst_frac_cong': float(np.max(congs)) if congs else 0.0,
		'worst_frac_no_route': float(np.max(nrs)) if nrs else 0.0,
		'n_failures': len(lats),
	}


FROZEN_KEYS = (
    'frozen_steady_latency_by_strategy',
    'frozen_fail_latency_by_strategy',
    'frozen_fail_cong_by_strategy',
    'frozen_fail_no_route_by_strategy',
    'frozen_fail_worst_cong_by_strategy',
    'frozen_fail_worst_no_route_by_strategy',
    # affected-users view (ingress) + SITE failures
    'frozen_fail_affected_latency_by_strategy',
    'frozen_fail_affected_cong_by_strategy',
    'frozen_site_fail_latency_by_strategy',
    'frozen_site_fail_cong_by_strategy',
    'frozen_site_fail_no_route_by_strategy',
    'frozen_site_fail_affected_latency_by_strategy',
    'frozen_site_fail_affected_cong_by_strategy',
)
REACTIVE_KEYS = (
    'reactive_steady_latency_by_strategy',
    'reactive_fail_latency_by_strategy',
    'reactive_fail_cong_by_strategy',
    'reactive_fail_no_route_by_strategy',
    'reactive_site_fail_latency_by_strategy',
    'reactive_site_fail_cong_by_strategy',
    'reactive_site_fail_no_route_by_strategy',
    'reactive_fail_affected_latency_by_strategy',
    'reactive_fail_affected_cong_by_strategy',
    'reactive_site_fail_affected_latency_by_strategy',
    'reactive_site_fail_affected_cong_by_strategy',
)
ANCHOR_STRATEGY = 'one_per_peering'


def _score(sas, adv, strategy):
    fm = frozen_failure_metrics(sas, adv, which='popps')
    out = {
        'frozen_steady_latency_by_strategy': fm['steady_latency_ms'],
        'frozen_fail_latency_by_strategy': fm['fail_latency_ms'],
        'frozen_fail_cong_by_strategy': fm['fail_frac_cong'],
        'frozen_fail_no_route_by_strategy': fm['fail_frac_no_route'],
        'frozen_fail_worst_cong_by_strategy': fm['worst_frac_cong'],
        'frozen_fail_worst_no_route_by_strategy': fm['worst_frac_no_route'],
        'frozen_fail_affected_latency_by_strategy': fm['fail_affected_latency_ms'],
        'frozen_fail_affected_cong_by_strategy': fm['fail_affected_frac_cong'],
    }
    # site failures: every popp of a site fails together
    sm = frozen_failure_metrics(sas, adv, which='pops')
    out.update({
        'frozen_site_fail_latency_by_strategy': sm['fail_latency_ms'],
        'frozen_site_fail_cong_by_strategy': sm['fail_frac_cong'],
        'frozen_site_fail_no_route_by_strategy': sm['fail_frac_no_route'],
        'frozen_site_fail_affected_latency_by_strategy': sm['fail_affected_latency_ms'],
        'frozen_site_fail_affected_cong_by_strategy': sm['fail_affected_frac_cong'],
    })
    if strategy == ANCHOR_STRATEGY:
        rm = reactive_optimal_metrics(sas, adv, which='popps')
        out.update({
            'reactive_steady_latency_by_strategy': rm['steady_latency_ms'],
            'reactive_fail_latency_by_strategy': rm['fail_latency_ms'],
            'reactive_fail_cong_by_strategy': rm['fail_frac_cong'],
            'reactive_fail_no_route_by_strategy': rm['fail_frac_no_route'],
            'reactive_fail_affected_latency_by_strategy': rm['fail_affected_latency_ms'],
            'reactive_fail_affected_cong_by_strategy': rm['fail_affected_frac_cong'],
        })
        rs = reactive_optimal_metrics(sas, adv, which='pops')
        out.update({
            'reactive_site_fail_latency_by_strategy': rs['fail_latency_ms'],
            'reactive_site_fail_cong_by_strategy': rs['fail_frac_cong'],
            'reactive_site_fail_no_route_by_strategy': rs['fail_frac_no_route'],
            'reactive_site_fail_affected_latency_by_strategy': rs['fail_affected_latency_ms'],
            'reactive_site_fail_affected_cong_by_strategy': rs['fail_affected_frac_cong'],
        })
    return out


def run(ctx):
    announce(ctx, 'evaluations_for_frozen_prefix',
             'frozen user->prefix failover: latency / % congested per solution type '
             '(One-per-peering row = reactive-optimal anchor)')
    score_all_strategies_multi(ctx, _score, FROZEN_KEYS + REACTIVE_KEYS)
    return ctx.metrics
