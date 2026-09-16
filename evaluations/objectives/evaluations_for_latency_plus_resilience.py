"""Primary driver: `evaluate_all_metrics(dpsize, port, **kw)`.

This is the main entry point that nearly every sweep / experiment driver
ultimately calls. It:

  1. Loads (or initialises) the per-dpsize metrics pickle.
  2. For each `random_iter`, builds a fresh `Sparse_Advertisement_Eval`,
     attaches a Ray `Worker_Manager`, calls `compare_different_solutions`
     to run sparse + parallel-strategy baselines, and records the
     per-strategy advertisement matrices.
  3. Runs the post-training eval phases (latency, pct-volume-within-latency,
     failure resilience, flash-crowd, diurnal) on each random_iter's
     solutions. The phases are implemented in `wrapper_eval.py`.
  4. Periodically pickles the metrics dict to disk after each phase so a
     crash mid-eval doesn't lose work.
  5. Calls `wm.stop_workers()` in a finally block so the Ray actor pool
     is always torn down (also pulls per-worker mem logs to the driver
     log on the way out).

Adaptive-workers integration: the env var
`SCULPTOR_N_WORKERS_DURING_PARALLEL` is read at `wm.start_workers()`
time and triggers the watcher-thread + ramp-up flow in
`compare_different_solutions`. See README.md "Environment variables".

`python eval_all_solution_types.py --dpsize <name> --port <p>` invokes it
directly from the shell; `evaluations/run_cell.py` calls it once per
paper-table cell.
"""

# run-as-script bootstrap: this module lives in a package now,
# so put the repo root on sys.path before importing siblings.
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

from helpers.constants import *
from helpers.helpers import *
# Mirror the driver's imports: this module is the objective-dependent half of
# eval_all_solution_types and the code here resolves the same names
# (check_calced_everything, assess_failure_resilience, get_cdf_xy, ...).
from evaluations.wrapper_eval import *
from core.solve_lp_assignment import *
from core.sparse_advertisements_v3 import *
import pickle, numpy as np, copy, itertools, time
# Helpers that stayed with the driver (they are used by both halves). Safe
# despite the apparent cycle: objective_hooks imports this module lazily inside
# for_objective(), so nothing is mid-initialisation when this resolves.
from evaluations.eval_all_solution_types import (
	_log_mem, _release_memory)


"""Evaluation for the latency + gamma*resilience objective.

This is the objective SCULPTOR is usually trained on. Its phases live behind
`objective_hooks` so that an MLU or priority run never silently gets
latency-shaped numbers:

  1. failure resilience -- single-link and single-PoP, mutable + sticky
  2. critical diurnal multiplier and flash-crowd surge, by bisection

Each phase is staleness-gated and re-pickles metrics as it goes, so a crash in
one keeps the earlier ones. Everything here assumes latency in milliseconds
weighted by UG volume. If you are adding an objective, add a sibling module
rather than a branch in here -- see evaluations/objectives/objective_hooks.py.
"""

OBJECTIVES = ('avg_latency',)


def run(ctx):
	"""Latency + resilience evaluation, key-table families only:

	  * single-ingress and single-site failure resilience (latency of the
	    non-congested traffic and % congested, over all users and over the
	    affected users), and
	  * the critical flash-crowd surge and diurnal multiplier, found by a
	    per-deployment bisection batched over every solution type.

	The stats the paper table reads are assembled at the end
	(``metrics['stats_*']``). Nothing is plotted.
	"""
	sas = ctx.sas
	wm = ctx.wm
	metrics = ctx.metrics
	soln_types = ctx.soln_types
	dpsize = ctx.dpsize
	port = ctx.port
	kwargs = ctx.kwargs
	N_TO_SIM = ctx.N_TO_SIM
	performance_metrics_fn = ctx.performance_metrics_fn
	default_metrics = ctx.default_metrics
	lambduh = ctx.lambduh
	gamma = ctx.gamma
	capacity = ctx.capacity
	X_vals = ctx.X_vals
	Y_vals = ctx.Y_vals

	# SCULPTOR_RECALC: comma list of metric families to force-recompute
	# against the CACHED solutions. Families here: failure, flash, diurnal
	# (or 'all'). Everything else keeps the load->skip-if-computed contract.
	_recalc = {x.strip() for x in os.environ.get('SCULPTOR_RECALC', '').split(',') if x.strip()}
	_force = lambda fam: 'all' in _recalc or fam in _recalc

	RECALC_FAILURE_METRICS = _force('failure')
	try:
		changed=False
		for random_iter in range(N_TO_SIM):
			k_of_interest = 'popp_failures_latency_optimal_specific'
			havent_calced_everything = check_calced_everything(metrics, random_iter, k_of_interest)

			if RECALC_FAILURE_METRICS or havent_calced_everything:
				print("-----Failure calc for deployment number = {} -------".format(random_iter))
				_log_mem('eval_failure_calc', ri=random_iter)
				# FRESH driver-side eval object per sim. Reusing one sas
				# across sims via update_deployment leaves driver-side
				# derived state keyed to the PREVIOUS sim's deployment
				# (compute_one_per_peering_solution inside update_deployment
				# then indexes arrays of the wrong size and the phase
				# silently produces empty failure metrics for every sim).
				# The only safe update across differently-sized deployments
				# is construction. The worker pool IS reused (workers
				# rebuild correctly on the update push).
				deployment = metrics['deployment'][random_iter]
				deployment['port'] = port
				n_prefixes = kwargs.get('n_prefixes', deployment_to_prefixes(deployment))
				sas = Sparse_Advertisement_Eval(deployment, verbose=True,
					lambduh=lambduh,with_capacity=capacity,explore=DEFAULT_EXPLORE, 
					using_resilience_benefit=(os.environ.get('SCULPTOR_USE_RESILIENCE','1')=='1'), gamma=gamma, n_prefixes=n_prefixes)
				if wm is None:
					wm = Worker_Manager(sas.get_init_kwa(), deployment)
					wm.start_workers()
				sas.set_worker_manager(wm)
				sas.update_deployment(deployment)
				changed=True

				# Compute one-per-peering reference LPs once and share across
				# all strategies. The OPP-ref LP depends only on
				# (which, failed_popp_or_pop), not on the strategy -- computing
				# it inside every assess_failure_resilience call would solve
				# the same set of reference LPs once per strategy.
				# Skip the precompute if every remaining strategy is already
				# in the metrics pickle (resume case).
				strats_needing_work = [
					s for s in soln_types
					if RECALC_FAILURE_METRICS
					or metrics[k_of_interest][random_iter][s] == default_metrics[k_of_interest][0][s]
				]
				opp_refs_popps = None
				opp_refs_pops = None
				if len(strats_needing_work) > 0:
					print("[opp-ref] precomputing one-per-peering reference LPs for {} strategies".format(
						len(strats_needing_work)))
					t0 = time.time()
					opp_refs_popps = precompute_one_per_peering_failure_lps(sas, which='popps')
					print("[opp-ref] popps precompute: {:.1f}s ({} scenarios)".format(
						time.time() - t0, len(opp_refs_popps)))
					t0 = time.time()
					opp_refs_pops = precompute_one_per_peering_failure_lps(sas, which='pops')
					print("[opp-ref] pops precompute: {:.1f}s ({} scenarios)".format(
						time.time() - t0, len(opp_refs_pops)))

				for solution in soln_types:
					if not RECALC_FAILURE_METRICS:
						if metrics[k_of_interest][random_iter][solution]  != \
							default_metrics[k_of_interest][0][solution]:
							print("Already calced {}".format(solution))
							continue
					print(solution)
					adv = metrics['adv'][random_iter][solution]
					if len(adv) == 0:
						print("No solution for {}".format(solution))
						continue
					try:
						ret = assess_failure_resilience(sas, adv, which='popps', opp_ref_results=opp_refs_popps)
						metrics['popp_failures_congestion'][random_iter][solution] = ret['mutable']['congestion_delta']
						metrics['popp_failures_latency_optimal'][random_iter][solution] = ret['mutable']['latency_delta_optimal']
						metrics['popp_failures_latency_optimal_specific'][random_iter][solution] = ret['mutable']['latency_delta_specific']
						metrics['popp_failures_latency_before'][random_iter][solution] = ret['mutable']['latency_delta_before']

						metrics['popp_failures_sticky_congestion'][random_iter][solution] = ret['sticky']['congestion_delta']
						metrics['popp_failures_sticky_latency_optimal'][random_iter][solution] = ret['sticky']['latency_delta_optimal']
						metrics['popp_failures_sticky_latency_optimal_specific'][random_iter][solution] = ret['sticky']['latency_delta_specific']
						metrics['popp_failures_sticky_latency_before'][random_iter][solution] = ret['sticky']['latency_delta_before']

						# Free the popps ret dict before allocating the pops one, so
						# both don't sit simultaneously in memory.
						del ret

						ret = assess_failure_resilience(sas, adv, which='pops', opp_ref_results=opp_refs_pops)
						metrics['pop_failures_congestion'][random_iter][solution] = ret['mutable']['congestion_delta']
						metrics['pop_failures_latency_optimal'][random_iter][solution] = ret['mutable']['latency_delta_optimal']
						metrics['pop_failures_latency_optimal_specific'][random_iter][solution] = ret['mutable']['latency_delta_specific']
						metrics['pop_failures_latency_before'][random_iter][solution] = ret['mutable']['latency_delta_before']

						metrics['pop_failures_sticky_congestion'][random_iter][solution] = ret['sticky']['congestion_delta']
						metrics['pop_failures_sticky_latency_optimal'][random_iter][solution] = ret['sticky']['latency_delta_optimal']
						metrics['pop_failures_sticky_latency_optimal_specific'][random_iter][solution] = ret['sticky']['latency_delta_specific']
						metrics['pop_failures_sticky_latency_before'][random_iter][solution] = ret['sticky']['latency_delta_before']
						del ret
					except:
						import traceback
						traceback.print_exc()
						continue
					finally:
						# Return per-strategy LP heap back to OS so RSS doesn't
						# monotonically grow across the 6 strategies. Also
						# checkpoint the metrics pickle so a later OOM doesn't
						# wipe out completed strategies (mirrors the
						# on_strategy_complete pattern from
						# compare_different_solutions).
						_release_memory(label=f"after failure-eval strategy={solution}")
						try:
							pickle.dump(metrics, open(performance_metrics_fn, 'wb'))
							print(f"[ckpt] saved metrics after failure-eval strategy={solution}")
						except Exception:
							import traceback
							traceback.print_exc()


		if changed:
			pickle.dump(metrics, open(performance_metrics_fn,'wb'))

	except:
		import traceback
		traceback.print_exc()

	if sas is not None: sas.clear_lp_caches()

	if sas is not None: sas.clear_lp_caches()

	# ---- critical intensities: one bisection per deployment, every solution batched
	diurnal_multipliers = [25,50,65,70,75,85,95,105,115,125,150]

	def _fresh_sas(random_iter, wm):
		# a fresh eval object per deployment: reusing one across differently
		# sized deployments leaves stale derived state behind. The worker
		# pool alone is reused.
		deployment = metrics['deployment'][random_iter]
		deployment['port'] = port
		n_prefixes = kwargs.get('n_prefixes', deployment_to_prefixes(deployment))
		sas = Sparse_Advertisement_Eval(deployment, verbose=True,
			lambduh=lambduh, with_capacity=capacity, explore=DEFAULT_EXPLORE,
			using_resilience_benefit=(os.environ.get('SCULPTOR_USE_RESILIENCE','1')=='1'),
			gamma=gamma, n_prefixes=n_prefixes)
		if wm is None:
			wm = Worker_Manager(sas.get_init_kwa(), deployment)
			wm.start_workers()
		sas.set_worker_manager(wm)
		sas.update_deployment(deployment)
		return sas, wm

	def _bisect_family(key, family, make_deps_for, lo_hi):
		nonlocal sas, wm
		changed = False
		for random_iter in range(N_TO_SIM):
			if (metrics.get(key) or {}).get(random_iter) and not _force(family):
				print("Already bisected {} for deployment {}".format(family, random_iter))
				continue
			print("-----{} bisection for deployment number = {} -------".format(family, random_iter))
			sas, wm = _fresh_sas(random_iter, wm)
			ret = metrics['compare_rets'][random_iter]
			advs = {}
			for sol in soln_types:
				try:
					advs[sol] = ret['adv_solns'][sol][0]
				except (KeyError, IndexError):
					print("No solution for {}".format(sol))
			if not advs:
				continue
			try:
				lo, hi = lo_hi
				res = bisect_critical_intensities(sas, advs, make_deps_for(sas), lo, hi,
					rel_tol=0.05, label='bisect-{} sim={}'.format(family, random_iter))
				metrics.setdefault(key, {})[random_iter] = {k: float(v) for k, v in res.items()}
				print('[bisect-{}] sim={} {}'.format(family, random_iter,
					{k: round(v, 2) for k, v in res.items()}), flush=True)
				changed = True
				pickle.dump(metrics, open(performance_metrics_fn, 'wb'))
			except Exception:
				import traceback
				traceback.print_exc()
			sas.clear_lp_caches()
		if changed:
			pickle.dump(metrics, open(performance_metrics_fn, 'wb'))

	def _diurnal_deps(sas):
		def _mk(v):
			# hour entries are wrapped one level deeper ({hour: {'None': deployment}})
			d = get_diurnal_deployments(sas, [v])
			return [dep for h in sorted(d[v]) for dep in d[v][h].values()]
		return _mk

	def _flash_deps(sas):
		Y0 = Y_vals[len(Y_vals) // 2] if Y_vals else 1.1
		def _mk(v):
			d = get_inflated_metro_deployments(sas, [v], [Y0])
			return list(d[Y0][v].values())
		return _mk

	try:
		_bisect_family('bisect_critical_diurnal', 'diurnal', _diurnal_deps,
			(1.0, float(max(diurnal_multipliers))))
		_bisect_family('bisect_critical_flash', 'flash', _flash_deps,
			(float(min(X_vals)) if len(X_vals) else 1.0, float(max(X_vals)) if len(X_vals) else 100.0))
	finally:
		if wm is not None:
			wm.stop_workers()

	# ---- stats the paper table reads
	SIM_INDS_TO_PLOT = list(range(N_TO_SIM))
	interesting_latency_suboptimalities = [-10,-50,-100]
	for k in list(metrics):
		if 'latency' in k or 'latencies' in k:
			metrics['stats_' + k] = {}
	metrics['stats_resilience_to_congestion'] = {solution: {i:{} for i in SIM_INDS_TO_PLOT} for solution in soln_types}
	metrics['stats_diurnal'] = {solution: {i:{} for i in SIM_INDS_TO_PLOT} for solution in soln_types}

	def get_failure_metric_arr(k, solution, verb=False):
			ret = []
			avg_ret = []
			abs_ret = []   # (absolute latency under failure, vol): same routed, non-high population as avg_ret
			mind,maxd = np.inf,-1*np.inf
			all_vol = 0
			actually_all_vol = 0
			vol_congested = 0
			vol_best_case_congested = 0
			vol_high_latency = 0
			vol_no_route = 0
			with_high_extra = []
			## storing latency threshold statistics
			threshold_stats = {i:{} for i in SIM_INDS_TO_PLOT}

			for ri in SIM_INDS_TO_PLOT:
				# Skip random_iters where this solution produced no data (e.g. a
				# strategy that failed for that iter). Averaging over the iters it
				# DID succeed on is correct; the original KeyError here bubbled up to
				# the caller's try/except and silently dropped the whole solution.
				if solution not in metrics[k][ri] or not metrics[k][ri][solution]:
					continue
				these_metrics = metrics[k][ri][solution]
				ugs={}

				summaries_by_element = {}
				this_diffs,this_vols = [],[]
				this_sim_total_volume_congested = 0
				this_sim_total_volume = 0
				for fields in these_metrics:
					if len(fields) == 6:
						diff,vol,ug,element,perf1,perf2 = fields
					else:
						diff,vol,ug,element,perf1,perf2,_ = fields
					ugs[ug] = None
					actually_all_vol += vol
					if perf1 == NO_ROUTE_LATENCY: ## the best-case scenario is congested
						vol_best_case_congested += vol
						perf2 = perf1
					else:
						this_sim_total_volume += vol
						# HIGH-LATENCY classification by THRESHOLD, not marker
						# equality: a ug with a fraction of its volume stranded
						# carries a marker-BLENDED latency (e.g. half stranded
						# ~ 15015ms) that an equality filter would let through,
						# skewing the mean by orders of magnitude.
						# Any >=1% marker blend classifies as high-latency; those
						# users feed the *_with_high aggregate + the frac fields,
						# never the headline mean.
						_hi_cut = 200.0 + 0.01 * (NO_ROUTE_LATENCY - 200.0)
						_is_high = (perf2 >= _hi_cut)
						# ALL-USERS bucket tuples (wrapper_eval._all_users_bucket_tuples)
						# name their bucket: 'congested' (routed on an overloaded link)
						# and 'noroute' (no path at all) are DISJOINT there; the legacy
						# per-ug tuples mark both with the NO_ROUTE sentinel
						_bucket = ug[1] if (isinstance(ug, tuple) and len(ug) == 2 and ug[0] == '__all_users__') else None
						if not _is_high:
							avg_ret.append((perf1-perf2,vol))
							abs_ret.append((perf2, vol))
							this_diffs.append(perf1-perf2)
							this_vols.append(vol)
						else:
							vol_high_latency += vol
							with_high_extra.append((perf1-perf2, vol))
							if _bucket is not None:
								if _bucket == 'noroute':
									vol_no_route += vol
							elif perf2 == NO_ROUTE_LATENCY:
								vol_no_route += vol
						if _bucket is not None:
							if _bucket == 'congested':
								vol_congested += vol
								this_sim_total_volume_congested += vol
						elif perf2 == NO_ROUTE_LATENCY:
							vol_congested += vol
							this_sim_total_volume_congested += vol
							perf2=perf2*100
						all_vol += vol
						if diff > maxd:
							maxd=diff
						if diff < mind:
							mind=diff
					ret.append((perf1-perf2, vol))

				### Store the fraction of users that DONT satisfy a latency objective
				this_sim_fraction_volume_congested = this_sim_total_volume_congested / (this_sim_total_volume + .0000001)
				try:
					this_x,this_cdf_x = get_cdf_xy(list(zip(this_diffs,this_vols)), weighted=True)
					for lat_threshold in interesting_latency_suboptimalities:
						xi = np.argmin(np.abs(this_x-lat_threshold))
						threshold_stats[ri][lat_threshold] = (1-this_sim_fraction_volume_congested) * this_cdf_x[xi] + this_sim_fraction_volume_congested
				except IndexError: # no good data
					for lat_threshold in interesting_latency_suboptimalities:
						threshold_stats[ri][lat_threshold] = this_sim_fraction_volume_congested ## all users are within the latency

				


			x=np.linspace(mind,maxd,num=200)
			if vol_congested > 0:
				x[0] = -1*100*NO_ROUTE_LATENCY

			try:
				avg_latency_difference = np.average([el[0] for el in avg_ret], weights=[el[1] for el in avg_ret])
			except ZeroDivisionError:
				print("Problem doing {} {}".format(k,solution))
				# NaN, not NO_ROUTE_LATENCY: injecting the marker as a STAT
				# would put 30000 into downstream averages/plots. NaN renders
				# as a gap.
				avg_latency_difference = float('nan')
			try:
				avg_latency_difference_with_high = np.average(
					[el[0] for el in avg_ret + with_high_extra],
					weights=[el[1] for el in avg_ret + with_high_extra])
			except ZeroDivisionError:
				avg_latency_difference_with_high = float('nan')
			# the paper's dynamic-failover column is the ABSOLUTE
			# average latency under ingress failure (comparable to the static
			# failover group's failure latency), not the difference to optimal.
			try:
			  avg_latency_under_failure = np.average([el[0] for el in abs_ret], weights=[el[1] for el in abs_ret])
			except ZeroDivisionError:
			  avg_latency_under_failure = float('nan')
			print("Average latency difference {},{}: {}".format(solution, k, avg_latency_difference))
			print("{} pct. volume congested".format(round(100 * vol_congested / (actually_all_vol + .00001), 2)))
			print("{} pct. optimally congested, all volume: {}".format(round(100 * vol_best_case_congested / (actually_all_vol+.00001), 2), actually_all_vol))

			return ret, x, {
				'avg_latency_difference': avg_latency_difference,
				'avg_latency_under_failure': avg_latency_under_failure,
				'avg_latency_difference_with_high': avg_latency_difference_with_high,
				'frac_vol_congested': vol_congested / (all_vol+.0000001), 
				'frac_vol_high_latency': vol_high_latency / (all_vol+.0000001),
				'frac_vol_no_route': vol_no_route / (all_vol+.0000001),
				'frac_vol_bestcase_congested': vol_best_case_congested / (actually_all_vol+.0000001),
			}, threshold_stats

	for solution in soln_types:
		try:
			for fam in ('popp_failures_latency_optimal_specific', 'popp_failures_latency_optimal',
						'pop_failures_latency_optimal_specific', 'pop_failures_latency_optimal'):
				_d, _x, _st, _th = get_failure_metric_arr(fam, solution)
				metrics.setdefault('stats_' + fam, {})[solution] = _st
			for ri in SIM_INDS_TO_PLOT:
				for bkey, skey in (('bisect_critical_flash', 'stats_resilience_to_congestion'),
								   ('bisect_critical_diurnal', 'stats_diurnal')):
					_b = (metrics.get(bkey) or {}).get(ri, {}).get(solution)
					metrics[skey][solution][ri] = float(_b) if _b is not None else float('nan')
		except Exception:
			import traceback
			traceback.print_exc()
			continue

	return metrics
