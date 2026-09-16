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
# eval phase RAM/timing markers. LAZY import: a top-level
# 'from sparse_advertisements_v3 import _log_mem' here fires the
# circular-import chain early and the later star-import then sees a
# partially-initialized module (get_random_deployment NameError).


def _log_mem(*a, **k):
	from core.sparse_advertisements_v3 import _log_mem as _f
	return _f(*a, **k)
from evaluations.wrapper_eval import *
from evaluations.objectives import objective_hooks
from core.solve_lp_assignment import *

import pickle, numpy as np, copy, itertools, time
from core.sparse_advertisements_v3 import *


def _release_memory(label=""):
	"""Force GC + return freed heap pages back to the OS.

	Python's per-strategy peak memory in the failure-eval phase is ~2 GB
	even with light_result stripping, but glibc malloc doesn't return
	freed pages to the OS by default. Across 6 strategies that is enough
	monotonic RSS growth to exhaust memory on large deployments.
	"""
	import gc
	gc.collect()
	try:
		import ctypes
		ctypes.CDLL("libc.so.6").malloc_trim(0)
	except (OSError, AttributeError):
		# macOS / non-glibc: malloc_trim isn't available. gc.collect()
		# alone is still useful (it forces refcount cycles to be reaped).
		pass
	if label:
		try:
			import resource
			import sys as _sys
			raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
			# Linux: ru_maxrss is KB. macOS: ru_maxrss is bytes.
			if _sys.platform == 'darwin':
				rss_gb = raw / (1024.0 ** 3)
			else:
				rss_gb = raw / (1024.0 ** 2)
			print(f"[mem-release] {label}: peak RSS ~ {rss_gb:.2f} GB")
		except Exception:
			pass


def evaluate_all_metrics(dpsize, port, save_run_dir=None, **kwargs):
	# for each deployment, get different advertisement strategies
	# look at latency under popp and link failures compared to optimal
	# sparse should be simultaneously better in both normal and failure scenarios

	### save_run_dir can be None (just start from scratch), single directory (in which case nsim must be 1), or list of directories of length
	### nsim, some of which may be None 

	metrics = {}

	### scale individual metro/thing volume
	X_vals = np.linspace(10,500,num=20)#[10,40,80,100,130,150,180,200,210,220,250]#[10,20,30,40,50,60,70,80,90,100]
	### overprovisioning factor (1.3 = 30%)
	Y_vals = [1.1]   # flash-crowd capacities at the default 1.1 headroom, same as diurnal/MLU

	wm = None
	sas = None

	performance_metrics_fn = kwargs.get('use_performance_metrics_fn', global_performance_metrics_fn(dpsize))
	# SCULPTOR_SOLN_TYPES: comma list overriding the default strategy set.
	# Lets a run solve sparse-only without paying for the baselines + their
	# evals.
	_env_solns = [t for t in os.environ.get('SCULPTOR_SOLN_TYPES', '').split(',') if t]
	soln_types = kwargs.get('soln_types', _env_solns or global_soln_types)
	if 'soln_types' in kwargs:
		del kwargs['soln_types']

	## Format save_run_dirs
	N_TO_SIM = kwargs.get('nsim',1)
	if N_TO_SIM > 1:
		if save_run_dir is not None:
			assert type(save_run_dir) == list and len(save_run_dir) == N_TO_SIM
			save_run_dirs = save_run_dir
		else:
			save_run_dirs = [None for _ in range(N_TO_SIM)]
	else:
		save_run_dirs = [save_run_dir]

	metrics = copy.deepcopy(default_metrics)
	if os.path.exists(performance_metrics_fn):
		metrics = pickle.load(open(performance_metrics_fn,'rb'))
	for k in list(metrics):
		if k not in default_metrics:
			del metrics[k]
	for k in default_metrics:
		if k not in metrics:
			print(k)
			metrics[k] = copy.deepcopy(default_metrics[k])
		for i in range(N_TO_SIM):
			for k in metrics:
				if i not in metrics[k]:# and i in default_metrics[k]:
					print("{} {}".format(k, i))
					metrics[k][i] = copy.deepcopy(default_metrics[k][0])
	try:
		for random_iter in range(N_TO_SIM):
			try:
				if save_run_dirs[random_iter] is not None: ## we want to hotstart on a save run dir and continue training
					raise TypeError
				_cr = metrics['compare_rets'][random_iter]
				_cr['n_advs'] ## if this field is populated, we've already computed this iteration's solution
				# ...unless a REQUIRED strategy (SCULPTOR_REQUIRE_SOLNS) failed
				# in that compare: n_advs is populated even then, and a resume
				# would skip straight to eval and abort on the missing
				# solution. A sim whose required strategies failed is NOT
				# computed: re-solve it. Test adv PRESENCE, not the
				# failed_strategies bookkeeping: the per-strategy checkpoints
				# that survive an abort predate it (failed_strategies can be
				# None while adv_solns['sparse'] == []).
				_req_resume = [x.strip() for x in os.environ.get(
					'SCULPTOR_REQUIRE_SOLNS', '').split(',') if x.strip()]
				_advs_stored = _cr.get('adv_solns') or {}
				_missing_req = [x for x in _req_resume if not _advs_stored.get(x)]
				if _missing_req:
					print('[resume] sim {}: required strategy(ies) {} have NO stored '
						  'advertisement -- re-solving this deployment instead of '
						  'reusing it'.format(random_iter, _missing_req), flush=True)
					raise KeyError('required strategies missing from stored compare')
				continue
			except (TypeError, KeyError):
				# TypeError: hotstart requested, or compare_rets slot is None.
				# KeyError: n_advs absent (e.g. cleared to force a re-solve)
				# -- either way this sim is NOT computed: solve it.
				pass
			print("-----Deployment number = {} -------".format(random_iter))
			_log_mem('eval_solve_strategies', ri=random_iter)
			if save_run_dirs[random_iter] is not None:
				print("Loading from hotstart dir")
				deployment = pickle.load(open(os.path.join(RUN_DIR, save_run_dirs[random_iter], 'state-0.pkl'), 'rb'))['deployment']
				deployment['port'] = port
			elif kwargs.get('prefix_deployment') is not None:
				print("Prefixing deployment")
				deployment = kwargs.get('prefix_deployment')
				deployment['port'] = port
			else:
				# SCULPTOR_EVAL_SEED: pin the per-sim deployments across runs
				# (so, e.g., every objective's cell sees identical deployments)
				# by driving SCULPTOR_DEPLOYMENT_SEED, which reseeds INSIDE
				# get_random_deployment and is therefore immune to upstream
				# RNG drift (a top-level np.random.seed is not: runs consume
				# different amounts of RNG before each draw). Seed varies per
				# sim AND per attempt: the <20-popps filter below redraws, and
				# a fixed seed would redraw the same rejected deployment
				# forever.
				_es = os.environ.get('SCULPTOR_EVAL_SEED')
				_attempt = 0
				while True:
					try:
						if _es:
							os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(
								int(_es) + 1000 * random_iter + _attempt)
						_attempt += 1
						deployment = get_random_deployment(dpsize, **kwargs)
						deployment['port'] = port
						if len(deployment['popps']) < 20:
							continue
						break
					except:
						## It could be that this function fails because our random PoP selection isn't great
						## Just keep trying and it will eventually work
						import traceback
						traceback.print_exc()
			metrics['deployment'][random_iter] = deployment

			n_prefixes = kwargs.get('n_prefixes', deployment_to_prefixes(deployment))
	
			sas = Sparse_Advertisement_Eval(deployment, verbose=True,
				lambduh=lambduh,with_capacity=capacity,explore=DEFAULT_EXPLORE, 
				using_resilience_benefit=(os.environ.get('SCULPTOR_USE_RESILIENCE','1')=='1'), gamma=gamma, n_prefixes=n_prefixes,
				save_run_dir=save_run_dirs[random_iter],
				generic_objective=kwargs.get('generic_objective',
					os.environ.get('SCULPTOR_GENERIC_OBJECTIVE', 'avg_latency')))

			metrics['settings'][random_iter] = sas.get_init_kwa()
			if wm is None:
				wm = Worker_Manager(sas.get_init_kwa(), deployment)
				# Adaptive resize: start with SCULPTOR_N_WORKERS_DURING_PARALLEL
				# workers if set, so the concurrent parallel-strategy
				# subprocesses (painter etc.) launched by
				# compare_different_solutions face less Ray-side contention.
				# After those subprocesses finish, a watcher thread requests
				# ramp-up to the SCULPTOR_N_WORKERS target via
				# wm.request_add_workers, applied at the next sparse iter
				# boundary via wm.process_pending_resize.
				_dp_env = os.environ.get('SCULPTOR_N_WORKERS_DURING_PARALLEL')
				_dp_initial = None
				if _dp_env is not None:
					try:
						_dp_initial = int(_dp_env)
					except ValueError:
						print("WARNING: SCULPTOR_N_WORKERS_DURING_PARALLEL={!r} is not an int; ignoring".format(_dp_env))
				wm.start_workers(n_workers_override=_dp_initial)
			sas.set_worker_manager(wm)
			sas.update_deployment(deployment)
			### Solve the problem for each type of solution (sparse, painter, etc...)
			# Per-strategy checkpoint: pickle the metrics-so-far after every
			# solution_type completes, so a crash in (e.g.) painter doesn't
			# lose the SCULPTOR advertisement we already computed. The
			# closure captures `metrics` from the outer scope; we stash the
			# partial compare_rets onto it so downstream eval phases that
			# read metrics['compare_rets'][random_iter] see what's been
			# done so far.
			def _on_strategy_complete(solution_type, partial_metrics):
				metrics['compare_rets'][random_iter] = partial_metrics
				try:
					pickle.dump(metrics, open(performance_metrics_fn, 'wb'))
					print("[ckpt] saved metrics after strategy={} → {}".format(
						solution_type, performance_metrics_fn))
				except Exception:
					import traceback
					traceback.print_exc()
			ret = sas.compare_different_solutions(n_run=1, verbose=True,
				 dont_update_deployment=True, soln_types=soln_types,
				 on_strategy_complete=_on_strategy_complete, **kwargs)
			metrics['compare_rets'][random_iter] = ret
			metrics['save_run_dir'][random_iter] = sas.sas.save_run_dir # sparse's save run dir
			ug_vols = sas.ug_to_vol
			metrics['ug_to_vol'][random_iter] = sas.ug_vols
			metrics['best_latencies'][random_iter] = copy.copy(sas.best_lats_by_ug)
			for solution in soln_types:
				try:
					adv = ret['adv_solns'][solution][0]
				except:
					print("No solution for {}".format(solution))
					continue
				pre_lats_by_ug = sas.solve_lp_with_failure_catch(adv)['lats_by_ug']

				metrics['adv'][random_iter][solution] = adv
				metrics['latencies'][random_iter][solution] = pre_lats_by_ug

			pickle.dump(metrics, open(performance_metrics_fn,'wb'))

	except:
		import traceback
		traceback.print_exc()

	# Drop the driver-side LP solution cache between phases. The eval LPs
	# don't reuse keys across phases (each scenario has a unique cache_rep),
	# so the cache only accumulates memory -- enough to exhaust memory on
	# large deployments if left to grow across the eval phases. See
	# clear_lp_caches docstring in optimal_adv_wrapper.
	if sas is not None:
		sas.clear_lp_caches()

	# ---- objective-dependent half -------------------------------------
	# The failure/diurnal/flash-crowd phases and the comparison panels are
	# all written against latency in ms weighted by UG volume; run after an
	# MLU or priority optimisation they would produce numbers that look
	# valid and mean nothing. objective_hooks routes to the right suite.
	# SCULPTOR_REQUIRE_SOLNS is enforced at EVAL time too: the solve-time
	# guard is bypassed when a stale pickle resume-skips or a swallowed
	# exception jumps the strategy loop, and a cell would otherwise "pass"
	# its banner with every sparse metric None. A required solution missing
	# HERE is the same failure one phase later.
	_req = [x for x in os.environ.get('SCULPTOR_REQUIRE_SOLNS', '').split(',')
			if x]
	if _req:
		for _ri in range(N_TO_SIM):
			_cr = (metrics.get('compare_rets') or {}).get(_ri) or {}
			_missing = [s for s in _req
						if not (_cr.get('adv_solns') or {}).get(s)]
			if _missing:
				print('!' * 72)
				print('[FATAL] required solution(s) {} missing at eval time '
					  '(sim {}) -- aborting instead of emitting a sparse-less '
					  'comparison.'.format(_missing, _ri))
				print('!' * 72)
				raise SystemExit(43)
	objective = objective_hooks.resolve_objective(kwargs.get('generic_objective'))
	ctx = objective_hooks.EvalContext(
		sas=sas, wm=wm, metrics=metrics, soln_types=soln_types, dpsize=dpsize,
		port=port, kwargs=kwargs, N_TO_SIM=N_TO_SIM,
		performance_metrics_fn=performance_metrics_fn,
		default_metrics=default_metrics, lambduh=lambduh, gamma=gamma,
		capacity=capacity, X_vals=X_vals, Y_vals=Y_vals, objective=objective)
	# valid_iters and save_fig_fn are derived inside the suite (from
	# SIM_INDS_TO_PLOT and kwargs respectively), so they are not passed here.
	hooks = objective_hooks.for_objective(objective)
	print('[eval] objective={} -> {}'.format(objective, hooks.__name__))
	metrics = hooks.run(ctx) or metrics
	# Persist what the hook scored. The latency suite checkpoints
	# internally, but the thin objective modules (mlu, site-cost,
	# frac-beyond) only mutate ctx.metrics in memory -- without this dump
	# their *_by_strategy keys would never reach the pickle and the paper
	# table would read '-' for every cell.
	try:
		pickle.dump(metrics, open(performance_metrics_fn, 'wb'))
		print("[ckpt] saved metrics after objective hook -> {}".format(
			performance_metrics_fn))
	except Exception:
		import traceback
		traceback.print_exc()

	return metrics

if __name__ == "__main__":
	import argparse
	parser = argparse.ArgumentParser()
	parser.add_argument("--save_run_dir", default=None)
	parser.add_argument("--use_cache_deployment", action='store_true', default=False)
	parser.add_argument("--dpsize", default=None, required=True)
	# --port is vestigial under Ray -- nothing binds it. Optional; kept
	# only because deployment dicts carry the field.
	parser.add_argument("--port", default=DEFAULT_PORT, type=int)
	# --objective selects the generic objective (default avg_latency); the
	# SCULPTOR_GENERIC_OBJECTIVE env var is honoured too, for worker
	# subprocesses.
	parser.add_argument("--objective", default=None,
		help="generic objective (avg_latency, per_site_cost, max_util, "
			 "frac_beyond_optimal, ...). Extension objectives need "
			 "SCULPTOR_XOBJS=1.")
	args = parser.parse_args()
	if args.objective:
		os.environ['SCULPTOR_GENERIC_OBJECTIVE'] = args.objective

	port = int(args.port)

	np.random.seed(31415)
	if args.save_run_dir is not None:
		## we could specify an array of hotstart dirs otherwise, but that's a task for another day
		assert N_TO_SIM == 1
		evaluate_all_metrics(args.dpsize, int(port), save_run_dir=args.save_run_dir)
	elif args.use_cache_deployment:
		deployment = pickle.load(open(global_performance_metrics_fn(dpsize), 'rb'))['deployment'][0]
		evaluate_all_metrics(args.dpsize, int(port), prefix_deployment=deployment)
	else:
		evaluate_all_metrics(args.dpsize, int(port))


		
