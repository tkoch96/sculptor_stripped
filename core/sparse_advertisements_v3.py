"""SCULPTOR: SGD-based BGP advertisement optimization.

This is the core of the codebase. The class hierarchy:

    Optimal_Adv_Wrapper                 (optimal_adv_wrapper.py)
      └─ Sparse_Advertisement_Wrapper   (this file, ~line 100)
            ├─ Sparse_Advertisement_Solver  (this file, ~line 920) — SGD
            └─ Sparse_Advertisement_Eval    (this file, near end) — eval entry

`Sparse_Advertisement_Eval` is the public entry-point used by drivers
(`eval_all_solution_types.evaluate_all_metrics`, `experiments.run_objective`).
It instantiates a `Sparse_Advertisement_Solver`, calls `compare_different_solutions`
to run sparse + the baseline strategies (painter, anyopt, anycast, etc.),
and exposes the solved advertisement matrices to downstream eval phases.

`compare_different_solutions` (line ~760) is the orchestrator: launches
non-sparse strategies in a `ProcessPoolExecutor` (so they run
concurrently with sparse), then runs sparse in the main process backed
by the Ray actor pool managed by `Worker_Manager`.

`Sparse_Advertisement_Solver.solve()` is the training loop (line ~2230).
Each iter: gradient probe → SGD step (with momentum, optional proximal
L1) → measure ingresses on changed prefixes → optional max-info probe →
stop-tracker check. Saves `state-N.pkl` checkpoints every 5 iters under
`runs/<ts>-<dpsize>-sparse/` so a crashed run can hot-start.

Hot loops to know about:
  - Gradient probing fan-out: `latency_benefit_fn` (line ~360) builds
    per-worker message lists and calls `wm.send_receive_messages_workers`
  - Adaptive worker resize: `Worker_Manager.process_pending_resize` is
    called at the top of each training iter (line ~2300); a watcher
    thread armed in `compare_different_solutions` triggers ramp-up
    when concurrent parallel strategies finish

See README.md "Architecture overview" for the bigger picture.
"""

# run-as-script bootstrap: this module lives in a package now,
# so put the repo root on sys.path before importing siblings.
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import copy, time, numpy as np, itertools, pickle, warnings, tqdm, glob
import core.gpshim as gp  # gurobipy-subset facade; SCULPTOR_LP_BACKEND=gurobi(default)|highs
from subprocess import call, check_output
import concurrent.futures
import multiprocessing as _mp
import os as _os
import threading as _threading
np.setbufsize(262144*8)

# Memory instrumentation. Linux-only (reads /proc); silent on macOS. Gated by
# SCULPTOR_LOG_MEM (default ON) so this is opt-out for local debugging.
def _log_mem(tag, **extra):
	if _os.environ.get('SCULPTOR_LOG_MEM', '1') == '0':
		return
	rss_kb = vms_kb = peak_kb = sys_avail_kb = -1
	try:
		with open('/proc/self/status', 'r') as f:
			for line in f:
				if line.startswith('VmRSS:'):    rss_kb    = int(line.split()[1])
				elif line.startswith('VmSize:'): vms_kb    = int(line.split()[1])
				elif line.startswith('VmPeak:'): peak_kb   = int(line.split()[1])
		with open('/proc/meminfo', 'r') as f:
			for line in f:
				if line.startswith('MemAvailable:'):
					sys_avail_kb = int(line.split()[1]); break
	except (FileNotFoundError, PermissionError):
		return
	# shm (Ray plasma object store lives here) + aggregate worker RSS:
	# a leak in the object store or the workers shows up as falling SYSTEM
	# memory with a FLAT driver RSS, so these two columns cover the blind
	# spot that the driver-only counters leave.
	shm_used_kb = workers_rss_kb = -1
	try:
		_st = _os.statvfs('/dev/shm')
		shm_used_kb = (_st.f_blocks - _st.f_bavail) * _st.f_frsize // 1024
	except (OSError, AttributeError):
		pass
	try:
		import subprocess as _sp
		_out = _sp.run(['bash', '-c',
			"ps -o rss= $(pgrep -f _LocalPathDistribution | head -70) 2>/dev/null | awk '{s+=$1} END{print s+0}'"],
			capture_output=True, text=True, timeout=10)
		workers_rss_kb = int(_out.stdout.strip() or -1)
	except Exception:
		pass
	bits = [f'tag={tag}',
	        f'rss_mb={rss_kb//1024}',
	        f'vms_mb={vms_kb//1024}',
	        f'peak_mb={peak_kb//1024}',
	        f'sys_avail_mb={sys_avail_kb//1024}',
	        f'shm_mb={shm_used_kb//1024}',
	        f'workers_rss_mb={workers_rss_kb//1024}',
	        f'pid={_os.getpid()}',
	        f't={time.time():.2f}']
	for k, v in extra.items():
		bits.append(f'{k}={v}')
	print('[mem] ' + ' '.join(bits), flush=True)
np.set_printoptions(precision=3)
import scipy.stats
import sys
np.set_printoptions(threshold=sys.maxsize)
from helpers.helpers import *
from helpers.constants import *
from core.painter import Painter_Adv_Solver
from core.anyopt import Anyopt_Adv_Solver
from core.optimal_adv_wrapper import Optimal_Adv_Wrapper
from core.worker_comms import Worker_Manager
from core.generic_objective import Generic_Objective


from core.deployment_setup import *


# Strategies that can run in an isolated subprocess (no Ray workers needed).
# Their solve_X methods only use local single-LP via solve_lp_assignment +
# pure-Python heuristics, so they parallelize with sparse cleanly.
#
# 'anyopt' is included even though its monte-carlo phase normally uses
# solve_lp_with_failure_catch_mp (which needs Ray workers): the mp method
# falls back to serial single-LP when worker_manager is None. Slower than
# the Ray path but lets anyopt overlap with sparse. On large deployments the
# serial Monte-Carlo cost is on the order of 100 single-LP solves -- still a
# win against sparse running for hours in the main process.
_PARALLEL_STRATEGY_NAMES = frozenset({
	'painter', 'anyopt', 'one_per_pop', 'anycast', 'random', 'one_per_peering',
})


def _read_sys_avail_mb_local():
	"""Linux-only sys-avail read for the subprocess concurrency cap.
	Returns int MB or None when /proc isn't readable (macOS, restricted
	containers)."""
	try:
		with open('/proc/meminfo', 'r') as f:
			for line in f:
				if line.startswith('MemAvailable:'):
					return int(line.split()[1]) // 1024
	except (FileNotFoundError, PermissionError):
		return None
	return None


def _max_concurrent_strategies(n_parallel_types):
	"""Cap how many strategy subprocesses run concurrently, based on
	current free system memory and a per-subprocess RSS estimate.

	Returns int >= 1. Falls back to n_parallel_types (no cap) when
	/proc/meminfo isn't readable (macOS) so local development runs aren't
	throttled artificially.
	"""
	avail_mb = _read_sys_avail_mb_local()
	if avail_mb is None:
		return n_parallel_types
	try:
		headroom_mb = int(_os.environ.get('SCULPTOR_HEAD_RAM_HEADROOM_MB', '8000'))
	except ValueError:
		headroom_mb = 8000
	try:
		per_est_mb = int(_os.environ.get('SCULPTOR_STRATEGY_RSS_ESTIMATE_MB', '8000'))
	except ValueError:
		per_est_mb = 8000
	usable = avail_mb - headroom_mb
	if usable <= 0 or per_est_mb <= 0:
		return 1
	return max(1, min(n_parallel_types, usable // per_est_mb))


def _solve_one_strategy_in_subprocess(strategy_name, deployment, init_kwa,
                                      kwargs_for_solve):
	"""Module-level worker for ProcessPoolExecutor.

	Each subprocess constructs its OWN Sparse_Advertisement_Eval without
	a worker_manager. The cheap strategies only need local LP (which uses
	in-process Gurobi via solve_lp_assignment, no Ray), so we sidestep the
	whole worker pool. Returns (strategy_name, solution_dict).
	"""
	# Defensive: never recurse into parallel mode inside a subprocess.
	_os.environ['SCULPTOR_DISABLE_PARALLEL_STRATEGIES'] = '1'

	# Bind this pid to its strategy, ONCE, on the child's first line. The
	# non-sparse strategies write [mem] markers into the same log as the
	# driver, so without this line their phase timings would be
	# unattributable (and one strategy's markers could be mistaken for
	# another's). One print is enough: every later marker carries pid=, so
	# the mapping is recoverable.
	print('[parallel] strategy={} pid={} started t={:.2f}'.format(
		strategy_name, _os.getpid(), time.time()), flush=True)

	# Re-import inside the child process to make sure we hit the module-state-
	# fresh code path. With the fork start method this is essentially a no-op
	# since the imports are inherited, but it shields against spawn fallback.
	from core.sparse_advertisements_v3 import Sparse_Advertisement_Eval

	sas = Sparse_Advertisement_Eval(deployment, **init_kwa)
	sas.update_deployment(deployment)
	# solve_X methods write into sas.solutions, which is normally initialised
	# inside compare_different_solutions; we're bypassing that here so do it
	# manually.
	sas.solutions = {}

	solve_fns = {
		'painter': sas.solve_painter,
		'anyopt': sas.solve_anyopt,
		'one_per_pop': sas.solve_one_per_pop,
		'anycast': sas.solve_anycast,
		'random': sas.solve_random,
		'one_per_peering': sas.solve_one_per_peering,
	}
	if strategy_name not in solve_fns:
		raise ValueError("strategy {} not parallelizable".format(strategy_name))

	t0 = time.time()
	solve_fns[strategy_name](**kwargs_for_solve)
	elapsed = time.time() - t0
	soln = sas.solutions[strategy_name]
	soln['_subprocess_wall'] = elapsed
	return strategy_name, soln


class Sparse_Advertisement_Wrapper(Optimal_Adv_Wrapper):
	def __init__(self, *args, init={'type':'using_objective'}, explore='bimodality',
			using_resilience_benefit=False, **kwargs):
		# consumed by this signature -> re-inject so the objective factory
		# (Optimal_Adv_Wrapper.__init__) sees it (passthrough only)
		kwargs['using_resilience_benefit'] = using_resilience_benefit
		super().__init__(*args, **kwargs)
		# (hyper-) parameters

		self.iter = 0
		# Whether we're inside the gradient / training loop. Gated by solve()
		# below; downstream LPs (driver-side _apply_capacity_headroom and the
		# worker-side persistent Gurobi) check this so SCULPTOR_CAPACITY_HEADROOM
		# only affects training, not the eval phase.
		self._in_training = False
		self.initialization = init
		self.explore = explore
		# Stop conditions: (a) hit max_n_iter, OR (b) all rolling deltas small.
		#
		# SCULPTOR_STOP_DROP_ADV_DELTA=1 drops the el[3] (rolling_adv_delta)
		# clause. The MAX over per-element adv changes is dominated by a few
		# bits oscillating near the L1-proximal threshold even at converged
		# state, so the EWMA stays above rolling_adv_eps=0.01 indefinitely.
		# Without that clause we tighten epsilon by 10x (default 0.005 -> 5e-4)
		# to compensate -- otherwise sparse stops at the edge of the epsilon
		# bound with measurable residual objective improvement still possible.
		# Empirical with the tightened threshold: sparse stops at iter ~70-100
		# (still vs MAX_ITER=200) with normal-LP quality matching the full
		# 200-iter baseline.
		# SCULPTOR_MIN_ITER: floor on training iters. The convergence clause
		# cannot fire before this iter, so a hot-started run that loaded an
		# already-converged state still trains forward to the floor. The hard
		# max_n_iter cap is unaffected. Default 0 == original behaviour.
		self._min_n_iter = int(_os.environ.get('SCULPTOR_MIN_ITER', '0') or 0)
		if _os.environ.get('SCULPTOR_STOP_DROP_ADV_DELTA', '0') == '1':
			_tight = 0.1
			self.stopping_condition = lambda el : el[0] > self.max_n_iter or (
				el[0] >= self._min_n_iter
				and el[1] < self.epsilon * _tight and np.abs(el[2]) < self.epsilon * _tight
			)
		else:
			self.stopping_condition = lambda el : el[0] > self.max_n_iter or (
				el[0] >= self._min_n_iter
				and el[3] < self.rolling_adv_eps and el[1] < self.epsilon and np.abs(el[2]) < self.epsilon)
		# SCULPTOR_STOP_RULE (default v2). The absolute-epsilon rule above
		# effectively never fires at realistic scale: absolute epsilon=.005
		# vs ~150-scale objectives leaves rolling_delta 10-150x above
		# threshold indefinitely, and the adv-delta clause never drops below
		# .01 under churn. v2 fires when ALL of: grounded (a recent real
		# measurement backs the belief), rolling_delta < REL x its own
		# initial value (scale-free), and the believed best is unimproved
		# for PATIENCE iters. SCULPTOR_STOP_RULE=stock restores the
		# absolute-epsilon lambda.
		if _os.environ.get('SCULPTOR_STOP_RULE', 'v2') == 'v2':
			# REL default 0.001 (paired with STOP_V2_INIT=honest): exit only
			# when smoothed motion is 0.1% of the run's TRUE initial motion.
			# Note: a looser REL calibrated against a sentinel-pinned initial
			# delta amounts to an accidental absolute per-iteration bar that
			# cuts slow objectives short (early-exit runs then score WORSE
			# than runs that train to the cap).
			_rel = float(_os.environ.get('SCULPTOR_STOP_V2_REL', '0.001'))
			_pat = int(_os.environ.get('SCULPTOR_STOP_V2_PATIENCE', '20'))
			def _stop_v2(el, _self=self, _rel=_rel, _pat=_pat):
				it, rd = el[0], el[1]
				if it > _self.max_n_iter:
					return True
				if it < _self._min_n_iter:
					return False
				init = getattr(_self, '_rolling_delta_init', None)
				bi = getattr(_self, '_stopv2_best_iter', None)
				if not init or bi is None:
					return False
				pm = getattr(_self, 'abl_probe_mode', None)
				if pm == 'smart':
					grounded = it >= int(getattr(_self, 'abl_probe_tconv', 0))
				elif pm == 'scheduled':
					grounded = (getattr(_self, 'abl_probes_spent', 0)
					            >= int(getattr(_self, 'abl_probe_n', 0)))
				else:
					grounded = True  # stock solver measures every iteration
				# patience also counts from the LAST MEASUREMENT: finishing
				# the probe budget early must not hasten exit -- the run must
				# stay flat for a full window AFTER its final verification,
				# not merely after its last best
				_lp = getattr(_self, '_abl_last_probe_iter', None)
				_post_ok = (_lp is None) or ((it - _lp) >= _pat)
				# TREND clause: never exit while the believed objective is
				# NET-DECLINING over the last PATIENCE iters. The run keeps
				# its FINAL advertisement (not best-seen), so local decline
				# matters even above the historical low -- best_iter patience
				# alone cannot see it. eps default 1e-3 (small but nonzero):
				# one OBJ_ROUND quantum (1e-4) of jitter per window can't
				# hold a run at the cap, but any real drift (>=0.001/20
				# iters) blocks exit.
				_teps = float(os.environ.get('SCULPTOR_STOP_V2_TREND_EPS', '0.001'))
				_tr = _self.metrics.get('abl_belief_objective') or []
				if len(_tr) > _pat:
					_trend_flat = float(_tr[-1][1]) >= float(_tr[-1 - _pat][1]) - _teps
				else:
					_trend_flat = len(_tr) > 0  # short trace: no evidence of decline
				fire = grounded and _post_ok and _trend_flat and rd < _rel * init and (it - bi) >= _pat
				if fire:
					_self.abl_exit_reason = 'stop_v2'
					print('[stop-v2] iter={} rd={:.4g} rd_init={:.4g} best_iter={} -> EARLY EXIT'.format(it, rd, init, bi), flush=True)
				return fire
			self.stopping_condition = _stop_v2
		## Whether to incorporate capacity into the objective function
		self.with_capacity = kwargs.get('with_capacity', False)
		### We might vary these functions depending on settings from time to time
		### but always aim to unify them after dev
		self.latency_benefit_fn = self.latency_benefit
		self.gradient_fn = self.gradients
		# auxiliary-term participation is OBJECTIVE policy (see
		# core/generic_objective.py); kwargs are stored passthrough-only
		self.using_resilience_benefit = using_resilience_benefit

		self.proximal = True

		self.reset_metrics()
		if self.verbose:
			print("Creating problem with {} peers, {} prefixes, {} UGs.".format(self.n_popp, self.n_prefixes, len(self.ugs)))

		## Queue up calls to individual workers
		self.lb_args_queue = []

	def get_init_kwa(self):
		kwa =  {
			'lambduh': self.lambduh, 
			'gamma': self.gamma, 
			'with_capacity': self.with_capacity,
			'verbose': False,
			'init': self.initialization,
			'explore': self.explore,
			'using_resilience_benefit': self.using_resilience_benefit,
			'n_prefixes': self.n_prefixes,
			'save_run_dir': self.save_run_dir,
		}
		# Carried in init_kwa, NOT read from the env in the actor: Ray
		# workers are pre-started by the raylet and do NOT inherit env
		# changes the driver makes after ray.init(), so SCULPTOR_MC_NUM set
		# by the driver would reach the actors as unset. init_kwa IS
		# pickled to every actor, so it is the channel that works, on one
		# node or many.
		kwa['mc_num'] = int(os.environ.get('SCULPTOR_MC_NUM', DEFAULT_MC_NUM))
		kwa['generic_objective'] = self.generic_objective.obj
		return kwa

	def reset_metrics(self):
		# For analysis
		self.metrics = {}
		for k in ['actual_nonconvex_objective', 'advertisements', 'effective_objectives', 
			'pseudo_objectives', 'grads', 'cost_grads', 'l_benefit_grads', 'res_benefit_grads',
			'path_likelihoods', 'EL_difference', 'resilience_benefit', 'latency_benefit',
			'gt_latency_benefit','gt_resilience_benefit', 'effective_gammas', 'link_utilizations', 'frac_latency_benefit_calls', 'frac_resilience_benefit_calls',
				'popp_rb_sample_probabilities']:
			self.metrics[k] = []

	def gradients(self, *args, **kwargs):
		pass


	def flush_latency_benefit_queue_generic(self, **kwargs):
		"""
			For the generic objective, it makes more sense to split jobs among workers rather than
			create smaller jobs for each worker. So, easier splitting process here.
			But we need to do a slightly custom args creation process.
		"""

		### Idea: first adv is the base, rest are deltas from the base
		### transmit the base and the deltas
		n_workers = min(self.get_n_workers(), len(self.lb_args_queue))

		for i,(a,kwa) in enumerate(self.lb_args_queue):
			kwa['job_id'] = i

		ugs = kwargs.get('ugs', None)
		is_verb = kwargs.get('verbose_workers', False)
		base_args, base_kwa = self.lb_args_queue[0]
		if ugs is not None:
			base_kwa['ugs'] = ugs
		base_kwa['verbose_workers'] = is_verb or base_kwa.get('verbose_workers',False)
		base_kwa['generic_obj'] = self.generic_objective.obj
		base_adv, = base_args

		base_adv = threshold_a(base_adv)
		base_args = (base_adv,)

		# Per-call LP kwargs from the objective (e.g. frozen_prefix's
		# per-iteration kill set). Stamped identically on EVERY job in this
		# flush so finite-difference probe pairs score against the same
		# scenario set; the worker forwards it into the LP call.
		try:
			lp_kwargs_extra = self.generic_objective.per_call_lp_kwargs(base_adv)
		except Exception as e:
			print('[flush] per_call_lp_kwargs failed ({}); shipping none'.format(e))
			lp_kwargs_extra = {}
		if lp_kwargs_extra:
			base_kwa['lp_kwargs_extra'] = lp_kwargs_extra

		all_worker_jobs_seq = split_seq(self.lb_args_queue[1:], n_workers)
		
		all_workers_jobs = [[(base_args, base_kwa)] for _ in range(n_workers)]

		for i,job_set in enumerate(all_worker_jobs_seq):
			for other_args, kwa in job_set:
				other_adv, = other_args
				other_adv = threshold_a(other_adv)
				if ugs is not None:
					kwa['ugs'] = ugs
				kwa['verbose_workers'] = is_verb or kwa.get('verbose_workers',False)
				kwa['generic_obj'] = self.generic_objective.obj
				if lp_kwargs_extra:
					kwa['lp_kwargs_extra'] = lp_kwargs_extra
				all_workers_jobs[i].append((np.where(base_adv!=other_adv), kwa))

		msgs = list([pickle.dumps(['calc_compressed_lb', subset]) for subset in all_workers_jobs])
		rets = self.worker_manager.send_receive_messages_workers(msgs, n_workers=n_workers)
		
		### just append all the jobs, in order. it's important that these things happen in order
		### since that's how we ID the job
		n_to_flush = len(self.lb_args_queue)
		ret_to_call = [None for _ in range(n_to_flush)]

		all_rets = []
		for worker_i in range(n_workers):
			# a worker that swallowed an exception returns the STRING
			# 'ERROR' -- fail with the actual message instead of a
			# cryptic list+str concat TypeError
			if isinstance(rets[worker_i], str):
				# The worker ships its full traceback back after the
				# 'ERROR' sentinel. Print it verbatim rather than
				# truncating: Ray dedups worker stdout across the Ray
				# cluster, so this is often the only surviving copy of
				# the stack that explains the failure.
				raise RuntimeError(
					'worker {} returned error for calc_compressed_lb:\n{}'.format(
						worker_i, rets[worker_i]))
			if worker_i > 0:
				all_rets = all_rets + rets[worker_i][1:]
			else: ## get the base answer from worker 0
				all_rets = all_rets + rets[worker_i]
		for adv_ret_i,ret in enumerate(all_rets):
			mean,(x,px) = ret['ans']
			ret_to_call[adv_ret_i] = (mean, (x.flatten(), px.flatten()))

		self.lb_args_queue = []
		self.get_cache()
		return ret_to_call

	def flush_latency_benefit_queue(self, **kwargs):
		return self.flush_latency_benefit_queue_generic(**kwargs)

	def latency_benefit(self, *args, **kwargs):
		self.lb_args_queue.append((copy.deepcopy(args), copy.deepcopy(kwargs)))
		if kwargs.get('retnow', False): # we want an immediate calculation
			return self.flush_latency_benefit_queue(**kwargs)[0]

	def get_gamma(self):
		return self.generic_objective.gamma_target

	def modeled_objective(self, a, **kwargs):
		return self.generic_objective.modeled_objective_value(a, **kwargs)

	def resilience_benefit(self, a, **kwargs):
		return self.generic_objective.resilience_benefit(a, **kwargs)

	def init_advertisement(self):
		print("Initializing advertisement...")
		# SCULPTOR_INIT_ADV_FILE: start from a SPECIFIC advertisement (e.g. a
		# prior run's final) instead of deriving one. Shape-checked; used
		# verbatim so a continuation run picks up exactly where the parent
		# stopped.
		_init_file = os.environ.get('SCULPTOR_INIT_ADV_FILE')
		if _init_file:
			a = np.load(_init_file)
			assert a.shape == (self.n_popp, self.n_prefixes), \
				('SCULPTOR_INIT_ADV_FILE shape {} != ({}, {})'.format(
					a.shape, self.n_popp, self.n_prefixes))
			print("[init] advertisement loaded from {} (continuation)"
				  .format(_init_file))
			return a.astype(float)
		# SCULPTOR_DEPLOYMENT_SEED also pins the initial advertisement so an A/B
		# pair starts from the same point. Offset by 1 to decorrelate from the
		# deployment-build RNG state without exposing a second env var.
		_seed = os.environ.get('SCULPTOR_DEPLOYMENT_SEED')
		if _seed is not None:
			np.random.seed(int(_seed) + 1)
		mode = self.initialization['type']
		if mode == 'random_binary':
			return np.random.randint(0,2,size=(self.n_popp, self.n_prefixes)) * 1.0
		elif mode == 'normal':
			return ADVERTISEMENT_THRESHOLD+ np.sqrt(self.initialization['var']) \
				* np.random.normal(size=(self.n_popp, self.n_prefixes))
		elif mode == 'ones':
			return np.ones((self.n_popp, self.n_prefixes))
		elif mode == 'zeros':
			return np.zeros((self.n_popp, self.n_prefixes))
		elif mode == 'uniform':
			return np.random.random(size=(self.n_popp, self.n_prefixes))
		elif mode == 'pseudo_anycast':
			a = np.zeros((self.n_popp, self.n_prefixes))
			a[:,0] = 1
			return a
		if mode == 'using_objective':
			### idea ~ 1 anycast prefix
			### 1 prefix motivated by objective
			### rest set completely randomly near .5, but with aim of lambduh * norm penalty = LB
			### expected latency benefit is roughly -1 * (MAX_LATENCY - MIN_LATENCY) / 2
			### so number of entries on should be (MAX_LATENCY - MIN_LATENCY) / 2 out of lambduh * n_popp * (n_pref - 2)
			### max of .05


			# This initialisation needs prefix 0 for anycast plus at least one
			# PoP prefix. Below that, the a[these_popps, ...] write below runs
			# off the end and IndexErrors -- which compare_different_solutions'
			# bare except swallows, so the run reports "[INCOMPLETE] sparse"
			# with no cause. Say it plainly instead.
			if self.n_prefixes < 2:
				raise ValueError(
					"n_prefixes={} is too small: init_advertisement needs "
					"prefix 0 for anycast plus at least one PoP prefix."
					.format(self.n_prefixes))

			# everything off, to start, with some jitter
			a = .35 * np.ones((self.n_popp, self.n_prefixes)) + (.2 * (np.random.uniform(size=(self.n_popp, self.n_prefixes)) - .5 ))
			a[:,0] = .55 # anycast on the first prefix
			# One prefix per PoP when the budget allows. Below n_pops + 1,
			# group PoPs round-robin over the non-anycast prefixes: same
			# total mass, prefixes just start with 2+ PoPs each.
			n_pop_prefs = min(self.n_pops, self.n_prefixes - 1)
			for i in range(self.n_pops):
				these_popps = np.array([self.popp_to_ind[popp] for popp in self.popps if popp[0] == self.pops[i]])
				a[these_popps, 1 + (i % n_pop_prefs)] = .55
			## linear decrease to the end (no spare prefixes when the
			## budget is at/below n_pops + 1 -- num=0 loops zero times)
			start_ind = min(self.n_pops + 1, self.n_prefixes)
			prob_ons = np.linspace(.05,.005,num=max(self.n_prefixes-start_ind, 0))
			for i in range(self.n_prefixes-start_ind):
				prob_on = prob_ons[i]
				is_on = np.random.random(size=(self.n_popp)) < prob_on
				a[is_on,start_ind+i] = .55
			a += .02 * (np.random.uniform(size=a.shape) - .5) # noise
			print("Done Initializing")
			print("Initial numbers of popps on per prefix.")
			print(np.sum(threshold_a(a),axis=0))

			# self.solve_lp_assignment(threshold_a(a))
			return a
		else:
			raise ValueError("Adv init {} not recognized.".format(mode))

class Sparse_Advertisement_Eval(Sparse_Advertisement_Wrapper):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)

	def solve_anycast(self, verbose=True, **kwargs):


		## Simple anycast
		anycast_advertisement = np.zeros((self.n_popp, self.n_prefixes))
		anycast_advertisement[:,0] = 1

		optimization_advertisement_representation = {}
		for poppi,prefi in zip(*np.where(threshold_a(anycast_advertisement))):
			optimization_advertisement_representation[self.popps[poppi], prefi] = None

		self.solutions['anycast'] = {
			'objective': self.measured_objective(anycast_advertisement),
			'advertisement': anycast_advertisement,
			'advertisement_representation': optimization_advertisement_representation,
			'latency_benefit':  self.get_ground_truth_latency_benefit(anycast_advertisement),
			'prefix_cost': self.prefix_cost(anycast_advertisement),
			'norm_penalty': self.advertisement_cost(anycast_advertisement),
			'n_advs': 1,
		}


		return "ok"

	def solve_one_per_peering(self, **kwargs):
		## One per peering
		one_per_peering_adv = np.eye(self.n_popps)
		optimization_advertisement_representation = {}
		for poppi,prefi in zip(*np.where(threshold_a(one_per_peering_adv))):
			optimization_advertisement_representation[self.popps[poppi], prefi] = None
		self.solutions['one_per_peering'] = {
			'objective': self.measured_objective(one_per_peering_adv),
			'advertisement': one_per_peering_adv,
			'latency_benefit':  self.get_ground_truth_latency_benefit(one_per_peering_adv),
			'prefix_cost': self.prefix_cost(one_per_peering_adv),
			'norm_penalty': self.advertisement_cost(one_per_peering_adv),
			'advertisement_representation': optimization_advertisement_representation,
			'n_advs': 1,
		}

		return "ok"

	def solve_random(self, verbose=True, **kwargs):
		# To get the random solution, try every possible combination of advertisements
		# Not possible for problems that are too large
		n_arr = self.n_popp * self.n_prefixes
		logn_possibilities = n_arr
		all_as = []
		
		n_possibilities = int(10)
		objs = np.zeros((n_possibilities,))
		actual_objs = np.zeros((n_possibilities,))
		vcpy = copy.copy(self.verbose)
		self.verbose = False

		for i in tqdm.tqdm(range(n_possibilities), desc="Finding a decent random solution."):
			a = np.random.randint(0,high=2,size=(self.n_popp,self.n_prefixes))
			objs[i] = self.measured_objective(a)
			actual_objs[i] = self.actual_nonconvex_objective(a)
			all_as.append(copy.deepcopy(a))
		self.verbose = vcpy

		# Approx according to L1 norm
		random_objective = np.min(objs)
		approx_random_adv = all_as[np.argmin(objs)].reshape(self.n_popp, self.n_prefixes)

		# Actual
		actual_random_objective = np.min(actual_objs)
		l0_random_adv = all_as[np.argmin(actual_objs)].reshape(self.n_popp, self.n_prefixes)

		self.solutions['random'] = {
			'objective': random_objective,
			'advertisement': approx_random_adv,
			'latency_benefit':  self.get_ground_truth_latency_benefit(approx_random_adv),
			'prefix_cost': self.prefix_cost(approx_random_adv),
			'norm_penalty': self.advertisement_cost(approx_random_adv),
			'n_advs': 1,
		}

		return "ok"

	def solve_anyopt(self, **kwargs):
		deployment = self.output_deployment()
		self.anyopt = Anyopt_Adv_Solver(deployment, **self.get_init_kwa())
		self.anyopt.set_worker_manager(self.get_worker_manager())
		self.anyopt.solve()

		anyopt_adv = self.anyopt.advs
		anyopt_obj = self.measured_objective(anyopt_adv)

		self.solutions['anyopt'] = {
			'objective': anyopt_obj,
			'advertisement': anyopt_adv,
			'latency_benefit':  self.get_ground_truth_latency_benefit(anyopt_adv),
			'prefix_cost': self.prefix_cost(anyopt_adv),
			'norm_penalty': self.advertisement_cost(anyopt_adv),
			'advertisement_representation': self.anyopt.optimization_advertisement_representation,
			'n_advs': self.anyopt.path_measures,
		}
		self.clear_caches()

	def solve_sparse(self, **kwargs):
		deployment = self.output_deployment()
		self.sas = Sparse_Advertisement_Solver(deployment, **self.get_init_kwa())
		self.sas.set_worker_manager(self.get_worker_manager())
		self.sas.compute_one_per_peering_solution()

		try:
			self.sas.painter_solution = self.solutions['painter']
		except KeyError:
			pass
		self.sas.verbose=True
		self.sas.solve(**kwargs)
		final_adv = self.sas.optimization_advertisement
		self.sas.reset_metrics()
		self.sas.metrics['advertisements'].append(final_adv)


		sparse_adv = threshold_a(final_adv)
		sparse_objective = self.sas.measured_objective(sparse_adv)
		print("In outer LB {}".format(self.sas.get_ground_truth_latency_benefit(sparse_adv)))
		self.solutions['sparse'] = {
			'objective': sparse_objective,
			'latency_benefit':  self.sas.get_ground_truth_latency_benefit(sparse_adv),
			'norm_penalty': self.sas.advertisement_cost(sparse_adv),
			'prefix_cost': self.sas.prefix_cost(sparse_adv),
			'advertisement': sparse_adv,
			'advertisement_representation': self.sas.optimization_advertisement_representation,
			'n_advs': self.sas.path_measures,
		}

		self.clear_caches()

	def solve_one_per_pop(self, **kwargs):
		# Solve for the one per pop solution
		deployment = self.output_deployment()
		self.one_per_pop = Painter_Adv_Solver(deployment, **self.get_init_kwa())
		self.one_per_pop.set_worker_manager(self.get_worker_manager())

		self.one_per_pop.one_per_pop()
		one_per_pop_adv = self.one_per_pop.painter_advs_to_sparse_advs(self.one_per_pop.advs)
		one_per_pop_obj = self.one_per_pop.measured_objective(one_per_pop_adv)
		self.solutions['one_per_pop'] = {
			'objective': one_per_pop_obj,
			'latency_benefit':  self.one_per_pop.get_ground_truth_latency_benefit(one_per_pop_adv),
			'norm_penalty': self.one_per_pop.advertisement_cost(one_per_pop_adv),
			'prefix_cost': self.one_per_pop.prefix_cost(one_per_pop_adv),
			'advertisement': one_per_pop_adv,
			'advertisement_representation': self.one_per_pop.optimization_advertisement_representation,
			'n_advs': 1,
		}

		self.clear_caches()

	def solve_painter(self, **kwargs):
		## Solve for the painter solution
		# painter is an improvement over anycast, so it has one less prefix to work with
		# and its assumed the first column will be anycast
		deployment = self.output_deployment()
		self.painter = Painter_Adv_Solver(deployment, **self.get_init_kwa())
		self.painter.set_worker_manager(self.get_worker_manager())

		self.painter.painter_v5(cd=5000)
		painter_adv = self.painter.painter_advs_to_sparse_advs(self.painter.advs)
		print('doing painter')
		painter_obj = self.painter.measured_objective(painter_adv)

		self.solutions['painter'] = {
			'objective': painter_obj,
			'latency_benefit':  self.painter.get_ground_truth_latency_benefit(painter_adv),
			'norm_penalty': self.painter.advertisement_cost(painter_adv),
			'prefix_cost': self.painter.prefix_cost(painter_adv),
			'advertisement': painter_adv,
			'advertisement_representation': self.painter.optimization_advertisement_representation,
			'n_advs': self.painter.path_measures,
		}

		self.clear_caches()

	def painter_objective(self, a, **kwargs):
		## Improvement over anycast
		user_latencies = self.get_ground_truth_user_latencies(a, **kwargs)
		improves = np.array([self.ug_anycast_perfs[ug] - user_latencies[self.ug_to_ind[ug]] for \
			ug in self.ugs])
		mean_improve = np.sum(improves * self.ug_vols) / np.sum(self.ug_vols)
		return -1 * mean_improve

	def anyopt_objective(self, a):
		## Latency benefit
		return -1 * self.get_ground_truth_latency_benefit(a)

	def compare_different_solutions(self, **kwargs):
		verbose = kwargs.get('verbose', True)

		if kwargs.get('soln_types') is not None:
			solution_types = kwargs.get('soln_types')
		else:
			solution_types = ['sparse', 'anyopt', 'painter', 'one_per_pop', 'anycast', 'random', 'one_per_peering']
		metrics = {
			'sparse_objective_vals': {k:[] for k in solution_types},
			'painter_objective_vals': {k:[] for k in solution_types},
			'anyopt_objective_vals': {k:[] for k in solution_types},
			'normalized_sparse_benefit': {k:[] for k in solution_types},
			'latency_benefits': {k: [] for k in solution_types},
			'norm_penalties': {k: [] for k in solution_types},
			'prefix_cost': {k: [] for k in solution_types},
			'objective_diffs': {k:[] for k in solution_types},
			'latency_benefit_diffs': {k:[]for k in solution_types},
			'n_advs': {k:[] for k in solution_types},
			'adv_solns': {k:[] for k in solution_types},
			'adv_representation_solns': {k:[] for k in solution_types},
			'max_sparse_benefits': [],
			'max_painter_benefits': [],
		}
		solve_fns = {'sparse': self.solve_sparse, 'painter': self.solve_painter, 'anyopt': self.solve_anyopt,
			'one_per_pop': self.solve_one_per_pop, 'anycast': self.solve_anycast, 'random': self.solve_random,
			'one_per_peering': self.solve_one_per_peering,}
		self.solutions = {}
		# Strategies that raised even after worker-pool recovery. Recorded so
		# the run never silently claims success while dropping comparison/eval
		# data.
		self._failed_strategies = []
		# Optional callback to checkpoint partial results after each strategy
		# completes (e.g. so a crash during painter doesn't lose the already-
		# computed SCULPTOR advertisement). Receives (solution_type, metrics).
		on_strategy_complete = kwargs.get('on_strategy_complete', None)

		# Parallelism gate. When enabled (default), each non-sparse strategy
		# runs in an isolated subprocess concurrently with sparse.
		# Cheap strategies don't need Ray workers -- they only use local
		# single-LP solves via solve_lp_assignment. Disable via env var or
		# kwargs for serial behavior (e.g. for debugging).
		parallel_enabled = (
			self.simulated  # subprocess path is only validated for simulated mode
			and not _os.environ.get('SCULPTOR_DISABLE_PARALLEL_STRATEGIES')
			and not kwargs.get('disable_parallel_strategies', False)
		)

		def _record_simulated(solution_type, soln):
			"""Pull the per-strategy fields from a solution dict into metrics."""
			metrics['sparse_objective_vals'][solution_type].append(soln['objective'])
			metrics['n_advs'][solution_type].append(soln.get('n_advs', 1))
			metrics['adv_solns'][solution_type].append(soln['advertisement'])
			metrics['latency_benefits'][solution_type].append(soln['latency_benefit'])
			metrics['norm_penalties'][solution_type].append(soln['norm_penalty'])
			metrics['prefix_cost'][solution_type].append(soln['prefix_cost'])
			adv = soln['advertisement']
			# These two metrics need a working SAS to compute (they call
			# get_ground_truth_user_latencies / get_ground_truth_latency_benefit
			# on the *main-process* SAS, which has the deployment loaded).
			metrics['painter_objective_vals'][solution_type].append(self.painter_objective(adv))
			metrics['anyopt_objective_vals'][solution_type].append(self.anyopt_objective(adv))


		_record = _record_simulated

		def _fire_callback(solution_type):
			if on_strategy_complete is None: return
			try:
				on_strategy_complete(solution_type, metrics)
			except Exception:
				import traceback
				traceback.print_exc()

		for i in range(kwargs.get('n_run', 50)):
			if verbose:
				print("Comparing different solutions iteration {}".format(i))

			# Partition: serial-in-main runs anything that needs Ray workers
			# (sparse), plus everything in non-simulated mode (which we haven't
			# validated subprocess-safe yet). Parallel-in-subprocess gets the
			# cheap strategies in simulated mode.
			if parallel_enabled:
				serial_types = [s for s in solution_types if s not in _PARALLEL_STRATEGY_NAMES]
				parallel_types = [s for s in solution_types if s in _PARALLEL_STRATEGY_NAMES]
			else:
				serial_types = list(solution_types)
				parallel_types = []

			# Launch parallel subprocesses BEFORE sparse so they run truly
			# concurrently with the main-process sparse solve.
			executor = None
			futures = {}
			if parallel_types:
				ctx = _mp.get_context('fork')
				# Concurrency cap based on current free system memory. Each
				# strategy subprocess inherits the driver's memory at fork
				# time (copy-on-write); as it touches pages they diverge
				# and count toward its RSS. Limit how many can run
				# concurrently so we don't overrun the machine.
				#
				# `max_concurrent` = floor((avail - headroom) / per_strategy_est).
				# Knobs:
				#   SCULPTOR_HEAD_RAM_HEADROOM_MB     reserve this much (default 8 GB)
				#   SCULPTOR_STRATEGY_RSS_ESTIMATE_MB per-subprocess budget (default 8 GB)
				# When /proc is unreadable (macOS), falls back to launching
				# all strategies concurrently so this never throttles local
				# development runs.
				max_concurrent = _max_concurrent_strategies(len(parallel_types))
				executor = concurrent.futures.ProcessPoolExecutor(
					max_workers=max_concurrent, mp_context=ctx)
				deployment_for_sub = self.output_deployment()
				init_kwa_for_sub = self.get_init_kwa()
				# Strip kwargs that don't apply (the subprocess builds its own
				# SAS so things like on_strategy_complete shouldn't propagate).
				sub_kwargs = {k: v for k, v in kwargs.items()
					if k not in {'on_strategy_complete', 'soln_types', 'verbose'}}
				if verbose:
					if max_concurrent < len(parallel_types):
						print("[parallel] launching {} non-sparse strategies with concurrency cap {}: {}".format(
							len(parallel_types), max_concurrent, parallel_types))
					else:
						print("[parallel] launching {} non-sparse strategies in subprocesses: {}".format(
							len(parallel_types), parallel_types))
				for s in parallel_types:
					fut = executor.submit(
						_solve_one_strategy_in_subprocess,
						s, deployment_for_sub, init_kwa_for_sub, sub_kwargs)
					futures[fut] = s

				# Adaptive worker resize: if the Worker_Manager was started
				# with a reduced pool (SCULPTOR_N_WORKERS_DURING_PARALLEL),
				# spawn a watcher thread that asks it to grow to the full
				# SCULPTOR_N_WORKERS target as soon as the parallel-strategy
				# subprocesses finish. The Worker_Manager queues the request;
				# actual add_workers runs at the next sparse iter boundary
				# via wm.process_pending_resize (no concurrent fanouts).
				wm = getattr(self, 'worker_manager', None)
				if wm is not None and hasattr(wm, 'request_add_workers'):
					try:
						target = wm._target_n_workers()
						current = len(getattr(wm, 'worker_sockets', {}) or {})
						n_to_add = max(0, target - current)
					except Exception:
						n_to_add = 0
					if n_to_add > 0:
						future_list = list(futures.keys())
						def _watch_parallel_done(_futs, _wm, _n):
							concurrent.futures.wait(_futs,
								return_when=concurrent.futures.ALL_COMPLETED)
							_wm.request_add_workers(_n)
						t = _threading.Thread(
							target=_watch_parallel_done,
							args=(future_list, wm, n_to_add),
							daemon=True, name='sculptor-worker-ramp')
						t.start()
						if verbose:
							print("[adaptive-workers] watcher armed: will request +{} "
								"workers when {} parallel strategies finish".format(
									n_to_add, len(future_list)))

			# Run serial strategies (sparse) in main process with full Ray pool.
			for solution_type in serial_types:
				if verbose:
					print("\n---solving {} (main process)---\n".format(solution_type))
				try:
					solve_fns[solution_type](**kwargs)
					_record(solution_type, self.solutions[solution_type])
				except Exception:
					import traceback
					traceback.print_exc()
					self._failed_strategies.append(solution_type)
					print("Strategy {} failed; continuing with remaining strategies.".format(solution_type))
				_fire_callback(solution_type)

			# Collect parallel results as they complete.
			for fut in concurrent.futures.as_completed(futures):
				solution_type = futures[fut]
				try:
					_, soln = fut.result()
					self.solutions[solution_type] = soln
					if verbose:
						sub_wall = soln.get('_subprocess_wall')
						if sub_wall is not None:
							print("[parallel] {} finished in {:.2f}s (subprocess)".format(
								solution_type, sub_wall))
					_record(solution_type, soln)
				except Exception:
					import traceback
					traceback.print_exc()
					self._failed_strategies.append(solution_type)
					print("Strategy {} failed; continuing with remaining strategies.".format(solution_type))
				_fire_callback(solution_type)

			if executor is not None:
				executor.shutdown(wait=True)

			if not kwargs.get('dont_update_deployment', False):
				## Update to new random deployment
				new_deployment = get_random_deployment(self.dpsize)
				self.update_deployment(new_deployment)
			if verbose:
				print(metrics['sparse_objective_vals'])

		# Loudly surface any strategy that failed even after pool recovery, and
		# drop a marker file in the run dir so a sweep / downstream eval can
		# tell that this dpsize's comparison data is incomplete.
		metrics['failed_strategies'] = list(self._failed_strategies)
		if self._failed_strategies:
			banner = "!" * 72
			print("\n{0}\n[INCOMPLETE] {1} strategy/strategies failed after recovery: {2}\n"
				  "Comparison/eval data for dpsize={3} is INCOMPLETE.\n{0}\n".format(
					  banner, len(self._failed_strategies),
					  sorted(set(self._failed_strategies)), getattr(self, 'dpsize', '?')),
				  flush=True)
			save_dir = getattr(self, 'save_run_dir', None)
			if save_dir:
				try:
					with open(os.path.join(save_dir, 'BASELINES_INCOMPLETE.txt'), 'w') as _f:
						_f.write("dpsize={}\nfailed_strategies={}\n".format(
							getattr(self, 'dpsize', '?'),
							sorted(set(self._failed_strategies))))
				except Exception:
					pass
			# SCULPTOR_REQUIRE_SOLNS (comma list): strategies whose failure
			# must abort the whole run instead of proceeding to hours of
			# eval phases on an incomplete comparison. os._exit because the
			# callers' bare except: clauses swallow SystemExit; the caller
			# sees the nonzero exit code.
			required = {s for s in os.environ.get(
				'SCULPTOR_REQUIRE_SOLNS', '').split(',') if s}
			failed_required = sorted(required & set(self._failed_strategies))
			if failed_required:
				print("\n{0}\n[FATAL] required strategy failed: {1} — "
					  "aborting cell (exit 43) instead of evaluating an "
					  "incomplete comparison.\n{0}\n".format(
						  banner, failed_required), flush=True)
				os._exit(43)

		return metrics

class Sparse_Advertisement_Solver(Sparse_Advertisement_Wrapper):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.solution_type = 'sparse'
		self.beta = .3 # gradient momentum
		self.sigmoid_k = 5.0 # heavisside gradient parameter

		self.gradient_support = [(a_i,a_j) for a_i in range(self.n_popp) for a_j in range(self.n_prefixes)]
		if self.simulated:
			self.gradient_support_settings = {
				'lb_support_size': 20*self.n_pops,
				'popp_rb_support_size': 60*self.n_pops,
				'pop_rb_support_size': 30*self.n_pops,  # smaller search space than popp; modest budget
				'info_support_size': 5*self.n_pops,
			}
			if not self.generic_objective.uses_resilience_gradient:
				self.gradient_support_settings['lb_support_size'] *= 4
		else:
			## we are severely rate limited by measurement speed, so we should aim to compute as much as possible
			self.gradient_support_settings = {
				'lb_support_size': int(.3*(self.n_popps * self.n_prefixes)),
				'popp_rb_support_size': int(.5*(self.n_popps * self.n_prefixes)),
				'pop_rb_support_size': int(.25*(self.n_popps * self.n_prefixes)),
				'info_support_size': 10*self.n_pops,
			}

		# SCULPTOR_LB_GRAD_BUDGET_SCALE: scale the
		# NON-resilience gradient probe budget (lb_support_size only; RB
		# budgets untouched). 0.5 halves the objective-gradient LP spend
		# per iteration.
		_lb_scale = float(os.environ.get('SCULPTOR_LB_GRAD_BUDGET_SCALE',
										 '1') or 1)
		if _lb_scale != 1:
			_old = self.gradient_support_settings['lb_support_size']
			self.gradient_support_settings['lb_support_size'] = \
				max(1, int(_old * _lb_scale))
			print('[grad-budget] lb_support_size {} -> {} (scale {})'.format(
				_old, self.gradient_support_settings['lb_support_size'],
				_lb_scale), flush=True)
		# SCULPTOR_GRAD_BUDGET_SCALE: scale EVERY gradient probe budget --
		# objective (lb) AND resilience (popp_rb, pop_rb) -- on top of the
		# LB-only scale above.
		_all_scale = float(os.environ.get('SCULPTOR_GRAD_BUDGET_SCALE', '1') or 1)
		if _all_scale != 1:
			for _k in ('lb_support_size', 'popp_rb_support_size', 'pop_rb_support_size'):
				_old = self.gradient_support_settings[_k]
				self.gradient_support_settings[_k] = max(1, int(_old * _all_scale))
				print('[grad-budget] {} {} -> {} (all-gradient scale {})'.format(
					_k, _old, self.gradient_support_settings[_k], _all_scale), flush=True)

		self.uncertainty_factor = 10
		self.n_max_info_iter = 1

		self.optimization_var_names = ['rolling_delta', 'rolling_delta_eff', 'rolling_adv_delta', 'rolling_adv_eps', 'last_objective',
			'current_pseudo_objective', 'iter', 'uncertainty_factor', 'stop', 'alpha', 'path_measures', 'current_effective_objective',
			'current_objective', 'calc_times', 'current_latency_benefit', 'current_resilience_benefit']
		if self.simulated:
			self.save_state_every = 5 # how often to save our optimization state
		else:
			self.save_state_every = 1

	def apply_prox_l1(self, w_k):
		"""Applies proximal gradient method to updated variable. Proximal gradient
			for L1 norm is a soft-threshold at the learning rate."""
		return np.sign(w_k) * np.maximum(np.abs(w_k) - self.lambduh * self.alpha, np.zeros(w_k.shape))

	def heaviside_gradient(self, before, after, a_ij):
		# Gradient of sigmoid function
		# when a_ij goes from zero to one, latency benefit value goes from before to after
		# we approx. that as the continuous function before + (after - before) / (1 + exp(-k * a_ij))
		# return the derivative of this function evaluated at a_ij
		x = a_ij - ADVERTISEMENT_THRESHOLD
		return (after - before) * self.sigmoid_k * np.exp(-self.sigmoid_k * x) / (1 + np.exp(-self.sigmoid_k * x))**2


	def get_last_advertisement(self):
		return self.metrics['advertisements'][-1]

	
	def gradients_objective_benefit(self, a):
		# This is the gradient of WHATEVER the generic LP objective returns,
		# not of latency specifically -- 'latency benefit' in metric and
		# method names is the historical name from when avg_latency was the
		# only objective.
		L_grad = np.zeros(a.shape)
		a_effective = threshold_a(a).astype(bool)


		total_n_grad_calc = self.gradient_support_settings['lb_support_size']

		# SCULPTOR_ADAPTIVE_PROBE_BUDGET=1: scale the probe budget down as the
		# algorithm converges. Once rolling_delta drops far below its initial
		# value, most probes return ~0 gradient -- wasted LP work. Floor at
		# max(10, 5 x n_pop) so we still get a meaningful sample every iter.
		# Off by default; ratio_floor=0.01 means budget never drops below 1%
		# of nominal.
		if _os.environ.get('SCULPTOR_ADAPTIVE_PROBE_BUDGET', '0') == '1':
			rd_now = getattr(self, 'rolling_delta', None)
			rd_init = getattr(self, '_rolling_delta_init', None)
			if rd_now is not None and rd_init and rd_init > 0:
				# rolling_delta starts at ~10 (init_optimization_vars). Most
				# of the gradient signal is in the first few orders of magnitude
				# of decay, so use a square-root-ish schedule to avoid
				# collapsing the budget too aggressively.
				ratio = max(0.01, min(1.0, (rd_now / rd_init) ** 0.5))
				floor = max(10, 5 * self.n_pops)
				new_budget = max(floor, int(total_n_grad_calc * ratio))
				if new_budget < total_n_grad_calc:
					print(f"[adaptive-budget] iter={self.iter} rd={rd_now:.2e} ratio={ratio:.3f} "
					      f"budget {total_n_grad_calc} -> {new_budget}")
				total_n_grad_calc = new_budget

		pct_explore = 60 # pct of gradient calculation budget dedicated to exploring
		N_EXPLORE = int(total_n_grad_calc * pct_explore/100)
		# number of gradient calcs that re-calc previously high gradients
		N_REMEASURE = total_n_grad_calc - N_EXPLORE

		calls = []
		n_significant = 0
		try:
			best_from_last_time = sorted(self.last_lb_calls_results.items(), key = lambda el :
				-1 * np.abs(el[1]))
			# SCULPTOR_SIG_CUTOFF: the remeasure-significance cutoff. An
			# ABSOLUTE cutoff (.01) is calibrated for ~20ms latency-scale
			# objectives and silently discards ALL remeasure signal on
			# fraction-scale objectives. 'p5' (default): cutoff = 5th
			# percentile of the previous iteration's |gradient| distribution
			# -- only the bottom 5% of signals are dropped, at any objective
			# scale. 'abs' uses the absolute .01.
			if _os.environ.get('SCULPTOR_SIG_CUTOFF', 'p5') == 'p5':
				_prev_mags = np.abs(np.array([v for _, v in best_from_last_time]))
				_sig_cut = (max(1e-12, float(np.percentile(_prev_mags, 5)))
							if len(_prev_mags) else 1e-12)
			else:
				_sig_cut = .01
			for ind,val in best_from_last_time:
				if (ind,'ba') in calls or (ind,'ab') in calls:
					continue
				if np.abs(val) < self.lambduh or np.abs(val) < _sig_cut:
					# if it's not important enough to warrant the cost, don't bother
					continue
				if np.abs(ADVERTISEMENT_THRESHOLD - a[ind]) > \
					ADVERTISEMENT_THRESHOLD * 7 / 10: 
					# advertismeent is almost completely on or completely off
					continue
				a_ij = a_effective[ind]
				tmpsave = a[ind]
				if not a_ij: # off
					a[ind] = 0.0
					self.latency_benefit(a)
					a[ind] = 1.0
					self.latency_benefit(a)
					calls.append((ind, 'ba'))
				else: # on
					a[ind] = 1.0
					self.latency_benefit(a)
					a[ind] = 0.0
					self.latency_benefit(a)
					calls.append((ind, 'ab'))
				a[ind] = tmpsave
				n_significant += 1
				if n_significant >= N_REMEASURE:
					break
			print("Last LB call, {} were significant".format(n_significant))
		except AttributeError: # there are no last calls on the first iteration
			pass

		N_REMEASURE = len(calls)
		N_EXPLORE = total_n_grad_calc - N_REMEASURE

		self.last_lb_calls_results = {}

		all_inds = [(a_i,a_j) for a_i in range(self.n_popps) for a_j in range(self.n_prefixes)]
		already_in_calls = [ind for ind,_ in calls]
		possible_choices = get_difference(all_inds, already_in_calls)
		if len(possible_choices) > 0:
			possible_choice_inds = np.arange(len(possible_choices))

			N_EXPLORE = np.minimum(N_EXPLORE, len(possible_choices))
			choice_probs = np.array([ADVERTISEMENT_THRESHOLD - np.abs(a[ind] - ADVERTISEMENT_THRESHOLD) + .01 \
				for ind in possible_choices])
			choice_probs = choice_probs / np.sum(choice_probs)
			explore_inds = np.random.choice(possible_choice_inds, size = N_EXPLORE, 
				replace = False, p = choice_probs)
			explore_inds = [possible_choices[i] for i in explore_inds]

			for ind in explore_inds:
				if (ind,'ba') in calls or (ind,'ab') in calls: 
					continue
				a_ij = a_effective[ind]
				tmpsave = a[ind]
				if not a_ij: # off
					a[ind] = 0.0
					self.latency_benefit(a)
					a[ind] = 1.0
					self.latency_benefit(a)
					calls.append((ind, 'ba'))
				else: # on
					a[ind] = 1.0
					self.latency_benefit(a)
					a[ind] = 0.0
					self.latency_benefit(a)
					calls.append((ind, 'ab'))
				a[ind] = tmpsave

		all_lb_rets = self.flush_latency_benefit_queue()
		return self._assemble_lb_gradients(calls, all_lb_rets, a, L_grad)


	# alias under the historical name
	gradients_latency_benefit = gradients_objective_benefit

	def _assemble_lb_gradients(self, calls, all_lb_rets, a, L_grad):
		"""Turn the flushed (benefit, pdf) pairs into the LB gradient. Named
		sub-step of gradients_latency_benefit so subclasses can intercept the
		per-call return values (each entry of all_lb_rets is (mean, (x, pdf)))."""
		# Per-coordinate (raw flip-delta, sigma) capture: the workers return
		# full benefit pdfs, which are used here rather than discarded.
		# heaviside_gradient scales the delta by a sigmoid slope, so
		# sign-error math must use RAW delta vs RAW sigma (same units).
		# delta is a difference of two means over MC_NUM draws ->
		# estimation noise = (var_b + var_a) / MC_NUM.
		try:
			_mc = int(os.environ.get(
				'SCULPTOR_MC_NUM_EXPLORE' if getattr(self, '_abl_sigma_refresh_iter', False)
				else 'SCULPTOR_MC_NUM', DEFAULT_MC_NUM))
			_stats = {}
			for _i, (_ind, _bta) in enumerate(calls):
				_var, _means = 0.0, []
				for _j in (2 * _i, 2 * _i + 1):
					_mean_j, (_x, _p) = all_lb_rets[_j]
					_means.append(float(_mean_j))
					_var += self._abl_pdf_var(_x, _p)
				_delta = (_means[1] - _means[0]) if _bta == 'ba' else (_means[0] - _means[1])
				_var_se = self._abl_var_smooth(('lb', _ind), _var / max(_mc, 1))
				_stats[_ind] = (_delta, _var_se ** 0.5)
			self._abl_grad_sigma = _stats
		except Exception as _e:
			print('lb sigma capture failed (non-fatal): {}'.format(_e))
		for i, call_ind in enumerate(calls):
			ind, before_then_after = call_ind

			if before_then_after == 'ba':
				before,_ = all_lb_rets[2*i]
				after, _ = all_lb_rets[2*i+1]
			else:
				after,_ = all_lb_rets[2*i]
				before, _ = all_lb_rets[2*i+1]
			this_grad = self.heaviside_gradient(before, after, a[ind])

			self.last_lb_calls_results[ind] = this_grad
			L_grad[ind] = this_grad


		L_grad = L_grad.clip(-GRAD_CLIP_VAL,GRAD_CLIP_VAL)

		self.all_lb_calls_results.append(L_grad)

		for (popp,pref), _ in calls:
			try:
				self.n_latency_benefit_calls[popp,pref] += 1
			except KeyError:
				self.n_latency_benefit_calls[popp,pref] = 1

		return L_grad

	def _abl_var_smooth(self, key, var_se):
		"""EWMA-smoothed sigma^2: refresh iterations update the EWMA with
		the fresh (real-MC) estimate; other
		iterations floor the (often zero at MC=1) instantaneous estimate."""
		if not hasattr(self, '_abl_var_ewma'):
			self._abl_var_ewma = {}
		ew = self._abl_var_ewma
		if getattr(self, '_abl_sigma_refresh_iter', False):
			ew[key] = var_se if key not in ew else 0.5 * ew[key] + 0.5 * var_se
			return ew[key]
		return max(var_se, ew.get(key, 0.0))

	@staticmethod
	def _abl_pdf_var(x, p):
		"""Variance of a worker-returned benefit histogram (the (x, pdf)
		pair latency_benefit computes)."""
		x = np.asarray(x, dtype=float).flatten()
		p = np.asarray(p, dtype=float).flatten()
		if x.size == 0 or p.sum() <= 0:
			return 0.0
		p = p / p.sum()
		m = float((x * p).sum())
		return float(((x - m) ** 2 * p).sum())

	def _abl_capture_rb(self, store_attr, calls_advs, all_lb_rets):
		"""(signed raw delta, variance) per coordinate for RB probes. Each
		call is a (failed_off, failed_on) ret pair; assembly uses
		heaviside(before=failed_on, after=failed_off) so signed raw =
		failed_off - failed_on."""
		MC_NUM = int(os.environ.get(
			'SCULPTOR_MC_NUM_EXPLORE' if getattr(self, '_abl_sigma_refresh_iter', False)
			else 'SCULPTOR_MC_NUM', DEFAULT_MC_NUM))
		store = {}
		ind = 0
		for coord in calls_advs:
			off_mean, (ox, op) = all_lb_rets[ind]
			on_mean, (nx, np_) = all_lb_rets[ind + 1]
			raw = float(off_mean) - float(on_mean)
			var = self._abl_var_smooth(
				(store_attr, coord),
				(self._abl_pdf_var(ox, op) + self._abl_pdf_var(nx, np_)) / max(MC_NUM, 1))
			sl = store.setdefault(coord, [0.0, 0.0])
			sl[0] += raw
			sl[1] += var
			ind += 2
		setattr(self, store_attr, store)

	def gradients(self, a, add_metrics=True):
		# gradient is the proximal gradient of the L1 norm
		# minus lambduh times gradient of L 
		# gradient of L is calculated via a continuous approximation
		# Objective-owned training policy: the objective
		# object decides WHICH gradient components it pays for and the
		# gamma trade-off (incl. annealing, which lives in
		# LatencyPlusResilienceObjective). The solver keeps the machinery
		# below: combine, rescale, NaN guard, prox, metrics.
		L_grad, res_grad = self.generic_objective.component_gradients(a)
		gamma = self.generic_objective.get_gamma()
		# gamma specifies a tradeoff between components; shouldn't really
		# be > 1, to encourage stability (base objectives: gamma == 0, so
		# net_grad is simply the objective's own gradient)
		if gamma <= 1: 
			net_grad = L_grad + gamma * res_grad
		else:
			net_grad = 1 / gamma * L_grad + res_grad
		if add_metrics:
			# WHAT gets recorded is objective policy
			self.generic_objective.record_gradient_metrics(
				self.metrics, L_grad, res_grad, gamma,
				self.lambduh * self.alpha * np.ones(L_grad.shape))

		net_grad = self._rescale_gradient(net_grad, a)

		# NaN guard: failure-scenario LPs with zero routable volume can
		# propagate NaN and collapse the advertisement
		_bad = ~np.isfinite(net_grad)
		if _bad.any():
			self.abl_nan_grad_iters = 1 + getattr(self, 'abl_nan_grad_iters', 0)
			print('WARNING: {} non-finite gradient entries zeroed (occurrence {})'.format(int(_bad.sum()), self.abl_nan_grad_iters), flush=True)
			net_grad = np.nan_to_num(net_grad, nan=0.0, posinf=0.0, neginf=0.0)
		_g_ret = -1 * net_grad
		self._abl_last_grads = _g_ret
		# belief trace + stop-v2 best tracking (SCULPTOR_STOP_V2_IMP
		# debounces churn-level noise)
		_b = getattr(self, 'current_pseudo_objective', None)
		if _b is not None and np.isfinite(_b):
			self.metrics.setdefault('abl_belief_objective', []).append(
				(int(getattr(self, 'iter', -1)), float(_b)))
			if not hasattr(self, '_stopv2_b0'):
				self._stopv2_b0 = float(_b)
				self._stopv2_best = float(_b)
				self._stopv2_best_iter = int(getattr(self, 'iter', 0))
			else:
				# IMP default 0: any decrease in the believed objective
				# advances best_iter. A nonzero fraction-of-span debounce
				# would freeze best_iter during slow steady descent; the rd
				# flatness clause already filters churn noise.
				_imp = float(os.environ.get('SCULPTOR_STOP_V2_IMP', '0'))
				_span = max(self._stopv2_b0 - self._stopv2_best, 1e-9)
				if float(_b) < self._stopv2_best - _imp * _span:
					self._stopv2_best = float(_b)
					self._stopv2_best_iter = int(getattr(self, 'iter', 0))
		# probe-diagnostic resolution (decision-targeted probing): fill the
		# AFTER state once the measurement has been folded into beliefs
		_diag = getattr(self, '_abl_pending_probe_diag', None)
		if _diag is not None:
			self._abl_pending_probe_diag = None
			_ind = _diag.get('coord')
			_after = getattr(self, '_abl_grad_sigma', {}).get(_ind)
			_diag['sigma_after'] = float(_after[1]) if _after else None
			_diag['delta_after'] = float(_after[0]) if _after else None
			try:
				_diag['U_after'] = (float(self._abl_probe_uncertainty(_g_ret)[0])
				                    if hasattr(self, '_abl_probe_uncertainty') else None)
			except Exception:
				_diag['U_after'] = None
			_diag['belief_after'] = (float(_b) if _b is not None and np.isfinite(_b) else None)
			if not hasattr(self, '_abl_probe_log'):
				self._abl_probe_log = []
			self._abl_probe_log.append(_diag)
		return _g_ret

	def _rescale_gradient(self, net_grad, a):
		"""Scale the combined gradient toward ~one advertisement flip per
		step: amplify small gradients up to the nearest threshold crossing
		(capped at DESIRED_MAX_VAL), damp very large ones. Extracted from
		gradients() verbatim so variants can override the step policy."""
		# SCULPTOR_GRAD_SCALE: step-size policy. DEFAULT = 'rmsprop'
		# (RMSProp with bias correction; alpha0 via SCULPTOR_ALPHA0 /
		# SCULPTOR_ABLATION_ALPHA0, default 1). 'adagrad' = AdaGrad-Norm
		# (horizon-free, no per-size retuning); 'fixed' = vanilla
		# alpha*grad; 'dog' = DoG (parameter-free, Ivgi et al. 2023);
		# 'auto' = the amplify/damp policy at the end of this method.
		_mode = os.environ.get('SCULPTOR_GRAD_SCALE',
			os.environ.get('SCULPTOR_ABLATION_GRAD_SCALE', 'rmsprop'))
		if _mode == 'fixed':
			return net_grad
		if _mode == 'adagrad':
			g2 = float(np.sum(np.asarray(net_grad) ** 2))
			# SCULPTOR_ADAGRAD_WARMUP_SKIP=K: huge transient gradients in
			# the first few iterations permanently deflate alpha
			# (AdaGrad-Norm never decays G). With warmup-skip, the first
			# K calls' g^2 still damp their OWN step (G_eff includes the
			# current spike) but are NOT persisted into G, so the
			# post-transient learning rate reflects post-transient
			# gradient scale. Default 0 == stock AdaGrad-Norm.
			_wk = int(os.environ.get('SCULPTOR_ADAGRAD_WARMUP_SKIP', '0') or 0)
			self._adagrad_calls = getattr(self, '_adagrad_calls', 0) + 1
			if self._adagrad_calls <= _wk:
				G_eff = getattr(self, '_adagrad_G', 0.0) + g2
			else:
				self._adagrad_G = getattr(self, '_adagrad_G', 0.0) + g2
				G_eff = self._adagrad_G
			if not hasattr(self, '_adagrad_alpha0'):
				_a0 = os.environ.get('SCULPTOR_ALPHA0',
					os.environ.get('SCULPTOR_ABLATION_ALPHA0', '1'))
				if _a0 == 'auto':
					_gninf = float(np.max(np.abs(net_grad)))
					self._adagrad_alpha0 = ADVERTISEMENT_THRESHOLD * (g2 ** 0.5) / max(_gninf, 1e-12)
					print('[adagrad] alpha0=auto -> {:.4g}'.format(self._adagrad_alpha0), flush=True)
				else:
					self._adagrad_alpha0 = float(_a0)
			alpha_t = self._adagrad_alpha0 / np.sqrt(1e-12 + G_eff)
			if os.environ.get('SCULPTOR_ADAGRAD_LOG', '0') == '1':
				print('[adagrad] call={} |g|={:.5g} G={:.5g} alpha_t={:.5g}{}'.format(
					self._adagrad_calls, g2 ** 0.5, G_eff, alpha_t,
					' (warmup-skip)' if self._adagrad_calls <= _wk else ''), flush=True)
			return net_grad * (alpha_t / self.alpha)
		if _mode == 'rmsprop':
			# RMSProp with Adam-style bias correction: V0=0 with
			# vhat=V/(1-beta^t), so the first call's g^2 does not seed the
			# denominator. Note: seeding V with the first g^2 (or a beta
			# near 1) lets an early spike dominate the denominator for
			# ~1/(1-beta) calls, recreating the very freeze this policy is
			# meant to avoid. beta default 0.9 (roughly a 10-call memory,
			# matched to the nonstationarity of the gradient scale).
			_beta = float(os.environ.get('SCULPTOR_RMSPROP_BETA', '0.9'))
			g2 = float(np.sum(np.asarray(net_grad) ** 2))
			self._rmsprop_V = _beta * getattr(self, '_rmsprop_V', 0.0) + (1 - _beta) * g2
			self._rmsprop_t = getattr(self, '_rmsprop_t', 0) + 1
			_vhat = self._rmsprop_V / (1.0 - _beta ** self._rmsprop_t)
			if not hasattr(self, '_adagrad_alpha0'):
				self._adagrad_alpha0 = float(os.environ.get('SCULPTOR_ALPHA0',
					os.environ.get('SCULPTOR_ABLATION_ALPHA0', '1')))
			alpha_t = self._adagrad_alpha0 / np.sqrt(1e-12 + _vhat)
			if os.environ.get('SCULPTOR_ADAGRAD_LOG', '0') == '1':
				print('[adagrad] call={} |g|={:.5g} G={:.5g} alpha_t={:.5g} (rmsprop-bc)'.format(
					self._rmsprop_t, g2 ** 0.5, _vhat, alpha_t), flush=True)
			return net_grad * (alpha_t / self.alpha)
		if _mode == 'dog':
			aa = np.asarray(a, dtype=float)
			if not hasattr(self, '_dog_a0'):
				self._dog_a0 = np.copy(aa)
				self._dog_rbar = float(os.environ.get('SCULPTOR_ABLATION_DOG_EPS', '0.05'))
			self._dog_rbar = max(self._dog_rbar, float(np.linalg.norm(aa - self._dog_a0)))
			g2 = float(np.sum(np.asarray(net_grad) ** 2))
			self._dog_G = getattr(self, '_dog_G', 0.0) + g2
			alpha_t = self._dog_rbar / np.sqrt(1e-12 + self._dog_G)
			return net_grad * (alpha_t / self.alpha)
		# ---- 'auto' amplify/damp policy ----
		DESIRED_MAX_VAL = 5.0
		max_val = np.max(np.abs(net_grad.flatten()))
		if max_val < DESIRED_MAX_VAL and max_val > 0:
			## try to flip at least one index
			## check to make sure this rescale wouldn't flip multiple advertisement indices at once
			## we might not flip any, or flip multiple because of momentum, however
			
			inds = np.abs(net_grad)>1e-3

			alphas = (ADVERTISEMENT_THRESHOLD - a[inds]) / (self.alpha * net_grad[inds])
			alphas = alphas[alphas>0]
			if len(alphas) > 0:
				limiting_alpha = np.min(alphas)
				mult = np.minimum(limiting_alpha, (DESIRED_MAX_VAL / max_val)) * 1.0001
			else:
				mult = 1.0

			net_grad = net_grad * mult
			print("Modified gradient by a factor of {} to ensure approximately one flip".format(mult))
		else:
			# Damp to the SAME bound the amplify branch targets. Note: a
			# much smaller cap (e.g. 0.1) makes steps ~50x smaller than the
			# one-flip design target and permanently freezes deployments
			# whose raw flip-gradients exceed DESIRED_MAX_VAL -- such large
			# gradients are REAL routed-latency impacts of high-volume
			# coordinates, not pricing artifacts.
			print("WARNING -- gradient is very large, max val is {}".format(max_val))
			net_grad = net_grad * DESIRED_MAX_VAL / max_val

		return net_grad

	def _assemble_rb_popp_gradients(self, calls, all_lb_rets, advertisement, grad_rb):
		# RB sigma capture
		try:
			_coords = [(self.popp_to_ind[c[0]], c[2]) for c in calls]
			self._abl_capture_rb('_abl_rb_stats_popp', _coords, all_lb_rets)
		except Exception as _e:
			print('rb sigma capture failed (non-fatal): {}'.format(_e))
		"""Turn the flushed (benefit, pdf) pairs into the popp-failure
		resilience gradient. Named sub-step of gradients_resilience_benefit_popp
		so subclasses can intercept the per-call return values."""
		self.last_rb_calls_results_popp = {}
		ind = 0

		for call_popp, killed_popp, rand_outer_prefix, this_killed_popp_ugs in calls:
			poppi = self.popp_to_ind[call_popp]

			failed_off,_ = all_lb_rets[ind] ## popp failed, random popp,prefix under consideration off
			failed_on,_ = all_lb_rets[ind+1] ## popp failed, random popp,prefix under consideration on


			this_grad = self.heaviside_gradient(
				failed_on, failed_off,
				advertisement[poppi,rand_outer_prefix])

			grad_rb[poppi,rand_outer_prefix] += this_grad

			self.last_rb_calls_results_popp[call_popp,killed_popp,rand_outer_prefix] = this_grad
			self.all_rb_calls_results_popps[self.popp_to_ind[killed_popp]].append((self.iter, poppi, rand_outer_prefix, this_grad))

			ind += 2
		return grad_rb

	def _assemble_rb_pop_gradients(self, calls, all_lb_rets, advertisement, grad_rb):
		# RB sigma capture
		try:
			_coords = [(self.popp_to_ind[c[0]], c[2]) for c in calls]
			self._abl_capture_rb('_abl_rb_stats_pop', _coords, all_lb_rets)
		except Exception as _e:
			print('rb sigma capture failed (non-fatal): {}'.format(_e))
		"""Turn the flushed (benefit, pdf) pairs into the pop-failure
		resilience gradient. Named sub-step of gradients_resilience_benefit_pop
		so subclasses can intercept the per-call return values."""
		self.last_rb_calls_results_pop = {}
		ind = 0
		for call_popp, killed_pop, rand_outer_prefix in calls:
			poppi = self.popp_to_ind[call_popp]

			failed_off,_ = all_lb_rets[ind] ## popp failed, random popp,prefix under consideration off
			failed_on,_ = all_lb_rets[ind+1] ## popp failed, random popp,prefix under consideration on


			this_grad = self.heaviside_gradient(
				failed_on, failed_off,
				advertisement[poppi,rand_outer_prefix])

			grad_rb[poppi,rand_outer_prefix] += this_grad

			self.last_rb_calls_results_pop[call_popp,killed_pop,rand_outer_prefix] = this_grad
			self.all_rb_calls_results_pops[self.pop_to_ind[killed_pop]].append((self.iter, poppi, rand_outer_prefix, this_grad))

			ind += 2
		return grad_rb

	def impose_advertisement_constraint(self, a):
		"""The convex constraint 0 <= a_ij <= 1 has the simple solution to clip."""
		a = np.clip(a,0,1.0)
		return a


	def print_adv(self, a):
		for popp_i in range(self.n_popp):
			for pref_i in range(self.n_prefixes):
				print("PoPP {} Prefix {}: {}".format(self.popps[popp_i], pref_i, a[popp_i,pref_i]))

	# Step-size mode. One class variable selects the base step policy.
	# Options:
	#   'rmsprop'  (DEFAULT; _rescale_gradient normalizes per-coordinate,
	#               so alpha is a plain base step)
	#   'adagrad'  (AdaGrad-Norm; alpha folds out of the scale)
	#   'constant' (no gradient rescaling; alpha is THE step size)
	# The mode feeds _rescale_gradient via SCULPTOR_ABLATION_GRAD_SCALE
	# unless that env var overrides it explicitly.
	ALPHA_MODE = 'rmsprop'
	BASE_ALPHA = .01

	def set_alpha(self):
		mode = os.environ.get('SCULPTOR_ABLATION_GRAD_SCALE',
							  self.ALPHA_MODE)
		self.alpha = self.BASE_ALPHA
		# env override: pins the base step
		_a = os.environ.get('SCULPTOR_ALPHA',
							os.environ.get('SCULPTOR_ABLATION_ALPHA'))
		if _a:
			self.alpha = float(_a)
		if mode == 'constant':
			# 'fixed' is _rescale_gradient's vanilla alpha*grad path
			os.environ['SCULPTOR_ABLATION_GRAD_SCALE'] = 'fixed'
		print('[alpha] mode={} base_alpha={}'.format(mode, self.alpha),
			  flush=True)

	def get_gamma(self):
		# Thin wrapper: the annealing schedule is objective policy and
		# lives on the objective object (LatencyPlusResilienceObjective;
		# base objectives return 0 -- they train on their own gradient
		# only). Kept as a method because many call sites use it.
		return self.generic_objective.get_gamma()

	def _broadcast_mc_num(self, n):
		# Mirror of _broadcast_training_mode: fan a new MC_NUM out to the
		# persistent workers (handled by _cmd_set_mc_num on the actor).
		wm = getattr(self, 'worker_manager', None)
		if wm is None:
			return
		try:
			wm.send_receive_workers(pickle.dumps(('set_mc_num', int(n))))
		except Exception as e:
			print('[mc-explore] set_mc_num broadcast failed: {}'.format(e), flush=True)


	def stop_tracker(self, advertisement, skip_measuring=False):
		# --- Timing Setup ---
		print(f"\n--- TIMING START Iteration {self.iter} ---")
		perf_t = time.time()
		
		# Stop when the objective doesn't change, 
		# but use an EWMA to track the change so that we don't spuriously exit
		delta_alpha = .2
		delta_eff_alpha = .2

		ts = time.time()

		if not self.simulated:
			if self.iter == 0:
				### Save optimization state, just in case 
				self.output_optimization_state()
				print(f"[Timing] output_optimization_state (init): {time.time() - perf_t:.5f}s")
				perf_t = time.time()

		# re-calculate objective
		self.last_objective = self.current_pseudo_objective
		self.last_effective_objective = self.current_effective_objective
		
		# ---- (a) metrics that apply to EVERY objective:
		# measured/GT/effective objective values + the believed model.
		# gt_latency_benefit is historically named; it holds the GT value
		# of WHATEVER the generic objective is.
		if not skip_measuring or len(self.metrics['gt_latency_benefit']) == 0:
			#### This takes the most time, probably because we always step to a new advertisement and so reset our caches
			
			self.metrics['actual_nonconvex_objective'].append(self.measured_objective(advertisement, verb=True, save_metrics=True))
			print(f"[Timing] measured_objective (1st): {time.time() - perf_t:.5f}s")
			perf_t = time.time()

			self.metrics['gt_latency_benefit'].append(self.generic_objective.get_ground_truth_objective_value(advertisement, verb=True, save_ug_ingress_decisions=True))
			print(f"[Timing] get_ground_truth_objective_value: {time.time() - perf_t:.5f}s")
			perf_t = time.time()

			self.metrics['effective_objectives'].append(self.measured_objective(copy.copy(threshold_a(advertisement))))
			print(f"[Timing] measured_objective (2nd - effective): {time.time() - perf_t:.5f}s")
			perf_t = time.time()

		else:
			for k in ['actual_nonconvex_objective', 'gt_latency_benefit', 'effective_objectives']:
				self.metrics[k].append(self.metrics[k][-1])
			print(f"[Timing] Skipping measurement (appending last metrics): {time.time() - perf_t:.5f}s")
			perf_t = time.time()

		self.current_objective = self.metrics['actual_nonconvex_objective'][-1]
		self.current_latency_benefit = self.metrics['gt_latency_benefit'][-1]

		# ---- (b) metrics that are OBJECTIVE POLICY (gamma trajectory,
		# resilience benefit): delegated to the objective object; base
		# objectives append neutral zeros without touching RB machinery.
		self.generic_objective.record_iteration_metrics(
			self, self.metrics, advertisement, skip_measuring)
		perf_t = time.time()

		self.current_pseudo_objective = self.modeled_objective(advertisement, verbose=True)
		print(f"[Timing] modeled_objective (pseudo): {time.time() - perf_t:.5f}s")
		perf_t = time.time()

		self.current_effective_objective = self.modeled_objective(threshold_a(advertisement))
		print(f"[Timing] modeled_objective (effective): {time.time() - perf_t:.5f}s")
		perf_t = time.time()

		self.metrics['pseudo_objectives'].append(self.current_pseudo_objective)
		
		# believed (model) objective value -- generic
		lb_model = self.latency_benefit_fn(advertisement,retnow=True)
		self.metrics['latency_benefit'].append(lb_model[0])
		print(f"[Timing] latency_benefit_fn: {time.time() - perf_t:.5f}s")
		perf_t = time.time()

		## Add to metrics (generic call accounting; the resilience-call
		## counterpart is appended by the objective hook above)
		self.metrics['frac_latency_benefit_calls'].append(len(self.n_latency_benefit_calls) / (self.n_popps * self.n_prefixes))

		### Notify workers of new training iteration (recovery-wrapped: losing
		### workers mid-training rebuilds the pool and retries instead of dying)
		self.worker_manager.send_receive_workers(pickle.dumps(('increment_iter', "meep")))
		print(f"[Timing] Worker notification loop: {time.time() - perf_t:.5f}s")
		perf_t = time.time()

		_rd_delta = np.abs(self.current_pseudo_objective - self.last_objective)
		# stop-v2 HONEST INIT (default; SCULPTOR_STOP_V2_INIT=legacy selects
		# the sentinel-blended capture): blending the first real delta
		# against the 10.0 init sentinel pins _rolling_delta_init to the
		# 8-10 band for EVERY run, so the "REL x initial" threshold becomes
		# an effectively absolute ~REL*8.5/iter bar, blind to slow-moving
		# objectives. Honest mode seeds the EWMA with the first REAL delta
		# and captures init as the EWMA after 5 real deltas -- the run's
		# true initial motion scale.
		if _os.environ.get('SCULPTOR_STOP_V2_INIT', 'honest') == 'legacy':
			self.rolling_delta = (1 - delta_alpha) * self.rolling_delta + delta_alpha * _rd_delta
			# Capture the first non-default rolling_delta as the "init" reference
			# for SCULPTOR_ADAPTIVE_PROBE_BUDGET's ratio computation.
			if not hasattr(self, '_rolling_delta_init') or self._rolling_delta_init is None:
				# Set after the first real EWMA update (skip the initial 10.0 sentinel).
				if self.rolling_delta < 10.0:
					self._rolling_delta_init = float(self.rolling_delta)
		else:
			self._rd_real_updates = getattr(self, '_rd_real_updates', 0) + 1
			if self._rd_real_updates == 1:
				self.rolling_delta = float(_rd_delta)
			else:
				self.rolling_delta = (1 - delta_alpha) * self.rolling_delta + delta_alpha * _rd_delta
			if self._rd_real_updates == 5 and (
					not hasattr(self, '_rolling_delta_init')
					or self._rolling_delta_init is None):
				self._rolling_delta_init = float(self.rolling_delta)
		self.rolling_delta_eff = (1 - delta_eff_alpha) * self.rolling_delta_eff + \
			delta_eff_alpha * np.abs(self.current_effective_objective - self.last_effective_objective)
		adv_delta = np.max(np.abs((advertisement - self.last_advertisement).flatten()))
		self.rolling_adv_delta = (1 - delta_alpha) * self.rolling_adv_delta + delta_alpha * adv_delta
		
		# Original print logic kept intact
		print("RAD: {} {}s".format(self.rolling_adv_delta, time.time() - ts))
		
		self.stop = self.stopping_condition([self.iter,self.rolling_delta,self.rolling_delta_eff,self.rolling_adv_delta])
		self._post_stop_check()
		print(f"[Timing] stopping_condition: {time.time() - perf_t:.5f}s")
		perf_t = time.time()

		if self.iter % self.save_state_every == 0:
			### Save optimization state 
			self.output_optimization_state()
			print(f"[Timing] output_optimization_state (save): {time.time() - perf_t:.5f}s")
			perf_t = time.time()

		self.output_small_stats()
		print(f"[Timing] output_small_stats: {time.time() - perf_t:.5f}s")

	def get_init_kwa(self):
		kwa = {
			'lambduh': self.lambduh, 
			'gamma': self.gamma, 
			'with_capacity': self.with_capacity,
			'verbose': False,
			'init': self.initialization,
			'explore': self.explore,
			'using_resilience_benefit': self.using_resilience_benefit,
			'n_prefixes': self.n_prefixes,
			'save_run_dir': self.save_run_dir,
		}
		# Third near-identical copy of get_init_kwa in this tree (the other
		# two are Sparse_Advertisement_Wrapper and Optimal_Adv_Wrapper);
		# this one shadows them for the Solver, so a knob added to only the
		# others silently does nothing here. TODO: collapse to a super()
		# call.
		kwa['mc_num'] = int(os.environ.get('SCULPTOR_MC_NUM', DEFAULT_MC_NUM))
		kwa['generic_objective'] = self.generic_objective.obj
		return kwa

	def output_small_stats(self):
		print("Saving smaller stats every iteration, dont exit...")
		self.optimization_vars = {}
		for k in self.optimization_var_names:
			self.optimization_vars[k] = getattr(self, k)
		out_fn = os.path.join(self.save_run_dir, 'small-stats-{}.pkl'.format(self.iter))
		save_state = {
			'optimization_advertisement_representation': self.optimization_advertisement_representation,
			'optimization_vars': self.optimization_vars, # related to when we're going to stop
		}
		pickle.dump(save_state, open(out_fn, 'wb'))
		print("Done saving")

	def output_optimization_state(self):
		print("Saving optimization state, dont exit...")
		_log_mem('save_state_enter', iter=self.iter)
		self.optimization_vars = {}
		for k in self.optimization_var_names:
			self.optimization_vars[k] = getattr(self, k)
		out_fn = os.path.join(self.save_run_dir, 'state-{}.pkl'.format(self.iter))
		save_state = {
			'deployment': self.og_deployment, # link caps, user performance, etc.
			'optimization_advertisement_representation': self.optimization_advertisement_representation,
			'ug_modified_deployment': self.output_deployment(), # link caps, user performance, etc.
			'all_rb_calls_results_popps': self.all_rb_calls_results_popps,
			'last_gti': self.last_gti,
			'advertisement': self.get_last_advertisement(), # the optimization variable
			'last_advertisement': self.last_advertisement,
			'optimization_vars': self.optimization_vars, # related to when we're going to stop
			'parent_tracker': self.parent_tracker, # measured ingress preferences
			'measured': self.measured,
			'measured_prefs': self.measured_prefs,
			'metrics': self.metrics,
		}
		pickle.dump(save_state, open(out_fn, 'wb'))
		_log_mem('save_state_done', iter=self.iter, pkl_mb=_os.path.getsize(out_fn)//(1024*1024))
		print("Done saving")

	def load_optimization_state(self, specific_iter=None):
		self.clear_caches()
		save_port = copy.deepcopy(self.port)
		if specific_iter is None:
			import glob
			all_states = glob.glob(os.path.join(self.save_run_dir, '*'))
			all_iters = [int(re.search("state\-(.+)\.pkl", fn).group(1)) for fn in all_states if "state" in fn]
			if not all_iters:
				# Expected on every fresh run: no prior state exists.
				# One informative line instead of a scary traceback
				# bubbling from np.max([]).
				print(time.strftime("[%H:%M:%SZ] ", time.gmtime()) +
					  "no prior state in {} -- cold start".format(
						  self.save_run_dir))
				raise ValueError('no state pickles (cold start)')
			specific_iter = np.max(all_iters)
		print("Loading save state {}".format(specific_iter))
		save_state = pickle.load(open(os.path.join(self.save_run_dir, 'state-{}.pkl'.format(specific_iter)),'rb'))

		## update advertisement
		self.metrics = save_state['metrics']
		self.optimization_advertisement = save_state['advertisement']
		self.optimization_advertisement_representation = save_state.get('optimization_advertisement_representation', {})
		self.last_gti = save_state.get('last_gti',{})
		self.last_advertisement = save_state['last_advertisement']
		self.n_prefixes = self.optimization_advertisement.shape[1]
		print(np.sum(self.optimization_advertisement>.5,axis=0))

		## update deployment from the OG deployment (currently loaded) to the pseudo-UG deployment
		self.og_deployment = save_state['deployment']
		new_deployment_with_pseudo_users = save_state['ug_modified_deployment']
		self.og_deployment['port'] = save_port
		new_deployment_with_pseudo_users['port'] = save_port
		self.update_deployment(new_deployment_with_pseudo_users)
		print(np.sum(self.optimization_advertisement>.5,axis=0))

		## various optimization variables
		for k,v in save_state['optimization_vars'].items():
			print("{} {}".format(k,v))
			setattr(self, k, v)

		## information about learned preferneces
		self.measured_prefs = save_state['measured_prefs']
		_adv = save_state.get('optimization_advertisement')
		if _adv is not None and hasattr(self, 'n_popp') and \
				_adv.shape != (self.n_popp, self.n_prefixes):
			raise ValueError(
				'hot-start state shape {} != deployment ({}, {}) -- '
				'refusing to load a different deployment\'s state'.format(
					_adv.shape, self.n_popp, self.n_prefixes))
		self.parent_tracker = save_state['parent_tracker']
		for (ui,beaten_ingress,routed_ingress), tf in self.parent_tracker.items():
			if not tf: continue
			try:
				self.calc_cache.all_caches['parents_on'][ui][beaten_ingress,routed_ingress] = None
			except KeyError:
				self.calc_cache.all_caches['parents_on'][ui] = {(beaten_ingress,routed_ingress): None}
		self.update_parent_tracker_workers()
		print(np.sum(self.optimization_advertisement>.5,axis=0))

		self.measured = save_state['measured']
		self.all_rb_calls_results_popps = save_state['all_rb_calls_results_popps']

		if self.simulated:
			self.calculate_user_choice(self.optimization_advertisement, get_ug_catchments=True)
			self.get_ground_truth_latency_benefit(self.optimization_advertisement)
		else:
			self.update_ug_ingress_decisions()
		print(np.sum(self.optimization_advertisement>.5,axis=0))

		### Notify workers of current training iteration (recovery-wrapped)
		self.worker_manager.send_receive_workers(pickle.dumps(('set_iter', self.iter)))

		self.stop = self.stopping_condition([self.iter,self.rolling_delta,self.rolling_delta_eff,self.rolling_adv_delta])
		self._post_stop_check()

	def _belief_memo_key(self):
		"""Cache key for the initial-belief memo: everything that
		determines the iov computation."""
		import hashlib, json as _json
		adv = np.asarray(self.optimization_advertisement, dtype=float)
		world = {k: _os.environ.get(k, '') for k in (
			'SCULPTOR_LAT_MODEL',
			'SCULPTOR_GEO_NOISE', 'SCULPTOR_VOL_SPREAD',
			'SCULPTOR_SCALE_FACTOR', 'SCULPTOR_LAT_SPREAD')}
		spec = dict(dpsize=str(getattr(self, 'dpsize', '?')),
					seed=_os.environ.get('SCULPTOR_DEPLOYMENT_SEED', ''),
					adv=hashlib.sha1(adv.tobytes()).hexdigest(),
					mc=int(getattr(self, 'worker_manager', None) and 0 or 0) or _os.environ.get('SCULPTOR_MC_NUM', DEFAULT_MC_NUM),
					gamma=float(getattr(self, 'gamma', 0)),
					obj=str(getattr(self.generic_objective, 'obj', 'avg_latency')),
					n_pref=int(getattr(self, 'n_prefixes', 0) or 0),
					n_ug=int(self.n_ug), n_popp=int(self.n_popps),
					world=world)
		return hashlib.sha1(_json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]

	_BELIEF_MEMO_ATTRS = (
		'current_objective', 'current_latency_benefit',
		'current_resilience_benefit', 'current_pseudo_objective',
		'current_effective_objective', 'last_objective',
		'last_effective_objective', 'rolling_delta', 'rolling_delta_eff',
		'rolling_adv_delta', 'rolling_adv_eps', 'metrics', 'measured',
		'path_measures', 'last_gti', 'calc_times', 'iter', 'stop',
		'optimization_advertisement_representation', 'popp_to_users')

	def _post_stop_check(self):
		# Budget-hold + [it] telemetry, shared by BOTH stop-check sites
		# (stop_tracker and load_optimization_state).
		if (self.stop and self.iter <= self.max_n_iter
				and _os.environ.get('SCULPTOR_STOP_CONFIRM_PROBE', '1') != '0'
				and getattr(self, 'probes_spent', None) is not None
				and self.probes_spent < getattr(self, 'probe_n', 0)):
			cur = tuple(threshold_a(np.asarray(
				self.optimization_advertisement, dtype=float)).flatten())
			if cur not in getattr(self, 'measured', {}):
				self.stop = False
				print('[stop-hold] iter={} believed converged but only '
					  '{}/{} probes spent — holding exit'.format(
						  self.iter, self.probes_spent, self.probe_n),
					  flush=True)
			else:
				print('[stop-hold] iter={} exit stands (current adv '
					  'measured; {}/{} spent)'.format(
						  self.iter, self.probes_spent, self.probe_n),
					  flush=True)
		print("[it] t={} iter={} obj={:.6g} pseudo={:.6g} rd={:.3g} rde={:.3g} rad={:.3g} n_on={}".format(
			time.strftime('%H:%M:%SZ', time.gmtime()), self.iter,
			float(getattr(self, 'current_objective', float('nan')) or float('nan')),
			float(getattr(self, 'current_pseudo_objective', float('nan')) or float('nan')),
			float(self.rolling_delta), float(self.rolling_delta_eff),
			float(self.rolling_adv_delta),
			int(np.sum(self.optimization_advertisement > .5))), flush=True)

	def _ensure_popp_to_users(self):
		# popp_to_users is a side product of the belief bootstrap's LP
		# solve (save_ug_ingress_decisions). Hot-started or memo-loaded
		# runs skip that construction, so the attribute can be absent.
		# Rebuild lazily from one LP solve when absent.
		if not hasattr(self, 'popp_to_users'):
			print('[popp-to-users] absent (hot-start/memo load) — '
				  'rebuilding from one LP solve', flush=True)
			self.get_ground_truth_user_latencies(
				self.optimization_advertisement, mode='lp',
				save_ug_ingress_decisions=True)
		return self.popp_to_users

	def init_optimization_vars(self):
		_log_mem('iov_enter')
		# Initial-belief memoization: the belief bootstrap below is a pure
		# function of (deployment, init adv, MC/objective/world config)
		# and is expensive on large deployments, yet would be recomputed
		# identically on every same-seed restart. Persist it once; load
		# in seconds thereafter. RNG states are part of the
		# payload so a loaded run's downstream stream matches the
		# computing run's bitwise. SCULPTOR_BELIEF_MEMO=0 disables.
		import random as _random
		_memo_on = _os.environ.get('SCULPTOR_BELIEF_MEMO', '1') != '0'
		_memo_fn = None
		if _memo_on:
			try:
				_memo_dir = os.path.join(CACHE_DIR, 'belief_memo')
				os.makedirs(_memo_dir, exist_ok=True)
				_memo_fn = os.path.join(
					_memo_dir, 'iov_{}.pkl'.format(self._belief_memo_key()))
				if os.path.exists(_memo_fn):
					payload = pickle.load(open(_memo_fn, 'rb'))
					for k in self._BELIEF_MEMO_ATTRS:
						setattr(self, k, payload['attrs'][k])
					np.random.set_state(payload['np_state'])
					_random.setstate(payload['py_state'])
					self.set_alpha()
					print('[belief-memo] LOADED initial belief from {} '
						  '(computed {})'.format(
							  os.path.basename(_memo_fn),
							  payload.get('stamp', '?')), flush=True)
					_log_mem('iov_post_memo_load')
					return
			except Exception as e:
				print('[belief-memo] load failed ({}); computing fresh'
					  .format(e), flush=True)
		self.clear_caches()
		_log_mem('iov_post_clear_caches')

		self.set_alpha() # momentum parameter

		self.calc_times = []
		self.measured = {}
		self.path_measures = 0
		self.last_gti = None

		## Track which popps are on/off
		opt_adv_on_off = threshold_a(self.optimization_advertisement)
		self.optimization_advertisement_representation = {}
		for poppi,prefi in zip(*np.where(opt_adv_on_off)):
			self.optimization_advertisement_representation[self.popps[poppi], prefi] = None

		if self.verbose:
			print("Optimizing over {} peers and {} ugs".format(self.n_popp, self.n_ug))

		self.iter = 0

		self.reset_metrics()
		self.stop = False

		# Add to metrics / init vars
		self.current_objective = self.measured_objective(self.optimization_advertisement, save_ug_ingress_decisions=True)
		_log_mem('iov_post_measured_objective')
		self.current_latency_benefit = self.get_ground_truth_latency_benefit(self.optimization_advertisement, verb=True, save_ug_ingress_decisions=True)
		_log_mem('iov_post_gt_latency_benefit')
		self.current_resilience_benefit = self.get_ground_truth_resilience_benefit(self.optimization_advertisement, store_metrics=True)
		_log_mem('iov_post_gt_resilience_benefit')

		# Both flushes here are the COLD-START fan-outs, which take tens of
		# minutes on large deployments -- the startup_rb flag lets
		# SCULPTOR_STARTUP_RB approximate them (see resilience_benefit).
		self.current_pseudo_objective = self.modeled_objective(
			self.optimization_advertisement, startup_rb=True)
		self.current_effective_objective = self.modeled_objective(
			threshold_a(self.optimization_advertisement), startup_rb=True)
		self.last_objective = self.current_pseudo_objective
		self.last_effective_objective = self.current_effective_objective
		self.rolling_delta = 10
		self.rolling_delta_eff = 10
		self.rolling_adv_delta = 10
		self.rolling_adv_eps = .01

		self.metrics['pseudo_objectives'].append(self.current_pseudo_objective)
		self.metrics['actual_nonconvex_objective'].append(self.current_objective)
		self.metrics['effective_objectives'].append(self.measured_objective(threshold_a(self.optimization_advertisement)))
		self.metrics['advertisements'].append(copy.copy(self.optimization_advertisement))

		if _memo_on and _memo_fn is not None:
			try:
				import random as _random
				import time as _t
				payload = {'attrs': {k: getattr(self, k)
									 for k in self._BELIEF_MEMO_ATTRS},
						   'np_state': np.random.get_state(),
						   'py_state': _random.getstate(),
						   'stamp': _t.strftime('%Y-%m-%dT%H:%M:%SZ',
												_t.gmtime())}
				tmp = _memo_fn + '.tmp'
				pickle.dump(payload, open(tmp, 'wb'))
				os.replace(tmp, _memo_fn)
				print('[belief-memo] PERSISTED initial belief -> {}'
					  .format(os.path.basename(_memo_fn)), flush=True)
			except Exception as e:
				print('[belief-memo] persist failed ({})'.format(e),
					  flush=True)

	def _broadcast_training_mode(self, in_training):
		# Set local flag (read by driver-side _apply_capacity_headroom) and
		# fan out to workers (which rebuild their persistent Gurobi caps).
		# Mirrors the existing set_iter / increment_iter broadcast pattern.
		self._in_training = bool(in_training)
		wm = getattr(self, 'worker_manager', None)
		if wm is None:
			return
		wm.send_receive_workers(pickle.dumps(('set_training_mode', self._in_training)))

	def solve(self, **kwargs):
		## Orchestrator only: each phase below is a named sub-step so
		## subclasses can override individual capabilities.
		# Setup: hot-start from saved state if available, else initialize the
		# advertisement + optimization vars and take the first measurement.
		# Returns False when a hot-started run is already past max iters.
		if not self._solve_setup(**kwargs):
			return
		self._solve_t_start = time.time()
		self.t_per_iter = 0
		self._probe_framework_init()

		if not self.simulated:
			self.last_measured_advertisement = self.optimization_advertisement

		# Enter training mode: gates SCULPTOR_CAPACITY_HEADROOM in
		# solve_lp_assignment._apply_capacity_headroom (driver) and in the
		# workers' persistent Gurobi (Path_Distribution_Computer.set_training_mode).
		# Eval phase runs after solve() returns, with this flag cleared in
		# the finally below so an exception in the SGD loop can't leak
		# training-mode caps into subsequent eval LPs.
		self._broadcast_training_mode(True)

		try:
			while not self.stop:

				timers = []
				t_last = time.time()

				# Prologue: iteration banner, per-iter timers/mem logging, and
				# any pending Ray worker-pool resize.
				self._solve_iter_begin()

				# Gradient phase: one gradient_fn evaluation (latency-benefit
				# probes via the workers' MC model + optional resilience term,
				# clipped and rescaled toward ~one advertisement flip).
				grads = self._solve_compute_gradients()

				## grads
				timers.append(time.time() - t_last)
				t_last = time.time()

				# WHEN-probing: measure-XOR-step under a TOTAL budget of
				# SCULPTOR_PROBE_N groundings over a SCULPTOR_PROBE_TCONV
				# horizon. 'smart' (default) fires on the uncertainty gate,
				# stale+plateau, prediction mismatch or the scheduled
				# backstop; 'scheduled' fires every ~TCONV/N iterations.
				# Probing is pure grounding at the CURRENT advertisement.
				# Budget exhaustion stops MEASURING, never TRAINING.
				if self.probe_mode == 'smart':
					# belief bookkeeping must run EVERY iteration, not
					# only on probe iterations: criteria (b) plateau and
					# (c) predicted-vs-realized are built from the
					# per-iteration belief series.
					self._probe_track_belief()
					probe = self._probe_smart_decision(grads)
				else:  # 'scheduled'
					probe = self._probe_scheduled_decision()
				# Gate-history record for the convergence plots' probe
				# panels ("Gate: U vs c", "Probes spent", "Unc factor",
				# "Explore value"). Pure bookkeeping -- nothing reads it
				# except the plots and the run's result JSON (gate_hist).
				_gate_rec = {
					'iter': int(self.iter), 'K': None, 'surprise': None,
					'U': getattr(self, '_probe_U', None),
					'c': getattr(self, '_probe_c_now', None),
					'U_sig': getattr(self, '_probe_U_sig', None),
					'U_ent': getattr(self, '_probe_U_ent', None),
					'med_sigma': getattr(self, '_probe_med_sigma', None),
					'ent_ratio': float(getattr(self, '_probe_ent_ratio', 0.0) or 0.0),
					'ent_anchor': (float(self._probe_ent_anchor)
								   if getattr(self, '_probe_ent_anchor', None) is not None
								   else None),
					'refresh': bool(getattr(self, '_abl_sigma_refresh_iter', False)),
					'probe': bool(probe),
					'spent': int(getattr(self, 'probes_spent', 0) or 0),
					'uf': float(self.uncertainty_factor),
					'explore_val': None}
				if not hasattr(self, '_abl_gate_hist'):
					self._abl_gate_hist = []
				self._abl_gate_hist.append(_gate_rec)
				_a_before = (np.array(self.optimization_advertisement,
									  dtype=float)
							 if self.probe_mode == 'smart' else None)
				_grounded = bool(probe) and self._probe_ground_current()
				if _grounded:
					_gate_rec['spent'] = int(getattr(self, 'probes_spent', 0) or 0)
					_gate_rec['explore_val'] = getattr(
						self, '_last_explore_value', None)
				if not _grounded:
					# step iteration. Preserve the stock solver's
					# uncertainty_factor decay invariant: it decays
					# inside solve_max_information every iteration;
					# under probe-XOR-step that code only runs on
					# probe iterations, so without this decay the
					# factor grows without bound and probing deadlocks.
					self.uncertainty_factor = max(
						1.0, self.uncertainty_factor * (1 - .25))
					self._solve_apply_step(grads)
					if _a_before is not None:
						# (c) raw material: first-order predicted change
						# in the believed objective from this step.
						_da = (np.asarray(self.optimization_advertisement,
										  dtype=float) - _a_before)
						self._probe_pending_pred = float(np.dot(
							np.asarray(grads).flatten(), _da.flatten()))

				## measure
				timers.append(time.time() - t_last)
				t_last = time.time()
				_log_mem('iter_post_measure', iter=self.iter)

				## info (no separate exploration phase under WHEN)
				timers.append(time.time() - t_last)
				t_last = time.time()

				# Stopping phase: update rolling objective/advertisement deltas
				# and evaluate the stopping condition (respects
				# SCULPTOR_MIN_ITER / max_n_iter).
				self._solve_check_stop()

				_log_mem('iter_post_stop_tracker', iter=self.iter)
				self.iter += 1

				## stop
				timers.append(time.time() - t_last)
				t_last = time.time()

				# Epilogue: t_per_iter accounting, periodic progress prints +
				# convergence plots, per-phase timer summary.
				self._solve_iter_end(timers)

		finally:
			# Exit training mode before the eval phase touches the same LPs.
			self._broadcast_training_mode(False)

		# Finalize: persist optimization state to the run dir, restore the
		# full UG set, final summary prints.
		self._solve_finalize()

	# ---- WHEN-probing framework ----
	# 'smart' = the production probe-timing method; 'scheduled' = its
	# even-spacing backstop. Env knobs (each falls back to its
	# SCULPTOR_ABLATION_* twin):
	#   SCULPTOR_PROBE_MODE   smart (default) | scheduled
	#   SCULPTOR_PROBE_N      total grounding budget for the run
	#   SCULPTOR_PROBE_TCONV  assumed convergence horizon

	@staticmethod
	def _probe_env(name, default):
		return os.environ.get('SCULPTOR_' + name,
							  os.environ.get('SCULPTOR_ABLATION_' + name,
											 default))

	PROBE_MODES = ('scheduled', 'smart')

	def _probe_framework_init(self):
		self.probe_mode = self._probe_env('PROBE_MODE', DEFAULT_PROBE_MODE)
		if self.probe_mode not in self.PROBE_MODES:
			print('[probe-gate] unknown SCULPTOR_PROBE_MODE={!r}; falling '
				  'back to {}'.format(self.probe_mode, DEFAULT_PROBE_MODE),
				  flush=True)
			self.probe_mode = DEFAULT_PROBE_MODE
		# The budget is resolved per deployment, never a constant:
		# unset SCULPTOR_PROBE_N means one measurement per
		# prefix of THIS deployment, an int overrides. The prefix count
		# varies per deployment (deployment_to_prefixes scales with |popps|),
		# so it has to be resolved here, where n_prefixes is known. Shared
		# resolver, so painter's cap and this budget cannot drift apart
		# (helpers.constants.resolve_probe_budget).
		self.probe_n = int(resolve_probe_budget(
			getattr(self, 'n_prefixes', None)))
		_raw_n = str(self._probe_env('PROBE_N', '')).strip()
		print('[probe-gate] budget N={} ({})'.format(
			self.probe_n,
			'SCULPTOR_PROBE_N={}'.format(_raw_n) if _raw_n
			and _raw_n.lower() not in ('prefixes', 'n_prefixes', 'prefix')
			else 'one per prefix, n_prefixes={}'.format(
				getattr(self, 'n_prefixes', None))), flush=True)
		self.probe_tconv = int(self._probe_env(
			'PROBE_TCONV',
			str(getattr(self, 'max_n_iter', DEFAULT_PROBE_TCONV)
				or DEFAULT_PROBE_TCONV)))
		self.probes_spent = 0
		self._probe_last_iter = -10 ** 9
		self._probe_last_attempt = -10 ** 9
		self._probe_surprise_pending = None
		self._probe_last_surprise_val = None
		self._probe_last_surprise = None
		# --- uncertainty-gated (smart) state -----------------------
		# The sigma/RB-stat plumbing these consume lives above
		# (_abl_grad_sigma at the gradient seam, _abl_capture_rb, the
		# _abl_var_ewma sigma refresh); the DECISION is below.
		self.probe_c = float(self._probe_env('PROBE_C', DEFAULT_PROBE_C))
		self.probe_frac = float(self._probe_env('PROBE_FRAC',
												DEFAULT_PROBE_FRAC))
		self.probe_auto_c = self._probe_env('PROBE_AUTO_C', '1') != '0'
		self.u_ent_w = float(self._probe_env('U_ENT_W', DEFAULT_U_ENT_W))
		self._probe_U_history = []
		self._probe_U = None
		self._probe_c_now = None
		self._probe_c_mult = 1.0
		self._probe_ent_anchor = None
		self._probe_ent_ratio = 0.0
		self._belief_hist = []
		self._probe_predreal = []
		self._probe_pending_pred = None
		self._probe_preprobe_belief = None
		self._probe_skips = 0
		if self.probe_mode == 'smart':
			# Start both probe clocks at 0, so the (b) staleness and (s)
			# backstop criteria measure from iteration 0 rather than from
			# -inf. Left at -10**9 the backstop would fire on the very
			# first iteration. Scoped to smart; scheduled keeps the
			# sentinel.
			self._probe_last_iter = 0
			self._probe_last_attempt = 0

	# ------------------------------------------------------------------
	# Uncertainty-gated probing (smart).
	# ------------------------------------------------------------------

	def _probe_uncertainty(self, g):
		"""U = g^2-weighted mean P(sign error) over probed coordinates.

		Sign-error damage on a coordinate scales with displacement x
		gradient, so g^2 weighting makes the near-zero-gradient explore
		tail (sign genuinely 50/50 but harmless) self-discount
		quadratically instead of needing an arbitrary top-k cutoff.
		LB and RB probes are independent: raw deltas add with the
		objective's term weights, variances with the squared weights.
		"""
		from math import erfc, sqrt
		gamma = float(self.get_gamma())
		w_L, w_R = (1.0, gamma) if gamma <= 1 else (1.0 / gamma, 1.0)
		alpha = float(os.environ.get('SCULPTOR_ALPHA_POP', '0'))
		combined = {}
		for ind, (delta, sg) in (getattr(self, '_abl_grad_sigma', {}) or {}).items():
			combined[ind] = [w_L * delta, (w_L * sg) ** 2]
		for src, w in ((getattr(self, '_abl_rb_stats_popp', {}) or {}, w_R),
					   (getattr(self, '_abl_rb_stats_pop', {}) or {},
						w_R * alpha)):
			if w == 0.0:
				continue
			for ind, (raw, var) in src.items():
				c = combined.setdefault(ind, [0.0, 0.0])
				c[0] += w * raw
				c[1] += (w ** 2) * var
		entries = []
		for ind, (raw, var) in combined.items():
			gv = float(np.asarray(g)[ind])
			if gv != 0.0:
				entries.append((abs(gv), abs(raw), var ** 0.5))
		if not entries:
			return 0.0, 0.0, 0
		wsum, num, d2, s2 = 0.0, 0.0, 0.0, 0.0
		ratios, sigmas = [], []
		for gmag, delta, sg in entries:
			p_err = 0.5 * erfc(delta / (sg * sqrt(2.0))) if sg > 0 else 0.0
			w = gmag * gmag
			num += w * p_err
			wsum += w
			d2 += delta * delta
			s2 += sg * sg
			ratios.append(delta / sg if sg > 0 else float('inf'))
			sigmas.append(sg)
		self._probe_med_snr = float(np.median(ratios)) if ratios else float('inf')
		self._probe_med_sigma = float(np.median(sigmas)) if sigmas else 0.0
		u_sig = num / wsum
		u_ent = self.u_ent_w * min(2.0, self._probe_ent_ratio)
		self._probe_U_sig, self._probe_U_ent = float(u_sig), float(u_ent)
		return (u_sig + u_ent,
				(s2 / d2 if d2 > 0 else float('inf')), len(entries))

	def _probe_current_c(self):
		"""Auto-learned threshold: anneal from the initial (high) c toward
		the target quantile of the U history. The post-probe doubling is
		REFRACTORY, not a ratchet -- a permanent multiplier locked spending
		at ~2 probes regardless of budget."""
		if not self.probe_auto_c:
			return self.probe_c, float('nan'), float('nan')
		tau_default = max(2.0, 0.5 * self.probe_frac * self.probe_tconv
						  / max(1, self.probe_n))
		tau = float(self._probe_env('PROBE_MULT_TAU', str(tau_default)))
		self._probe_c_mult = 1.0 + (self._probe_c_mult - 1.0) * float(
			np.exp(-1.0 / tau))
		rate = self.probe_n / max(1.0, self.probe_frac * self.probe_tconv)
		aggr = float(self._probe_env('PROBE_Q_AGGR', DEFAULT_PROBE_Q_AGGR))
		q_target = max(0.4, min(0.999, 1.0 - rate) - aggr)
		if len(self._probe_U_history) >= 1:
			_uw = int(self._probe_env('U_WINDOW',
									  str(max(10, self.probe_tconv // 2))))
			_hist = self._probe_U_history[-_uw:] if _uw > 0 \
				else self._probe_U_history
			q_hat = float(np.quantile(np.asarray(_hist), q_target))
		else:
			q_hat = self.probe_c
		_atau = float(self._probe_env('PROBE_ANNEAL_TAU', '1.5'))
		anneal = float(np.exp(-self.iter / _atau))
		c = (q_hat + (self.probe_c - q_hat) * anneal) * self._probe_c_mult
		return c, q_hat, anneal

	def _probe_track_belief(self):
		"""Per-iteration belief bookkeeping for the smart gate: append the
		believed objective, pair the last step's predicted delta with what
		the belief actually did, and apply the surprise adjustment after a
		probe."""
		b = getattr(self, 'current_pseudo_objective', None)
		if b is None or not np.isfinite(b):
			return
		prev = self._belief_hist[-1] if self._belief_hist else None
		self._belief_hist.append(float(b))
		if prev is None:
			return
		realized = float(b) - prev
		if self._probe_pending_pred is not None:
			self._probe_predreal.append((self._probe_pending_pred, realized))
			self._probe_pending_pred = None
		if self._probe_preprobe_belief is not None:
			scale = max(max(self._belief_hist) - min(self._belief_hist), 1e-9)
			surprise = abs(float(b) - self._probe_preprobe_belief) / scale
			rel = float(self._probe_env('SMART_SURPRISE_REL',
										DEFAULT_SMART_SURPRISE_REL))
			fac = float(self._probe_env('SMART_SURPRISE_FACTOR',
										DEFAULT_SMART_SURPRISE_FACTOR))
			if surprise > rel:
				self._probe_c_mult *= fac
			else:
				self._probe_c_mult *= 2.0
			self._probe_preprobe_belief = None

	def _probe_smart_decision(self, grads):
		"""smart: probe when ANY of
		  (a) U > c                  -- the model admits uncertainty
		  (b) stale AND believed objective plateaued -- quiet but
		      ungrounded, so verify before trusting convergence
		  (c) sign-disagreement of predicted-vs-realized belief deltas
		      above threshold -- the local model cannot predict itself
		  (s) scheduled backstop -- never let self-assessment starve the
		      budget.
		Budget-capped; a MIN-GAP guard holds (a)/(b)/(c) below a fraction
		of the scheduled spacing so the gate biases toward the schedule."""
		U, nsr, k = self._probe_uncertainty(grads)
		self._probe_U = U
		self._probe_U_history.append(U)
		c, q_hat, anneal = self._probe_current_c()
		self._probe_c_now = c
		fire_a = U > c

		stale_frac = float(self._probe_env('SMART_STALE_FRAC',
										   DEFAULT_SMART_STALE_FRAC))
		stale_gap = max(2, int(round(stale_frac * self.probe_tconv
									 / max(1, self.probe_n))))
		stale = (self.iter - self._probe_last_iter) >= stale_gap
		hist = list(self._belief_hist)
		plateau_w = int(self._probe_env('SMART_PLATEAU_W',
										DEFAULT_SMART_PLATEAU_W))
		plateau_eps = float(self._probe_env('SMART_PLATEAU_EPS',
											DEFAULT_SMART_PLATEAU_EPS))
		plateau = False
		if len(hist) >= plateau_w + 1:
			deltas = np.abs(np.diff(hist[-(plateau_w + 1):]))
			scale = max(max(hist) - min(hist), 1e-9)
			plateau = float(np.mean(deltas)) < plateau_eps * scale
		fire_b = stale and plateau

		sign_w = int(self._probe_env('SMART_SIGN_W', DEFAULT_SMART_SIGN_W))
		sign_rate = float(self._probe_env('SMART_SIGN_RATE',
										  DEFAULT_SMART_SIGN_RATE))
		fire_c = False
		if len(self._probe_predreal) >= sign_w:
			dis = [1.0 if (abs(r) > 1e-12 and np.sign(p) != np.sign(r))
				   else 0.0 for p, r in self._probe_predreal]
			fire_c = float(np.mean(dis)) >= sign_rate

		sched_gap = max(2, int(round(
			float(self._probe_env('SCHED_FALLBACK_MULT',
								  DEFAULT_SCHED_FALLBACK_MULT))
			* self.probe_tconv / max(1, self.probe_n))))
		fire_s = (self.iter - self._probe_last_iter) >= sched_gap

		reasons = ''.join(tag for tag, f in
						  (('a', fire_a), ('b', fire_b), ('c', fire_c),
						   ('s', fire_s)) if f)
		mingap = int(round(
			float(self._probe_env('SMART_MINGAP_FRAC',
								  DEFAULT_PROBE_MINGAP_FRAC))
			* self.probe_tconv / max(1, self.probe_n)))
		if reasons and not fire_s and \
				(self.iter - self._probe_last_iter) < mingap:
			reasons = ''
		can = self.probes_spent < self.probe_n
		retry_ok = (self.iter - self._probe_last_attempt
					>= min(3, sched_gap))
		decision = bool(reasons) and can and retry_ok
		print('[probe-gate] iter={} mode=smart U={:.4f} c={:.4f} '
			  'stale={}/{} plateau={} signrate_n={} reasons={} '
			  'spent={}/{} -> {}'.format(
				  self.iter, U, c, self.iter - self._probe_last_iter,
				  stale_gap, plateau, len(self._probe_predreal),
				  reasons or '-', self.probes_spent, self.probe_n,
				  'PROBE' if decision else 'step'), flush=True)
		if decision:
			self._probe_last_attempt = self.iter
			self._probe_preprobe_belief = (self._belief_hist[-1]
										   if self._belief_hist else None)
		return decision

	def _probe_arm_surprise(self):
		b = getattr(self, 'current_pseudo_objective', None)
		self._probe_surprise_pending = (
			(float(b) if b is not None and np.isfinite(b) else 0.0),
			int(self.iter))

	def _probe_scheduled_decision(self):
		"""scheduled mode: unconditional probe every ~TCONV/N iterations --
		no self-assessment, spends exactly N over the horizon."""
		period = max(1, int(round(float(self.probe_tconv)
								  / max(1, self.probe_n))))
		due = (self.iter - self._probe_last_iter) >= period
		can = self.probes_spent < self.probe_n
		retry_ok = (self.iter - self._probe_last_attempt >= min(3, period))
		decision = due and can and retry_ok
		if decision:
			self._probe_last_attempt = self.iter
			self._probe_arm_surprise()
		print('[probe-gate] iter={} mode=scheduled period={} since_last={} '
			  'spent={}/{} -> {}'.format(
				  self.iter, period, self.iter - self._probe_last_iter,
				  self.probes_spent, self.probe_n,
				  'PROBE' if decision else 'step'), flush=True)
		return decision

	def _probe_ground_current(self):
		"""Grounding measurement at the CURRENT advertisement. Returns
		True iff a measurement actually happened; when the current adv is
		already measured the probe request is IGNORED (spend nothing,
		stop nothing) and the caller steps instead."""
		pm_before = int(getattr(self, 'path_measures', 0))
		cur = tuple(threshold_a(np.asarray(
			self.optimization_advertisement, dtype=float)).flatten())
		if cur in getattr(self, 'measured', {}):
			self._probe_skips = 1 + getattr(self, '_probe_skips', 0)
			print('[probe-gate] iter={} probe SKIPPED (current already '
				  'measured; {} skips)'.format(
					  self.iter, self._probe_skips), flush=True)
			return False
		self._solve_post_step_measure()
		if int(getattr(self, 'path_measures', 0)) == pm_before:
			# _solve_post_step_measure only measures when the THRESHOLDED
			# advertisement changed; a probe fired before the adv moved
			# therefore spends nothing. With tight probe spacing this
			# happens often enough that the budget would otherwise look
			# like it leaked, so count and log the skip.
			self._probe_skips = 1 + getattr(self, '_probe_skips', 0)
			print('[probe-gate] iter={} probe SKIPPED (advertisement '
				  'unchanged since last measurement; {} skips)'.format(
					  self.iter, self._probe_skips), flush=True)
			return False
		self.probes_spent += 1
		self._probe_last_iter = self.iter
		return True

	def _solve_setup(self, **kwargs):
		"""Hot-start or cold-start initialization. Returns False when a hot-started run is already past max iters (solve() returns immediately)."""
		_log_mem('solve_enter', dpsize=getattr(self, 'dpsize', '?'))
		try:
			## If we're hot-starting, load the optimization state. But this will throw an error if we're not
			self.load_optimization_state()
			_log_mem('solve_post_load_state', iter=self.iter, mode='hotstart')
			if self.iter >= self.max_n_iter:
				return False
		except ValueError:
			print("\n=====NOT HOT STARTING======\n")
			_log_mem('solve_cold_start')
			# record og_deployment for state saves
			if not hasattr(self, 'og_deployment'):
				self.og_deployment = self.output_deployment()
			_log_mem('solve_post_modify_ugs')
			self.optimization_advertisement = self.init_advertisement()
			self.last_advertisement = copy.copy(self.optimization_advertisement)
			if not self.simulated:
				## This is our first measurement
				self.calculate_ground_truth_ingress(self.optimization_advertisement)

			self.init_optimization_vars()
			_log_mem('solve_post_init_optim_vars')

			# Measure where we start, update model of path probabilities
			self.measure_ingresses(self.optimization_advertisement)
			_log_mem('solve_post_first_measure_ingresses')
		return True

	def _solve_iter_begin(self):
		"""Per-iteration prologue: prints, timers, mem log, pending worker resize."""
		if self.verbose:
			print("\n\n")
			print("LEARNING ITERATION : {}".format(self.iter))
			print("\n\n")
		self.ts_loop = time.time()
		_log_mem('iter_start', iter=self.iter)
		# Adaptive worker resize hook: if the watcher thread set up
		# in compare_different_solutions has flagged a ramp-up
		# (parallel-strategy subprocesses finished), grow the Ray
		# actor pool now. Runs synchronously on the main thread, so
		# no concurrent fanouts are in flight. No-op when no ramp
		# is pending (the common case).
		_wm = getattr(self, 'worker_manager', None)
		if _wm is not None and hasattr(_wm, 'process_pending_resize'):
			_wm.process_pending_resize()

	def _solve_compute_gradients(self):
		"""Gradient phase: one gradient_fn evaluation for this iteration.
		Periodic sigma refresh:
		every SCULPTOR_SIGMA_REFRESH iters (default 10) evaluate this
		iteration's gradient flips under MC_NUM_EXPLORE draws so the
		captured sigmas come from a real distribution (at MC_NUM=1 the
		instantaneous estimates are point masses)."""
		if self.verbose:
			print("calcing grads")
		_refresh_every = int(os.environ.get('SCULPTOR_SIGMA_REFRESH',
			os.environ.get('SCULPTOR_ABLATION_SIGMA_REFRESH', '10')))
		# mc-off runs (SCULPTOR_ABLATION_MC=0, the deterministic pseudo-path
		# worker) support exactly ONE realization, so broadcasting
		# MC_NUM_EXPLORE at refresh would fail. No refresh when MC is off.
		_mc_off = os.environ.get('SCULPTOR_ABLATION_MC', '1') == '0'
		self._abl_sigma_refresh_iter = ((not _mc_off)
			and (self.iter % max(1, _refresh_every) == 0))
		_explore_mc = int(os.environ.get('SCULPTOR_MC_NUM_EXPLORE',
										 DEFAULT_MC_NUM_EXPLORE))
		_base_mc = int(os.environ.get('SCULPTOR_MC_NUM', DEFAULT_MC_NUM))
		if self._abl_sigma_refresh_iter and _explore_mc != _base_mc:
			self._broadcast_mc_num(_explore_mc)
			try:
				grads = self.gradient_fn(self.optimization_advertisement)
			finally:
				self._broadcast_mc_num(_base_mc)
		else:
			grads = self.gradient_fn(self.optimization_advertisement)
		_log_mem('iter_post_grad', iter=self.iter)
		return grads

	def _solve_apply_step(self, grads):
		"""Momentum step + optional prox-L1 + advertisement constraint + metrics."""
		self.recent_grads = grads
		# update advertisement by taking a gradient step with momentum and then applying the proximal gradient for L1
		a_k = self.optimization_advertisement
		w_k = a_k - self.alpha * grads + self.beta * (a_k - self.last_advertisement)
		if self.proximal:
			self.optimization_advertisement = self.apply_prox_l1(w_k)
		else:
			self.optimization_advertisement = w_k
		self.last_advertisement = copy.copy(a_k)

		# another constraint we may want is 0 <= a_ij <= 1
		# the solution is just clipping to be in the set
		# clipping can mess with gradient descent
		self.optimization_advertisement = self.impose_advertisement_constraint(self.optimization_advertisement)
 
		self.metrics['advertisements'].append(copy.copy(self.optimization_advertisement))
		self.metrics['grads'].append(self.optimization_advertisement - a_k)

	def _solve_post_step_measure(self):
		"""Measure ground truth after the step when the (thresholded) advertisement changed."""
		measured_this_round = False
		if self.simulated:
			# Take a gradient step and update measured paths + probabilities
			if not np.array_equal(threshold_a(self.optimization_advertisement), threshold_a(self.last_advertisement)):
				if self.verbose:
					print("Gradient stepped to a new advertisement, issuing measurement.")
					print("Changed Indices: {}".format(np.where(np.abs(threshold_a(self.optimization_advertisement) - threshold_a(self.last_advertisement)))))
				self.measure_ingresses(self.optimization_advertisement)
				opt_adv_on_off = threshold_a(self.optimization_advertisement)
				self.optimization_advertisement_representation = {}
				for poppi,prefi in zip(*np.where(opt_adv_on_off)):
					self.optimization_advertisement_representation[self.popps[poppi], prefi] = None
		else:
			NUM_PREFS_TRIGGER_CHANGE = 2 # N prefixes change
			NUM_TOTAL_TRIGGER_CHANGE = 4 # N popps change
			measured_this_round = False
			differences = np.where(np.abs(threshold_a(self.optimization_advertisement) - threshold_a(self.last_measured_advertisement)))
			print("Differences in advertisement so far : {}".format(differences))
			prefs_changed = {}
			if len(differences) > 0:
				## Change in the advertisement, update the measurement tracker
				opt_adv_on_off = threshold_a(self.optimization_advertisement)
				self.optimization_advertisement_representation = {}
				for poppi,prefi in zip(*np.where(opt_adv_on_off)):
					self.optimization_advertisement_representation[self.popps[poppi], prefi] = None

			for poppi,prefi in zip(*differences):
				prefs_changed[prefi] = None
			if len(prefs_changed) >= NUM_PREFS_TRIGGER_CHANGE or len(differences[0]) >= NUM_TOTAL_TRIGGER_CHANGE:
				print("Indices: {}, Prefixes : {} changed, so measuring now...".format(differences, list(prefs_changed)))
				self.measure_ingresses(self.optimization_advertisement)
				self.last_gti = self.calculate_ground_truth_ingress(self.optimization_advertisement)
				measured_this_round = True
				self.last_measured_advertisement = self.optimization_advertisement.copy()
		self._measured_this_round = measured_this_round


	def _solve_check_stop(self):
		"""Stopping-condition update via stop_tracker."""
		if self.simulated:
			## Check stopping conditions
			self.stop_tracker(self.optimization_advertisement)
		else:
			## Check stopping conditions if we measured this round, to avoid excessive measurements
			if self._measured_this_round:
				self.stop_tracker(self.optimization_advertisement)
			else:
				self.stop_tracker(self.optimization_advertisement, skip_measuring=True)

	def _solve_iter_end(self, timers):
		"""Per-iteration epilogue: t_per_iter, periodic prints/plots, timer summary."""
		# SCULPTOR_WORKER_REBIRTH_EVERY=N: memory relief valve. Every N
		# iters, fan the CURRENT deployment to all workers, which triggers
		# the full actor rebirth (__dict__.clear + __init__) -- frees the
		# persistent-LP C++ heap and accumulated derived state. Workers
		# rebuild lazily (a few seconds each, amortized over N iters).
		# Default off.
		# SCULPTOR_WORKER_REFRESH_FULL_EVERY=N: STAGGERED valve, default
		# 40. Each iteration rebirths ceil(n_workers/N) workers
		# round-robin, so the whole pool turns over every ~N iters
		# without a pool-wide cold-cache stall. Reborn workers get
		# iter/training-mode re-pushed and the next parent-tracker
		# broadcast (every measurement iter) restores beliefs. 0 = off.
		_rf_every = int(os.environ.get(
			'SCULPTOR_WORKER_REFRESH_FULL_EVERY', '40') or 0)
		if _rf_every and self.iter > 0:
			try:
				_wm = self.get_worker_manager()
				_ids = sorted(getattr(_wm, 'worker_sockets', {}))
				if _ids:
					_k = max(1, (len(_ids) + _rf_every - 1) // _rf_every)
					_ptr = getattr(self, '_worker_refresh_ptr', 0)
					_pick = [_ids[(_ptr + j) % len(_ids)]
							 for j in range(_k)]
					self._worker_refresh_ptr = (_ptr + _k) % len(_ids)
					_t_rb = time.time()
					_wm.rebirth_worker_subset(
						_pick, self.output_deployment())
					for _cmd in (('set_iter', self.iter),
								 ('set_training_mode',
								  getattr(self, '_in_training', True))):
						_msg = pickle.dumps(_cmd)
						import ray as _ray
						_ray.get([_wm.worker_sockets[w]
								  .handle_msg.remote(_msg)
								  for w in _pick])
					self.update_parent_tracker_workers()
					print('[worker-refresh] iter={} reborn={} '
						  '({}/{} per iter, full cycle ~{} iters) '
						  'took {:.1f}s'.format(
							  self.iter, _pick, _k, len(_ids),
							  _rf_every, time.time() - _t_rb), flush=True)
			except Exception:
				import traceback
				traceback.print_exc()
		_rb_every = int(os.environ.get('SCULPTOR_WORKER_REBIRTH_EVERY', '0') or 0)
		if _rb_every and self.iter > 0 and self.iter % _rb_every == 0:
			try:
				_wm = self.get_worker_manager()
				_t_rb = time.time()
				print('[mem-valve] iter={} rebirthing {} workers'.format(
					self.iter, len(getattr(_wm, 'worker_sockets', []))), flush=True)
				_wm.update_worker_deployments(self.output_deployment())
				print('[mem-valve] rebirth took {:.1f}s'.format(
					time.time() - _t_rb), flush=True)
			except Exception:
				import traceback
				traceback.print_exc()
		self.t_per_iter = (time.time() - self._solve_t_start) / self.iter
		if self.iter % PRINT_FREQUENCY(self.dpsize) == 0 and self.verbose:
			print("Optimizing, iter: {}, t_per_iter : {}s, GTO: {}, RD: {}, RDE: {}, {} path measures".format(
				self.iter, round(self.t_per_iter,2), 
				self.metrics['actual_nonconvex_objective'][-1],self.rolling_delta, self.rolling_delta_eff,
				self.path_measures))


		for t,lab in zip(timers, ['grads','measure','info','stop']):
			print("Timer: {} -- {} s".format(lab, round(t,2)))
		self.calc_times = list(zip(timers, ['grads','measure','info','stop']))

		print("Updated numbers of popps on per prefix.")
		print(np.sum(threshold_a(self.optimization_advertisement),axis=0))

	def _solve_finalize(self):
		"""Post-loop: persist optimization state, restore UGs, final prints."""
		# After finishing, end the optimization
		self.output_optimization_state()

		# Note: do not re-push the deployment to the workers here -- a full
		# worker rebirth at solve end is pure cost and can leave actors
		# unavailable for the eval phase.

		if self.verbose:
			print("Stopped train loop on {}, t per iter: {}s, {} path measures, O:{}, RD: {}, RDE: {}".format(
				self.iter, round(self.t_per_iter,2), self.path_measures, 
				self.current_pseudo_objective, self.rolling_delta, self.rolling_delta_eff))
		# ALWAYS report the measurement budget when one is in force -- the
		# line above is verbose-gated, so without this a budgeted run would
		# leave no evidence that its budget bound. This is the line to grep
		# for. (mainline names first, abl_* second: subclasses that name
		# their counters abl_* run this finalize too.)
		_spent = int(getattr(self, 'probes_spent',
							 getattr(self, 'abl_probes_spent', 0)) or 0)
		_skips = int(getattr(self, '_probe_skips',
							 getattr(self, '_abl_probe_skips', 0)) or 0)
		_setup = int(self.path_measures) - _spent
		print("[probe-budget] EXITING on {} path measures "
			  "(= {} setup grounding + {} probes) | budget N={} "
			  "mode={} skipped={} iters={}".format(
				  int(self.path_measures), _setup, _spent,
				  int(getattr(self, 'probe_n',
							  getattr(self, 'abl_probe_n', -1))),
				  getattr(self, 'probe_mode',
						  getattr(self, 'abl_probe_mode', '?')),
				  _skips, int(self.iter)), flush=True)
		self.metrics['t_per_iter'] = self.t_per_iter


