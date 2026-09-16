"""Project-wide constants and the dpsize -> n_pops mapping.

Imported with `from constants import *` in most modules — anything added
here is global. Keep additions to truly constant config; per-experiment
knobs belong in env vars (see README.md "Environment variables").

Notable values:
  - NO_ROUTE_LATENCY        sentinel latency for users with no feasible
                            path. Also used as a numeric value in LP
                            objective contributions (so changes here
                            affect both the sentinel-check semantics
                            AND avg-latency arithmetic).
  - `dpsize_to_n_pops`       mapping from named dpsize strings ('small',
                             'decent', 'med', 'large',
                             'really_friggin_small') to PoP counts
"""
CACHE_DIR = "cache"
DATA_DIR = "data"
GRAPH_DIR = "graphs"
FIG_DIR = 'figures'
RUN_DIR = 'runs'
KM_TO_MS = .01
LOG_DIR = 'logs'
# a fresh checkout has none of these; create them on first import
import os as _os
for _d in (CACHE_DIR, FIG_DIR, RUN_DIR, LOG_DIR):
	_os.makedirs(_d, exist_ok=True)
cols = ['firebrick','salmon','orangered','lightsalmon','sienna','lawngreen','darkseagreen','palegoldenrod',
	'darkslategray','deeppink','crimson','mediumpurple','khaki','dodgerblue','lime','black','midnightblue',
	'lightsteelblue']

# whether to cluster UGs based on their latency to PoPPs
DO_UG_CLUSTERING = False
# APNIC data set / volumes: env SCULPTOR_APNIC=1 (core/data_profile.py), not a constant

LIMITED_CAP_LATENCY_MULTIPLIER = 1.5
GRAD_CLIP_VAL = 10

LBX_DENSITY = 50

N_PREFIXES = 10

ADVERTISEMENT_THRESHOLD = .5
import numpy as np
import os as _os
def threshold_a(a):
	return (a > ADVERTISEMENT_THRESHOLD).astype(np.float32)


UGS_OF_INTEREST = []
UGS_TO_DELETE = []

DEFAULT_PORT = 31600


MIN_LATENCY = 1
MAX_LATENCY = 300
# SCULPTOR_NO_ROUTE_LATENCY overrides the no-route sentinel (default
# 100*MAX_LATENCY = 30000ms). The hard 30000ms charge gives failure-scenario
# LPs a ~1000x scale mismatch vs steady latencies, which destabilizes
# resilience-gradient training at gamma >~ 0.3; a softer value (e.g. 1000ms
# -- still >3x any real path) tames the gradient. Set it for TRAINING
# processes only: trusted rescoring/eval must keep the canonical default so
# reported numbers stay comparable.
NO_ROUTE_LATENCY = int(float(_os.environ.get('SCULPTOR_NO_ROUTE_LATENCY', 100*MAX_LATENCY)))
# Penalty PRICES vs the sentinel MARKER: NO_ROUTE_LATENCY stays a huge
# value used only to MARK unroutable entries in lats arrays (failure/flash
# evals detect on it). Objective SCALARS and gradient-LP path prices must
# never use the marker -- pricing at the marker makes every
# infeasible/stranded state a flat cliff with zero gradient signal. They
# price bad volume at bounded, gradient-friendly latencies instead.
# Static ms prices are still cliff-scale for normalized objectives, so the
# penalties are USER-SPECIFIC multiples of each user's own max path
# latency:
#   no-route  = NO_ROUTE_PENALTY_MULT  * max_lat(user)   (2.0x)
#   congested = CONGESTED_PENALTY_MULT * max_lat(user)   (1.5x)
# The MS constants (a stranded user costs NO_ROUTE_PENALTY_MS, a congested
# user about half that: high enough to dominate any real path, low enough
# to keep gradients on the latency scale) remain only as last-resort
# fallbacks where per-user latencies are unavailable.
NO_ROUTE_PENALTY_MULT = float(_os.environ.get('SCULPTOR_NO_ROUTE_PENALTY_MULT', '2.0'))
CONGESTED_PENALTY_MULT = float(_os.environ.get('SCULPTOR_CONGESTED_PENALTY_MULT', '1.5'))
NO_ROUTE_PENALTY_MS = float(_os.environ.get('SCULPTOR_NO_ROUTE_PENALTY_MS', '800'))
CONGESTED_PENALTY_MS = float(_os.environ.get('SCULPTOR_CONGESTED_PENALTY_MS', '350'))
NO_ROUTE_BENEFIT = -1 * NO_ROUTE_LATENCY


_SYNTHETIC_DPSIZE_N_POPS = {
	'really_friggin_small': 2,
	'small': 3,
	'decent': 10,
	'med': 30,
	'large': 100,
}

def n_pops_from_dpsize(deployment_size):
	if deployment_size == 'small':
		# Preserve original return value (2) even though small actually has
		# 3 pops; downstream callers depend on this.
		return 2
	# Fall-through covers really_friggin_small / decent / med / large.
	return _SYNTHETIC_DPSIZE_N_POPS.get(deployment_size)

def PRINT_FREQUENCY(dpsize):
	### How often we make plots, often slow to create
	dpsize_pops = n_pops_from_dpsize(dpsize)
	if dpsize == 'small':
		return 3
	# Defensive: an unknown size returns None from n_pops_from_dpsize. Fall
	# through to the common case (10) instead of crashing on None <= 5.
	if dpsize_pops is None:
		return 10
	elif dpsize_pops <= 5:
		return 10
	elif dpsize_pops <= 15:
		return 10
	else:
		return 10


def get_n_workers(deployment_size):
	n_workers = {
		'really_friggin_small': 1,
		'small': 4,
		'decent': 8,
		'med': 1,
	}.get(deployment_size)
	if n_workers is None:
		n_pops = n_pops_from_dpsize(deployment_size)
		if n_pops is None:
			# a size the name does not encode (e.g. synthetic 'cont_t<t>' sizes):
			# a small pool; SCULPTOR_N_WORKERS overrides anyway
			n_workers = 4
		elif n_pops <= 5:
			n_workers = 5
		else:
			n_workers = 1000 # cpu count

	return n_workers


#### SOLVER SETTINGS
## number of threads to allocate to one Gurobi solver
N_WORKERS_GENERIC = 1 
## minimize MLU + ALPHA * LATENCY + DEFAULT_SITE_COST * site cost
DEFAULT_SITE_COST = 100.0
## minimuze MLU + ALPHA * LATENCY ;; so alpha is a tradeoff between congestion and latency (roughly)
ALPHA = .1
## minimize average latency + ALPHA_BULK * bulk_traffic_overuse
ALPHA_BULK = 100.0
## multiplier over regular volume for bulk volume
BULK_MULTIPLIER = 2.0
BULK_CAP_LIMIT = 10.0


DEFAULT_EXPLORE = 'entropy'


# ---------------------------------------------------------------------------
# Monte-Carlo draws of the joint routing distribution, per latency-benefit
# evaluation (path_distribution_computer._sample_scenario_realizations runs
# MC_NUM x solve_generic_lp_persistent). THIS IS THE ONLY DEFAULT: no other
# module may carry its own copy, because a worker-side default would be
# broadcast back and silently override this one.
#
# 1 is a single-draw noisy estimator: cheaper per job but NOT a cheaper way
# to compute the same number. 2 draws every iteration keep the
# per-coordinate sigma the smart probe gate needs a real (if noisy)
# estimate on every iteration -- at 1 draw the pdfs are point masses,
# sigma is exactly 0 between refreshes, U collapses to ~0 and the
# uncertainty criterion (a) is blind.
DEFAULT_MC_NUM = 2
# The sigma-refresh / max-information draws deliberately use MORE draws: the
# refresh (every SCULPTOR_SIGMA_REFRESH=10 iters) re-estimates every sampled
# coordinate's sigma from a real distribution, and the explore phase chooses
# what to measure from the belief DISTRIBUTION. Restored to DEFAULT_MC_NUM
# afterwards.
DEFAULT_MC_NUM_EXPLORE = 10
# Training gamma ramp (LatencyPlusResilienceObjective.get_gamma): the
# effective gamma rises linearly from ~0 to the configured gamma over this
# many iterations (annealing fully within the first 20), scaled down
# further while the uncertainty factor is still elevated.
DEFAULT_GAMMA_RAMP_ITERS = 20

# ---------------------------------------------------------------------------
# WHEN-probing: measure-XOR-step under a TOTAL measurement budget.
# Probing is grounding at the CURRENT advertisement; budget exhaustion
# stops MEASURING, never TRAINING. Every run is budgeted -- there is no
# unbudgeted stock mode.
#
# THE measurement budget for a solve() run is NOT a constant: it is
# resolved per deployment by resolve_probe_budget() below -- one
# measurement per prefix of that deployment unless SCULPTOR_PROBE_N sets
# an int. Every mode caps total path_measures growth at it.
# Assumed convergence horizon the budget is spread over (the scheduled
# period and the smart gate's spacing targets both derive from it). Falls back to the
# run's max_n_iter when that is known.
DEFAULT_PROBE_TCONV = 100
# smart (default) | scheduled. Both budgeted.
DEFAULT_PROBE_MODE = 'smart'
# smart-gate shape (see _probe_smart_decision). The defaults are the
# 'loosened' gate: the self-assessed criteria, not the scheduled backstop,
# set the probing cadence.
DEFAULT_PROBE_C = 1.0            # initial (high) uncertainty threshold
DEFAULT_PROBE_FRAC = 0.75        # budget spread over this fraction of TCONV
DEFAULT_PROBE_MINGAP_FRAC = 0.4  # self-assessed criteria held below this gap
DEFAULT_SCHED_FALLBACK_MULT = 1.25   # backstop spacing multiplier
DEFAULT_SMART_STALE_FRAC = 2.0       # (b) staleness gap, x TCONV/N (loose enough that the backstop does not set the cadence)
DEFAULT_PROBE_Q_AGGR = 0.1           # threshold quantile aggression (c anneals toward a lower quantile of U)
DEFAULT_SMART_PLATEAU_W = 5          # (b) plateau window
DEFAULT_SMART_PLATEAU_EPS = 0.01     # (b) plateau tolerance, x belief span
DEFAULT_SMART_SIGN_W = 6             # (c) predicted-vs-realized window
DEFAULT_SMART_SIGN_RATE = 0.5        # (c) sign-disagreement rate to fire
DEFAULT_SMART_SURPRISE_REL = 0.05    # (d) surprise threshold, x belief span
DEFAULT_SMART_SURPRISE_FACTOR = 0.5  # (d) c multiplier on a surprising probe
DEFAULT_U_ENT_W = 0.0                # weight of the adjacency-entropy term in U


def resolve_probe_budget(n_prefixes=None):
    """The measurement budget in force for THIS deployment.

    There is no constant default. Unset SCULPTOR_PROBE_N (or the literal
    'prefixes') means one measurement per prefix of this deployment: the
    measurement budget tracks the prefix budget, which varies per
    deployment, so it can only be resolved where n_prefixes is known. An
    int in SCULPTOR_PROBE_N (or its SCULPTOR_ABLATION_PROBE_N alias)
    overrides. Both SCULPTOR and painter must resolve it identically or a
    "budget-fair" comparison silently is not; this is the single place
    that does it.

    Raises ValueError rather than guessing: an unresolvable budget must
    never silently become some number.
    """
    import os as _os
    raw = str(_os.environ.get('SCULPTOR_PROBE_N',
                              _os.environ.get('SCULPTOR_ABLATION_PROBE_N',
                                              'prefixes'))).strip().lower()
    if raw in ('', 'prefixes', 'n_prefixes', 'prefix'):
        n = int(n_prefixes or 0)
        if n <= 0:
            raise ValueError(
                'resolve_probe_budget: SCULPTOR_PROBE_N is unset/prefixes '
                'but n_prefixes is unknown ({!r})'.format(n_prefixes))
        return n
    try:
        n = int(raw)
    except ValueError:
        raise ValueError('resolve_probe_budget: SCULPTOR_PROBE_N={!r} is '
                         'neither an int nor "prefixes"'.format(raw))
    if n <= 0:
        raise ValueError('resolve_probe_budget: SCULPTOR_PROBE_N must be '
                         '> 0, got {}'.format(n))
    return n
