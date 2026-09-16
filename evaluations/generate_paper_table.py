"""generate_paper_table: THE paper table, one command, three pickle layers.

    python generate_paper_table.py --dpsize small --num_training_iter 10 \
        --number_of_deployments 1 --run_id demo1

Does, in order, reusing everything already on disk:
  (a) optimize every solution type under every objective (the
      registry's paper-table defaults, core/objective_registry.py:
      avg_latency, per_site_cost, max_util, frac_beyond_optimal,
      joint_priority, frozen_prefix), for the requested deployments x iters
  (b) compute every evaluation metric (failure, sticky, flash/diurnal
      via batched bisection, priority placement, site-cost loads, ...)
  (c) emit the methods x metrics supersection table: terminal + LaTeX
      (a .tex file ready to be included in a document with \\input) + CSV,
      best-real-method bolded, one-per-peering pinned on top as the
      optimal reference
  (d) if EVERYTHING is already computed: pure pickle loads -> table in
      seconds. Pause-and-resume works at every layer.

PICKLE LAYERS
  L1  per (objective, size, run_id): solves + advertisements + metrics
      cache/popp_failure_latency_comparison_<size>_<run_id>[_<obj>].pkl
      (written incrementally by the eval driver; resume-safe)
  L2  metric families inside L1, individually resumable/forcible
      (SCULPTOR_RECALC=failure,flash,diurnal,volume,pct_vol)
  L3  condensed table cells {group: {method: (mean, std, n)}}:
      cache/paper_table_condensed_<size>_<run_id>.pkl -- the 5-second
      path. Auto-invalidated when any L1 pickle is newer.

FORCE FLAGS (set here, or override via env of the same name)
"""

# ---------------------------------------------------------------- flags --
import glob
import os as _os
# re-run solves even if L1 pickles exist (uses a fresh sub-tag; never
# deletes old L1 pickles)
FORCE_RESOLVE = _os.environ.get('FORCE_RESOLVE', '0') == '1'
# comma list of metric families to force (maps to SCULPTOR_RECALC):
# failure, flash, diurnal, volume, pct_vol, or 'all'
FORCE_RECOMPUTE_METRICS = _os.environ.get('FORCE_RECOMPUTE_METRICS', '')
# rebuild the condensed L3 pickle even if fresh
FORCE_REAGGREGATE = _os.environ.get('FORCE_REAGGREGATE', '0') == '1'

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import time

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

CACHE_DIR = os.path.join(_REPO, 'cache')

# ----------------------------------------------------------------- rows --
METHODS = [
    # row order: optimal reference, then methods from most to least
    # sophisticated
    ('one_per_peering', 'One-per-peering'),
    ('sparse',          'SCULPTOR'),
    ('painter',         'PAINTER'),
    ('one_per_pop',     'Unicast'),
    ('anyopt',          'AnyOpt'),
    ('anycast',         'Anycast'),
]
# The optimal reference: advertises every prefix, so it bounds what any
# real method can achieve. It renders as a reference row and is EXCLUDED
# from best-in-column marking: the best REAL method is highlighted instead.
REFERENCE_METHODS = {'One-per-peering'}

# DERIVED from the central registry (core/objective_registry.py): aliases
# and the default cell list are plugin fields.
from core import objective_registry as _registry
OBJECTIVE_ALIASES = _registry.aliases()
DEFAULT_OBJECTIVES = _registry.paper_table_defaults()
BLOCKED_OBJECTIVES = {}  # objectives to skip in plan/execution; none blocked

# -------------------------------------------------------------- columns --
# (objective, label, direction, extractor). direction '<' = lower better.
# Extractors read keys the per-objective eval modules already write; an
# absent key renders '-' rather than inventing a number.


def _vol_weighted_latency(m, sim, soln):
    lats = (m.get('latencies') or {}).get(sim, {}).get(soln)
    vols = (m.get('ug_to_vol') or {}).get(sim)
    if lats is None:
        return None
    lats = np.asarray(lats, dtype=float)
    if not lats.size:
        return None
    if vols is not None and np.size(vols) == np.size(lats):
        vols = np.asarray(vols, dtype=float)
        return float(np.sum(lats * vols) / (np.sum(vols) + 1e-9))
    return float(np.mean(lats))


def _pct_key(key):
    base = _mean_key(key)
    def _x(m, sim, soln):
        v = base(m, sim, soln)
        return None if v is None else 100.0 * v
    return _x


def _mean_key(key):
    def _x(m, sim, soln):
        v = (m.get(key) or {}).get(sim, {}).get(soln)
        if v is None:
            return None
        try:
            arr = np.asarray(v, dtype=float)
            return float(np.mean(arr)) if arr.size else None
        except (TypeError, ValueError):
            return None
    return _x


def _flash_crowd(m, sim, soln):
    # shape: {Y_val: {X_surge: [(benefit_delta, frac_congested), ...]}}
    # (assess_resilience_to_flash_crowds_mp) -> mean over the surge sweep
    # of the mean congested fraction
    v = (m.get('resilience_to_congestion') or {}).get(sim, {}).get(soln)
    if not isinstance(v, dict):
        return None
    per_x = []
    try:
        for _y, xs in v.items():
            if not isinstance(xs, dict):
                continue
            for _x_, entries in xs.items():
                fr = [float(e[1]) for e in entries if e is not None]
                if fr:
                    per_x.append(float(np.mean(fr)))
    except (TypeError, ValueError, IndexError):
        return None
    return float(np.mean(per_x)) if per_x else None


def _diurnal(m, sim, soln):
    # -> mean congested fraction over every (capacity, hour) leaf
    v = (m.get('diurnal') or {}).get(sim, {}).get(soln)
    if isinstance(v, dict):
        v = v.get('fraction_congested_volume')
    if not isinstance(v, dict):
        return None
    leaves = []
    try:
        for _cap, hours in v.items():
            if not isinstance(hours, dict):
                continue
            for _h, fr in hours.items():
                a = np.asarray(fr, dtype=float)
                if a.size:
                    leaves.append(float(np.mean(a)))
    except (TypeError, ValueError):
        return None
    return float(np.mean(leaves)) if leaves else None


def _final_obj(m, sim, soln):
    """Final objective value the solve reported -- under
    SCULPTOR_GENERIC_OBJECTIVE=X this is X's own scalar, so reading it
    from each objective's cell pickle gives 'final objective value'
    columns for the non-latency objectives. Lower is better (objectives
    are minimized)."""
    cr = (m.get('compare_rets') or {}).get(sim) or {}
    v = (cr.get('sparse_objective_vals') or {}).get(soln)
    if not v:
        return None
    try:
        return float(v[0])
    except (TypeError, ValueError, IndexError):
        return None


def _mlu_cell_latency(m, sim, soln):
    """Vol-weighted latency of the MLU-trained advertisement (the MLU
    group's (a) sub-column) -- read from the max_util cell's own pickle."""
    return _vol_weighted_latency(m, sim, soln)


def _site_cost_stat(agg):
    """max/avg cost of the sites the advertisement activates. Computed
    from stored adv + deployment['site_costs'] -- pure aggregation."""
    def _x(m, sim, soln):
        adv = (m.get('adv') or {}).get(sim, {}).get(soln)
        dep = (m.get('deployment') or {}).get(sim) or {}
        costs = dep.get('site_costs') or {}
        popps = dep.get('popps')
        if adv is None or not costs or not popps:
            return None
        a = np.asarray(adv)
        if a.size == 0:
            return None
        on = a > 0.5
        pops_on = sorted({popps[i][0] for i in range(min(len(popps), on.shape[0]))
                          if on[i].any()})
        vals = [float(costs[p]) for p in pops_on if p in costs]
        return float(agg(vals)) if vals else None
    return _x


# Supersection layout: row 1 = objective supersections, row 2 = that
# objective's metrics. GROUPS: (supersection label, objective whose pickle
# feeds it, [(sub label, direction, extractor), ...]).
def _lat_split(part):
    """Split each solution's steady-state lats into clean / congested /
    stranded. Sentinel-valued UGs in 'latencies'
    are congested OR stranded; fraction_congested_volume (recorded by the
    solve) identifies the congested share; stranded = sentinel - congested.
    'clean' = vol-weighted latency over NON-sentinel UGs only."""
    def _x(m, sim, soln):
        lats = (m.get('latencies') or {}).get(sim, {}).get(soln)
        vols = (m.get('ug_to_vol') or {}).get(sim)
        if lats is None:
            return None
        lats = np.asarray(lats, dtype=float).flatten()
        if not lats.size:
            return None
        if vols is not None and np.size(vols) == np.size(lats):
            vols = np.asarray(vols, dtype=float).flatten()
        else:
            vols = np.ones_like(lats)
        tv = float(np.sum(vols))
        bad = lats >= 0.99 * 30000.0
        bad_frac = float(np.sum(vols[bad]) / max(tv, 1e-9))
        if part == 'clean':
            ok = ~bad
            if not ok.any():
                return None
            return float(np.sum(lats[ok] * vols[ok]) / max(np.sum(vols[ok]), 1e-9))
        cong = (m.get('fraction_congested_volume') or {}).get(sim, {}).get(soln)
        try:
            # nanmean: stored fractions can carry NaN entries (an unsolved
            # scenario) -- a plain mean would propagate NaN and the table
            # would show '-' where the true value is 0 (a dash must mean
            # not-applicable; zeros must print 0)
            cong = float(np.nanmean(np.asarray(cong, dtype=float))) if cong is not None else 0.0
        except (TypeError, ValueError):
            cong = 0.0
        if not np.isfinite(cong):
            cong = 0.0
        cong = min(cong, bad_frac)
        if part == 'congested':
            return cong
        return max(0.0, bad_frac - cong)      # stranded
    return _x


def _stats_key(key, inner=None, scale=1.0):
    """Top-level per-solution stats the suite aggregates ACROSS sims
    (``metrics['stats_*']``) -- sim-independent, so every sim returns the
    same value and std collapses to 0."""
    def _x(m, sim, soln):
        v = (m.get(key) or {}).get(soln)
        if v is None:
            return None
        if inner is not None:
            if not isinstance(v, dict):
                return None
            v = v.get(inner)
            if v is None:
                return None
        try:
            if isinstance(v, dict):
                vals = [float(np.mean(np.asarray(x, dtype=float)))
                        for x in v.values()]
                return float(np.mean(vals)) * scale if vals else None
            return float(np.mean(np.asarray(v, dtype=float))) * scale
        except (TypeError, ValueError):
            return None
    return _x


def _lat_res_objective(m, sim, soln):
    """THE latency+resilience objective =
    steady avg latency + gamma * mean over single-popp failures of the
    avg latency DURING that failure, congested/unrouted charged at the
    sentinel. Aggregated from the stored failure entries
    (diff, vol, ug, element, perf_optimal, perf_actual): perf_actual is
    already sentinel-valued for congested/unrouted volume."""
    lats = (m.get('latencies') or {}).get(sim, {}).get(soln)
    vols = (m.get('ug_to_vol') or {}).get(sim)
    if lats is None:
        return None
    lats = np.asarray(lats, dtype=float).flatten()
    if not lats.size:
        return None
    if vols is not None and np.size(vols) == np.size(lats):
        w = np.asarray(vols, dtype=float).flatten()
    else:
        w = np.ones_like(lats)
    steady = float(np.sum(lats * w) / max(np.sum(w), 1e-9))
    entries = (m.get('popp_failures_latency_optimal_specific') or {}).get(
        sim, {}).get(soln)
    if not entries:
        return None
    per_el = {}
    for f in entries:
        el = f[3]
        try:
            per_el.setdefault(el, []).append((float(f[5]), float(f[1])))
        except (TypeError, ValueError, IndexError):
            return None
    fail_avgs = []
    for el, pv in per_el.items():
        tv = sum(v for _p, v in pv)
        if tv > 0:
            fail_avgs.append(sum(p * v for p, v in pv) / tv)
    if not fail_avgs:
        return None
    gamma = float((m.get('settings') or {}).get('gamma', 10.0) or 10.0)
    return steady + gamma * float(np.mean(fail_avgs))


# ----------------------------------------------------------- key table --
# The SECOND, condensed table ("key metrics"): (group, sub-label) pairs
# pulled from GROUPS, in print order. Edit this list to change what the
# key table shows -- labels must match GROUPS exactly.
# THE paper table's column picks (failure robustness = latency + congestion
# + the two intensity metrics). DERIVED from each plugin's `key_columns`, in
# plugin `key_order` (paper narrative order), core/objective_registry.py.
KEY_COLUMNS = _registry.key_columns()

# Display-text overrides for BOTH tables (stdout, LaTeX and CSV): map an
# original group or sub label to the text you want printed. Examples:
#   'Latency + g*Resilience': r'Latency $+ \gamma\cdot$Resilience',
#   '% cong PoPP-fail': '% congested (PoPP fail)',
HEADER_TEXT = {
}


def _frozen_anchor(frozen_key, reactive_key, scale=1.0):
    """frozen_prefix columns: every method's FROZEN metric, except the
    One-per-peering row shows the REACTIVE-OPTIMAL ceiling (assignment
    re-optimized per failure) -- frozen one-per-peering has a single popp
    per prefix, hence no backup, and strands users."""
    fz = _mean_key(frozen_key)
    rc = _mean_key(reactive_key)
    def _x(m, sim, soln):
        v = rc(m, sim, soln) if soln == 'one_per_peering' else None
        if v is None:
            v = fz(m, sim, soln)
        return None if v is None else v * scale
    return _x


# Column extractors by NAME -- what an ObjectivePlugin.table_columns spec
# refers to. Each entry is called with the spec's trailing args and must
# return an extractor fn(metrics, sim, soln) -> float|None.
_EXTRACTORS = {
    'mean': _mean_key,
    'pct': _pct_key,
    'stats': _stats_key,
    'lat_split': _lat_split,
    'mlu_cell_latency': lambda: _mlu_cell_latency,
    'lat_res_objective': lambda: _lat_res_objective,
    'flash_crowd': lambda: _flash_crowd,
    'diurnal': lambda: _diurnal,
    'final_obj': lambda: _final_obj,
    'site_cost_stat': _site_cost_stat,
    'frozen_anchor': _frozen_anchor,
}


def _build_groups():
    """[(group label, objective, [(sublabel, direction, extractor)])] in the
    paper's full-table section order -- DERIVED from the registry
    (core/objective_registry.py table_groups())."""
    out = []
    for group, obj, cols in _registry.table_groups():
        subs = []
        for spec in cols:
            lab, direction, name = spec[0], spec[1], spec[2]
            args = spec[3:]
            try:
                fn = _EXTRACTORS[name](*args)
            except KeyError:
                raise KeyError('objective {!r} column {!r}: unknown extractor '
                               '{!r} (known: {})'.format(
                                   obj, lab, name, sorted(_EXTRACTORS)))
            subs.append((lab, direction, fn))
        out.append((group, obj, subs))
    return out


GROUPS = _build_groups()
# flat view for coverage/build compatibility
COLUMNS = [(obj, '{}|{}'.format(g, lab), d, fn)
           for g, obj, subs in GROUPS for lab, d, fn in subs]


# --------------------------------------------------------------- pickle --

def normalize_dpsize(raw):
    return str(raw).strip()


def dpsize_str(dpsize):
    return dpsize if isinstance(dpsize, str) and not dpsize.isdigit() \
        else 'testing_feature-actual-{}'.format(dpsize)


def pickle_path(dpsize, run_tag=None):
    base = 'popp_failure_latency_comparison_{}'.format(dpsize_str(dpsize))
    if run_tag:
        base += '_{}'.format(run_tag)
    return os.path.join(CACHE_DIR, base + '.pkl')


# a pickle only counts for an objective if it actually holds that
# objective's metric key -- otherwise the shared avg_latency pickle
# satisfies every fallback and coverage lies "fully covered"
OBJECTIVE_REQUIRED_KEY = _registry.required_metric_keys()


def load_metrics(dpsize, objective, run_tag=None):
    candidates = []
    if objective != 'avg_latency' and run_tag:
        candidates.append(pickle_path(dpsize, '{}_{}'.format(run_tag, objective)))
    if objective != 'avg_latency':
        candidates.append(pickle_path(dpsize, objective))
    candidates.append(pickle_path(dpsize, run_tag))
    if not run_tag:
        # the untagged pickle may be MONTHS old; only trust it when the
        # caller explicitly opted out of namespacing
        candidates.append(pickle_path(dpsize, None))
    need = OBJECTIVE_REQUIRED_KEY.get(objective)
    for p in candidates:
        if os.path.exists(p):
            try:
                m = pickle.load(open(p, 'rb'))
            except Exception as e:
                print('  !! unreadable {}: {}'.format(p, e))
                continue
            if need and not m.get(need):
                continue        # right file family, wrong objective
            return m, p
    return None, candidates[0]


# ------------------------------------------------------------- coverage --

def nsim_for(nsim_target, obj):
    """nsim_target is an int (every objective) or {objective: n} with a
    '*' default -- lets one objective run at its own deployment count
    without re-running the other, already-covered cells."""
    if isinstance(nsim_target, dict):
        return int(nsim_target.get(obj, nsim_target.get('*', 1)))
    return int(nsim_target)


def parse_nsim_by_objective(default_nsim, spec):
    """'obj:n,obj:n' (or a dict) -> {'*': default_nsim, obj: n, ...}."""
    out = {'*': int(default_nsim)}
    if not spec:
        return out
    if isinstance(spec, dict):
        out.update({_registry.canonical(k): int(v) for k, v in spec.items()})
        return out
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        obj, _, n = tok.partition(':')
        out[_registry.canonical(obj.strip())] = int(n)
    return out


def coverage(dpsize, objectives, nsim_target, run_tag, tag_overrides=None):
    out = {}
    for obj in objectives:
        _full = (tag_overrides or {}).get(obj)
        if _full:
            # FORCE_RESOLVE renamed this objective's tag mid-run; load the
            # exact pickle the cell just wrote
            p = pickle_path(dpsize, _full)
            try:
                m = pickle.load(open(p, 'rb'))
            except (FileNotFoundError, EOFError):
                m = None
        else:
            m, p = load_metrics(dpsize, obj, run_tag)
        n = 0
        failed = []
        if m:
            # a sim with a FAILED strategy is not covered: the surviving
            # baselines leave advertisements behind, so 'any strategy has
            # an adv' would count it as covered and the failed strategy
            # would never be re-solved
            for sim, cr in (m.get('compare_rets') or {}).items():
                fs = cr.get('failed_strategies') if isinstance(cr, dict) else None
                if fs:
                    failed.append((sim, sorted(set(fs))))
            failed_sims = {sim for sim, _ in failed}
            # a sim is covered only if its advertisements exist AND the
            # objective's required metric was actually computed for it (a
            # cell interrupted during eval leaves advertisements plus empty
            # metric dicts, which would otherwise read as 'covered' and
            # tabulate as '-')
            need = OBJECTIVE_REQUIRED_KEY.get(obj)
            need_by_sim = m.get(need) if need else None
            advs = m.get('adv') or {}
            for sim, soldict in (advs.items() if isinstance(advs, dict)
                                 else enumerate(advs)):
                if sim in failed_sims:
                    continue
                if isinstance(soldict, dict) and any(
                        v is not None and np.size(v)
                        for v in soldict.values()):
                    if need and isinstance(need_by_sim, dict) and \
                            not need_by_sim.get(sim):
                        continue        # trained but never evaluated
                    n += 1
        status = 'MISSING' if not m else '{} sim(s){}'.format(
            n, ' [FAILED strategies in sims: {}]'.format(
                [s for s, _ in failed]) if failed else '')
        print('  {:<22s} {:<8s} {}'.format(
            obj, 'ok' if m and n >= nsim_for(nsim_target, obj) else
            ('partial' if m else 'MISSING'), status))
        print('      {}'.format(p))
        out[obj] = (m, p, n, failed)
    return out


def plan(dpsize, objectives, nsim_target, run_tag, cov):
    todo = [(o, c) for o, c in cov.items()
            if (c[0] is None or c[2] < nsim_for(nsim_target, o))
            and o not in BLOCKED_OBJECTIVES]
    if not todo:
        print('\n  nothing missing -- table is fully covered.')
        return
    print('\n  commands that produce the missing cells (NOT executed):')
    for obj, (_m, _p, n, _f) in todo:
        tag = run_tag if obj == 'avg_latency' else '{}_{}'.format(run_tag, obj)
        want = nsim_for(nsim_target, obj)
        print('\n  # {}: have {} sim(s), want {}'.format(obj, n, want))
        print('  SCULPTOR_GENERIC_OBJECTIVE={} SCULPTOR_RUN_TAG={} SCULPTOR_XOBJS=1 \\'.format(obj, tag))
        print('      python evaluations/run_cell.py --dpsize {} --nsim {} --max-iter <iters>'.format(dpsize, want))


# ------------------------------------------------------------ execution --

def run_objective_cell(obj, dpsize, nsim, iters, tag, env_extra=None):
    """One objective's full evaluation in a fresh subprocess (isolates
    Ray + env per objective). Judged on the ALL DONE banner, never rc."""
    env = dict(os.environ)
    # Ray isolation: back-to-back cells can race -- the next subprocess
    # attaches to the PREVIOUS cell's dying local Ray instance and its
    # actor pool dies at construction. A per-cell RAY_TMPDIR isolates Ray
    # instance discovery; the wait below is belt-and-braces for the raylet
    # actually exiting. Path kept SHORT (unix-socket length limit).
    import hashlib as _h
    _rt = '/tmp/rtg_{}'.format(_h.md5(tag.encode()).hexdigest()[:6])
    env.update({
        'RAY_TMPDIR': _rt,
        'PYTHONUNBUFFERED': '1',
        'SCULPTOR_GENERIC_OBJECTIVE': obj,
        'SCULPTOR_RUN_TAG': tag,
        # extension objectives (max_util, frac_beyond_optimal, ...)
        # register at import time in EVERY process (driver + Ray
        # workers); without this the solve dies with 'Objective X not
        # implemented in solve_lp_assignment' in each strategy
        'SCULPTOR_XOBJS': '1',
        # pin deployment draws so every objective's column is computed
        # over the SAME nsim deployments -- comparable, not confounded
        'SCULPTOR_EVAL_SEED': env.get('SCULPTOR_EVAL_SEED', '31415'),
    })
    # env_extra LAST so per-cell overrides (SCULPTOR_HOTSTART_RUN_DIR,
    # FORCE_* recalc flags) take precedence and actually reach the
    # subprocess.
    if env_extra:
        env.update(env_extra)
    os.makedirs(CACHE_DIR, exist_ok=True)
    log_fn = os.path.join(CACHE_DIR, 'table_generate_{}.log'.format(tag))
    argv = [sys.executable, '-u',
            os.path.join(_REPO, 'evaluations', 'run_cell.py'),
            '--dpsize', dpsize, '--nsim', str(nsim),
            '--max-iter', str(iters)]
    print('\n  [{}] running ({} deployments x {} iters; log {})'.format(
        obj, nsim, iters, log_fn))
    t0 = time.time()
    with open(log_fn, 'w') as fh:
        rc = subprocess.call(argv, cwd=_REPO, env=env, stdout=fh,
                             stderr=subprocess.STDOUT)
    txt = open(log_fn, errors='replace').read()
    m_ok = re.search(r'ALL DONE in .*?(\d+)/(\d+) sizes ok', txt)
    # the banner prints even when 0/1 sizes succeeded -- demand full ok
    ok = bool(m_ok) and m_ok.group(1) == m_ok.group(2) != '0'
    print('  [{}] {} in {:.1f} min (rc={}; the banner is the judge)'.format(
        obj, 'DONE' if ok else 'NO COMPLETION BANNER -- read the log',
        (time.time() - t0) / 60, rc))
    return ok


def final_banner(t0, cell_ok, emitted):
    """The top-level completion banner. Callers judge a run on
    '[sweep] ALL DONE' in the log, never on rc -- but the per-cell runs
    print theirs into cache/table_generate_<tag>.log, so this driver
    needs its own. Print ALL DONE only when every launched cell passed
    AND a table was emitted; anything else is a FAILED banner so it can
    never be mistaken."""
    dt = time.time() - t0
    bad = sorted(o for o, ok in cell_ok.items() if not ok)
    if bad or not emitted:
        print('\n[sweep] FAILED after {:.1f}s: {}'.format(
            dt, ('cells without a completion banner: {}'.format(bad)
                 if bad else 'no table emitted')))
    else:
        print('\n[sweep] ALL DONE in {:.1f}s. {} objective cell(s) launched, '
              'all ok; table emitted.'.format(dt, len(cell_ok)))


# ---------------------------------------------------------------- table --

def build_table(cov):
    cols = [(obj, lab, d, fn) for obj, lab, d, fn in COLUMNS
            if obj in cov and cov[obj][0] is not None]
    raw = {}
    for obj, lab, d, fn in cols:
        m = cov[obj][0]
        sims = sorted((m.get('adv') or {}).keys())
        for key, disp in METHODS:
            vals = []
            for sim in sims:
                v = fn(m, sim, key)
                if v is not None and np.isfinite(v):
                    vals.append(v)
            raw.setdefault(lab, {})[disp] = vals
    labels = [lab for _o, lab, _d, _f in cols]
    dirs = {lab: d for _o, lab, d, _f in cols}
    rows = {disp: [] for _k, disp in METHODS}
    for lab in labels:
        means = {}
        for _key, disp in METHODS:
            vals = raw.get(lab, {}).get(disp, [])
            means[disp] = float(np.mean(vals)) if vals else None
        finite = {k: v for k, v in means.items()
                  if v is not None and k not in REFERENCE_METHODS}
        best = None
        if len(finite) > 1:
            best = (min if dirs[lab] == '<' else max)(finite, key=finite.get)
            # ties go to SCULPTOR: an all-equal column (e.g. everyone at 0)
            # marks SCULPTOR as the winner
            if ('SCULPTOR' in finite and best != 'SCULPTOR'
                    and finite['SCULPTOR'] == finite[best]):
                best = 'SCULPTOR'
        for _key, disp in METHODS:
            vals = raw.get(lab, {}).get(disp, [])
            rows[disp].append((
                means[disp],
                float(np.std(vals)) if len(vals) > 1 else None,
                len(vals),
                disp == best and len(finite) > 1))
    # per-sim values + directions, for downstream per-sim comparisons
    build_table.last = {'raw': raw, 'dirs': dirs}
    return labels, rows


def _fmt(cell, latex=False, prec=2, with_std=True):
    mean, std, n, best = cell
    if mean is None:
        return '-'
    s = '{:.{p}f}'.format(mean, p=prec)
    if std is not None and with_std:
        s += (('\\pm{:.{p}f}' if latex else '+/-{:.{p}f}')
              .format(std, p=prec))
    if best:
        # \mathbf inside math -- \textbf drops to text mode and a \pm
        # inside it dies with 'missing $'
        _bf = '\\mathbf' if '\\pm' in s else '\\textbf'
        s = ('{}{{{}}}'.format(_bf, s)) if latex else '*{}*'.format(s)
    return ('${}$'.format(s) if (latex and '\\pm' in s) else s)


# ---- LaTeX display maps (paper wording) ----------------------------------
# Applied ONLY in the .tex emit: stored labels / CSV headers / dash keys
# stay stable so caches and merge tooling never re-key.
TEX_GROUP_DISPLAY = _registry.tex_group_display()
TEX_SUB_DISPLAY = _registry.tex_sub_display()
# '(ms)' on its own line for the bare latency columns; an explicit newline in
# a display string is a forced line break in the header
TEX_SUB_DISPLAY.setdefault('Latency (ms)', 'Average\nLatency (ms)')   # 'Average Latency (ms)'
# group -> [(header, left, right[, fallback_left])] (tex-only paired cells)
TEX_PAIRS = {p.table_group: list(p.tex_pairs) for p in _registry.PLUGINS.values() if p.tex_pairs}
TEX_SECREFS = {p.table_group: ([p.tex_secrefs] if isinstance(p.tex_secrefs, str) else list(p.tex_secrefs))
               for p in _registry.PLUGINS.values() if p.tex_secrefs}
# per-group header font (tex only): a one-column header breaks out of its
# cell at the normal size
TEX_GROUP_FONT = {'Site cost': '\\small', 'Frac beyond optimal': '\\small'}   # one-column groups


def _tex_pair_columns(labels, rows, precs):
    """Fold registry-declared pairs into single 'left / right' columns.
    Returns (labels', rows', precs', headers): a paired column's cell is
    ('pair', left_cell, right_cell); its header is the declared text, with
    'latency (ms)' -> 'latency subopt (ms)' when the left fallback stood in."""
    idx = {l: i for i, l in enumerate(labels)}
    consumed, plan = set(), []
    for g, pairs in TEX_PAIRS.items():
        for pr in pairs:
            # (header, left, right[, left-fallback-or-None[, more members...]])
            # -- a declared column folds 2+ metrics into one 'a / b / c' cell
            # (e.g. a third member for % no-route)
            header, left, right = pr[0], pr[1], pr[2]
            fb = pr[3] if len(pr) > 3 else None
            more = list(pr[4:])
            lk, rk = '{}|{}'.format(g, left), '{}|{}'.format(g, right)
            if lk not in idx and fb and '{}|{}'.format(g, fb) in idx:
                lk = '{}|{}'.format(g, fb)
                header = header.replace('latency (ms)', 'latency subopt (ms)')
            keys = [lk, rk] + ['{}|{}'.format(g, m) for m in more]
            if all(k in idx for k in keys):
                members = [idx[k] for k in keys]
                plan.append((min(members), '{}|{}'.format(g, header), header, members))
                consumed.update(members)
    if not plan:
        return labels, rows, precs, {}
    pos = {p_[0]: p_ for p_ in plan}
    new_labels, new_precs, headers = [], [], {}
    new_rows = {d: [] for d in rows}
    for i, l in enumerate(labels):
        if i in pos:
            _p, nl, header, members = pos[i]
            new_labels.append(nl); new_precs.append(tuple(precs[m] for m in members)); headers[nl] = header
            for d in rows:
                new_rows[d].append(('pair',) + tuple(rows[d][m] for m in members))
        elif i in consumed:
            continue
        else:
            new_labels.append(l); new_precs.append(precs[i])
            for d in rows:
                new_rows[d].append(rows[d][i])
    return new_labels, new_rows, new_precs, headers


def _fmt_pair(cell, prec):
    if isinstance(cell, tuple) and len(cell) >= 3 and cell[0] == 'pair':
        vals = cell[1:]
        ps = prec if isinstance(prec, tuple) else (prec,) * len(vals)
        return ' / '.join(_fmt(v, latex=True, prec=pp, with_std=False) for v, pp in zip(vals, ps))
    return _fmt(cell, latex=True, prec=prec, with_std=False)
# method-name macros; the including LaTeX document must define them
TEX_METHOD_DISPLAY = {
    'One-per-peering': '\\expensive',
    'SCULPTOR': '\\sparse',
    'PAINTER': '\\painter',
    'AnyOpt': '\\anyopt',
    'Anycast': '\\acast',
    'Unicast': '\\ucast',
}

def _wrap_tex_header(text, width=None):
    """Thin auto-wrapped header cell: break on spaces into lines of
    <= SCULPTOR_TEX_HEADER_WIDTH chars (default 12), emitted as
    \\makecell (requires the makecell package). Escapes % and &."""
    if width is None:
        width = int(_os.environ.get('SCULPTOR_TEX_HEADER_WIDTH', '12'))
    if text.startswith('\\') and ' ' not in text:
        return text   # a house macro (e.g. \\dtf): never wrapped, no makecell
    if '\n' in text:
        # explicit breaks: wrap each segment separately, keep the breaks
        parts = [_wrap_tex_header(seg, width=width) for seg in text.split('\n')]
        inner = [p_[len('\\makecell{'):-1] if p_.startswith('\\makecell{') else p_ for p_ in parts]
        return '\\makecell{' + '\\\\'.join(inner) + '}'
    words = text.split()
    lines, cur = [], ''
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w) if cur else w
    if cur:
        lines.append(cur)
    esc = [l.replace('%', '\\%').replace('&', '\\&') for l in lines]
    if len(esc) <= 1:
        return esc[0] if esc else ''
    return '\\makecell{' + '\\\\'.join(esc) + '}'


# tex only: columns rescaled to a 0..100 band between two reference methods
# -- sublabel -> (method at 0, method at 100), e.g. site cost: one-per-peering
# 0, anycast 100 (lower is better stays lower); flash-crowd / diurnal
# intensity: anycast 0, one-per-peering 100 (higher stays higher).
TEX_NORMALIZE = {}   # (0..100 band between two methods; superseded by TEX_RATIO)
# tex only: columns shown as a RATIO to a reference method (sublabel ->
# method whose value is 1.0): MLU, flash-crowd / diurnal intensity and site
# cost are normalized by anycast.
# Reference = a METHOD name (its measured value -> 1.0) or a NUMBER: the value
# provisioning implies for anycast, which makes the column headroom-invariant
# and anycast's entry derivable:
#   * capacities are headroom x anycast load per link, so anycast's max link
#     utilization is 1/headroom and the surge it absorbs before congestion is
#     (headroom - 1) x 100 percent (the diurnal profile peaks at exactly 1.0;
#     a flash crowd multiplies one metro).
#   * flash crowd is evaluated at headroom 1.1 (eval_all_solution_types
#     Y_vals=[1.1]); diurnal and MLU use the deployment's capacities, built
#     at get_link_capacities' default 1.1 (no SCULPTOR_SCALE_FACTOR set).
#     Keep these in step with those settings (informational: TEX_RATIO
#     normalizes the intensities to anycast, so these constants are not used
#     in the emitted numbers).
FLASH_HEADROOM, DIURNAL_HEADROOM, MLU_HEADROOM = 1.1, 1.1, 1.1
TEX_RATIO = {
    'MLU': 1.0 / MLU_HEADROOM,
    # intensities: plain ratio to measured anycast
    'Flash-crowd resilience': 'Anycast',
    'Diurnal resilience': 'Anycast',
    'Wgt avg site cost': 'Anycast',
}
TEX_FOOTNOTE = ('$^{1}$ An unrealistic optimal, included for comparison.')
# tex only: '% within 10ms of optimal' is shown as its complement,
# '% beyond 10ms of optimal' = 100 - value (lower is better; monotone, so
# the best-in-column flags are unchanged)
TEX_COMPLEMENT = {'% within 10ms': 100.0}


def _tex_normalized(labels, rows):
    """rows with TEX_NORMALIZE columns mapped onto 0..100 (monotone, so
    the best-in-column flags are unchanged); precision 1 for those."""
    out = {disp: list(cells) for disp, cells in rows.items()}
    precs = []
    for i, lab in enumerate(labels):
        sub = lab.split('|', 1)[1]
        # latencies (any '(ms)' column) at one decimal
        precs.append(4 if 'Wgt avg site cost' in lab else (1 if '(ms)' in sub else 2))
        if sub in TEX_COMPLEMENT:
            total = TEX_COMPLEMENT[sub]
            for disp in out:
                mean, std, n, best = out[disp][i]
                if mean is not None:
                    out[disp][i] = (total - mean, std, n, best)
            precs[-1] = 1   # '% beyond 10ms of optimal' at one decimal
            continue
        if sub in TEX_RATIO:
            ref = TEX_RATIO[sub]
            vref = (float(ref) if isinstance(ref, (int, float))
                    else (rows[ref][i][0] if ref in rows else None))
            if vref is None or abs(vref) < 1e-12:
                continue
            for disp in out:
                mean, std, n, best = out[disp][i]
                if mean is None:
                    continue
                out[disp][i] = (mean / vref, (std / abs(vref)) if std is not None else None, n, best)
            # ratios sit near 1.0: three decimals for MLU and site cost, two
            # for the intensities
            precs[-1] = 3 if sub in ('MLU', 'Wgt avg site cost') else 2
            continue
        if sub not in TEX_NORMALIZE:
            continue
        m0, m100 = TEX_NORMALIZE[sub]
        v0 = rows.get(m0, [None] * len(labels))[i][0] if m0 in rows else None
        v100 = rows.get(m100, [None] * len(labels))[i][0] if m100 in rows else None
        if v0 is None or v100 is None or abs(v100 - v0) < 1e-12:
            continue
        for disp in out:
            mean, std, n, best = out[disp][i]
            if mean is None:
                continue
            out[disp][i] = (100.0 * (mean - v0) / (v100 - v0),
                            (100.0 * std / abs(v100 - v0)) if std is not None else None,
                            n, best)
        precs[-1] = 1
    return out, precs


# ---- cell shading: blue-ish for good and red-ish for bad, with anycast at
# the bad end and one-per-peering at the good end of the scale --------------
# Per column, anycast's value is 0 and one-per-peering's is 1; every cell is
# placed on that line (clipped) and tinted on a ColorBrewer RdBu diverging
# ramp, which is colorblind-safe (red-orange <-> blue, never red <-> green):
# light red-orange (#F4A582) -> near-white (#F7F7F7) -> light blue (#92C5DE).
# A folded 'a / b' cell takes the mean position of its members. Columns where
# anycast and one-per-peering coincide are left unshaded. SCULPTOR_TEX_SHADE=0
# turns it off.
TEX_SHADE_BAD, TEX_SHADE_GOOD = 'Anycast', 'One-per-peering'
TEX_SHADE_STOPS = [(0.0, (244, 165, 130)), (0.5, (247, 247, 247)), (1.0, (146, 197, 222))]


def _shade_hex(t):
    t = min(1.0, max(0.0, float(t)))
    for (t0, c0), (t1, c1) in zip(TEX_SHADE_STOPS, TEX_SHADE_STOPS[1:]):
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return '{:02X}{:02X}{:02X}'.format(*[int(round(a + (b - a) * u)) for a, b in zip(c0, c1)])
    return '{:02X}{:02X}{:02X}'.format(*TEX_SHADE_STOPS[-1][1])


def _cell_members(c):
    """the mean(s) inside a tex cell: one for a plain cell, several for a folded pair."""
    if isinstance(c, tuple) and c and c[0] == 'pair':
        return [x[0] for x in c[1:]]
    return [c[0]]


def _shade_position(v, bad, good):
    if v is None or bad is None or good is None or abs(good - bad) < 1e-12:
        return None
    return min(1.0, max(0.0, (v - bad) / (good - bad)))


def _tex_cell_shade(j, trows, ca, trows_b=None, cb=None):
    """'\\cellcolor[HTML]{..}' for column j of a (possibly paired-dataset) cell, or ''."""
    if _os.environ.get('SCULPTOR_TEX_SHADE', '1') == '0':
        return ''
    ts = []
    for rx, cx in ((trows, ca), (trows_b, cb)):
        if rx is None or cx is None or TEX_SHADE_BAD not in rx or TEX_SHADE_GOOD not in rx:
            continue
        for v, bad, good in zip(_cell_members(cx), _cell_members(rx[TEX_SHADE_BAD][j]), _cell_members(rx[TEX_SHADE_GOOD][j])):
            t = _shade_position(v, bad, good)
            if t is not None:
                ts.append(t)
    return '\\cellcolor[HTML]{' + _shade_hex(sum(ts) / len(ts)) + '}' if ts else ''


def emit(labels, rows, fmt, out_dir, basename='paper_table', rows_b=None, pair_note=None, caption=None, label=None):
    """rows_b: a second dataset's rows over the SAME labels; the
    tex then shows every cell as 'a / b' (emulated-volume deployments / APNIC-volume
    deployments), bold per dataset, and folded latency+congestion cells stack the two
    members on two lines. pair_note is the caption sentence that explains the pairing."""
    os.makedirs(out_dir, exist_ok=True)
    # labels are 'Group|Sub'; derive the two header rows. HEADER_TEXT
    # renames for display only -- DIRECTION lookup keeps original labels.
    groups = []
    for l in labels:
        g = HEADER_TEXT.get(l.split('|')[0], l.split('|')[0])
        if groups and groups[-1][0] == g:
            groups[-1][1] += 1
        else:
            groups.append([g, 1])
    subs = [HEADER_TEXT.get(l.split('|', 1)[1], l.split('|', 1)[1])
            for l in labels]
    # per-column precision: site-cost differences live in the 3rd/4th
    # decimal
    _precs = [4 if 'Wgt avg site cost' in l else 2 for l in labels]
    w = max(len(d) for _k, d in METHODS) + 2
    line = '  ' + ' ' * w
    for g, n in groups:
        line += '| {:^{gw}s} '.format(g[:22 * n], gw=24 * n - 2)
    print('\n' + line)
    print('  ' + ' ' * w + ' | '.join('{:>22s}'.format(x[:22]) for x in subs))
    for _key, disp in METHODS:
        print('  {:<{w}s}'.format(disp, w=w)
              + ' | '.join('{:>22s}'.format(_fmt(c, prec=p))
                           for c, p in zip(rows[disp], _precs)))
    if fmt in ('latex', 'all'):
        pth = os.path.join(out_dir, basename + '.tex')
        trows, tprecs = _tex_normalized(labels, rows)
        tlabels, trows, tprecs, pair_headers = _tex_pair_columns(labels, trows, tprecs)
        trows_b = None
        if rows_b is not None:
            _tb, _pb = _tex_normalized(labels, rows_b)
            _lb, trows_b, _pb, _hb = _tex_pair_columns(labels, _tb, _pb)
            assert _lb == tlabels, 'paired dataset folded to different columns'

        def _cell(ca, cb, p):
            """one tex cell: 'a' alone, or 'a / b' per dataset (folded pairs stack)."""
            if cb is None:
                return _fmt_pair(ca, p)
            if isinstance(ca, tuple) and ca and ca[0] == 'pair':
                ps = p if isinstance(p, tuple) else (p,) * (len(ca) - 1)
                lines = [_fmt(x, latex=True, prec=pp, with_std=False) + ' / '
                         + _fmt(y, latex=True, prec=pp, with_std=False)
                         for x, y, pp in zip(ca[1:], cb[1:], ps)]
                return '\\makecell{' + ' \\\\ '.join(lines) + '}'
            return _fmt(ca, latex=True, prec=p, with_std=False) + ' / ' + _fmt(cb, latex=True, prec=p, with_std=False)
        # regroup on the folded labels
        groups = []
        for l in tlabels:
            g = HEADER_TEXT.get(l.split('|')[0], l.split('|')[0])
            if groups and groups[-1][0] == g:
                groups[-1][1] += 1
            else:
                groups.append([g, 1])
        subs = [l.split('|', 1)[1] for l in tlabels]
        ncols = 1 + len(tlabels)
        with open(pth, 'w') as f:
            f.write('% generated by evaluations/generate_paper_table.py\n')
            # table*: spans both columns of a twocolumn paper, pinned to
            # the top of a page; resizebox compresses the wide tabular
            # to full text width (an inline tabular would render in one
            # column and run off the page)
            f.write('\\begin{table*}[!t]\n\\centering\n'
                    '\\setlength{\\tabcolsep}{2pt}\n'
                    '\\resizebox{\\textwidth}{!}{%\n')
            # full grid: a vertical rule around every column, a horizontal
            # rule under every row
            f.write('\\begin{tabular}{|l|' + '|'.join('r' * n for _g, n in groups) + '|}\n\\hline\n')
            # stub cell of the group row: 'Objectives'
            def _group_cell(g, n):
                disp = TEX_GROUP_DISPLAY.get(g, g)
                refs = TEX_SECREFS.get(g) or []
                if disp.startswith('\\') and ' ' not in disp:
                    # a house macro cannot be word-wrapped by us, so let
                    # LaTeX break it inside a parbox sized to the columns it
                    # spans (keeping the macro AND the wrapping); the paper
                    # sections for the objective go on a line below
                    if refs:
                        disp = disp + ' \\\\ (\\cref{' + ','.join(refs) + '})'
                    font = TEX_GROUP_FONT.get(g, '')
                    return '\\multicolumn{{{}}}{{c|}}{{\\parbox{{{:.1f}cm}}{{\\centering {}{}}}}}'.format(
                        n, max(1.9, 1.7 * n), (font + ' ') if font else '', disp)
                return '\\multicolumn{{{}}}{{c|}}{{{}}}'.format(
                    n, _wrap_tex_header(disp, width=max(14, 12 * n)))   # wrap per spanned column
            f.write('\\textbf{Objectives} & ' + ' & '.join(_group_cell(g, n) for g, n in groups) + ' \\\\\n\\hline\n')   # bold stub
            # LaTeX-escape header labels (a bare % in '% cong ...' would
            # comment out the row terminator)
            # per-group override first ('Group|Sub' key, e.g. the frozen
            # group's 'Latency (ms)' reads 'Failure latency (ms)'), then
            # the bare label
            _esc = [_wrap_tex_header(pair_headers.get(l) or TEX_SUB_DISPLAY.get(
                        l, TEX_SUB_DISPLAY.get(x, x)), width=(18 if l in pair_headers else None))
                    for l, x in zip(tlabels, subs)]
            # 'Baseline / Solution' on two lines, bold
            f.write('\\makecell[l]{\\textbf{Baseline} \\\\ \\textbf{Solution}} & ' + ' & '.join(_esc) + ' \\\\\n\\hline\n')
            for _key, disp in METHODS:
                # tex = the artifact the paper includes: means only, no +/-
                name = TEX_METHOD_DISPLAY.get(disp, disp)
                if disp in REFERENCE_METHODS:
                    # footnoted: unrealistic optimal; \small keeps the long
                    # 'One-per-Peering' from widening the method column
                    name = '{\\footnotesize ' + name + '$^{1}$}'   # a step smaller than \small
                f.write(name + ' & '
                        + ' & '.join(_tex_cell_shade(j, trows, c, trows_b, (trows_b[disp][j] if trows_b is not None else None))
                                     + _cell(c, (trows_b[disp][j] if trows_b is not None else None), p)
                                     for j, (c, p) in enumerate(zip(trows[disp], tprecs)))
                        + ' \\\\\n\\hline\n')
            f.write('\\multicolumn{{{}}}{{l}}{{\\footnotesize {}}} \\\\\n'.format(
                ncols, TEX_FOOTNOTE))
            f.write('\\end{tabular}\n')
            # caption: a short default (override with `caption`); the
            # normalization / frozen-failover explanations belong in the
            # paper text, not here
            _cap = caption or '\\sparse outperforms every feasible solution on every metric. Dark blue (good) and dark red (bad) shading indicate relative performance.'
            if rows_b is not None:
                _cap += ' ' + (pair_note or 'Each cell: emulated-volume deployments / APNIC-volume deployments; '
                                            'two-line cells stack the two metrics named in the header.')
            f.write('}\n\\caption{' + _cap + '}\n'
                    '\\label{tab:' + (label or basename) + '}\n'
                    '\\end{table*}\n')
        print('\n  wrote {}'.format(pth))
    if fmt in ('csv', 'all'):
        pth = os.path.join(out_dir, basename + '.csv')
        with open(pth, 'w') as f:
            disp_labels = ['{}|{}'.format(
                HEADER_TEXT.get(l.split('|')[0], l.split('|')[0]),
                HEADER_TEXT.get(l.split('|', 1)[1], l.split('|', 1)[1]))
                for l in labels]
            f.write('method,' + ','.join(disp_labels) + '\n')
            # direction row: downstream readers use this instead of keeping
            # a (stale-prone) duplicate heuristic of which way is better
            dircol = {l: d for _o, l, d, _f in COLUMNS}
            f.write('DIRECTION,' + ','.join(dircol.get(l, '<') for l in labels) + '\n')
            for _key, disp in METHODS:
                f.write(disp + ',' + ','.join(
                    '' if c[0] is None else '{:.4f}'.format(c[0])
                    for c in rows[disp]) + '\n')
        print('  wrote {}'.format(pth))
        # mean|std|n per cell: consumers that need std / n (e.g. numbers
        # quoted in the paper text) read them from here; the means CSV
        # above stays the primary format
        pth = os.path.join(out_dir, basename + '_stats.csv')
        with open(pth, 'w') as f:
            f.write('method,' + ','.join(disp_labels) + '\n')
            for _key, disp in METHODS:
                f.write(disp + ',' + ','.join(
                    '' if c[0] is None else '{:.6f}|{}|{}'.format(
                        c[0], '' if c[1] is None else '{:.6f}'.format(c[1]),
                        '' if c[2] is None else c[2])
                    for c in rows[disp]) + '\n')
        print('  wrote {}'.format(pth))


def emit_key(labels, rows, fmt, out_dir):
    """The condensed second table: KEY_COLUMNS only, same machinery."""
    want = ['{}|{}'.format(g, sub) for g, sub in KEY_COLUMNS]
    idx = [labels.index(l) for l in want if l in labels]
    missing = [l for l in want if l not in labels]
    if missing:
        print('  [key table] not in GROUPS (check KEY_COLUMNS): {}'.format(
            missing))
    if not idx:
        return
    klabels = [labels[i] for i in idx]
    krows = {disp: [rows[disp][i] for i in idx] for _k, disp in METHODS}
    print('\n  -- key metrics (this IS paper_table; everything-table '
          'is paper_table_full) --')
    emit(klabels, krows, fmt, out_dir, basename='paper_table')

def _condensed_path(dpsize, run_tag):
    return os.path.join(CACHE_DIR, 'paper_table_condensed_{}_{}.pkl'.format(
        dpsize_str(dpsize), run_tag or 'default'))


def _l1_paths(dpsize, objectives, run_tag):
    out = []
    for obj in objectives:
        tag = run_tag if obj == 'avg_latency' else '{}_{}'.format(run_tag, obj)
        out.append(pickle_path(dpsize, tag))
    return out


def _condensed_fresh(dpsize, objectives, run_tag, nsim=None):
    cp = _condensed_path(dpsize, run_tag)
    if not os.path.exists(cp):
        return False
    # the L3 key must cover the REQUEST, not just the artifacts: a
    # follow-on asking for MORE sims or different objectives is not
    # 'identical' and must not load a smaller table without training
    try:
        d = pickle.load(open(cp, 'rb'))
        if nsim is not None and (d.get('nsim') or 0) < nsim:
            return False
        if objectives and set(sorted(objectives)) - set(d.get('objectives')
                                                        or []):
            return False
    except Exception:
        return False
    ct = os.path.getmtime(cp)
    for p in _l1_paths(dpsize, objectives, run_tag):
        if os.path.exists(p) and os.path.getmtime(p) > ct:
            return False
    return True


def _save_condensed(dpsize, run_tag, labels, rows, nsim=None,
                    objectives=None):
    with open(_condensed_path(dpsize, run_tag), 'wb') as f:
        pickle.dump({'labels': labels, 'rows': rows,
                     'methods': METHODS, 'nsim': nsim,
                     'objectives': sorted(objectives or [])}, f)


def _load_condensed(dpsize, run_tag):
    d = pickle.load(open(_condensed_path(dpsize, run_tag), 'rb'))
    return d['labels'], d['rows']


def main():
    import time as _t
    t0 = _t.time()
    ap = argparse.ArgumentParser(
        description='methods x metrics paper table, one command')
    ap.add_argument('--dpsize', default='small',
                    help="synthetic deployment size: small (3 sites), decent (10), med (30), large (100)")
    ap.add_argument('--number_of_deployments', '--num_deployments', '--nsim',
                    dest='nsim', type=int, default=1,
                    help='random deployments per objective (the table averages over them)')
    ap.add_argument('--num_training_iter', '--iters', '--max-iter',
                    dest='iters', type=int, default=30,
                    help='SCULPTOR training iterations per deployment')
    ap.add_argument('--run_id', '--run-tag', dest='run_tag', default='papertable',
                    help='cache namespace: same id reuses solves + metrics, new id retrains')
    ap.add_argument('--objectives', default=','.join(DEFAULT_OBJECTIVES))
    ap.add_argument('--plan-only', action='store_true',
                    help='print coverage + commands, execute nothing')
    ap.add_argument('--format', default='all',
                    choices=['text', 'latex', 'csv', 'all'])
    ap.add_argument('--out',
                    default=os.path.join(_REPO, 'figures', 'paper_table'))
    a = ap.parse_args()
    objectives = _registry.validate_names(
        [o.strip() for o in a.objectives.split(',') if o.strip()],
        where='--objectives')
    dpsize = normalize_dpsize(a.dpsize)
    run_tag = a.run_tag
    nsim_by_obj = parse_nsim_by_objective(a.nsim, '')

    # ---- 5-SECOND PATH: fresh condensed pickle and nothing forced ----
    if (not a.plan_only and not FORCE_RESOLVE and not FORCE_REAGGREGATE
            and not FORCE_RECOMPUTE_METRICS
            and _condensed_fresh(dpsize, objectives, run_tag, nsim=a.nsim)):
        labels, rows = _load_condensed(dpsize, run_tag)
        emit(labels, rows, a.format, a.out, basename='paper_table_full')
        emit_key(labels, rows, a.format, a.out)
        print('\n  [condensed] table from L3 pickle in {:.1f}s'.format(
            _t.time() - t0))
        final_banner(t0, {}, emitted=True)
        return

    print('== coverage (dpsize={} nsim>={}) =='.format(dpsize, a.nsim))
    cov = coverage(dpsize, objectives, nsim_by_obj, run_tag)

    cell_ok = {}
    if a.plan_only:
        plan(dpsize, objectives, nsim_by_obj, run_tag, cov)
    else:
        env_extra = {}
        _forced_tags = {}
        if FORCE_RECOMPUTE_METRICS:
            env_extra['SCULPTOR_RECALC'] = FORCE_RECOMPUTE_METRICS
        for obj in objectives:
            m, _p, n, _f = cov[obj]
            covered = (m is not None and n >= nsim_for(nsim_by_obj, obj)
                       and not FORCE_RESOLVE
                       and not FORCE_RECOMPUTE_METRICS)
            if covered:
                print('\n  [{}] covered ({} sims) -- reusing'.format(obj, n))
                continue
            tag = run_tag if obj == 'avg_latency' \
                else '{}_{}'.format(run_tag, obj)
            if FORCE_RESOLVE:
                tag = '{}_r{}'.format(tag, int(_t.time()) % 100000)
                _forced_tags[obj] = tag
            cell_ok[obj] = run_objective_cell(
                obj, dpsize, nsim_for(nsim_by_obj, obj), a.iters, tag,
                env_extra=dict(env_extra))
        print('\n== re-checking coverage ==')
        cov = coverage(dpsize, objectives, nsim_by_obj, run_tag,
                       tag_overrides=_forced_tags)

    emitted = False
    if any(c[0] is not None for c in cov.values()):
        labels, rows = build_table(cov)
        if labels:
            emitted = True
            emit(labels, rows, a.format, a.out, basename='paper_table_full')
            emit_key(labels, rows, a.format, a.out)
            if not a.plan_only:
                # cache the condensed table only when every requested cell
                # is complete; a partial table must never be reused
                _ns = [n for o, (m, _p, n, _f) in cov.items()
                       if o in objectives and m is not None]
                _failed = [o for o, (m, _p, n, f) in cov.items()
                           if o in objectives and f]
                _short = [o for o, (m, _p, n, f) in cov.items()
                          if o in objectives and n < nsim_for(nsim_by_obj, o)]
                if _failed:
                    print('  [condensed] NOT saved: failed strategies in {} '
                          '-- the next call must re-solve, not reuse'
                          .format(_failed))
                elif _short:
                    print('  [condensed] NOT saved: {} below requested '
                          'coverage -- the next call must evaluate, not reuse'
                          .format(_short))
                else:
                    _achieved = min(_ns) if _ns else 0
                    _save_condensed(dpsize, run_tag, labels, rows,
                                    nsim=_achieved, objectives=objectives)
                    print('  [condensed] L3 pickle saved (nsim={}); next '
                          'identical call loads the table in seconds'
                          .format(_achieved))
    else:
        print('\n  no pickles found -- nothing to tabulate yet.')
    print('  total {:.1f}s'.format(_t.time() - t0))
    if not a.plan_only:
        final_banner(t0, cell_ok, emitted)


if __name__ == '__main__':
    main()
