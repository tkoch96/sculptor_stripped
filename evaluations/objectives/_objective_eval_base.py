"""Shared scaffolding for the non-latency objective evaluations.

Each objective suite answers the same question -- *how do the six solution
types compare under THIS objective?* -- so the mechanics of scoring every
strategy's advertisement and drawing a bar comparison are factored here. What
differs is the scoring function, which each suite supplies.

This deliberately does NOT reuse the latency+resilience phases. Those read
`latency_delta_*` and weight by UG volume; applied to an MLU or priority
optimisation they produce plausible-looking numbers that mean nothing, which
is why the suites are kept separate.
"""
import os
import traceback

import numpy as np


def sim_sas(ctx, sim):
    """The eval object for THE SIM'S OWN deployment, not ctx.sas's: ctx.sas
    is whichever object was current when the hook ran -- the LAST sim's --
    and scoring one sim's advertisements against another sim's capacities
    and priorities gives meaningless numbers. Driver-side LPs only, so no
    worker pool is attached. Cached per sim on the ctx."""
    cache = getattr(ctx, '_per_sim_sas', None)
    if cache is None:
        cache = ctx._per_sim_sas = {}
    sas = cache.get(sim)
    if sas is None:
        dep = (ctx.metrics.get('deployment') or {}).get(sim)
        if dep is not None:
            from core.sparse_advertisements_v3 import Sparse_Advertisement_Eval
            kwa = dict(ctx.sas.get_init_kwa()) if ctx.sas is not None else {}
            kwa.pop('save_run_dir', None)
            sas = Sparse_Advertisement_Eval(dep, **kwa)
        else:
            sas = ctx.sas   # single-sim / legacy pickles
        cache[sim] = sas
    return sas


def score_all_strategies_multi(ctx, score_multi, metric_keys):
    """Like score_all_strategies but ONE evaluation per advertisement fills
    SEVERAL metric keys: `score_multi(sas, adv, strategy) -> {key: float|None}`.
    Use when the per-adv computation is expensive (e.g. an exhaustive
    failure sweep) and several columns fall out of it. A strategy that
    raises gets None under every key and is reported, not fatal."""
    metrics = ctx.metrics
    for k in metric_keys:
        metrics.setdefault(k, {})
    for sim in range(ctx.N_TO_SIM):
        rets = (metrics.get('compare_rets') or {}).get(sim) or {}
        advs = rets.get('adv_solns') or {}
        for k in metric_keys:
            metrics[k].setdefault(sim, {})
        sas = sim_sas(ctx, sim)
        for strategy in ctx.soln_types:
            try:
                adv = advs[strategy][0]
            except (KeyError, IndexError):
                print("[{}] no solution for {}".format(metric_keys[0], strategy))
                for k in metric_keys:
                    metrics[k][sim][strategy] = None
                continue
            try:
                out = score_multi(sas, adv, strategy) or {}
            except Exception:
                print("[{}] scoring failed for {}".format(metric_keys[0], strategy))
                traceback.print_exc()
                out = {}
            for k in metric_keys:
                v = out.get(k)
                metrics[k][sim][strategy] = (None if v is None or not np.isfinite(v)
                                             else float(v))
    return {k: metrics[k] for k in metric_keys}


def score_all_strategies(ctx, score_one, metric_key):
    """Score every solved advertisement with `score_one(sas, adv) -> float`.

    Writes metrics[metric_key][sim][strategy] and returns that dict. A
    strategy that raises is recorded as None and reported, rather than
    aborting the comparison -- the point of this evaluation is the spread
    across strategies, so one bad arm should not cost you the other five.
    """
    metrics = ctx.metrics
    metrics.setdefault(metric_key, {})
    for sim in range(ctx.N_TO_SIM):
        rets = (metrics.get('compare_rets') or {}).get(sim) or {}
        advs = rets.get('adv_solns') or {}
        metrics[metric_key].setdefault(sim, {})
        sas = sim_sas(ctx, sim)
        for strategy in ctx.soln_types:
            try:
                adv = advs[strategy][0]
            except (KeyError, IndexError):
                print("[{}] no solution for {}".format(metric_key, strategy))
                metrics[metric_key][sim][strategy] = None
                continue
            try:
                metrics[metric_key][sim][strategy] = float(score_one(sas, adv))
            except Exception:
                print("[{}] scoring failed for {}".format(metric_key, strategy))
                traceback.print_exc()
                metrics[metric_key][sim][strategy] = None
    return metrics[metric_key]


def announce(ctx, module_name, what):
    print('\n' + '=' * 66)
    print('{} -- objective={} dpsize={}'.format(module_name, ctx.objective, ctx.dpsize))
    print(what)
    print('=' * 66)


def objective_value_scorer(objective, lp_kwargs=None):
    """score_one that RE-EVALUATES the objective function itself on a
    stored advertisement. The solve-time 'objective' is recorded under
    per-strategy code paths (e.g. Unicast's stranding is free under
    min-MLU's exclusion), so Obj columns built from it would compare
    apples to oranges; instead this does one LP evaluation per adv, with
    the identical function for every strategy, on the sim's own
    deployment. Dispatches through the same registry the solver uses, so
    stranded pseudo-paths carry NO_ROUTE_LATENCY inside the model."""
    def _x(sas, adv):
        from helpers.helpers import threshold_a
        from core.solve_lp_assignment import solve_generic_lp_with_failure_catch
        a = threshold_a(adv)
        rti, _ = sas.calculate_ground_truth_ingress(a)
        ret = solve_generic_lp_with_failure_catch(sas, rti, objective, adv=a,
                                                  **(lp_kwargs or {}))
        if not ret.get('solved'):
            raise ValueError('objective LP unsolved for this advertisement')
        return float(ret['objective'])
    return _x
