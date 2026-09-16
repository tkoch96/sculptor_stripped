"""Evaluation for the per_site_cost objective.

per_site_cost is avg_latency + alpha * sum(active site cost), so the
comparison that matters is how many sites each solution type keeps lit --
that is the term the objective trades latency against.

Scores each advertisement by its active-site count: the number of PoPs with
at least one popp advertised on any prefix. That is a property of the
advertisement itself, so it needs no LP solve and cannot fail the way a
scoring solve can.
"""
import numpy as np

from evaluations.objectives._objective_eval_base import (
    score_all_strategies, announce)

OBJECTIVES = ('per_site_cost',)


def _weighted_site_cost(sas, adv):
    """Traffic-weighted site cost: solve the objective's own LP for the
    advertisement, then sum(site_cost[pop] * volume landing on pop) /
    total volume. Unlike the active-site count (identical across
    solutions when every strategy lights all sites), this reflects HOW
    MUCH traffic each solution parks on expensive sites."""
    from helpers.helpers import threshold_a
    from core.solve_lp_assignment import solve_generic_lp_with_failure_catch
    a = threshold_a(adv)
    rti, _ = sas.calculate_ground_truth_ingress(a)
    ret = solve_generic_lp_with_failure_catch(sas, rti, 'per_site_cost', adv=a)
    if not ret.get('solved'):
        raise ValueError('site-cost LP unsolved')
    vols_by_poppi = ret.get('vols_by_poppi')
    if not vols_by_poppi:
        raise ValueError('LP returned no per-popp volumes')
    costs = sas.site_costs
    num = den = 0.0
    for poppi, vol in vols_by_poppi.items():
        try:
            pop = sas.popps[int(poppi)][0]
        except (IndexError, ValueError, TypeError):
            continue
        v = float(vol)
        num += float(costs.get(pop, 0.0)) * v
        den += v
    return num / den if den > 0 else None


def run(ctx):
    announce(ctx, 'evaluations_for_site_cost', 'traffic-weighted site cost per solution type')
    score_all_strategies(ctx, _weighted_site_cost, 'weighted_site_cost_by_strategy')
    return ctx.metrics
