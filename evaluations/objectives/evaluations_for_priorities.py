"""Evaluation for the joint_priority objective.

joint_priority solves a strict-priority-like LP (the B4/SWAN semantics):
the high-priority traffic class is served first at minimum latency, then
bulk traffic fills the remaining capacity. The LP is
`core.solve_lp_assignment.solve_joint_latency_bulk_download`, registered
under the name 'joint_priority' in generic_lp_functions.

Two scores per solution type:
  priority_by_strategy       fraction of ALL traffic (HPrio + bulk)
                             served uncongested once bulk is placed
                             (1 - fraction_congested_volume_with_bulk;
                             higher is better -- 'priority placement')
  hprio_latency_by_strategy  volume-weighted mean latency of the
                             high-priority class alone (lower better)
"""
import numpy as np

from evaluations.objectives._objective_eval_base import (
    score_all_strategies, announce)

OBJECTIVES = ('joint_priority',)


def _joint_ret(sas, adv):
    from helpers.helpers import threshold_a
    from core.solve_lp_assignment import solve_joint_latency_bulk_download
    rti, _ = sas.calculate_ground_truth_ingress(threshold_a(adv))
    ret = solve_joint_latency_bulk_download(sas, rti, 'joint_priority')
    if not ret.get('solved'):
        raise ValueError('joint-priority LP unsolved for this advertisement')
    return ret


def _hprio_latency(sas, adv):
    ret = _joint_ret(sas, adv)
    lats = np.asarray(ret['lats_by_ug'], dtype=float).flatten()
    vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
    n = min(len(lats), len(vols))
    if n == 0:
        raise ValueError('no HPrio latencies returned')
    return float(np.sum(lats[:n] * vols[:n]) / (np.sum(vols[:n]) + 1e-9))


# Links provisioned to SCULPTOR_PRIO_BULK_CAP_SCALE x the HPrio volume for every
# LPrio/HPrio-ratio computation (the paper provisions links to 5x the
# high-priority traffic volume). The cell's own capacities carry only the
# default 1.1x headroom, at which every strategy is fully congested below
# ratio 1 and the HPrio latency CDF is empty -- so the sweep must not run on
# them.
import os as _os
import contextlib as _contextlib
BULK_CAP_SCALE = float(_os.environ.get('SCULPTOR_PRIO_BULK_CAP_SCALE', '5.0'))


@_contextlib.contextmanager
def _provisioned(sas, scale=None):
    """Temporarily re-provision sas's link capacities at `scale` x anycast load
    (core.deployment_setup.get_link_capacities); the cell's capacities are restored
    on exit. scale <= 0 disables the re-provisioning."""
    scale = BULK_CAP_SCALE if scale is None else float(scale)
    if not scale or scale <= 0:
        yield
        return
    save = (getattr(sas, 'link_capacities_by_popp', None), getattr(sas, 'link_capacities', None),
            getattr(sas, 'link_capacities_arr', None))
    try:
        from core.deployment_setup import get_link_capacities
        caps = get_link_capacities(sas.output_deployment(), scale_factor=scale, verb=False)
        arr = np.array(save[2], dtype=float).copy() if save[2] is not None else np.zeros(sas.n_popp)
        for popp in sas.popps:
            arr.flat[sas.popp_to_ind[popp]] = caps[popp]
        sas.link_capacities_by_popp = caps
        sas.link_capacities = {sas.popp_to_ind[p]: caps[p] for p in sas.popps}
        sas.link_capacities_arr = arr
    except Exception as e:      # proportional fallback: caps are linear in the scale factor
        print('[prio-cap] get_link_capacities failed ({}); scaling the cell caps by {}/1.1'.format(e, scale), flush=True)
        sas.link_capacities_arr = np.asarray(save[2], dtype=float) * (scale / 1.1)
    try:
        yield
    finally:
        sas.link_capacities_by_popp, sas.link_capacities, sas.link_capacities_arr = save


def _joint_at_ratio(sas, adv, bv, rti=None):
    """Direct-driver joint LP at LPrio/HPrio ratio bv. Returns the
    fraction of HPRIO traffic congested once bulk lands
    (fraction_congested_volume_with_bulk) -- the exact metric the
    B4/SWAN paper figure plots. Bulk itself is ELASTIC (links may pack
    to the 100x bulk cap by design); the harm signal is HPrio traffic
    sharing links that bulk pushed past capacity."""
    import numpy as np
    from helpers.helpers import threshold_a
    from core.solve_lp_assignment import solve_joint_latency_bulk_download
    a = threshold_a(adv)
    base_vol = dict(sas.whole_deployment_ug_to_vol)
    sas.ug_to_bulk_vol = {ug: v * bv for ug, v in sas.ug_to_vol.items()}
    sas.whole_deployment_ug_to_bulk_vol = {
        ug: v * bv for ug, v in base_vol.items()}
    sas.whole_deployment_ug_bulk_vols = np.array(
        [sas.whole_deployment_ug_to_bulk_vol[u]
         for u in sas.whole_deployment_ugs])
    if rti is None:
        # rti is bulk-volume-independent -- callers bisecting over bv
        # should compute it once and pass it in (~10x fewer rti calcs)
        rti, _ = sas.calculate_ground_truth_ingress(a)
    ret = solve_joint_latency_bulk_download(sas, rti, 'joint_priority')
    if not ret.get('solved'):
        # infeasible at this bulk ratio = the bulk cannot be placed at
        # all -- for the bisection that IS 'fully congested', not an
        # error. Raising here would record None ('-') for exactly the
        # GOOD strategies, whose critical ratios push into infeasible
        # territory.
        return 1.0, ret
    return float(ret['fraction_congested_volume_with_bulk']), ret


def _critical_bulk_ratio(sas, adv):
    """Max LPrio/HPrio ratio keeping HPrio congestion <= 5% of HPrio
    volume, bisected. An any-congestion threshold is degenerate: the
    steady-state LP saturates some link to exactly util 1.0, so any
    bulk at all congests >0 HPrio (every strategy floored at 0.25).
    SWAN reference 4.0, B4 6.0."""
    with _provisioned(sas):
        return _critical_bulk_ratio_provisioned(sas, adv)


def _critical_bulk_ratio_provisioned(sas, adv):
    lo, hi = 0.25, 16.0
    from helpers.helpers import threshold_a
    rti, _ = sas.calculate_ground_truth_ingress(threshold_a(adv))
    # measure harm RELATIVE to the bv->0 baseline: the steady-state LP
    # leaves ties at exactly util 1.0, so a fixed slice of HPrio counts
    # congested the moment any bulk exists -- an absolute threshold
    # floors every strategy at lo. Critical = max ratio where bulk has
    # added <= 5 points of HPrio congestion beyond that baseline.
    f_lo, _ = _joint_at_ratio(sas, adv, lo, rti=rti)
    if f_lo >= 0.95:
        # already (essentially) fully congested before bulk matters --
        # the relative +5pt threshold is unreachable and would return
        # the ceiling for the WORST strategy (anycast). Floor it.
        return lo
    eps = f_lo + 0.05
    f_hi, _ = _joint_at_ratio(sas, adv, hi, rti=rti)
    if f_hi <= eps:
        return hi
    for _ in range(10):
        if hi - lo <= 0.05 * max(lo, 1e-9):
            break
        mid = 0.5 * (lo + hi)
        f, _ = _joint_at_ratio(sas, adv, mid, rti=rti)
        if f > eps:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---- bulk-volume sweep + the B4/SWAN paper figures --------------------
# Sweep points for the bulk-volume figures: congestion-vs-ratio curves
# and the HPrio-latency CDF at the ratio of interest
# (priority_bulk_traffic_congestion.pdf and
# priority_bulk_traffic_latency.pdf).
import numpy as _np

BULK_SWEEP_VALS = [round(float(x), 3) for x in _np.linspace(0.1, 9.0, 20)]
_BV_OF_INTEREST = 5.0     # latency CDF slice
_B4_RATIO, _SWAN_RATIO = 6.0, 4.0


def run(ctx):
    announce(ctx, 'evaluations_for_priorities',
             'high-priority latency and critical bulk ratio per solution type')
    score_all_strategies(ctx, _hprio_latency, 'hprio_latency_by_strategy')
    score_all_strategies(ctx, _critical_bulk_ratio, 'critical_bulk_ratio_by_strategy')
    return ctx.metrics
