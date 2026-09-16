"""Extension (HARD) objective functions.

Objectives here exercise difficulty classes the plain avg-latency
objective does not:

  frac_beyond_optimal   threshold/indicator: fraction of volume NOT within
                        X ms of its optimal latency (capability form: the
                        min achievable excess beyond optimal + X).
                        Minimize.
  max_util              nonlinear max functional: latency + A * best
                        achievable max link utilization, A scaled so the
                        MLU term dominates. Minimize.
  frozen_prefix         joint LP over normal + failure scenarios with one
                        shared per-(ug, prefix) allocation
                        (core/frozen_prefix.py).

All are GENERIC-LP-CONTRACT implementations: same signature and return
contract as solve_lp_assignment's registered objectives, so they flow
through Generic_Objective -> solve_generic_lp_with_failure_catch ->
workers (path_distribution_computer) exactly like 'avg_latency'. Call
`register()` (or set SCULPTOR_XOBJS=1) to insert them into
solve_lp_assignment.generic_lp_functions at driver AND worker startup.
Tunables ride lp_kwargs (frac_beyond_x, mlu_alpha, best_lats).

Pure math lives in _frac_beyond / _max_util_from_ret / vols-helpers so
unit tests cover it without a solver.
"""
import argparse
import json
import os
import os as _os
import sys

import numpy as np

from core.solve_lp_assignment import obj_round

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# ---------------------------------------------------------------------------
# Pure math helpers (unit-tested without a solver)
# ---------------------------------------------------------------------------

def _ug_vols_for(sas, n):
    """Volume vector matching a lats_by_ug of length n (worker and
    driver objects can expose either vols attribute)."""
    for attr in ('whole_deployment_ug_vols', 'ug_vols'):
        v = getattr(sas, attr, None)
        if v is not None and len(np.asarray(v).flatten()) == n:
            return np.asarray(v, dtype=float).flatten()
    return np.ones(n)


def _perf_floor_best_lats(sas, n):
    """Capacity-blind per-UG optimal: min latency over each UG's routes.
    Available identically on driver and workers (ug_perfs); the
    capacity-aware alternative (LP under one-per-peering) is the
    driver-side best_lats_by_ug() below -- pass it via lp_kwargs
    best_lats when scoring."""
    perfs = getattr(sas, 'whole_deployment_ug_perfs', None) or sas.ug_perfs
    ugs = getattr(sas, 'whole_deployment_ugs', None) or sas.ugs
    if len(ugs) != n:
        ugs = sas.ugs
    return np.asarray([min(perfs[ug].values()) for ug in ugs], dtype=float)


def _frac_beyond(lats, best_lats, x, vols):
    gaps = np.asarray(lats, dtype=float) - np.asarray(best_lats, dtype=float)
    return float(np.average(gaps > x, weights=np.asarray(vols, dtype=float)))


def _max_util_from_ret(ret, caps, n_popps, sas=None):
    """Max over real links of assigned volume / capacity.

    Loads are rebuilt from paths_by_ug (vol_pct x ug volume) when
    possible: the ret['vols_by_poppi'] convention is inconsistent across
    LP layers -- driver LPs return it already divided by capacity
    (utilization) while the persistent worker LP returns raw volumes, so
    consuming it directly double-divides on the driver. paths_by_ug's
    vol_pct is a fraction of the UG's own volume in every layer, so it
    is convention-proof. Falls back to vols_by_poppi (assumed raw
    volumes) when paths_by_ug or sas is unavailable."""
    caps = np.asarray(caps, dtype=float).flatten()[:n_popps]
    pbu = ret.get('paths_by_ug')
    if pbu and sas is not None:
        vols = _ug_vols_for(sas, len(np.asarray(
            ret['lats_by_ug']).flatten()))
        loads = np.zeros(n_popps)
        for ug, pathvols in pbu.items():
            ui = int(ug) if isinstance(ug, (int, np.integer)) else None
            if ui is None or ui >= len(vols):
                continue
            for pv in pathvols:
                poppi, vol_pct = (pv if isinstance(pv, (list, tuple))
                                  else (pv, 1.0))
                if int(poppi) < n_popps:
                    loads[int(poppi)] += float(vol_pct) * float(vols[ui])
    else:
        vols_by_poppi = ret['vols_by_poppi']
        if isinstance(vols_by_poppi, dict):
            loads = np.zeros(n_popps)
            for poppi, v in vols_by_poppi.items():
                if int(poppi) < n_popps:
                    loads[int(poppi)] = float(np.sum(v))
        else:
            loads = np.asarray(
                vols_by_poppi, dtype=float).flatten()[:n_popps]
    with np.errstate(divide='ignore', invalid='ignore'):
        utils = np.where(caps > 0, loads / caps, 0.0)
    return float(np.max(utils)) if len(utils) else 0.0


# ---------------------------------------------------------------------------
# Generic-LP-contract objectives (registerable; worker-compatible).
# ---------------------------------------------------------------------------

_OWN_KWARGS = ('adv', 'best_lats', 'frac_beyond_x', 'mlu_alpha',
               'popp_failure_sample_k')


def _inner_kwargs(kwargs):
    return {k: v for k, v in kwargs.items() if k not in _OWN_KWARGS}


def solve_lp_frac_beyond_optimal(sas, routed_through_ingress, obj, **kwargs):
    """objective = volume-weighted fraction of UGs more than X ms above
    their optimal latency (lower better). lp_kwargs: frac_beyond_x
    (default 10), best_lats (default: capacity-blind per-UG floor)."""
    from core.solve_lp_assignment import solve_generic_lp_with_failure_catch
    x = float(kwargs.get('frac_beyond_x', 10.0))
    steady = solve_generic_lp_with_failure_catch(
        sas, routed_through_ingress, 'avg_latency', **_inner_kwargs(kwargs))
    if not steady.get('solved'):
        return steady
    lats = np.asarray(steady['lats_by_ug'], dtype=float).flatten()
    best = kwargs.get('best_lats')
    if best is None:
        best = _perf_floor_best_lats(sas, len(lats))
    # SCULPTOR_FRAC_BEYOND_REL=0.10: threshold is 10% OF each UG's
    # optimal instead of absolute-ms frac_beyond_x. Env so workers agree
    # with the driver without lp_kwargs plumbing.
    rel = os.environ.get('SCULPTOR_FRAC_BEYOND_REL')
    if rel is not None:
        x = float(rel) * np.asarray(best, dtype=float)
    out = dict(steady)
    # generic-LP convention: 'objective' is a BENEFIT (higher better;
    # avg_latency returns ~-avg_lat). Negate our minimize-quantity.
    out['steady_avg_lat'] = -float(steady['objective'])
    out['frac_beyond_x'] = float(rel) if rel is not None else x
    out['frac_beyond'] = _frac_beyond(lats, best, x, _ug_vols_for(sas, len(lats)))
    # SCALAR = CAPABILITY metric (invariant: nothing may score better
    # than one-per-peering): min achievable volume-weighted excess-ms
    # beyond (optimal + x) over the adv's ingress options -- the hinge LP
    # (solve_lp_assignment.solve_min_hinge_excess) is monotone in the
    # option set, so opp is an exact floor. The assignment-derived frac
    # stays available as the 'frac_beyond' component (a constrained
    # advertisement CAN beat opp on that one). REL mode keeps per-UG
    # thresholds. SCULPTOR_FRACB_SCALAR=assign uses the assignment
    # fraction as the scalar instead.
    if os.environ.get('SCULPTOR_FRACB_SCALAR', 'hinge') == 'hinge':
        try:
            from core.solve_lp_assignment import solve_min_hinge_excess
            base = np.asarray(best, dtype=float)
            if np.ndim(x):                      # REL mode: per-UG threshold
                thr_base, thr_ms = base + np.asarray(x, dtype=float), 0.0
            else:
                thr_base, thr_ms = base, float(x)
            excess, _, fb_cap = solve_min_hinge_excess(
                sas, routed_through_ingress, thr_base, x_ms=thr_ms)
            if excess is not None:
                out['hinge_excess_ms'] = float(excess)
                out['frac_beyond_capability'] = (float(fb_cap)
                                                if fb_cap is not None else None)
                out['objective'] = obj_round(-float(excess))
                return out
        except Exception as e:
            print('[fracb] hinge LP failed ({}); assignment scalar'.format(e))
    out['objective'] = obj_round(-out['frac_beyond'])
    return out


def solve_lp_max_util(sas, routed_through_ingress, obj, **kwargs):
    """STANDALONE MLU objective. A first-class generic objective:

        objective = -( A*minMLU + routed_lat + G*bad_frac )

    - minMLU: BEST-ACHIEVABLE peak utilization for the advertisement
      (solve_lp_assignment.solve_min_mlu, THE canonical LP).
      Routing ALL reachable users is a hard conservation constraint
      inside every LP here -- shedding is never a solver freedom.
    - A = SCULPTOR_MLU_WEIGHT_MULT (default 10) x the vol-weighted
      per-UG optimal-latency floor: MLU carries ~10x the latency
      term's weight, so latency is a tie-break, not a goal.
    - G = 3*A per unit stranded fraction: an advertisement that leaves
      users with NO ingress at all (the only shedding channel) pays
      strictly more than any achievable MLU gain -- learning to
      not-route is provably unprofitable -- while staying at the
      tens-of-ms scale (NEVER the sentinel latency, for gradient
      stability).
    Note: the peak utilization of a latency-optimal split (the force_mlu
    fallback's Y) is a latency-greedy concentration artifact and must
    not be used as this objective."""
    from core.solve_lp_assignment import solve_generic_lp_with_failure_catch
    from core.solve_lp_assignment import solve_min_mlu
    from helpers.constants import NO_ROUTE_LATENCY
    steady = solve_generic_lp_with_failure_catch(
        sas, routed_through_ingress, 'avg_latency', **_inner_kwargs(kwargs))
    if not steady.get('solved'):
        return steady
    lats = np.asarray(steady['lats_by_ug'], dtype=float).flatten()
    vols = _ug_vols_for(sas, len(lats))
    floor_mean = float(np.average(_perf_floor_best_lats(sas, len(lats)),
                                  weights=vols))
    A = float(os.environ.get('SCULPTOR_MLU_WEIGHT_MULT', '10')) * floor_mean
    G = 3.0 * A
    try:
        mlu, _ = solve_min_mlu(sas, routed_through_ingress)
    except Exception as e:
        print('[max_util] min-MLU LP failed ({}); assignment peak'.format(e))
        mlu = None
    if mlu is None:
        mlu = _max_util_from_ret(steady, sas.link_capacities_arr,
                                 sas.n_popps, sas=sas)
    # sentinel-scale decomposition (as lat_plus): routed-only latency +
    # stranded/congested volume fraction
    tv = float(np.sum(vols))
    S = float(np.sum(lats * vols))
    bad_w = np.clip((lats - 200.0) / max(NO_ROUTE_LATENCY - 200.0, 1.0),
                    0.0, 1.0)
    B = float(np.sum(bad_w * vols))
    routed_lat = max(0.0, S - NO_ROUTE_LATENCY * B) / max(tv - B, 1e-9)
    bad_frac = B / max(tv, 1e-9)
    out = dict(steady)
    out['max_util'] = float(mlu)
    out['steady_avg_lat'] = routed_lat
    out['bad_frac'] = bad_frac
    out['mlu_alpha'] = A
    out['objective'] = obj_round(-(A * float(mlu) + routed_lat + G * bad_frac))
    return out


def solve_lp_frozen_prefix(sas, routed_through_ingress, obj, **kwargs):
    """Joint per-(ug, prefix) LP over normal + sampled popp-failure
    scenarios with ONE shared allocation (the freeze is structural).
    Implementation in core/frozen_prefix.py; lazy import to keep this
    module's import graph flat."""
    from core.frozen_prefix import solve_lp_frozen_prefix as _impl
    return _impl(sas, routed_through_ingress, obj, **kwargs)


# DERIVED from the central registry (core/objective_registry.py): every
# plugin whose `lp` points at a function in this module lands here. Adding
# an extension objective = defining its function above + one plugin entry.
from core.objective_registry import extension_lp_functions as _extension_lps
REGISTERED_OBJECTIVES = _extension_lps()


def register():
    """Insert these objectives into solve_lp_assignment's registry. Call at
    driver AND worker startup (workers import their own module copies) to
    make them selectable via generic_objective='<name>'."""
    from core.solve_lp_assignment import generic_lp_functions
    generic_lp_functions.update(REGISTERED_OBJECTIVES)
    return sorted(REGISTERED_OBJECTIVES)


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------


# Self-registration. solve_lp_assignment.py registers these from its
# tail, which works when IT is imported first; importing
# core.hard_objectives first hits the import cycle mid-initialisation
# and the tail hook logs "registration FAILED" -- leaving max_util /
# frac_beyond_optimal undispatchable depending purely on import order.
# Registering here too makes it order-independent; both paths are
# idempotent dict.update calls.
if _os.environ.get('SCULPTOR_XOBJS', '0') == '1':
    try:
        register()
    except Exception as _e:  # pragma: no cover
        print('[xobjs] self-registration deferred: {}'.format(_e))
