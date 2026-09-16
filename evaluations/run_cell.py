"""One paper-table cell, in its own process.

Trains every solution type (SCULPTOR, PAINTER, AnyOpt, unicast, anycast and
the one-per-peering reference) under the objective named by
``SCULPTOR_GENERIC_OBJECTIVE`` on ``--nsim`` random deployments of
``--dpsize``, then runs that objective's evaluation suite
(``evaluations/objectives/``). Results land in the per-cell metrics pickle
under ``cache/`` (see ``evaluations/wrapper_eval.global_performance_metrics_fn``)
which ``generate_paper_table.py`` reads.

``generate_paper_table.run_objective_cell`` launches this script once per
objective so each cell gets a fresh local Ray instance. It judges success on
the ``ALL DONE`` banner printed at the end, never on the exit code -- and the
banner reports success only if every strategy on every deployment produced
an advertisement (the training loop catches exceptions per strategy, so a
dead worker would otherwise pass silently).

    SCULPTOR_GENERIC_OBJECTIVE=max_util python evaluations/run_cell.py \\
        --dpsize small --nsim 1 --max-iter 30
"""
import argparse
import os
import pickle
import sys
import time
import traceback

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


def _missing_solutions(dpsize, nsim, soln_types):
    from evaluations.wrapper_eval import global_performance_metrics_fn
    fn = global_performance_metrics_fn(dpsize)
    if not os.path.exists(fn):
        return ['<no metrics pickle at {}>'.format(fn)]
    m = pickle.load(open(fn, 'rb'))
    missing = []
    for ri in range(nsim):
        advs = ((m.get('compare_rets') or {}).get(ri) or {}).get('adv_solns') or {}
        for s in soln_types:
            if not advs.get(s):
                missing.append('sim {} {}'.format(ri, s))
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dpsize', default='small',
                    help="synthetic deployment size: small (3 sites), decent (10), med (30), large (100)")
    ap.add_argument('--nsim', type=int, default=1, help='number of random deployments')
    ap.add_argument('--max-iter', type=int, default=30, help='SCULPTOR training iterations per deployment')
    ap.add_argument('--port', type=int, default=None, help='vestigial; deployments carry the field')
    a = ap.parse_args()

    os.environ['SCULPTOR_MAX_ITER'] = str(a.max_iter)
    os.environ.setdefault('SCULPTOR_XOBJS', '1')   # extension objectives register at import

    from helpers.constants import DEFAULT_PORT
    from evaluations.wrapper_eval import global_soln_types
    from evaluations.eval_all_solution_types import evaluate_all_metrics

    objective = os.environ.get('SCULPTOR_GENERIC_OBJECTIVE', 'avg_latency')
    port = a.port if a.port is not None else DEFAULT_PORT
    print('[cell] objective={} dpsize={} nsim={} max_iter={}'.format(
        objective, a.dpsize, a.nsim, a.max_iter), flush=True)
    t0 = time.time()
    ok = False
    try:
        evaluate_all_metrics(a.dpsize, port, nsim=a.nsim)
        missing = _missing_solutions(a.dpsize, a.nsim, global_soln_types)
        if missing:
            print('[cell] FAILED: no advertisement for {} -- read the tracebacks above'
                  .format(', '.join(missing)), flush=True)
        else:
            ok = True
    except KeyboardInterrupt:
        raise
    except Exception:
        traceback.print_exc()
    wall = time.time() - t0
    print('[sweep] ALL DONE in {:.1f}s. {}/1 sizes ok'.format(wall, 1 if ok else 0), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
