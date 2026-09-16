# SCULPTOR: proof-of-concept code

This is a stripped-down, anonymized implementation of SCULPTOR, a
gradient-descent optimizer for BGP advertisement configurations, together
with the baselines it is compared against in the paper (PAINTER, AnyOpt,
unicast, anycast, and the one-prefix-per-peering optimal reference). It
reproduces the structure of the paper's main results table on **emulated**
deployments: synthetic sites, peerings, user groups, latencies, link
capacities, and routing preferences (each user group ranks the ingresses
it can reach by a uniformly random permutation).

Nothing here touches the Internet. The measurement data behind the paper's
emulated evaluation (latencies from hundreds of thousands of /24s to a
public cloud's peerings) and the code that issues BGP advertisements through
the PEERING testbed and measures them with RIPE Atlas are not included, as
sharing them would break anonymity. The optimizer, the routing model, the
traffic-allocation LPs for every objective, and the evaluation of every
table column are complete and are the same code paths the paper's numbers
came from, minus the real-data loaders.

## Setup

Python 3.10+ (developed on 3.12). No commercial solver is needed: LPs are
solved with HiGHS through SciPy.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## The one command

```bash
python evaluations/generate_paper_table.py --dpsize small --number_of_deployments 1 --num_training_iter 30
```

This trains every solution type under each of the six paper objectives on
one random 3-site deployment, evaluates them, and writes the methods ×
metrics table to `figures/paper_table/`:

- `paper_table.tex` / `.csv`: the key columns, in the paper's layout
  (MLU and intensities normalized to anycast, one-per-peering pinned on top
  as the reference, best deployable method in bold)
- `paper_table_full.tex` / `.csv`: every column the suites compute
- `paper_table_stats.csv`: mean, std and count behind every cell

Runtime on a laptop is a few minutes at `small` with 30 iterations. Every
objective cell runs in its own subprocess with its own local Ray instance,
and everything is cached under `cache/`: re-running the command with the
same `--run_id` loads the table in seconds; a new `--run_id` retrains.

### Knobs

| flag | meaning |
|---|---|
| `--dpsize` | `small` (3 sites), `decent` (10), `med` (30), `large` (100). Larger sizes need many cores and hours. |
| `--number_of_deployments` | random deployments per objective; the table averages over them |
| `--num_training_iter` | SCULPTOR gradient-descent iterations per deployment (the paper uses 150) |
| `--objectives` | comma list; default is all six paper objectives |
| `--run_id` | cache namespace |

Environment variables the code honours (all optional): `SCULPTOR_N_WORKERS`
(Ray worker pool size, default = CPU count), `SCULPTOR_DEPLOYMENT_SEED`
(pin the random deployment), `SCULPTOR_MC_NUM` (Monte Carlo routing samples
per objective evaluation), `SCULPTOR_LP_BACKEND=gurobi` (use Gurobi instead
of HiGHS if you have a license).

## Objectives

Registered once in `core/objective_registry.py`; every consumer (the table
columns, the evaluation routing, the LP dispatch) derives from that entry.

| objective | paper section | table columns |
|---|---|---|
| `max_util` | Latency + MLU | steady-state latency, max link utilization |
| `avg_latency` | Dynamic Traffic Failover | latency and % congested under single-ingress and single-site failure; critical flash-crowd and diurnal intensities |
| `frozen_prefix` | Static Traffic Failover | the same failure metrics with user→prefix assignments frozen |
| `frac_beyond_optimal` | Latency Sensitive Services | % of traffic within 10 ms of its best option |
| `joint_priority` | Traffic Classes | high-priority latency, critical bulk ratio |
| `per_site_cost` | Traffic Cost Across Sites | traffic-weighted site cost |

## Layout

```
core/
  sparse_advertisements_v3.py   SCULPTOR: the gradient-descent solver (Sparse_Advertisement_Solver),
                                the baseline drivers and compare_different_solutions
  optimal_adv_wrapper.py        shared state: deployment, routing model, measurement bookkeeping
  path_distribution_computer.py Ray worker: Monte Carlo routing samples + one LP per sample
  worker_comms.py               worker pool management
  solve_lp_assignment.py        the traffic-allocation LPs (latency, site cost, priority classes)
  hard_objectives.py            extension LPs (MLU, latency-sensitive, frozen prefix)
  frozen_prefix.py              the static-failover (frozen user->prefix) LP
  generic_objective.py          objective -> LP dispatch, resilience-gradient objective
  objective_registry.py         THE list of objectives
  painter.py, anyopt.py         baselines
  deployment_setup.py           synthetic deployments (sites, peerings, users, capacities, priorities)
  gpshim.py                     gurobipy-shaped facade over HiGHS
helpers/                        constants and utilities
evaluations/
  generate_paper_table.py       the one command
  run_cell.py                   one objective cell (train + evaluate) in a subprocess
  eval_all_solution_types.py    builds deployments, trains every solution type
  wrapper_eval.py               failure-resilience evaluation and the critical-intensity bisection
  objectives/                   one evaluation suite per objective
```

## Adding an objective

1. Implement the allocation LP: a function `(sas, routed_through_ingress, obj, **kwargs)`
   returning `{'objective', 'solved', 'paths_by_ug', 'lats_by_ug', ...}` (see
   `core/hard_objectives.py` for examples; objectives are benefits, higher is better).
2. Add an evaluation suite under `evaluations/objectives/` exposing `OBJECTIVES` and `run(ctx)`.
3. Register an `ObjectivePlugin` in `core/objective_registry.py` naming both, plus the
   table columns. Nothing else needs editing.
