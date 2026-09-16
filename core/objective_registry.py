"""The single place an objective is declared.

Every consumer of the objective list derives it from `PLUGINS` below: the
extension-LP dict (core/hard_objectives.REGISTERED_OBJECTIVES), the
training-policy map (core/generic_objective.OBJECTIVE_CLASSES), the
evaluation-suite router (evaluations/objectives/objective_hooks._ROUTES)
and the paper table (evaluations/generate_paper_table.py: column specs,
key columns, required metric key, TeX labels, defaults and aliases).
Adding an objective means adding one ObjectivePlugin here (plus its LP
function, evaluation suite module, and any training-policy subclass, which
the plugin points at by dotted path). Keeping the declaration in one place
prevents an objective from being registered for training but left unrouted
for evaluation, or from satisfying a coverage check with another
objective's output.

This module is deliberately import-light (dataclasses + importlib only):
LP functions and classes are referenced as 'package.module:attr' strings
and resolved on demand, so the registry can be imported from anywhere in
core/ or evaluations/ without creating a cycle.

Per-consumer views (each consumer calls exactly one of these):
  extension_lp_functions()   core/hard_objectives.REGISTERED_OBJECTIVES
  lp_name_for(name)          the string the LP registry dispatches on
  training_classes()         core/generic_objective.OBJECTIVE_CLASSES
  eval_routes()              evaluations/objectives/objective_hooks._ROUTES
  required_metric_keys()     generate_paper_table.OBJECTIVE_REQUIRED_KEY
  table_groups()             generate_paper_table.GROUPS (column specs)
  key_columns()              generate_paper_table.KEY_COLUMNS
  tex_group_display() / tex_sub_display()
  paper_table_defaults()     generate_paper_table.DEFAULT_OBJECTIVES
  aliases()                  generate_paper_table.OBJECTIVE_ALIASES

Intent JSON files (evaluations/intents/*.json) stay data; `validate_names`
checks any objective list against the registry.
"""
import importlib
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class ObjectivePlugin:
	# --- identity ---------------------------------------------------------
	name: str
	description: str = ''
	aliases: Tuple[str, ...] = ()
	# --- solver -----------------------------------------------------------
	# 'pkg.mod:function' for an EXTENSION LP registered into
	# solve_lp_assignment.generic_lp_functions by core/hard_objectives.
	# '' = the LP is built into solve_lp_assignment itself.
	lp: str = ''
	# the string the generic-LP dispatcher is called with (defaults to name;
	# joint_priority's LP is also registered as 'joint_latency_bulk_download').
	lp_name: str = ''
	# 'pkg.mod:Class' Generic_Objective subclass owning the TRAINING policy
	# (gradient components, gamma annealing, per-call LP kwargs). '' = base.
	training_class: str = ''
	# --- the objective's own tunables -------------------------------------
	# Default LP kwargs -- the objective's NATURAL levers (penalties, gamma,
	# sample sizes ...), declared here and nowhere else. Flow: Generic_Objective
	# uses them when the driver passes no lp_kwargs; the driver forwards them
	# on every LP call and ships them to workers per flush; env vars named in
	# `lp_env_overrides` may override a lever for one run.
	lp_defaults: Dict[str, Any] = field(default_factory=dict)
	lp_env_overrides: Dict[str, str] = field(default_factory=dict)  # kwarg -> ENV
	# --- experiment driver spec ------------------------------------------
	# extra per-objective run settings: lp_kwargs, using_resilience_benefit,
	# gamma, deployment_kwargs, eval_phases, train_env. None = no spec.
	experiment: Optional[Dict[str, Any]] = None
	# --- evaluation -------------------------------------------------------
	eval_module: str = ''            # evaluations.objectives.<basename>
	required_metric_key: str = ''    # a pickle counts for this objective
	                                 # only if it holds this key
	metric_keys: Tuple[str, ...] = ()  # per-sim {soln: value} keys the suite
	                                   # writes; declared so the eval loader
	                                   # keeps them across resumes
	# --- paper table ------------------------------------------------------
	table_group: str = ''            # stored group label ('' = no columns)
	group_order: int = 999           # full-table section order
	key_order: int = 999             # pruned (paper) table section order
	# (sublabel, direction '<'|'>', extractor, *args) -- extractors are
	# resolved by name inside generate_paper_table (they close over its
	# private helpers); see generate_paper_table._EXTRACTORS.
	table_columns: Tuple[Tuple, ...] = ()
	key_columns: Tuple[str, ...] = ()   # sublabels promoted to the paper table
	tex_group: str = ''
	tex_subs: Dict[str, str] = field(default_factory=dict)
	# tex-only paired cells: (header, left sublabel, right sublabel[, left
	# fallback sublabel]) -> ONE column showing 'left / right'; the fallback
	# stands in when the left column is absent from the data (a stat the
	# stored run predates) and the header says 'subopt'.
	tex_pairs: Tuple[Tuple, ...] = ()
	# paper section labels shown under the group header as \cref{...}:
	# on-Internet result, emulated result, in that order
	tex_secrefs: Tuple[str, ...] = ()
	paper_table_default: bool = False
	default_order: int = 999      # cell run order in DEFAULT_OBJECTIVES
	# --- semantics-affecting env knobs (name -> default) ------------------
	semantic_knobs: Dict[str, str] = field(default_factory=dict)


PLUGINS: Dict[str, ObjectivePlugin] = {}


def register(plugin: ObjectivePlugin) -> ObjectivePlugin:
	if plugin.name in PLUGINS:
		raise ValueError('objective {!r} already registered'.format(plugin.name))
	PLUGINS[plugin.name] = plugin
	return plugin


def get(name: str) -> ObjectivePlugin:
	try:
		return PLUGINS[name]
	except KeyError:
		raise KeyError('unknown objective {!r}; registered: {}'.format(
			name, sorted(PLUGINS)))


def names():
	return list(PLUGINS)


def resolve(path: str):
	"""'pkg.mod:attr' -> the attribute (module imported on demand)."""
	mod, _, attr = path.partition(':')
	if not mod or not attr:
		raise ValueError('expected "pkg.mod:attr", got {!r}'.format(path))
	return getattr(importlib.import_module(mod), attr)


def canonical(name: str) -> str:
	"""Alias -> registered name (identity for unknown names)."""
	return aliases().get(name, name)


def validate_names(objs, where='objective list'):
	unknown = [o for o in objs if canonical(o) not in PLUGINS]
	if unknown:
		raise KeyError('{}: unknown objective(s) {} (registered: {})'.format(
			where, unknown, sorted(PLUGINS)))
	return [canonical(o) for o in objs]


# ----------------------------------------------------------- consumer views
def extension_lp_functions():
	return {p.name: resolve(p.lp) for p in PLUGINS.values() if p.lp}


def lp_name_for(name):
	p = PLUGINS.get(name)
	return (p.lp_name or p.name) if p else name


def training_classes():
	return {p.name: resolve(p.training_class)
			for p in PLUGINS.values() if p.training_class}


def eval_routes():
	return {p.name: p.eval_module for p in PLUGINS.values() if p.eval_module}


def required_metric_keys():
	return {p.name: p.required_metric_key
			for p in PLUGINS.values() if p.required_metric_key}


def _ordered(attr):
	return sorted((p for p in PLUGINS.values() if p.table_group),
				  key=lambda p: (getattr(p, attr), p.name))


def table_groups():
	"""[(group_label, objective_name, [(sublabel, dir, extractor, *args)])]
	in full-table section order."""
	return [(p.table_group, p.name, list(p.table_columns))
			for p in _ordered('group_order')]


def key_columns():
	"""[(group_label, sublabel)] in paper-table section order."""
	out = []
	for p in _ordered('key_order'):
		out.extend((p.table_group, sub) for sub in p.key_columns)
	return out


def tex_group_display():
	return {p.table_group: p.tex_group for p in PLUGINS.values()
			if p.table_group and p.tex_group}


def tex_sub_display():
	out = {}
	for p in PLUGINS.values():
		out.update(p.tex_subs)
	return out


def paper_table_defaults():
	return [p.name for p in sorted(PLUGINS.values(),
								  key=lambda p: (p.default_order, p.name))
			if p.paper_table_default]


def aliases():
	return {a: p.name for p in PLUGINS.values() for a in p.aliases}


def default_metric_keys():
	out = []
	for p in PLUGINS.values():
		for k in p.metric_keys:
			if k not in out:
				out.append(k)
	return out


def semantic_knobs():
	out = {}
	for p in PLUGINS.values():
		out.update(p.semantic_knobs)
	return out


def lp_kwargs_for(name, env=None):
	"""The objective's effective LP kwargs: plugin lp_defaults, then any
	env override named in lp_env_overrides (cast to the default's type).
	Empty dict for objectives that declare no levers."""
	import os as _os
	p = PLUGINS.get(name)
	if p is None or not p.lp_defaults:
		return {}
	env = _os.environ if env is None else env
	out = dict(p.lp_defaults)
	for k, var in p.lp_env_overrides.items():
		v = env.get(var)
		if v is None or v == '':
			continue
		d = out.get(k)
		try:
			out[k] = type(d)(v) if d is not None and not isinstance(d, bool) else v
		except (TypeError, ValueError):
			out[k] = v
	return out


def experiment_specs():
	"""{name: experiment spec kwargs} for an experiment driver."""
	out = {}
	for p in PLUGINS.values():
		if p.experiment is None:
			continue
		spec = dict(p.experiment)
		# NOTE: lp_defaults are NOT baked in here. Generic_Objective applies
		# lp_kwargs_for(obj) (defaults + env overrides) underneath whatever a
		# driver passes explicitly; baking defaults in as explicit kwargs would
		# make them win over the env overrides.
		spec.setdefault('lp_obj_string', p.lp_name or p.name)
		spec.setdefault('description', p.description)
		out[p.name] = spec
	return out


# ================================================================ PLUGINS ==
# Column extractor names (resolved in generate_paper_table._EXTRACTORS):
#   'mean' <key>                mean of metrics[key][sim][soln]
#   'pct' <key>                 same x100
#   'stats' <key> [inner] [scale]   cross-sim stats_* aggregate
#   'lat_split' <part>          clean|congested|stranded volume split
#   'mlu_cell_latency'          min-latency-assignment latency (MLU group)
#   'lat_res_objective'         lat + gamma*RB scalar
#   'flash_crowd' / 'diurnal'   bisected critical intensities
#   'frozen_anchor' <frozen_key> <reactive_key> <scale>
#                               frozen metric for every method; the
#                               One-per-peering row shows the re-optimized
#                               (reactive) ceiling instead
_LAT_SPLIT_COLS = (
	('Congested vol', '<', 'lat_split', 'congested'),
	('Stranded vol', '<', 'lat_split', 'stranded'),
)
_OBJ_COL = ('Objective', '>', 'mean', 'objective_value_by_strategy')

register(ObjectivePlugin(
	name='avg_latency',
	default_order=0,
	description='Minimize traffic-weighted average user latency (+ gamma * '
				'resilience benefit during training). Baseline objective.',
	aliases=('latency', 'latency_resilience'),
	training_class='core.generic_objective:LatencyPlusResilienceObjective',
	experiment=dict(eval_phases=(
		'strategy_compare', 'pct_volume_within_latency',
		'failure_resilience', 'diurnal', 'flash_crowd')),
	eval_module='evaluations_for_latency_plus_resilience',
	# the shared/default pickle: no required key (every other objective
	# must prove itself so this pickle can't satisfy their coverage)
	table_group='Latency + g*Resilience', group_order=1, key_order=1,
	table_columns=(
		('Latency (ms)', '<', 'lat_split', 'clean'),
		('Congested vol', '<', 'lat_split', 'congested'),
		('Stranded vol', '<', 'lat_split', 'stranded'),
		('Subopt normal (ms)', '<', 'stats', 'stats_best_latencies', None, -1.0),
		('Subopt PoPP-fail (ms)', '<', 'stats',
		 'stats_popp_failures_latency_optimal_specific', 'avg_latency_difference', -1.0),
		('Latency PoPP-fail (ms)', '<', 'stats',
		 'stats_popp_failures_latency_optimal', 'avg_latency_under_failure'),   # all users, non-congested
		('% cong PoPP-fail', '<', 'stats',
		 'stats_popp_failures_latency_optimal', 'frac_vol_congested', 100.0),   # all users
		('% no-route PoPP-fail', '<', 'stats',
		 'stats_popp_failures_latency_optimal', 'frac_vol_no_route', 100.0),   # all users, fully stranded
		('Affected latency PoPP-fail (ms)', '<', 'stats',
		 'stats_popp_failures_latency_optimal_specific', 'avg_latency_under_failure'),   # users whose traffic was on the failed link
		('Subopt PoP-fail (ms)', '<', 'stats',
		 'stats_pop_failures_latency_optimal_specific', 'avg_latency_difference', -1.0),
		('Latency PoP-fail (ms)', '<', 'stats',
		 'stats_pop_failures_latency_optimal', 'avg_latency_under_failure'),
		('% cong PoP-fail', '<', 'stats',
		 'stats_pop_failures_latency_optimal', 'frac_vol_congested', 100.0),
		('% no-route PoP-fail', '<', 'stats',
		 'stats_pop_failures_latency_optimal', 'frac_vol_no_route', 100.0),
		('Affected latency PoP-fail (ms)', '<', 'stats',
		 'stats_pop_failures_latency_optimal_specific', 'avg_latency_under_failure'),
		('Flash-crowd resilience', '>', 'stats', 'stats_resilience_to_congestion'),
		('Diurnal resilience', '>', 'stats', 'stats_diurnal'),
		('Objective (lat+g*RB)', '<', 'lat_res_objective'),
	),
	# affected-users latency columns stay in the full table only;
	# normal latency lives in the latency+MLU group
	key_columns=('Latency PoPP-fail (ms)', '% cong PoPP-fail',
			 'Latency PoP-fail (ms)', '% cong PoP-fail',
			 'Flash-crowd resilience', 'Diurnal resilience'),
	# paired cells: failure latency / % congested in ONE cell per failure
	# type; the absolute failure latency is a stat the stored run may
	# predate -> the suboptimality column stands in until regeneration.
	# No '% no-route' member here: with re-optimized routing any surviving
	# ingress serves a user, so it is 0 by nature; the columns stay in the
	# full table. % cong = volume on over-capacity links (wrapper_eval buckets).
	tex_pairs=(('Ingress fail: latency (ms) / % cong', 'Latency PoPP-fail (ms)', '% cong PoPP-fail', 'Subopt PoPP-fail (ms)'),
			   ('Site fail: latency (ms) / % cong', 'Latency PoP-fail (ms)', '% cong PoP-fail', 'Subopt PoP-fail (ms)'),
			   ('Flash Crowd/Diurnal Intensity (vs anycast)', 'Flash-crowd resilience', 'Diurnal resilience')),
	tex_group='\\dtf',   # macro defined by the paper's LaTeX
	tex_secrefs=('sec:failure_robustness_on_internet', 'sec:eval-failure'),
	tex_subs={
		'Subopt PoPP-fail (ms)': 'Subopt ingress-fail (ms)',
		'% cong PoPP-fail': '% cong ingress-fail',
		'Subopt PoP-fail (ms)': 'Subopt site-fail (ms)',
		'% cong PoP-fail': '% cong site-fail',
		'Latency PoPP-fail (ms)': 'Latency ingress-fail (ms)',
		'% cong PoPP-fail': '% cong ingress-fail',
		'Affected latency PoPP-fail (ms)': 'Affected latency ingress-fail (ms)',
		'Affected latency PoP-fail (ms)': 'Affected latency site-fail (ms)',
		'Flash-crowd resilience': 'Flash crowd intensity (vs anycast)',
		'Diurnal resilience': 'Diurnal intensity (vs anycast)',
	},
	paper_table_default=True,
	semantic_knobs={'SCULPTOR_USE_RESILIENCE': '1', 'SCULPTOR_GT_RB': '0'},
))

register(ObjectivePlugin(
	name='max_util',
	default_order=2,
	description='Minimize maximum link utilization (canonical best-achievable '
				'peak util); the group\'s latency column is the min-latency '
				'assignment value.',
	aliases=('mlu',),
	lp='core.hard_objectives:solve_lp_max_util',
	eval_module='evaluations_for_mlu',
	required_metric_key='mlu_by_strategy',
	metric_keys=('mlu_by_strategy',),
	table_group='MLU', group_order=0, key_order=0,
	table_columns=(
		('Latency (ms)', '<', 'mlu_cell_latency'),
		('MLU', '<', 'mean', 'mlu_by_strategy'),
	) + _LAT_SPLIT_COLS,
	key_columns=('Latency (ms)', 'MLU'),
	tex_group='\\latmlu',   # macro defined by the paper's LaTeX; no MLU abbreviation in the table
	tex_secrefs=('sec:latmlu_on_internet', 'sec:eval-steady-state'),
	tex_subs={'MLU': 'Maximum link utilization (vs anycast)'},   # ratio to anycast in the tex
	paper_table_default=True,
	semantic_knobs={'SCULPTOR_OBJ_MAXUTIL_ALPHA': '',
					'SCULPTOR_MLU_WEIGHT_MULT': ''},
))


register(ObjectivePlugin(
	name='frac_beyond_optimal',
	default_order=3,
	description='Maximize the volume within 10ms of its one-per-peering '
				'latency (trained-objective soft-LP assignment, hard 10ms '
				'count, volume counted once).',
	lp='core.hard_objectives:solve_lp_frac_beyond_optimal',
	eval_module='evaluations_for_frac_beyond_optimal',
	required_metric_key='frac_within_threshold_by_strategy',
	metric_keys=('frac_within_threshold_by_strategy',),
	table_group='Frac beyond optimal', group_order=3, key_order=3,   # before Traffic Classes
	table_columns=(
		('% within 10ms', '>', 'pct', 'frac_within_threshold_by_strategy'),
	) + _LAT_SPLIT_COLS,
	key_columns=('% within 10ms',),
	tex_group='\\lss',   # macro defined by the paper's LaTeX
	tex_secrefs=('sec:eval_lss',),
	tex_subs={'% within 10ms': '% beyond 10ms of optimal'},   # tex shows 100 - value
	paper_table_default=True,
	semantic_knobs={'SCULPTOR_FRACB_SCALAR': '',
					'SCULPTOR_FRAC_BEYOND_REL': '',
					'SCULPTOR_HINGE_NOROUTE_MS': ''},
))

register(ObjectivePlugin(
	name='joint_priority',
	default_order=4,
	description='HPrio (latency-sensitive) LP solved first, LPrio (bulk) '
				'fills around it minimizing HPrio-weighted oversubscription '
				'-- de facto strict priority queueing.',
	aliases=('priorities',),
	lp_name='joint_latency_bulk_download',
	experiment=dict(lp_kwargs={'bulk_cap_limit': 100.0},
					eval_phases=('strategy_compare', 'priority_bulk_sweep')),
	eval_module='evaluations_for_priorities',
	required_metric_key='hprio_latency_by_strategy',
	metric_keys=('hprio_latency_by_strategy', 'critical_bulk_ratio_by_strategy'),
	table_group='High + Low Priority Traffic', group_order=4, key_order=4,
	table_columns=(
		('HPrio latency (ms)', '<', 'mean', 'hprio_latency_by_strategy'),
		('Crit bulk ratio', '>', 'mean', 'critical_bulk_ratio_by_strategy'),
	) + _LAT_SPLIT_COLS,
	key_columns=('HPrio latency (ms)', 'Crit bulk ratio'),
	tex_group='\\prios',   # macro defined by the paper's LaTeX
	tex_secrefs=('sec:eval-multiple-traffic-classes',),
	paper_table_default=True,
	semantic_knobs={'SCULPTOR_BULK_SLACK_DOM': '1e3'},
))

register(ObjectivePlugin(
	name='per_site_cost',
	default_order=1,
	description='Minimize traffic-weighted (latency + site_cost_alpha * '
				'site_cost); alpha is the cost-vs-latency knob.',
	aliases=('site_cost',),
	experiment=dict(lp_kwargs={'site_cost_alpha': 100.0},
					deployment_kwargs={'cost_type': 'carbon'},
					eval_phases=('strategy_compare', 'pct_volume_within_latency',
								 'site_cost_summary')),
	eval_module='evaluations_for_site_cost',
	required_metric_key='weighted_site_cost_by_strategy',
	metric_keys=('weighted_site_cost_by_strategy',),
	table_group='Site cost', group_order=5, key_order=5,
	table_columns=(
		('Wgt avg site cost', '<', 'mean', 'weighted_site_cost_by_strategy'),
	) + _LAT_SPLIT_COLS,
	tex_subs={'Wgt avg site cost': 'Wgt avg site cost (vs anycast)'},   # ratio to anycast in the tex
	key_columns=('Wgt avg site cost',),
	tex_group='\\sitecost',   # macro defined by the paper's LaTeX
	tex_secrefs=('sec:eval-per-site-costs',),
	paper_table_default=True,
))


register(ObjectivePlugin(
	name='frozen_prefix',
	default_order=5,
	description='Joint LP over w(ug, prefix) shared across the normal '
				'scenario + per-iteration-sampled single-popp failures: '
				'normal latency + gamma * mean(failure term), soft penalties '
				'(no_route > congestion). The user->prefix freeze is '
				'structural: one static allocation, BGP fallback within the '
				'pinned prefix is the only post-failure adaptation.',
	aliases=('frozen',),
	lp='core.hard_objectives:solve_lp_frozen_prefix',
	training_class='core.generic_objective:FrozenPrefixObjective',
	# Defaults: failure block weighted 4x the normal scenario, latency scaled
	# down by 100, the heaviest 5 popps always failed, congestion priced
	# above stranding.
	lp_defaults=dict(
		frozen_gamma=4.0,               # failure-block weight vs normal
		frozen_n_fail=20,               # popps failed per iteration
		frozen_site_fail_frac=0.1,      # share of the n_fail slots that fail a
										# WHOLE SITE (0 = single-peering
										# failures only)
		frozen_top_load=5,              # of which: heaviest-loaded ALWAYS in
		frozen_explore_frac=0.5,        # uniform share of the sampled rest
		frozen_no_route_penalty=50.0,   # ms-equivalent per unit no-route
		frozen_congestion_penalty=100.0,# ms-equivalent per unit overflow
										# (above stranding: the LP otherwise
										# prefers to congest rather than strand)
		frozen_lat_scale=0.01,          # latency weight in the scalar (= the
										# penalties x10, small numbers)
		frozen_penalty_sum='no_route',  # failure penalties SUMMED over the
										# sampled failures (gamma each; latency
										# stays a mean): none|no_route|both.
										# Stranding is treated as the worse
										# outcome.
		frozen_cap_headroom=1.0,        # LP solves against caps*this (<1 =
										# slack)
		frozen_time_limit=120.0,        # training-probe solver cap; above the
										# LP's 30 s default because large
										# deployments' probes can exceed it
										# under contention, and a capped probe
										# prices as the MLU fallback
	),
	lp_env_overrides=dict(
		frozen_gamma='SCULPTOR_FROZEN_PREFIX_GAMMA',
		frozen_n_fail='SCULPTOR_FROZEN_PREFIX_N_FAIL',
		frozen_site_fail_frac='SCULPTOR_FROZEN_PREFIX_SITE_FAIL_FRAC',
		frozen_time_limit='SCULPTOR_FROZEN_PREFIX_TIME_LIMIT',
		frozen_top_load='SCULPTOR_FROZEN_PREFIX_TOP_LOAD',
		frozen_explore_frac='SCULPTOR_FROZEN_PREFIX_EXPLORE_FRAC',
		frozen_no_route_penalty='SCULPTOR_FROZEN_PREFIX_NO_ROUTE_PENALTY',
		frozen_congestion_penalty='SCULPTOR_FROZEN_PREFIX_CONGESTION_PENALTY',
		frozen_lat_scale='SCULPTOR_FROZEN_PREFIX_LAT_SCALE',
		frozen_cap_headroom='SCULPTOR_FROZEN_PREFIX_CAP_HEADROOM',
		frozen_penalty_sum='SCULPTOR_FROZEN_PREFIX_PENALTY_SUM',
	),
	experiment=dict(eval_phases=('strategy_compare',)),
	eval_module='evaluations_for_frozen_prefix',
	required_metric_key='frozen_fail_latency_by_strategy',
	metric_keys=('frozen_steady_latency_by_strategy',
				 'frozen_fail_latency_by_strategy',
				 'frozen_fail_cong_by_strategy',
				 'frozen_fail_no_route_by_strategy',
				 'frozen_fail_worst_cong_by_strategy',
				 'frozen_fail_worst_no_route_by_strategy',
				 'reactive_steady_latency_by_strategy',
				 'reactive_fail_latency_by_strategy',
				 'reactive_fail_cong_by_strategy',
				 'reactive_fail_no_route_by_strategy',
				 'frozen_fail_affected_latency_by_strategy', 'frozen_fail_affected_cong_by_strategy',
				 'frozen_site_fail_latency_by_strategy', 'frozen_site_fail_cong_by_strategy',
				 'frozen_site_fail_no_route_by_strategy', 'frozen_site_fail_affected_latency_by_strategy',
				 'frozen_site_fail_affected_cong_by_strategy',
				 'reactive_site_fail_latency_by_strategy', 'reactive_site_fail_cong_by_strategy',
				 'reactive_site_fail_no_route_by_strategy',
				 'reactive_fail_affected_latency_by_strategy', 'reactive_fail_affected_cong_by_strategy',
				 'reactive_site_fail_affected_latency_by_strategy', 'reactive_site_fail_affected_cong_by_strategy',
				 'objective_value_by_strategy'),
	table_group='Frozen failover', group_order=2, key_order=2,   # right after the dynamic failover group
	table_columns=(
		('Steady latency (ms)', '<', 'mean', 'frozen_steady_latency_by_strategy'),
		('Latency (ms)', '<', 'frozen_anchor',
		 'frozen_fail_latency_by_strategy', 'reactive_fail_latency_by_strategy', 1.0),
		('% cong fail', '<', 'frozen_anchor',
		 'frozen_fail_cong_by_strategy', 'reactive_fail_cong_by_strategy', 100.0),
		('% no-route fail', '<', 'frozen_anchor',
		 'frozen_fail_no_route_by_strategy', 'reactive_fail_no_route_by_strategy', 100.0),
		# affected users: the one-per-peering row shows the re-optimized anchor
		# (frozen one-per-peering strands every affected user: no latency)
		('Affected latency (ms)', '<', 'frozen_anchor',
		 'frozen_fail_affected_latency_by_strategy', 'reactive_fail_affected_latency_by_strategy', 1.0),
		('Site latency (ms)', '<', 'frozen_anchor',
		 'frozen_site_fail_latency_by_strategy', 'reactive_site_fail_latency_by_strategy', 1.0),
		('% cong site-fail', '<', 'frozen_anchor',
		 'frozen_site_fail_cong_by_strategy', 'reactive_site_fail_cong_by_strategy', 100.0),
		('% no-route site-fail', '<', 'frozen_anchor',
		 'frozen_site_fail_no_route_by_strategy', 'reactive_site_fail_no_route_by_strategy', 100.0),
		('Site affected latency (ms)', '<', 'frozen_anchor',
		 'frozen_site_fail_affected_latency_by_strategy', 'reactive_site_fail_affected_latency_by_strategy', 1.0),
	) + _LAT_SPLIT_COLS + (_OBJ_COL,),
	# the key table shows failure latency and congestion only; the no-route
	# columns are essentially 0 everywhere and stay in the full table
	key_columns=('Latency (ms)', '% cong fail',
			 'Site latency (ms)', '% cong site-fail'),
	tex_pairs=(('Ingress fail: latency (ms) / % cong', 'Latency (ms)', '% cong fail', None),
			   ('Site fail: latency (ms) / % cong', 'Site latency (ms)', '% cong site-fail', None)),
	tex_group='\\stf',   # macro defined by the paper's LaTeX
	tex_secrefs=('sec:eval_stf',),
	# 'Group|Sub' keys are per-group display overrides (the bare 'Latency
	# (ms)' label is shared by every group)
	tex_subs={'Frozen failover|Latency (ms)': 'Latency ingress-fail (ms)',
		'Affected latency (ms)': 'Affected latency ingress-fail (ms)',
		'Site affected latency (ms)': 'Affected latency site-fail (ms)',   # same metric name as the dynamic group
			  '% cong fail': '% cong ingress-fail',
			  '% no-route fail': '% no-route ingress-fail'},
	paper_table_default=True,
	semantic_knobs={
		'SCULPTOR_FROZEN_PREFIX_GAMMA': '',
		'SCULPTOR_FROZEN_PREFIX_N_FAIL': '',
		'SCULPTOR_FROZEN_PREFIX_NO_ROUTE_PENALTY': '',
		'SCULPTOR_FROZEN_PREFIX_CONGESTION_PENALTY': '',
		'SCULPTOR_FROZEN_PREFIX_EXPLORE_FRAC': '',
		'SCULPTOR_FROZEN_PREFIX_EVAL_N_FAIL': '',
		'SCULPTOR_FROZEN_PREFIX_ANCHOR_N_FAIL': '',
		'SCULPTOR_FROZEN_PREFIX_LAT_SCALE': '',
		'SCULPTOR_FROZEN_PREFIX_TOP_LOAD': '',
		'SCULPTOR_FROZEN_PREFIX_CAP_HEADROOM': '',
	},
))
