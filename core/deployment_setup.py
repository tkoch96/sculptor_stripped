"""Synthetic deployment construction.

Builds the `deployment` dict that drives every algorithm. Key entry
points:

  - `get_random_deployment(dpsize, **kw)`            synthesize a random
                                                     deployment of the
                                                     requested size
  - `get_random_deployment_by_size(problem_size)`    same with size as a
                                                     numeric key
  - `get_link_capacities(deployment, scale_factor)`  derive capacities
                                                     from anycast load
                                                     (anycast-load
                                                     methodology)

The deployment dict contains: `popps` (PoP+peer pairs), `ugs` (user
groups), `ug_perfs` (per-UG latency to each popp), `ug_to_vol` (per-UG
traffic volume), `link_capacities`, `ingress_priorities` (BGP rank order
per UG), `n_prefixes`, `dpsize`, and various derived caches.

Env-var hooks:
  - `SCULPTOR_SCALE_FACTOR`  override the link-capacity headroom factor
  - `SCULPTOR_VOL_SPREAD`    log-uniform per-UG volume spread
"""

# run-as-script bootstrap: this module lives in a package now,
# so put the repo root on sys.path before importing siblings.
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import tqdm, numpy as np
from helpers.constants import *
from helpers.helpers import *
import math
from random import sample

# Deployment-setup diagnostics get their own directory;
# they are debugging aids, not dashboard or paper figures.
_DEPLOY_FIG_DIR = 'figures/deployment_debugging'
try:
    os.makedirs(_DEPLOY_FIG_DIR, exist_ok=True)
except OSError:
    pass  # read-only cwd on a worker; the savefig calls are gated anyway


def get_random_ingress_priorities(deployment):
	"""Ingress preferences for every user group: a uniformly random permutation
	of the ingresses that UG can reach. There is no anycast anchor, AS grouping
	or distance ranking, so the winning ingress under an advertisement is
	maximally unpredictable from the deployment's structure."""
	ug_perfs = deployment['ug_perfs']
	ingress_priorities = {}
	for ug in tqdm.tqdm(ug_perfs, desc="Assigning ingress priorities randomly."):
		these_popps = list(ug_perfs[ug])
		order = np.random.permutation(len(these_popps))
		ingress_priorities[ug] = {popp: int(order[i]) for i, popp in enumerate(these_popps)}
	return ingress_priorities


def get_link_capacities(deployment, scale_factor=1.1, verb=True, **kwargs):

	# SCULPTOR_SCALE_FACTOR overrides the headroom-over-anycast multiplier
	# used in the anycast-load methodology. 1.0 = caps exactly match
	# anycast load (zero slack); >1 adds headroom.
	_sf_env = os.environ.get('SCULPTOR_SCALE_FACTOR')
	if _sf_env is not None:
		scale_factor = float(_sf_env)


	popps = deployment['popps']
	ug_perfs = deployment['ug_perfs']
	ug_to_vol = deployment['ug_to_vol']
	provider_popps = deployment['provider_popps']
	ugs = deployment['ugs']

	all_pops = sorted(set([popp[0] for popp in popps]))

	# vol best is the client volume per popp if everyone went to their lowest latency link
	# vol popp is reachable volume for a popp
	vol_best,vol_popp = {popp: 0 for popp in popps}, {popp:0 for popp in get_difference(popps,provider_popps)}
	popp_to_ug = {}
	


	for ug in ug_perfs:
		these_popps = list(ug_perfs[ug])
		best_performer = these_popps[np.argmin([ug_perfs[ug][popp] for popp in these_popps])]
		vol_best[best_performer] += deployment['ug_to_vol'][ug]
		for popp in ug_perfs[ug]:
			if popp in provider_popps:
				continue
			vol_popp[popp] += deployment['ug_to_vol'][ug]
			try:
				popp_to_ug[popp].append(ug)
			except KeyError:
				popp_to_ug[popp] = [ug]

	## Maximum volume a peer should be expected to handle
	max_peer_volume = np.max(list([v for popp,v in vol_best.items() if popp not in provider_popps]))


	## Compute anycast load on each link
	ingress_priorities = deployment['ingress_priorities']
	anycast_load = {}
	all_loads_by_popp_across_pops = {pop:{} for pop in all_pops}
	for ug in ugs:
		ranked_prefs = sorted(ingress_priorities[ug].items(), key = lambda el : el[1])
		best_popp = ranked_prefs[0][0]
		try:
			anycast_load[best_popp] += ug_to_vol[ug]
		except KeyError:
			anycast_load[best_popp] = ug_to_vol[ug]
		for pop in all_pops:
			these_ip = {popp:i for popp,i in ingress_priorities[ug].items() if popp[0] == pop}
			try:
				best_popp = sorted(these_ip.items(), key = lambda el : el[1])[0][0]
			except IndexError:
				continue
			try:
				all_loads_by_popp_across_pops[pop][best_popp].append(ug_to_vol[ug])
			except KeyError:
				all_loads_by_popp_across_pops[pop][best_popp] = [ug_to_vol[ug]]

	link_capacities = {}
	#### increase capacitity so that we can handle 1.x times anycast load
	small_value = np.mean(list(ug_to_vol.values()))
	for popp in popps:
		link_capacities[popp] = scale_factor * anycast_load.get(popp, small_value)
	n_prov,n_tot=0,0
	anycast_link_utils = []
	for popp in anycast_load:
		n_tot += anycast_load[popp]
		if popp in provider_popps:
			n_prov += anycast_load[popp]
		anycast_link_utils.append(anycast_load[popp] / link_capacities[popp])

	if verb:
		print("provider volume makes up {} of total anycast".format(round(100*n_prov/n_tot,2)))
	vol_by_metro = {}
	for metro,asn in ugs:
		try:
			vol_by_metro[metro] += ug_to_vol[(metro,asn)]
		except KeyError:
			vol_by_metro[metro] = ug_to_vol[(metro,asn)]
	oversubscriptions = {ug:None}
	for ug in ug_perfs:
		total_v = ug_to_vol[ug]
		total_available_v = sum([link_capacities[popp] for popp in ug_perfs[ug]])
		oversubscriptions[ug] = total_available_v / total_v
	# 	print("Vol by metro: ")


		### For each pop, the distribution of load across its peerings under one prefix per peering
	swings_by_pop = []
	for pop in all_loads_by_popp_across_pops:
		this_arr = {popp: sum(all_loads_by_popp_across_pops[pop][popp]) for popp in all_loads_by_popp_across_pops[pop]}
		vthis_arr = {popp: np.var(all_loads_by_popp_across_pops[pop][popp])/np.mean(all_loads_by_popp_across_pops[pop][popp]) for popp in all_loads_by_popp_across_pops[pop]}
		ol_this_arr = {popp: sum(all_loads_by_popp_across_pops[pop][popp])/link_capacities[popp] for popp in all_loads_by_popp_across_pops[pop]}
		swings_by_pop = swings_by_pop + list(ol_this_arr.values())

	
	return link_capacities


def get_bulk_vol(deployment):
	bulk_vol = {ug:v*BULK_MULTIPLIER * .1 for ug,v in deployment['ug_to_vol'].items()}
	return bulk_vol


def get_random_site_costs(deployment, **kwargs):
	all_sites = sorted(list(set(pop for pop,peer in deployment['popps'])))
	print('all_sites', all_sites)

	return {s: np.random.random() for s in all_sites}


problem_params = {
	'really_friggin_small': {
		'n_metro': 5,
		'n_asn': 15,
		'n_peer': 20,
		'n_pop': 2, 
		'max_popp_per_ug': 4, 
		'max_peerings_per_pop': 10,
		'min_peerings_per_pop': 4,
		'n_providers': 2,
	},
	'small': {
		'n_metro': 15,
		'n_asn': 15,
		'n_peer': 100,
		'n_pop': 3, 
		'max_popp_per_ug': 5, 
		'max_peerings_per_pop': 30,
		'min_peerings_per_pop': 5,
		'n_providers': 15,
	},
	'decent': {
		'n_metro': 200,
		'n_asn': 20,
		'n_peer': 100,
		'n_pop': 10, 
		'max_popp_per_ug': 20, 
		'max_peerings_per_pop': 40,
		'min_peerings_per_pop': 20,
		'n_providers': 20,
	},
	'med': { # goal of sorts, maybe more metro,asns 
		'n_metro': 20,
		'n_asn': 100,
		'n_peer': 1500,
		'n_pop': 30, 
		'max_popp_per_ug': 30, 
		'max_peerings_per_pop': 70,
		'min_peerings_per_pop': 20,
		'n_providers': 25,
	},
	'large': {
		'n_metro': 40,
		'n_asn': 100,
		'n_peer': 4100,
		'n_pop': 100,
		'max_popp_per_ug': 30,
		'max_peerings_per_pop': 300,
		'min_peerings_per_pop': 30,
		'n_providers': 30,
	},
}

def get_random_deployment(problem_size, **kwargs):
	# SCULPTOR_DEPLOYMENT_SEED makes A/B trials share a problem instance.
	# We seed both numpy and Python random; get_random_deployment_by_size
	# uses np.random extensively.
	_seed = os.environ.get('SCULPTOR_DEPLOYMENT_SEED')
	if _seed is not None:
		_s = int(_seed)
		np.random.seed(_s)
		import random as _random
		_random.seed(_s)
	return get_random_deployment_by_size(problem_size, **kwargs)

def get_random_deployment_by_size(problem_size, **kwargs):
	#### Extensions / todos: 

	print("----Creating Random Deployment-----")
	sizes = problem_params[problem_size]

	### Probably update this to be a slightly more interesting model later
	# SCULPTOR_LAT_SPREAD: multiplier m on the within-tier latency noise
	# (peer U(1,10), provider U(3,10) stretched about their lower edge).
	# m=1 (default) leaves the draws unchanged; m>1 makes routes into the
	# same PoP genuinely different so the model's marginalization over
	# unknown priorities carries real variance. RNG consumption per call
	# does not depend on m, so a fixed SCULPTOR_DEPLOYMENT_SEED keeps the
	# same topology across m values.
	_lat_spread = float(os.environ.get('SCULPTOR_LAT_SPREAD', '1'))
	random_latency = lambda : 1 + (np.random.uniform(1,10) - 1) * _lat_spread
	random_transit_provider_latency = lambda : 3 + (np.random.uniform(3,10) - 3) * _lat_spread

	# testing ideas for learning over time
	pops = [str(el) for el in np.arange(0,sizes['n_pop'])]
	def random_loc():
		return (np.random.uniform(-30,30), np.random.uniform(-20,20))
	pop_to_loc = {pop:random_loc() for pop in pops}
	metros = np.arange(0,sizes['n_metro'])
	metro_loc = {metro:random_loc() for metro in metros}
	asns = np.arange(sizes['n_asn'])
	# SCULPTOR_VOL_SPREAD: when set to s, draw volumes log-uniformly as
	# exp(s * U) with U ~ Uniform[0,1]. s=0 → all volumes 1.0 (no variance);
	# s grows → larger CV (s=2 ≈ 0.56, s=4 ≈ 1.04, s=6 ≈ 1.42). When unset
	# a uniform [1, 11] draw is used (same RNG consumption per UG).
	_vs_env = os.environ.get('SCULPTOR_VOL_SPREAD')
	if _vs_env is not None:
		_vs = float(_vs_env)
		ug_to_vol = {(metro,asn): float(np.exp(_vs * np.random.random())) for metro in metros for asn in asns}
	else:
		ug_to_vol = {(metro,asn): 1 + 10 * np.random.random() for metro in metros for asn in asns}
	ug_perfs = {ug: {} for ug in ug_to_vol}
	peers = np.arange(0,sizes['n_peer'])
	popps = []
	n_providers = sizes['n_providers']
	for pop in pops:
		some_peers = np.random.choice(peers, size=np.random.randint(sizes['min_peerings_per_pop'],
			sizes['max_peerings_per_pop']), replace=False)
		provs = [p for p in some_peers if p < n_providers]
		if len(provs) == 0: # ensure at least one provider per pop
			some_peers = np.append(some_peers, [np.random.randint(n_providers)])
		for peer in some_peers:
			popps.append((str(pop),str(peer)))
	provider_popps = [popp for popp in popps if int(popp[1]) < n_providers]
	# SCULPTOR_LAT_MODEL=geo: realistic latencies instead of the 3-tier toy
	# model. lat = geodesic_ms * 1.3 + U(-s, s) with s ~ U(30,50) (10% of
	# draws s ~ U(50,100)), floored at the geodesic (speed-of-light floor);
	# geodesic_ms = km/100 (~1ms RTT per 100km of fiber). Noise dominates
	# structure, which is the point: the winning route is no longer
	# predictable from geography. Default 'tiered' is the 3-tier model.
	_lat_model = os.environ.get('SCULPTOR_LAT_MODEL', 'tiered')
	# SCULPTOR_GEO_NOISE: multiplier on the geo model's noise spread
	# (default 1 = the +/-30-50ms, 10% up to 100ms spec).
	_geo_noise = float(os.environ.get('SCULPTOR_GEO_NOISE', '1'))
	def geo_lat(pop, metro, provider_extra=0):
		geo_ms = geopy.distance.geodesic(pop_to_loc[pop], metro_loc[metro]).km / 100.0
		s = np.random.uniform(50, 100) if np.random.random() < 0.1 else np.random.uniform(30, 50)
		return max(geo_ms, geo_ms * 1.3 + np.random.uniform(-1, 1) * s * _geo_noise + provider_extra)
	for ug in ug_to_vol:
		some_poppsi = np.random.choice(np.arange(len(popps)), size=np.random.randint(3,sizes['max_popp_per_ug']), replace=False)
		some_popps = [popps[i] for i in some_poppsi]
		sorted_dists = sorted(pops, key = lambda pop : geopy.distance.geodesic(pop_to_loc[pop], metro_loc[ug[0]]).km )
		for popp in some_popps:
			if _lat_model == 'geo':
				ug_perfs[ug][popp] = geo_lat(popp[0], ug[0])
			else:
				base_lat = [i for i,pop in enumerate(sorted_dists) if pop == popp[0]][0] * 10
				ug_perfs[ug][popp] = base_lat + random_latency()
		for popp in provider_popps:
			# All UGs have routes through deployment providers
			# Assume for now that relationships don't depend on the PoP
			# also assume these performances are probably worse
			if _lat_model == 'geo':
				ug_perfs[ug][popp] = geo_lat(popp[0], ug[0], provider_extra=2)
			else:
				base_lat = [i for i,pop in enumerate(sorted_dists) if pop == popp[0]][0] * 10
				ug_perfs[ug][popp] = base_lat + random_transit_provider_latency()
	ugs = list(ug_to_vol)
	ug_anycast_perfs = {ug:np.random.choice(list(ug_perfs[ug].values())) for ug in ugs}
		
	ug_to_ip = {ug:[str(i)] for i,ug in enumerate(ugs)}

	deployment = {
		'ugs': ugs,
		'dpsize': problem_size,
		'ug_to_ip': ug_to_ip,
		'simulated': True,
		'port': kwargs.get('port', DEFAULT_PORT),
		'ug_perfs': ug_perfs,
		'ug_to_vol': ug_to_vol,
		'ug_anycast_perfs': ug_anycast_perfs,
		'whole_deployment_ugs': ugs,
		'whole_deployment_ug_perfs': ug_perfs,
		'whole_deployment_ug_to_vol': ug_to_vol,
		'popps': popps,
		'metro_loc': metro_loc,
		'pop_to_loc': pop_to_loc,
		'n_providers': n_providers,
		'provider_popps': provider_popps,
	}
	deployment['ingress_priorities'] = get_random_ingress_priorities(deployment)
	deployment['whole_deployment_ingress_priorities'] = copy.deepcopy(deployment['ingress_priorities'])
	deployment['link_capacities'] = get_link_capacities(deployment, **kwargs)

	bulk_vol = get_bulk_vol(deployment)
	deployment['ug_to_bulk_vol'] = bulk_vol
	deployment['whole_deployment_ug_to_bulk_vol'] = bulk_vol

	site_costs = get_random_site_costs(deployment, **kwargs)
	deployment['site_costs'] = site_costs

	print("----Done Creating Random Deployment-----")
	print("Deployment has {} users, {} popps, {} pops".format(
		len(ugs), len(popps), len(pop_to_loc)))

	return deployment

if __name__ == "__main__":
	get_random_deployment("small")

