import numpy as np,time, tqdm, copy
from optimal_adv_wrapper import Optimal_Adv_Wrapper
from helpers import *

from deployment_setup import *
from worker_comms import Worker_Manager

class Anyopt_Adv_Solver(Optimal_Adv_Wrapper):
	### Solves for optimal advertisement using ideas from here
	## https://dl.acm.org/doi/pdf/10.1145/3452296.3472935
	def __init__(self, *args, **kwargs):
		super().__init__(*args,**kwargs)
		self.solution_type = 'anyopt'

		self.n_montecarlo = 100#1000

	def solve(self):
		## First, anyopt learns all the pairwise preferences from every client to every transit
		## provider. anyopt then solve for the optimal subset of those popps to enable using monte-carlo?
		## i.e., simulate 1000 scenarios and pick the best one
		## Then add remaining non-transit popps one by one (randomly). If popp reduces latency,
		## keep it. ('one-pass' approach). We randomly choose the prefix against which to
		## measure the peer

		# assume apriori that we predict provider catchments with 100% confidence,
		# since anyopt has a methodology that works pretty well
		
		save_verb = copy.copy(self.verbose)
		self.verbose = False

		choice_arr = list(range(self.n_provider_popps))

		best_adv = None
		
		all_advs = []
		for test_i in tqdm.tqdm(range(self.n_montecarlo),desc="Measuring anyopt providers."):
			random_adv = np.zeros((self.n_popp, self.n_prefixes-1))
			for prefi in range(self.n_prefixes-1):
				randomly_active = np.random.choice(choice_arr, 
					size=np.random.randint(self.n_provider_popps)+1,replace=False)
				randomly_active = [self.provider_popps[ra] for ra in randomly_active]
				randomly_active = np.array([self.popp_to_ind[ra] for ra in randomly_active])
				random_adv[randomly_active, prefi] = 1
			random_adv = np.concatenate([np.ones((self.n_popp,1)), random_adv],axis=1)
			all_advs.append(random_adv)

		dep = self.output_deployment()
		dep['link_capacities'] = {popp:10000 for popp in dep['popps']}
		all_rets = self.get_ground_truth_latency_benefit_mp(all_advs, dep)
		for random_adv,this_adv_obj in zip(all_advs, all_rets):
			if best_adv is None:
				best_adv = random_adv
				best_obj = this_adv_obj
			if this_adv_obj < best_obj:
				best_adv = random_adv
				best_obj = this_adv_obj

		self.stop = False
		self.rolling_delta = 10
		self.iter = 0
		non_transit_popps = list(get_difference(self.popps, self.provider_popps))
		np.random.shuffle(non_transit_popps)
		popp_i = 0
		keep_popp = []
		## pairwise comparisons among transit, and then measuring each peer separately
		self.path_measures = (int(np.log2(self.n_provider_popps))  + \
			len(non_transit_popps)) // self.n_prefixes
		popps_to_prefs = {}
		for popp_i, popp in tqdm.tqdm(enumerate(non_transit_popps),
			desc="Anyopt assessing peers"):
			popp = non_transit_popps[popp_i]
			popp_pref = 1+np.random.randint(self.n_prefixes-1)
			popps_to_prefs[popp] = popp_pref
			# In practice we could parallelize this across prefixes
			# but for now it's easier to implement this way (code reuse)
			best_adv[self.popp_to_ind[popp],popp_pref] = 1
			obj_after = self.measured_objective(best_adv, use_resilience=False,
				mode='best')
			if obj_after < best_obj:
				keep_popp.append(popp)
			best_adv[self.popp_to_ind[popp],popp_pref] = 0

		## "one - pass" method
		for popp in keep_popp:
			best_adv[self.popp_to_ind[popp],popps_to_prefs[popp]] = 1
		self.obj = self.measured_objective(best_adv,
			use_resilience=False) # technically this is a measurement, uncounted

		self.optimization_advertisement = best_adv
		self.optimization_advertisement_representation = {}
		for poppi,prefi in zip(*np.where(threshold_a(self.optimization_advertisement))):
			self.optimization_advertisement_representation[self.popps[poppi], prefi] = None

		self.advs = best_adv


		self.verbose = save_verb

def main():
	try:
		import sys
		np.random.seed(31415)
		dpsize = sys.argv[1]
		deployment = get_random_deployment(dpsize)

		lambduh = .0001
		gamma = 2.0
		n_prefixes = deployment_to_prefixes(deployment)
		sas = Anyopt_Adv_Solver(deployment, n_prefixes=n_prefixes)
		wm = Worker_Manager(sas.get_init_kwa(), deployment)
		wm.start_workers()
		sas.set_worker_manager(wm)
		sas.solve(cd=3000)

	except:
		import traceback
		traceback.print_exc()
	finally:
		wm.stop_workers()


if __name__ == "__main__":
	main()


