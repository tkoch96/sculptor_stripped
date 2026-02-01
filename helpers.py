import numpy as np, csv, socket, struct, os, re, matplotlib.pyplot as plt, sys, pickle, time, zmq, copy
from bisect import bisect_left
from constants import *

try:
	import geopy.distance
	import geoip2.database
except:
	pass

private_ips = [("0.0.0.0", 8), ("10.0.0.0", 8), ("100.64.0.0", 10), ("127.0.0.0",8), ("169.254.0.0",16),
	("172.16.0.0", 12), ("192.0.0.0", 24), ("192.0.2.0", 24), ("192.88.99.0", 24), ("192.168.0.0", 16), ("198.18.0.0", 15),
	("198.51.100.0", 24), ("203.0.113.0", 24), ("240.0.0.0",4), ("255.255.255.255", 32), ("224.0.0.0",4),
	("25.0.0.0",8)]


### This file contains helper functions. I use these helper functions in all my projects
### so some of them might be irrelevant.

class Ing_Obj:
	def __init__(self, ing):
		self.id = ing
		self.parents = {}
		self.children = {}
		self.alive = True

	def is_leaf(self):
		return len(self.children) == 0

	def add_parent(self, parent):
		self.parents[parent.id] = parent

	def add_child(self, child):
		self.children[child.id] = child

	def has_child(self, potential_children):
		return len(get_intersection(self.children, potential_children)) > 0

	def has_parent(self, potential_parents):
		return len(get_intersection(self.parents, potential_parents)) > 0

	def has_info(self):
		return len(self.parents) > 0 or len(self.children) > 0

	def print(self):
		print("Node : {}, parents: {}, children: {}, alive: {}".format(
			self.id, list(self.parents), list(self.children), self.alive))

	def kill(self):
		self.alive = False


class Calc_Cache():
	### For caching results to computationally intensive tasks
	def __init__(self):
		## VARIOUS CACHES
		self.all_caches = {
			'gti': {}, # ground truth ingresses for UGs given advertisements
			'lb': {}, # latency benefit by advertisement (very small)
			'ing_prob': {}, # ingress probabilities by active ingresses, each entry is npopp x nug
			'distance': {}, # geographic distances between UGs and PoPs, (very small)
			'parents_on': {}, # stores indices of parent tracker that should be set to 'on'
		}
		self.disallowed_caches = []

	def clear_new_measurement_caches(self):
		## Clear the caches that should be cleared when we execute a new measurement
		for k in ['lb', 'ing_prob']:
			self.all_caches[k] = {}

	def clear_all_caches(self):
		del self.all_caches
		self.all_caches = {
			'gti': {}, # ground truth ingresses for UGs given advertisements
			'lb': {}, # latency benefit by advertisement (very small)
			'ing_prob': {}, # ingress probabilities by active ingresses, each entry is npopp x nug
			'distance': {}, # geographic distances between UGs and PoPs, (very small)
			'parents_on': {}, # stores indices of parent tracker that should be set to 'on'
		}

	def update_cache(self, new_cache_obj):
		## Just update each entry
		for cache_key in self.all_caches:
			if cache_key in self.disallowed_caches: continue
			current_cache, new_cache = self.all_caches[cache_key], new_cache_obj.all_caches[cache_key]
			for entry_key in get_difference(new_cache, current_cache):
				self.all_caches[cache_key][entry_key] = new_cache[entry_key]

	def get_cache(self):
		cc = Calc_Cache()
		for cache_key in self.all_caches:
			if cache_key in self.disallowed_caches: continue
			cc.all_caches[cache_key] = self.all_caches[cache_key]
		return cc

def deployment_to_prefixes(deployment):
	if deployment['dpsize'] == 'small':
		return 6

	n_prefixes = np.maximum(4,2 * int(np.log2(len(deployment['popps']))))
	n_prefixes = np.minimum(len(deployment['popps'])//3,n_prefixes)
	n_prefixes = 3*n_prefixes
	n_prefixes = np.maximum(int(len(deployment['popps'])/10), n_prefixes)

	return n_prefixes


def pref_to_ip(pref):
	return ".".join(pref.split(".")[0:3]) + ".1"

def parse_lat(lat_str):
	lat = float(lat_str) * 1000
	if lat < MIN_LATENCY:
		lat = MIN_LATENCY
	elif lat > MAX_LATENCY:
		lat = MAX_LATENCY
	return lat

def ip32_to_24(ip):
	return ".".join(ip.split(".")[0:3]) + ".0"

def split_deployment_by_ug(deployment, limit = None, n_chunks = None):
	### Create a bunch of sub-deployment objects, each with a subset of UGs
	ugs = deployment['ugs']
	if limit is not None:
		n_chunks = int(np.ceil(len(ugs) / limit))
	ug_chunks = split_seq(ugs, n_chunks)

	deployments = []
	for ug_chunk in ug_chunks:
		try:
			deployments.append({
				# simulated
				'ugs': ug_chunk,
				'ug_perfs': copy.copy({ug:deployment['ug_perfs'][ug] for ug in ug_chunk}),
				'ug_to_vol': copy.copy({ug:deployment['ug_to_vol'][ug] for ug in ug_chunk}),
				'ug_to_bulk_vol': copy.copy({ug:deployment['ug_to_bulk_vol'][ug] for ug in ug_chunk}),
				'ingress_priorities': copy.copy({ug:deployment['ingress_priorities'][ug] for ug in ug_chunk}),
			})
		except KeyError:
			# not simulated
			deployments.append({
				'ugs': ug_chunk,
				'ug_perfs': copy.copy({ug:deployment['ug_perfs'][ug] for ug in ug_chunk}),
				'ug_to_vol': copy.copy({ug:deployment['ug_to_vol'][ug] for ug in ug_chunk}),
				'ug_to_bulk_vol': copy.copy({ug:deployment['ug_to_bulk_vol'][ug] for ug in ug_chunk}),
			})
		for k in get_difference(deployment, deployments[-1]):
			deployments[-1][k] = copy.deepcopy(deployment[k])

	return deployments

def save_fig(fn, lgd=None, abs_path=False):
	if abs_path:
		save_fn = fn
	else:
		save_fn = os.path.join("figures", fn)
	if lgd is None:
		plt.savefig(save_fn, bbox_inches='tight')
	else:
		plt.savefig(save_fn, bbox_extra_artists=(lgd,), bbox_inches='tight')
	plt.clf()
	plt.close()

def is_bad_ip(ip_address):
	"""Returns true if the ip address is in the private IP space."""
	for net in private_ips:
		try:
			# private IP addresses are bad
			if address_in_network(dotted_quad_to_num(ip_address),dotted_quad_to_num(net[0]),make_mask(net[1])):
				return True
		except:
			# malformed IP addresses are bad
			return True
	return False

def remove_digits(_str):
	# removes digits from a string
	return ''.join([i for i in _str if not i.isdigit()])

def split_seq(seq, n_pieces):
	# splits seq into n_pieces chunks of approximately equal size
	# useful for splitting things to divide among processors
	newseq = []
	splitsize = 1.0/n_pieces*len(seq)
	for i in range(n_pieces):
		newseq.append(seq[int(round(i*splitsize)):int(round((i+1)*splitsize))])
	return newseq

def make_mask(n):
	"""return a mask of n bits as a long integer"""
	return (2<<n-1) - 1

def dotted_quad_to_num(ip):
	"""convert decimal dotted quad string to long integer"""
	return struct.unpack('<L',socket.inet_aton(ip))[0]

def network_mask(ip,bits):
	"""Convert a network address to a long integer"""
	return dotted_quad_to_num(ip) & make_mask(bits)

def address_in_network(ip, net, netmask):
	"""Is an address in a network"""
	return ip & netmask == net

def get_subnet_str(ip_int):
	"""Assuming ip_int is an integer representation of a /24, get the corresponding dotted quad .0/24."""
	msb = int(np.floor(ip_int/(2**16)))
	ip_int -= (msb*2**16)
	mid_sb = int(np.floor(ip_int/2**8))
	ip_int -= (mid_sb*2**8)
	lsb = int(ip_int)
	return str(".".join([str(msb),str(mid_sb),str(lsb), "0"]))

def get_intersection(set1, set2):
	"""Gets intersection of two sets."""
	return list(set(set1) & set(set2))

def get_difference(set1, set2):
	"""Gets set1 - set2."""
	set1 = set(set1); set2 = set(set2)
	return list(set1.difference(set2))
