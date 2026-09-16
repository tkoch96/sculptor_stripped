"""Cross-module utilities.

Catch-all for things used everywhere: file paths,
IP / prefix / ASN parsing, memory snapshots (`log_mem(tag, worker_i, **)`),
the standard `[mem]` log format, dpsize → n_workers heuristics, and
miscellaneous one-off helpers.

`log_mem` is the canonical driver-side mem-snapshot helper; the
worker-side equivalent is `_log_mem_worker` in
path_distribution_computer.py. Both emit the same parseable format so
post-hoc analysis can grep both with a single regex.
"""
import numpy as np, csv, socket, struct, os, re, sys, pickle, time, copy
from bisect import bisect_left
from helpers.constants import *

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

# Linux-only memory snapshot (reads /proc); no-op on macOS. Gated by SCULPTOR_LOG_MEM
# (default ON). Output is grepable as `[mem]` (driver) or `[mem-worker]` (worker_i set).
def log_mem(tag, worker_i=None, **extra):
	if os.environ.get('SCULPTOR_LOG_MEM', '1') == '0':
		return
	rss_kb = vms_kb = peak_kb = sys_avail_kb = -1
	try:
		with open('/proc/self/status', 'r') as f:
			for line in f:
				if line.startswith('VmRSS:'):    rss_kb    = int(line.split()[1])
				elif line.startswith('VmSize:'): vms_kb    = int(line.split()[1])
				elif line.startswith('VmPeak:'): peak_kb   = int(line.split()[1])
		with open('/proc/meminfo', 'r') as f:
			for line in f:
				if line.startswith('MemAvailable:'):
					sys_avail_kb = int(line.split()[1]); break
	except (FileNotFoundError, PermissionError):
		return
	prefix = '[mem]' if worker_i is None else f'[mem-worker idx={worker_i}]'
	bits = [f'tag={tag}',
	        f'rss_mb={rss_kb//1024}',
	        f'vms_mb={vms_kb//1024}',
	        f'peak_mb={peak_kb//1024}',
	        f'sys_avail_mb={sys_avail_kb//1024}',
	        f'pid={os.getpid()}',
	        f't={time.time():.2f}']
	for k, v in extra.items():
		bits.append(f'{k}={v}')
	print(prefix + ' ' + ' '.join(bits), flush=True)


def deployment_to_prefixes(deployment):
	if deployment['dpsize'] == 'small':
		return 6

	# Prefix budget ~ 1.5*sqrt(|popps|), capped at |popps|//3, floor 4.
	# Targets are roughly 100 popps -> 10-20 prefixes, 300 -> 20-30,
	# 500 -> 30-40; this form gives 100->15, 300->26, 500->34.
	P = len(deployment['popps'])
	n_prefixes = int(np.round(1.5 * np.sqrt(P)))
	n_prefixes = min(P // 3, n_prefixes)
	n_prefixes = max(4, n_prefixes)

	return n_prefixes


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

# --- cache usage statistics (SCULPTOR_CACHE_STATS=1) ---
# Records per-key hit counts between clears ("epochs") so we can measure
# hot/cold key concentration and cross-epoch key re-occurrence — the two
# numbers that tell us whether a usage-aware (LRU/LFU) eviction policy
# beats the current clear-everything behavior. Stats-only: no timing, no
# behavior change; default-off.
import hashlib as _hashlib
import json as _json
import atexit as _atexit

_CACHE_STATS = os.environ.get('SCULPTOR_CACHE_STATS', '0') == '1'
_CACHE_STATS_DIR = os.environ.get('SCULPTOR_CACHE_STATS_DIR', 'cache_stats')

def _key_id(k):
	try:
		b = repr(k).encode()
	except Exception:
		b = str(type(k)).encode()
	return _hashlib.md5(b).hexdigest()[:12]

class _StatsDict(dict):
	"""dict that counts per-key get-hits and misses."""
	def __init__(self, name):
		super().__init__()
		self.name = name
		self.hits = {}
		self.misses = 0

	def __getitem__(self, k):
		try:
			v = super().__getitem__(k)
		except KeyError:
			self.misses += 1
			raise
		self.hits[_key_id(k)] = self.hits.get(_key_id(k), 0) + 1
		return v

	def get(self, k, default=None):
		try:
			return self[k]
		except KeyError:
			return default

	def snapshot_and_reset(self):
		import pickle as _p
		n = len(self)
		size_sample = 0
		for i, (k, v) in enumerate(self.items()):
			if i >= 5: break
			try:
				size_sample = max(size_sample, len(_p.dumps(v, -1)))
			except Exception:
				pass
		rec = {'cache': self.name, 'n_keys': n, 'misses': self.misses,
			   'entry_bytes_max_sampled': size_sample,
			   'hits_by_key': self.hits,
			   'resident_keys': [_key_id(k) for k in self.keys()]}
		self.hits = {}
		self.misses = 0
		return rec

class _CacheStatsWriter:
	def __init__(self):
		self.fh = None
		self.epoch = 0

	def dump(self, caches, reason):
		if not _CACHE_STATS:
			return
		if self.fh is None:
			os.makedirs(_CACHE_STATS_DIR, exist_ok=True)
			self.fh = open(os.path.join(
				_CACHE_STATS_DIR, 'cache_stats_{}.jsonl'.format(os.getpid())), 'a')
			_atexit.register(self._final)
		self.epoch += 1
		for c in caches:
			if isinstance(c, _StatsDict):
				rec = c.snapshot_and_reset()
				rec.update({'epoch': self.epoch, 'reason': reason,
							'pid': os.getpid(), 't': time.time()})
				self.fh.write(_json.dumps(rec) + '\n')
		self.fh.flush()

	def _final(self):
		try:
			self.dump(getattr(self, '_registered', []), 'process_exit')
		except Exception:
			pass

_cache_stats_writer = _CacheStatsWriter()
# --- end cache usage statistics ---

class Calc_Cache():
	### For caching results to computationally intensive tasks
	def __init__(self):
		## VARIOUS CACHES
		self.all_caches = self._fresh_caches()
		# self.disallowed_caches = ['gti', 'ing_prob', 'lb'] ## wont be transferred among processes
		self.disallowed_caches = []

	@staticmethod
	def _fresh_caches():
		mk = (lambda nm: _StatsDict(nm)) if _CACHE_STATS else (lambda nm: {})
		return {
			'gti': mk('gti'), # ground truth ingresses for UGs given advertisements
			'lb': mk('lb'), # latency benefit by advertisement (very small)
			'ing_prob': mk('ing_prob'), # ingress probabilities by active ingresses, each entry is npopp x nug
			'distance': mk('distance'), # geographic distances between UGs and PoPs, (very small)
			'parents_on': mk('parents_on'), # stores indices of parent tracker that should be set to 'on'
		}


	def clear_new_measurement_caches(self):
		## Clear the caches that should be cleared when we execute a new measurement
		if _CACHE_STATS:
			_cache_stats_writer.dump(
				[self.all_caches[k] for k in ('lb', 'ing_prob')], 'new_measurement')
		fresh = self._fresh_caches()
		for k in ['lb', 'ing_prob']:
			self.all_caches[k] = fresh[k]

	def clear_all_caches(self):
		if _CACHE_STATS:
			_cache_stats_writer.dump(list(self.all_caches.values()), 'clear_all')
		del self.all_caches
		self.all_caches = self._fresh_caches()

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

	def print_summary(self):
		print("\n")
		for _id,cache in self.all_caches.items():
			print("Cache {} has {} entries, {} mem.".format(_id, len(cache), round(sys.getsizeof(pickle.dumps(cache,-1))/1e6)))
			# 	print("Key is {}, val 1 is {} val 2 is {}".format(len(adv), len(cache[adv][0]), len(cache[adv][1])))
		print("\n")


def haversine(loc1,loc2):
	"""
	Calculate the great circle distance between two points 
	on the earth (specified in decimal degrees)
	"""
	lat1,lon1 = loc1
	lat2,lon2 = loc2
	# convert decimal degrees to radians 
	lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
	# haversine formula 
	dlon = lon2 - lon1 
	dlat = lat2 - lat1 
	a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
	c = 2 * np.arcsin(np.sqrt(a)) 
	# Radius of earth in kilometers is 6371
	km = 6371* c
	return km


def split_seq(seq, n_pieces):
	# splits seq into n_pieces chunks of approximately equal size
	# useful for splitting things to divide among processors
	newseq = []
	splitsize = 1.0/n_pieces*len(seq)
	for i in range(n_pieces):
		newseq.append(seq[int(round(i*splitsize)):int(round((i+1)*splitsize))])
	return newseq


class discrete_cdf:
	# Adapted from https://tinyurl.com/y6dlvbsb
	def __init__(self, data,weighted=False):
		self.weighted=weighted
		if weighted:
			# assume data is tuple (value, count of value)
			self._data = [el[0] for el in data]
			self._counts = [el[1] for el in data]
			self._data_len = float(np.sum(self._counts)) # "length" is number of everything
		else:
			self._data = data
			self._data_len = float(len(data))

	def __call__(self, point):
		if self.weighted:
			return np.sum(self._counts[:bisect_left(self._data, point)]) / self._data_len
		else:
			return (len(self._data[:bisect_left(self._data, point)]) /
				self._data_len)


def get_intersection(set1, set2):
	"""Gets intersection of two sets."""
	return list(set(set1) & set(set2))

def get_difference(set1, set2):
	"""Gets set1 - set2."""
	set1 = set(set1); set2 = set(set2)
	return list(set1.difference(set2))


def get_cdf_xy(data, logx=False, logy=False, n_points = 500, weighted=False,
	cutoff=None, default_log_low = -1, x=None):
	"""Returns x, cdf for your data on either log-lin or lin-lin plot."""

	# sort it
	if weighted:
		data.sort(key = lambda val : val[0]) # sort by the value, not the weight of the value
	else:
		data.sort()
	if cutoff:
		# trim off some values
		if not weighted:
			weighted = True
			data = [(el,1) for el in data] # this just allows for more code reuse
		weights = [el[1] for el in data]
		cutoff_weight = sum(weights) * cutoff["p_ile"]
		if cutoff["sym"]:
			# find when the cum weight exceeds the cutoff
			c_s = 0
			for lower_ind, weight in enumerate(weights):
				c_s += weight
				if c_s > cutoff_weight:
					break
		else:
			lower_ind = 0
		c_s = 0
		for i, weight in enumerate(reversed(weights)):
			c_s += weight
			if c_s > cutoff_weight:
				break
		upper_ind = len(weights) - i - 1
		data = data[lower_ind:upper_ind]

	if logx:
		if weighted:
			if data[0][0] <= 0:
				log_low = default_log_low; 
			else:
				log_low = np.floor(np.log10(data[0][0]))
			log_high = np.ceil(np.log10(data[-1][0]))
		else:
			if data[0] <= 0: # check for bad things before you pass them to log
				log_low = default_log_low
			else:
				log_low = np.floor(np.log10(data[0]))
			log_high = np.ceil(np.log10(data[-1]))
		if x is None:
			x = np.logspace(log_low,log_high,num=n_points)
	elif logy:
		# Do an inverted log scale on the y axis to get an effect like
		# not implemented
		log_low = -5
		log_high = 0
		if x is None:
			x = np.linspace(data[0], data[-1], num=n_points)
	else:
		if x is None:
			if weighted:
				x = np.linspace(data[0][0], data[-1][0], num=n_points)
			else:
				x = np.linspace(data[0], data[-1],num=n_points)

	# Generate the CDF
	cdf_data_obj = discrete_cdf(data, weighted=weighted)
	cdf_data = [cdf_data_obj(point) for point in x]

	return [x, cdf_data]


# This doesn't really work