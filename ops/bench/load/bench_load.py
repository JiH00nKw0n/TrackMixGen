"""Time the dataset-loading part of tmg train (no policy, no GPU) for the tmg checkout on sys.path.

usage: bench_load.py <dataset.hdf5> <out.json> [--demos N] [--workers K] [--batch B] [--items-check N]
Stages: TrajectoryStore.load, compute_stats, FrameDataset, 20 batches of collate. Works with the loader before and
after the load fix (the worker count is passed only when load() takes it).
"""
import faulthandler
import argparse, hashlib, inspect, json, os, resource, sys, threading, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("path"); p.add_argument("out")
p.add_argument("--demos", type=int, default=None); p.add_argument("--workers", type=int, default=8)
p.add_argument("--batch", type=int, default=32); p.add_argument("--items-check", type=int, default=64)
a = p.parse_args()

def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 2**20
def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (2**30 if sys.platform == "darwin" else 2**20)

faulthandler.dump_traceback_later(600, repeat=True)     # where the time goes when a stage stalls
res = {"path": a.path, "demos_arg": a.demos, "stages": {}}
t_start = time.time()
def dump():
    res["peak_rss_gb"] = round(peak_gb(), 2); res["total_s"] = round(time.time() - t_start, 1)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
if sys.platform != "darwin":
    def watch():
        while True:
            time.sleep(30)
            print(f"[bench] t={time.time() - t_start:7.0f}s rss={rss_gb():6.1f} GB", flush=True)
    threading.Thread(target=watch, daemon=True).start()

class stage:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time(); self.c = time.process_time()
    def __exit__(self, *e):
        res["stages"][self.name] = {"wall_s": round(time.time() - self.t, 2), "cpu_s": round(time.process_time() - self.c, 2),
                                    "peak_rss_gb_so_far": round(peak_gb(), 2)}
        print(f"[bench] {self.name}: {res['stages'][self.name]}", flush=True); dump()

import h5py
import tmg.data.loader as L
from tmg.core.layout import indexed_keys
res["tmg"] = os.path.dirname(os.path.dirname(L.__file__))
kw = {}
if a.demos is not None:
    with h5py.File(a.path, "r") as f:
        kw["demos"] = indexed_keys(f["data"].keys())[:a.demos]
if "workers" in inspect.signature(L.TrajectoryStore.load).parameters:
    kw["workers"] = a.workers
with stage("load"):
    store = L.TrajectoryStore.load(a.path, **kw)
res["demos"], res["frames"], res["image_shape"] = store.num_demos, store.num_frames, store.image_shape
with stage("compute_stats"):
    stats = L.compute_stats(store)
res["stats"] = {k: {s: np.asarray(v, dtype=np.float64).ravel().tolist() for s, v in d.items()} for k, d in stats.items()}
with stage("frame_dataset"):
    ds = L.FrameDataset(store, obs_delta=None, action_delta=range(50), task="x")     # the pi05 item shape
rng = np.random.default_rng(0)
h = hashlib.sha1()
for i in rng.integers(0, len(ds), size=a.items_check):
    item = ds[int(i)]
    for k in sorted(item):
        h.update(k.encode()); h.update(np.ascontiguousarray(np.asarray(item[k])).tobytes())
res["items_sha1"], res["items"] = h.hexdigest(), len(ds)
batches = ds.batches(a.batch, np.random.default_rng(0))
with stage("20_batches"):
    for _ in range(20):
        L.collate([ds[int(i)] for i in next(batches)])
dump()
print("[bench] done", json.dumps({k: v for k, v in res.items() if k != "stats"}), flush=True)
