"""Residual search, step 2: rows of the residual race are appended to the Track 1 rows (new proposal numbers, neutral
2D support). usage: merge_residual.py t_raw residual_b_raw out.jsonl [--f .5] [--time residual.jsonl.time]"""

import argparse
import collections
import json

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("raw", "res", "out")]
ap.add_argument("--f", type=float, default=0.5)
ap.add_argument("--time", default="")
a = ap.parse_args()
L = open(a.raw).read().splitlines()
T = collections.defaultdict(float)
X = [json.loads(l) for l in open(a.res)]
for r in X:
    k = (r["scene_id"], r["im_id"])
    T[k] = max(T[k], r["time"])
for k, v in (json.load(open(a.time)) if a.time else {}).items():
    T[tuple(map(int, k.split("_")))] += v  # step 1 also costs time on images without candidates
with open(a.out, "w") as fo:
    for l in L:
        r = json.loads(l)
        r["time"] = round(r["time"] + T.get((r["scene_id"], r["im_id"]), 0), 4)
        fo.write(json.dumps(r) + "\n")
    for r in X:
        k = (r["scene_id"], r["im_id"])
        r["ci"] += 100000
        r["fused"] = a.f
        r["src"] = {"residual": a.f}
        r["time"] = 0
        r["time_src"] = {"ours": 0}
        fo.write(json.dumps(r) + "\n")
print("merged", len(L), "+", len(X))
