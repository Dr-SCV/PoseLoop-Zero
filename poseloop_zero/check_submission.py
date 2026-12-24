from paths import BOP_DIR
import csv
import collections
import sys
import json
import os

p, ds, kind = sys.argv[1:4]
BCD = BOP_DIR
T = json.load(open(f"{BCD}/{ds}/test_targets_bop19.json"))
want = {(t["scene_id"], t["im_id"]) for t in T}
ids = {int(k) for k in json.load(open(f"{BCD}/{ds}/models/models_info.json"))}
rows = list(csv.DictReader(open(p)))
err = []
tm = collections.defaultdict(set)
got = set()
assert list(rows[0].keys()) == ["scene_id", "im_id", "obj_id", "score", "R", "t", "time"], rows[0].keys()
for r in rows:
    k = (int(r["scene_id"]), int(r["im_id"]))
    got.add(k)
    tm[k].add(r["time"])
    if int(r["obj_id"]) not in ids:
        err.append(("obj", r["obj_id"]))
    if len(r["R"].split()) != 9 or len(r["t"].split()) != 3:
        err.append(("Rt", r["R"][:30]))
    if k not in want:
        err.append(("extra image", k))
bad_t = sum(len(v) != 1 for v in tm.values())
print(
    f"{os.path.basename(p)}: {len(rows)} rows, {len(got)}/{len(want)} images, time-varying images {bad_t}, errors {len(err)} {err[:3]}"
)
