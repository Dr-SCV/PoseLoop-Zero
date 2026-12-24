"""Own detector, stage 3: final 2D scores for (proposal, object) pairs.
Writes (1) a BOP 2D detection file (Track 3/5 format) and (2) a cluster file for the pose stage
(src = {"ours": rank percentile}, the 2D time per image in time_src).
score = (sem*app)^1.5 * size * sam3 * (sem/sem_best * app/app_best)^8   (relative terms: margin to the best object for
  that proposal)
usage: export_2d.py ds classify.json out_prefix [--kcls 2] [--nms 0.0]"""

from paths import BOP_DIR
import argparse
import collections
import json
import numpy as np
from pycocotools import mask as mu

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "cls", "out")]
ap.add_argument("--kcls", type=int, default=2)
ap.add_argument("--maxdet", type=int, default=100)
ap.add_argument(
    "--prop",
    action="store_true",
    help="budget per proposal: every class of a proposal gets the proposal's best 2D score (pose decides the class)",
)
a = ap.parse_args()
BOP = BOP_DIR + "/" + a.ds
info = json.load(open(BOP + "/models/models_info.json"))
DI = {int(o): v["diameter"] / 1000 for o, v in info.items()}
D = json.load(open(a.cls))
grp = collections.defaultdict(list)
for d in D:
    grp[(d["scene_id"], d["image_id"], tuple(d["bbox"]))].append(d)
for L in grp.values():
    ms = max(x["sem"] for x in L)
    ma = max(x["app"] for x in L)
    for x in L:
        rr = x["ext"] / DI[x["category_id"]] if x["ext"] > 0 else 1.0
        sz = 1.0 if rr <= 1.25 else float(np.exp(-(((rr - 1.25) / 0.25) ** 2)))
        x["s2d"] = (x["sem"] * x["app"]) ** 1.5 * sz * x["prop_score"] * (x["sem"] / ms * x["app"] / max(ma, 1e-6)) ** 8
if a.prop:
    for L in grp.values():
        pb = max(x["s2d"] for x in L)
        for x in L:
            x["s2d_cls"] = x["s2d"]
            x["pbest"] = pb
key = "pbest" if a.prop else "s2d"
s = np.array([d[key] for d in D])
o = s.argsort(kind="stable")
q = np.empty(len(D))
q[o] = (np.arange(len(D)) + 1) / len(D)
per = collections.defaultdict(list)
for d, qi in zip(D, q):
    d["q"] = float(qi)
    per[(d["scene_id"], d["image_id"])].append(d)
det, clu = [], []
for (sid, iid), L in sorted(per.items()):
    L.sort(key=lambda d: -d["s2d"])
    for d in L[: a.maxdet]:
        det.append(
            dict(
                scene_id=sid,
                image_id=iid,
                category_id=d["category_id"],
                score=round(d["s2d"], 6),
                bbox=d["bbox"],
                time=d["time"],
            )
        )
    for d in L:
        if d["rank"] < a.kcls:
            clu.append(
                dict(
                    scene_id=sid,
                    image_id=iid,
                    category_id=d["category_id"],
                    score=round(d["q"], 5),
                    bbox=d["bbox"],
                    segmentation=d["segmentation"],
                    src={"ours": round(d["q"], 5)},
                    rep="ours",
                    pose=None,
                    time_src={"ours": d["time"]},
                    s2d=d[key],
                    s2d_cls=d["s2d"],
                )
            )
json.dump(det, open(a.out + "_det2d.json", "w"))
json.dump(clu, open(a.out + "_clusters.json", "w"))
print(a.ds, "images", len(per), "2D dets", len(det), "clusters", len(clu))
