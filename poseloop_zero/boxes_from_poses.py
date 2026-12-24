"""Track 3 from the final 6D detections: box = CAD model projected at the estimated pose (amodal), score = 6D
detection score (place-level class posterior included).
--tail: a rank_2d_tail.py file; its boxes that do not overlap a kept box of the same class are appended with score x
  --low. usage: boxes_from_poses.py det.csv ds out.json [--tail f --low .1 --iou .7 --pow 1]"""

from paths import BOP_DIR
import argparse
import collections
import csv
import glob
import json
import os
import numpy as np
import trimesh
from PIL import Image

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("det", "ds", "out")]
ap.add_argument("--tail", default="")
ap.add_argument("--low", type=float, default=0.1)
ap.add_argument("--iou", type=float, default=0.7)
ap.add_argument("--maxdet", type=int, default=100)
ap.add_argument("--imgs", default="", help="dev: only images of this target file")
a = ap.parse_args()
BOP = BOP_DIR + "/" + a.ds
td = [d for d in sorted(glob.glob(BOP + "/test*")) if os.path.isdir(d) and not d.endswith("_all")][0]
VX, CAMS, WH = {}, {}, {}


def pbox(s, i, o, R, t):
    if o not in VX:
        v = np.asarray(trimesh.load(f"{BOP}/models/obj_{o:06d}.ply", process=False).vertices)
        VX[o] = v[:: max(1, len(v) // 3000)]
    if s not in CAMS:
        CAMS[s] = json.load(open(f"{td}/{s:06d}/scene_camera.json"))
        WH[s] = Image.open(sorted(glob.glob(f"{td}/{s:06d}/rgb/*") + glob.glob(f"{td}/{s:06d}/gray/*"))[0]).size
    K = np.array(CAMS[s][str(i)]["cam_K"]).reshape(3, 3)
    X = VX[o] @ R.T + t
    if (X[:, 2] <= 1).any():
        return None
    u = X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2]
    v = X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2]
    W, H = WH[s]
    x0, x1 = np.clip([u.min(), u.max()], 0, W - 1)
    y0, y1 = np.clip([v.min(), v.max()], 0, H - 1)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)] if x1 - x0 > 1 and y1 - y0 > 1 else None


def iou(b, L):
    if not L:
        return 0.0
    c = np.array([r["bbox"] for r in L])
    w = np.clip(np.minimum(b[0] + b[2], c[:, 0] + c[:, 2]) - np.maximum(b[0], c[:, 0]), 0, None) * np.clip(
        np.minimum(b[1] + b[3], c[:, 1] + c[:, 3]) - np.maximum(b[1], c[:, 1]), 0, None
    )
    return float((w / (b[2] * b[3] + c[:, 2] * c[:, 3] - w)).max())


ok = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BOP}/{a.imgs}"))} if a.imgs else None
per = collections.defaultdict(list)
tm = {}
for r in csv.DictReader(open(a.det)):
    k = (int(r["scene_id"]), int(r["im_id"]))
    if ok and k not in ok:
        continue
    tm[k] = float(r["time"])
    per[k].append(
        (
            float(r["score"]),
            int(r["obj_id"]),
            np.array(r["R"].split(), float).reshape(3, 3),
            np.array(r["t"].split(), float),
        )
    )
tail = collections.defaultdict(list)
if a.tail:
    for r in json.load(open(a.tail)):
        k = (r["scene_id"], r["image_id"])
        if not ok or k in ok:
            tail[k].append(r)
            tm.setdefault(k, r["time"])
out = []
for k in sorted(set(per) | set(tail)):
    keep = collections.defaultdict(list)
    L = []
    for sc, o, R, t in sorted(per[k], key=lambda x: -x[0]):
        b = pbox(*k, o, R, t)
        if b is None or iou(b, keep[o]) > a.iou:
            continue
        d = dict(scene_id=k[0], image_id=k[1], category_id=o, score=sc, bbox=b, time=tm[k])
        keep[o].append(d)
        L.append(d)
    for r in sorted(tail[k], key=lambda r: -r["score"]):
        if iou(r["bbox"], keep[r["category_id"]]) > 0.5:
            continue
        d = dict(r, score=r["score"] * a.low, time=tm[k])
        keep[r["category_id"]].append(d)
        L.append(d)
    L.sort(key=lambda d: -d["score"])
    out += L[: a.maxdet]
json.dump(out, open(a.out, "w"))
print(a.ds, "rows", len(out), "images", len({(d["scene_id"], d["image_id"]) for d in out}))
