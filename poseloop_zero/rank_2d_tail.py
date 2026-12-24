"""Track 3 from the pose-in-the-loop class decision: every proposal keeps its 2D box; its classes are re-ranked by the
decision score
(WBPS + w log 2D class score) and the 2D proposal score is spread over the classes by a softmax over the decision
  scores.
Proposals that were not screened keep their 2D-only scores (below). usage: rank_2d_tail.py screen_raw_annotated.jsonl
  det2d.json out.json [--w 0.02] [--temp 0.02]"""

from paths import BOP_DIR
import argparse
import json
import collections
import numpy as np

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("raw", "det2d", "out")]
ap.add_argument("--w", type=float, default=0.02)
ap.add_argument("--temp", type=float, default=0.02)
ap.add_argument("--low", type=float, default=0.1)
ap.add_argument("--maxdet", type=int, default=100)
ap.add_argument(
    "--proj", default="", help="dataset name: replace boxes by the projected CAD box (amodal) at the row's pose"
)
ap.add_argument(
    "--refined",
    default="",
    help="stage-B raw rows: their poses replace the screening poses for the same proposal and object",
)
a = ap.parse_args()
if a.proj:
    import glob
    import os
    import trimesh

    BOP = BOP_DIR + "/" + a.proj
    testdir = [d for d in sorted(glob.glob(BOP + "/test*")) if os.path.isdir(d) and not d.endswith("_all")][0]
    VX = {}
    CAMS = {}
    WH = {}

    def pbox(s, i, o, R, t):
        if o not in VX:
            m = trimesh.load(f"{BOP}/models/obj_{o:06d}.ply", process=False)
            VX[o] = np.asarray(m.vertices)[:: max(1, len(m.vertices) // 3000)]
        if s not in CAMS:
            CAMS[s] = json.load(open(f"{testdir}/{s:06d}/scene_camera.json"))
        K = np.array(CAMS[s][str(i)]["cam_K"]).reshape(3, 3)
        X = VX[o] @ np.array(R).reshape(3, 3).T + np.array(t)
        if (X[:, 2] <= 1).any():
            return None
        u = X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2]
        v = X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2]
        if s not in WH:
            from PIL import Image

            f = sorted(glob.glob(f"{testdir}/{s:06d}/rgb/*") + glob.glob(f"{testdir}/{s:06d}/gray/*"))[0]
            WH[s] = Image.open(f).size
        W, H = WH[s]
        x0, x1 = np.clip([u.min(), u.max()], 0, W - 1)
        y0, y1 = np.clip([v.min(), v.max()], 0, H - 1)
        return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)] if x1 - x0 > 1 and y1 - y0 > 1 else None


REF = {}
# RT: refinement-stage time of the image (added to the screening time)
RT = collections.defaultdict(float)
if a.refined:
    for l in open(a.refined):
        r = json.loads(l)
        k = (r["scene_id"], r["im_id"], tuple(r["bbox"]), r["obj_id"])
        RT[k[:2]] = max(RT[k[:2]], r["time"])
        if k not in REF or r["score_6d"] > REF[k]["score_6d"]:
            REF[k] = r
grp = collections.defaultdict(list)
imgs = set()
for l in open(a.raw):
    r = json.loads(l)
    grp[(r["scene_id"], r["im_id"], tuple(r["bbox"]))].append(r)
    imgs.add((r["scene_id"], r["im_id"]))
per = collections.defaultdict(list)
for k, L in grp.items():
    d = np.array([r["score_6d"] + a.w * np.log(max(r["s2d_cls"], 1e-12)) for r in L])
    p = np.exp((d - d.max()) / a.temp)
    p /= p.sum()
    for r, pi in zip(L, p):
        bb = list(k[2])
        if a.proj:
            q = REF.get((k[0], k[1], k[2], r["obj_id"]), r)
            pb = pbox(k[0], k[1], r["obj_id"], q["R"], q["t"])
            bb = pb if pb is not None else bb
        per[k[:2]].append(
            dict(category_id=r["obj_id"], bbox=bb, score=r["pscore"] * pi, time=r["time"] + sum(r["time_src"].values()))
        )
D = json.load(open(a.det2d))
seen = {(s, i, b) for (s, i, b) in grp}
mx = collections.defaultdict(float)
for r in D:
    mx[(r["scene_id"], r["image_id"])] = max(mx[(r["scene_id"], r["image_id"])], r["score"])
out = []
for r in D:
    k = (r["scene_id"], r["image_id"])
    if k not in imgs:
        continue
    if (k[0], k[1], tuple(r["bbox"])) in seen:
        continue
    per[k].append(dict(category_id=r["category_id"], bbox=r["bbox"], score=a.low * r["score"], time=r["time"]))
for (s, i), L in per.items():
    L.sort(key=lambda r: -r["score"])
    t = max(r["time"] for r in L) + RT[(s, i)]
    for r in L[: a.maxdet]:
        out.append(
            dict(scene_id=s, image_id=i, category_id=r["category_id"], score=float(r["score"]), bbox=r["bbox"], time=t)
        )
json.dump(out, open(a.out, "w"))
print("rows", len(out), "images", len(per))
