"""Own unseen-object detector, stage 2 (v2, compact output: one json line per image; every proposal once with the
scores of its top-k classes).
Scores per (proposal, object): semantic (DINOv3 CLS, top-5 views), appearance (patch matching with the best views),
  size (masked depth extent vs CAD diameter).
usage: classify_2d.py ds props.jsonl templates.npz out.json [--topk 5] [--dedup 0.9] [--minscore 0.05]"""

from paths import BOP_DIR, GRAY_SETS
import argparse
import json
import os
import sys
import time
import glob
import collections
import numpy as np
import torch
import cv2
from pycocotools import mask as mu

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "props", "tmpl", "out")]
ap.add_argument("--topk", type=int, default=40)
ap.add_argument("--targets", default="")
ap.add_argument("--dedup", type=float, default=0.9)
ap.add_argument("--minscore", type=float, default=0.0)
ap.add_argument("--prompts", default="")
ap.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
ap.add_argument("--maxprops", type=int, default=300)
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(__file__))
from dino_features import Dino, crop_square

BOP = BOP_DIR + "/" + a.ds
testdir = [d for d in glob.glob(BOP + "/test*") if os.path.isdir(d)][0]
GRAY = a.ds in GRAY_SETS
info = json.load(open(BOP + "/models/models_info.json"))
Tm = np.load(a.tmpl)
oids = [int(x) for x in Tm["obj_ids"]]
dev = "cuda:0"
tcls = torch.from_numpy(Tm["cls"]).to(dev).float()  # O,V,C
tpat = torch.from_numpy(Tm["pat"]).to(dev)  # O,V,P,C half
tpm = torch.from_numpy(Tm["pm"]).to(dev)  # O,V,P
diam = np.array([info[str(o)]["diameter"] / 1000.0 for o in oids], np.float32)
dino = Dino(a.model)
t_sam = {}
props = collections.defaultdict(list)
keep_p = set(a.prompts.split(",")) if a.prompts else None
for l in open(a.props):
    r = json.loads(l)
    if r["prompt"] == "__time__":
        t_sam[(r["scene_id"], r["image_id"])] = r["time"]
        continue
    if keep_p is None or r["prompt"] in keep_p:
        props[(r["scene_id"], r["image_id"])].append(r)
if a.targets:
    W = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BOP}/{a.targets}"))}
    props = {k: v for k, v in props.items() if k in W}
fo = open(a.out + ".tmp", "w")
cams = {}


def cam(s, i):
    if s not in cams:
        cams[s] = json.load(open(f"{testdir}/{s:06d}/scene_camera.json"))
    c = cams[s][str(i)]
    return np.array(c["cam_K"], np.float32).reshape(3, 3), float(c.get("depth_scale", 1.0))


def first(s, i, subs):
    for sub in subs:
        for ext in ("png", "jpg", "tif"):
            p = f"{testdir}/{s:06d}/{sub}/{i:06d}.{ext}"
            if os.path.exists(p):
                return p


out = []
T0 = time.time()
stats = collections.Counter()
for n, (s, i) in enumerate(sorted(props)):
    t0 = time.time()
    im = cv2.imread(first(s, i, ("rgb", "gray")), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    if GRAY:
        im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[:, :, None], 3, 2)
    K, dsc = cam(s, i)
    dep = cv2.imread(first(s, i, ("depth",)), cv2.IMREAD_UNCHANGED).astype(np.float32) * dsc / 1000.0
    L = sorted(props[(s, i)], key=lambda r: -r["score"])
    rles = []
    recs = []
    for r in L:  # merge duplicates across prompts
        if rles:
            iou = mu.iou([r["segmentation"]], rles, [0] * len(rles))[0]
            j = int(iou.argmax())
            if iou[j] >= a.dedup:
                recs[j]["prompts"][r["prompt"]] = max(recs[j]["prompts"].get(r["prompt"], 0), r["score"])
                continue
        rles.append(r["segmentation"])
        recs.append(dict(seg=r["segmentation"], score=r["score"], prompts={r["prompt"]: r["score"]}))
        if len(recs) >= a.maxprops:
            break
    masks = [mu.decode(r["seg"]).astype(bool) for r in recs]
    cr = [crop_square(im, m, 224) for m in masks]
    crops = np.stack([c for c, _ in cr])
    cms = np.stack([m for _, m in cr])
    cls, pat, pm = dino.feats(crops, cms)
    cls = torch.from_numpy(cls).to(dev).float()
    pat = torch.from_numpy(pat).to(dev)
    pm = torch.from_numpy(pm).to(dev)
    sim = torch.einsum("nc,ovc->nov", cls, tcls)  # N,O,V
    sem = sim.topk(5, dim=-1).values.mean(-1)  # N,O
    best_v = sim.argmax(-1)  # N,O
    # appearance: proposal fg patches vs best view's fg patches (top-k objects only)
    kk = min(a.topk, len(oids))
    topo = sem.topk(kk, dim=-1).indices  # N,k
    app = torch.zeros_like(sem)
    for j in range(kk):
        o = topo[:, j]
        v = best_v[torch.arange(len(o)), o]
        tp = tpat[o, v].float()
        tm = tpm[o, v]  # N,P,C ; N,P
        S = torch.einsum("npc,nqc->npq", pat.float(), tp)
        S = S.masked_fill(~tm[:, None, :], -1).amax(-1)  # N,P
        w = pm.float()
        app[torch.arange(len(o)), o] = (S.clamp(min=0) * w).sum(-1) / w.sum(-1).clamp(min=1)
    # size from depth: robust 3D extent of the masked depth points vs CAD diameter
    size = np.ones((len(masks), len(oids)), np.float32)
    ext = np.zeros(len(masks), np.float32)
    for k, m in enumerate(masks):
        ys, xs = np.nonzero(m & (dep > 0))
        if len(xs) < 30:
            continue
        z = dep[ys, xs]
        zm = np.median(z)
        ok = np.abs(z - zm) < 0.5 * diam.max()
        ys, xs, z = ys[ok], xs[ok], z[ok]
        if len(z) < 30:
            continue
        P = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], 1)
        c = np.median(P, 0)
        e = 2 * np.percentile(np.linalg.norm(P - c, axis=1), 95)
        ext[k] = e
        rr = e / diam
        size[k] = np.where(rr > 1.0, np.exp(-(((rr - 1.0) / 0.25) ** 2)), 1.0)
    sem_n, app_n = sem.cpu().numpy(), app.cpu().numpy()
    topo = topo.cpu().numpy()
    dt = time.time() - t0
    stats["props"] += len(recs)
    fo.write(
        json.dumps(
            dict(
                scene_id=s,
                image_id=i,
                time=round(dt + t_sam.get((s, i), 0.0), 3),
                props=[
                    dict(
                        segmentation=r["seg"],
                        bbox=[float(x) for x in mu.toBbox(r["seg"])],
                        prop_score=round(r["score"], 4),
                        ext=round(float(ext[k]), 4),
                        cls=[oids[oi] for oi in topo[k]],
                        sem=[round(float(sem_n[k, oi]), 4) for oi in topo[k]],
                        app=[round(float(app_n[k, oi]), 4) for oi in topo[k]],
                    )
                    for k, r in enumerate(recs)
                ],
            )
        )
        + "\n"
    )
    if n % 20 == 0:
        print(f"{n+1}/{len(props)} scene {s} im {i}: {len(recs)} props {dt:.2f}s", flush=True)
fo.close()
os.replace(a.out + ".tmp", a.out)
print(
    "CLASSIFY_DONE",
    len(props),
    "images",
    stats["props"],
    "proposals %.2fs/img" % ((time.time() - T0) / max(1, len(props))),
    flush=True,
)
