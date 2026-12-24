"""Residual search, step 1 (ours, Track 1): the confident poses of an image are rendered and explain part of the depth
image; the listed objects that are still missing are looked for in the part that nothing explains.
Residual = valid depth, not explained by an accepted pose, not on the dominant plane. Candidate places of a missing
  object: balls of its size around residual points; every ball gives one mask -> a proposal file in the format of
  classify_proposals.py for race_poses.py --t1.
usage: residual_search.py ds t_raw t_ct out.jsonl [--sure 1.0 --maxc 40 --targets f]"""

from paths import BOP_DIR, WAPR_DIR
import argparse
import collections
import json
import os
import sys
import time
import numpy as np
import torch

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "ct", "out")]
ap.add_argument("--sure", type=float, default=1.0)
ap.add_argument("--maxc", type=int, default=60)
ap.add_argument("--targets", default="")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from pycocotools import mask as mu
from wapr.bop import load_bop_rgbd, load_mesh_m
from wapr.ogl import runtime_for
from wapr.estimator import center_from_mesh
from assign_listed import load_rows, solve, vols
from decide import evidence

BD = BOP_DIR
R, by, cnt, dia = load_rows(a.ds, a.raw)
evidence(R, a.ct, 0)
want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BD}/{a.ds}/{a.targets or 'test_targets_bop19.json'}"))}
ks = sorted(k for k in cnt if k in want)[: a.limit or None]
MV = vols(a.ds, by, [k for k in ks if k in by])
p = dict(obj="logit", s0=0.8, st=0.1, a=0.2, nms=0.1, conf=0, vol=0.1, mu=0.5, tau=0.03)
rt = runtime_for("cuda:0")
rt.ensure_mesh_slots(256)
MM = {}
TM = {}
dev = "cuda:0"
T0 = n = nc = nm = 0


def mesh(o):
    if o not in MM:
        m, d = load_mesh_m(BD, a.ds, o)
        MM[o] = (np.asarray(center_from_mesh(m), np.float32), rt.load_mesh_trimesh(m))
    return MM[o]


[mesh(o) for o in sorted({o for c in cnt.values() for o in c})]
rng = np.random.default_rng(0)


def plane(X):
    """largest plane of the points (m): (normal, offset, share)"""
    S = X[rng.integers(0, len(X), min(4000, len(X)))]
    t = S[rng.integers(0, len(S), (400, 3))]
    nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    l = np.linalg.norm(nn, axis=1)
    ok = l > 1e-9
    nn = nn[ok] / l[ok, None]
    d = (nn * t[ok, 0]).sum(1)
    c = (np.abs(S @ nn.T - d) < 0.006).mean(0)
    b = c.argmax()
    return nn[b], d[b], c[b]


with open(a.out, "w") as fo:
    for k in ks:
        rgb, dep, K = load_bop_rgbd(BD, a.ds, *k)
        torch.cuda.synchronize()
        t0 = time.time()
        dep = np.asarray(dep, np.float32)
        dep = dep[..., 0] if dep.ndim == 3 else dep
        H, W = dep.shape
        K = np.asarray(K, np.float64)
        L = by.get(k, [])
        S = solve(L, cnt[k], dia, p, MV[k]) if L else []
        sure = [r for r, v in S if r["score_6d"] > a.sure]
        miss = {o: c - sum(r["obj_id"] == o for r in sure) for o, c in cnt[k].items()}
        miss = {o: c for o, c in miss.items() if c > 0}
        props = []
        if miss:
            ex = np.zeros((H, W), bool)
            if sure:
                P = np.tile(np.eye(4, dtype=np.float32), (len(sure), 1, 1))
                P[:, :3, :3] = np.array([r["R"] for r in sure]).reshape(-1, 3, 3)
                P[:, :3, 3] = np.array([r["tt"] for r in sure]) / 1000 + np.einsum(
                    "nij,nj->ni", P[:, :3, :3], np.stack([mesh(r["obj_id"])[0] for r in sure])
                )
                Q = max(H, W)
                _, rd = rt.render_tiles(
                    mesh(sure[0]["obj_id"])[1],
                    torch.as_tensor(P, device=dev),
                    torch.tensor([[0.0, 0.0, Q, Q]], device=dev).repeat(len(sure), 1),
                    torch.as_tensor(K, device=dev, dtype=torch.float32),
                    H,
                    W,
                    Q,
                    mesh_ids=[mesh(r["obj_id"])[1] for r in sure],
                )
                rd = rd.cpu().numpy()[:, :H, :W]
                for r, z in zip(sure, rd):
                    tol = max(0.05 * dia[r["obj_id"]] / 1000, 0.008)
                    ex |= (z > 0) & (dep > z - tol)  # the object itself and everything behind it
            v, u = np.mgrid[:H, :W]
            X = np.stack([(u - K[0, 2]) * dep / K[0, 0], (v - K[1, 2]) * dep / K[1, 1], dep], -1)
            res = (dep > 0) & ~ex
            st = 4
            sub = np.zeros((H, W), bool)
            sub[::st, ::st] = True
            al = X[sub & (dep > 0)]
            if len(al) > 100:
                nn, d0, sh = plane(al)
                if sh > 0.15:
                    h = X @ nn - d0
                    sgn = np.sign(-d0) if d0 != 0 else 1
                    res &= h * sgn > 0.006  # the camera side of the plane
            Y = X[sub & res]
            for o in miss:
                d = dia[o] / 1000
                C = Y
                if not len(C):
                    continue
                q = np.unique(np.floor(C / (0.35 * d)).astype(int), axis=0, return_inverse=True)[1].reshape(-1)
                cen = np.stack([np.bincount(q, C[:, i]) for i in range(3)], 1) / np.bincount(q)[:, None]
                cand = []
                for c in cen:
                    m = Y[((Y - c) ** 2).sum(1) < (0.5 * d) ** 2]
                    if len(m) >= 6:
                        # seen area / diameter^2
                        cand.append((len(m) * st * st * (c[2] / K[0, 0]) ** 2 / d**2, c))
                # an occluded object is next to its occluder
                near = (
                    lambda c: min(
                        [np.linalg.norm(c - np.array(r["tt"]) / 1000) - 0.5 * dia[r["obj_id"]] / 1000 for r in sure],
                        default=0,
                    )
                    / d
                )
                for f, c in sorted(cand, key=lambda x: near(x[1]) - 0.2 * min(x[0], 1))[: a.maxc]:
                    zc = c[2]
                    r = K[0, 0] * 0.5 * d / max(zc, 0.05) * 1.2
                    uc, vc = K[0, 0] * c[0] / zc + K[0, 2], K[1, 1] * c[1] / zc + K[1, 2]
                    y0, y1, x0, x1 = (
                        max(int(vc - r), 0),
                        min(int(vc + r) + 1, H),
                        max(int(uc - r), 0),
                        min(int(uc + r) + 1, W),
                    )
                    mk = np.zeros((H, W), np.uint8)
                    if y1 <= y0 or x1 <= x0:
                        continue
                    mk[y0:y1, x0:x1] = res[y0:y1, x0:x1] & (((X[y0:y1, x0:x1] - c) ** 2).sum(-1) < (0.5 * d) ** 2)
                    if mk.sum() < 48:
                        continue
                    e = mu.encode(np.asfortranarray(mk))
                    e["counts"] = e["counts"].decode()
                    props.append(
                        dict(
                            cls=[int(o)],
                            sem=[0.5],
                            app=[0.5],
                            prop_score=round(float(np.clip(0.6 - 0.1 * near(c), 0.1, 0.8)), 4),
                            ext=0,
                            bbox=[float(z) for z in mu.toBbox(e)],
                            segmentation=e,
                        )
                    )
        dt = time.time() - t0
        T0 += dt
        TM["%d_%d" % k] = round(dt, 4)
        n += 1
        nc += len(props)
        nm += len(miss)
        (
            fo.write(json.dumps(dict(scene_id=k[0], image_id=k[1], time=round(dt, 4), props=props)) + "\n")
            if props
            else None
        )
json.dump(TM, open(a.out + ".time", "w"))
print(
    "RESIDUAL_DONE",
    a.ds,
    n,
    "images %.2f s/img, %.1f missing objects, %.0f candidate places" % (T0 / max(n, 1), nm / max(n, 1), nc / max(n, 1)),
)
