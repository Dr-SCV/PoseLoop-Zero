"""Self-registration, step 2 (ours): the depth map is moved by the shift that self_registration.py found for this
image, so that colour and depth agree; the accepted poses move with it, are polished by SAPR and scored again by WBPS
on the consistent RGB-D image.
usage: realign.py ds b_raw shift.json out_raw [--nowarp (control)] [--jit 3] [--targets f]    same rows, same order;
  R, t, score_6d replaced; the old score is kept in "s_old", the only-moved pose in "R_mv", "t_mv" """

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
[ap.add_argument(x) for x in ("ds", "raw", "shift", "out")]
ap.add_argument("--nowarp", action="store_true")
ap.add_argument("--jit", type=int, default=3)
ap.add_argument("--faces", type=int, default=15000)
ap.add_argument("--targets", default="")
ap.add_argument("--w", type=float, default=-1, help="final files: score = w x new + (1 - w) x old")
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from wapr import WAPREstimator, recipe
from wapr.bop import load_bop_rgbd, load_mesh_m
from wapr.estimator import center_from_mesh
from wapr.ogl import depth2xyzmap_batch

recipe.visualize = False
BD = BOP_DIR
MAXR = 120
info = {int(k): v for k, v in json.load(open(f"{BD}/{a.ds}/models_eval/models_info.json")).items()}
dia = {o: v["diameter"] for o, v in info.items()}
E = WAPREstimator(device="cuda:0")
dev = E.device
M = {}


def simplify(m, nf):
    if len(m.faces) <= nf * 1.3 or getattr(m.visual, "uv", None) is not None:
        return m
    import fast_simplification
    import trimesh
    from scipy.spatial import cKDTree

    v, f = fast_simplification.simplify(
        np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32), target_count=nf
    )
    kw = {}
    if m.visual.kind == "vertex":
        kw["vertex_colors"] = np.asarray(m.visual.vertex_colors)[cKDTree(m.vertices).query(v)[1]]
    n = trimesh.Trimesh(v, f, process=False, **kw)
    n.metadata.update(m.metadata)
    return n


def mesh(o):
    if o not in M:
        m, d = load_mesh_m(BD, a.ds, o)
        s = E.prepare_meshes([simplify(m, a.faces)])[0]
        M[o] = (s, d, np.asarray(center_from_mesh(s), np.float32), E.renderer.cached_mesh_id(s))
    return M[o]


rows_of = lambda objs: (
    lambda ms: (
        [m[0] for m in ms],
        np.stack([m[2] for m in ms]),
        np.array([m[1] for m in ms], np.float32),
        [m[3] for m in ms],
    )
)([mesh(o) for o in objs])


def sapr(F, P, objs, it):
    out = []
    for c in range(0, len(P), MAXR):
        ms, ce, di, ids = rows_of(objs[c : c + MAXR])
        out.append(
            E._refine(
                E.nets["sapr"],
                P[c : c + MAXR],
                F["rgb"],
                F["dep"],
                None,
                F["K"],
                ms[0],
                ce,
                di,
                iters=it,
                max_rot=recipe.sapr_max_rot_rad,
                crop_ratio=recipe.refine_crop_ratio,
                use_mask=False,
                meshes=ms,
                group_size=len(ms),
                observed_xyz=F["xyz"],
                mesh_ids=ids,
            )
        )
    return torch.cat(out)


def wbps(F, P, objs, G):
    wg, bg = [], []
    st = MAXR // G * G
    for c in range(0, len(P), st):
        ms, ce, di, ids = rows_of(objs[c : c + st])
        w, b = E._wbps(
            P[c : c + st],
            F["rgb"],
            F["dep"],
            None,
            F["K"],
            ms[0],
            ce,
            di,
            G,
            meshes=ms,
            observed_xyz=F["xyz"],
            mesh_ids=ids,
        )
        wg.append(w.float())
        bg.append(b.float())
    return torch.cat(wg), (100.0 - torch.cat(bg).max(1).values) / 200.0


SH = json.load(open(a.shift))
R = [json.loads(l) for l in open(a.raw)]
want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BD}/{a.ds}/{a.targets}"))} if a.targets else None
per = collections.defaultdict(list)
TM = {}
T0 = n = nr = 0
g_ = torch.Generator(device=dev).manual_seed(0)
for r in R:
    k = (r["scene_id"], r["im_id"])
    if want is None or k in want:
        per[k].append(r)
[mesh(o) for o in sorted({r["obj_id"] for L in per.values() for r in L})]
with torch.no_grad():
    for k in sorted(per):
        L = per[k]
        rgb, dep, K = load_bop_rgbd(BD, a.ds, *k)
        torch.cuda.synchronize()
        t0 = time.time()
        dep = np.asarray(dep, np.float32)
        dep = dep[..., 0] if dep.ndim == 3 else dep
        K = np.asarray(K, np.float32)
        v = SH.get("%d_%d" % k, dict(du=0.0, dv=0.0, time=0.0))
        du, dv = (0.0, 0.0) if a.nowarp else (v["du"], v["dv"])
        D = torch.as_tensor(dep, device=dev)
        H, W = D.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        ys, xs = (yy - dv).round().long(), (xx - du).round().long()
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        # nearest neighbour: no mixed depths at edges
        D = torch.where(ok, D[ys.clamp(0, H - 1), xs.clamp(0, W - 1)], torch.zeros_like(D))
        F = dict(K=K, rgb=torch.as_tensor(np.asarray(rgb), device=dev, dtype=torch.float32), dep=D)
        F["xyz"] = depth2xyzmap_batch(D[None], torch.as_tensor(K, device=dev)[None]).permute(0, 3, 1, 2)
        P = np.tile(np.eye(4, dtype=np.float32), (len(L), 1, 1))
        P[:, :3, :3] = np.array([r["R"] for r in L]).reshape(-1, 3, 3)
        P[:, :3, 3] = np.array([r["t"] for r in L]) / 1000
        P[:, 0, 3] += du * P[:, 2, 3] / K[0, 0]
        P[:, 1, 3] += dv * P[:, 2, 3] / K[1, 1]
        P = torch.as_tensor(P, device=dev)
        ob = [r["obj_id"] for r in L]
        N = len(L)
        di = torch.tensor([mesh(o)[1] for o in ob], device=dev, dtype=torch.float32)
        P1 = sapr(F, P, ob, 1).float()
        P2 = sapr(F, P1, ob, 1).float()
        J = a.jit
        rep = lambda x, m: [y for y in x for _ in range(m)]
        ax = torch.randn(N * J, 3, generator=g_, device=dev)
        ax = ax / ax.norm(dim=1, keepdim=True) * np.deg2rad(5)
        sk = torch.zeros(N * J, 3, 3, device=dev)
        sk[:, 0, 1], sk[:, 0, 2], sk[:, 1, 0], sk[:, 1, 2], sk[:, 2, 0], sk[:, 2, 1] = (
            -ax[:, 2],
            ax[:, 1],
            ax[:, 2],
            -ax[:, 0],
            -ax[:, 1],
            ax[:, 0],
        )
        Q = P[:, None].repeat(1, J, 1, 1).reshape(-1, 4, 4).clone()
        Q[:, :3, :3] = torch.linalg.matrix_exp(sk) @ Q[:, :3, :3]
        Q[:, :3, 3] += 0.015 * torch.randn(N * J, 3, generator=g_, device=dev) * di.repeat_interleave(J)[:, None]
        Q = sapr(F, Q, rep(ob, J), 2).float().reshape(N, J, 4, 4)
        A = torch.cat([P[:, None], P1[:, None], P2[:, None], Q], 1)
        G = A.shape[1]
        w, s = wbps(F, A.reshape(-1, 4, 4), rep(ob, G), G)
        b = w.argmax(1)
        Pn = A[torch.arange(N, device=dev), b].cpu().numpy()
        s = s.cpu().numpy()
        Pm = P.cpu().numpy()
        torch.cuda.synchronize()
        TM[k] = time.time() - t0 + v["time"]
        T0 += time.time() - t0
        n += 1
        nr += N
        f = lambda X: (
            [round(float(z), 8) for z in X[:3, :3].reshape(-1)],
            [round(float(z) * 1000, 4) for z in X[:3, 3]],
        )
        for r, X, Y, z in zip(L, Pn, Pm, s):
            r["s_old"] = r["score_6d"]
            r["score_6d"] = round(float(z), 5)
            r["R"], r["t"] = f(X)
            r["R_mv"], r["t_mv"] = f(Y)
with open(a.out, "w") as fo:
    for r in R:
        r["time"] = round(r["time"] + TM.get((r["scene_id"], r["im_id"]), 0), 4)
        a.w >= 0 and "s_old" in r and r.update(score_6d=round(a.w * r["score_6d"] + (1 - a.w) * r.pop("s_old"), 5))
        a.w >= 0 and [r.pop(q, 0) for q in ("R_mv", "t_mv")]
        fo.write(json.dumps(r) + "\n")
print("REALIGN_DONE", a.ds, n, "images %.2f s/img, %.0f rows/img" % (T0 / max(n, 1), nr / max(n, 1)))
