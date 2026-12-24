"""Cross-model jump (ours): places on which the two judges (WAPR on RGB-D, Metric6D on RGB) do not agree get new pose
hypotheses from the OTHER kind of evidence.
1. settled places = accepted poses with WAPR score > --sure and RGB logit > --lsure; every hypothesis that shares
  volume or its proposal with one of them is left alone
2. every remaining (proposal, class) hypothesis is turned into the 24 rotations of the cube group; the RGB network
  ranks the 24 renders
3. dense RGB correspondences of the best 5 are lifted to 3D with the depth map; a batched RANSAC (Kabsch) jumps to the
  pose that they ask for
4. SAPR polishes on RGB-D, WBPS compares the 5 new poses with the old one; a new winner is written as a new row
usage: cross_model_jump.py ds raw m6.jsonl shift.json|- out_raw [--targets f --maxp 24]     out: only the new rows,
  "x0" = row number of the old hypothesis, "s0" its score, "jl" = RGB logit of the start"""

from paths import BOP_DIR, WAPR_DIR, METRIC6D_DIR
import argparse
import collections
import itertools
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F_

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "m6", "shift", "out")]
ap.add_argument("--targets", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--maxp", type=int, default=24)
ap.add_argument("--sure", type=float, default=0.88)
ap.add_argument("--lsure", type=float, default=-1.0)
ap.add_argument("--smin", type=float, default=0.6)
ap.add_argument("--iou", type=float, default=0.1)
ap.add_argument("--faces", type=int, default=15000)
ap.add_argument("--N", type=int, default=384)
ap.add_argument("--T", type=int, default=128)
a = ap.parse_args()
BD = BOP_DIR
M6 = METRIC6D_DIR
sys.path[:0] = [WAPR_DIR, M6 + "/src"]
from wapr import WAPREstimator, recipe
from wapr.bop import load_bop_rgbd, load_mesh_m
from wapr.estimator import center_from_mesh
from wapr.ogl import depth2xyzmap_batch
from metric6d.refiner.checkpoint import load_metric6d
from metric6d.refiner.model import pack_render_geom
from metric6d.refiner.geometry import surface_indices
from metric6d.renderer.nvdiffrast_renderer import BatchMeshRenderer, load_mesh_asset, compute_crop_intrinsics
from solid import Solid
from decide import conflicts

recipe.visualize = False
MAXR = 120
S = 256
G = 6
J = G - 1
dia = {int(k): v["diameter"] for k, v in json.load(open(f"{BD}/{a.ds}/models_eval/models_info.json")).items()}
E = WAPREstimator(device="cuda:0")
dev = "cuda:0"
net, cfg, _ = load_metric6d(M6 + "/weights/Metric6D.pt", dev)
ren = BatchMeshRenderer(dev)
geom = bool(getattr(net, "use_render_geom", False))
M, MM, VS = {}, {}, {}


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


def asset(o):
    if o not in MM:
        MM[o] = load_mesh_asset(f"{BD}/{a.ds}/models/obj_{o:06d}.ply", dev)
        v = MM[o].vertices
        VS[o] = v[torch.linspace(0, len(v) - 1, min(2000, len(v)), device=dev).long()]
        MM[o].c0 = (v.amin(0) + v.amax(0)) / 2
    return MM[o]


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


# 24 rotations of the cube
CU = torch.tensor(
    np.array(
        [
            np.array(s)[:, None] * np.eye(3)[list(p)]
            for p in itertools.permutations(range(3))
            for s in itertools.product((1, -1), repeat=3)
            if np.linalg.det(np.array(s)[:, None] * np.eye(3)[list(p)]) > 0
        ]
    ),
    device=dev,
    dtype=torch.float32,
)


def box(v, R, t, K):
    c = v @ R.transpose(-1, -2) + t[..., None, :]
    p = (c / c[..., 2:].clamp(min=1.0)) @ K.T
    return torch.cat([p[..., :2].amin(-2), p[..., :2].amax(-2)], -1)


def crops(img, cb):
    H, W = img.shape[1:]
    ax = torch.arange(S, device=dev).float()
    st = (cb[:, 2:] - cb[:, :2]) / S
    gx = cb[:, 0, None] + ax * st[:, :1]
    gy = cb[:, 1, None] + ax * st[:, 1:]
    g = torch.stack(
        [((gx + 0.5) * 2 / W - 1)[:, None].expand(-1, S, -1), ((gy + 0.5) * 2 / H - 1)[:, :, None].expand(-1, -1, S)],
        -1,
    )
    return F_.grid_sample(img[None].expand(len(g), -1, -1, -1), g, align_corners=False)


def kabsch(X, Y, w):
    """X, Y (...,n,3), w (...,n) -> R, t with Y = R X + t"""
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
    mx, my = (w[..., None] * X).sum(-2), (w[..., None] * Y).sum(-2)
    H = ((X - mx[..., None, :]) * w[..., None]).transpose(-1, -2) @ (Y - my[..., None, :])
    U, _, Vt = torch.linalg.svd(
        H + 1e-6 * torch.eye(3, device=dev) * H.abs().amax((-1, -2), keepdim=True).clamp(min=1e-6)
    )
    D = torch.ones(*H.shape[:-2], 3, device=dev)
    D[..., 2] = torch.linalg.det(Vt.transpose(-1, -2) @ U.transpose(-1, -2)).sign()
    R = Vt.transpose(-1, -2) @ (D[..., None] * U.transpose(-1, -2))
    return R, my - (R @ mx[..., None])[..., 0]


def solve(X, Y, uv, ok, K, st, d):
    """batched RANSAC on lifted correspondences: X object points, Y camera points (mm), uv image px, st image px per
    crop px"""
    n, N = ok.shape
    ix = torch.multinomial(ok.float() + 1e-6, 3 * a.T, replacement=True).reshape(n, a.T, 3)
    q = torch.arange(n, device=dev)[:, None, None]
    R, t = kabsch(X[q, ix], Y[q, ix], torch.ones(n, a.T, 3, device=dev))

    def inl(R, t):
        Z = X[:, None] @ R.transpose(-1, -2) + t[..., None, :]
        p = (Z / Z[..., 2:].clamp(min=1.0)) @ K.T
        return (
            ok[:, None]
            & ((p[..., :2] - uv[:, None]).norm(dim=-1) < 6 * st[:, None, None])
            & ((Z - Y[:, None]).norm(dim=-1) < 0.08 * d[:, None, None])
        )

    I = inl(R, t)
    b = I.sum(-1).argmax(1)
    r = torch.arange(n, device=dev)
    w = I[r, b]
    for _ in range(3):
        R, t = kabsch(X, Y, w.float())
        w2 = inl(R[:, None], t[:, None])[:, 0]
        w = torch.where(w2.sum(-1, keepdim=True) >= 6, w2, w)
    return R, t, w.sum(-1)


F6 = {}
TM6 = {}
for y in map(json.loads, open(a.m6)):
    F6.__setitem__(y["x"], y["l"]) if "x" in y else None
want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BD}/{a.ds}/{a.targets}"))} if a.targets else None
per = collections.defaultdict(list)
SH = json.load(open(a.shift)) if a.shift != "-" else {}
for x, l in enumerate(open(a.raw)):
    r = json.loads(l)
    k = (r["scene_id"], r["im_id"])
    if want is None or k in want:
        r["x"] = x
        r["l"] = F6.get(x, -9.0)
        per[k].append(r)
SO = Solid(a.ds)
obs = sorted({r["obj_id"] for L in per.values() for r in L})
[(mesh(o), asset(o), SO.model(o)) for o in obs]
ks = sorted(per)[: a.limit or None]
TT = collections.Counter()
n = 0


def sync():
    torch.cuda.synchronize()
    return time.time()


with open(a.out, "w") as fo, torch.inference_mode():
    for k in ks:
        L = per[k]
        rgb, dep, K_ = load_bop_rgbd(BD, a.ds, *k)
        t0 = sync()
        C = conflicts(SO, L, a.iou)
        o_ = np.array([r["obj_id"] for r in L])
        s6 = np.array([r["score_6d"] for r in L])
        lg = np.array([r["l"] for r in L])
        T = np.array([r["t"] for r in L])
        acc = []
        for i in np.argsort(-s6, kind="stable"):
            if s6[i] > a.sure and lg[i] > a.lsure and not any(C[i, j] for j in acc):
                acc.append(i)
        dd = np.array([dia[o] for o in o_])
        free = [
            i
            for i in range(len(L))
            if i not in acc
            and s6[i] > a.smin
            and not any(C[i, j] or (o_[i] == o_[j] and np.linalg.norm(T[i] - T[j]) < 0.3 * dd[i]) for j in acc)
        ]
        free = sorted(free, key=lambda i: -(s6[i] + 0.02 * lg[i]))
        sel = []
        # one hypothesis per place and class
        for i in free:
            if len(sel) < a.maxp and not any(o_[i] == o_[j] and np.linalg.norm(T[i] - T[j]) < 0.2 * dd[i] for j in sel):
                sel.append(i)
        n += 1
        TT["pairs"] += len(sel)
        TT["rows"] += len(L)
        TT["sure"] += len(acc)
        if not sel:
            continue
        sel.sort(key=lambda i: o_[i])
        m = len(sel)
        dep = np.asarray(dep, np.float32)
        dep = dep[..., 0] if dep.ndim == 3 else dep
        K_ = np.asarray(K_, np.float32)
        K = torch.as_tensor(K_, device=dev)
        D = torch.as_tensor(dep, device=dev)
        H, W = D.shape
        v = SH.get("%d_%d" % k, dict(du=0.0, dv=0.0))
        yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        ys, xs = (yy - v["dv"]).round().long(), (xx - v["du"]).round().long()
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        D = torch.where(ok, D[ys.clamp(0, H - 1), xs.clamp(0, W - 1)], torch.zeros_like(D))
        F = dict(K=K_, rgb=torch.as_tensor(np.asarray(rgb), device=dev, dtype=torch.float32), dep=D)
        F["xyz"] = depth2xyzmap_batch(D[None], K[None]).permute(0, 3, 1, 2)
        img = F["rgb"].permute(2, 0, 1) / 255
        ob = [int(o_[i]) for i in sel]
        R0 = torch.tensor(np.array([L[i]["R"] for i in sel]).reshape(-1, 3, 3), device=dev, dtype=torch.float32)
        t_0 = torch.tensor(T[sel], device=dev, dtype=torch.float32)
        c0 = torch.stack([asset(o).c0 for o in ob])
        cc = (R0 @ c0[..., None])[..., 0] + t_0
        d = torch.tensor(dd[sel], device=dev, dtype=torch.float32)
        Rg = R0[:, None] @ CU[None]
        tg = cc[:, None] - (Rg @ c0[:, None, :, None])[..., 0]
        bx = torch.stack([box(VS[o], Rg[i], tg[i], K) for i, o in enumerate(ob)])
        bu = torch.cat([bx[..., :2].amin(1), bx[..., 2:].amax(1)], 1)
        Kc, cb = compute_crop_intrinsics(K, bu, S, 1.15)
        sc = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            real = net.encode_image(crops(img, cb))
        # screening of the 24 rotations by the RGB network
        for i, o in enumerate(ob):
            y = ren.render_batch(asset(o), Rg[i], tg[i], Kc[i][None].expand(24, -1, -1), S)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc.append(
                    net.score_renders(
                        real.slice(i), y["rgb"], **({"render_geom": pack_render_geom(y)} if geom else {})
                    ).float()
                )
        sc = torch.stack(sc)
        top = sc.topk(J, 1).indices
        q = torch.arange(m, device=dev)[:, None]
        Rs, ts = Rg[q, top].reshape(-1, 3, 3), tg[q, top].reshape(-1, 3)
        jl = sc[q, top]
        oj = [o for o in ob for _ in range(J)]
        t1 = sync()
        TT["screen"] += t1 - t0
        bx = torch.cat([box(VS[o], Rs[i * J : i * J + J], ts[i * J : i * J + J], K) for i, o in enumerate(ob)])
        Kc, cb = compute_crop_intrinsics(K, bx, S, 1.3)
        buf = collections.defaultdict(list)
        for i, o in enumerate(ob):
            y = ren.render_batch(asset(o), Rs[i * J : i * J + J], ts[i * J : i * J + J], Kc[i * J : i * J + J], S)
            [buf[z].append(y[z]) for z in ("rgb", "mask", "edge_mask", "normal_cam", "xyz_obj")]
        buf = {z: torch.cat(x) for z, x in buf.items()}
        Rn, tn, ni = [], [], []
        dj = d.repeat_interleave(J)
        # dense correspondences -> lifted with the depth map -> jump
        for c in range(0, len(oj), 40):
            z = slice(c, c + 40)
            e = {u: x[z] for u, x in buf.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o1 = net.forward_paired_batch(
                    crops(img, cb[z]), e["rgb"], **({"render_geom": pack_render_geom(e)} if geom else {})
                )
            seg = o1["seg_logits"].float().sigmoid()
            fr, fz = F_.normalize(o1["feat_real"].float().flatten(2), dim=1), F_.normalize(
                o1["feat_render"].float().flatten(2), dim=1
            )
            h, w = o1["feat_real"].shape[-2:]
            seg = F_.interpolate(seg, (h, w), mode="bilinear", align_corners=False).flatten(1)
            B_ = len(seg)
            xo = e["xyz_obj"].float()
            xo = xo if xo.shape[1] == 3 else xo.permute(0, 3, 1, 2)
            occ, ix = surface_indices(e["mask"].float(), (h, w))
            eg = surface_indices(e["edge_mask"].float(), (h, w))[0].flatten(1)
            occ, ix = occ.flatten(1), ix.flatten(1)
            pr = (occ.float() + eg.float()) * (0.2 + torch.rand_like(seg))
            vv, pick = pr.topk(a.N, 1)
            okx = vv > 0
            X = xo.flatten(2).gather(2, ix.gather(1, pick)[:, None].expand(-1, 3, -1)).transpose(1, 2)
            sim = torch.einsum("bcn,bcm->bnm", fz.gather(2, pick[:, None].expand(-1, fz.shape[1], -1)), fr)
            sim = sim.masked_fill((seg <= 0.2)[:, None], -1.0)
            cm, bi = sim.max(2)
            st = (cb[z][:, 2] - cb[z][:, 0]) / S
            uc = torch.stack([(bi % w + 0.5) * S / w - 0.5, (bi // w + 0.5) * S / h - 0.5], -1)
            uv = cb[z][:, None, :2] + uc * st[:, None, None]
            ui, vi = uv[..., 0].round().long(), uv[..., 1].round().long()
            inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            zz = torch.where(inside, D[vi.clamp(0, H - 1), ui.clamp(0, W - 1)], 0.0) * 1000
            Y = torch.stack([(uv[..., 0] - K[0, 2]) * zz / K[0, 0], (uv[..., 1] - K[1, 2]) * zz / K[1, 1], zz], -1)
            okx = (
                okx
                & (cm > 0.5)
                & (zz > 0)
                & ((zz - cc.repeat_interleave(J, 0)[z][:, None, 2]).abs() < 1.5 * dj[z][:, None])
            )
            Ra, ta, na = solve(X, Y, uv, okx, K, st, dj[z])
            Rn.append(Ra)
            tn.append(ta)
            ni.append(na)
        Rn, tn, ni = torch.cat(Rn), torch.cat(tn), torch.cat(ni)
        bad = (ni < 12) | ~torch.isfinite(Rn).all(-1).all(-1) | ~torch.isfinite(tn).all(-1)
        Rn[bad], tn[bad] = Rs[bad], ts[bad]
        t2 = sync()
        TT["jump"] += t2 - t1
        TT["solved"] += float((~bad).float().mean())
        P = torch.eye(4, device=dev).repeat(len(oj), 1, 1)
        P[:, :3, :3] = Rn
        P[:, :3, 3] = tn / 1000
        P0 = torch.eye(4, device=dev).repeat(m, 1, 1)
        P0[:, :3, :3] = R0
        P0[:, :3, 3] = t_0 / 1000
        P = sapr(F, P, oj, 3).float().reshape(m, J, 4, 4)
        A = torch.cat([P0[:, None], P], 1)
        w, s = wbps(F, A.reshape(-1, 4, 4), [o for o in ob for _ in range(G)], G)
        b = w.argmax(1)
        Pn = A[torch.arange(m, device=dev), b].cpu().numpy()
        b, s = b.cpu().numpy(), s.cpu().numpy()
        t3 = sync()
        TT["polish"] += t3 - t2
        TT["new"] += int((b > 0).sum())
        for q_, i in enumerate(sel):
            if b[q_] > 0:
                r = {u: x for u, x in L[i].items() if u not in ("x", "l")}
                X_ = Pn[q_]
                r.update(
                    R=[round(float(u), 8) for u in X_[:3, :3].reshape(-1)],
                    t=[round(float(u) * 1000, 4) for u in X_[:3, 3]],
                    score_6d=round(float(s[q_]), 5),
                    s0=round(float(s6[i]), 5),
                    l0=round(float(lg[i]), 3),
                    x0=L[i]["x"],
                    jl=round(float(jl[q_, b[q_] - 1]), 3),
                    ni=int(ni[q_ * J + b[q_] - 1]),
                    time=round(r["time"] + t3 - t0, 4),
                )
                fo.write(json.dumps(r) + "\n")
        fo.write(json.dumps(dict(k=[int(x) for x in k], time=round(t3 - t0, 4))) + "\n")
        n % 20 == 0 and print(a.ds, n, len(ks), " ".join("%s %.2f" % (x, y / n) for x, y in TT.items()), flush=True)
print("JUMP_DONE", a.ds, n, "images", " ".join("%s %.2f" % (x, y / max(n, 1)) for x, y in TT.items()), flush=True)
