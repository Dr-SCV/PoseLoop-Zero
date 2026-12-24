"""PoseLoop-Zero, pose stage: hypothesis racing over (proposal, class, start pose).
R0  every proposal of the image (up to --props) x its --k best 2D classes: 6 starts, --it0 masked WAPR iterations,
  WBPS -> {out}s_raw.jsonl
R1  per proposal the --m best classes by WBPS + w2d*log(2D class score); the --pairs best pairs of the image by 2D
  score x pose score go on
R2  24 starts + the R0 pose: 1 WAPR iteration, WBPS keeps the --keep best starts -> 2 WAPR + 2 SAPR iterations -> WBPS
  -> {out}b_raw.jsonl
Heavy vertex-coloured meshes are simplified for rendering (160 px crops). usage: race_poses.py ds cls2.jsonl
  out_prefix [--targets f] [--refine 0|1]"""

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
[ap.add_argument(x) for x in ("ds", "cls", "out")]
ap.add_argument("--props", type=int, default=60)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--nbig", type=int, default=0, help="the best nbig proposals are screened with kbig classes")
ap.add_argument("--kbig", type=int, default=30)
ap.add_argument("--relp", type=float, default=0.0)
ap.add_argument("--relc", type=float, default=0.0)
ap.add_argument("--it0", type=int, default=2)
ap.add_argument("--m", type=int, default=2)
ap.add_argument("--pairs", type=int, default=40)
ap.add_argument("--keep", type=int, default=6)
ap.add_argument("--w2d", type=float, default=0.02)
ap.add_argument("--tpri", type=float, default=0.05)
ap.add_argument("--nms0", type=float, default=0.25)
ap.add_argument("--wit", type=int, default=2)
ap.add_argument("--sit", type=int, default=2)
ap.add_argument("--refine", type=int, default=1)
ap.add_argument(
    "--t1",
    action="store_true",
    help="Track 1 mode: only the objects listed for the image are considered (never used for Tracks 2/3)",
)
ap.add_argument("--targets", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--faces", type=int, default=15000)
ap.add_argument("--faces0", type=int, default=3000, help="mesh size for the screening round")
ap.add_argument(
    "--base",
    default="",
    help="Track 1: prefix of the Track 2 run (same settings); pairs it has already screened or refined are taken from its files",
)
ap.add_argument("--nview", type=int, default=8, help="camera directions of the R2 starts")
ap.add_argument("--ninp", type=int, default=3)
ap.add_argument("--dumph", default="", help="dev: write all final hypotheses to this file")
ap.add_argument("--reuse", action="store_true", help="dev: take R0 from an existing {out}s_raw.jsonl")
ap.add_argument("--tagb", default="b")
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from pycocotools import mask as mu
from wapr import WAPREstimator, recipe
from wapr.bop import load_bop_rgbd, load_mesh_m, target_frames
from wapr.estimator import make_view_rots, guess_translations, center_from_mesh
from wapr.ogl import depth2xyzmap_batch

recipe.visualize = False
BC = BOP_DIR
MAXR = 120
info = json.load(open(f"{BC}/{a.ds}/models/models_info.json"))
DI = {int(o): v["diameter"] / 1000 for o, v in info.items()}
frames = [tuple(f[:2]) for f in target_frames(BC, a.ds)]
if a.targets:
    W = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BC}/{a.ds}/{a.targets}"))}
    frames = [f for f in frames if f in W]
if a.limit:
    frames = frames[: a.limit]
I = {}
allp = []
# CNT: Track 1 only, the objects (and numbers) the task lists for an image
CNT = collections.defaultdict(dict)
if a.t1:
    [
        CNT[(t["scene_id"], t["im_id"])].__setitem__(t["obj_id"], t["inst_count"])
        for t in json.load(open(f"{BC}/{a.ds}/{a.targets or 'test_targets_bop19.json'}"))
    ]
for l in open(a.cls):
    r = json.loads(l)
    pres = CNT.get((r["scene_id"], r["image_id"]), {})
    if a.t1 and not pres:
        continue
    for p in r["props"]:
        if a.t1:
            kx = [x for x, o in enumerate(p["cls"]) if o in pres]
            p.update(cls=[p["cls"][x] for x in kx], sem=[p["sem"][x] for x in kx], app=[p["app"][x] for x in kx])
        sem, app, c = np.maximum(p["sem"], 1e-3), np.maximum(p["app"], 1e-3), p["cls"]  # cosines can be negative
        rr = np.array([p["ext"] / DI[o] if p["ext"] > 0 else 1.0 for o in c])
        sz = np.where(rr <= 1.25, 1.0, np.exp(-(((rr - 1.25) / 0.25) ** 2)))
        p["s"] = (sem * app) ** 1.5 * sz * p["prop_score"] * (sem / sem.max() * app / max(app.max(), 1e-6)) ** 8
        p["best"] = float(p["s"].max())
        allp.append(p["best"])
    I[(r["scene_id"], r["image_id"])] = r
allp = np.sort(np.array(allp))
pct = lambda x: float(np.searchsorted(allp, x, side="right")) / len(allp)

E = WAPREstimator(device="cuda:0")
M = {}
dev = E.device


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


LOD = 1


def mesh(o):
    if (
        (o, LOD) not in M
        and (o, 1) in M
        and (len(M[(o, 1)][0].faces) <= a.faces0 * 1.3 or getattr(M[(o, 1)][0].visual, "uv", None) is not None)
    ):
        M[(o, LOD)] = M[(o, 1)]  # small and textured meshes: the same geometry at both levels of detail
    if (o, LOD) not in M:
        m, dia = load_mesh_m(BC, a.ds, o)
        s = E.prepare_meshes([simplify(m, a.faces if LOD else a.faces0)])[0]
        M[(o, LOD)] = (s, dia, np.asarray(center_from_mesh(s), np.float32), E.renderer.cached_mesh_id(s))
    return M[(o, LOD)]


R0, RF = make_view_rots(3, 2), make_view_rots(a.nview, a.ninp)
from wapr.pose_groups import wbps_group_sizes

while len(RF) + 1 not in wbps_group_sizes:
    RF = RF[:-1]  # the R0 pose joins the group


class Frame:
    def __init__(s, rgb, depth, K):
        s.K = K
        s.rgb = torch.as_tensor(rgb, device=dev, dtype=torch.float32)
        s.dep = torch.as_tensor(depth, device=dev, dtype=torch.float32)
        s.depth = depth
        s.xyz = depth2xyzmap_batch(s.dep[None], torch.as_tensor(K, device=dev, dtype=torch.float32)[None]).permute(
            0, 3, 1, 2
        )


def rows_of(objs):
    ms = [mesh(o) for o in objs]
    return (
        [m[0] for m in ms],
        np.stack([m[2] for m in ms]),
        np.array([m[1] for m in ms], np.float32),
        [m[3] for m in ms],
    )


def refine(F, name, P, objs, mk, it, masked):
    """P (N,4,4) poses of the original object frame; objs/mk: object id and mask row index of every pose"""
    out = []
    for c in range(0, len(P), MAXR):
        ms, ce, di, ids = rows_of(objs[c : c + MAXR])
        m = F.masks[mk[c : c + MAXR]].float() if masked else None
        out.append(
            E._refine(
                E.nets[name],
                P[c : c + MAXR],
                F.rgb,
                F.dep,
                m,
                F.K,
                ms[0],
                ce,
                di,
                iters=it,
                max_rot=recipe.wapr_max_rot_rad if masked else recipe.sapr_max_rot_rad,
                crop_ratio=recipe.refine_crop_ratio,
                use_mask=masked,
                meshes=ms,
                group_size=len(ms),
                observed_xyz=F.xyz,
                mesh_ids=ids,
            )
        )
    return torch.cat(out)


def score(F, P, objs, G):
    wg, bg = [], []
    st = MAXR // G * G
    for c in range(0, len(P), st):
        ms, ce, di, ids = rows_of(objs[c : c + st])
        w, b = E._wbps(
            P[c : c + st], F.rgb, F.dep, None, F.K, ms[0], ce, di, G, meshes=ms, observed_xyz=F.xyz, mesh_ids=ids
        )
        wg.append(w.float())
        bg.append(b.float())
    return torch.cat(wg), (100.0 - torch.cat(bg).max(1).values) / 200.0


def starts(rots, tr):  # tr (N,3) -> (N*G,4,4)
    P = np.zeros((len(tr), len(rots), 4, 4), np.float32)
    P[..., 3, 3] = 1
    P[..., :3, :3] = rots[None]
    P[..., :3, 3] = tr[:, None]
    return torch.as_tensor(P.reshape(-1, 4, 4), device=dev)


rep = lambda L, n: [x for x in L for _ in range(n)]
fs, fb = f"{a.out}s_{a.ds}_raw.jsonl", f"{a.out}{a.tagb}_{a.ds}_raw.jsonl"
old = collections.defaultdict(list)
done = set()
if a.reuse:
    for l in open(fs):
        r = json.loads(l)
        old[(r["scene_id"], r["im_id"])].append(r)
# resume: images complete in the last file written
elif os.path.exists(fs) and (not a.refine or os.path.exists(fb)):
    done = {(r["scene_id"], r["im_id"]) for r in map(json.loads, open(fb if a.refine else fs))}
    keep = [l for l in open(fs) if (lambda r: (r["scene_id"], r["im_id"]) in done)(json.loads(l))]
    open(fs, "w").writelines(keep)
if not done and not a.reuse:
    open(fs, "w").close()
if a.refine and not done:
    open(fb, "w").close()
os_ = None if a.reuse else open(fs, "a")
ob = open(fb, "a") if a.refine else None
T0 = time.time()
n = 0
TT = collections.Counter()


def dump(f, key, pr, P, s, dt, r):
    for (j, o, sc), Pi, si in zip(pr, P, s):
        p = r["props"][j]
        q = round(pct(p["best"]), 5)
        f.write(
            json.dumps(
                dict(
                    scene_id=key[0],
                    im_id=key[1],
                    obj_id=o,
                    ci=j,
                    fused=q,
                    src={"ours": q},
                    score_6d=round(float(si), 5),
                    R=[round(float(x), 8) for x in Pi[:3, :3].reshape(-1)],
                    t=[round(float(x) * 1000, 4) for x in Pi[:3, 3]],
                    bbox=p["bbox"],
                    time=round(dt, 4),
                    time_src={"ours": r["time"]},
                    s2d_cls=round(float(sc), 7),
                    pscore=round(p["best"], 6),
                )
            )
            + "\n"
        )
    f.flush()


def basefile(f):
    D = collections.defaultdict(dict)
    for l in open(f):
        q = json.loads(l)
        P = np.eye(4, dtype=np.float32)
        P[:3, :3] = np.array(q["R"]).reshape(3, 3)
        P[:3, 3] = np.array(q["t"]) / 1000
        D[(q["scene_id"], q["im_id"])][(q["ci"], q["obj_id"])] = (P, q["score_6d"])
    return D


BS, BB = (basefile(f"{a.base}s_{a.ds}_raw.jsonl"), basefile(f"{a.base}b_{a.ds}_raw.jsonl")) if a.base else ({}, {})


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# PRELOAD: meshes are onboarding, not part of the image time
objs_ = sorted({o for r in I.values() for p in r["props"] for o in p["cls"]})
for LOD in (1, 0):
    for o in objs_:
        mesh(o)
for k, key in enumerate(frames):
    if key in done or key not in I:
        continue
    r = I[key]
    t0 = sync()
    rgb, depth, K = load_bop_rgbd(BC, a.ds, *key)
    depth = np.asarray(depth, np.float32)
    depth = depth[..., 0] if depth.ndim == 3 else depth
    F = Frame(rgb, depth, K)
    J = sorted(range(len(r["props"])), key=lambda j: -r["props"][j]["best"])
    mx = r["props"][J[0]]["best"]
    J = [j for j in J if r["props"][j]["best"] >= a.relp * mx][: a.props]
    mk = [mu.decode(r["props"][j]["segmentation"]).astype(np.uint8) for j in J]
    ok = [x for x, m in enumerate(mk) if (m.astype(bool) & (depth > 0)).any()]
    J = [J[x] for x in ok]
    mk = [mk[x] for x in ok]
    if not J:
        continue
    F.masks = torch.as_tensor(np.stack(mk), device=dev)
    tr = np.asarray(guess_translations(depth, mk, K, device=dev))
    slot = {j: x for x, j in enumerate(J)}
    with torch.no_grad():
        if a.reuse:
            pr = [(q["ci"], q["obj_id"], q["s2d_cls"]) for q in old[key] if q["ci"] in slot]
            P0 = np.zeros((len(pr), 4, 4), np.float32)
            P0[:, 3, 3] = 1
            for x, q in enumerate([q for q in old[key] if q["ci"] in slot]):
                P0[x, :3, :3] = np.array(q["R"]).reshape(3, 3)
                P0[x, :3, 3] = np.array(q["t"]) / 1000
            s0 = np.array([q["score_6d"] for q in old[key] if q["ci"] in slot])
            t1 = sync()
            t0 = t1
        else:
            pr = []
            for q_, j in enumerate(J):
                p = r["props"][j]
                o = np.argsort(-p["s"])[: a.kbig if q_ < a.nbig else a.k]
                pr += [(j, p["cls"][x], p["s"][x]) for x in o if p["s"][x] >= a.relc * p["best"]]
            LOD = 0
            pr.sort(key=lambda x: x[1])
            G = len(R0)
            have = BS.get(key, {})
            nw = [x for x in range(len(pr)) if (pr[x][0], pr[x][1]) not in have]
            P0 = np.zeros((len(pr), 4, 4), np.float32)
            s0 = np.zeros(len(pr), np.float32)
            for x in range(len(pr)):
                if (pr[x][0], pr[x][1]) in have:
                    P0[x], s0[x] = have[(pr[x][0], pr[x][1])]
            if nw:
                pn = [pr[x] for x in nw]
                P = starts(R0, tr[[slot[x[0]] for x in pn]])
                ob_ = rep([x[1] for x in pn], G)
                mi = rep([slot[x[0]] for x in pn], G)
                P = refine(F, "wapr_w_mask", P, ob_, mi, a.it0, True)
                w, s = score(F, P, ob_, G)
                b = w.argmax(1)
                P0[nw] = P.reshape(-1, G, 4, 4)[torch.arange(len(pn), device=dev), b].cpu().numpy()
                s0[nw] = s.cpu().numpy()
            TT["new0"] += len(nw)
            t1 = sync()
            dump(os_, key, pr, P0, s0, t1 - t0, r)
            TT["r0"] += t1 - t0
            TT["pairs0"] += len(pr)
        LOD = 1
        if a.refine:
            d = s0 + a.w2d * np.log(np.maximum([x[2] for x in pr], 1e-12))
            by = collections.defaultdict(list)
            for x in np.argsort(-d):
                by[pr[x][0]].append(x)
            pri = {
                x: r["props"][j]["best"] * np.exp((d[x] - d.max()) / a.tpri) for j, L in by.items() for x in L[: a.m]
            }
            # one candidate per place and class: duplicates of an instance do not use up the budget
            cand = []
            # Track 1: every listed object gets candidates
            quota = {o: 2 * c + 2 for o, c in CNT.get(key, {}).items()}
            for x in sorted(pri, key=lambda x: -pri[x]):
                if len(cand) >= a.pairs and quota.get(pr[x][1], 0) <= 0:
                    continue
                if not any(
                    pr[y][1] == pr[x][1] and np.linalg.norm(P0[y, :3, 3] - P0[x, :3, 3]) < a.nms0 * DI[pr[x][1]]
                    for y in cand
                ):
                    cand.append(x)
                    quota[pr[x][1]] = quota.get(pr[x][1], 0) - 1
            sel = sorted(cand, key=lambda x: pr[x][1])
            haveb = BB.get(key, {})
            old_ = [x for x in sel if (pr[x][0], pr[x][1]) in haveb]
            if old_:
                po = [pr[x] for x in old_]
                to = [haveb[(x[0], x[1])] for x in po]
                sel = [x for x in sel if (pr[x][0], pr[x][1]) not in haveb]
                TT["pairs2"] += len(old_)
            reused = lambda: (
                dump(ob, key, po, np.stack([x[0] for x in to]), np.array([x[1] for x in to]), 0.0, r) if old_ else None
            )
            if not sel:
                reused()
                n += 1
                continue
            TT["new2"] += len(sel)
            ps = [pr[x] for x in sel]
            G = len(RF) + 1
            P = starts(RF, tr[[slot[x[0]] for x in ps]]).reshape(len(ps), G - 1, 4, 4)
            P = torch.cat([P, torch.as_tensor(P0[sel], device=dev)[:, None]], 1).reshape(-1, 4, 4)
            P = refine(F, "wapr_w_mask", P, rep([x[1] for x in ps], G), rep([slot[x[0]] for x in ps], G), 1, True)
            w, _ = score(F, P, rep([x[1] for x in ps], G), G)
            top = w.topk(a.keep, dim=1).indices
            P = P.reshape(-1, G, 4, 4)[torch.arange(len(ps), device=dev)[:, None], top].reshape(-1, 4, 4)
            H = a.keep
            ob_ = rep([x[1] for x in ps], H)
            mi = rep([slot[x[0]] for x in ps], H)
            P = refine(F, "wapr_w_mask", P, ob_, mi, a.wit, True)
            P = refine(F, "sapr", P, ob_, mi, a.sit, False)
            w, s = score(F, P, ob_, H)
            b = w.argmax(1)
            Pb = P.reshape(-1, H, 4, 4)[torch.arange(len(ps), device=dev), b]
            if a.dumph:
                NJ = 4
                g_ = torch.Generator(device=dev).manual_seed(0)
                ax = torch.randn(len(ps) * NJ, 3, generator=g_, device=dev)
                ax = ax / ax.norm(dim=1, keepdim=True) * np.deg2rad(6)
                Q = Pb[:, None].repeat(1, NJ, 1, 1).reshape(-1, 4, 4).clone()
                sk = torch.zeros(len(Q), 3, 3, device=dev)
                sk[:, 0, 1], sk[:, 0, 2], sk[:, 1, 0], sk[:, 1, 2], sk[:, 2, 0], sk[:, 2, 1] = (
                    -ax[:, 2],
                    ax[:, 1],
                    ax[:, 2],
                    -ax[:, 0],
                    -ax[:, 1],
                    ax[:, 0],
                )
                Q[:, :3, :3] = torch.linalg.matrix_exp(sk) @ Q[:, :3, :3]
                Q[:, :3, 3] += (
                    0.02
                    * torch.randn(len(Q), 3, generator=g_, device=dev)
                    * torch.tensor([DI[x[1]] for x in ps for _ in range(NJ)], device=dev, dtype=torch.float32)[:, None]
                )
                oq, mq = rep([x[1] for x in ps], NJ), rep([slot[x[0]] for x in ps], NJ)
                Q = refine(F, "sapr", Q, oq, mq, 2, False).reshape(-1, NJ, 4, 4)
                U = refine(F, "wapr_wo_mask", Pb.clone(), [x[1] for x in ps], [slot[x[0]] for x in ps], 2, False)[
                    :, None
                ]
                HY = torch.cat([P.reshape(-1, H, 4, 4), Q, U], 1).cpu().numpy()
                wn = w.cpu().numpy()
                with open(a.dumph, "a") as fh:
                    [
                        fh.write(
                            json.dumps(
                                dict(
                                    k=[*key],
                                    o=x[1],
                                    ci=x[0],
                                    s=round(float(si), 5),
                                    w=[round(float(v), 4) for v in wi],
                                    P=[[round(float(v), 6) for v in p_[:3].reshape(-1)] for p_ in h],
                                )
                            )
                            + "\n"
                        )
                        for x, h, wi, si in zip(ps, HY, wn, s.cpu().numpy())
                    ]
            Pf = Pb.cpu().numpy()
            t2 = sync()
            dump(ob, key, ps, Pf, s.cpu().numpy(), t2 - t1, r)
            reused()
            TT["r2"] += t2 - t1
            TT["pairs2"] += len(ps)
    n += 1
    if n % 20 == 0:
        print(f"{a.ds} {k + 1}/{len(frames)} " + " ".join(f"{q} {v / n:.2f}" for q, v in TT.items()), flush=True)
print(
    f"{a.ds} done: {n} images, "
    + " ".join(f"{q} {v / max(n, 1):.2f}" for q, v in TT.items())
    + f", wall {(time.time() - T0) / max(n, 1):.2f} s per image",
    flush=True,
)
