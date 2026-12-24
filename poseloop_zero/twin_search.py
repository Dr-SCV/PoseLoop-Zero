"""Twin search (ours): many CAD models look the same after a turn (cups, cans, boxes) and only texture or small
details tell the turns apart; a few start poses miss the right one.
Every accepted pose of an object with geometric twins (find_twins.py, found from the CAD model only) gets its twin
  poses; they are refined by SAPR, and WBPS chooses among the pose and its twins.
usage: twin_search.py ds b_raw out_raw [--ct contrast file] [--top 40]   (same rows in the same order; R, t replaced
  where a twin wins; score_6d unchanged; time of the step added to every row)"""

from paths import BOP_DIR, WORK_DIR, WAPR_DIR
import argparse
import collections
import json
import os
import sys
import time
import numpy as np
import torch

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "out")]
ap.add_argument("--ct", default="")
ap.add_argument("--top", type=int, default=40)
ap.add_argument("--faces", type=int, default=15000)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from wapr import WAPREstimator, recipe
from wapr.bop import load_bop_rgbd, load_mesh_m
from wapr.estimator import center_from_mesh
from wapr.ogl import depth2xyzmap_batch
from decide import conflicts, decide, evidence
from solid import Solid

recipe.visualize = False
BD = BOP_DIR
MAXR = 120
info = {int(k): v for k, v in json.load(open(f"{BD}/{a.ds}/models_eval/models_info.json")).items()}
dia = {o: v["diameter"] for o, v in info.items()}
src = os.path.basename(os.path.dirname(os.path.realpath(f"{BD}/{a.ds}/models")))
TW = {
    int(o): [np.array(T).reshape(4, 4) for _, T in L]
    for o, L in json.load(open(f"{WORK_DIR}/cache/twins/{src}.json")).items()
}


def syms(x):
    S = [np.eye(4)] + [np.array(s, float).reshape(4, 4) for s in x.get("symmetries_discrete", [])]
    for c in x.get("symmetries_continuous", []):
        ax = np.array(c["axis"], float)
        of = np.array(c["offset"], float)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        T = []
        for q in range(72):
            w = q * np.pi / 36
            M = np.eye(4)
            M[:3, :3] = np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
            M[:3, 3] = of - M[:3, :3] @ of
            T.append(M)
        S = [s @ t for s in S for t in T]
    return np.array(S)


# twins that equal a declared symmetry need no decision
for o, L in TW.items():
    x = info[o]
    C = np.array([[x["min_" + c] + (z >> i & 1) * x["size_" + c] for i, c in enumerate("xyz")] for z in range(8)])
    S = syms(x)
    SC = np.einsum("kij,nj->kni", S[:, :3, :3], C) + S[:, None, :3, 3]
    keep = []
    for T in L:
        X = C @ T[:3, :3].T + T[:3, 3]
        if min(np.linalg.norm(X[None] - SC, axis=2).max(1)) > 0.15 * x["diameter"] and all(
            min(
                np.linalg.norm(
                    X[None] - (np.einsum("kij,nj->kni", (Q @ S)[:, :3, :3], C) + (Q @ S)[:, None, :3, 3]), axis=2
                ).max(1)
            )
            > 0.15 * x["diameter"]
            for Q in keep
        ):
            keep.append(T)
    TW[o] = keep
print("twins to decide:", {o: len(L) for o, L in TW.items() if L}, flush=True)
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


R = [dict(json.loads(l), x=x) for x, l in enumerate(open(a.raw))]
evidence(R, a.ct, 0.2) if a.ct else None
s = np.array([r["score_6d"] for r in R])
q = np.empty(len(R))
q[s.argsort(kind="stable")] = (np.arange(len(R)) + 1) / len(R)
per = collections.defaultdict(list)
for r, z in zip(R, q):
    r["q6"] = float(z)
    per[(r["scene_id"], r["im_id"])].append(r)
S = Solid(a.ds)
objs_ = sorted({r["obj_id"] for r in R})
[S.model(o) for o in objs_]
[mesh(o) for o in objs_ if TW.get(o)]
T0 = n = nr = sw = 0
keys = sorted(per)[: a.limit or None]
TM = {}
with torch.no_grad():
    for k in keys:
        L = per[k]
        Z = [r for v, r in sorted(decide(L, conflicts(S, L, 0.1), dia, 0.03, 0.1), key=lambda x: -x[0]) if v > 0.02][
            : a.top
        ]
        Z = [r for r in Z if TW.get(r["obj_id"])]
        torch.cuda.synchronize()
        t0 = time.time()
        if Z:
            rgb, dep, K = load_bop_rgbd(BD, a.ds, *k)
            dep = np.asarray(dep, np.float32)
            dep = dep[..., 0] if dep.ndim == 3 else dep
            F = dict(
                K=K,
                rgb=torch.as_tensor(np.asarray(rgb), device=dev, dtype=torch.float32),
                dep=torch.as_tensor(dep, device=dev),
            )
            F["xyz"] = depth2xyzmap_batch(
                F["dep"][None], torch.as_tensor(K, device=dev, dtype=torch.float32)[None]
            ).permute(0, 3, 1, 2)
            PP, OB, RI = [], [], []
            for x, r in enumerate(Z):
                B = np.eye(4)
                B[:3, :3] = np.array(r["R"]).reshape(3, 3)
                B[:3, 3] = r["t"]
                for T in [np.eye(4)] + TW[r["obj_id"]]:
                    Q = B @ T
                    Q[:3, 3] /= 1000
                    PP.append(Q)
                    OB.append(r["obj_id"])
                    RI.append(x)
            RI = np.array(RI)
            P = torch.as_tensor(np.array(PP, np.float32), device=dev)
            first = np.r_[True, RI[1:] != RI[:-1]]
            tw = np.nonzero(~first)[0]
            P[tw] = sapr(F, P[tw], [OB[i] for i in tw], 2).float()
            # WBPS in groups of 6: the pose and up to 5 twins (padded with the pose); logits relative to the pose
            G6 = []
            for x in range(len(Z)):
                ix = np.nonzero(RI == x)[0]
                G6 += [([ix[0], *ix[1 + c : 6 + c]] + [ix[0]] * 5)[:6] for c in range(0, len(ix) - 1, 5)]
            g6 = np.array(G6)
            wg = wbps(F, P[g6.reshape(-1)], [OB[i] for i in g6.reshape(-1)], 6)[0].reshape(-1, 6)
            wg = (wg - wg[:, :1])[:, 1:].reshape(-1).cpu().numpy()
            W = np.zeros(len(P))
            W[g6[:, 1:].reshape(-1)] = wg
            W[first] = 0
            Pn = P.cpu().numpy()
            for x, r in enumerate(Z):
                ix = np.nonzero(RI == x)[0]
                j = ix[int(np.argmax(W[ix]))]
                if j != ix[0]:
                    r["R"] = [round(float(v), 8) for v in Pn[j, :3, :3].reshape(-1)]
                    r["t"] = [round(float(v) * 1000, 4) for v in Pn[j, :3, 3]]
                    r["twin"] = round(float(W[j]), 3)
                    sw += 1
        torch.cuda.synchronize()
        TM[k] = time.time() - t0
        T0 += TM[k]
        n += 1
        nr += len(Z)
        if n % 100 == 0:
            print(f"{a.ds} {n}/{len(keys)} {T0 / n:.2f} s/img, {nr / n:.1f} rows", flush=True)
with open(a.out, "w") as fo:
    for r in R:
        k = (r["scene_id"], r["im_id"])
        r["time"] = round(r["time"] + TM.get(k, 0), 4)
        fo.write(json.dumps({q: v for q, v in r.items() if q not in ("x", "q6", "z", "e")}) + "\n")
print(
    "TWIN_SEARCH_DONE",
    a.ds,
    n,
    "images %.3f s/img, %.1f rows/img, %d poses changed" % (T0 / max(n, 1), nr / max(n, 1), sw),
)
