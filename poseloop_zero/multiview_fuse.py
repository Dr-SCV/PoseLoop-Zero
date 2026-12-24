"""Multi-view fusion for static scenes: the objects themselves calibrate the cameras (idea of CosyPose, Labbe et al.,
ECCV 2020); ours: all hypotheses of all images vote, visibility from the depth maps, exclusion in the world. Confident
poses of the images of a scene are chained into one world (no given camera poses, no labels);
every hypothesis of every image votes in that world, visibility comes from the depth maps, and the fused objects are
  projected back into every image.
usage: multiview_fuse.py ds det.csv raw.jsonl m6.jsonl out_prefix [--gt] [--s .9 --l 0 --mini 3]"""

from paths import BOP_DIR
import argparse
import collections
import csv
import glob
import json
import os
import sys
import time
import numpy as np
import cv2
import trimesh
from joblib import Parallel, delayed

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "csv", "raw", "m6", "out")]
ap.add_argument("--gt", action="store_true")
ap.add_argument("--s", type=float, default=0.9)
ap.add_argument("--l", type=float, default=0.0)
ap.add_argument("--mini", type=int, default=3)
ap.add_argument("--tol", type=float, default=0.15)
ap.add_argument("--cl", type=float, default=0.15)
ap.add_argument("--scenes", default="")
ap.add_argument("--agree", type=float, default=0.6)
ap.add_argument("--minw", type=int, default=3)
ap.add_argument("--win", type=int, default=50)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--s2", type=float, default=0.8)
ap.add_argument("--l2", type=float, default=-1.5)
ap.add_argument("--v2", type=float, default=0.3)
a = ap.parse_args()
BD = f"{BOP_DIR}/{a.ds}"
td = [d for d in sorted(glob.glob(BD + "/test*")) if os.path.isdir(d)][0]
info = {int(k): v for k, v in json.load(open(BD + "/models_eval/models_info.json")).items()}


def syms(x):
    S = [np.eye(4)] + [np.array(s, float).reshape(4, 4) for s in x.get("symmetries_discrete", [])]
    for c in x.get("symmetries_continuous", []):
        ax = np.array(c["axis"], float)
        of = np.array(c["offset"], float)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        T = []
        for q in range(36):
            w = q * np.pi / 18
            M = np.eye(4)
            M[:3, :3] = np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
            M[:3, 3] = of - M[:3, :3] @ of
            T.append(M)
        S = [s @ t for s in S for t in T]
    return np.array(S)


SY = {o: syms(x) for o, x in info.items()}
DIA = {o: x["diameter"] for o, x in info.items()}
CO = {
    o: np.array(
        [[x["min_" + c] + (z >> i & 1) * x["size_" + c] for i, c in enumerate("xyz")] + [1.0] for z in range(8)]
    )
    for o, x in info.items()
}
SC = {o: np.einsum("kij,nj->kni", SY[o], CO[o]) for o in info}
CONT = {o: bool(x.get("symmetries_continuous")) for o, x in info.items()}


def dist(o, A, B):
    """A one pose, B (n,4,4): largest corner distance over the best symmetry, in diameters; and that symmetry"""
    X = CO[o] @ A.T
    Y = np.einsum("nij,kpj->nkpi", B, SC[o])
    e = np.linalg.norm(Y[..., :3] - X[None, None, :, :3], axis=3).max(2)
    k = e.argmin(1)
    return e[np.arange(len(B)), k] / DIA[o], k


def kabsch(P, Q, w):
    w = w / w.sum()
    p, q = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    U, _, V = np.linalg.svd((w[:, None] * (P - p)).T @ (Q - q))
    D = np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))])
    R = V.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = q - R @ p
    return T


inv = lambda T: np.block([[T[:3, :3].T, -T[:3, :3].T @ T[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]])


def pose(R, t):
    T = np.eye(4)
    T[:3, :3] = np.array(R).reshape(3, 3)
    T[:3, 3] = t
    return T


LG = {r["x"]: r["l"] for r in map(json.loads, open(a.m6)) if "x" in r}
RW = {}
for x, l in enumerate(open(a.raw)):
    r = json.loads(l)
    RW[(r["scene_id"], r["im_id"], r["obj_id"], round(r["t"][0], 2), round(r["t"][1], 2), round(r["t"][2], 2))] = (
        r["score_6d"],
        LG.get(x, -9.0),
    )
IM = collections.defaultdict(lambda: collections.defaultdict(list))
TIME = {}
for q in csv.DictReader(open(a.csv)):
    s, i, o = int(q["scene_id"]), int(q["im_id"]), int(q["obj_id"])
    t = np.array(q["t"].split(), float)
    z = RW.get((s, i, o, *[round(float(v), 2) for v in t]), (0.0, -9.0))
    IM[s][i].append(dict(o=o, T=pose(q["R"].split(), t), v=float(q["score"]), s=z[0], l=z[1]))
    TIME[(s, i)] = float(q["time"])
PTS = {}
for o in info:
    m = trimesh.load(f"{BD}/models_eval/obj_{o:06d}.ply", process=False, force="mesh")
    p, f = trimesh.sample.sample_surface(m, 400, seed=0)
    PTS[o] = (np.asarray(p), np.asarray(m.face_normals[f]))


def register(I, strict=True, mini=3):
    """images of one scene -> camera to world of every image that could be chained, and the number of agreeing
    objects"""
    tight = {i: [r for r in L if r["s"] > a.s and r["l"] > a.l and r["v"] > 0.5] for i, L in I.items()}
    loose = {i: [r for r in L if r["s"] > a.s2 and r["l"] > a.l2 and r["v"] > a.v2] for i, L in I.items()}
    C = dict(tight if strict else loose)
    second = not strict
    i0 = max(C, key=lambda i: (len({r["o"] for r in C[i]}), sum(r["s"] for r in C[i])))
    if len(C[i0]) < mini:
        return {}, {}
    cam = {i0: np.eye(4)}
    W = [dict(o=r["o"], T=r["T"].copy(), n=1) for r in C[i0]]
    todo = set(C) - {i0}
    ninl = {i0: len(W)}

    def ok(i, m):
        if not m or len(m) < mini:
            return False
        nw, nc = collections.Counter(u["o"] for u in W), collections.Counter(q["o"] for q in C[i])
        # most of the sure objects that both know must agree, else things were moved
        return len(m) >= a.agree * sum(min(nw[o], nc[o]) for o in nc)

    def loc(i):
        best = (0, None, None)
        seen = []
        for r in sorted(C[i], key=lambda r: CONT[r["o"]])[:12]:
            for w in W:
                if w["o"] != r["o"]:
                    continue
                for S in (SY[r["o"]] if not CONT[r["o"]] else SY[r["o"]][::6]):
                    G = w["T"] @ S @ inv(r["T"])
                    m = []
                    for y, q in enumerate(C[i]):
                        ws = [(z, u) for z, u in enumerate(W) if u["o"] == q["o"]]
                        if not ws:
                            continue
                        e, _ = dist(q["o"], G @ q["T"], np.array([u["T"] for _, u in ws]))
                        b = int(e.argmin())
                        if e[b] < a.tol:
                            m.append((y, ws[b][0], float(e[b])))
                    sc = sum(1 - e / a.tol / 2 for _, _, e in m)
                    if sc > best[0]:
                        best = (sc, G, m)
        return best

    def refine(i, G, m):
        P, Q, w = [], [], []
        for y, z, _ in m:
            q, u = C[i][y], W[z]
            _, k = dist(q["o"], G @ q["T"], u["T"][None])
            P.append((CO[q["o"]] @ q["T"].T)[:, :3])
            Q.append((SC[q["o"]][k[0]] @ u["T"].T)[:, :3])
            w += [1.0] * 8
        return kabsch(np.concatenate(P), np.concatenate(Q), np.array(w))

    cache = {}
    pos = {i: z for z, i in enumerate(sorted(I))}

    # only images at most win places away from an image of the world are tried (matters for ITODD and LM-O only)
    def near():
        c = sorted(pos[i] for i in cam)
        return [
            i
            for i in todo
            if min(
                abs(pos[i] - x)
                for x in (c[max(0, np.searchsorted(c, pos[i]) - 1)], c[min(len(c) - 1, np.searchsorted(c, pos[i]))])
            )
            <= a.win
        ]

    while todo:
        nr = near()
        for i in nr:
            if i not in cache:
                cache[i] = loc(i)
        good = [i for i in nr if ok(i, cache[i][2])]
        if not good:
            cache = {i: loc(i) for i in nr}
            good = [i for i in nr if ok(i, cache[i][2])]
            if not good:
                if second:
                    break
                second = True
                C.update({i: loose[i] for i in todo})
                cache = {}
                W[:] = [u for u in W if u["n"] >= 2] or W
                # images with few sure objects: also use weaker poses, but only against objects seen from several
                # cameras
                continue
        i = max(good, key=lambda i: cache[i][0])
        sc, G, m = cache[i]
        G = refine(i, G, m)
        cam[i] = G
        ninl[i] = len(m)
        todo.discard(i)
        hit = {y for y, _, _ in m}
        for y, z, _ in m:
            W[z]["n"] += 1
        new = [dict(o=q["o"], T=G @ q["T"], n=1) for y, q in enumerate(C[i]) if y not in hit]
        if new:
            W.extend(new)
            cache = {k: v for k, v in cache.items() if len(v[2] or []) >= mini}
    # alternate: objects from cameras, cameras from objects
    for _ in range(3):
        for u in W:
            P, w = [], []
            A = u["T"]
            for i, G in cam.items():
                c = [q for q in C[i] if q["o"] == u["o"]]
                if not c:
                    continue
                B = np.array([G @ q["T"] for q in c])
                e, k = dist(u["o"], A, B)
                b = int(e.argmin())
                if e[b] < a.tol:
                    P.append((SC[u["o"]][k[b]] @ B[b].T)[:, :3])
                    w.append(1.0)
            if P:
                u["n"] = len(P)
                u["T"] = kabsch(CO[u["o"]][:, :3], np.average(P, 0, w), np.ones(8))
        W = [u for u in W if u["n"] >= 2] or W
        for i in list(cam):
            m = []
            for y, q in enumerate(C[i]):
                ws = [(z, u) for z, u in enumerate(W) if u["o"] == q["o"]]
                if ws:
                    e, _ = dist(q["o"], cam[i] @ q["T"], np.array([u["T"] for _, u in ws]))
                    b = int(e.argmin())
                    if e[b] < a.tol:
                        m.append((y, ws[b][0], float(e[b])))
            if len(m) >= mini:
                cam[i] = refine(i, cam[i], m)
    return cam, ninl


def fuse(I, cam, DEP):
    # all hypotheses in the world
    H = collections.defaultdict(list)
    for i, G in cam.items():
        for r in I[i]:
            H[r["o"]].append((r["v"], i, G @ r["T"], r))
    IC = {i: inv(G) for i, G in cam.items()}
    out = []
    for o, L in H.items():
        L.sort(key=lambda x: -x[0])
        T = np.array([x[2] for x in L])
        left = np.ones(len(L), bool)
        for x in range(len(L)):
            if not left[x] or L[x][0] < 0.05:
                continue
            c = np.nonzero(left & (np.linalg.norm(T[:, :3, 3] - T[x, :3, 3], axis=1) < 0.5 * DIA[o]))[0]
            e, k = dist(o, T[x], T[c])
            ok = e < a.cl
            J = c[ok]
            KK = k[ok]
            left[J] = False
            v = np.array([L[j][0] for j in J])
            P = np.array([(SC[o][q] @ T[j].T)[:, :3] for j, q in zip(J, KK)])
            A = kabsch(CO[o][:, :3], np.average(P, 0, v**2), np.ones(8))
            q = collections.defaultdict(float)
            own = {}
            for j, z in zip(J, KK):
                if L[j][0] > q[L[j][1]]:
                    q[L[j][1]] = L[j][0]
                    # the best own pose of the image, in the symmetry frame of the world pose
                    own[L[j][1]] = L[j][3]["T"] @ SY[o][z]
            vis, con = {}, {}
            for i, Gi in IC.items():
                M = Gi @ A
                p = PTS[o][0] @ M[:3, :3].T + M[:3, 3]
                nn = PTS[o][1] @ M[:3, :3].T
                fr = (nn * p).sum(1) < 0
                d, K = DEP[i]
                u = p @ K.T
                z = np.maximum(u[:, 2], 1)
                uu = np.round(u[:, 0] / z).astype(int)
                vv = np.round(u[:, 1] / z).astype(int)
                ins = (uu >= 0) & (vv >= 0) & (uu < d.shape[1]) & (vv < d.shape[0]) & (u[:, 2] > 50)
                ob = np.zeros(len(p))
                ob[ins] = d[vv[ins], uu[ins]]
                tl = max(10.0, 0.1 * DIA[o])
                hid = (ob > 0) & (ob < p[:, 2] - tl)
                g = fr & ins & ~hid
                vis[i] = g.sum() / max(fr.sum(), 1)
                kn = g & (ob > 0)
                con[i] = (np.abs(ob - p[:, 2]) < tl)[kn].mean() if kn.sum() > 5 else 0.5
            loc = {}
            # change test (ours): is the surface that image i sees here still there in image j, or does j look through
            # it?
            for i in [i for i in q if q[i] > 0.2 and i in cam]:
                d, K = DEP[i]
                M = IC[i] @ A
                p = PTS[o][0] @ M[:3, :3].T + M[:3, 3]
                nn = PTS[o][1] @ M[:3, :3].T
                u = p @ K.T
                z = np.maximum(u[:, 2], 1)
                uu = np.round(u[:, 0] / z).astype(int)
                vv = np.round(u[:, 1] / z).astype(int)
                g = (
                    ((nn * p).sum(1) < 0)
                    & (uu >= 0)
                    & (vv >= 0)
                    & (uu < d.shape[1])
                    & (vv < d.shape[0])
                    & (u[:, 2] > 50)
                )
                tl = max(10.0, 0.1 * DIA[o])
                ob = np.zeros(len(p))
                ob[g] = d[vv[g], uu[g]]
                g &= (ob > 0) & (np.abs(ob - p[:, 2]) < tl)
                if g.sum() < 10:
                    continue
                X = (
                    np.stack([(uu[g] - K[0, 2]) / K[0, 0] * ob[g], (vv[g] - K[1, 2]) / K[1, 1] * ob[g], ob[g]], 1)
                    @ cam[i][:3, :3].T
                    + cam[i][:3, 3]
                )
                same = {}
                for j, Gj in IC.items():
                    dj, Kj = DEP[j]
                    y = X @ Gj[:3, :3].T + Gj[:3, 3]
                    h = y @ Kj.T
                    zj = np.maximum(h[:, 2], 1)
                    a1 = np.round(h[:, 0] / zj).astype(int)
                    b1 = np.round(h[:, 1] / zj).astype(int)
                    k_ = (a1 >= 0) & (b1 >= 0) & (a1 < dj.shape[1]) & (b1 < dj.shape[0]) & (h[:, 2] > 50)
                    oj = np.zeros(len(y))
                    oj[k_] = dj[b1[k_], a1[k_]]
                    through = (oj > y[:, 2] + 2 * tl).sum()
                    there = ((oj > 0) & (np.abs(oj - y[:, 2]) < 2 * tl)).sum()
                    same[j] = through + there < 5 or through < a.thr * (through + there)
                same[i] = True
                wl = {j: vis[j] if vis[j] > 0.1 and same[j] else 0.0 for j in cam}
                wl[i] = max(wl[i], 0.1)
                s_ = sum(wl.values())
                loc[i] = (
                    sum(wl[j] * q.get(j, 0.0) for j in cam) / s_,
                    sum(wl[j] * con[j] for j in cam) / s_,
                    sum(same.values()) / len(same),
                )
            w = {i: vis[i] if vis[i] > 0.1 else 0.0 for i in cam}
            W_ = sum(w.values())
            S = sum(w[i] * q.get(i, 0.0) for i in cam) / max(W_, 1e-6)
            Cn = sum(w[i] * con[i] for i in cam) / max(W_, 1e-6)
            out.append(
                dict(
                    o=o,
                    A=A,
                    S=S,
                    C=Cn,
                    loc=loc,
                    con=con,
                    own=own,
                    n=len(q),
                    nv=sum(x > 0.3 for x in vis.values()),
                    top=float(v.max()),
                    vis=vis,
                    q=dict(q),
                )
            )
    return out


def still(cam, out):
    """images whose depth map shows the strong objects of the world where they should be"""
    keep = {}
    for i in cam:
        L = [x["con"][i] > 0.5 for x in out if x["S"] > 0.5 and x["vis"][i] > 0.3]
        keep[i] = len(L) < 2 or np.mean(L) >= 0.7
    return {i: G for i, G in cam.items() if keep[i]}


def scene(s):
    t0 = time.time()
    I = IM[s]
    CAMS = json.load(open(f"{td}/{s:06d}/scene_camera.json"))
    GTC = None
    if "cam_R_w2c" in CAMS[str(next(iter(I)))]:
        # only to report the error of our cameras
        GTC = {i: inv(pose(CAMS[str(i)]["cam_R_w2c"], CAMS[str(i)]["cam_t_w2c"])) for i in I}
    DEP = {}
    for i in I:
        f = f"{td}/{s:06d}/depth/{i:06d}"
        d = (
            cv2.imread(f + (".png" if os.path.exists(f + ".png") else ".tif"), -1).astype(np.float32)
            * CAMS[str(i)]["depth_scale"]
        )
        DEP[i] = (d, np.array(CAMS[str(i)]["cam_K"]).reshape(3, 3))
    rest = dict(I)
    res = []
    while len(rest) >= a.minw and len(res) < 1000:
        best = ({}, {}, [])
        for strict, mini in ((True, 3), (False, 3), (False, 2)):
            cam, nin = register(rest, strict, mini)
            if len(cam) < a.minw:
                continue
            out = fuse(rest, cam, DEP)
            n = len(cam)
            cam = still(cam, out)
            if len(cam) < a.minw:
                continue
            if len(cam) < n:
                out = fuse(rest, cam, DEP)
            if len(cam) > len(best[0]):
                best = (cam, nin, out)
            if len(cam) >= 0.5 * len(rest):
                break
        cam, nin, out = best
        if not cam:
            break
        err = None
        if GTC:
            r0 = next(iter(cam))
            F = GTC[r0] @ inv(cam[r0])
            err = float(np.median([np.linalg.norm((F @ cam[i])[:3, 3] - GTC[i][:3, 3]) for i in cam]))
        res.append((s, cam, nin, err, out, time.time() - t0))
        rest = {i: L for i, L in rest.items() if i not in cam}
    return res


if __name__ == "__main__":
    import pickle

    ss = [int(x) for x in a.scenes.split(",")] if a.scenes else sorted(IM)
    Rz = [w for R in Parallel(n_jobs=8)(delayed(scene)(s) for s in ss) for w in R]
    for s, cam, nin, err, out, dt in Rz:
        k = sorted(cam)
        print(
            f"scene {s}: {len(cam)}/{len(IM[s])} images ({k[0]}..{k[-1]}), median agreeing objects {np.median(list(nin.values())):.0f}, camera error {'-' if err is None else '%.1f mm' % err}, {sum(x['S'] > .5 for x in out)} strong objects, {dt:.0f} s",
            flush=True,
        )
    pickle.dump(Rz, open(a.out + ".pkl", "wb"))
    print("MV_DONE", a.ds, "images in worlds", sum(len(r[1]) for r in Rz), "/", sum(len(v) for v in IM.values()))
