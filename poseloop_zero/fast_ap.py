"""Fast local BOP24 AP (MSSD + MSPD) for scoring studies: pose errors of all raw rows are computed once and cached; a
scoring variant is then evaluated in about a second.
Same rules as the BOP toolkit (rows of objects that do not occur in the image are not evaluated, as in
  eval_calc_errors.py; per object AP over 10 thresholds, 101-point interpolation, GT below 10 % visibility ignored,
  best 100 rows per image); model points are subsampled.
usage as a module: D = load("tless", "mb", "test_targets_sub10.json"); ap(D, score, keep)"""

from paths import BOP_DIR, WORK_DIR
import collections
import glob
import json
import os
import sys
import numpy as np
import trimesh
from joblib import Parallel, delayed


def syms(x):
    S = [np.eye(4)] + [np.array(s, float).reshape(4, 4) for s in x.get("symmetries_discrete", [])]
    for c in x.get("symmetries_continuous", []):
        ax = np.array(c["axis"], float)
        of = np.array(c["offset"], float)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        T = []
        for q in range(60):
            w = q * np.pi / 30
            M = np.eye(4)
            M[:3, :3] = np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
            M[:3, 3] = of - M[:3, :3] @ of
            T.append(M)
        S = [s @ t for s in S for t in T]
    return np.array(S)


def _err(L, P, SY, dia, K, gts):
    """L rows (R, t) of one image and object -> list per row of (gt index, mssd / d, mspd px)"""
    Q = []
    for g, Rg, tg in gts:
        Y = (np.einsum("kij,nj->kni", SY[:, :3, :3], P) + SY[:, None, :3, 3]) @ Rg.T + tg
        q = Y @ K.T
        Q.append((g, tg, Y, q[..., :2] / q[..., 2:]))
    out = []
    for R, t in L:
        X = P @ R.T + t
        x = X @ K.T
        x = x[:, :2] / np.maximum(x[:, 2:], 1e-3)
        e = []
        for g, tg, Y, q in Q:
            if np.linalg.norm(t - tg) > 1.5 * dia:
                continue
            e.append(
                (
                    g,
                    float(np.linalg.norm(Y - X[None], axis=2).max(1).min() / dia),
                    float(np.linalg.norm(q - x[None], axis=2).max(1).min()),
                )
            )
        out.append(e)
    return out


def load(ds, name, targets="test_targets_bop19.json"):
    f = f"{WORK_DIR}/raw/{name}_{ds}_raw.jsonl"
    BOP = f"{BOP_DIR}/{ds}"
    td = [d for d in sorted(glob.glob(BOP + "/test*")) if os.path.isdir(d)][0]
    info = {int(k): v for k, v in json.load(open(BOP + "/models_eval/models_info.json")).items()}
    want = sorted({(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BOP}/{targets}"))})
    ws = set(want)
    R = [r for r in map(json.loads, open(f)) if (r["scene_id"], r["im_id"]) in ws]
    G, GT, KM = {}, {}, {}
    for s, i in want:
        if s not in G:
            G[s] = [json.load(open(f"{td}/{s:06d}/{x}.json")) for x in ("scene_gt", "scene_gt_info", "scene_camera")]
        GT[(s, i)] = [
            (q, g["obj_id"], np.array(g["cam_R_m2c"]).reshape(3, 3), np.array(g["cam_t_m2c"], float), x["visib_fract"])
            for q, (g, x) in enumerate(zip(G[s][0][str(i)], G[s][1][str(i)]))
        ]
        KM[(s, i)] = np.array(G[s][2][str(i)]["cam_K"]).reshape(3, 3)
    from PIL import Image

    s = want[0][0]
    W = Image.open(sorted(glob.glob(f"{td}/{s:06d}/rgb/*") + glob.glob(f"{td}/{s:06d}/gray/*"))[0]).size[0]
    c = f + "." + targets.split(".")[0] + ".err"
    if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(f):
        E = json.load(open(c))
    else:
        P, SY = {}, {}
        for o in {r["obj_id"] for r in R}:
            v = np.asarray(trimesh.load(f"{BOP}/models_eval/obj_{o:06d}.ply", process=False).vertices)
            P[o] = v[np.linspace(0, len(v) - 1, min(len(v), 400)).astype(int)]
            SY[o] = syms(info[o])
        J = collections.defaultdict(list)
        [J[(r["scene_id"], r["im_id"], r["obj_id"])].append(i) for i, r in enumerate(R)]
        ks = list(J)
        Z = Parallel(n_jobs=8, batch_size=16)(
            delayed(_err)(
                [(np.array(R[i]["R"]).reshape(3, 3), np.array(R[i]["t"])) for i in J[k]],
                P[k[2]],
                SY[k[2]],
                info[k[2]]["diameter"],
                KM[k[:2]],
                [(g[0], g[2], g[3]) for g in GT[k[:2]] if g[1] == k[2]],
            )
            for k in ks
        )
        E = [None] * len(R)
        for k, z in zip(ks, Z):
            for i, e in zip(J[k], z):
                E[i] = e
        json.dump(E, open(c, "w"))
    im = {k: q for q, k in enumerate(want)}
    pres = {(im[k], g[1]) for k in want for g in GT[k]}
    npos = collections.Counter()
    ign = {}
    for k in want:
        for g in GT[k]:
            if g[4] >= 0.1:
                npos[g[1]] += 1
            else:
                ign[(im[k], g[0])] = 1
    A = dict(
        ds=ds,
        R=R,
        E=E,
        im=np.array([im[(r["scene_id"], r["im_id"])] for r in R]),
        o=np.array([r["obj_id"] for r in R]),
        T=np.array([r["t"] for r in R]),
        s6=np.array([r["score_6d"] for r in R]),
        fused=np.array([r["fused"] for r in R]),
        l2d=np.log(np.maximum([r["s2d_cls"] for r in R], 1e-12)),
        lp=np.log(np.maximum([r["pscore"] for r in R], 1e-12)),
        ci=np.array([r["ci"] for r in R]),
        npos=npos,
        ign=ign,
        pres=pres,
        dia={o: v["diameter"] for o, v in info.items()},
        info=info,
        W=W,
        K=[KM[k] for k in want],
    )
    A["d"] = np.array([A["dia"][o] for o in A["o"]])
    q = np.empty(len(R))
    q[A["s6"].argsort(kind="stable")] = (np.arange(len(R)) + 1) / len(R)
    A["q6"] = q
    C = np.array(
        [
            [
                [
                    info[o]["min_x"] + x * info[o]["size_x"],
                    info[o]["min_y"] + y * info[o]["size_y"],
                    info[o]["min_z"] + z * info[o]["size_z"],
                ]
                for x in (0, 1)
                for y in (0, 1)
                for z in (0, 1)
            ]
            for o in A["o"]
        ]
    )
    Rm = np.array([r["R"] for r in R]).reshape(-1, 3, 3)
    X = np.einsum("nij,nkj->nki", Rm, C) + A["T"][:, None]
    X = np.einsum("nij,nkj->nki", np.array([A["K"][i] for i in A["im"]]), X)
    u = X[..., :2] / np.maximum(X[..., 2:], 1e-3)
    A["pb"] = np.concatenate([u.min(1), u.max(1)], 1)
    A["per"] = [np.nonzero(A["im"] == i)[0] for i in range(len(want))]
    return A


def ap(D, score, keep=None, per_obj=False):
    n = len(D["R"])
    keep = np.ones(n, bool) if keep is None else keep
    order = np.argsort(-score, kind="stable")
    cnt = collections.Counter()
    sel = collections.defaultdict(list)
    for i in order:
        if not keep[i]:
            continue
        if cnt[D["im"][i]] >= 100:
            continue
        cnt[D["im"][i]] += 1
        if (D["im"][i], D["o"][i]) in D["pres"]:
            sel[D["o"][i]].append(i)
    out = {}
    for o, np_ in D["npos"].items():
        v = []
        for col, ths in ((1, np.arange(0.05, 0.51, 0.05)), (2, np.arange(5, 51, 5) * D["W"] / 640)):
            for th in ths:
                used = set()
                tp = []
                for i in sel.get(o, []):
                    c = sorted((e[col], e[0]) for e in D["E"][i] if e[col] < th and (D["im"][i], e[0]) not in used)
                    if not c:
                        tp.append(0)
                        continue
                    real = [x for x in c if (D["im"][i], x[1]) not in D["ign"]]
                    if real:
                        used.add((D["im"][i], real[0][1]))
                        tp.append(1)
                if not tp:
                    v.append(0.0)
                    continue
                tp = np.array(tp)
                c = tp.cumsum()
                rc = c / np_
                pr = np.maximum.accumulate((c / np.arange(1, len(tp) + 1))[::-1])[::-1]
                ix = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
                v.append(np.where(ix < len(pr), pr[np.minimum(ix, len(pr) - 1)], 0).mean())
        out[o] = float(np.mean(v))
    return out if per_obj else float(np.mean(list(out.values())))


def rivals(D, place=0.5, pj=0.3):
    """per image: matrices of rows that claim the same place or the same proposal with another object"""
    out = []
    for L in D["per"]:
        if not len(L):
            out.append(np.zeros((0, 0), bool))
            continue
        d = D["d"][L]
        T = D["T"][L]
        o = D["o"][L]
        c = D["ci"][L]
        near = np.linalg.norm(T[:, None] - T[None], axis=2) < place * np.minimum(d[:, None], d[None])
        if pj > 0:
            b = D["pb"][L]
            it = np.clip(
                np.minimum(b[:, None, 2:], b[None, :, 2:]) - np.maximum(b[:, None, :2], b[None, :, :2]), 0, None
            ).prod(2)
            ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            near &= it / np.maximum(ar[:, None] + ar[None] - it, 1e-6) > pj
        out.append((near | (c[:, None] == c[None])) & (o[:, None] != o[None]))
    return out


def posterior(D, dec, RV, tau=0.02):
    p = np.ones(len(dec))
    for L, M in zip(D["per"], RV):
        z = dec[L]
        o = D["o"][L]
        for i in range(len(L)):
            j = np.nonzero(M[i])[0]
            if len(j):
                b = {}
                [b.__setitem__(o[q], max(b.get(o[q], -99), z[q])) for q in j]
                p[L[i]] = 1 / (1 + sum(np.exp(np.clip((v - z[i]) / tau, -50, 50)) for v in b.values()))
    return p


def merge(D, rank, nms=0.1):
    """3D consensus: strongest pose per object and place stays, 2D support of the cluster is shared"""
    keep = np.zeros(len(rank), bool)
    f = D["fused"].copy()
    for L in D["per"]:
        K = collections.defaultdict(list)
        for i in L[np.argsort(-rank[L], kind="stable")]:
            m = next((k for k in K[D["o"][i]] if np.linalg.norm(D["T"][k] - D["T"][i]) < nms * D["d"][i]), None)
            if m is None:
                K[D["o"][i]].append(i)
                keep[i] = True
            else:
                f[m] = max(f[m], f[i])
    return keep, f


if __name__ == "__main__":
    for ds, nm, tg in (("tless", "mb", "test_targets_sub10.json"), ("lmo", "mb", "test_targets_bop19.json")):
        D = load(ds, nm, tg)
        k, f = merge(D, D["q6"])
        base = f * D["q6"]
        g = RVs = None
        PR = np.zeros(len(base), bool)
        RP = rivals(D, 0, 0)
        p0 = posterior(D, D["s6"], RP, 1e-4)
        RV = rivals(D)
        p1 = posterior(D, D["s6"], RV)
        print(
            ds,
            "rows",
            len(base),
            "no competition %.4f | per proposal x.1 %.4f | place posterior %.4f"
            % (ap(D, base, k), ap(D, base * np.where(p0 > 0.4, 1, 0.1), k), ap(D, base * np.maximum(p1, 1e-6), k)),
            flush=True,
        )
