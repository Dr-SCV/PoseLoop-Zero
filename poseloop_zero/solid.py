"""Physical exclusion (ours): two solid objects cannot fill the same space. Volume IoU of two posed CAD models from
filled voxel grids.
Solid(ds).matrix(objs, R, T) -> (n,n) IoU of all pairs of poses in one image"""

from paths import BOP_DIR, WORK_DIR
import json
import os
import numpy as np
import trimesh


class Solid:
    def __init__(s, ds, n=32, pts=400):
        s.ds, s.n, s.pts, s.M = ds, n, pts, {}
        s.cache = f"{WORK_DIR}/cache/solid"
        os.makedirs(s.cache, exist_ok=True)

    def model(s, o):
        if o in s.M:
            return s.M[o]
        real = os.path.basename(os.path.dirname(os.path.realpath(f"{BOP_DIR}/{s.ds}/models")))
        f = f"{s.cache}/{real}_{o:06d}_{s.n}.npz"
        if not os.path.exists(f):
            m = trimesh.load(f"{BOP_DIR}/{s.ds}/models_eval/obj_{o:06d}.ply", process=False, force="mesh")
            h = float(m.extents.max()) / s.n
            v = m.voxelized(h).fill(method="orthographic")
            g = v.matrix
            # voxels not visible from any of the six axis directions are inside
            org = np.asarray(v.transform)[:3, 3] - h / 2
            np.savez_compressed(f, g=g, org=org, h=h)
        z = np.load(f)
        g, org, h = z["g"], z["org"], float(z["h"])
        ix = np.argwhere(g)
        rng = np.random.default_rng(0)
        ix = ix[rng.permutation(len(ix))[: s.pts]]
        s.M[o] = (
            g,
            org,
            h,
            org + (ix + 0.5) * h,
            g.sum() * h**3,
            float(np.linalg.norm(np.array(g.shape) * h) / 2),
            org + np.array(g.shape) * h / 2,
        )
        return s.M[o]

    def matrix(s, objs, R, T):
        n = len(objs)
        A = np.zeros((n, n))
        mod = [s.model(o) for o in objs]
        c = np.array([R[i] @ mod[i][6] + T[i] for i in range(n)])
        r = np.array([m[5] for m in mod])
        near = np.linalg.norm(c[:, None] - c[None], axis=2) < (r[:, None] + r[None])
        W = [mod[i][3] @ R[i].T + T[i] for i in range(n)]
        for j in range(n):
            I = [i for i in np.nonzero(near[:, j])[0] if i != j]
            if not I:
                continue
            g, org, h = mod[j][:3]
            X = np.concatenate([W[i] for i in I])
            ix = np.floor(((X - T[j]) @ R[j] - org) / h).astype(int)
            ok = ((ix >= 0) & (ix < np.array(g.shape))).all(1)
            hit = np.zeros(len(X), bool)
            hit[ok] = g[tuple(ix[ok].T)]
            p = 0
            for i in I:
                k = len(W[i])
                A[i, j] = hit[p : p + k].mean() * mod[i][4]
                p += k  # shared volume, estimated with the points of i
        V = np.array([m[4] for m in mod])
        I_ = (A + A.T) / 2
        return I_ / np.maximum(V[:, None] + V[None] - I_, 1e-9), I_ / np.maximum(np.minimum(V[:, None], V[None]), 1e-9)


def for_rows(D, tag):
    """cached per-image matrices (IoU, share of the smaller solid) for a fastap data set"""
    f = f"{WORK_DIR}/cache/solid/rows_{tag}.npz"
    n = len(D["R"])
    if os.path.exists(f) and int(np.load(f)["n"]) == n:
        z = np.load(f)
        return [z[f"i{q}"] for q in range(len(D["per"]))], [z[f"s{q}"] for q in range(len(D["per"]))]
    from joblib import Parallel, delayed

    S = Solid(D["ds"])
    [S.model(o) for o in sorted(set(D["o"].tolist()))]
    R = np.array([r["R"] for r in D["R"]]).reshape(-1, 3, 3)
    Z = Parallel(n_jobs=10)(
        delayed(S.matrix)(D["o"][L].tolist(), R[L], D["T"][L]) if len(L) else delayed(lambda: (np.zeros((0, 0)),) * 2)()
        for L in D["per"]
    )
    np.savez_compressed(
        f,
        n=n,
        **{f"i{q}": z[0].astype(np.float32) for q, z in enumerate(Z)},
        **{f"s{q}": z[1].astype(np.float32) for q, z in enumerate(Z)},
    )
    return [z[0] for z in Z], [z[1] for z in Z]
