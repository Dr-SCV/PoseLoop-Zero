"""Onboarding (ours): geometric twins of a CAD model = rigid motions that map its surface almost onto itself. Texture
may still tell them apart.
usage: find_twins.py ds [--thr .025]   -> cache/twins/<ds>.json  {obj: [[4x4 row-major mm], ...]} (identity not
  listed)"""

from paths import BOP_DIR, WORK_DIR
import argparse
import json
import os
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
from joblib import Parallel, delayed


def twins(path, dia, thr, maxn):
    m = trimesh.load(path, process=False, force="mesh")
    np.random.seed(0)
    P = trimesh.sample.sample_surface(m, 3000)[0]
    tr = cKDTree(P)
    c = (P.max(0) + P.min(0)) / 2
    Q = P[::6] - c
    U = Ro.random(4000, random_state=0)
    C = []
    A = np.concatenate(
        [
            U.as_matrix(),
            Ro.from_rotvec(
                [
                    np.radians(g) * np.array(x) / np.linalg.norm(x)
                    for g in range(15, 360, 15)
                    for x in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
                ]
            ).as_matrix(),
        ]
    )
    d = tr.query((Q @ A.transpose(0, 2, 1) + c).reshape(-1, 3), workers=1)[0].reshape(len(A), -1).mean(1) / dia
    for j in np.argsort(d)[:300]:
        if d[j] > 0.08:
            break
        R, t = A[j], c - A[j] @ c
        # ICP of the model onto itself
        for _ in range(12):
            X = P[::3] @ R.T + t
            q = P[tr.query(X, workers=1)[1]]
            a, b = X.mean(0), q.mean(0)
            u, _, v = np.linalg.svd((X - a).T @ (q - b))
            r = v.T @ np.diag([1, 1, np.linalg.det(v.T @ u.T)]) @ u.T
            R, t = r @ R, r @ (t - a) + b
        X = P[::2] @ R.T + t
        e = (tr.query(X, workers=1)[0].mean() + cKDTree(X).query(P[::2], workers=1)[0].mean()) / 2 / dia
        C.append((e, R, t))
    C.sort(key=lambda x: x[0])
    K = [(0, np.eye(3), np.zeros(3))]
    for e, R, t in C:
        if e > thr or len(K) > maxn:
            break
        if all(np.degrees(np.arccos(np.clip((np.trace(R.T @ k[1]) - 1) / 2, -1, 1))) > 28 for k in K):
            K.append((e, R, t))
    return [
        (
            round(float(e), 4),
            np.concatenate([np.concatenate([R, t[:, None]], 1), [[0, 0, 0, 1]]]).round(8).reshape(-1).tolist(),
        )
        for e, R, t in K[1:]
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--thr", type=float, default=0.025)
    ap.add_argument("--maxn", type=int, default=12)
    a = ap.parse_args()
    M = f"{BOP_DIR}/{a.ds}/models_eval"
    info = json.load(open(M + "/models_info.json"))
    O = sorted(map(int, info))
    R = Parallel(n_jobs=12)(delayed(twins)(f"{M}/obj_{o:06d}.ply", info[str(o)]["diameter"], a.thr, a.maxn) for o in O)
    os.makedirs(WORK_DIR + "/cache/twins", exist_ok=True)
    json.dump({o: r for o, r in zip(O, R)}, open(f"{WORK_DIR}/cache/twins/{a.ds}.json", "w"))
    for o, r in zip(O, R):
        x = info[str(o)]
        print(
            a.ds,
            o,
            "declared sym",
            len(x.get("symmetries_discrete", [])),
            len(x.get("symmetries_continuous", [])),
            "twins",
            len(r),
            [(e, round(np.degrees(np.arccos(np.clip((T[0] + T[5] + T[10] - 1) / 2, -1, 1))))) for e, T in r][:6],
        )
