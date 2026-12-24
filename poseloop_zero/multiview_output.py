"""Fused world objects -> rows of every image. usage: multiview_output.py ds det.csv fuse.pkl out.csv [--wc 1 --tail
.1] [--sweep targets]"""

from paths import BOP_DIR, WORK_DIR
import argparse
import collections
import csv
import json
import os
import pickle
import sys
import numpy as np
from solid import Solid

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "csv", "pkl", "out")]
ap.add_argument("--wc", type=float, default=0.5)
ap.add_argument("--tail", type=float, default=0.1)
ap.add_argument("--vmin", type=float, default=0.05)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--mix", type=float, default=0.3)
ap.add_argument("--own", type=float, default=0.0)
ap.add_argument("--gone", type=float, default=0.3)
ap.add_argument("--sweep", default="")
a = ap.parse_args()
inv = lambda T: np.block([[T[:3, :3].T, -T[:3, :3].T @ T[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]])
ROW = collections.defaultdict(list)
TIME = {}
for q in csv.DictReader(open(a.csv)):
    k = (int(q["scene_id"]), int(q["im_id"]))
    ROW[k].append(
        (
            int(q["obj_id"]),
            np.array(q["R"].split(), float).reshape(3, 3),
            np.array(q["t"].split(), float),
            float(q["score"]),
        )
    )
    TIME[k] = float(q["time"])
RZ = pickle.load(open(a.pkl, "rb"))
SO = Solid(a.ds)
DIA = {int(k): v["diameter"] for k, v in json.load(open(f"{BOP_DIR}/{a.ds}/models_eval/models_info.json")).items()}
VOL = {}


def volumes(w, out):
    if w not in VOL:
        ix = [z for z, x in enumerate(out) if max([x["S"] * x["C"]] + [l[0] * l[1] for l in x["loc"].values()]) > 0.02]
        O = [out[z]["o"] for z in ix]
        [SO.model(o) for o in set(O)]
        VOL[w] = (
            [out[z] for z in ix],
            (
                SO.matrix(O, np.array([out[z]["A"][:3, :3] for z in ix]), np.array([out[z]["A"][:3, 3] for z in ix]))[0]
                if ix
                else None
            ),
        )
    return VOL[w]


def make(wc=0.5, tail=0.1, tau=0.05, mix=0.3, vmin=0.05, gone=0.3, local=1, own=0.0):
    # images of no world keep their single-view rows
    res = {k: list(L) for k, L in ROW.items()}
    for w, (s, cam, nin, err, out, dt) in enumerate(RZ):
        X, M = volumes(w, out)
        for i in cam:
            G = inv(cam[i])
            rows = []
            pl = []
            sc = np.zeros(len(X))
            for z, x in enumerate(X):
                S, C = x["loc"][i][:2] if local and i in x["loc"] else (x["S"], x["C"])
                # the depth map of this image refutes the object here: moved
                sc[z] = S * C**wc * (1.0 if i in x["loc"] or x["con"][i] >= gone else 0.1)
            acc = []
            f = np.ones(len(X))
            # explaining away in the world, with what holds for this image
            for z in np.argsort(-sc):
                c = [b for b in acc if M[z, b] > 0.1]
                if c:
                    f[z] = 1 / (1 + np.exp(np.clip((max(sc[b] for b in c) - sc[z]) / tau, 0, 50)))
                else:
                    acc.append(z)
            for z, x in enumerate(X):
                if x["vis"][i] < vmin or sc[z] * f[z] < 0.002:
                    continue
                T = G @ x["A"]
                if own > 0 and x["q"].get(i, 0) > 0.3:
                    P = x["own"][i]
                    U, _, V = np.linalg.svd((1 - own) * T[:3, :3] + own * P[:3, :3])
                    t = (1 - own) * T[:3, 3] + own * P[:3, 3]
                    T = np.eye(4)
                    T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
                    T[:3, 3] = t
                rows.append((x["o"], T[:3, :3], T[:3, 3], sc[z] * f[z] * ((1 - mix) + mix * x["q"].get(i, 0))))
                pl.append((x["o"], T[:3, 3]))
            for o, R, t, v in ROW[(s, i)]:
                if any(o == p and np.linalg.norm(t - q) < 0.3 * DIA[o] for p, q in pl):
                    continue
                rows.append((o, R, t, v * tail))
            res[(s, i)] = rows
    return res


NI = collections.Counter(s for s, _ in ROW)
FT = collections.defaultdict(float)
for r in RZ:
    # fusion time of the scene, shared by its images
    FT[r[0]] = max(FT[r[0]], r[5] / NI[r[0]])


def write_csv(res, f):
    with open(f, "w") as fo:
        fo.write("scene_id,im_id,obj_id,score,R,t,time\n")
        for (s, i), L in sorted(res.items()):
            for o, R, t, v in sorted(L, key=lambda x: -x[3])[:100]:
                fo.write(
                    f"{s},{i},{o},{v:.8f},{' '.join('%.8f' % x for x in R.reshape(-1))},{' '.join('%.4f' % x for x in t)},{TIME[(s, i)] + FT[s]:.4f}\n"
                )


if a.sweep:
    from fast_ap import *

    def ev(res):
        nm = f"tmpm{os.getpid()}"
        f = f"{WORK_DIR}/raw/{nm}_{a.ds}_raw.jsonl"
        sc = []
        with open(f, "w") as fo:
            for (s, i), L in res.items():
                for o, R, t, v in L:
                    fo.write(
                        json.dumps(
                            dict(
                                scene_id=s,
                                im_id=i,
                                obj_id=o,
                                ci=0,
                                fused=1.0,
                                src={},
                                score_6d=v,
                                R=R.reshape(-1).tolist(),
                                t=t.tolist(),
                                s2d_cls=1.0,
                                pscore=1.0,
                            )
                        )
                        + "\n"
                    )
        D = load(a.ds, nm, a.sweep)
        [os.remove(q) for q in glob.glob(f + "*")]
        return ap(D, D["s6"], None, True)

    base = ev({k: v for k, v in ROW.items()})
    show = lambda n, z: print("%-40s AP %.4f" % (n, np.mean(list(z.values()))), flush=True)
    show("single view", base)
    print("images chained", sum(len(r[1]) for r in RZ), "/", len(ROW))
    for kw in [json.loads(x) for x in os.environ.get("KW", "{}").split(";")]:
        z = ev(make(**kw))
        show(str(kw), z)
    z = ev(make())
    print(" ".join("%d:%.2f>%.2f" % (o, base[o], z[o]) for o in sorted(z)))
else:
    write_csv(make(a.wc, a.tail, a.tau, a.mix, a.vmin, a.gone, 1, a.own), a.out)
    print("MVOUT_DONE", a.ds)
