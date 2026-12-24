"""PoseLoop-Zero, decision stage (no ground truth is read): refined hypotheses -> Track 2 csv.
0. contrastive render test (contrastive_test.py, --ct): rivals of nearly equal pose score are told apart by comparing
  the photo with both renders where the renders differ; s' = s + --lam x mean evidence
1. physical exclusion: hypotheses of different objects compete when their solids share volume (IoU > --iou) or when
  they come from the same proposal
2. explaining away: hypotheses are accepted in the order of their pose score; only accepted ones suppress others:
  factor 1 / (1 + exp((s_accepted - s) / --tau))
3. 3D consensus: poses of one object closer than --nms x diameter are merged; score = 2D percentile x pose score
  percentile x factor
usage: decide.py ds b_raw out.csv [--tfiles s_raw,...]"""

from paths import BOP_DIR
import argparse
import collections
import json
import numpy as np
from joblib import Parallel, delayed
from solid import Solid


def evidence(R, f, lam, gap=0.06, low=0.75):
    """contrast file -> r["z"] = pose score + lam x (sum of the evidence against near-tie rivals) / (rivals + 1);
    returns the time per image"""
    X = {r["x"]: r for r in R}
    e = collections.Counter()
    n = collections.Counter()
    tm = {}
    for q in map(json.loads, open(f)):
        if "time" in q:
            tm[tuple(q["k"])] = tm.get(tuple(q["k"]), 0) + q["time"]
            continue
        a, b = X.get(q["i"]), X.get(q["j"])
        if (
            a is None
            or b is None
            or abs(a["score_6d"] - b["score_6d"]) >= gap
            or min(a["score_6d"], b["score_6d"]) < low
        ):
            continue
        v = q["c"] + q["h"]
        e[q["i"]] += v
        e[q["j"]] -= v
        n[q["i"]] += 1
        n[q["j"]] += 1
    for r in R:
        r["e"] = e[r["x"]] / (n[r["x"]] + 1)
        r["z"] = r["score_6d"] + lam * r["e"]
    return tm


def decide(L, M, dia, tau, nms):
    """L rows of one image (with q6), M conflict matrix -> list of (score, row)"""
    z = np.array([r.get("z", r["score_6d"]) for r in L])
    p = np.ones(len(L))
    acc = []
    for i in np.argsort(-z, kind="stable"):
        c = [j for j in acc if M[i, j]]
        if c:
            p[i] = 1 / (1 + np.exp(np.clip((max(z[j] for j in c) - z[i]) / tau, 0, 50)))
        else:
            acc.append(i)
    K = collections.defaultdict(list)
    f = [r["fused"] for r in L]
    T = np.array([r["t"] for r in L])
    for i in sorted(range(len(L)), key=lambda i: -L[i]["q6"]):
        o = L[i]["obj_id"]
        m = next((k for k in K[o] if np.linalg.norm(T[k] - T[i]) < nms * dia[o]), None)
        if m is None:
            K[o].append(i)
        else:
            f[m] = max(f[m], f[i])
    return [(f[i] * L[i]["q6"] * max(p[i], 1e-6), L[i]) for k in K.values() for i in k]


def conflicts(S, L, th):
    o = np.array([r["obj_id"] for r in L])
    c = np.array([r["ci"] for r in L])
    I, _ = S.matrix(o.tolist(), np.array([r["R"] for r in L]).reshape(-1, 3, 3), np.array([r["t"] for r in L]))
    return ((I > th) | (c[:, None] == c[None])) & (o[:, None] != o[None])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    [ap.add_argument(x) for x in ("ds", "raw", "out")]
    ap.add_argument("--tfiles", default="")
    ap.add_argument("--iou", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.03)
    ap.add_argument("--nms", type=float, default=0.1)
    ap.add_argument("--ct", default="")
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument(
        "--m6",
        default="",
        help="file of rgb_judge_score.py: RGB evidence; score = mean of the percentiles of the RGB-D and the RGB score x factor (no 2D score)",
    )
    ap.add_argument("--wl", type=float, default=0.5)
    ap.add_argument(
        "--ws", type=float, default=0, help="> 0: score = percentile of WBPS + ws x RGB logit, x 2D factor ^ --pf"
    )
    ap.add_argument("--pf", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=0, help="weight of the RGB logit in the decision between rivals")
    a = ap.parse_args()
    dia = {int(k): v["diameter"] for k, v in json.load(open(f"{BOP_DIR}/{a.ds}/models_eval/models_info.json")).items()}
    want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BOP_DIR}/{a.ds}/test_targets_bop19.json"))}
    R = [dict(json.loads(l), x=x) for x, l in enumerate(open(a.raw))]
    R = [r for r in R if (r["scene_id"], r["im_id"]) in want]
    CTM = evidence(R, a.ct, a.lam) if a.ct else {}
    s = np.array([r["score_6d"] for r in R])
    q = np.empty(len(R))
    q[s.argsort(kind="stable")] = (np.arange(len(R)) + 1) / len(R)
    per = collections.defaultdict(list)
    IT = collections.defaultdict(dict)
    TS = {}
    MTM = {}
    if a.m6:
        F = {}
        for y in map(json.loads, open(a.m6)):
            if "time" in y:
                MTM[tuple(y["k"])] = MTM.get(tuple(y["k"]), 0) + y["time"]
            else:
                F[y["x"]] = y["l"]
        l = np.array([F.get(r["x"], -9.0) for r in R])
        ql = np.empty(len(R))
        ql[l.argsort(kind="stable")] = (np.arange(len(R)) + 1) / len(R)
        q = (1 - a.wl) * q + a.wl * ql
        print(a.ds, "rows without RGB score", sum(r["x"] not in F for r in R), "/", len(R))
        if a.ws > 0:
            z = s + a.ws * l
            q[z.argsort(kind="stable")] = (np.arange(len(R)) + 1) / len(R)
        for r in R:
            r["fused"] = r["fused"] ** a.pf if a.ws > 0 else 1.0
            r["z"] = r.get("z", r["score_6d"]) + a.wd * min(max(F.get(r["x"], -9.0), -6.0), 3.0)
    for r, z in zip(R, q):
        r["q6"] = float(z)
        per[(r["scene_id"], r["im_id"])].append(r)
    for j, f in enumerate([a.raw] + [x for x in a.tfiles.split(",") if x]):
        for r in map(json.loads, open(f)):
            k = (r["scene_id"], r["im_id"])
            IT[k][j] = max(IT[k].get(j, 0), r["time"])
            TS[k] = max(TS.get(k, 0), sum(r["time_src"].values()))
    S = Solid(a.ds)
    [S.model(o) for o in sorted({r["obj_id"] for r in R})]
    ks = sorted(per)
    C = Parallel(n_jobs=10)(delayed(conflicts)(S, per[k], a.iou) for k in ks)
    n = 0
    with open(a.out, "w") as fo:
        fo.write("scene_id,im_id,obj_id,score,R,t,time\n")
        for k, M in zip(ks, C):
            for v, r in sorted(decide(per[k], M, dia, a.tau, a.nms), key=lambda x: -x[0]):
                n += 1
                fo.write(
                    f"{k[0]},{k[1]},{r['obj_id']},{v:.8f},{' '.join('%.8f' % x for x in r['R'])},{' '.join('%.4f' % x for x in r['t'])},{sum(IT[k].values()) + TS[k] + CTM.get(k, 0) + MTM.get(k, 0):.4f}\n"
                )
    print(a.ds, "det rows", n, "images", len(ks), "/", len(want))
