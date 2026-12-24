"""Track 1 selection as one assignment per image: the task lists the objects (and counts) of an image; every place
holds one physical object, every object is used at most count times, total evidence is maximal (0/1 programme).
Free slots are filled with the best remaining poses. usage: assign_listed.py ds raw out.csv [--conf .4 --nms .1 --a .2
  --obj s6|q6|logit --s0 .7 --st .08] [--tfiles raw,...]  | --sweep [targets]  (dev sets: proxy AR over MSSD
  thresholds)"""

from paths import BOP_DIR
import argparse
import collections
import json
import os
import itertools
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix


def load_rows(ds, raw):
    T = json.load(open(f"{BOP_DIR}/{ds}/test_targets_bop19.json"))
    cnt = collections.defaultdict(dict)
    [cnt[(t["scene_id"], t["im_id"])].__setitem__(t["obj_id"], t["inst_count"]) for t in T]
    info = json.load(open(f"{BOP_DIR}/{ds}/models/models_info.json"))
    dia = {int(k): v["diameter"] for k, v in info.items()}
    R = [json.loads(l) for l in open(raw)]
    s = np.array([r["score_6d"] for r in R])
    q = np.empty(len(R))
    q[s.argsort(kind="stable")] = (np.arange(len(R)) + 1) / len(R)
    by = collections.defaultdict(list)
    for x, (r, z) in enumerate(zip(R, q)):
        k = (r["scene_id"], r["im_id"])
        r["q6"] = float(z)
        r["x"] = x
        r["tt"] = np.array(r["t"])
        if r["obj_id"] in cnt.get(k, {}):
            by[k].append(r)
    return R, by, cnt, dia


def value(r, p):
    f = max(r["fused"], 1e-3)
    # ml = logit of the RGB judge (rgb_judge_score.py)
    s = r["score_6d"] + p.get("wl", 0) * min(max(r.get("ml", 0), -6), 3)
    if p["obj"] == "q6":
        return r["q6"] * f ** p["a"]
    if p["obj"] == "logit" and p.get("mu", 0) > 0:
        # contrastive render test between near-tie rivals
        return (1 / (1 + np.exp(-(s - p["s0"]) / p["st"])) + p["mu"] * r.get("e", 0)) * f ** p["a"]
    if p["obj"] == "logit":
        return 1 / (1 + np.exp(-(s - p["s0"]) / p["st"])) * f ** p["a"]
    return max(s, 0) * f ** p["a"]


def vols(ds, by, ks):
    """shared-volume IoU of all pose pairs of an image; r["p"] = row in the matrix"""
    from joblib import Parallel, delayed
    from solid import Solid

    S = Solid(ds)
    [S.model(o) for o in sorted({r["obj_id"] for k in ks for r in by[k]})]
    for k in ks:
        for i, r in enumerate(by[k]):
            r["p"] = i
    return dict(
        zip(
            ks,
            Parallel(n_jobs=8)(
                delayed(
                    lambda L: S.matrix(
                        [r["obj_id"] for r in L],
                        np.array([r["R"] for r in L]).reshape(-1, 3, 3),
                        np.array([r["tt"] for r in L]),
                    )[0]
                )(by[k])
                for k in ks
            ),
        )
    )


def solve(L, cnt, dia, p, I=None):
    L = sorted(L, key=lambda r: -r["q6"])
    # 3D consensus per object, strongest pose of a cluster stays
    K = []
    for r in L:
        m = next(
            (
                k
                for k in K
                if k["obj_id"] == r["obj_id"] and np.linalg.norm(k["tt"] - r["tt"]) < p["nms"] * dia[r["obj_id"]]
            ),
            None,
        )
        if m is None:
            K.append(dict(r))
        else:
            m["fused"] = max(m["fused"], r["fused"])
    v = np.array([value(r, p) for r in K])
    n = len(K)
    # explaining away: a pose that shares volume with a better pose of another listed object is unlikely, even if its
    # own score is high
    if p.get("tau", 0) > 0 and I is not None and n:
        z = np.array(
            [r["score_6d"] + 0.2 * r.get("e", 0) + p.get("dl", 0) * min(max(r.get("ml", 0), -6), 3) for r in K]
        )
        ix = [r["p"] for r in K]
        M = I[np.ix_(ix, ix)] > p["vol"]
        o_ = np.array([r["obj_id"] for r in K])
        M &= o_[:, None] != o_[None]
        pr = np.ones(n)
        acc = []
        for i in np.argsort(-z, kind="stable"):
            c = [j for j in (acc if not p.get("soft") else range(n)) if M[i, j]]
            if c:
                pr[i] = 1 / (1 + np.exp(np.clip((max(z[j] for j in c) - z[i]) / p["tau"], -50, 50)))
            if not p.get("soft") and not c:
                acc.append(i)
        v = v * pr ** p.get("gam", 1)
    rows = [([i for i in range(n) if K[i]["obj_id"] == o], c) for o, c in cnt.items()]
    if p.get("vol", 0) > 0:
        for i, j in itertools.combinations(range(n), 2):
            a, b = K[i], K[j]
            if I[a["p"], b["p"]] > p["vol"] or (p.get("same", 0) and a["ci"] == b["ci"]):
                rows.append(([i, j], 1))
    elif p["conf"] > 0:
        for i, j in itertools.combinations(range(n), 2):
            a, b = K[i], K[j]
            same = a["obj_id"] == b["obj_id"]
            d = min(dia[a["obj_id"]], dia[b["obj_id"]])
            if np.linalg.norm(a["tt"] - b["tt"]) < p["conf"] * d:
                rows.append(([i, j], 1))
    rows = [(J, c) for J, c in rows if J]
    A = lil_matrix((len(rows), n))
    for q, (J, c) in enumerate(rows):
        A[q, J] = 1
    res = milp(
        -v,
        constraints=LinearConstraint(A.tocsr(), -np.inf, [c for _, c in rows]),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        options={"time_limit": 5},
    )
    on = set(np.nonzero(res.x > 0.5)[0]) if res.x is not None else set()
    out = [(K[i], v[i] + 1) for i in on]
    left = {o: c - sum(K[i]["obj_id"] == o for i in on) for o, c in cnt.items()}
    for i in np.argsort(-v):
        if i not in on and left.get(K[i]["obj_id"], 0) > 0:
            out.append((K[i], v[i]))
            left[K[i]["obj_id"]] -= 1
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    [ap.add_argument(x) for x in ("ds", "raw", "out")]
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--targets", default="")
    ap.add_argument("--tfiles", default="")
    ap.add_argument("--ct", default="")
    ap.add_argument("--m6", default="", help="file of rgb_judge_score.py for these rows")
    for k, d in (
        ("wl", 0),
        ("dl", 0),
        ("tau", 0),
        ("gam", 1),
        ("soft", 0),
        ("mu", 0),
        ("vol", 0),
        ("same", 0),
        ("conf", 0.4),
        ("nms", 0.1),
        ("a", 0.2),
        ("s0", 0.7),
        ("st", 0.08),
    ):
        ap.add_argument("--" + k, type=float, default=d)
    ap.add_argument("--obj", default="s6")
    a = ap.parse_args()
    R, by, cnt, dia = load_rows(a.ds, a.raw)
    from decide import evidence

    CTM = evidence(R, a.ct, 0) if a.ct else {}
    if a.m6:
        F = {}
        for y in map(json.loads, open(a.m6)):
            if "x" in y:
                F[y["x"]] = y["l"]
            else:
                k = tuple(y["k"])
                CTM[k] = CTM.get(k, 0) + y["time"]
        for r in R:
            r["ml"] = F.get(r["x"], -6.0)
        for L in by.values():
            for r in L:
                r["ml"] = F.get(r["x"], -6.0)
    if not a.sweep:
        IT = collections.defaultdict(dict)
        TS = {}
        for j, f in enumerate([a.raw] + [x for x in a.tfiles.split(",") if x]):
            for r in map(json.loads, open(f)):
                k = (r["scene_id"], r["im_id"])
                IT[k][j] = max(IT[k].get(j, 0), r["time"])
                TS[k] = max(TS.get(k, 0), sum(r["time_src"].values()))
        MV = vols(a.ds, by, sorted(by)) if a.vol > 0 else {}
        with open(a.out, "w") as fo:
            fo.write("scene_id,im_id,obj_id,score,R,t,time\n")
            n = 0
            for k in sorted(by):
                for r, v in sorted(solve(by[k], cnt[k], dia, vars(a), MV.get(k)), key=lambda x: -x[1]):
                    n += 1
                    fo.write(
                        f"{k[0]},{k[1]},{r['obj_id']},{v:.6f},{' '.join('%.8f' % x for x in r['R'])},{' '.join('%.4f' % x for x in r['t'])},{sum(IT[k].values()) + TS[k] + CTM.get(k, 0):.4f}\n"
                    )
        print(
            a.ds, "loc rows", n, "targets", sum(sum(c.values()) for c in cnt.values()), "images", len(by), "/", len(cnt)
        )
    else:
        import glob
        import trimesh

        BOP = f"{BOP_DIR}/{a.ds}"
        td = [d for d in sorted(glob.glob(BOP + "/test*")) if os.path.isdir(d)][0]
        info = json.load(open(BOP + "/models_eval/models_info.json"))
        want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BOP}/{a.targets or 'test_targets_bop19.json'}"))}
        pts, SY, G, GI = {}, {}, {}, {}

        def syms(o):
            x = info[str(o)]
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

        def errs(k, r):
            s, i = k
            o = r["obj_id"]
            if s not in G:
                G[s] = json.load(open(f"{td}/{s:06d}/scene_gt.json"))
                GI[s] = json.load(open(f"{td}/{s:06d}/scene_gt_info.json"))
            if o not in pts:
                v = np.asarray(trimesh.load(f"{BOP}/models_eval/obj_{o:06d}.ply", process=False).vertices)
                pts[o] = v[np.linspace(0, len(v) - 1, 300).astype(int)]
                SY[o] = syms(o)
            E = {}
            X = pts[o] @ np.array(r["R"]).reshape(3, 3).T + r["tt"]
            for q, g in enumerate(G[s][str(i)]):
                tg = np.array(g["cam_t_m2c"], float)
                if g["obj_id"] == o and np.linalg.norm(tg - r["tt"]) < dia[o]:
                    Y = np.einsum("kij,nj->kni", SY[o][:, :3, :3], pts[o]) + SY[o][:, None, :3, 3]
                    Y = Y @ np.array(g["cam_R_m2c"]).reshape(3, 3).T + tg
                    E[q] = np.linalg.norm(Y - X[None], axis=2).max(1).min() / dia[o]
            return E

        ER = {}
        ks = sorted(k for k in by if k in want)
        [ER.__setitem__(r["x"], errs(k, r)) for k in ks for r in by[k]]
        N = sum(sum(cnt[k].values()) for k in want)
        TH = np.arange(0.05, 0.51, 0.05)
        MV = vols(a.ds, by, ks)

        def proxy(p):
            hit = np.zeros(len(TH))
            for k in ks:
                S = sorted(solve(by[k], cnt[k], dia, p, MV[k]), key=lambda x: -x[1])
                for z, th in enumerate(TH):
                    used = set()
                    for r, _ in S:
                        c = [(e, q) for q, e in ER[r["x"]].items() if e < th and q not in used]
                        if c:
                            used.add(min(c)[1])
                            hit[z] += 1
            return hit / N

        up = (
            np.array([sum(len({q for r in by[k] for q, e in ER[r["x"]].items() if e < th}) for k in ks) for th in TH])
            / N
        )
        print(a.ds, "targets", N, "upper bound %.4f" % up.mean())
        V = [
            dict(obj=o, a=x, conf=c, nms=0.1, s0=s0, st=st)
            for o, x, c, s0, st in [("q6", 1, 0, 0, 1), ("q6", 0.2, 0, 0, 1), ("s6", 0.2, 0, 0, 1)]
            + [
                (o, x, c, s0, st)
                for o, s0, st in (("q6", 0, 1), ("s6", 0, 1), ("logit", 0.7, 0.08), ("logit", 0.8, 0.1))
                for x in (0, 0.2, 0.5)
                for c in (0.25, 0.4, 0.55)
            ]
        ]
        if a.vol > 0:
            V = [
                dict(obj="logit", s0=s0, st=st, a=0.2, nms=0.1, conf=c, vol=v, same=q)
                for s0, st in ((0.8, 0.1), (0.7, 0.08))
                for c, v, q in (
                    (0.4, 0, 0),
                    (0.25, 0, 0),
                    (0, 0.02, 0),
                    (0, 0.05, 0),
                    (0, 0.1, 0),
                    (0, 0.2, 0),
                    (0, 0.05, 1),
                    (0, 0.1, 1),
                    (0, 0.2, 1),
                )
            ]
        if a.ct:
            V = [dict(obj="logit", s0=0.8, st=0.1, a=0.2, nms=0.1, conf=0, vol=0.1, mu=0.5)] + [
                dict(obj="logit", s0=s0, st=st, a=0.2, nms=0.1, conf=0, vol=0.1, mu=0.5, tau=t, soft=q, gam=g)
                for s0, st in ((0.8, 0.1), (0.9, 0.1))
                for t, q, g in (
                    (0.03, 0, 1),
                    (0.05, 0, 1),
                    (0.1, 0, 1),
                    (0.2, 0, 1),
                    (0.03, 1, 1),
                    (0.05, 1, 1),
                    (0.1, 1, 1),
                    (0.2, 1, 1),
                    (0.05, 1, 0.5),
                    (0.1, 1, 2),
                )
            ]
        if a.m6:
            V = [
                dict(obj="logit", s0=s0, st=0.1, a=a_, nms=0.1, conf=0, vol=0.1, mu=0.5, tau=0.03, wl=wl, dl=dl)
                for s0, a_, wl, dl in [(0.8, 0.2, 0, 0)]
                + [(0.8, 0.2, w, u) for w in (0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3) for u in (0, 0.01, 0.02, 0.04)]
            ]
        for p in V:
            h = proxy(p)
            print(
                "  wl %.2f dl %.2f mu %.2f tau %.2f gam %.1f soft %d"
                % (p.get("wl", 0), p.get("dl", 0), p.get("mu", 0), p.get("tau", 0), p.get("gam", 1), p.get("soft", 0)),
                end="",
            )
            print(
                "  vol %.2f same %d" % (p.get("vol", 0), p.get("same", 0)),
                "%-5s s0 %.1f st %.2f a %.1f conf %.2f  AR_mssd %.4f  @.2 %.3f"
                % (p["obj"], p["s0"], p["st"], p["a"], p["conf"], h.mean(), h[3]),
            )
