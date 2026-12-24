"""RGB decision between geometric twins (ours), step 1: every hypothesis of an object whose CAD model looks the same
after a turn (find_twins.py, CAD only) gets its twin poses as rows for rgb_judge_score.py. usage: twin_rows.py ds raw
out [--smin .7]
step 2 (--swap): twin_rows.py ds raw out --swap raw_m6 twin_raw twin_m6 out_m6 [--d .3]    a twin replaces the pose
  when the RGB judge prefers it by more than --d (logit)"""

from paths import BOP_DIR, WORK_DIR
import argparse
import json
import os
import numpy as np

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "out")]
ap.add_argument("--smin", type=float, default=0.7)
ap.add_argument("--swap", nargs=4, default=None)
ap.add_argument("--d", type=float, default=0.3)
ap.add_argument("--lmin", type=float, default=-99, help="the twin itself must convince the RGB judge (logit)")
ap.add_argument(
    "--fit",
    default="",
    help="file of rgb_judge_fit.py for raw: twins are rated where the fitted pose is (t), tu = the twin of the unfitted pose, which is what a swap writes",
)
a = ap.parse_args()
BD = BOP_DIR
R = [json.loads(l) for l in open(a.raw)]
if a.swap:
    rd = lambda f: {r["x"]: r for r in map(json.loads, open(f)) if "x" in r}
    ks = [r for f in (a.swap[0], a.swap[2]) for r in map(json.loads, open(f)) if "k" in r]
    M, W, MW = rd(a.swap[0]), [json.loads(l) for l in open(a.swap[1])], rd(a.swap[2])
    n = 0
    best = {}
    for i, w in enumerate(W):
        if i in MW and (w["x0"] not in best or MW[i]["l"] > best[w["x0"]][0]["l"]):
            best[w["x0"]] = (MW[i], w)
    for x, (m, w) in best.items():
        if x in M and m["l"] > max(M[x]["l"] + a.d, a.lmin):
            R[x]["R"], R[x]["t"] = w["R"], w.get("tu", w["t"])
            M[x] = dict(m, x=x, **({"dx": M[x]["dx"], "dy": M[x]["dy"]} if "tu" in w else {}))
            n += 1
    open(a.out, "w").writelines(json.dumps(r) + "\n" for r in R)
    T = {}
    for r in ks:
        T[tuple(r["k"])] = T.get(tuple(r["k"]), 0) + r["time"]
    open(a.swap[3], "w").writelines(
        [json.dumps(M[x]) + "\n" for x in sorted(M)]
        + [json.dumps(dict(k=list(k), time=round(t, 4))) + "\n" for k, t in T.items()]
    )
    print("TWINSWAP_DONE", a.ds, len(best), "rows with twins,", n, "swapped")
else:
    info = {int(k): v for k, v in json.load(open(f"{BD}/{a.ds}/models_eval/models_info.json")).items()}
    src = os.path.basename(os.path.dirname(os.path.realpath(f"{BD}/{a.ds}/models")))
    TW = {
        int(o): [np.array(T).reshape(4, 4) for _, T in L]
        for o, L in json.load(open(f"{WORK_DIR}/cache/twins/{src}.json")).items()
    }
    from fast_ap import syms

    # twins that equal a declared symmetry need no decision
    for o, L in TW.items():
        x = info[o]
        C = np.array([[x["min_" + c] + (z >> i & 1) * x["size_" + c] for i, c in enumerate("xyz")] for z in range(8)])
        S = syms(x)
        f = lambda S: np.einsum("kij,nj->kni", S[:, :3, :3], C) + S[:, None, :3, 3]
        keep = []
        for T in L:
            X = C @ T[:3, :3].T + T[:3, 3]
            if min(np.linalg.norm(X[None] - f(S), axis=2).max(1)) > 0.15 * x["diameter"] and all(
                min(np.linalg.norm(X[None] - f(Q @ S), axis=2).max(1)) > 0.15 * x["diameter"] for Q in keep
            ):
                keep.append(T)
        TW[o] = keep
    n = 0
    FT = {r["x"]: r["tf"] for r in map(json.loads, open(a.fit)) if "tf" in r} if a.fit else {}
    with open(a.out, "w") as fo:
        for i, r in enumerate(R):
            if r["score_6d"] < a.smin:
                continue
            Q, t = np.array(r["R"]).reshape(3, 3), np.array(r["t"])
            tf = np.array(FT.get(i, r["t"]))
            for T in TW.get(r["obj_id"], []):
                n += 1
                fo.write(
                    json.dumps(
                        dict(
                            scene_id=r["scene_id"],
                            im_id=r["im_id"],
                            obj_id=r["obj_id"],
                            score_6d=r["score_6d"],
                            x0=i,
                            R=[round(float(z), 8) for z in (Q @ T[:3, :3]).reshape(-1)],
                            t=[round(float(z), 4) for z in Q @ T[:3, 3] + tf],
                            **(dict(tu=[round(float(z), 4) for z in Q @ T[:3, 3] + t]) if a.fit else {}),
                        )
                    )
                    + "\n"
                )
    print("TWINROWS_DONE", a.ds, "objects with twins", {o: len(L) for o, L in TW.items() if L}, "rows", n)
