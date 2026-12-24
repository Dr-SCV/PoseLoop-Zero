"""Final poses = racing poses + cross-model jumps + twins, both decided with the realigned RGB judge
(rgb_judge_fit.py), + shift towards the colour image. Row numbers stay (contrast files refer to them).
usage: merge_judges.py ds raw prefix out_raw out_m6 [--jw .1 --jg 0 --jl -1 --td .7 --tl -1 --sw .5]     reads
  prefix.{m0,j,jr,m1,tw,m2,twj,m3}"""

from paths import BOP_DIR
import argparse
import collections
import glob
import json
import os

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "p", "out", "outm")]
[
    ap.add_argument("--" + k, type=float, default=d)
    for k, d in (("jw", 0.1), ("jg", 0), ("jl", -1), ("td", 0.7), ("tl", -1), ("sw", 0.5))
]
a = ap.parse_args()
BD = f"{BOP_DIR}/{a.ds}"
J = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []
rd = lambda q: {r["x"]: r for r in q if "x" in r}
none = dict(l=-9.0)
F = {z: J(f"{a.p}.{z}") for z in ("m0", "j", "jr", "m1", "tw", "m2", "twj", "m3")}
TM = collections.defaultdict(float)
for z in ("m0", "j", "m1", "m2", "m3"):
    for r in F[z]:
        if "k" in r:
            TM[tuple(r["k"])] += r["time"]


def bestt(W, M):
    T = {}
    for i, w in enumerate(W):
        if i in M and (w["x0"] not in T or M[i]["l"] > T[w["x0"]][0]["l"]):
            T[w["x0"]] = (M[i], w)
    return T


A = J(a.raw)
MA, MB = rd(F["m0"]), rd(F["m1"])
N = {r["x0"]: (i, r) for i, r in enumerate(F["jr"])}
T0, T1 = bestt(F["tw"], rd(F["m2"])), bestt(F["twj"], rd(F["m3"]))
td = [q for q in sorted(glob.glob(BD + "/test*")) if os.path.isdir(q)][0]
CAM = {}
nj = nt = 0
with open(a.out, "w") as fo, open(a.outm, "w") as fm:
    for x, r in enumerate(A):
        m = MA.get(x, none)
        T, tx = T0, x
        if x in N:
            i, n = N[x]
            mb = MB.get(i, none)
            if n["score_6d"] + a.jw * mb["l"] > r["score_6d"] + a.jw * m["l"] + a.jg and mb["l"] > a.jl:
                r.update(R=n["R"], t=n["t"], score_6d=n["score_6d"])
                m = mb
                T, tx = T1, i
                nj += 1
        if tx in T and T[tx][0]["l"] > max(m["l"] + a.td, a.tl):
            w = T[tx][1]
            r.update(R=w["R"], t=w["tu"])
            m = dict(T[tx][0], dx=m.get("dx", 0), dy=m.get("dy", 0))
            nt += 1
        if a.sw and "dx" in m:
            s = r["scene_id"]
            if s not in CAM:
                CAM[s] = json.load(open(f"{td}/{s:06d}/scene_camera.json"))
            K = CAM[s][str(r["im_id"])]["cam_K"]
            z = r["t"][2]
            r["t"] = [
                round(r["t"][0] + a.sw * m["dx"] * z / K[0], 4),
                round(r["t"][1] + a.sw * m["dy"] * z / K[4], 4),
                z,
            ]
        fo.write(json.dumps(r) + "\n")
        fm.write(json.dumps(dict(x=x, l=m["l"])) + "\n")
    for k, t in TM.items():
        fm.write(json.dumps(dict(k=list(k), time=round(t, 4))) + "\n")
print("BUILD_DONE", a.ds, len(A), "rows,", nj, "jumps,", nt, "twins")
