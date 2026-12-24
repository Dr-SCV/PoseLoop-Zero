"""Track 1 from the multi-view Track 2 rows: for every listed object the best n rows that do not fill the same place.
Images that belong to no world keep their single-view Track 1 rows, which also fill listed objects without a pose.
usage: multiview_listed.py ds mv_det.csv out.csv single_view_loc.csv fuse.pkl"""

from paths import BOP_DIR
import collections
import csv
import json
import pickle
import sys
import numpy as np

ds, f, g = sys.argv[1:4]
BD = f"{BOP_DIR}/{ds}"
DIA = {int(k): v["diameter"] for k, v in json.load(open(BD + "/models_eval/models_info.json")).items()}
N = {
    (t["scene_id"], t["im_id"], t["obj_id"]): t["inst_count"] for t in json.load(open(BD + "/test_targets_bop19.json"))
}
Q = collections.defaultdict(list)
for r in csv.DictReader(open(f)):
    Q[(int(r["scene_id"]), int(r["im_id"]), int(r["obj_id"]))].append(r)
H = collections.defaultdict(list)
[H[(int(r["scene_id"]), int(r["im_id"]), int(r["obj_id"]))].append(r) for r in csv.DictReader(open(sys.argv[4]))]
IW = {(w[0], i) for w in pickle.load(open(sys.argv[5], "rb")) for i in w[1]}
fill = 0
for k in list(Q):
    if k[:2] not in IW:
        del Q[k]
miss = 0
TM = {}
for A in (H, Q):
    for k, L in A.items():
        # one time per image: the slower of the two chains
        TM[k[:2]] = max(TM.get(k[:2], 0.0), float(L[0]["time"]))
with open(g, "w") as fo:
    fo.write("scene_id,im_id,obj_id,score,R,t,time\n")
    for k, n in sorted(N.items()):
        acc = []
        for r in sorted(Q.get(k, []), key=lambda r: -float(r["score"])) + [
            dict(r, low=1) for r in sorted(H.get(k, []), key=lambda r: -float(r["score"]))
        ]:
            t = np.array(r["t"].split(), float)
            if any(np.linalg.norm(t - u) < 0.25 * DIA[k[2]] for u in acc):
                continue
            fill += "low" in r and k[:2] in IW
            acc.append(t)
            fo.write(
                ",".join(
                    [str(x) for x in k]
                    + [
                        "%.8f" % (float(r["score"]) * (0.1 if "low" in r and k[:2] in IW else 1.0)),
                        r["R"],
                        r["t"],
                        "%.4f" % TM[k[:2]],
                    ]
                )
                + "\n"
            )
            if len(acc) == n:
                break
        miss += n - len(acc)
print(
    "MVLOC_DONE",
    ds,
    "targets",
    sum(N.values()),
    "without a pose",
    miss,
    "images in worlds",
    len(IW),
    "filled there",
    fill,
)
