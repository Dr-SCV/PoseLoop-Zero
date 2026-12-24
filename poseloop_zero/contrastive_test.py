"""Contrastive render test (ours): two hypotheses of different objects claim the same place with nearly equal pose
scores. Render both, and compare the photo with each of them only where the two renders differ:
c(i,j) = sum_p w_p (cos(photo, render_i) - cos(photo, render_j)) / sum_p w_p,  w_p = visible share x (1 -
  cos(render_i, render_j)),  p = DINOv3 patches; the same with chroma on pixels.
usage: contrastive_test.py ds b_raw out.jsonl [--gap .06 --low .6 --iou .1 --targets f --limit n]   out: k, i, j (row
  numbers in b_raw), c (DINOv3), h (chroma), w (mean weight), n (visible patches); one line per image with its time"""

from paths import BOP_DIR, WAPR_DIR
import argparse
import collections
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as Fn

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "out")]
ap.add_argument("--gap", type=float, default=0.06)
ap.add_argument("--low", type=float, default=0.6)
ap.add_argument("--iou", type=float, default=0.1)
ap.add_argument("--targets", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--S", type=int, default=448)
ap.add_argument("--maxp", type=int, default=200)
ap.add_argument("--x0", type=int, default=0, help="only pairs with a row from this number on (rows added later)")
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from wapr.bop import load_bop_rgbd, load_mesh_m
from wapr.ogl import runtime_for
from wapr.estimator import center_from_mesh
from verify import Verifier
from solid import Solid

BD = BOP_DIR
per = collections.defaultdict(list)
for x, l in enumerate(open(a.raw)):
    r = json.loads(l)
    r["x"] = x
    per[(r["scene_id"], r["im_id"])].append(r)
if a.targets:
    W = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BD}/{a.ds}/{a.targets}"))}
    per = {k: v for k, v in per.items() if k in W}
if a.x0:
    per = {k: v for k, v in per.items() if max(r["x"] for r in v) >= a.x0}
rt = runtime_for("cuda:0")
rt.ensure_mesh_slots(256)
MM = {}
S = Solid(a.ds)


def mesh(o):
    if o not in MM:
        m, d = load_mesh_m(BD, a.ds, o)
        MM[o] = (m, d, np.asarray(center_from_mesh(m), np.float32), rt.load_mesh_trimesh(m))
    return MM[o]


for o in sorted({r["obj_id"] for L in per.values() for r in L}):
    mesh(o)
    S.model(o)
gray = a.ds in ("itodd", "itval", "ipdt", "ipdval", "xyzmv", "xyzval")
V = Verifier(rt, mesh, gray=gray)
dev = "cuda:0"
ker = V.p
T0 = n = np_ = 0
ks = sorted(per)[: a.limit or None]
lum = torch.tensor([0.299, 0.587, 0.114], device=dev)[None, :, None, None]


def feats(x):
    return torch.cat([V.dino(x[c : c + 32])[1] for c in range(0, len(x), 32)])


with open(a.out, "w") as fo, torch.no_grad():
    for k in ks:
        L = per[k]
        torch.cuda.synchronize()
        t0 = time.time()
        o = np.array([r["obj_id"] for r in L])
        s = np.array([r["score_6d"] for r in L])
        ci = np.array([r["ci"] for r in L])
        R = np.array([r["R"] for r in L]).reshape(-1, 3, 3)
        T = np.array([r["t"] for r in L])
        I = S.matrix(o.tolist(), R, T)[0]
        C = (
            ((I > a.iou) | (ci[:, None] == ci[None]))
            & (o[:, None] != o[None])
            & (np.abs(s[:, None] - s[None]) < a.gap)
            & (np.minimum(s[:, None], s[None]) > a.low)
        )
        pr = [(i, j) for i, j in np.argwhere(C) if i < j and max(L[i]["x"], L[j]["x"]) >= a.x0]
        pr = sorted(pr, key=lambda p: -max(s[p[0]], s[p[1]]))[: a.maxp]
        n += 1
        np_ += len(pr)
        if pr:
            rgb, dep, K = load_bop_rgbd(BD, a.ds, *k)
            dep = np.asarray(dep, np.float32)
            dep = torch.as_tensor(dep[..., 0] if dep.ndim == 3 else dep, device=dev)
            H, Wi = dep.shape
            Kt = torch.as_tensor(K, device=dev, dtype=torch.float32)
            img = torch.as_tensor(np.asarray(rgb), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
            if gray:
                img = (img * lum).sum(1, keepdim=True).expand(-1, 3, -1, -1)
            for c in range(0, len(pr), 32):
                q = pr[c : c + 32]
                m = len(q)
                rw = [i for i, _ in q] + [j for _, j in q]
                ms = [mesh(int(o[x])) for x in rw]
                P = np.tile(np.eye(4, dtype=np.float32), (2 * m, 1, 1))
                P[:, :3, :3] = R[rw]
                P[:, :3, 3] = T[rw] / 1000
                P = torch.as_tensor(P, device=dev)
                ce = torch.as_tensor(np.stack([x[2] for x in ms]), device=dev)
                P[:, :3, 3] += (P[:, :3, :3] @ ce[..., None])[..., 0]
                dia = torch.as_tensor([float(x[1]) for x in ms], device=dev)
                uv = (Kt @ P[:, :3, 3:])[..., 0]
                uv = uv[:, :2] / uv[:, 2:]
                rad = Kt[0, 0] * dia * 0.55 / P[:, 2, 3].clamp(min=0.05)
                lo, hi = uv - rad[:, None], uv + rad[:, None]
                lo, hi = torch.minimum(lo[:m], lo[m:]), torch.maximum(hi[:m], hi[m:])
                ct = (lo + hi) / 2
                h = (hi - lo).amax(1) / 2 * 1.02
                bb = torch.cat([ct - h[:, None], ct + h[:, None]], 1).repeat(2, 1)
                ren, rd = rt.render_tiles(ms[0][3], P, bb, Kt, H, Wi, a.S, mesh_ids=[x[3] for x in ms])
                ren = ren.permute(0, 3, 1, 2).clamp(0, 1)
                mr = rd > 0
                if gray:
                    ren = (ren * lum).sum(1, keepdim=True).expand(-1, 3, -1, -1)
                g = (torch.arange(a.S, device=dev) + 0.5) / a.S * 2 - 1
                gx = ct[:, 0, None] + h[:, None] * g
                gy = ct[:, 1, None] + h[:, None] * g
                gr = torch.stack(
                    [
                        (gx / Wi * 2 - 1)[:, None, :].expand(-1, a.S, -1),
                        (gy / H * 2 - 1)[:, :, None].expand(-1, -1, a.S),
                    ],
                    -1,
                )
                ob = Fn.grid_sample(img.expand(m, -1, -1, -1), gr, mode="bilinear", align_corners=False)
                od = Fn.grid_sample(dep[None, None].expand(m, -1, -1, -1), gr, mode="nearest", align_corners=False)[
                    :, 0
                ]
                un = mr[:m] | mr[m:]
                near = torch.minimum(torch.where(mr[:m], rd[:m], 1e3), torch.where(mr[m:], rd[m:], 1e3))
                tol = (0.05 * torch.maximum(dia[:m], dia[m:])).clamp(min=0.008)[:, None, None]
                inside = (gx >= 0)[:, None, :] & (gx < Wi)[:, None, :] & (gy >= 0)[:, :, None] & (gy < H)[:, :, None]
                # pixels hidden by something in front are not compared
                vis = un & inside & ~((od > 0) & (od < near - tol))
                A, Bv, O = ren[:m] * (mr[:m] & vis)[:, None], ren[m:] * (mr[m:] & vis)[:, None], ob * vis[:, None]
                F = feats(torch.cat([A, Bv, O]))
                fa, fb, fo_ = F[:m], F[m : 2 * m], F[2 * m :]
                pv = Fn.avg_pool2d(vis[:, None].float(), ker).flatten(1)
                w = pv * (pv > 0.3) * (1 - (fa * fb).sum(-1)).clamp(min=0)
                d = (fo_ * fa).sum(-1) - (fo_ * fb).sum(-1)
                cd = (d * w).sum(1) / (w.sum(1) + 1e-6)

                def chroma(x):
                    x = Fn.avg_pool2d(x, 8)
                    return (x / (x.sum(1, keepdim=True) + 0.15)).flatten(2)

                pc = (Fn.avg_pool2d(vis[:, None].float(), 8) > 0.9).flatten(1)
                ha, hb, ho = chroma(A), chroma(Bv), chroma(O)
                both = pc & (Fn.avg_pool2d((mr[:m] & mr[m:])[:, None].float(), 8) > 0.9).flatten(1)
                wc = both * (ha - hb).norm(dim=1)
                hd = (((ho - hb).norm(dim=1) - (ho - ha).norm(dim=1)) * wc).sum(1) / (wc.sum(1) + 1e-6)
                mw = w.sum(1) / ((pv > 0.3).sum(1) + 1e-6)
                nv = (pv > 0.3).sum(1)
                wcm = wc.sum(1) / (both.sum(1) + 1e-6)
                for (i, j), x, y, z, v, u in zip(q, cd.tolist(), hd.tolist(), mw.tolist(), nv.tolist(), wcm.tolist()):
                    fo.write(
                        json.dumps(
                            dict(
                                k=[int(z_) for z_ in k],
                                i=L[i]["x"],
                                j=L[j]["x"],
                                c=round(x, 5),
                                h=round(y, 5),
                                w=round(z, 4),
                                wh=round(u, 4),
                                n=int(v),
                            )
                        )
                        + "\n"
                    )
        torch.cuda.synchronize()
        dt = time.time() - t0
        T0 += dt
        fo.write(json.dumps(dict(k=[int(z_) for z_ in k], time=round(dt, 4))) + "\n")
print("CONTRAST_DONE", a.ds, n, "images, pairs/img %.1f, %.3f s/img" % (np_ / max(n, 1), T0 / max(n, 1)), flush=True)
