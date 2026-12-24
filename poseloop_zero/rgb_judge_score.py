"""Independent RGB evidence (ours, built on the public Metric6D network, MIT code, weights trained on synthetic RGB
only): every pose hypothesis of the RGB-D racing is rendered and compared with the photo by a network that never sees
the depth map.
Per row: l = pose score logit, d = soft Dice of the predicted visible mask and the render, and the agreement of the
  dense correspondences with the pose: p2 / p4 / p8 = share of surface points whose best match in the photo lies
  within 2 / 4 / 8 crop px of the place that the pose predicts, c0 = descriptor cosine at that place, cm = best
  cosine, dx, dy = median displacement (image px), nv = number of points inside the predicted visible mask
usage: rgb_judge_score.py ds raw out.jsonl [--targets f --limit n --smin .5 --maxr 150 --B 48]"""

from paths import BOP_DIR, WAPR_DIR, METRIC6D_DIR
import argparse
import collections
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
[ap.add_argument(x) for x in ("ds", "raw", "out")]
ap.add_argument("--targets", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--smin", type=float, default=0.5)
ap.add_argument("--maxr", type=int, default=150)
ap.add_argument("--B", type=int, default=48)
ap.add_argument("--N", type=int, default=384)
ap.add_argument("--pad", type=float, default=1.3)
a = ap.parse_args()
BD = BOP_DIR
M6 = METRIC6D_DIR
sys.path[:0] = [WAPR_DIR, M6 + "/src"]
from wapr.bop import load_bop_rgbd
from metric6d.refiner.checkpoint import load_metric6d
from metric6d.refiner.model import pack_render_geom
from metric6d.refiner.geometry import surface_indices
from metric6d.renderer.nvdiffrast_renderer import BatchMeshRenderer, load_mesh_asset, compute_crop_intrinsics

dev = "cuda:0"
net, cfg, _ = load_metric6d(M6 + "/weights/Metric6D.pt", dev)
ren = BatchMeshRenderer(dev)
S = 256
MM = {}
geom = bool(getattr(net, "use_render_geom", False))
print("cfg", {k: v for k, v in cfg.items() if not isinstance(v, dict)}, flush=True)


def mesh(o):
    if o not in MM:
        MM[o] = load_mesh_asset(f"{BD}/{a.ds}/models/obj_{o:06d}.ply", dev)
    return MM[o]


want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BD}/{a.ds}/{a.targets}"))} if a.targets else None
per = collections.defaultdict(list)
for x, l in enumerate(open(a.raw)):
    r = json.loads(l)
    k = (r["scene_id"], r["im_id"])
    if (want is None or k in want) and r["score_6d"] >= a.smin:
        r["x"] = x
        per[k].append(r)
T0 = n = nr = 0
ks = sorted(per)[: a.limit or None]


def boxes(m, R, t, K):
    c = (
        m.vertices[torch.linspace(0, len(m.vertices) - 1, min(4000, len(m.vertices)), device=dev).long()]
        @ R.transpose(1, 2)
        + t[:, None]
    )
    z = c[..., 2:].clamp(min=1.0)
    p = (c / z) @ K.T
    return torch.cat([p[..., :2].amin(1), p[..., :2].amax(1)], 1)


with open(a.out, "w") as fo, torch.inference_mode():
    for k in ks:
        L = sorted(per[k], key=lambda r: -r["score_6d"])[: a.maxr]
        L.sort(key=lambda r: r["obj_id"])
        rgb, _, K = load_bop_rgbd(BD, a.ds, *k)
        torch.cuda.synchronize()
        t0 = time.time()
        img = torch.as_tensor(np.asarray(rgb), device=dev).permute(2, 0, 1).float() / 255
        H, W = img.shape[1:]
        K = torch.as_tensor(np.asarray(K), device=dev, dtype=torch.float32)
        buf = collections.defaultdict(list)
        CB = []
        g = collections.OrderedDict()
        for r in L:
            g.setdefault(r["obj_id"], []).append(r)
        for o, Q in g.items():
            m = mesh(o)
            R = torch.tensor(np.array([r["R"] for r in Q]).reshape(-1, 3, 3), device=dev, dtype=torch.float32)
            t = torch.tensor(np.array([r["t"] for r in Q]), device=dev, dtype=torch.float32)
            b = boxes(m, R, t, K)
            Kc, cb = compute_crop_intrinsics(K, b, S, a.pad)
            CB.append(cb)
            for c in range(0, len(Q), 32):
                y = ren.render_batch(m, R[c : c + 32], t[c : c + 32], Kc[c : c + 32], S)
                for q in ("rgb", "mask", "edge_mask", "normal_cam"):
                    buf[q].append(y[q])
        buf = {q: torch.cat(v) for q, v in buf.items()}
        cb = torch.cat(CB)
        ax = torch.arange(S, device=dev).float()
        st = (cb[:, 2:] - cb[:, :2]) / S
        gx = cb[:, 0, None] + ax * st[:, :1]
        gy = cb[:, 1, None] + ax * st[:, 1:]
        grid = torch.stack(
            [
                ((gx + 0.5) * 2 / W - 1)[:, None].expand(-1, S, -1),
                ((gy + 0.5) * 2 / H - 1)[:, :, None].expand(-1, -1, S),
            ],
            -1,
        )
        for c in range(0, len(L), a.B):
            s_ = slice(c, c + a.B)
            real = F.grid_sample(img[None].expand(len(grid[s_]), -1, -1, -1), grid[s_], align_corners=False)
            e = {q: v[s_] for q, v in buf.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o_ = net.forward_paired_batch(real, e["rgb"], **({"render_geom": pack_render_geom(e)} if geom else {}))
            lg = o_["score_logit"].float()
            seg = o_["seg_logits"].float().sigmoid()
            fr, fz = o_["feat_real"].float(), o_["feat_render"].float()
            h, w = fr.shape[-2:]
            seg = F.interpolate(seg, (h, w), mode="bilinear", align_corners=False)
            ma = F.interpolate(e["mask"].float(), (h, w), mode="area")
            dice = 2 * (ma * seg).flatten(1).sum(1) / (ma.flatten(1).sum(1) + seg.flatten(1).sum(1)).clamp(min=1e-6)
            cov = (ma * (seg > 0.5)).flatten(1).sum(1) / ma.flatten(1).sum(1).clamp(min=1e-6)
            Bn = len(lg)
            oc = (
                surface_indices(e["edge_mask"].float(), (h, w))[0].flatten(1).float()
                + 0.3 * (ma.flatten(1) > 0.9).float()
            )
            pr = oc * (torch.rand_like(oc) * 0.5 + 0.5) * (seg.flatten(1) > 0.2)
            v, ix = pr.topk(a.N, 1)
            ok = v > 0  # contour cells first, then surface cells, only where the network sees the object
            fz_ = F.normalize(fz.flatten(2), dim=1)
            fr_ = F.normalize(fr.flatten(2), dim=1)
            qz = fz_.gather(2, ix[:, None].expand(-1, fz_.shape[1], -1))
            sim = torch.einsum("bcn,bcm->bnm", qz, fr_)
            cm, bi = sim.max(2)
            c0 = sim.gather(2, ix[..., None])[..., 0]
            dx = (bi % w - ix % w).float() * S / w
            dy = (bi // w - ix // w).float() * S / h
            dd = torch.hypot(dx, dy)
            nv = ok.sum(1).clamp(min=1)
            me = lambda z: (z * ok).sum(1) / nv
            good = ok & (dd < 16) & (cm > 0.5)
            nn = lambda z: torch.nanmedian(torch.where(good, z, torch.nan), 1).values.nan_to_num(0) * st[s_][:, 0]
            Y = (
                torch.stack(
                    [
                        lg,
                        dice,
                        cov,
                        me((dd <= 2).float()),
                        me((dd <= 4).float()),
                        me((dd <= 8).float()),
                        me(c0),
                        me(cm),
                        nn(dx),
                        nn(dy),
                        ok.sum(1).float(),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
            for r, y in zip(L[c : c + a.B], Y):
                fo.write(
                    json.dumps(
                        dict(
                            x=r["x"],
                            **{
                                q: round(float(z), 4)
                                for q, z in zip(("l", "d", "cov", "p2", "p4", "p8", "c0", "cm", "dx", "dy", "nv"), y)
                            },
                        )
                    )
                    + "\n"
                )
        torch.cuda.synchronize()
        T0 += time.time() - t0
        n += 1
        nr += len(L)
        fo.write(json.dumps(dict(k=[int(z) for z in k], time=round(time.time() - t0, 4))) + "\n")
        n % 20 == 0 and print(a.ds, n, len(ks), "%.2f s/img %.0f rows/img" % (T0 / n, nr / n), flush=True)
print("M6SCORE_DONE", a.ds, n, "images %.2f s/img, %.0f rows/img" % (T0 / max(n, 1), nr / max(n, 1)), flush=True)
