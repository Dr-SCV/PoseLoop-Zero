"""Pose-aligned verification (ours): render the CAD model at the estimated pose into the image crop and compare it
with the observation there:
silhouette overlap with the SAM 3 mask, depth agreement / see-through violations, DINOv3 similarity of aligned
  patches.
CLI (dev): verify.py ds cls2.jsonl raw_in.jsonl raw_out.jsonl [--top 4]  (adds the cues as fields v_*)"""

from paths import BOP_DIR, WAPR_DIR
import json
import os
import sys
import collections
import time
import numpy as np
import torch

sys.path.insert(0, WAPR_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch.nn.functional as Fn

CUES = ["iou", "iouv", "covo", "covr", "din", "viol", "occ", "dres", "pr", "cr", "po", "co"]


class Verifier:
    def __init__(s, rt, mesh, gray=False, size=224, model="facebook/dinov3-vitl16-pretrain-lvd1689m"):
        """rt: WAPR renderer; mesh(o) -> (mesh, diameter_m, centre, mesh id)"""
        from transformers import AutoModel

        s.rt, s.mesh, s.gray, s.S = rt, mesh, gray, size
        s.m = AutoModel.from_pretrained(model, torch_dtype=torch.bfloat16).to("cuda:0").eval()
        s.p = s.m.config.patch_size
        s.nr = getattr(s.m.config, "num_register_tokens", 0)
        s.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda:0")[None, :, None, None]
        s.std = torch.tensor([0.229, 0.224, 0.225], device="cuda:0")[None, :, None, None]

    def dino(s, x):
        o = s.m(pixel_values=((x - s.mean) / s.std).to(torch.bfloat16))
        return Fn.normalize(o.pooler_output.float(), dim=-1), Fn.normalize(
            o.last_hidden_state[:, 1 + s.nr :].float(), dim=-1
        )

    @torch.no_grad()
    def __call__(s, rgb, dep, K, masks, slots, objs, P, bs=64, dino=True):
        """rgb (H,W,3) 0-255 float cuda, dep (H,W) m cuda, masks (M,H,W) uint8 cuda; per row: mask slot, object id,
        pose (4,4) original frame -> (N, len(CUES))"""
        H, W = dep.shape
        Kt = torch.as_tensor(K, device="cuda:0", dtype=torch.float32)
        out = []
        img = rgb.permute(2, 0, 1)[None] / 255
        if s.gray:
            img = (
                (img * img.new_tensor([0.299, 0.587, 0.114])[None, :, None, None])
                .sum(1, keepdim=True)
                .expand(-1, 3, -1, -1)
            )
        for c in range(0, len(objs), bs):
            ob = objs[c : c + bs]
            ms = [s.mesh(o) for o in ob]
            p = torch.as_tensor(np.asarray(P[c : c + bs]), device="cuda:0", dtype=torch.float32).clone()
            n = len(ob)
            ce = torch.as_tensor(np.stack([m[2] for m in ms]), device="cuda:0")
            dia = torch.as_tensor([float(m[1]) for m in ms], device="cuda:0")
            p[:, :3, 3] += (p[:, :3, :3] @ ce[..., None])[..., 0]
            uv = (Kt @ p[:, :3, 3:])[..., 0]
            uv = uv[:, :2] / uv[:, 2:]
            r = Kt[0, 0] * dia * 0.55 / p[:, 2, 3].clamp(min=0.05)
            M = masks[torch.as_tensor(slots[c : c + bs], device="cuda:0")]
            yy = M.amax(2) > 0
            xx = M.amax(1) > 0
            ix = torch.arange(W, device="cuda:0")
            iy = torch.arange(H, device="cuda:0")
            x0 = torch.where(xx, ix, W).amin(1)
            x1 = torch.where(xx, ix, -1).amax(1) + 1
            y0 = torch.where(yy, iy, H).amin(1)
            y1 = torch.where(yy, iy, -1).amax(1) + 1
            lo = torch.minimum(torch.stack([x0, y0], 1).float(), uv - r[:, None])
            hi = torch.maximum(torch.stack([x1, y1], 1).float(), uv + r[:, None])
            ct = (lo + hi) / 2
            h = ((hi - lo).amax(1) / 2 * 1.02).clamp(4, 4 * max(H, W))
            bb = torch.cat([ct - h[:, None], ct + h[:, None]], 1)
            ren, rd = s.rt.render_tiles(ms[0][3], p, bb, K, H, W, s.S, mesh_ids=[m[3] for m in ms])
            mr = rd > 0
            ren = ren.permute(0, 3, 1, 2).clamp(0, 1)
            if s.gray:
                ren = (
                    (ren * ren.new_tensor([0.299, 0.587, 0.114])[None, :, None, None])
                    .sum(1, keepdim=True)
                    .expand(-1, 3, -1, -1)
                )
            g = (torch.arange(s.S, device="cuda:0") + 0.5) / s.S * 2 - 1
            gx = ct[:, 0, None] + h[:, None] * g
            gy = ct[:, 1, None] + h[:, None] * g
            gr = torch.stack(
                [(gx / W * 2 - 1)[:, None, :].expand(-1, s.S, -1), (gy / H * 2 - 1)[:, :, None].expand(-1, -1, s.S)], -1
            )
            ob_ = Fn.grid_sample(img.expand(n, -1, -1, -1), gr, mode="bilinear", align_corners=False)
            od = Fn.grid_sample(dep[None, None].expand(n, -1, -1, -1), gr, mode="nearest", align_corners=False)[:, 0]
            mo = Fn.grid_sample(M[:, None].float(), gr, mode="nearest", align_corners=False)[:, 0] > 0
            sm = lambda x: x.flatten(1).float().sum(1)
            inter = mo & mr
            tol = (0.04 * dia).clamp(min=0.005)[:, None, None]
            val = mr & (od > 0)
            res = od - rd
            occ = val & (res < -tol) & ~mo
            vis = mr & ~occ
            eps = 1e-6
            f = [
                sm(inter) / (sm(mo | mr) + eps),
                sm(inter) / (sm(mo | vis) + eps),
                sm(inter) / (sm(mo) + eps),
                sm(inter) / (sm(mr) + eps),
                sm(val & mo & (res.abs() < tol)) / (sm(val & mo) + 20),
                sm(val & (res > tol)) / (sm(val) + 20),
                sm(occ) / (sm(mr) + eps),
            ]
            f.append(
                1
                - (
                    torch.where(val & mo, res.abs() / dia[:, None, None], 0).clamp(max=0.1).flatten(1).sum(1)
                    / (sm(val & mo) + 1)
                )
                / 0.1
            )
            if dino:
                cr, pr = s.dino(ren * mr[:, None])
                pmr = Fn.avg_pool2d(vis[:, None].float(), s.p).flatten(1)
                pmo = Fn.avg_pool2d(mo[:, None].float(), s.p).flatten(1)
                c1, p1 = s.dino(ob_ * mr[:, None])
                c2, p2 = s.dino(ob_ * mo[:, None])
                w = pmr * (pmr > 0.3)
                un = torch.maximum(pmr, pmo)
                un = un * (un > 0.3)
                f += [
                    ((p1 * pr).sum(-1) * w).sum(1) / (w.sum(1) + eps),
                    (c1 * cr).sum(-1),
                    ((p2 * pr).sum(-1).clamp(min=0) * torch.minimum(pmr, pmo)).sum(1) / (un.sum(1) + eps),
                    (c2 * cr).sum(-1),
                ]
            else:
                f += [torch.zeros(n, device="cuda:0")] * 4
            out.append(torch.stack(f, 1))
        return torch.cat(out).cpu().numpy() if out else np.zeros((0, len(CUES)))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    [ap.add_argument(x) for x in ("ds", "cls", "raw", "out")]
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()
    from pycocotools import mask as mu
    from wapr.bop import load_bop_rgbd, load_mesh_m
    from wapr.ogl import runtime_for
    from wapr.estimator import center_from_mesh

    BC = BOP_DIR
    I = {(r["scene_id"], r["image_id"]): r for r in map(json.loads, open(a.cls))}
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(a.raw):
        r = json.loads(l)
        per[(r["scene_id"], r["im_id"])][r["ci"]].append(r)
    rt = runtime_for("cuda:0")
    rt.ensure_mesh_slots(64)
    MM = {}

    def mesh(o):
        if o not in MM:
            m, d = load_mesh_m(BC, a.ds, o)
            MM[o] = (m, d, np.asarray(center_from_mesh(m), np.float32), rt.load_mesh_trimesh(m))
        return MM[o]

    V = Verifier(rt, mesh, gray=a.ds in ("itodd", "itval"))
    T = n = 0
    with open(a.out, "w") as f:
        for key, pp in per.items():
            rows = [
                r
                for L in pp.values()
                for r in sorted(L, key=lambda r: -(r["score_6d"] + 0.02 * np.log(max(r["s2d_cls"], 1e-12))))[: a.top]
            ]
            rows.sort(key=lambda r: r["obj_id"])
            rgb, dep, K = load_bop_rgbd(BC, a.ds, *key)
            dep = np.asarray(dep, np.float32)
            dep = dep[..., 0] if dep.ndim == 3 else dep
            cis = sorted({r["ci"] for r in rows})
            mk = torch.as_tensor(
                np.stack([mu.decode(I[key]["props"][c]["segmentation"]) for c in cis]).astype(np.uint8), device="cuda:0"
            )
            P = np.tile(np.eye(4, dtype=np.float32), (len(rows), 1, 1))
            for x, r in enumerate(rows):
                P[x, :3, :3] = np.array(r["R"]).reshape(3, 3)
                P[x, :3, 3] = np.array(r["t"]) / 1000
            t0 = time.time()
            v = V(
                torch.as_tensor(np.asarray(rgb), device="cuda:0", dtype=torch.float32),
                torch.as_tensor(dep, device="cuda:0"),
                np.asarray(K, np.float32),
                mk,
                [cis.index(r["ci"]) for r in rows],
                [r["obj_id"] for r in rows],
                P,
            )
            T += time.time() - t0
            n += len(rows)
            for r, x in zip(rows, v):
                r.update({"v_" + q: round(float(y), 4) for q, y in zip(CUES, x)})
                f.write(json.dumps(r) + "\n")
    print("VERIFY_DONE", a.ds, len(per), "images", n, "rows %.2f s/img" % (T / len(per)))
