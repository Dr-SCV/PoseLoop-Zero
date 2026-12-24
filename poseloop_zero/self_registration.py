"""Self-registration of RGB and depth (ours): poses estimated from RGB-D follow the depth image; when the sensor's
depth map is not perfectly registered to the colour image all poses of an image carry the same 2D shift.
The shift is estimated from the image itself, without labels: contours (silhouette, depth steps, creases) of the
  confident poses are rendered and moved over the oriented colour gradient; all poses of an image vote for ONE shift.
usage: self_registration.py ds raw out.json [--smin .9 --rad 5 --targets f --limit n]     out: {"scene_im": {"n":,
  "du":, "dv":, "gain":, "time":}}   (du, dv = move of the poses in px so that they fit the colour image)"""

from paths import BOP_DIR, WAPR_DIR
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
ap.add_argument("--smin", type=float, default=0.9)
ap.add_argument("--rad", type=int, default=5)
ap.add_argument("--maxn", type=int, default=20)
ap.add_argument("--targets", default="test_targets_bop19.json")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument(
    "--minn",
    type=int,
    default=5,
    help="fewer voting poses: no shift (one or two poses cannot tell a shift of the sensor from their own error)",
)
a = ap.parse_args()
sys.path.insert(0, WAPR_DIR)
from wapr.bop import load_bop_rgbd, load_mesh_m
from wapr.ogl import runtime_for
from wapr.estimator import center_from_mesh

BD = BOP_DIR
want = {(t["scene_id"], t["im_id"]) for t in json.load(open(f"{BD}/{a.ds}/{a.targets}"))}
by = collections.defaultdict(list)
dev = "cuda:0"
for l in open(a.raw):
    r = json.loads(l)
    k = (r["scene_id"], r["im_id"])
    if k in want and r["score_6d"] > a.smin:
        by[k].append(r)
info = json.load(open(f"{BD}/{a.ds}/models_eval/models_info.json"))
rt = runtime_for(dev)
rt.ensure_mesh_slots(256)
MM = {}


def mesh(o):
    if o not in MM:
        m, d = load_mesh_m(BD, a.ds, o)
        MM[o] = (np.asarray(center_from_mesh(m), np.float32), rt.load_mesh_trimesh(m))
    return MM[o]


gy, gx = [
    torch.tensor(x, dtype=torch.float32, device=dev)[None, None] / 8
    for x in ([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
]
g1 = torch.exp(-torch.arange(-3, 4, device=dev).float() ** 2 / 2)
g1 = g1 / g1.sum()
blur = lambda x: F.conv2d(F.conv2d(x, g1[None, None, None], padding=(0, 3)), g1[None, None, :, None], padding=(3, 0))


# x (n,1,H,W) -> gx, gy
def grad(x):
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(x, gx), F.conv2d(x, gy)


S = [(u, v) for v in range(-a.rad, a.rad + 1) for u in range(-a.rad, a.rad + 1)]
out = {}
T = 0
W2 = 2 * a.rad + 1
for n, k in enumerate(sorted(by)[: a.limit or None]):
    L = []
    for r in sorted(by[k], key=lambda r: -r["score_6d"]):  # one pose per place
        if all(
            np.linalg.norm(np.array(r["t"]) - np.array(q["t"])) > 0.25 * info[str(r["obj_id"])]["diameter"] for q in L
        ):
            L.append(r)
    L = L[: a.maxn]
    rgb, dep, K = load_bop_rgbd(BD, a.ds, *k)
    torch.cuda.synchronize()
    t0 = time.time()
    rgb = torch.as_tensor(np.asarray(rgb), device=dev).float()
    rgb = rgb[..., None] if rgb.ndim == 2 else rgb[..., :3]
    dep = torch.as_tensor(np.asarray(dep, np.float32), device=dev)
    dep = dep[..., 0] if dep.ndim == 3 else dep
    H, W = dep.shape
    Q = max(H, W)
    I = blur(rgb.permute(2, 0, 1)[:, None])
    Gx, Gy = grad(I)
    m = torch.sqrt(Gx**2 + Gy**2)
    j = m.max(0, keepdim=True).indices
    Gx, Gy, m = Gx.gather(0, j)[0, 0], Gy.gather(0, j)[0, 0], m.gather(0, j)[0, 0]
    loc = F.max_pool2d(m[None, None], 31, 1, 15)[0, 0].clamp(min=4.0)
    Gx, Gy = Gx / loc, Gy / loc
    P = np.tile(np.eye(4, dtype=np.float32), (len(L), 1, 1))
    P[:, :3, :3] = np.array([r["R"] for r in L]).reshape(-1, 3, 3)
    P[:, :3, 3] = np.array([r["t"] for r in L]) / 1000 + np.einsum(
        "nij,nj->ni", P[:, :3, :3], np.stack([mesh(r["obj_id"])[0] for r in L])
    )
    _, rd = rt.render_tiles(
        mesh(L[0]["obj_id"])[1],
        torch.as_tensor(P, device=dev),
        torch.tensor([[0.0, 0.0, Q, Q]], device=dev).repeat(len(L), 1),
        torch.as_tensor(np.asarray(K), device=dev, dtype=torch.float32),
        H,
        W,
        Q,
        mesh_ids=[mesh(r["obj_id"])[1] for r in L],
    )
    rd = rd[:, :H, :W].float()
    sc = torch.zeros(len(S), device=dev)
    fx, fy, cx, cy = [float(x) for x in (K[0][0], K[1][1], K[0][2], K[1][2])]
    vv, uu = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    for z, r in zip(rd, L):
        M = z > 0
        d = info[str(r["obj_id"])]["diameter"] / 1000
        if M.sum() < 100:
            continue
        occ = (dep > 0) & M & (dep < z - max(0.05 * d, 0.008))
        # contours next to an occluder do not count
        vis = 1 - F.max_pool2d(occ[None, None].float(), 9, 1, 4)[0, 0]
        zz = torch.where(M, z, z[M].max() + 0.5 * d)
        X = torch.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz])
        du_ = X[:, 1:-1, 2:] - X[:, 1:-1, :-2]
        dv_ = X[:, 2:, 1:-1] - X[:, :-2, 1:-1]
        N = torch.cross(du_, dv_, dim=0)
        N = F.pad(N / N.norm(dim=0).clamp(min=1e-12), (1, 1, 1, 1))
        A = [(zz / d)[None, None] * 2, *[(N[c] * M)[None, None] * 0.5 for c in range(3)]]
        ex = torch.cat([torch.cat(grad(x), 1) for x in A])
        e = ex.norm(dim=1)
        q = e.max(0)
        ed = ex.gather(0, q.indices[None, None].expand(1, 2, H, W))[0]
        w = (q.values > 0.12).float() * vis
        ys, xs = torch.nonzero(w > 0, as_tuple=True)
        if len(ys) < 30:
            continue
        dr = ed[:, ys, xs] / q.values[ys, xs]
        ax = torch.tensor(S, device=dev)
        y2, x2 = ys[None] + ax[:, 1:], xs[None] + ax[:, :1]
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        y2, x2 = y2.clamp(0, H - 1), x2.clamp(0, W - 1)
        # sqrt: large objects count more, but not alone
        sc += ((Gx[y2, x2] * dr[0] + Gy[y2, x2] * dr[1]).abs() * ok).sum(1) / len(ys) ** 0.5
    s = sc.cpu().numpy().reshape(W2, W2)
    b = np.unravel_index(s.argmax(), s.shape)
    sub = lambda l, c, r_: 0 if l + r_ - 2 * c >= 0 else float(np.clip(0.5 * (l - r_) / (l + r_ - 2 * c), -0.5, 0.5))
    y, x = b
    dv = y - a.rad + (sub(s[y - 1, x], s[y, x], s[y + 1, x]) if 0 < y < W2 - 1 else 0)
    du = x - a.rad + (sub(s[y, x - 1], s[y, x], s[y, x + 1]) if 0 < x < W2 - 1 else 0)
    dt = time.time() - t0
    T += dt
    du, dv = (du, dv) if len(L) >= a.minn else (0.0, 0.0)
    out["%d_%d" % k] = dict(
        n=len(L),
        du=round(float(du), 3),
        dv=round(float(dv), 3),
        gain=round(float(s.max() / max(s[a.rad, a.rad], 1e-9)), 4),
        time=round(dt, 4),
        sc=[round(float(v), 3) for v in s.reshape(-1)],
    )
json.dump(out, open(a.out, "w"))
D = np.array([[v["du"], v["dv"]] for v in out.values()])
print(
    "SELFREG_DONE",
    a.ds,
    len(out),
    "images %.3f s/img" % (T / max(len(out), 1)),
    "median move du %+.2f dv %+.2f, MAD %.2f %.2f" % (*np.median(D, 0), *np.median(np.abs(D - np.median(D, 0)), 0)),
    "| dataset-level argmax",
    S[int(np.sum([v["sc"] for v in out.values()], 0).argmax())],
)
