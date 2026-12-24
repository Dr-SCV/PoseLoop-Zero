"""Onboarding for unseen objects (CAD only): render N views per object with the WAPR renderer, crop to the rendered
mask,
and store DINOv3 descriptors (CLS + patch tokens) for each view. Gray datasets (ITODD) get gray templates.
usage: onboard_templates.py ds out.npz [--views 162] [--model facebook/dinov3-vitl16-pretrain-lvd1689m] [--size
  224]"""

from paths import BOP_DIR, WAPR_DIR, GRAY_SETS
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("ds")
ap.add_argument("out")
ap.add_argument("--views", type=int, default=162)
ap.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
ap.add_argument("--size", type=int, default=224)
a = ap.parse_args()

sys.path.insert(0, WAPR_DIR)
sys.path.insert(0, os.path.dirname(__file__))
from wapr.bop import load_mesh_m, model_ids
from wapr.ogl import runtime_for
from dino_features import Dino, crop_square

BOP = BOP_DIR
GRAY = a.ds in GRAY_SETS


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def look_at(v, d):
    z = -v / np.linalg.norm(v)
    up = np.array([0, 0, 1.0]) if abs(z[2]) < 0.95 else np.array([0, 1.0, 0])
    y = -(up - (up @ z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    P = np.eye(4, dtype=np.float32)
    P[:3, :3] = np.stack([x, y, z])
    P[:3, 3] = [0, 0, d]
    return P


rt = runtime_for("cuda:0")
dino = Dino(a.model)
f = 600.0
W, H = 640, 480
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)
ids = model_ids(BOP, a.ds)
V = fib_sphere(a.views)
out = dict(obj_ids=np.array(ids), dirs=V.astype(np.float32))
cls_all, pat_all, pm_all, img_all, msk_all, poses_all = [], [], [], [], [], []
for o in ids:
    t0 = time.time()
    mesh, diam = load_mesh_m(BOP, a.ds, o)
    rmax = float(np.linalg.norm(mesh.vertices, axis=1).max())
    mid = rt.load_mesh_trimesh(mesh, name="obj_%06d" % o)
    d = rmax * 3.0
    P = np.stack([look_at(v, d) for v in V])
    r = 1.05 * f * rmax / np.sqrt(d * d - rmax * rmax)
    bb = np.tile(np.array([[W / 2 - r, H / 2 - r, W / 2 + r, H / 2 + r]], np.float32), (len(P), 1))
    rgb, dep = rt.render_tiles(mid, P, bb, K, H, W, 448)
    rgb = (rgb.clamp(0, 1) * 255).byte().cpu().numpy()
    m = (dep > 0).cpu().numpy()
    crops, cm = [], []
    for k in range(len(P)):
        im = rgb[k]
        if GRAY:
            im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[:, :, None], 3, 2)
        c, mm = crop_square(im, m[k], a.size)
        crops.append(c)
        cm.append(mm)
    crops = np.stack(crops)
    cm = np.stack(cm)
    cls, pat, pm = dino.feats(crops, cm)
    cls_all.append(cls)
    pat_all.append(pat)
    pm_all.append(pm)
    img_all.append(crops)
    msk_all.append(cm)
    poses_all.append(P)
    print(f"obj {o}: diam {diam*1000:.0f}mm, {len(P)} views, {time.time()-t0:.1f}s", flush=True)
np.savez(
    a.out,
    **out,
    cls=np.stack(cls_all),
    pat=np.stack(pat_all),
    pm=np.stack(pm_all),
    img=np.stack(img_all),
    msk=np.stack(msk_all),
    poses=np.stack(poses_all),
)
print("ONBOARD_DONE", a.ds, len(ids), "objects", flush=True)
