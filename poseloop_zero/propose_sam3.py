"""SAM 3 proposals for one Classic-Core dataset (own detector, stage 1).
Promptable concept segmentation with generic noun phrases; one vision pass per image, one text pass per prompt.
usage: propose_sam3.py ds out.jsonl [--prompts object,...] [--thr 0.05] [--limit N] [--eval]"""

from paths import BOP_DIR
import argparse
import json
import os
import sys
import time
import glob
import numpy as np
import torch
import cv2
from pycocotools import mask as mu

ap = argparse.ArgumentParser()
ap.add_argument("ds")
ap.add_argument("out")
ap.add_argument("--prompts", default="object")
ap.add_argument("--thr", type=float, default=0.05)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--stride", type=int, default=1)
a = ap.parse_args()

from transformers import Sam3Model, Sam3Processor

BC = BOP_DIR + "/" + a.ds
T = json.load(open(BC + "/test_targets_bop19.json"))
ims = sorted({(t["scene_id"], t["im_id"]) for t in T})[:: a.stride]
ims = ims[: a.limit] if a.limit else ims
testdir = [d for d in glob.glob(BC + "/test*") if os.path.isdir(d)][0]


def img_path(s, i):
    for sub in ("rgb", "gray"):
        for ext in ("png", "jpg", "tif"):
            p = f"{testdir}/{s:06d}/{sub}/{i:06d}.{ext}"
            if os.path.exists(p):
                return p
    raise FileNotFoundError((s, i))


dev = "cuda:0"
model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to(dev).eval()
proc = Sam3Processor.from_pretrained("facebook/sam3")
prompts = a.prompts.split(",")
out = open(a.out, "w")
T0 = time.time()
for n, (s, i) in enumerate(ims):
    im = cv2.imread(img_path(s, i), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    H, W = im.shape[:2]
    t0 = time.time()
    inp = proc(images=im, return_tensors="pt").to(dev)
    with torch.no_grad():
        ve = model.get_vision_features(pixel_values=inp.pixel_values.to(torch.bfloat16))
        for p in prompts:
            ti = proc(text=p, return_tensors="pt").to(dev)
            o = model(vision_embeds=ve, input_ids=ti.input_ids, attention_mask=ti.attention_mask)
            r = proc.post_process_instance_segmentation(o, threshold=a.thr, mask_threshold=0.5, target_sizes=[(H, W)])[
                0
            ]
            for m, sc in zip(r["masks"].cpu().numpy().astype(np.uint8), r["scores"].float().cpu().numpy()):
                if m.sum() < 16:
                    continue
                rle = mu.encode(np.asfortranarray(m))
                rle["counts"] = rle["counts"].decode()
                out.write(
                    json.dumps(
                        dict(
                            scene_id=s,
                            image_id=i,
                            prompt=p,
                            score=round(float(sc), 4),
                            bbox=[float(x) for x in mu.toBbox(rle)],
                            segmentation=rle,
                        )
                    )
                    + "\n"
                )
    torch.cuda.synchronize()
    dt = time.time() - t0
    out.write(json.dumps(dict(scene_id=s, image_id=i, prompt="__time__", time=round(dt, 3))) + "\n")
    if n % 20 == 0:
        print(f"{n+1}/{len(ims)} scene {s} im {i}: {dt:.2f}s", flush=True)
print("SAM3_PROPS_DONE", len(ims), "images %.2fs/img" % ((time.time() - T0) / max(1, len(ims))), flush=True)
