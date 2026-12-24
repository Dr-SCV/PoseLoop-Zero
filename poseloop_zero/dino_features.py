"""Shared helpers: square crops around a mask and DINOv3 descriptors (CLS + masked patch tokens)."""

import numpy as np
import torch
import cv2

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_square(img, mask, size, pad=0.05, bg=0):
    """Crop the mask's bounding square (with a small margin), black background outside the mask, resize to size."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size, 3), np.uint8), np.zeros((size, size), bool)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * (1 + 2 * pad) / 2
    M = np.array(
        [[size / (2 * s), 0, size / 2 - cx * size / (2 * s)], [0, size / (2 * s), size / 2 - cy * size / (2 * s)]],
        np.float32,
    )
    im = img.copy()
    im[~mask.astype(bool)] = bg
    c = cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(bg, bg, bg))
    mm = cv2.warpAffine(mask.astype(np.uint8), M, (size, size), flags=cv2.INTER_NEAREST) > 0
    return c, mm


class Dino:
    def __init__(self, name, device="cuda:0"):
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16).to(device).eval()
        self.dev = device
        self.p = self.m.config.patch_size
        self.nreg = getattr(self.m.config, "num_register_tokens", 0)

    @torch.no_grad()
    def feats(self, crops, masks, bs=64):
        """crops (N,S,S,3) uint8 RGB, masks (N,S,S) bool -> cls (N,C) fp16 L2-normed, patch (N,g*g,C) fp16 L2-normed,
        patch mask (N,g*g) bool"""
        cls_l, pat_l, pm_l = [], [], []
        for i in range(0, len(crops), bs):
            x = (crops[i : i + bs].astype(np.float32) / 255 - MEAN) / STD
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev, torch.bfloat16)
            o = self.m(pixel_values=x)
            h = o.last_hidden_state.float()
            g = x.shape[-1] // self.p
            cls = torch.nn.functional.normalize(o.pooler_output.float(), dim=-1)
            pat = torch.nn.functional.normalize(h[:, 1 + self.nreg :], dim=-1)
            mk = torch.from_numpy(masks[i : i + bs].astype(np.float32))[:, None]
            pm = torch.nn.functional.avg_pool2d(mk, self.p).flatten(1) > 0.5
            cls_l.append(cls.half().cpu())
            pat_l.append(pat.half().cpu())
            pm_l.append(pm)
        return torch.cat(cls_l).numpy(), torch.cat(pat_l).numpy(), torch.cat(pm_l).numpy()
