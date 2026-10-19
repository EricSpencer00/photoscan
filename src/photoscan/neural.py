"""The two places a neural network earns its keep here: segmentation and depth.

Both run locally on PyTorch (MPS on Apple Silicon). Weights come from the
Hugging Face Hub and are cached under ``PHOTOSCAN_CACHE`` (default
``~/.cache/photoscan/hf``). Network outputs are never treated as metric truth:
depth is *relative* until it is fitted to SfM points or LiDAR, and segmentation
only sets fusion weights.

Imports of torch are lazy so the classical core works without it. Do not import
this module in the same process as pycolmap on macOS (two OpenMP runtimes).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fuse import Cls

CACHE = Path(os.environ.get('PHOTOSCAN_CACHE', Path.home() / '.cache' / 'photoscan'))
SEG_MODEL = 'facebook/mask2former-swin-large-ade-semantic'
DEPTH_MODEL = 'depth-anything/Depth-Anything-V2-Large-hf'

# ADE20K label substrings -> photoscan classes. Order matters (first match wins).
ADE_MAP = [
    (('windowpane', 'window', 'door', 'glass'), Cls.WINDOW),
    (('roof', 'dome', 'tower', 'skyscraper', 'steeple'), Cls.ROOF),
    # ADE20K 'wall' is mostly interior walls (and garden walls); facades are 'building'.
    (('ceiling', 'floor', 'bed', 'chair', 'table', 'cabinet', 'lamp', 'shelf', 'sofa', 'curtain', 'pew',
      'chandelier', 'wall'), Cls.INTERIOR),
    (('building', 'house', 'column', 'castle', 'church', 'balcony', 'awning', 'stairs', 'railing'), Cls.BUILDING),
    (('road', 'sidewalk', 'earth', 'ground', 'path', 'grass', 'field', 'sand', 'runway', 'step'), Cls.GROUND),
    (('tree', 'plant', 'palm', 'flower', 'bush'), Cls.VEGETATION),
    (('car', 'person', 'bus', 'truck', 'van', 'bicycle', 'minibike', 'boat', 'animal', 'signboard', 'traffic',
      'streetlight', 'pole', 'flag', 'fence', 'bench', 'umbrella', 'tent', 'sculpture', 'fountain', 'poster'), Cls.TRANSIENT),
    (('sky', 'cloud'), Cls.SKY),
]


def _device():
    import torch
    return 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'


@lru_cache(1)
def _seg():
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    proc = AutoImageProcessor.from_pretrained(SEG_MODEL, cache_dir=CACHE / 'hf')
    model = Mask2FormerForUniversalSegmentation.from_pretrained(SEG_MODEL, cache_dir=CACHE / 'hf').to(_device()).eval()
    lut = np.zeros(len(model.config.id2label), np.int64)
    for i, name in model.config.id2label.items():
        for keys, cls in ADE_MAP:
            if any(k in name.lower() for k in keys):
                lut[int(i)] = cls
                break
    return proc, model, lut


def segment(image) -> tuple[np.ndarray, np.ndarray]:
    """PIL image -> (class map HxW of Cls, confidence HxW in [0, 1])."""
    import torch
    proc, model, lut = _seg()
    inputs = proc(images=image.convert('RGB'), return_tensors='pt').to(_device())
    with torch.no_grad():
        out = model(**inputs)
    # Per-pixel class probabilities: softmax(class logits) weighted by sigmoid(mask logits).
    cls_p = out.class_queries_logits.softmax(-1)[..., :-1]           # B Q C
    masks = out.masks_queries_logits.sigmoid()                         # B Q h w
    seg = torch.einsum('bqc,bqhw->bchw', cls_p, masks)
    seg = torch.nn.functional.interpolate(seg, size=image.size[::-1], mode='bilinear', align_corners=False)[0]
    prob = seg / seg.sum(0, keepdim=True).clamp_min(1e-6)
    conf, label = prob.max(0)
    return lut[label.cpu().numpy()], conf.float().cpu().numpy()


@lru_cache(1)
def _depth():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL, cache_dir=CACHE / 'hf')
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, cache_dir=CACHE / 'hf').to(_device()).eval()
    return proc, model


def relative_depth(image) -> np.ndarray:
    """PIL image -> relative inverse depth (disparity-like, larger = nearer), HxW at image size.

    Depth Anything V2 (relative) is affine-invariant in inverse depth, so metric depth is
    ``1 / (a * disp + b)`` with (a, b) fitted to known points: see ``fit_inverse_depth``.
    """
    import torch
    proc, model = _depth()
    inputs = proc(images=image.convert('RGB'), return_tensors='pt').to(_device())
    with torch.no_grad():
        pred = model(**inputs).predicted_depth[None]
    pred = torch.nn.functional.interpolate(pred, size=image.size[::-1], mode='bicubic', align_corners=False)
    return pred[0, 0].float().cpu().numpy()


def fit_inverse_depth(disp, rows, cols, metric_depth, iters=200, thresh=0.1, seed=0):
    """RANSAC fit of ``1/depth = a * disp + b`` to sparse metric (or SfM-scale) depths.

    Returns (a, b, inlier_fraction, relative residual median). Robust to wrong SfM
    points on trees/cars that slipped through segmentation.
    """
    x = disp[rows, cols].astype(float)
    y = 1.0 / np.asarray(metric_depth, float)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[ok], y[ok]
    if len(x) < 8:
        raise ValueError('Too few anchor depths to fit monocular depth')
    rng = np.random.default_rng(seed)
    best, best_in = None, None
    for _ in range(iters):
        i, j = rng.choice(len(x), 2, replace=False)
        if x[i] == x[j]:
            continue
        a = (y[i] - y[j]) / (x[i] - x[j]); b = y[i] - a * x[i]
        rel = np.abs(a * x + b - y) / y
        inl = rel < thresh
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (a, b), inl
    if best_in is None or best_in.sum() < 8:
        raise ValueError('Monocular depth fit found no consistent inlier set')
    A = np.column_stack((x[best_in], np.ones(best_in.sum())))
    a, b = np.linalg.lstsq(A, y[best_in], rcond=None)[0]
    rel = np.abs(a * x + b - y) / y
    return float(a), float(b), float(best_in.mean()), float(np.median(rel))


def metric_depth(disp, a, b, max_depth=500.0):
    inv = a * disp + b
    with np.errstate(divide='ignore'):
        d = np.where(inv > 1.0 / max_depth, 1.0 / inv, np.nan)
    return d
