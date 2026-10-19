"""Compare reconstructed geometry against LiDAR. Every number is in metres."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .grid import TargetGrid
from .lidar import top_raster, voxelize


def point_metrics(pred, ref, thresholds=(0.25, 0.5, 1.0)):
    """Accuracy (pred->ref) and completeness (ref->pred) nearest-neighbour distances."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    acc, _ = cKDTree(ref).query(pred, workers=-1)
    comp, _ = cKDTree(pred).query(ref, workers=-1)
    out = {'pred_points': len(pred), 'ref_points': len(ref),
           'accuracy_median_m': float(np.median(acc)), 'accuracy_rmse_m': float(np.sqrt((acc ** 2).mean())),
           'accuracy_p90_m': float(np.percentile(acc, 90)),
           'completeness_median_m': float(np.median(comp)), 'completeness_p90_m': float(np.percentile(comp, 90)),
           'chamfer_m': float((acc.mean() + comp.mean()) / 2)}
    for t in thresholds:
        p, r = (acc <= t).mean(), (comp <= t).mean()
        out[f'precision@{t}m'] = float(p)
        out[f'recall@{t}m'] = float(r)
        out[f'fscore@{t}m'] = float(2 * p * r / max(p + r, 1e-9))
    return out


def raster_metrics(pred, ref, mask=None):
    """Height-raster error over cells where both exist (and inside ``mask``)."""
    ok = np.isfinite(pred) & np.isfinite(ref)
    if mask is not None:
        ok &= mask
    d = pred[ok] - ref[ok]
    if not len(d):
        return {'cells': 0}
    return {'cells': int(ok.sum()), 'ref_cells': int((np.isfinite(ref) & (mask if mask is not None else True)).sum()),
            'bias_m': float(d.mean()), 'mae_m': float(np.abs(d).mean()), 'rmse_m': float(np.sqrt((d ** 2).mean())),
            'p95_abs_m': float(np.percentile(np.abs(d), 95))}


def voxel_iou(pred_cells, ref_cells):
    a = {tuple(c) for c in np.asarray(pred_cells)}
    b = {tuple(c) for c in np.asarray(ref_cells)}
    inter = len(a & b)
    return {'iou': inter / max(len(a | b), 1), 'pred_voxels': len(a), 'ref_voxels': len(b),
            'intersection': inter}


def evaluate(pred_enz, ref_enz, grid: TargetGrid, mask=None):
    """Full report: point distances, 1 m voxel IoU (and with 1-cell tolerance), roof raster error."""
    pv, rv = voxelize(pred_enz, grid), voxelize(ref_enz, grid)
    dil = np.unique((rv[:, None, :] + np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1)
                                                 for k in (-1, 0, 1)])[None]).reshape(-1, 3), axis=0)
    tol = voxel_iou(pv, rv)
    within = {tuple(c) for c in dil}
    tol['pred_within_1_cell'] = float(np.mean([tuple(c) in within for c in pv])) if len(pv) else 0.0
    return {'points': point_metrics(pred_enz, ref_enz), 'voxels_1m': tol,
            'roof_raster_1m': raster_metrics(top_raster(pred_enz, grid), top_raster(ref_enz, grid), mask)}
