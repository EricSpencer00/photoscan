"""NAIP orthophotos (USDA, public domain) resampled onto a TargetGrid.

Read through Microsoft Planetary Computer's open STAC API and anonymous SAS tokens;
only the windows needed are fetched (COG range reads). Output per year: RGB and NIR
averaged over each 1 m cell, so roofs get a measured colour and NDVI separates
vegetation. NAIP is not true-ortho: tall buildings lean away from the image centre,
so roof colour is sampled from footprints eroded inward (see ``building_colours``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import requests

STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
TOKEN = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/naip'


def items(bbox_lonlat, year=None):
    body = {'collections': ['naip'], 'bbox': list(bbox_lonlat), 'limit': 100}
    if year:
        body['datetime'] = f'{year}-01-01/{year}-12-31'
    feats = requests.post(STAC, json=body, timeout=60).json()['features']
    return sorted(feats, key=lambda f: f['properties']['datetime'])


def resample(grid, year, out_path, bbox_lonlat=None):
    """Average NAIP for ``year`` onto ``grid`` -> npz with rgb (depth x width x 3 uint8), nir, valid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject
    from pyproj import Transformer
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    if bbox_lonlat is None:
        w, s, e, n = grid.bounds
        to = Transformer.from_crs(grid.crs, 4326, always_xy=True)
        lo, la = to.transform([w, e, w, e], [s, s, n, n])
        bbox_lonlat = (min(lo), min(la), max(lo), max(la))
    feats = [f for f in items(bbox_lonlat, year)]
    if not feats:
        raise ValueError(f'No NAIP for {year}')
    token = requests.get(TOKEN, timeout=60).json()['token']
    dst_t = from_origin(grid.west, grid.north, grid.cell, grid.cell)
    acc = np.zeros((4, grid.depth, grid.width), np.float64)
    cnt = np.zeros((grid.depth, grid.width), np.float64)
    for f in feats:
        href = f['assets']['image']['href'] + '?' + token
        with rasterio.open(href) as src:
            dst = np.zeros((src.count, grid.depth, grid.width), np.float32)
            for b in range(src.count):
                reproject(rasterio.band(src, b + 1), dst[b], dst_transform=dst_t, dst_crs=grid.crs,
                          resampling=Resampling.average, dst_nodata=0)
        valid = dst[:3].sum(0) > 0
        acc[:, valid] += dst[:4, valid] if dst.shape[0] >= 4 else np.r_[dst[:3], np.zeros((1,) + dst.shape[1:])][:, valid]
        cnt[valid] += 1
    with np.errstate(invalid='ignore'):
        img = acc / cnt
    np.savez_compressed(out_path, rgb=np.nan_to_num(img[:3]).transpose(1, 2, 0).round().astype(np.uint8),
                        nir=np.nan_to_num(img[3]).round().astype(np.uint8), valid=cnt > 0,
                        source=np.array([f['id'] for f in feats]), year=year)
    return out_path


def building_colours(rgb, valid, labels, ids, erode=1):
    """Robust roof colour per building id: median over footprint cells eroded by ``erode`` cells
    (removes lean/edge mixing with walls, shadows, trees). Returns {id: (r, g, b, n_cells)}."""
    from scipy import ndimage as ndi
    lab = labels.copy()
    if erode:
        inner = ndi.grey_erosion(lab, size=2 * erode + 1)
        lab = np.where(inner == lab, lab, 0)
    m = (lab > 0) & valid
    key, px = lab[m], rgb[m].astype(np.float64)
    out = {}
    if not len(key):
        return out
    o = np.argsort(key, kind='stable')
    key, px = key[o], px[o]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    ends = np.r_[starts[1:], len(key)]
    for a, b in zip(starts, ends):
        out[int(key[a])] = (*np.median(px[a:b], axis=0).round().astype(int).tolist(), int(b - a))
    return out
