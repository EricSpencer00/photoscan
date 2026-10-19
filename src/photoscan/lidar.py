"""LiDAR reference points: USGS Entwine Point Tile (EPT) crops and voxelisation.

Ported from EarthCraft ``ept_buildings.py`` / ``point_geometry.py``. Every octree
level that intersects the query is read (no downsampling), every node is cached
with its SHA-256, and points keep their provider classification (2 ground,
6 building, 1 unclassified, 3-5 vegetation).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import laspy
import numpy as np
import requests
from pyproj import Transformer

from .grid import TargetGrid

EPT_BASE = 'https://usgs-lidar-public.s3.amazonaws.com/'
COOK_2017 = 'USGS_LPC_IL_4County_Cook_2017_LAS_2019'
GROUND, BUILDING = 2, 6
VEGETATION = (3, 4, 5)


def _cached(url, path: Path, limit=128 * 2**20):
    if not path.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        if len(r.content) > limit:
            raise ValueError(f'{url} exceeds {limit} bytes')
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.part')
        tmp.write_bytes(r.content)
        tmp.rename(path)
    return path


def node_bounds(bounds, key):
    depth, x, y, z = map(int, key.split('-'))
    if not 0 <= depth <= 30 or any(v < 0 or v >= 2**depth for v in (x, y, z)):
        raise ValueError('Invalid EPT octree address')
    step = (np.asarray(bounds[3:]) - bounds[:3]) / 2**depth
    lower = np.asarray(bounds[:3]) + step * np.array([x, y, z])
    return [*lower, *(lower + step)]


def overlaps(b, q):
    return not (b[3] < q[0] or b[0] > q[2] or b[4] < q[1] or b[1] > q[3])


def ept_crop(grid: TargetGrid, cache, project=COOK_2017, classes=(1, 2, 6), max_nodes=1024, workers=4):
    """Return (enz Nx3 in grid CRS, classification N, manifest dict) for the grid's footprint."""
    cache = Path(cache) / project
    base = EPT_BASE + project
    meta = json.loads(_cached(base + '/ept.json', cache / 'ept.json').read_text())
    if meta['dataType'] != 'laszip' or meta['hierarchyType'] != 'json':
        raise ValueError('Only LAZ/JSON EPT is supported')
    native = meta['srs']['wkt']
    fwd = Transformer.from_crs(grid.crs, native, always_xy=True)
    inv = Transformer.from_crs(native, grid.crs, always_xy=True)
    w, s, e, n = grid.bounds
    xx, yy = fwd.transform([w, e, w, e], [n, n, s, s])
    query = [min(xx) - 2, min(yy) - 2, max(xx) + 2, max(yy) + 2]
    nodes, seen = {}, set()

    def walk(key):
        if key in seen or len(seen) > 4096:
            raise ValueError('EPT hierarchy loop or budget exceeded')
        seen.add(key)
        table = json.loads(_cached(f'{base}/ept-hierarchy/{key}.json', cache / 'hierarchy' / f'{key}.json').read_text())
        for addr, count in table.items():
            if not overlaps(node_bounds(meta['bounds'], addr), query):
                continue
            if count == -1:
                walk(addr)
            elif count > 0:
                nodes[addr] = count
                if len(nodes) > max_nodes:
                    raise ValueError('EPT crop exceeds node budget; refusing to downsample')
    walk('0-0-0-0')

    def fetch(key):
        return key, _cached(f'{base}/ept-data/{key}.laz', cache / 'data' / f'{key}.laz')

    pieces, labels, assets = [], [], []
    with ThreadPoolExecutor(workers) as pool:
        for key, path in pool.map(fetch, sorted(nodes)):
            las = laspy.read(path)
            if len(las) != nodes[key]:
                raise ValueError(f'EPT node {key} count differs from hierarchy')
            cls = np.asarray(las.classification)
            keep = (np.asarray(las.withheld) == 0) & np.isin(cls, classes)
            x, y = inv.transform(np.asarray(las.x)[keep], np.asarray(las.y)[keep])
            enz = np.column_stack((x, y, np.asarray(las.z)[keep]))
            inside = (enz[:, 0] >= w) & (enz[:, 0] < e) & (enz[:, 1] > s) & (enz[:, 1] <= n)
            pieces.append(enz[inside]); labels.append(cls[keep][inside])
            assets.append({'key': key, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'points': nodes[key]})
    enz = np.concatenate(pieces) if pieces else np.empty((0, 3))
    cls = np.concatenate(labels) if labels else np.empty(0, np.uint8)
    manifest = {'source': base, 'grid': grid.to_dict(), 'classes': list(classes), 'points': len(enz),
                'nodes': assets, 'downsampling': False,
                'vertical': 'EPT Z as published (NAVD88 metres for this project)'}
    return enz, cls, manifest


def load_points(path, crs_from=None, grid: TargetGrid | None = None):
    """Load an ``.npz`` with ``xyz`` (+ optional ``classification``), optionally reprojecting."""
    d = np.load(path)
    xyz = d['xyz'].astype(float)
    cls = d['classification'] if 'classification' in d else np.zeros(len(xyz), np.uint8)
    if 'withheld' in d:
        keep = d['withheld'] == 0
        xyz, cls = xyz[keep], cls[keep]
    if crs_from is not None and grid is not None:
        x, y = grid.transformer_from(crs_from).transform(xyz[:, 0], xyz[:, 1])
        xyz = np.column_stack((x, y, xyz[:, 2]))
    return xyz, cls


def voxelize(enz, grid: TargetGrid, clip=True):
    """Observed occupancy only: floor points into cells. No extrusion or gap filling."""
    cells = grid.to_cells(enz)
    if clip:
        cells = cells[grid.inside(cells)]
    elif len(cells) and not grid.inside(cells).all():
        raise ValueError('Point outside grid')
    return np.unique(cells, axis=0)


def ground_raster(enz, cls, grid: TargetGrid):
    """Per-column median ground elevation (NaN where no ground return)."""
    g = enz[cls == GROUND]
    return _column_stat(g, grid, np.median)


def top_raster(enz, grid: TargetGrid):
    """Per-column 98th-percentile elevation: a roof/height surface robust to stray returns."""
    return _column_stat(enz, grid, lambda v: np.percentile(v, 98))


def _column_stat(enz, grid, fn):
    out = np.full((grid.depth, grid.width), np.nan)
    if not len(enz):
        return out
    c = grid.to_cells(enz)
    ok = grid.inside(c)
    c, z = c[ok], enz[ok, 2]
    key = c[:, 2] * grid.width + c[:, 0]
    order = np.argsort(key, kind='stable')
    key, z = key[order], z[order]
    split = np.flatnonzero(np.diff(key)) + 1
    for k, vals in zip(key[np.r_[0, split]], np.split(z, split)):
        out[k // grid.width, k % grid.width] = fn(vals)
    return out
