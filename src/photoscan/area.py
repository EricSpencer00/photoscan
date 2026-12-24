"""Area-scale LiDAR products for a whole world grid, built tile by tile and resumable.

For every 1 m column of a TargetGrid this produces:

* ``ground``  median elevation of class-2 returns (NaN where none, e.g. under roofs)
* ``top``     98th-percentile elevation of all non-ground, non-noise returns
* ``bld``     98th-percentile elevation of non-ground returns inside a building label
              (all classes: the provider labels some masonry as vegetation)
* ``base``    lowest non-ground return inside a building label (eaves, overhangs, canopies)
* ``roof``    as ``bld`` but excluding vegetation classes (trees overhanging roofs)
* ``vegfrac`` fraction of in-building non-ground returns labelled vegetation
* ``nb``      non-ground returns inside a footprint (support for 'measured')
* ``ng``      ground returns per column (ground seen under an overhang/canopy)
* ``canopy``  98th-percentile of vegetation classes 3-5 outside building labels
* ``n``       returns per column

Tiles are written as ``tile-<i>-<j>.npz`` and skipped when present, so a killed job
resumes where it stopped. ``assemble`` stitches tiles into full-grid rasters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .grid import TargetGrid
from .lidar import ept_crop, COOK_2017

NOISE = (7, 18)
VEG = (3, 4, 5)
ALL_CLASSES = (1, 2, 3, 4, 5, 6, 9, 10, 11, 13, 14, 15, 17, 19, 20)
FIELDS = ('ground', 'top', 'bld', 'roof', 'vegfrac', 'base', 'canopy', 'n', 'ng', 'nb')


def tile_grid(grid: TargetGrid, i, j, size=256) -> TargetGrid:
    w = min(size, grid.width - i * size)
    d = min(size, grid.depth - j * size)
    return TargetGrid(grid.crs, grid.west + i * size * grid.cell, grid.north - j * size * grid.cell, w, d,
                      grid.cell, grid.y_offset, grid.y_round)


def tiles(grid: TargetGrid, size=256):
    return [(i, j) for j in range(-(-grid.depth // size)) for i in range(-(-grid.width // size))]


def _stat(key, z, n_cells, q):
    """Per-key nearest-rank percentile ``q`` (0-100) of ``z``, or the minimum when q == 'min'."""
    out = np.full(n_cells, np.nan)
    if not len(z):
        return out
    order = np.lexsort((z, key))
    kk, zz = key[order], z[order]
    starts = np.r_[0, np.flatnonzero(np.diff(kk)) + 1]
    ends = np.r_[starts[1:], len(kk)]
    idx = starts if q == 'min' else starts + np.floor((ends - starts - 1) * q / 100).astype(int)
    out[kk[starts]] = zz[idx]
    return out


def column_rasters(enz, cls, tg: TargetGrid, labels=None):
    """Per-column rasters for one tile. ``labels`` (depth x width int, 0 = no building)."""
    c = tg.to_cells(enz)
    ok = tg.inside(c) & ~np.isin(cls, NOISE)
    c, z, cls = c[ok], enz[ok, 2], cls[ok]
    key = c[:, 2] * tg.width + c[:, 0]
    n = tg.width * tg.depth
    inb = labels.ravel()[key] > 0 if labels is not None else np.zeros(len(key), bool)
    g = cls == 2
    ng = ~g
    veg = np.isin(cls, VEG)
    out = {
        'ground': _stat(key[g], z[g], n, 50),
        'top': _stat(key[ng], z[ng], n, 98),
        'bld': _stat(key[ng & inb], z[ng & inb], n, 98),
        'roof': _stat(key[ng & inb & ~veg], z[ng & inb & ~veg], n, 98),
        'vegfrac': np.bincount(key[ng & inb], veg[ng & inb].astype(float), n) /
                   np.maximum(np.bincount(key[ng & inb], minlength=n), 1),
        'ng': np.bincount(key[g], minlength=n).astype(np.float64),
        'nb': np.bincount(key[ng & inb], minlength=n).astype(np.float64),   # in-footprint non-ground support
        'base': _stat(key[ng & inb], z[ng & inb], n, 'min'),
        'canopy': _stat(key[veg & ~inb], z[veg & ~inb], n, 98),
        'n': np.bincount(key, minlength=n).astype(np.float64),
    }
    return {k: v.reshape(tg.depth, tg.width).astype(np.float32) for k, v in out.items()}


def run_tile(grid: TargetGrid, i, j, out_dir, labels=None, cache='~/.cache/photoscan/ept', size=256,
             project=COOK_2017, admit=None, max_bytes=None):
    out = Path(out_dir) / f'tile-{i}-{j}.npz'
    if out.exists():
        return 'skip'
    tg = tile_grid(grid, i, j, size)
    enz, cls, manifest = ept_crop(tg, Path(cache).expanduser(), project, classes=ALL_CLASSES,
                                  admit=admit, max_bytes=max_bytes)
    lab = None
    if labels is not None:   # labels indexed [z, x] (row = south index)
        lab = labels[j * size:j * size + tg.depth, i * size:i * size + tg.width]
    r = column_rasters(enz, cls, tg, lab)
    tmp = out.with_suffix('.part.npz')
    np.savez_compressed(tmp, **r, nodes=json.dumps([a['key'] for a in manifest['nodes']]),
                        node_sha256=json.dumps({a['key']: a['sha256'] for a in manifest['nodes']}),
                        points=len(enz))
    tmp.rename(out)
    return len(enz)


def assemble(grid: TargetGrid, tile_dir, size=256):
    tile_dir = Path(tile_dir)
    full = {k: np.full((grid.depth, grid.width), np.nan, np.float32) for k in FIELDS}
    missing = []
    for i, j in tiles(grid, size):
        p = tile_dir / f'tile-{i}-{j}.npz'
        if not p.exists():
            missing.append((i, j)); continue
        d = np.load(p)
        tg = tile_grid(grid, i, j, size)
        for k in FIELDS:
            if k not in d.files:        # tiles cached before a field existed
                continue
            full[k][j * size:j * size + tg.depth, i * size:i * size + tg.width] = d[k]
    return full, missing
