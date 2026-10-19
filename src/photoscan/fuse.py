"""Confidence-weighted fusion of photo observations onto a target voxel grid.

Each observation is a 3D point (already in the grid CRS) with a colour, a semantic
class, a per-point confidence and the photo it came from. Per-voxel evidence:

* ``support``   = sum of positive weights (class weight x seg conf x view weight x depth conf)
* ``against``   = free-space votes: a camera saw *past* this voxel (carving)
* ``views``     = distinct photos supporting the voxel
* ``confidence``= support / (support + against)

Colour is a weighted median in sRGB of building-class samples; ``colour_spread``
(weighted MAD of CIELAB lightness) flags voxels where photos disagree (lighting,
seasons, a car parked in one photo). Greyscale photos add geometry and lightness
but never hue.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .blocks import srgb_to_lab
from .grid import TargetGrid


class Cls(IntEnum):
    UNKNOWN = 0
    BUILDING = 1
    WINDOW = 2
    ROOF = 3
    GROUND = 4
    VEGETATION = 5
    TRANSIENT = 6     # vehicles, people, signs, animals
    SKY = 7
    INTERIOR = 8


# (geometry weight, colour weight)
CLASS_WEIGHTS = {
    Cls.UNKNOWN: (0.2, 0.0), Cls.BUILDING: (1.0, 1.0), Cls.WINDOW: (1.0, 0.6), Cls.ROOF: (1.0, 0.8),
    Cls.GROUND: (0.3, 0.3), Cls.VEGETATION: (0.0, 0.0), Cls.TRANSIENT: (0.0, 0.0),
    Cls.SKY: (0.0, 0.0), Cls.INTERIOR: (0.0, 0.0),
}


@dataclass
class Observations:
    enz: np.ndarray        # Nx3 grid-CRS points
    rgb: np.ndarray        # Nx3 uint8
    cls: np.ndarray        # N Cls
    conf: np.ndarray       # N in [0, 1]: seg conf x depth conf x view weight
    photo: np.ndarray      # N int photo index
    grey: np.ndarray       # N bool

    @classmethod
    def concat(cls, items):
        items = [o for o in items if len(o.enz)]
        if not items:
            z = np.empty(0)
            return cls(np.empty((0, 3)), np.empty((0, 3), np.uint8), z.astype(int), z, z.astype(int), z.astype(bool))
        return cls(*(np.concatenate([getattr(o, f) for o in items]) for f in
                     ('enz', 'rgb', 'cls', 'conf', 'photo', 'grey')))

    def __len__(self):
        return len(self.enz)


def view_weight(incidence_cos, pixels_per_metre, grey=False, blur=0.0):
    """Weight for one view of a surface: grazing angles, low resolution, blur and B&W film cost."""
    w = np.clip(incidence_cos, 0, 1) * np.clip(pixels_per_metre / 20.0, 0, 1) * np.exp(-blur)
    return w * (0.7 if grey else 1.0)


@dataclass
class VoxelGrid:
    grid: TargetGrid
    cells: np.ndarray         # Mx3 int
    support: np.ndarray
    against: np.ndarray
    views: np.ndarray
    rgb: np.ndarray           # Mx3 float (NaN when no colour sample)
    colour_spread: np.ndarray # M (CIELAB L units)
    hue_known: np.ndarray     # M bool: at least one colour photo contributed

    @property
    def confidence(self):
        return self.support / np.maximum(self.support + self.against, 1e-9)

    def select(self, min_support=0.5, min_views=1, min_confidence=0.6, max_spread=None):
        keep = (self.support >= min_support) & (self.views >= min_views) & (self.confidence >= min_confidence)
        if max_spread is not None:
            keep &= ~(self.colour_spread > max_spread)
        return keep


def grouped_weighted_median(group, value, weight, n):
    """Weighted median of ``value`` per ``group`` id in [0, n); NaN for empty groups. Vectorised."""
    out = np.full(n, np.nan)
    if not len(group):
        return out
    o = np.lexsort((value, group))
    g, v, w = group[o], value[o], weight[o]
    cw = np.cumsum(w)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    ends = np.r_[starts[1:], len(g)]
    base = np.r_[0, cw][starts]
    half = base + (cw[ends - 1] - base) / 2
    # first index in each group whose cumulative weight reaches half the group total
    pick = np.searchsorted(cw, half)
    pick = np.clip(pick, starts, ends - 1)
    out[g[starts]] = v[pick]
    return out


def fuse(obs: Observations, grid: TargetGrid, class_weights=None) -> VoxelGrid:
    cw = class_weights or CLASS_WEIGHTS
    gw = np.array([cw[Cls(c)][0] for c in range(len(Cls))])[obs.cls]
    colw = np.array([cw[Cls(c)][1] for c in range(len(Cls))])[obs.cls]
    wg = gw * obs.conf
    keep = wg > 0
    cells = grid.to_cells(obs.enz[keep])
    inside = grid.inside(cells)
    idx = np.flatnonzero(keep)[inside]
    cells = cells[inside]
    if not len(cells):
        e = np.empty(0)
        return VoxelGrid(grid, np.empty((0, 3), int), e, e, e.astype(int), np.empty((0, 3)), e, e.astype(bool))
    uniq, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = len(uniq)
    support = np.bincount(inv, wg[idx], m)
    pairs = np.unique(np.column_stack((inv, obs.photo[idx])), axis=0)
    views = np.bincount(pairs[:, 0], minlength=m)
    wc = (colw * obs.conf)[idx]
    colour = ~obs.grey[idx] & (wc > 0)
    has_col = np.bincount(inv, colour.astype(float), m) > 0
    has_any = np.bincount(inv, wc, m) > 0
    # Colour from colour photos when any exist for the voxel, else from greyscale ones.
    use = (wc > 0) & (colour | ~has_col[inv])
    rgb = np.full((m, 3), np.nan)
    for ch in range(3):
        rgb[:, ch] = grouped_weighted_median(inv[use], obs.rgb[idx][use, ch].astype(float), wc[use], m)
    L = srgb_to_lab(obs.rgb[idx].astype(float))[:, 0]
    pos = wc > 0
    med = grouped_weighted_median(inv[pos], L[pos], wc[pos], m)
    spread = grouped_weighted_median(inv[pos], np.abs(L[pos] - med[inv[pos]]), wc[pos], m)
    hue = has_col & has_any
    return VoxelGrid(grid, uniq, support, np.zeros(m), views, rgb, spread, hue)


def carve(vox: VoxelGrid, cameras, depths, margin=1.0, weight=0.5):
    """Free-space votes: if a camera observed a surface ``margin`` m *behind* a voxel along
    the same pixel ray, that camera saw through it, so the voxel is likely a transient
    (tree, car, misplaced depth). ``cameras``/``depths`` are grid-CRS cameras and depth maps."""
    centres = vox.grid.cell_centres(vox.cells)
    against = vox.against.copy()
    for cam, depth in zip(cameras, depths):
        uv, z = cam.project(centres)
        ok = cam.visible(uv, z)
        h, w = depth.shape
        r = (uv[ok, 1] * h / cam.height).astype(int)
        c = (uv[ok, 0] * w / cam.width).astype(int)
        d = depth[r, c]
        through = np.isfinite(d) & (d > z[ok] + margin)
        against[np.flatnonzero(ok)[through]] += weight
    vox.against = against
    return vox
