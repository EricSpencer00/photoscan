"""Façade (wall) voxels and their colour from anchored photos.

Walls come from geometry we trust: the footprint edge (worldgen labels) extruded from the
building's ground to the LiDAR roof of that column. Photos never move a wall; they only
colour it. Each wall voxel is projected into every anchored camera that faces it, with a
z-buffer over all nearby wall faces, so a voxel is coloured only by photos that actually
see it. Segmentation picks the material: building pixels give wall colour, window pixels
mark glazing; trees, cars, people and sky are skipped.
"""
from __future__ import annotations

import numpy as np

from .fuse import Cls

DIRS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])   # (dx, dz) east, west, south, north


def wall_faces(lab, roofY, groundY_by_id, ids=None):
    """Exposed wall voxels. Returns dict of arrays: x, y, z (cell), nx, nz (outward normal), bid.

    A footprint cell's side is exposed when the neighbour is not a building (party walls
    between touching buildings are hidden and get no colour)."""
    Z, X = lab.shape
    sel = lab > 0 if ids is None else np.isin(lab, list(ids))
    pad = np.pad(lab, 1)
    gmap = np.full(int(lab.max()) + 1, -1, np.int64)
    for k, v in groundY_by_id.items():
        if 0 <= int(k) < len(gmap):
            gmap[int(k)] = v
    parts = []
    for dx, dz in DIRS:
        nb = pad[1 + dz:1 + dz + Z, 1 + dx:1 + dx + X]
        z, x = np.nonzero(sel & (nb == 0) & (roofY >= 0))
        b = lab[z, x]
        g, top = gmap[b], roofY[z, x].astype(np.int64)
        ok = (g >= 0) & (top > g)
        z, x, b, g, top = z[ok], x[ok], b[ok], g[ok], top[ok]
        n = top - g
        rep = lambda a: np.repeat(a, n)
        start = np.repeat(np.cumsum(n) - n, n)
        y = rep(g + 1) + (np.arange(n.sum()) - start)
        parts.append((rep(x), y, rep(z), np.full(n.sum(), dx), np.full(n.sum(), dz), rep(b)))
    cat = lambda i, t: np.concatenate([p[i] for p in parts]).astype(t)
    return {'x': cat(0, np.int32), 'y': cat(1, np.int32), 'z': cat(2, np.int32),
            'nx': cat(3, np.int8), 'nz': cat(4, np.int8), 'bid': cat(5, np.int32)}


def face_points(faces, grid):
    """World (grid CRS east/north/elev) centre of each voxel's exposed face, and outward normals."""
    x = grid.west + (faces['x'] + 0.5 + 0.5 * faces['nx']) * grid.cell
    n = grid.north - (faces['z'] + 0.5 + 0.5 * faces['nz']) * grid.cell
    e = (faces['y'] + 0.5) * grid.cell - grid.y_offset
    normal = np.column_stack((faces['nx'], -faces['nz'], np.zeros(len(x))))
    return np.column_stack((x, n, e)), normal


class FaceColours:
    """Weighted colour accumulator per wall voxel across photos."""

    def __init__(self, n):
        self.w = np.zeros(n); self.rgb = np.zeros((n, 3)); self.win = np.zeros(n); self.views = np.zeros(n, int)
        self.grey = np.zeros(n)

    def add(self, cam, image_rgb, cls, conf, pts, normals, grey=False, max_range=120.0, min_cos=0.25):
        from .camera import zbuffer_visible
        c = cam.centre
        v = c - pts
        dist = np.linalg.norm(v, axis=1)
        cos = (normals * v).sum(1) / np.maximum(dist, 1e-9)
        cand = np.flatnonzero((cos > min_cos) & (dist < max_range))
        if not len(cand):
            return 0
        vis = zbuffer_visible(cam, pts[cand], tolerance=0.75, downsample=2)
        cand = cand[vis]
        uv, _ = cam.project(pts[cand])
        h, w = cls.shape
        r = np.clip((uv[:, 1] * h / cam.height).astype(int), 0, h - 1)
        q = np.clip((uv[:, 0] * w / cam.width).astype(int), 0, w - 1)
        k = cls[r, q]
        good = np.isin(k, (Cls.BUILDING, Cls.WINDOW, Cls.ROOF))
        cand, r, q, k = cand[good], r[good], q[good], k[good]
        wt = cos[cand] * conf[r, q] * np.clip(20.0 / np.maximum(dist[cand], 1), 0.2, 1)
        if grey:
            self.grey[cand] += wt                    # lightness only; never sets hue
        else:
            self.rgb[cand] += image_rgb[r, q] * wt[:, None]
            self.w[cand] += wt
        self.win[cand] += wt * (k == Cls.WINDOW)
        self.views[cand] += 1
        return len(cand)

    def result(self, min_w=0.05):
        ok = self.w > min_w
        rgb = np.full((len(self.w), 3), np.nan)
        rgb[ok] = self.rgb[ok] / self.w[ok, None]
        total = self.w + self.grey
        window = np.where(total > 0, self.win / np.maximum(total, 1e-9), np.nan)
        return rgb, window, ok
