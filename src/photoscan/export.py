"""Outputs both projects consume: voxel set + block IDs, height raster, manifest.

Layout of an export directory::

    voxels.npz      cells (Mx3 int, grid x/y/z), block (M str), confidence, views, rgb, inferred
    heights.npz     top (depth x width, metres, NaN = unobserved), ground, grid json
    manifest.json   grid, transforms, residuals, photo attributions, evaluation, limits

Cells are on the caller's TargetGrid, so loyola-timelapse places ``cells`` directly
as Minecraft X/Y/Z and EarthCraft does the same in its world-local frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .blocks import quantise, normalise
from .fuse import VoxelGrid
from .lidar import top_raster


def block_ids(vox: VoxelGrid, keep, default='minecraft:stone_bricks', white_balance=True):
    rgb = vox.rgb[keep]
    have = np.isfinite(rgb).all(1)
    names = np.full(keep.sum(), default, dtype=object)
    if have.any():
        col = normalise(rgb[have]) if white_balance else rgb[have]
        names[have], _ = quantise(col, greyscale=~vox.hue_known[keep][have])
    return names


def write(dest, vox: VoxelGrid, keep, manifest: dict, default_block='minecraft:stone_bricks', overwrite=False):
    dest = Path(dest)
    if (dest / 'manifest.json').exists() and not overwrite:
        raise FileExistsError(f'{dest} already holds an export')
    dest.mkdir(parents=True, exist_ok=True)
    cells = vox.cells[keep]
    names = block_ids(vox, keep, default_block)
    np.savez_compressed(dest / 'voxels.npz', cells=cells, block=names.astype(str),
                        confidence=vox.confidence[keep], views=vox.views[keep], rgb=vox.rgb[keep],
                        inferred=np.zeros(len(cells), bool))
    top = top_raster(vox.grid.cell_centres(cells), vox.grid) if len(cells) else \
        np.full((vox.grid.depth, vox.grid.width), np.nan)
    np.savez_compressed(dest / 'heights.npz', top=top, grid=json.dumps(vox.grid.to_dict()))
    counts = dict(zip(*np.unique(names.astype(str), return_counts=True))) if len(names) else {}
    manifest = {'schema': 'photoscan-export-v1', 'grid': vox.grid.to_dict(), 'voxels': int(len(cells)),
                'blocks': {k: int(v) for k, v in counts.items()}, **manifest}
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=_json))
    return manifest


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load(dest):
    """Read an export back: (cells, block names, manifest)."""
    dest = Path(dest)
    v = np.load(dest / 'voxels.npz', allow_pickle=False)
    return v['cells'], v['block'], json.loads((dest / 'manifest.json').read_text())
