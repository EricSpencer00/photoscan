"""loyola-timelapse world conventions (see ~/loyola-timelapse/scripts/worldgen.py).

1 block = 1 m, x east, z south, origin E0/N0 in UTM 16N, ground Y = 64 + (elev - 176.2).
``labels()`` is worldgen's building label raster ``L`` transposed to [z, x]; building ids
index ``static.json['blds']`` (id = index + 1).
"""
import json
import os
from pathlib import Path

import numpy as np

from .grid import TargetGrid

ROOT = Path(os.environ.get('LOYOLA_ROOT', '~/loyola-timelapse')).expanduser()   # worldgen checkout
E0, N0 = 443669.4178853326, 4651389.905944628
X, Z = 3408, 3232
LAKE = 176.2
GRID = TargetGrid('EPSG:32616', E0, N0, X, Z, 1.0, y_offset=64 - LAKE, y_round='round')


def labels():
    return np.load(ROOT / 'data/cache/static.npz')['L'].T.astype(np.int32)   # [z, x]


def buildings():
    return json.loads((ROOT / 'data/cache/static.json').read_text())['blds']


def to_y(elev):
    """Elevation (m, NAVD88) -> world Y, as worldgen does for ground."""
    return np.round(64 + (np.asarray(elev) - LAKE))


def read_product(path):
    """Load a photoscan Loyola product for worldgen.

    Returns dict with:
      rasters: roofY, baseY, roof_block, inferred, canopyY, groundY  ([z, x] arrays; transpose for worldgen's [x, z])
      blocks:  list of block ids indexed by roof_block (255 = none)
      buildings: {id: record} matching static.json ids
      facades: dict of arrays x, y, z, block, window, views, bid (photo-coloured wall voxels) or None
    """
    path = Path(path)
    r = np.load(path / 'rasters.npz')
    rasters = {k: r[k] for k in ('roofY', 'baseY', 'roof_block', 'inferred', 'canopyY', 'groundY')}
    blds = {b['id']: b for b in json.loads((path / 'buildings.json').read_text())['buildings']}
    fac = None
    if (path / 'facades.npz').exists():
        f = np.load(path / 'facades.npz')
        fac = {k: f[k] for k in f.files}
    return {'rasters': rasters, 'blocks': [str(b) for b in r['blocks']], 'buildings': blds, 'facades': fac}
