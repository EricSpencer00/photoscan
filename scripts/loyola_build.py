"""Assemble LiDAR tiles + NAIP years into the per-building loyola product.

  python scripts/loyola_build.py TILES NAIP_GLOB OUT
"""
import glob
import sys

import numpy as np

from photoscan.area import assemble
from photoscan.loyola import GRID
from photoscan.loyola_build import build

tiles, naip_glob, out = sys.argv[1:4]
r, missing = assemble(GRID, tiles)
if missing:
    sys.exit(f'{len(missing)} tiles missing, e.g. {missing[:3]}')
naip = {}
for p in sorted(glob.glob(naip_glob)):
    d = np.load(p)
    naip[int(d['year'])] = {'rgb': d['rgb'], 'nir': d['nir'], 'valid': d['valid']}
build(r, naip, out)
