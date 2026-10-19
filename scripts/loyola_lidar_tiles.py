"""Build area LiDAR rasters for the loyola-timelapse world, one tile per invocation (resumable).

  python scripts/loyola_lidar_tiles.py OUT_DIR            # next missing tile, then exit
  python scripts/loyola_lidar_tiles.py OUT_DIR --list     # count done / total
Run in a shell loop: one process per tile survives external SIGTERMs; finished tiles are kept.
"""
import sys
from pathlib import Path

import numpy as np

from photoscan.area import run_tile, tiles
from photoscan.loyola import GRID, labels

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
todo = [t for t in tiles(GRID) if not (out / f'tile-{t[0]}-{t[1]}.npz').exists()]
if '--list' in sys.argv:
    print(f'{len(tiles(GRID)) - len(todo)}/{len(tiles(GRID))} tiles done'); sys.exit(0)
if not todo:
    print('ALL DONE'); sys.exit(0)
i, j = todo[0]
n = run_tile(GRID, i, j, out, labels=labels())
print(f'tile {i},{j}: {n} points; {len(todo) - 1} left', flush=True)
