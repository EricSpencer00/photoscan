"""Target voxel grids: a metric CRS, an origin and a cell size.

Both consumers use one block per metre but different frames:

* loyola-timelapse: UTM 16N (EPSG:32616), origin E0/N0 from its DEM, +X east, +Z south.
* EarthCraft: a world-local transverse Mercator frame (west/north/size in metres).

Contract (stable; EarthCraft and loyola-timelapse rely on it):
* cells are (x, y, z) = (east index from ``west``, up index, south index from ``north``),
  matching Minecraft X/Y/Z; 2D rasters are indexed ``[z, x]``;
* ``y = floor((elev + y_offset) / cell)`` with ``y_round='floor'`` (default, EarthCraft) or
  ``round(...)`` with ``y_round='round'`` (loyola worldgen).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json

import numpy as np
from pyproj import CRS, Transformer


@dataclass(frozen=True)
class TargetGrid:
    crs: str            # any pyproj-readable CRS (EPSG code or WKT); must be metric
    west: float         # easting of the grid's west edge
    north: float        # northing of the grid's north edge
    width: int          # cells east
    depth: int          # cells south
    cell: float = 1.0   # metres per cell
    y_offset: float = 0.0  # added to elevation before flooring to a Y index
    y_round: str = 'floor'  # 'floor' (cell containing the elevation) or 'round' (loyola worldgen)

    def __post_init__(self):
        units = {a.unit_name for a in CRS.from_user_input(self.crs).axis_info}
        if not units <= {'metre', 'meter'}:
            raise ValueError(f'Grid CRS must be metric, got {units}')
        if self.cell <= 0 or self.width <= 0 or self.depth <= 0:
            raise ValueError('Positive grid size required')
        if self.y_round not in ('floor', 'round'):
            raise ValueError("y_round must be 'floor' or 'round'")

    @classmethod
    def around(cls, lat, lon, radius, crs='EPSG:32616', cell=1.0, y_offset=0.0):
        """Square grid centred on a WGS84 point, snapped to whole cells."""
        e, n = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        cells = int(np.ceil(2 * radius / cell))
        west = np.floor((e - radius) / cell) * cell
        north = np.floor((n + radius) / cell) * cell
        return cls(crs, float(west), float(north), cells, cells, cell, y_offset)

    @classmethod
    def in_frame(cls, frame, lat, lon, radius):
        """Square grid around a WGS84 point whose cells are blocks of an EarthCraft-style frame.

        ``frame``: dict with crs, west, north and vertical_offset_m. The grid keeps the frame's
        CRS and Y rule and starts a whole number of blocks from its origin, so
        block = (x + west - frame.west, y, z + frame.north - north) exactly."""
        missing = [k for k in ('crs', 'west', 'north', 'vertical_offset_m') if k not in frame]
        if missing:
            raise ValueError(f'Frame lacks {missing}')
        e, n = Transformer.from_crs(4326, frame['crs'], always_xy=True).transform(lon, lat)
        size = int(np.ceil(2 * radius))
        west = frame['west'] + np.floor(e - radius - frame['west'])
        north = frame['north'] - np.floor(frame['north'] - n - radius)
        return cls(frame['crs'], float(west), float(north), size, size, 1.0, float(frame['vertical_offset_m']))

    @classmethod
    def from_json(cls, path_or_dict):
        d = path_or_dict if isinstance(path_or_dict, dict) else json.loads(open(path_or_dict).read())
        return cls(**d)

    def to_dict(self):
        return asdict(self)

    @property
    def bounds(self):
        """(west, south, east, north) in grid CRS metres."""
        return (self.west, self.north - self.depth * self.cell,
                self.west + self.width * self.cell, self.north)

    def to_cells(self, enz):
        """Nx3 east/north/elevation (grid CRS) -> Nx3 int (x, y, z) cell indices."""
        enz = np.asarray(enz, float)
        if enz.ndim != 2 or enz.shape[1] != 3:
            raise ValueError('Nx3 east/north/elevation required')
        x = np.floor((enz[:, 0] - self.west) / self.cell)
        y = self.elev_to_y(enz[:, 2])
        z = np.floor((self.north - enz[:, 1]) / self.cell)
        return np.column_stack((x, y, z)).astype(np.int32)

    def elev_to_y(self, elev):
        """Elevation -> world Y index (float array; NaN stays NaN)."""
        v = (np.asarray(elev, float) + self.y_offset) / self.cell
        return np.round(v) if self.y_round == 'round' else np.floor(v)

    def cell_centres(self, cells):
        """Inverse of to_cells: cell indices -> centre east/north/elevation."""
        c = np.asarray(cells, float) + 0.5
        return np.column_stack((self.west + c[:, 0] * self.cell,
                                self.north - c[:, 2] * self.cell,
                                c[:, 1] * self.cell - self.y_offset))

    def inside(self, cells):
        c = np.asarray(cells)
        return (c[:, 0] >= 0) & (c[:, 0] < self.width) & (c[:, 2] >= 0) & (c[:, 2] < self.depth)

    def transformer_from(self, crs):
        return Transformer.from_crs(crs, self.crs, always_xy=True)
