"""Building footprints (OpenStreetMap via Overpass) for subject association.

Provider LiDAR classes are not trustworthy per building: the 2017 Cook County survey
labels the Chicago Water Tower's stone shaft as class 5 (high vegetation). Subject
points are therefore *all* non-ground, non-noise returns inside the footprint, which
keeps the misclassified shaft and rejects neighbouring park trees.
OSM data (c) OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer
from shapely import contains_xy
from shapely.geometry import Point, Polygon
from shapely.ops import transform

OVERPASS = 'https://overpass-api.de/api/interpreter'
NOISE = (7, 18)
GROUND = 2


def osm_footprint(lat, lon, crs, cache=None, search=60):
    """Footprint polygon (in ``crs``) of the OSM building containing (or nearest to) the point."""
    cache = Path(cache) if cache else None
    if cache and cache.exists():
        data = json.loads(cache.read_text())
    else:
        q = f'[out:json][timeout:60];way["building"](around:{search},{lat},{lon});out geom tags;'
        r = requests.post(OVERPASS, data={'data': q}, timeout=90,
                          headers={'User-Agent': 'photoscan/0.1 (local research)'})
        r.raise_for_status()
        data = r.json()
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
    to = Transformer.from_crs(4326, crs, always_xy=True)
    p = Point(*to.transform(lon, lat))
    best = None
    for el in data.get('elements', []):
        ring = [(g['lon'], g['lat']) for g in el.get('geometry', [])]
        if len(ring) < 4:
            continue
        poly = transform(to.transform, Polygon(ring))
        if not poly.is_valid:
            poly = poly.buffer(0)
        d = poly.distance(p)
        if best is None or d < best[0]:
            best = (d, poly, el.get('tags', {}), el.get('id'))
    if best is None:
        raise ValueError('No OSM building near the subject')
    return best[1], {'osm_way': best[3], 'tags': best[2], 'distance_m': best[0],
                     'licence': 'ODbL, (c) OpenStreetMap contributors'}


def subject_points(enz, cls, footprint, buffer=1.0, ground=None, grid=None, min_hag=1.0):
    """All non-ground, non-noise returns inside the buffered footprint (and above ground)."""
    poly = footprint.buffer(buffer)
    keep = contains_xy(poly, enz[:, 0], enz[:, 1]) & ~np.isin(cls, NOISE + (GROUND,))
    if ground is not None and grid is not None:
        c = grid.to_cells(enz)
        ok = grid.inside(c)
        g = np.full(len(enz), -np.inf)
        g[ok] = ground[c[ok, 2], c[ok, 0]]
        g[~np.isfinite(g)] = -np.inf          # no ground return under a roof: no height filter
        keep &= enz[:, 2] > g + min_hag
    return enz[keep]
