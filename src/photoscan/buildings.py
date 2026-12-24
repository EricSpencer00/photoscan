"""LiDAR -> buildings for any grid, footprints and USGS EPT source (schema photoscan-buildings-v1).

    from photoscan.grid import TargetGrid
    from photoscan.buildings import Footprints, build_buildings
    grid = TargetGrid('EPSG:32616', west, north, width, depth, y_offset=-112.2, y_round='round')
    fp = Footprints.from_geojson('footprints.geojson')          # or .from_osm(grid), .from_labels(L, records)
    build_buildings(grid, fp, 'out/', ept='auto', naip_year=2023)

Outputs in ``out/``:

``rasters.npz`` ([z, x]; x = east index from ``grid.west``, z = south index from ``grid.north``;
Y values are world Y from ``grid.elev_to_y``; int16 -1 = none)
    roofY, baseY, groundY, canopyY, roof_block (uint8, 255 = none; indexes ``blocks``),
    inferred (uint8, see INFERRED), label (int32 footprint index, 0 = none), blocks, schema
``buildings.json``  {'schema', 'grid', 'buildings': [record...]} (see ``summarise``)
``manifest.json``   inputs: footprint source, EPT project + node checksums, NAIP items, versions
``tiles/``          per-tile LiDAR column statistics (resumable cache)

Per-column roof rules (all classical, see README "LiDAR buildings"):
* roof = 98th percentile of non-vegetation, non-ground returns inside the footprint;
* vegetation-labelled returns count as roof when NAIP is not green, or when the provider
  labelled (nearly) the whole building vegetation, or when they stand more than ``MAX_TREE_M``
  above ground (the 2017 Cook survey labels the Water Tower's 55 m shaft vegetation);
* spikes (cranes, antennas, birds, stray returns) = small connected patches standing more than
  ``spike_m`` above their surroundings: removed unless the building is tagged as a tower/spire;
* gaps are filled from the same building's measured columns (inferred=1); a building with no
  usable LiDAR gets a flat roof from tags (2) or a type default (3).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from scipy import ndimage as ndi

from .area import run_tile, tiles, assemble
from .blocks import quantise, PALETTE
from .grid import TargetGrid

SCHEMA = 'photoscan-buildings-v1'
INFERRED = {0: 'measured', 1: 'filled from same-building LiDAR', 2: 'tags (height/levels)', 3: 'type default'}
EPT_RESOURCES = 'https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson'
TYPE_DEFAULT_H = {'house': 8, 'detached': 8, 'garage': 3, 'garages': 3, 'shed': 3, 'apartments': 12,
                  'residential': 9, 'commercial': 9, 'retail': 6, 'industrial': 9, 'church': 15}
TALL_TAGS = ('tower', 'spire', 'steeple', 'minaret', 'chimney', 'mast', 'water_tower')
MAX_TREE_M = 35.0     # 'vegetation' above this inside a footprint is structure (raise it among redwoods)
ROOF_PALETTE = {**PALETTE,
                'minecraft:gravel': (132, 127, 127), 'minecraft:moss_block': (89, 109, 45),
                'minecraft:green_terracotta': (76, 83, 42), 'minecraft:cyan_terracotta': (87, 91, 91),
                'minecraft:dark_prismarine': (52, 92, 76), 'minecraft:black_terracotta': (37, 23, 16),
                'minecraft:blackstone': (42, 36, 41), 'minecraft:coal_block': (16, 16, 16),
                'minecraft:white_wool': (234, 236, 237), 'minecraft:snow_block': (249, 254, 254)}
TAG_COLOURS = {'white': (230, 230, 230), 'gray': (128, 128, 128), 'grey': (128, 128, 128),
               'darkgrey': (70, 70, 70), 'darkgray': (70, 70, 70), 'black': (30, 30, 30),
               'brown': (110, 75, 50), 'red': (150, 60, 50), 'green': (80, 110, 70), 'beige': (215, 200, 165)}


# ----------------------------------------------------------------------------- footprints

@dataclass
class Footprints:
    """Building footprints rasterised on a grid: ``label`` [z, x] (0 = none, i = records[i-1])."""
    label: np.ndarray
    records: list = field(default_factory=list)     # dicts: id, props (tags), name
    source: str = ''

    @classmethod
    def from_labels(cls, label, records, source='labels'):
        return cls(np.asarray(label, np.int32), list(records), source)

    @classmethod
    def from_features(cls, features, grid: TargetGrid, crs='EPSG:4326', id_prop='id', source='features'):
        """GeoJSON-like features (Polygon/MultiPolygon) -> label raster on ``grid``."""
        from pyproj import Transformer
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        from shapely.geometry import shape
        from shapely.ops import transform
        to = Transformer.from_crs(crs, grid.crs, always_xy=True)
        shapes, recs = [], []
        for f in features:
            g = f.get('geometry')
            if not g or g['type'] not in ('Polygon', 'MultiPolygon'):
                continue
            geom = transform(to.transform, shape(g))
            if geom.is_empty or not geom.is_valid:
                geom = geom.buffer(0)
            props = f.get('properties') or {}
            recs.append({'id': props.get(id_prop, f.get('id', len(recs) + 1)), 'name': props.get('name', ''),
                         'props': props})
            shapes.append((geom, len(recs)))
        tr = from_origin(grid.west, grid.north, grid.cell, grid.cell)
        # Rasterise small first so larger footprints don't swallow nested ones.
        order = sorted(shapes, key=lambda s: -s[0].area)
        label = rasterize(order, out_shape=(grid.depth, grid.width), transform=tr, fill=0, dtype='int32') \
            if order else np.zeros((grid.depth, grid.width), np.int32)
        return cls(label, recs, source)

    @classmethod
    def from_geojson(cls, path, grid: TargetGrid, id_prop='id'):
        d = json.loads(Path(path).read_text())
        crs = 'EPSG:4326'
        if 'crs' in d:
            crs = d['crs'].get('properties', {}).get('name', crs)
        return cls.from_features(d['features'], grid, crs, id_prop, source=f'geojson:{path}')

    @classmethod
    def from_osm(cls, grid: TargetGrid, cache=None, overpass='https://overpass-api.de/api/interpreter'):
        """All OSM building ways/relations in the grid's bbox (ODbL, (c) OpenStreetMap contributors)."""
        s, w, n, e = _bbox_latlon(grid)
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            data = json.loads(cache.read_text())
        else:
            q = f'[out:json][timeout:180];(way["building"]({s},{w},{n},{e});relation["building"]({s},{w},{n},{e}););out geom tags;'
            r = requests.post(overpass, data={'data': q}, timeout=240, headers={'User-Agent': 'photoscan/0.2'})
            r.raise_for_status()
            data = r.json()
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(data))
        feats = []
        for el in data.get('elements', []):
            if el['type'] == 'way' and len(el.get('geometry', [])) >= 4:
                ring = [[p['lon'], p['lat']] for p in el['geometry']]
                feats.append({'type': 'Feature', 'id': f"way/{el['id']}", 'properties': {'id': f"way/{el['id']}", **el.get('tags', {})},
                              'geometry': {'type': 'Polygon', 'coordinates': [ring]}})
            elif el['type'] == 'relation':
                outers = [[[p['lon'], p['lat']] for p in m['geometry']] for m in el.get('members', [])
                          if m.get('role') == 'outer' and len(m.get('geometry', [])) >= 4]
                if outers:
                    feats.append({'type': 'Feature', 'properties': {'id': f"relation/{el['id']}", **el.get('tags', {})},
                                  'geometry': {'type': 'MultiPolygon', 'coordinates': [[o] for o in outers]}})
        return cls.from_features(feats, grid, source='osm-overpass')


def _bbox_latlon(grid):
    from pyproj import Transformer
    w, s, e, n = grid.bounds
    lo, la = Transformer.from_crs(grid.crs, 4326, always_xy=True).transform([w, e, w, e], [s, s, n, n])
    return min(la), min(lo), max(la), max(lo)


# ----------------------------------------------------------------------------- EPT discovery

def find_ept(grid: TargetGrid, cache='~/.cache/photoscan/ept/resources.geojson'):
    """USGS EPT projects that fully cover the grid, newest first (by year in the name, then density)."""
    import re
    from shapely.geometry import box, shape
    cache = Path(cache).expanduser()
    if not cache.exists() or time.time() - cache.stat().st_mtime > 30 * 86400:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(requests.get(EPT_RESOURCES, timeout=120).content)
    s, w, n, e = _bbox_latlon(grid)
    area = box(w, s, e, n)
    out = []
    for f in json.loads(cache.read_text())['features']:
        g = shape(f['geometry'])
        if g.intersects(area):
            name = f['properties']['name']
            years = [int(y) for y in re.findall(r'(?:19|20)\d\d', name)]
            out.append({'name': name, 'covers': bool(g.buffer(1e-9).contains(area)),
                        'year': max(years) if years else 0, 'points': f['properties'].get('count', 0)})
    out.sort(key=lambda r: (not r['covers'], -r['year'], -r['points']))
    return out


# ----------------------------------------------------------------------------- column rules

def remove_spikes(roof, lab, spike_m=6.0, max_cells=3, keep_ids=()):
    """Remove patches narrower than 3 cells standing more than ``spike_m`` above the roof
    (cranes, antennas, birds, stray returns). Real penthouses/towers >= 3 m wide survive, and
    buildings in ``keep_ids`` (tagged towers/spires) are never touched. Returns (roof, removed)."""
    finite = np.isfinite(roof)
    if not finite.any():
        return roof.copy(), np.zeros(roof.shape, bool)
    # Empty cells take the nearest roof value so edges are compared with their own roof.
    _, (iz, ix) = ndi.distance_transform_edt(~finite, return_indices=True)
    # Grey opening removes anything narrower than 3 cells: what sticks out above it is a spike.
    base = ndi.grey_opening(roof[iz, ix], size=3)
    high = finite & (roof - base > spike_m) & (lab > 0)
    if keep_ids:
        high &= ~np.isin(lab, list(keep_ids))
    comp, n = ndi.label(high)
    if n:
        sizes = ndi.sum(high, comp, index=np.arange(1, n + 1))
        small = np.isin(comp, np.flatnonzero(sizes <= max_cells) + 1)
    else:
        small = np.zeros_like(high)
    out = roof.copy()
    out[small] = np.nan
    return out, small


def fill_within(values, lab):
    """Fill NaN cells inside each label from the nearest finite cell of the same label."""
    have = np.isfinite(values) & (lab > 0)
    need = (lab > 0) & ~np.isfinite(values)
    out = values.copy()
    if not need.any() or not have.any():
        return out, np.zeros_like(need)
    _, (iz, ix) = ndi.distance_transform_edt(~have, return_indices=True)
    same = need & (lab[iz, ix] == lab)
    out[same] = values[iz[same], ix[same]]
    # Cells whose nearest measurement belongs to another building: that building's own median.
    rest = need & ~same
    if rest.any():
        med = _group(lab[have], values[have], np.median)
        vals = np.array([med.get(int(k), np.nan) for k in lab[rest]])
        out[rest] = vals
        same = same | (rest & np.isfinite(out))
    return out, same


def tag_height(props):
    """Height in metres from OSM-style tags, or None."""
    def num(v):
        try:
            return float(str(v).split()[0].replace(',', '.'))
        except (ValueError, IndexError):
            return None
    for k in ('height', 'building:height'):
        if props.get(k) is not None:
            text = str(props[k])
            feet = 'ft' in text or "'" in text
            h = num(text.replace("'", ' ').replace('ft', ' ').replace('m', ' '))
            if h:
                return h * 0.3048 if feet else h
    for k in ('building:levels', 'levels'):
        if props.get(k) is not None and num(props[k]):
            return num(props[k]) * 3.3 + 1 + (num(props.get('roof:levels')) or 0) * 2.5
    return None


def roof_shape(z, rows, cols, tiers):
    """Classify one building's roof from its measured column heights."""
    if len(z) < 6:
        return 'unknown'
    iqr = np.subtract(*np.percentile(z, [75, 25]))
    if iqr < 0.6:
        return 'flat'
    sst = max(((z - z.mean()) ** 2).sum(), 1e-9)
    # Pitched: two sloped planes split along the footprint's principal axis.
    P = np.column_stack((cols - cols.mean(), rows - rows.mean()))
    u = np.linalg.svd(P, full_matrices=False)[2][0]
    r2_pitch, slopes = 0.0, []
    for axis in (np.array([-u[1], u[0]]), u):            # ridge along the long or the short axis
        side = P @ axis > 0
        if side.sum() <= 3 or (~side).sum() <= 3:
            continue
        sse, sl = 0.0, []
        for m in (side, ~side):
            B = np.column_stack((np.ones(m.sum()), cols[m], rows[m]))
            coef, rr, *_ = np.linalg.lstsq(B, z[m], rcond=None)
            sse += rr[0] if len(rr) else ((B @ coef - z[m]) ** 2).sum()
            sl.append(np.hypot(coef[1], coef[2]))
        if 1 - sse / sst > r2_pitch:
            r2_pitch, slopes = 1 - sse / sst, sl
    # Dome: height falls quadratically with distance from the high point in all directions.
    w = np.maximum(z - z.min(), 1e-3) ** 2
    d2 = (rows - np.average(rows, weights=w)) ** 2 + (cols - np.average(cols, weights=w)) ** 2
    A = np.column_stack((np.ones_like(d2), d2))
    coef, res, *_ = np.linalg.lstsq(A, z, rcond=None)
    r2_dome = 1 - (res[0] if len(res) else ((A @ coef - z) ** 2).sum()) / sst
    if coef[1] < 0 and r2_dome > 0.9 and r2_dome > r2_pitch:
        return 'dome'
    if r2_pitch > 0.7 and slopes and min(slopes) > 0.1:    # flat terraces are not a gable
        return 'pitched'
    flat_tiers = [t for t in tiers if t['area_fraction'] >= 0.1 and
                  np.std(z[np.abs(z - t['elev']) < 0.75]) < 0.3]
    if len(flat_tiers) >= 2:
        return 'stepped'
    return 'complex'


def find_tiers(z, bin_m=1.0, min_frac=0.05):
    """Roof levels (setbacks/terraces): histogram peaks of column heights."""
    if not len(z):
        return []
    lo, hi = np.floor(z.min()), np.ceil(z.max()) + bin_m
    h, edges = np.histogram(z, bins=np.arange(lo, hi + bin_m, bin_m))
    tiers = []
    for i in np.flatnonzero(h >= max(1, min_frac * len(z))):
        if (i == 0 or h[i] >= h[i - 1]) and (i == len(h) - 1 or h[i] > h[i + 1]):
            m = (z >= edges[i] - bin_m) & (z < edges[i + 1] + bin_m)
            tiers.append({'elev': float(np.median(z[m])), 'area_fraction': float(h[i] / len(z))})
    return sorted(tiers, key=lambda t: t['elev'])


def _group(keys, vals, fn):
    if not len(keys):
        return {}
    o = np.argsort(keys, kind='stable')
    k, v = keys[o], vals[o]
    s = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    e = np.r_[s[1:], len(k)]
    return {int(k[a]): fn(v[a:b]) for a, b in zip(s, e)}


# ----------------------------------------------------------------------------- products

def columns(grid: TargetGrid, fp: Footprints, rasters: dict, naip=None, spike_m=6.0, log=print):
    """Per-column building products from area LiDAR rasters (see ``area.column_rasters``).
    ``naip``: optional {'rgb','nir','valid'} on the same grid. Returns (products dict, aux dict)."""
    lab = fp.label
    roof = rasters['roof'].astype(float)
    bld = rasters['bld'].astype(float)
    ndvi = None
    if naip is not None:
        rgb, nir = naip['rgb'].astype(float), naip['nir'].astype(float)
        ndvi = (nir - rgb[..., 0]) / np.maximum(nir + rgb[..., 0], 1)
    ground = rasters['ground'].astype(float)
    gfill = ground.copy()
    if np.isnan(gfill).all():
        raise ValueError('No ground returns in the grid')
    if np.isnan(gfill).any():
        _, (gz, gx) = ndi.distance_transform_edt(np.isnan(gfill), return_indices=True)
        gfill = gfill[gz, gx]
    # Vegetation-labelled returns: masonry if not green (NAIP), if the provider labelled nearly
    # the whole building vegetation, or if they stand higher than city trees grow.
    veg_only = ~np.isfinite(roof) & np.isfinite(bld) & (lab > 0)
    whole_veg = _group(lab[lab > 0], (~np.isfinite(roof[lab > 0]) & np.isfinite(bld[lab > 0])).astype(float), np.mean)
    mostly_veg = np.zeros(len(fp.records) + 1, bool)
    for k, v in whole_veg.items():
        mostly_veg[k] = v > 0.8
    masonry = veg_only & (mostly_veg[lab] | (bld - gfill > MAX_TREE_M) | ((ndvi < 0.15) if ndvi is not None else False))
    roof = np.where(masonry, bld, roof)
    roof = np.where(lab > 0, roof, np.nan)
    keep_tall = [i + 1 for i, r in enumerate(fp.records)
                 if any(t in str(r.get('props', {}).get(k, '')).lower() for t in TALL_TAGS
                        for k in ('building', 'man_made', 'tower:type', 'name'))]
    roof, spikes = remove_spikes(roof, lab, spike_m, keep_ids=keep_tall)
    observed = np.isfinite(roof)
    roof, filled = fill_within(roof, lab)
    inferred = np.where(filled, 1, 0).astype(np.uint8)

    dist, (iz, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    ring = (lab == 0) & (dist >= 1) & (dist <= 4) & np.isfinite(ground)
    gb = _group(lab[iz, ix][ring], ground[ring], np.median)

    # Buildings with no usable LiDAR: flat roof from tags or type default.
    for i, rec in enumerate(fp.records, start=1):
        m = lab == i
        if not m.any() or np.isfinite(roof[m]).any():
            continue
        g = gb.get(i, float(np.median(gfill[m])))
        h = tag_height(rec.get('props', {}))
        src = 2 if h else 3
        h = h or TYPE_DEFAULT_H.get(str(rec.get('props', {}).get('building', '')), 9)
        roof[m] = g + h
        inferred[m] = src

    base = rasters['base'].astype(float)
    open_below = (lab > 0) & (rasters['ng'] > 0) & np.isfinite(base) & \
        (base - gfill > 2.5) & (roof - gfill > 3.0) & (inferred == 0)

    blocks = list(ROOF_PALETTE)
    roof_block = np.full(lab.shape, 255, np.uint8)
    inside = (lab > 0) & np.isfinite(roof)
    if naip is not None:
        sm = np.stack([ndi.median_filter(naip['rgb'][..., c].astype(float), size=3) for c in range(3)], -1)
        names, _ = quantise(sm[inside], ROOF_PALETTE)
        roof_block[inside] = [blocks.index(n) for n in names]
    else:   # tag colours only
        for i, rec in enumerate(fp.records, start=1):
            c = TAG_COLOURS.get(str(rec.get('props', {}).get('roof:colour', '')).lower().replace(' ', ''))
            if c:
                roof_block[(lab == i) & inside] = blocks.index(quantise([c], ROOF_PALETTE)[0][0])

    green = ndi.maximum_filter(ndvi, size=3) > 0.1 if ndvi is not None else np.ones(lab.shape, bool)
    can = np.where((lab == 0) & (dist >= 2) & green & np.isfinite(rasters['canopy']) &
                   (rasters['canopy'] - gfill > 2.0), rasters['canopy'], np.nan)
    Y = lambda a: np.where(np.isfinite(a), grid.elev_to_y(np.nan_to_num(a)), -1).astype(np.int16)
    prod = {'roofY': Y(roof), 'baseY': Y(np.where(open_below, base, np.nan)), 'groundY': Y(gfill),
            'canopyY': Y(can), 'roof_block': roof_block, 'inferred': inferred, 'label': lab.astype(np.int32),
            'blocks': np.array(blocks)}
    if 'nb' in rasters and np.isfinite(rasters['nb']).any():
        # In-footprint non-ground returns per column, so callers can gate 'measured' on support.
        prod['support'] = np.clip(np.nan_to_num(rasters['nb']), 0, 65535).astype(np.uint16)
    aux = {'roof': roof, 'observed': observed, 'spikes': spikes, 'ground_by_id': gb, 'gfill': gfill,
           'open_below': open_below}
    return prod, aux


def summarise(grid: TargetGrid, fp: Footprints, prod, aux, naip_years=None):
    """Per-building records with heights, tiers, roof shape, confidence and provenance."""
    from .naip import building_colours
    lab = fp.label
    roof, observed, spikes = aux['roof'], aux['observed'], aux['spikes']
    m = lab > 0
    rows, cols = np.nonzero(m)
    key = lab[m]
    per = _group(key, np.column_stack([roof[m], observed[m], spikes[m], prod['inferred'][m], rows, cols,
                                       aux['open_below'][m], prod['roof_block'][m]]), lambda v: v)
    colours = {y: building_colours(d['rgb'], d['valid'], lab, None) for y, d in (naip_years or {}).items()}
    blocks = list(prod['blocks'])
    out = []
    for i, rec in enumerate(fp.records, start=1):
        r = {'index': i, 'id': rec.get('id'), 'name': rec.get('name', '')}
        v = per.get(i)
        if v is None:
            r['status'] = 'outside-grid'; out.append(r); continue
        z_all, obs = v[:, 0], v[:, 1].astype(bool)
        z_all = z_all[np.isfinite(z_all)] if np.isfinite(z_all).any() else np.array([np.nan])
        if not np.isfinite(z_all).any():
            r['status'] = 'no-roof'; out.append(r); continue
        g = aux['ground_by_id'].get(i, float(np.median(aux['gfill'][lab == i])))
        zm = z_all[obs]
        src = int(np.max(v[:, 3]))
        tiers = find_tiers(zm if len(zm) else z_all)
        h = np.percentile(z_all, [50, 95, 100]) - g
        obs_frac = float(obs.mean())
        spike_frac = float(v[:, 2].mean())
        # Confidence: measured coverage, penalised for removed spikes and by gap source;
        # very small footprints (< 12 cells) can't resolve a roof at 1 m.
        conf = obs_frac * (1 - min(spike_frac * 5, 0.5)) * {0: 1.0, 1: 1.0, 2: 0.4, 3: 0.15}[src]
        if src >= 2:
            conf = {2: 0.4, 3: 0.15}[src]
        conf *= min(1.0, len(v) / 12)
        blk, cnt = np.unique(v[:, 7].astype(int), return_counts=True)
        tag_h = tag_height(rec.get('props', {}))
        r.update({
            'status': 'ok' if src <= 1 else INFERRED[src],
            'cells': int(len(v)), 'observed_fraction': round(obs_frac, 3), 'spike_cells_removed': int(v[:, 2].sum()),
            'inferred': INFERRED[0 if obs_frac == 1 else (1 if src <= 1 else src)],
            'ground_elev': round(float(g), 2), 'groundY': int(grid.elev_to_y(g)),
            'height_m': {'median': round(float(h[0]), 2), 'p95': round(float(h[1]), 2), 'max': round(float(h[2]), 2)},
            'roofY_max': int(grid.elev_to_y(z_all.max())),
            'tiers': [{'y': int(grid.elev_to_y(t['elev'])), 'height_m': round(t['elev'] - g, 2),
                       'area_fraction': round(t['area_fraction'], 3)} for t in tiers],
            'roof_shape': roof_shape(zm, v[obs, 4], v[obs, 5], tiers) if src <= 1 else 'flat (inferred)',
            'open_below_cells': int(v[:, 6].sum()),
            'roof_block_main': blocks[int(blk[cnt.argmax()])] if blk[cnt.argmax()] != 255 else None,
            'tag_height_m': tag_h,
            'tag_vs_lidar_m': round(float(h[1] - tag_h), 1) if tag_h and src <= 1 else None,
            'confidence': round(float(conf), 3),
        })
        if colours:
            r['roof_rgb_by_year'] = {str(y): list(c[i][:3]) for y, c in colours.items() if i in c}
        out.append(r)
    return out


def rasters_from_points(grid: TargetGrid, labels, enz, cls):
    """Per-column LiDAR statistics from caller-supplied points (no network, no cache)."""
    from .area import column_rasters
    return column_rasters(np.asarray(enz, float), np.asarray(cls), grid, np.asarray(labels))


def version():
    """photoscan version + git commit of the installed source (if it is a checkout)."""
    import subprocess
    from . import __version__
    sha = 'unknown'
    try:
        root = Path(__file__).resolve().parents[2]
        sha = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                             timeout=10).stdout.strip() or 'unknown'
        dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        if dirty and sha != 'unknown':
            sha += '+dirty'
    except Exception:
        pass
    return {'photoscan': __version__, 'git': sha}


def build_buildings(grid: TargetGrid, fp: Footprints, out_dir, ept=None, points=None, naip_years=(), tile=256,
                    spike_m=6.0, cache=None, max_bytes=None, admit=None, overwrite=False, log=print,
                    rasters_override=None):
    """End to end: LiDAR -> columns -> summaries -> files in ``out_dir`` (nothing written elsewhere).

    LiDAR comes from one of:
      * ``points=(enz, cls, manifest)``: caller-cropped, caller-admitted points; no network;
      * ``ept=<project>|'auto'`` with an explicit ``cache`` directory (``max_bytes`` caps downloads,
        ``admit(enz, cls) -> mask`` applies the caller's admission rules); tiles are resumable.
    Refuses to overwrite an existing product unless ``overwrite``."""
    out = Path(out_dir)
    if (out / 'rasters.npz').exists() and not overwrite:
        raise FileExistsError(f'{out} already holds a product')
    out.mkdir(parents=True, exist_ok=True)
    lidar_meta = {}
    if rasters_override is not None:
        rasters = rasters_override
        lidar_meta = {'source': 'caller-supplied rasters'}
    elif points is not None:
        enz, cls, pmeta = points
        rasters = rasters_from_points(grid, fp.label, enz, cls)
        lidar_meta = {'source': 'caller-supplied points', 'points': int(len(enz)), 'caller_manifest': pmeta}
    else:
        if ept is None or cache is None:
            raise ValueError('Pass points=(enz, cls, manifest), or ept= with an explicit cache= directory')
        if ept == 'auto':
            cands = [c for c in find_ept(grid, Path(cache) / 'resources.geojson') if c['covers']]
            if not cands:
                raise ValueError('No USGS EPT project fully covers this grid; pass ept=')
            ept = cands[0]['name']
            log(f'EPT: {ept}')
        tdir = out / 'tiles'
        tdir.mkdir(exist_ok=True)
        todo = tiles(grid, tile)
        for n, (i, j) in enumerate(todo):
            if not (tdir / f'tile-{i}-{j}.npz').exists():
                run_tile(grid, i, j, tdir, labels=fp.label, cache=cache, size=tile, project=ept,
                         admit=admit, max_bytes=max_bytes)
                log(f'tile {n + 1}/{len(todo)}')
        rasters, missing = assemble(grid, tdir, tile)
        if missing:
            raise RuntimeError(f'{len(missing)} tiles missing')
        lidar_meta = {'source': 'USGS EPT', 'ept_project': ept, 'admit_hook': admit is not None,
                      'max_bytes': max_bytes}
    naip = {}
    for y in naip_years or ():
        from .naip import resample
        d = np.load(resample(grid, y, out / f'naip-{y}.npz'))
        naip[int(y)] = {'rgb': d['rgb'], 'nir': d['nir'], 'valid': d['valid'], 'source': list(d['source'])}
    latest = naip[max(naip)] if naip else None
    prod, aux = columns(grid, fp, rasters, latest, spike_m, log)
    np.savez_compressed(out / 'rasters.npz', **prod, schema=np.array(SCHEMA),
                        layout=np.array('[z, x]; x east from grid.west, z south from grid.north; world Y'))
    recs = summarise(grid, fp, prod, aux, naip)
    (out / 'buildings.json').write_text(json.dumps({'schema': SCHEMA, 'grid': grid.to_dict(),
                                                    'inferred_codes': INFERRED, 'buildings': recs}, indent=0))
    (out / 'manifest.json').write_text(json.dumps({
        'schema': SCHEMA, 'version': version(), 'grid': grid.to_dict(), 'footprints': fp.source,
        'buildings': len(fp.records), 'lidar': lidar_meta,
        'naip': {y: d['source'] for y, d in naip.items()}, 'spike_m': spike_m,
        'licences': ['USGS 3DEP LiDAR: public domain', 'USDA NAIP: public domain',
                     'OSM footprints (if used): ODbL, (c) OpenStreetMap contributors']}, indent=1, default=str))
    ok = [r for r in recs if r.get('status') == 'ok']
    log(f'{len(ok)}/{len(recs)} buildings measured by LiDAR; median confidence '
        f'{np.median([r["confidence"] for r in recs if "confidence" in r] or [0]):.2f}')
    return recs


GRID_KEYS = ('crs', 'west', 'north', 'width', 'depth', 'cell', 'y_offset', 'y_round')


def read(out_dir, expect_grid: TargetGrid | None = None):
    """Load a photoscan-buildings-v1 product: (rasters dict, buildings list, manifest).

    With ``expect_grid`` the stored grid must match exactly (crs, origin, size, cell, Y rule);
    a sidecar built for another grid is rejected."""
    out = Path(out_dir)
    r = np.load(out / 'rasters.npz')
    if str(r['schema']) != SCHEMA:
        raise ValueError(f'Unsupported schema {r["schema"]}')
    if expect_grid is not None:
        stored = json.loads((out / 'manifest.json').read_text())['grid']
        want = expect_grid.to_dict()
        bad = [k for k in GRID_KEYS if stored.get(k, 'floor' if k == 'y_round' else None) != want[k]]
        if bad:
            raise ValueError(f'Product grid differs from expected grid in {bad}')
    return ({k: r[k] for k in r.files}, json.loads((out / 'buildings.json').read_text())['buildings'],
            json.loads((out / 'manifest.json').read_text()))
