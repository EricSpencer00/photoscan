"""Per-building geometry and colour for every loyola-timelapse footprint.

Inputs: area LiDAR tiles (``area.py``), NAIP years (``naip.py``), worldgen labels.
Outputs in ``OUT``:

``rasters.npz`` (all [z, x], world grid of worldgen.py, -1 = none)
    roofY      world Y of the roof top per building column (LiDAR, NAVD88 -> 64 + elev - 176.2)
    baseY      world Y of the underside where the column is open below (canopies, overhangs), else -1
    roof_block index into ``blocks`` (NAIP colour quantised per cell; 255 = none)
    inferred   1 where roofY was filled from neighbours (no usable LiDAR return)
    canopyY    tree-top Y outside buildings (LiDAR vegetation classes)
    groundY    LiDAR ground Y (NaN-filled by nearest) for comparison with worldgen's DEM
    blocks     list of block ids for roof_block
``buildings.json``  per building: LiDAR height, roof stats/shape, roof colour per NAIP year, wall
                    colour when measured, provenance and quality flags.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .blocks import quantise, PALETTE
from .loyola import GRID, labels as load_labels, buildings as load_buildings, to_y
from .naip import building_colours

ROOF_PALETTE = {**PALETTE,
                'minecraft:gravel': (132, 127, 127), 'minecraft:moss_block': (89, 109, 45),
                'minecraft:green_terracotta': (76, 83, 42), 'minecraft:cyan_terracotta': (87, 91, 91),
                'minecraft:dark_prismarine': (52, 92, 76), 'minecraft:black_terracotta': (37, 23, 16),
                'minecraft:blackstone': (42, 36, 41), 'minecraft:coal_block': (16, 16, 16),
                'minecraft:white_wool': (234, 236, 237), 'minecraft:snow_block': (249, 254, 254)}


def _fill_within(values, lab):
    """Fill NaN cells inside each label from the nearest finite cell of the same label."""
    have = np.isfinite(values) & (lab > 0)
    need = (lab > 0) & ~np.isfinite(values)
    out = values.copy()
    if not need.any() or not have.any():
        return out, need & False
    _, (iz, ix) = ndi.distance_transform_edt(~have, return_indices=True)
    src_lab = lab[iz, ix]
    same = need & (src_lab == lab)
    out[same] = values[iz[same], ix[same]]
    return out, same


def _group(keys, vals, fn):
    o = np.argsort(keys, kind='stable')
    k, v = keys[o], vals[o]
    s = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    e = np.r_[s[1:], len(k)]
    return {int(k[a]): fn(v[a:b]) for a, b in zip(s, e)}


def build(rasters: dict, naip_years: dict, out_dir, log=print):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    lab = load_labels()
    blds = {b['id']: b for b in load_buildings()}
    n23 = naip_years[max(naip_years)]
    rgb, nir = n23['rgb'].astype(float), n23['nir'].astype(float)
    ndvi = (nir - rgb[..., 0]) / np.maximum(nir + rgb[..., 0], 1)

    # --- roof elevation per column -------------------------------------------------
    roof = rasters['roof'].astype(float)
    bld = rasters['bld'].astype(float)
    # Vegetation-labelled returns count as roof only where the orthophoto is not green:
    # this recovers misclassified masonry (the 2017 survey calls some stone 'vegetation')
    # without putting tree tops on roofs.
    masonry = ~np.isfinite(roof) & np.isfinite(bld) & (ndvi < 0.15)
    roof = np.where(masonry, bld, roof)
    roof = np.where(lab > 0, roof, np.nan)
    observed = np.isfinite(roof)
    roof, filled = _fill_within(roof, lab)

    # --- building ground: LiDAR ground in a 1-4 m ring around each footprint ----------
    ground = rasters['ground'].astype(float)
    dist, (iz, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    ring = (lab == 0) & (dist >= 1) & (dist <= 4) & np.isfinite(ground)
    gb = _group(lab[iz, ix][ring], ground[ring], np.median)
    ground_filled = ground.copy()
    if np.isnan(ground_filled).any():
        _, (gz, gx) = ndi.distance_transform_edt(np.isnan(ground_filled), return_indices=True)
        ground_filled = ground_filled[gz, gx]

    # --- open-below columns (canopies, carports, overhangs) -------------------------
    base = rasters['base'].astype(float)
    open_below = (lab > 0) & (rasters['ng'] > 0) & np.isfinite(base) & \
        (base - ground_filled > 2.5) & (roof - ground_filled > 3.0)

    # --- roof colour per cell (3x3 median inside the building) ------------------------
    sm = np.stack([ndi.median_filter(rgb[..., c], size=3) for c in range(3)], -1)
    inside = (lab > 0) & np.isfinite(roof)
    names = list(ROOF_PALETTE)
    cell_names, _ = quantise(sm[inside], ROOF_PALETTE)
    roof_block = np.full(lab.shape, 255, np.uint8)
    roof_block[inside] = [names.index(n) for n in cell_names]

    roofY = np.where(np.isfinite(roof), to_y(np.nan_to_num(roof)), -1).astype(np.int16)
    baseY = np.where(open_below, to_y(np.nan_to_num(base)), -1).astype(np.int16)
    # Wall returns labelled vegetation just outside footprints are not trees: require green
    # NAIP (NDVI, 3x3 max) and 2 m clearance from any footprint.
    green = ndi.maximum_filter(ndvi, size=3) > 0.1
    can = np.where((lab == 0) & (dist >= 2) & green & np.isfinite(rasters['canopy']) &
                   (rasters['canopy'] - ground_filled > 2.0), rasters['canopy'], np.nan)
    canopyY = np.where(np.isfinite(can), to_y(np.nan_to_num(can)), -1).astype(np.int16)
    np.savez_compressed(out / 'rasters.npz', roofY=roofY, baseY=baseY, roof_block=roof_block,
                        inferred=filled.astype(np.uint8), canopyY=canopyY,
                        groundY=to_y(ground_filled).astype(np.int16), blocks=np.array(names),
                        layout=np.array('[z, x]; x = east from E0, z = south from N0; world Y'))

    # --- per-building records ---------------------------------------------------------
    m = lab > 0
    key = lab[m]
    stats = _group(key, np.column_stack([roof[m], observed[m], open_below[m], roof_block[m]]), lambda v: v)
    colours = {y: building_colours(d['rgb'], d['valid'], lab, None) for y, d in naip_years.items()}
    recs = []
    for bid, b in blds.items():
        v = stats.get(bid)
        r = {'id': bid, 'name': b.get('name', ''), 'type': b.get('type'), 'osm_h': b.get('h')}
        if v is None:
            r['status'] = 'no-cells'; recs.append(r); continue
        z = v[:, 0]; z = z[np.isfinite(z)]
        g = gb.get(bid, float(np.nanmedian(ground_filled[lab == bid])))
        if not len(z):
            r['status'] = 'no-lidar'; recs.append(r); continue
        h = np.percentile(z, [50, 95, 100]) - g
        iqr = np.subtract(*np.percentile(z, [75, 25]))
        shape = 'flat' if iqr < 0.6 else ('pitched' if h[1] < 25 else 'stepped')
        blk, cnt = np.unique(v[:, 3].astype(int), return_counts=True)
        r.update({'status': 'ok', 'cells': int(len(v)), 'observed_fraction': float(v[:, 1].mean()),
                  'ground_elev': round(float(g), 2), 'groundY': int(to_y(g)),
                  'height_m': {'median': round(float(h[0]), 2), 'p95': round(float(h[1]), 2),
                               'max': round(float(h[2]), 2)},
                  'roofY_max': int(to_y(z.max())), 'roof_iqr_m': round(float(iqr), 2), 'roof_shape': shape,
                  'open_below_cells': int(v[:, 2].sum()),
                  'roof_block_main': names[int(blk[cnt.argmax()])] if blk[cnt.argmax()] != 255 else None,
                  'roof_rgb_by_year': {str(y): c[bid][:3] for y, c in colours.items() if bid in c},
                  'osm_vs_lidar_m': round(float(h[1] - (b.get('h') or 0)), 1),
                  'sources': {'geometry': 'USGS 3DEP Cook County 2017 LiDAR (public domain)',
                              'colour': 'USDA NAIP (public domain)'}})
        recs.append(r)
    (out / 'buildings.json').write_text(json.dumps({'grid': GRID.to_dict(), 'buildings': recs}, indent=0))
    ok = [r for r in recs if r.get('status') == 'ok']
    log(f'{len(ok)}/{len(recs)} buildings with LiDAR; median observed fraction '
        f'{np.median([r["observed_fraction"] for r in ok]):.2f}')
    return recs
