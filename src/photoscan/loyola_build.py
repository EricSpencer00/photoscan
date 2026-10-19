"""loyola-timelapse preset of ``photoscan.buildings`` (format kept stable for worldgen).

``rasters.npz`` keys worldgen reads (roofY, roof_block, blocks, plus baseY, inferred, canopyY,
groundY) are unchanged: [z, x], world Y = round(64 + elev - 176.2). New since v1 of the preset:
``inferred`` may also be 2 (tags) or 3 (type default) for footprints with no usable LiDAR, and
``label``/``schema`` keys are added. ``buildings.json`` keeps the earlier fields (id = worldgen
building id, type, osm_h, osm_vs_lidar_m) and gains tiers, confidence and the generic fields.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .buildings import Footprints, columns, summarise, SCHEMA, INFERRED, ROOF_PALETTE  # noqa: F401
from .loyola import GRID, labels as load_labels, buildings as load_buildings


def footprints():
    """worldgen's label raster + static.json records as Footprints (index == worldgen id)."""
    blds = load_buildings()
    recs = [None] * max(b['id'] for b in blds)
    for b in blds:
        props = {'building': b.get('type'), 'name': b.get('name', '')}
        if b.get('levels'):
            props['building:levels'] = b['levels']
        recs[b['id'] - 1] = {'id': b['id'], 'name': b.get('name', ''), 'props': props, 'osm_h': b.get('h'),
                             'type': b.get('type')}
    recs = [r or {'id': i + 1, 'name': '', 'props': {}} for i, r in enumerate(recs)]
    return Footprints.from_labels(load_labels(), recs, source='loyola-timelapse static.json/static.npz')


def build(rasters: dict, naip_years: dict, out_dir, log=print):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fp = footprints()
    latest = naip_years[max(naip_years)] if naip_years else None
    prod, aux = columns(GRID, fp, rasters, latest, log=log)
    np.savez_compressed(out / 'rasters.npz', **prod, schema=np.array(SCHEMA),
                        layout=np.array('[z, x]; x = east from E0, z = south from N0; world Y'))
    recs = summarise(GRID, fp, prod, aux, naip_years)
    for r, f in zip(recs, fp.records):          # legacy fields worldgen/README rely on
        r['type'] = f.get('type'); r['osm_h'] = f.get('osm_h')
        if 'height_m' in r and f.get('osm_h') is not None:
            r['osm_vs_lidar_m'] = round(r['height_m']['p95'] - f['osm_h'], 1)
        r['sources'] = {'geometry': 'USGS 3DEP Cook County 2017 LiDAR (public domain)',
                        'colour': 'USDA NAIP (public domain)'}
    (out / 'buildings.json').write_text(json.dumps({'schema': SCHEMA, 'grid': GRID.to_dict(),
                                                    'inferred_codes': INFERRED, 'buildings': recs}, indent=0))
    (out / 'manifest.json').write_text(json.dumps({'schema': SCHEMA, 'preset': 'loyola', 'grid': GRID.to_dict(),
                                                   'ept_project': 'USGS_LPC_IL_4County_Cook_2017_LAS_2019',
                                                   'naip_years': sorted(naip_years)}, indent=1))
    ok = [r for r in recs if r.get('status') == 'ok']
    log(f'{len(ok)}/{len(recs)} buildings with LiDAR; median observed fraction '
        f'{np.median([r["observed_fraction"] for r in ok]):.2f}')
    return recs
