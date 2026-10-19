"""Merge per-cluster façade colours into one file worldgen can place directly.

  python scripts/loyola_merge.py PHOTO_RUNS PRODUCT_DIR

Writes PRODUCT_DIR/facades.npz: x, y, z (world blocks), block (str), window (0..1 share of
window pixels), views, bid, cluster; and PRODUCT_DIR/photo_report.json (per cluster status,
anchor residuals, holdout metrics, attribution).
"""
import json
import sys
from pathlib import Path

import numpy as np

from photoscan.blocks import quantise, PALETTE
from photoscan.provenance import PhotoSet

runs, prod = Path(sys.argv[1]), Path(sys.argv[2])
ps = PhotoSet(runs.parent / 'photos-loyola-all')
by_file = {r.file: r for r in ps.records}
acc = {}
report = []
for d in sorted(runs.glob('c*/done.json'), key=lambda p: int(p.parent.name[1:])):
    r = json.loads(d.read_text())
    k = int(d.parent.name[1:])
    entry = {'cluster': k, 'status': r['status'], 'photos': len(r.get('files', [])),
             'registered': r.get('sfm', {}).get('registered_images'),
             'subject_id': r.get('subject_id'), 'facade': r.get('facade')}
    if 'anchor' in r:
        entry['anchor'] = {x: r['anchor'][x] for x in ('accuracy_median_m', 'coverage_median_m', 'scale_prior')}
        entry['anchor']['scale'] = r['transform']['scale']
    if r.get('holdout_upper_half'):
        h = r['holdout_upper_half']
        entry['holdout_upper_half'] = {x: h[x] for x in ('pred_points', 'ref_points', 'accuracy_median_m',
                                                          'accuracy_p90_m', 'completeness_median_m', 'fscore@1.0m')}
    if r['status'] == 'anchored':
        entry['attribution'] = [by_file[f].attribution() for f in r['files'] if f in by_file]
    if r['status'] == 'anchored' and (entry['registered'] or 0) < 8:
        # 3-7 images give a fragile model (and here swept in unrelated photos): don't colour walls.
        entry['status'] = r['status'] = 'anchored-too-few-views'
        entry.pop('attribution', None)
    report.append(entry)
    f = d.parent / 'facade.npz'
    if r['status'] != 'anchored' or not f.exists():
        continue
    v = np.load(f)
    for i in range(len(v['x'])):
        key = (int(v['x'][i]), int(v['y'][i]), int(v['z'][i]))
        w = float(v['weight'][i])
        a = acc.setdefault(key, [np.zeros(3), 0.0, 0.0, 0, int(v['bid'][i]), k])
        a[0] += v['rgb'][i] * w; a[1] += w; a[2] += v['window'][i] * w; a[3] += int(v['views'][i])

keys = list(acc)
if keys:
    rgb = np.array([acc[k][0] / acc[k][1] for k in keys])
    window = np.array([acc[k][2] / acc[k][1] for k in keys])
    names, _ = quantise(rgb, PALETTE)
    names = np.where(window > 0.5, 'minecraft:black_stained_glass', np.array(names))
    np.savez_compressed(prod / 'facades.npz', x=np.array([k[0] for k in keys]), y=np.array([k[1] for k in keys]),
                        z=np.array([k[2] for k in keys]), block=names.astype(str), rgb=rgb.round().astype(np.uint8),
                        window=window, views=np.array([acc[k][3] for k in keys]),
                        bid=np.array([acc[k][4] for k in keys]), cluster=np.array([acc[k][5] for k in keys]))
(prod / 'photo_report.json').write_text(json.dumps(report, indent=1, default=float))
anch = [e for e in report if e['status'] == 'anchored']
print(f'{len(report)} clusters, {len(anch)} anchored, {len(keys)} façade voxels coloured on '
      f'{len({acc[k][4] for k in keys})} buildings')
