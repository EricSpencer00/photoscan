"""Reproduce the Chicago Water Tower evaluation in the README.

Inputs (created by the CLI, see README "Reproduce"):
  runs/photos-water-tower/          Commons photos + photos.json
  runs/sfm-tower/                   learned SfM on the 28 tower-titled photos (+ dense cache)
  runs/lidar-water-tower-2017-all/  USGS EPT 2017 crop (anchor)
  2022 ISGS county LiDAR crop       holdout reference (EarthCraft frozen crop; pass with --ref)

Experiments
  A  anchor: 2017 LiDAR of the whole tower          score: 2022 LiDAR, whole tower
  B  anchor: 2017 LiDAR below 200 m elevation only  score: 2022 LiDAR above 200 m only
     (the anchor never sees the upper 30 m: tests whether photo shape/scale carry over)
  C  anchor: Commons geotags only, no LiDAR         score: 2022 LiDAR, whole tower
  floor: 2017 LiDAR itself scored against 2022 LiDAR (survey-to-survey noise)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer

from photoscan.cli import _anchor_points
from photoscan.evaluate import evaluate, point_metrics
from photoscan.footprints import osm_footprint, subject_points
from photoscan.fuse import Observations, fuse, carve
from photoscan.grid import TargetGrid
from photoscan.lidar import load_points, ground_raster
from photoscan.pipeline import cached_dense, anchor_subject, GEOM_CLASSES, _gps_init, transform_camera
from photoscan.provenance import PhotoSet
from photoscan.register import Similarity, estimate_up

LAT, LON = 41.8972, -87.62443
SPLIT_Z = 200.0

ap = argparse.ArgumentParser()
ap.add_argument('--runs', default='runs')
ap.add_argument('--ref', required=True, help='2022 ISGS Cook County LiDAR crop (.npz with xyz, classification)')
ap.add_argument('--ref-crs', default='runs/water-tower-2022.crs.wkt')
ap.add_argument('--out', default='runs/eval-water-tower.json')
a = ap.parse_args()
R = Path(a.runs)

lid = R / 'lidar-water-tower-2017-all'
grid = TargetGrid.from_json(lid / 'grid.json')
ps = PhotoSet(R / 'photos-water-tower').verify()
xyz17, cls17 = load_points(lid / 'points.npz')
_, ground = _anchor_points(lid, grid)
fp, fmeta = osm_footprint(LAT, LON, grid.crs, cache=lid / f'osm-{LAT:.5f}-{LON:.5f}.json')
sub17 = subject_points(xyz17, cls17, fp, ground=ground, grid=grid)
crs22 = Path(a.ref_crs).read_text()
xyz22, cls22 = load_points(a.ref, crs22, grid)
sub22 = subject_points(xyz22, cls22, fp, ground=ground, grid=grid)
subject = np.array(Transformer.from_crs(4326, grid.crs, always_xy=True).transform(LON, LAT))
inside = lambda p, buf=1.0: p[np.array([fp.buffer(buf).contains(__import__('shapely').geometry.Point(x, y))
                                        for x, y in p[:, :2]])] if len(p) else p

sfm = R / 'sfm-tower'
cams, pts, cols, errs, scls, obs, fits, depths = cached_dense(sfm / 'model', ps, cache=sfm / 'dense-s4.npz')
cams = {k: cams[k] for k in fits} or cams
sparse = pts[np.isin(scls, GEOM_CLASSES) & (errs < 2.0)]
geom = np.isin(obs.cls, GEOM_CLASSES)


def score(T, label, upper_only=False):
    sp = inside(T(sparse))
    dn = T(obs.enz[geom])
    dn = dn[np.hypot(*(dn[:, :2] - subject).T) < 25]
    dn = inside(dn)
    ref = sub22
    if upper_only:
        sp, dn, ref = sp[sp[:, 2] > SPLIT_Z], dn[dn[:, 2] > SPLIT_Z], ref[ref[:, 2] > SPLIT_Z]
    w = Observations(T(obs.enz), obs.rgb, obs.cls, obs.conf, obs.photo, obs.grey)
    vox = fuse(w, grid)
    names = [k for k in cams if k in depths]
    vox = carve(vox, [transform_camera(cams[k], T) for k in names], [depths[k] * T.s for k in names])
    keep = vox.select(min_support=0.3, min_views=2, min_confidence=0.6)
    vc = grid.cell_centres(vox.cells[keep])
    vc = inside(vc, 0.5)
    if upper_only:
        vc = vc[vc[:, 2] > SPLIT_Z]
    np.save(R / f'eval-voxels-{label.split()[0]}-{int(upper_only)}.npy', vc)
    top = lambda q: float(np.percentile(q[:, 2], 99.5))
    return {'label': label, 'transform': T.to_dict(),
            'top_height_error_m': top(vc) - top(ref) if len(vc) else None,
            'sparse_sfm_points': point_metrics(sp, ref) if len(sp) else None,
            'dense_photo_points': point_metrics(dn, ref) if len(dn) else None,
            'fused_voxels_1m': evaluate(vc, ref, grid) if len(vc) else None}


report = {'subject': {'name': 'Chicago Water Tower', 'osm': fmeta, 'lat': LAT, 'lon': LON,
                      'anchor_points_2017': len(sub17), 'holdout_points_2022': len(sub22)},
          'photos': {'registered': len(cams), 'input': 28, 'attribution': ps.attributions(
              [r for r in ps.records if r.file in cams])}}
log = lambda m: print(m, flush=True)

TA, rA = anchor_subject(cams, pts, scls, errs, xyz17, ps, grid, subject, 15.0, ground, log, sub17)
report['A_full_anchor'] = {**score(TA, 'anchor 2017 whole tower; score 2022 whole tower'), 'anchor': rA}

TB, rB = anchor_subject(cams, pts, scls, errs, xyz17, ps, grid, subject, 15.0, ground, log,
                        sub17[sub17[:, 2] <= SPLIT_Z])
report['B_height_split'] = {**score(TB, f'anchor 2017 below {SPLIT_Z} m; score 2022 above {SPLIT_Z} m',
                                    upper_only=True), 'anchor': rB}

up = estimate_up(list(cams.values()))
T0, n = _gps_init(cams, ps, grid, up)
if T0 is not None:
    # Geotags carry no altitude: place the photo cloud's base on the DEM ground (no LiDAR geometry used).
    gz = float(np.nanmedian(ground_raster(xyz17, cls17, grid)))
    m = T0(sparse)
    near = np.hypot(*(m[:, :2] - subject).T) < 30
    TC = Similarity(T0.s, T0.R, T0.t + [0, 0, gz - np.percentile(m[near, 2] if near.any() else m[:, 2], 2)])
    report['C_geotags_only'] = {**score(TC, 'geotags + DEM ground only; score 2022 whole tower'),
                                'gps_inliers': n}

report['floor_lidar2017_vs_2022'] = {'points': point_metrics(sub17, sub22),
                                     'upper_points': point_metrics(sub17[sub17[:, 2] > SPLIT_Z],
                                                                   sub22[sub22[:, 2] > SPLIT_Z])}
Path(a.out).write_text(json.dumps(report, indent=2, default=float))


def row(name, m):
    if not m:
        return f'{name:44s} n/a'
    return (f'{name:44s} n={m["pred_points"]:6d} acc med {m["accuracy_median_m"]:.2f} p90 {m["accuracy_p90_m"]:.2f} '
            f'| compl med {m["completeness_median_m"]:.2f} | F@0.5 {m["fscore@0.5m"]:.2f} F@1 {m["fscore@1.0m"]:.2f}')


for k in ('A_full_anchor', 'B_height_split', 'C_geotags_only'):
    if k in report:
        r = report[k]
        print(k, 'scale', round(r['transform']['scale'], 3), 'top height error', r['top_height_error_m'])
        print(' ', row('sparse SfM points', r['sparse_sfm_points']))
        print(' ', row('dense photo points', r['dense_photo_points']))
        v = r['fused_voxels_1m']
        if v:
            print(' ', row('fused 1 m voxels (centres)', v['points']), '| IoU', round(v['voxels_1m']['iou'], 2),
                  'within1', round(v['voxels_1m']['pred_within_1_cell'], 2), '| roof', v['roof_raster_1m'])
print('floor', row('LiDAR 2017 vs 2022', report['floor_lidar2017_vs_2022']['points']))

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
vc = np.load(R / 'eval-voxels-anchor-0.npy')
fig, ax = plt.subplots(1, 3, figsize=(18, 7))
for i, (u, v, t) in enumerate([(0, 1, 'plan'), (0, 2, 'east-up'), (1, 2, 'north-up')]):
    ax[i].scatter(sub22[:, u], sub22[:, v], s=0.2, c='grey', label='2022 LiDAR (holdout)')
    ax[i].scatter(vc[:, u], vc[:, v], s=3, c='tab:red', alpha=0.5, label='photo voxels (A)')
    ax[i].set_aspect('equal'); ax[i].set_title(t)
ax[0].legend(loc='upper right', fontsize=8)
plt.savefig('docs/water-tower-eval.png', dpi=70, bbox_inches='tight')
