"""photoscan command line.

  photoscan demo     --out DIR                                # the whole pipeline offline, on bundled data
  photoscan photos   --near LAT,LON --radius M --out DIR      # Commons photos + attribution
  photoscan lidar    --near LAT,LON --radius M --out DIR      # USGS EPT crop -> points.npz + grid.json
  photoscan sfm      PHOTOS OUT [--features learned|sift]     # DISK+LightGlue -> COLMAP
  photoscan reconstruct --photos DIR --sfm DIR --lidar DIR --out DIR [--gps-only]
  photoscan reconstruct ... --subject LAT,LON                  # object-centric anchoring to one building
  photoscan lidar-buildings --bbox W,S,E,N | --grid grid.json [--footprints f.geojson] [--naip 2023] --out DIR
  photoscan eval     --export DIR --ref POINTS.npz [--ref-crs FILE|EPSG] [--subject LAT,LON]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .grid import TargetGrid


def _latlon(s):
    a, b = s.split(',')
    return float(a), float(b)


def cmd_photos(a):
    from .provenance import _commons, commons_fetch, commons_category
    if a.category:
        titles = commons_category(a.category, a.limit)
    else:
        lat, lon = _latlon(a.near)
        r = _commons({'action': 'query', 'list': 'geosearch', 'gscoord': f'{lat}|{lon}', 'gsradius': a.radius,
                      'gsnamespace': 6, 'gslimit': 500})
        titles = [x['title'] for x in r['query']['geosearch']]
    titles = [t for t in titles if t.lower().endswith(('.jpg', '.jpeg', '.png'))][:a.limit]
    recs = commons_fetch(titles, a.out, width=a.width)
    print(f'{len(recs)} open-licence photos -> {a.out}/photos.json')


def cmd_lidar(a):
    from .lidar import ept_crop, COOK_2017
    lat, lon = _latlon(a.near)
    if a.frame:
        grid = TargetGrid.in_frame(json.loads(Path(a.frame).read_text()), lat, lon, a.radius)
    else:
        grid = TargetGrid.around(lat, lon, a.radius, a.crs)
    project = a.project or COOK_2017
    if project == 'auto':
        project = _auto_ept(grid, a.cache)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # All classes except noise: provider classes are unreliable per building (see footprints.py).
    enz, cls, manifest = ept_crop(grid, Path(a.cache).expanduser(), project,
                                  classes=(1, 2, 3, 4, 5, 6, 9, 10, 11, 13, 14, 15, 17, 19, 20))
    if not len(enz):
        raise SystemExit(f'{project} has no returns here; pass --project NAME or --project auto')
    np.savez_compressed(out / 'points.npz', xyz=enz, classification=cls)
    (out / 'grid.json').write_text(json.dumps(grid.to_dict(), indent=1))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(f'{len(enz)} points, classes {dict(zip(*np.unique(cls, return_counts=True)))}')


def _auto_ept(grid, cache):
    from .buildings import find_ept
    found = [c for c in find_ept(grid, Path(cache).expanduser() / 'resources.geojson') if c['covers']]
    if not found:
        raise SystemExit('No USGS EPT project fully covers this area')
    print(f"EPT: {found[0]['name']}")
    return found[0]['name']


def cmd_sfm(a):
    from .sfm import run_subprocess
    if a.features == 'learned':
        from .learned_match import extract_and_match
        Path(a.out).mkdir(parents=True, exist_ok=True)
        extract_and_match(a.photos, Path(a.out) / 'matches.npz')
    print(json.dumps(run_subprocess(a.photos, a.out, a.features), indent=1))


def _anchor_points(lidar_dir, grid, footprint_radius=None, centre=None):
    from .lidar import load_points, ground_raster, BUILDING
    xyz, cls = load_points(Path(lidar_dir) / 'points.npz')
    ground = ground_raster(xyz, cls, grid)
    if np.isnan(ground).any():  # fill holes under buildings with neighbourhood median
        from scipy.interpolate import griddata
        r, c = np.nonzero(np.isfinite(ground))
        rr, cc = np.nonzero(np.isnan(ground))
        ground[rr, cc] = griddata((r, c), ground[r, c], (rr, cc), method='nearest')
    cells = grid.to_cells(xyz)
    ok = grid.inside(cells)
    hag = np.full(len(xyz), np.nan)
    hag[ok] = xyz[ok, 2] - ground[cells[ok, 2], cells[ok, 0]]
    building = (cls == BUILDING) | ((cls == 1) & (hag > 2.5))
    if footprint_radius is not None and centre is not None:
        building &= np.hypot(xyz[:, 0] - centre[0], xyz[:, 1] - centre[1]) <= footprint_radius
    return xyz[building], ground


def cmd_reconstruct(a, predictor=None):
    from .provenance import PhotoSet
    from .pipeline import reconstruct
    from . import export
    grid = TargetGrid.from_json(Path(a.lidar) / 'grid.json')
    photos = PhotoSet(a.photos).verify()
    ref, ground = _anchor_points(a.lidar, grid)
    subject = subject_pts = None
    if a.subject:
        from pyproj import Transformer
        from .footprints import osm_footprint, subject_points
        from .lidar import load_points
        lat, lon = _latlon(a.subject)
        subject = np.array(Transformer.from_crs(4326, grid.crs, always_xy=True).transform(lon, lat))
        fp, fmeta = osm_footprint(lat, lon, grid.crs, cache=a.osm or Path(a.lidar) / f'osm-{lat:.5f}-{lon:.5f}.json')
        xyz, cls = load_points(Path(a.lidar) / 'points.npz')
        subject_pts = subject_points(xyz, cls, fp, ground=ground, grid=grid)
        print(f'subject: OSM way {fmeta["osm_way"]} {fmeta["tags"].get("name", "")}, {len(subject_pts)} LiDAR points')
    vox, world, T, report = reconstruct(Path(a.sfm) / 'model', photos, grid, ref, ground, stride=a.stride,
                                        use_lidar=not a.gps_only, cache=Path(a.sfm) / f'dense-s{a.stride}.npz',
                                        subject=subject, subject_radius=a.subject_radius, subject_points=subject_pts,
                                        predictor=predictor)
    keep = vox.select(min_support=a.min_support, min_views=a.min_views, min_confidence=a.min_confidence)
    # Keep voxels above ground only (ground is the DEM's job).
    gy = np.floor(ground[vox.cells[:, 2].clip(0, grid.depth - 1), vox.cells[:, 0].clip(0, grid.width - 1)]
                  + grid.y_offset).astype(int)
    keep &= vox.cells[:, 1] > gy
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out.rstrip('/') + '-points.npz',
                        xyz=world.enz.astype(np.float32), cls=world.cls.astype(np.uint8), conf=world.conf.astype(np.float32))
    man = export.write(a.out, vox, keep, {
        'transform_sfm_to_grid': T.to_dict(), 'reconstruction': report,
        'selection': {'min_support': a.min_support, 'min_views': a.min_views, 'min_confidence': a.min_confidence},
        'attribution': photos.attributions(), 'lidar_anchor': json.loads((Path(a.lidar) / 'manifest.json').read_text())['source'],
        'limits': ['Unobserved surfaces are absent, not empty.',
                   'Colour is photographed appearance (lighting, season), not reflectance.',
                   'Monocular depth is fitted per image to SfM points; errors grow with distance.']},
        overwrite=a.overwrite)
    print(json.dumps({k: man[k] for k in ('voxels', 'blocks')}, indent=1))


def cmd_eval(a):
    """Score an export against reference LiDAR (ideally a different survey than the anchor)."""
    from .evaluate import evaluate
    from .footprints import osm_footprint, subject_points
    from .lidar import load_points, ground_raster
    from . import export
    cells, names, man = export.load(a.export)
    grid = TargetGrid.from_json(man['grid'])
    crs = Path(a.ref_crs).read_text() if a.ref_crs and Path(a.ref_crs).exists() else a.ref_crs
    ref_xyz, ref_cls = load_points(a.ref, crs, grid)
    ground = ground_raster(ref_xyz, ref_cls, grid)
    pred = grid.cell_centres(cells)
    if a.subject:
        from shapely import contains_xy
        lat, lon = _latlon(a.subject)
        fp, meta = osm_footprint(lat, lon, grid.crs, cache=a.osm)
        ref = subject_points(ref_xyz, ref_cls, fp, ground=ground, grid=grid)
        pred = pred[contains_xy(fp.buffer(0.5), pred[:, 0], pred[:, 1])]
        scope = {'subject': a.subject, 'osm': meta}
    else:
        ref, _ = _anchor_points_from(ref_xyz, ref_cls, grid)
        scope = {'subject': None, 'note': 'whole grid; provider building classes only'}
    rep = evaluate(pred, ref, grid)
    rep['scope'] = {**scope, 'reference': a.ref}
    (Path(a.export) / 'evaluation.json').write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps(rep, indent=2, default=float))


def cmd_lidar_buildings(a):
    """LiDAR -> per-column building rasters + per-building summaries (photoscan-buildings-v1)."""
    from .buildings import Footprints, build_buildings, find_ept
    if a.grid or a.points:
        grid = TargetGrid.from_json(a.grid or Path(a.points) / 'grid.json')
    elif a.bbox:
        from pyproj import Transformer
        w, s_, e, n = map(float, a.bbox.split(','))
        crs = a.crs or _utm_for(( w + e) / 2, (s_ + n) / 2)
        to = Transformer.from_crs(4326, crs, always_xy=True)
        xs, ys = to.transform([w, e, w, e], [s_, s_, n, n])
        west, north = np.floor(min(xs) / a.cell) * a.cell, np.ceil(max(ys) / a.cell) * a.cell
        grid = TargetGrid(crs, float(west), float(north), int(np.ceil((max(xs) - west) / a.cell)),
                          int(np.ceil((north - min(ys)) / a.cell)), a.cell, a.y_offset, a.y_round)
    else:
        raise SystemExit('--grid, --points or --bbox required')
    if a.list_ept:
        for r in find_ept(grid, Path(a.cache).expanduser() / 'resources.geojson')[:10]:
            print(r)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'grid.json').write_text(json.dumps(grid.to_dict(), indent=1))
    if a.footprints:
        fp = Footprints.from_geojson(a.footprints, grid, id_prop=a.id_prop)
    else:
        fp = Footprints.from_osm(grid, cache=a.osm or out / 'osm.json')
    print(f'{len(fp.records)} footprints on a {grid.width}x{grid.depth} grid ({grid.crs})')
    points = None
    if a.points:
        from .lidar import load_points
        points = (*load_points(Path(a.points) / 'points.npz'),
                  json.loads((Path(a.points) / 'manifest.json').read_text()))
    build_buildings(grid, fp, out, ept=a.ept, points=points, naip_years=[int(y) for y in a.naip.split(',')] if a.naip else (),
                    spike_m=a.spike_m, cache=Path(a.cache).expanduser(),
                    max_bytes=int(a.max_gb * 2**30) if a.max_gb else None, overwrite=a.overwrite)


def _utm_for(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return f'EPSG:{32600 + zone if lat >= 0 else 32700 + zone}'


def _anchor_points_from(xyz, cls, grid):
    from .lidar import ground_raster, BUILDING
    ground = ground_raster(xyz, cls, grid)
    cells = grid.to_cells(xyz)
    ok = grid.inside(cells)
    g = np.full(len(xyz), np.nan)
    g[ok] = ground[cells[ok, 2], cells[ok, 0]]
    gm = np.nanmedian(ground)
    hag = xyz[:, 2] - np.where(np.isfinite(g), g, gm)
    return xyz[(cls == BUILDING) | ((np.isin(cls, (1, 15, 19))) & (hag > 2.5))], ground


def cmd_demo(a):
    from .demo import run
    run(a.out, sfm=a.sfm, seed=a.seed)


def parser():
    ap = argparse.ArgumentParser(prog='photoscan', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('photos'); p.add_argument('--near'); p.add_argument('--category'); p.add_argument('--radius', type=int, default=150)
    p.add_argument('--limit', type=int, default=150); p.add_argument('--width', type=int, default=1600); p.add_argument('--out', required=True)
    p.set_defaults(fn=cmd_photos)
    p = sub.add_parser('lidar'); p.add_argument('--near', required=True); p.add_argument('--radius', type=float, default=64)
    p.add_argument('--crs', default='EPSG:32616'); p.add_argument('--project', help="USGS EPT name or 'auto' (default: Cook County 2017)")
    p.add_argument('--frame', help='EarthCraft frame JSON (crs, west, north, vertical_offset_m): grid cells become its blocks')
    p.add_argument('--out', required=True)
    p.add_argument('--cache', default='~/.cache/photoscan/ept'); p.set_defaults(fn=cmd_lidar)
    p = sub.add_parser('sfm'); p.add_argument('photos'); p.add_argument('out')
    p.add_argument('--features', default='learned', choices=['learned', 'sift']); p.set_defaults(fn=cmd_sfm)
    p = sub.add_parser('reconstruct')
    for k in ('photos', 'sfm', 'lidar', 'out'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--gps-only', action='store_true'); p.add_argument('--stride', type=int, default=4)
    p.add_argument('--subject', help='LAT,LON of the one building the photos are about (object-centric anchoring)')
    p.add_argument('--osm', help='saved Overpass response to use instead of querying OSM')
    p.add_argument('--subject-radius', type=float, default=15.0)
    p.add_argument('--min-support', type=float, default=0.3); p.add_argument('--min-views', type=int, default=2)
    p.add_argument('--min-confidence', type=float, default=0.6); p.add_argument('--overwrite', action='store_true')
    p.set_defaults(fn=cmd_reconstruct)
    p = sub.add_parser('eval'); p.add_argument('--export', required=True); p.add_argument('--ref', required=True)
    p.add_argument('--ref-crs', help='CRS of the reference points (EPSG code or a WKT file); default: grid CRS')
    p.add_argument('--subject', help='LAT,LON: score only that OSM building')
    p.add_argument('--osm', help='saved Overpass response to use instead of querying OSM')
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser('lidar-buildings', help='LiDAR -> building rasters for any grid/footprints/EPT source')
    p.add_argument('--bbox', help='W,S,E,N in lon/lat (grid built in UTM unless --crs)')
    p.add_argument('--grid', help='grid.json: crs, west, north, width, depth, cell, y_offset, y_round')
    p.add_argument('--crs'); p.add_argument('--cell', type=float, default=1.0)
    p.add_argument('--y-offset', type=float, default=0.0); p.add_argument('--y-round', default='floor', choices=['floor', 'round'])
    p.add_argument('--footprints', help='GeoJSON footprints (default: OSM buildings in the grid via Overpass)')
    p.add_argument('--id-prop', default='id')
    p.add_argument('--osm', help='saved Overpass response to use instead of querying OSM')
    p.add_argument('--points', help="use the crop written by 'photoscan lidar' (its grid too) instead of downloading")
    p.add_argument('--ept', default='auto', help="USGS EPT project name, or 'auto' (newest full cover)")
    p.add_argument('--list-ept', action='store_true', help='list EPT projects covering the grid and exit')
    p.add_argument('--naip', help='NAIP years for roof colour, e.g. 2023 or 2019,2023')
    p.add_argument('--spike-m', type=float, default=6.0)
    p.add_argument('--cache', default='~/.cache/photoscan/ept', help='EPT cache directory (caller-owned)')
    p.add_argument('--max-gb', type=float, help='cap on EPT bytes downloaded by this run')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--out', required=False, default='runs/lidar-buildings')
    p.set_defaults(fn=cmd_lidar_buildings)
    p = sub.add_parser('demo', help='run LiDAR buildings and photo reconstruction offline on bundled data')
    p.add_argument('--out', default='runs/demo'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--sfm', default='simulated', choices=['simulated', 'sift'],
                   help='sift: run real COLMAP on the rendered photos (needs the sfm extra)')
    p.set_defaults(fn=cmd_demo)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
