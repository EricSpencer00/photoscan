"""Photo clusters -> anchored cameras -> façade colours for loyola-timelapse buildings.

  python scripts/loyola_photos.py PHOTOS OUT plan      # cluster geotags, write OUT/clusters.json
  python scripts/loyola_photos.py PHOTOS OUT next      # process the next unfinished cluster, then exit
Each cluster step checkpoints to OUT/c<k>/; run 'next' in a shell loop (survives SIGTERM).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer

from photoscan.provenance import PhotoSet
from photoscan.loyola import GRID, labels, to_y

photos, out, cmd = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
ps = PhotoSet(photos)
to = Transformer.from_crs(4326, GRID.crs, always_xy=True)


def _name_index():
    """OSM building names -> ids, for matching photo titles (Commons titles usually name the subject)."""
    import re
    from photoscan.loyola import buildings
    idx = {}
    for b in buildings():
        n = (b.get('name') or '').lower()
        n = re.sub(r'\b(hall|building|center|centre|chapel|church|the|of|loyola|university|chicago)\b', ' ', n)
        n = ' '.join(w for w in re.split(r'[^a-z0-9]+', n) if len(w) > 3)
        if len(n) >= 5:
            idx.setdefault(n, []).append(b['id'])
    return idx


def _subject_from_title(title, idx):
    import re
    t = ' '.join(re.split(r'[^a-z0-9]+', title.lower()))
    hits = [(len(n), ids) for n, ids in idx.items() if all(w in t.split() for w in n.split())]
    return max(hits)[1][0] if hits else None


def plan(link=45.0, min_size=4):
    from scipy.cluster.hierarchy import fcluster, linkage
    idx = _name_index()
    recs = [r for r in ps.records if r.gps]
    named, rest = {}, []
    for r in recs:
        bid = _subject_from_title(r.id, idx)
        (named.setdefault(bid, []).append(r) if bid else rest.append(r))
    clusters = []
    for bid, rs in named.items():
        if len(rs) >= min_size:
            xy = np.array([to.transform(r.gps[1], r.gps[0]) for r in rs])
            clusters.append({'files': [r.file for r in rs], 'centre': xy.mean(0).tolist(), 'subject': int(bid)})
        else:
            rest += rs
    xy = np.array([to.transform(r.gps[1], r.gps[0]) for r in rest])
    lab = fcluster(linkage(xy, 'single'), link, 'distance')
    for k in np.unique(lab):
        m = np.flatnonzero(lab == k)
        if len(m) >= min_size:
            clusters.append({'files': [rest[i].file for i in m], 'centre': xy[m].mean(0).tolist()})
    clusters.sort(key=lambda c: (-('subject' in c), -len(c['files'])))
    (out / 'clusters.json').write_text(json.dumps(clusters, indent=1))
    print(f'{len(clusters)} clusters ({sum("subject" in c for c in clusters)} named), '
          f'{sum(len(c["files"]) for c in clusters)} photos')


def _subject_walls(L, bid):
    from photoscan.facade import wall_faces, face_points
    prod = np.load(out.parent / 'loyola-product' / 'rasters.npz')
    info = json.loads((out.parent / 'loyola-product' / 'buildings.json').read_text())['buildings']
    g = {r['id']: r['groundY'] for r in info if r.get('id') == bid and r.get('status') == 'ok'}
    z, x = np.nonzero(L == bid)
    z0, z1, x0, x1 = z.min() - 1, z.max() + 2, x.min() - 1, x.max() + 2
    sl = (slice(z0, z1), slice(x0, x1))
    f = wall_faces(np.where(L[sl] == bid, bid, 0), prod['roofY'][sl], g)
    f['x'] = f['x'] + x0; f['z'] = f['z'] + z0
    return face_points(f, GRID)


def subject_lidar(L, bid, cache='~/.cache/photoscan/ept'):
    from photoscan.grid import TargetGrid
    from photoscan.lidar import ept_crop
    from photoscan.area import ALL_CLASSES
    z, x = np.nonzero(L == bid)
    x0, x1, z0, z1 = x.min() - 3, x.max() + 4, z.min() - 3, z.max() + 4
    tg = TargetGrid(GRID.crs, GRID.west + x0, GRID.north - z0, int(x1 - x0), int(z1 - z0), 1.0, GRID.y_offset)
    enz, cls, _ = ept_crop(tg, Path(cache).expanduser(), classes=ALL_CLASSES)
    c = GRID.to_cells(enz)
    ok = GRID.inside(c)
    on = np.zeros(len(enz), bool)
    on[ok] = L[c[ok, 2], c[ok, 0]] == bid
    ground = enz[(cls == 2)]
    gz = float(np.median(ground[:, 2])) if len(ground) else float(np.percentile(enz[:, 2], 2))
    pts = enz[on & ~np.isin(cls, (2, 7, 18)) & (enz[:, 2] > gz + 1.0)]
    return pts, gz


def process(k, c):
    from photoscan.sfm import run_subprocess
    d = out / f'c{k}'
    d.mkdir(exist_ok=True)
    if not (d / 'sfm.json').exists():
        from photoscan.learned_match import extract_and_match
        extract_and_match(photos, d / 'matches.npz', names=c['files'], log=None)
        try:
            run_subprocess(photos, d, 'learned', c['files'])
        except Exception as e:
            (d / 'sfm.json').write_text(json.dumps({'failed': str(e)}))
    sfm = json.loads((d / 'sfm.json').read_text())
    if 'failed' in sfm or sfm.get('registered_images', 0) < 3:
        (d / 'done.json').write_text(json.dumps({'status': 'sfm-failed', 'sfm': sfm})); return
    from photoscan.pipeline import cached_dense, anchor_subject, transform_camera, GEOM_CLASSES
    cams, pts, cols, errs, scls, obs, fits, depths = cached_dense(d / 'model', ps, cache=d / 'dense-s4.npz')
    cams = {n: cams[n] for n in fits} or cams
    if len(cams) < 3:
        (d / 'done.json').write_text(json.dumps({'status': 'too-few-depth-fits'})); return
    L = labels()
    # Candidate subjects: buildings with footprint cells within 70 m of the geotag centroid,
    # largest exposed area first (photos are usually of the big building nearby).
    cx, cz = c['centre'][0] - GRID.west, GRID.north - c['centre'][1]
    win = L[max(0, int(cz) - 70):int(cz) + 70, max(0, int(cx) - 70):int(cx) + 70]
    ids, cnt = np.unique(win[win > 0], return_counts=True)
    cand = [c['subject']] if 'subject' in c else [int(i) for i in ids[np.argsort(-cnt)][:6]]
    best = None
    log = lambda m: None
    for bid in cand:
        sub, gz = subject_lidar(L, bid)
        if len(sub) < 200:
            continue
        z, x = np.nonzero(L == bid)
        cen = GRID.cell_centres(np.column_stack((x, np.zeros_like(x), z)))[:, :2].mean(0)
        radius = max(15.0, 0.5 * np.hypot(np.ptp(x), np.ptp(z)) + 8)
        walls = _subject_walls(L, bid)
        try:
            T, rep = anchor_subject(cams, pts, scls, errs, sub, ps, GRID, cen, radius, gz, log, sub, walls)
        except Exception:
            continue
        score = rep['accuracy_median_m'] + rep['coverage_median_m']
        if best is None or score < best[0]:
            best = (score, bid, T, rep, sub, gz, cen, radius, walls)
    if best is None:
        (d / 'done.json').write_text(json.dumps({'status': 'no-anchor'})); return
    score, bid, T, rep, sub, gz, cen, radius, walls = best
    accepted = rep['accuracy_median_m'] < 1.5 and rep['coverage_median_m'] < 2.5
    # Height-split holdout on the chosen subject: anchor on the lower half, score the upper half.
    mid = np.median(sub[:, 2])
    holdout = None
    try:
        loww = (walls[0][walls[0][:, 2] <= mid], walls[1][walls[0][:, 2] <= mid])
        TB, rB = anchor_subject(cams, pts, scls, errs, sub, ps, GRID, cen, radius, gz, log,
                                sub[sub[:, 2] <= mid], loww)
        from photoscan.evaluate import point_metrics
        sp = TB(pts[np.isin(scls, GEOM_CLASSES) & (errs < 2)])
        sp = sp[(np.hypot(*(sp[:, :2] - cen).T) < radius) & (sp[:, 2] > mid)]
        ref_all = np.concatenate([sub, walls[0]])
        up = ref_all[ref_all[:, 2] > mid]
        if len(sp) > 20 and len(up) > 20:
            holdout = point_metrics(sp, up)
    except Exception:
        pass
    result = {'status': 'anchored' if accepted else 'rejected', 'subject_id': bid, 'anchor': rep,
              'transform': T.to_dict(), 'holdout_upper_half': holdout, 'sfm': sfm, 'files': c['files']}
    if accepted:
        result['facade'] = sample_facades(d, cams, T, L)
    (d / 'done.json').write_text(json.dumps(result, indent=1, default=float))


def sample_facades(d, cams, T, L):
    from photoscan import neural
    from photoscan.facade import wall_faces, face_points, FaceColours
    from photoscan.fuse import Cls
    from photoscan.pipeline import transform_camera
    prod = np.load(out.parent / 'loyola-product' / 'rasters.npz')
    info = json.loads((out.parent / 'loyola-product' / 'buildings.json').read_text())['buildings']
    gmap = {r['id']: r['groundY'] for r in info if r.get('status') == 'ok'}
    wc = [transform_camera(c, T) for c in cams.values()]
    cc = np.array([c.centre for c in wc])
    cx, cz = (cc[:, 0] - GRID.west).mean(), (GRID.north - cc[:, 1]).mean()
    R = 160
    ids = np.unique(L[max(0, int(cz) - R):int(cz) + R, max(0, int(cx) - R):int(cx) + R])
    ids = [int(i) for i in ids if i > 0]
    faces = wall_faces(L, prod['roofY'], gmap, ids)
    pts, nrm = face_points(faces, GRID)
    acc = FaceColours(len(pts))
    by_file = {r.file: r for r in ps.records}
    for name, cam in zip(cams, wc):
        img = Image.open(ps.path(by_file[name])).convert('RGB').resize((cam.width, cam.height))
        cls, conf = neural.segment(img)
        if (cls == Cls.INTERIOR).mean() > 0.10:
            continue
        rgb = np.asarray(img)
        grey = bool(np.ptp(rgb[::16, ::16].astype(int), axis=2).mean() < 6)
        acc.add(cam, rgb, cls, conf, pts, nrm, grey=grey)
    col, window, ok = acc.result()
    np.savez_compressed(d / 'facade.npz', **{k: v[ok] for k, v in faces.items()}, rgb=col[ok],
                        window=window[ok], weight=acc.w[ok], views=acc.views[ok])
    return {'faces_considered': int(len(pts)), 'faces_coloured': int(ok.sum()),
            'buildings_coloured': int(len(np.unique(faces['bid'][ok])))}


if cmd == 'plan':
    plan()
elif cmd == 'next':
    clusters = json.loads((out / 'clusters.json').read_text())
    todo = [k for k in range(len(clusters)) if not (out / f'c{k}' / 'done.json').exists()]
    if not todo:
        print('ALL DONE'); sys.exit(0)
    k = todo[0]
    process(k, clusters[k])
    print(f'cluster {k}: {json.loads((out / f"c{k}" / "done.json").read_text())["status"]}; {len(todo) - 1} left',
          flush=True)
