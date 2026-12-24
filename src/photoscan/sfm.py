"""Structure from motion with COLMAP (pycolmap): learned matching, classical geometry.

Features/matching: ALIKED + LightGlue (learned, ships with COLMAP 3.12+/pycolmap 4 as
ONNX) by default, because SIFT fails across decades of lighting and B&W film
(EarthCraft measured 0 SIFT inliers between two Water Tower views). Poses and
structure: COLMAP incremental bundle adjustment, which gives reprojection errors
we can report.

COLMAP's PatchMatch MVS needs CUDA, which an M1 doesn't have, so dense geometry
comes from monocular depth fitted per image to these SfM points (see pipeline.py).

Run ``python -m photoscan.sfm IMAGES OUT`` as a separate process: pycolmap and
torch each bundle an OpenMP runtime and abort when loaded together on macOS.
Results are written as COLMAP text; ``read_model`` parses them without pycolmap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .camera import Camera


def run(images, out, features='aliked', image_names=None, max_image_size=1600):
    import pycolmap
    images, out = Path(images), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    db = out / 'database.db'
    if db.exists():
        db.unlink()
    ext = pycolmap.FeatureExtractionOptions()
    match = pycolmap.FeatureMatchingOptions()
    if features == 'learned':
        return _run_learned(pycolmap, images, out, db, image_names, ext)
    if features == 'aliked':
        ext.type = pycolmap.FeatureExtractorType.ALIKED_N16ROT
        match.type = pycolmap.FeatureMatcherType.ALIKED_LIGHTGLUE
    else:
        match.type = pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE
    ext.max_image_size = max_image_size
    reader = pycolmap.ImageReaderOptions()
    pycolmap.extract_features(db, images, image_names=image_names or [], camera_mode=pycolmap.CameraMode.PER_IMAGE,
                              reader_options=reader, extraction_options=ext)
    pycolmap.match_exhaustive(db, matching_options=match)
    return _map(pycolmap, db, images, out, features, image_names)


def _run_learned(pycolmap, images, out, db, image_names, ext):
    """Create images/cameras with COLMAP's reader, then swap in DISK keypoints + LightGlue matches."""
    m = np.load(out / 'matches.npz', allow_pickle=True)
    names = list(m['names'])
    ext.max_image_size = 400   # only used to register images/cameras; keypoints are replaced
    pycolmap.extract_features(db, images, image_names=names, camera_mode=pycolmap.CameraMode.PER_IMAGE,
                              extraction_options=ext)
    d = pycolmap.Database.open(str(db)) if hasattr(pycolmap.Database, 'open') else pycolmap.Database(str(db))
    ids = {im.name: im.image_id for im in d.read_all_images()}
    d.clear_keypoints(); d.clear_descriptors(); d.clear_matches(); d.clear_two_view_geometries()
    for n, kp in zip(names, m['keypoints']):
        d.write_keypoints(ids[n], np.asarray(kp, np.float32))
    lines = []
    for (i, j), mm in zip(m['pairs'], m['matches']):
        d.write_matches(ids[names[i]], ids[names[j]], np.asarray(mm, np.uint32))
        lines.append(f'{names[i]} {names[j]}')
    d.close()
    (out / 'pairs.txt').write_text('\n'.join(lines) + '\n')
    pycolmap.verify_matches(db, out / 'pairs.txt')
    return _map(pycolmap, db, images, out, 'disk+lightglue', names)


def _map(pycolmap, db, images, out, features, image_names):
    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_model_size = 3
    recs = pycolmap.incremental_mapping(db, images, out / 'sparse', options=opts)
    if not recs:
        raise RuntimeError('COLMAP registered no model')
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    text = out / 'model'
    text.mkdir(exist_ok=True)
    best.write_text(str(text))
    summary = {'features': features, 'models': len(recs), 'registered_images': best.num_reg_images(),
               'points3D': best.num_points3D(), 'mean_reprojection_error_px': best.compute_mean_reprojection_error(),
               'images_input': len(image_names) if image_names else
               sum(p.suffix.lower() in ('.jpg', '.jpeg', '.png') for p in images.iterdir())}
    (out / 'sfm.json').write_text(json.dumps(summary, indent=1))
    return summary


def run_subprocess(images, out, features='aliked', image_names=None):
    cmd = [sys.executable, '-m', 'photoscan.sfm', str(images), str(out), '--features', features]
    if image_names:
        cmd += ['--images', *image_names]
    subprocess.run(cmd, check=True)
    return json.loads((Path(out) / 'sfm.json').read_text())


def _qvec_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _K(model, params):
    p = list(map(float, params))
    if model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE'):
        f, cx, cy = p[:3]; fx = fy = f
    else:
        fx, fy, cx, cy = p[:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), p


def read_model(path):
    """COLMAP text model -> (cameras {image_name: Camera}, points Nx3, colours Nx3,
    errors N, observations {image_name: (point_index array, xy Nx2)}).

    Lens distortion is ignored for back-projection (radial terms are small for these
    photo sizes; the reported reprojection error bounds the effect)."""
    path = Path(path)
    intr = {}
    for line in (path / 'cameras.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            cid, model, w, h, *params = line.split()
            intr[cid] = (model, int(w), int(h), params)
    pts, cols, errs, pid_index = [], [], [], {}
    for line in (path / 'points3D.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            f = line.split()
            pid_index[f[0]] = len(pts)
            pts.append(list(map(float, f[1:4]))); cols.append(list(map(int, f[4:7]))); errs.append(float(f[7]))
    cams, obs = {}, {}
    lines = [l for l in (path / 'images.txt').read_text().splitlines() if not l.startswith('#')]
    for head, xys in zip(lines[0::2], lines[1::2]):
        f = head.split()
        q, t, cid, name = list(map(float, f[1:5])), list(map(float, f[5:8])), f[8], ' '.join(f[9:])
        model, w, h, params = intr[cid]
        K, _ = _K(model, params)
        cams[name] = Camera(K, _qvec_to_R(q), t, w, h)
        v = xys.split()
        triples = np.array(v, dtype=object).reshape(-1, 3) if v else np.empty((0, 3), object)
        keep = [i for i, p in enumerate(triples[:, 2]) if p != '-1' and p in pid_index]
        obs[name] = (np.array([pid_index[triples[i, 2]] for i in keep], int),
                     np.array([[float(triples[i, 0]), float(triples[i, 1])] for i in keep]).reshape(-1, 2))
    return cams, np.array(pts).reshape(-1, 3), np.array(cols, np.uint8).reshape(-1, 3), np.array(errs), obs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('images'); ap.add_argument('out')
    ap.add_argument('--features', default='learned', choices=['learned', 'aliked', 'sift'])
    ap.add_argument('--images', dest='names', nargs='*')
    a = ap.parse_args()
    print(json.dumps(run(a.images, a.out, a.features, a.names), indent=1))
