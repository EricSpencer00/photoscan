"""End-to-end: COLMAP model + photos -> anchored, fused voxels on a TargetGrid.

Dense geometry per registered photo = Depth Anything V2 relative depth, fitted per
image (RANSAC, inverse-depth affine) to the SfM points that photo observes. Then
all points move into the grid CRS with one similarity found by:

1. camera GPS (Commons geotags; RANSAC Umeyama, ~10 m noise) as an initial guess,
   or a yaw search when fewer than 3 cameras carry GPS;
2. trimmed scale-ICP of SfM *building* points against the anchor LiDAR.

Lone photos (not registered by SfM) take the single-view path in ``single_view``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree

from .camera import Camera
from .fuse import Cls, Observations, fuse, carve, view_weight
from .grid import TargetGrid
from .provenance import PhotoSet
from .register import (Similarity, umeyama, scale_icp, global_register, align_up, local_search, symmetric_score,
                       estimate_up, dsm_search, axes_convergence, subject_register,
                       subject_register_walls)
from .sfm import read_model

GEOM_CLASSES = (Cls.BUILDING, Cls.WINDOW, Cls.ROOF)


def _gps_init(cams, photoset: PhotoSet, grid: TargetGrid, up, iters=1000, thresh=20.0, min_pair=40.0, seed=0):
    """Similarity from SfM camera centres to geotags (horizontal only).

    Geotags are 10-30 m noisy and cameras cluster within ~100 m, so a free RANSAC
    similarity is degenerate: shrinking every camera onto one point still collects
    many inliers. Scale is therefore the median ratio of geotag to SfM distances over
    camera pairs at least ``min_pair`` metres apart (noise matters less on long pairs);
    rotation and translation then come from RANSAC at that fixed scale.
    Geotags carry no reliable altitude; height comes from the reference ground later."""
    by_file = {r.file: r for r in photoset.records}
    to = Transformer.from_crs(4326, grid.crs, always_xy=True)
    src, dst = [], []
    for name, cam in cams.items():
        r = by_file.get(name)
        if r and r.gps:
            e, n = to.transform(r.gps[1], r.gps[0])
            src.append(cam.centre); dst.append((e, n, 0.0))
    if len(src) < 3:
        return None, 0
    Rup = align_up(up)
    src = np.asarray(src) @ Rup.T
    src[:, 2] = 0
    dst = np.asarray(dst)
    i, j = np.triu_indices(len(src), 1)
    dg = np.linalg.norm(dst[i] - dst[j], axis=1)
    ds = np.linalg.norm(src[i] - src[j], axis=1)
    pair = (dg >= min_pair) & (ds > 0)
    if pair.sum() < 5:
        return None, 0
    scale = float(np.median(dg[pair] / ds[pair]))
    rng = np.random.default_rng(seed)
    for _ in range(3):
        # Pairwise ratios are inflated by geotag noise; least squares (noise only in the
        # geotags) is not. Iterate: MSAC rigid fit at this scale -> Umeyama on inliers.
        S = src * scale
        best, best_cost = None, np.inf
        for _ in range(iters):
            k = rng.choice(len(S), 2, replace=False)
            if np.linalg.norm(S[k[0]] - S[k[1]]) < 1e-6:
                continue
            T = umeyama(S[k], dst[k], with_scale=False)
            if np.linalg.det(T.R) < 0 or T.R[2, 2] < 0.99:
                continue
            cost = np.minimum(np.linalg.norm(T(S) - dst, axis=1), thresh).sum()   # MSAC
            if cost < best_cost:
                best, best_cost = T, cost
        if best is None:
            return None, 0
        inl = np.linalg.norm(best(S) - dst, axis=1) < thresh
        if inl.sum() < 3:
            return None, 0
        T = umeyama(src[inl], dst[inl])
        if not 0.5 * scale < T.s < 2 * scale:       # refuse a collapse
            break
        scale = T.s
    T = umeyama(src[inl] * scale, dst[inl], with_scale=False)
    return Similarity(scale, T.R, T.t).compose(Similarity(1.0, Rup, np.zeros(3))), int(inl.sum())


def transform_camera(cam: Camera, T: Similarity) -> Camera:
    """Camera in SfM frame -> the same camera in the anchored frame (depths scale by s)."""
    R = cam.R @ T.R.T
    return Camera(cam.K, R, T.s * cam.t - R @ T.t, cam.width, cam.height)


class NeuralPredictor:
    """Default per-photo predictions: Mask2Former classes and Depth Anything V2 relative depth.

    Any object with these two methods can replace it (``predictor=``), e.g. other models or
    the demo's rendered ground truth. ``name`` is the photo's file name."""

    def segment(self, image, name):
        """(HxW fuse.Cls, HxW confidence in [0, 1])."""
        from . import neural
        return neural.segment(image)

    def relative_depth(self, image, name):
        """HxW relative inverse depth: 1/depth = a*disp + b for some a, b per image."""
        from . import neural
        return neural.relative_depth(image)


def dense_observations(model_dir, photoset: PhotoSet, stride=4, log=print, max_images=None, predictor=None):
    """Per registered image: segmentation + fitted monocular depth -> points in the SfM frame."""
    from . import neural
    predictor = predictor or NeuralPredictor()
    cams, pts, cols, errs, obs = read_model(model_dir)
    by_file = {r.file: (i, r) for i, r in enumerate(photoset.records)}
    out, fits, cache = [], {}, {}
    sparse_cls = np.full(len(pts), Cls.UNKNOWN, int)
    names = sorted(cams)[:max_images]
    for k, name in enumerate(names):
        cam = cams[name]
        idx, xy = obs[name]
        pi, rec = by_file[name]
        img = Image.open(photoset.path(rec)).convert('RGB')
        if img.size != (cam.width, cam.height):
            img = img.resize((cam.width, cam.height))
        cls, conf = predictor.segment(img, name)
        if (cls == Cls.INTERIOR).mean() > 0.10:
            log(f'{name}: interior view ({(cls == Cls.INTERIOR).mean():.0%} interior pixels); skipped')
            continue
        disp = predictor.relative_depth(img, name)
        rgb = np.asarray(img)
        r = np.clip(xy[:, 1].astype(int), 0, cam.height - 1)
        c = np.clip(xy[:, 0].astype(int), 0, cam.width - 1)
        pcls = cls[r, c]
        sparse_cls[idx] = np.where(np.isin(pcls, GEOM_CLASSES), pcls, np.maximum(sparse_cls[idx], 0))
        _, z = cam.project(pts[idx])
        good = (z > 0) & np.isin(pcls, GEOM_CLASSES) & (errs[idx] < 2.0)
        try:
            a, b, inl, med = neural.fit_inverse_depth(disp, r[good], c[good], z[good])
        except ValueError:
            log(f'{name}: too few building SfM points for depth fit; skipped')
            continue
        fits[name] = {'a': a, 'b': b, 'inliers': inl, 'median_rel_residual': med, 'anchors': int(good.sum())}
        if inl < 0.4 or med > 0.15:
            log(f'{name}: depth fit rejected (inliers {inl:.2f}, residual {med:.2f})')
            continue
        depth = neural.metric_depth(disp, a, b, max_depth=np.percentile(z[good], 99) * 3)
        cache[name] = depth[::stride, ::stride]
        mask = np.isin(cls, GEOM_CLASSES + (Cls.GROUND,))
        world, rc = cam.backproject(depth, mask, stride)
        grey = bool(np.ptp(rgb[::16, ::16].astype(int), axis=2).mean() < 6)
        cl = cls[rc[:, 0], rc[:, 1]]
        # Depth confidence falls with distance and with depth-fit residual.
        dist = depth[rc[:, 0], rc[:, 1]]
        dconf = np.exp(-med / 0.05) * np.clip(np.median(z[good]) / np.maximum(dist, 1e-6), 0, 1) ** 0.5
        out.append(Observations(world, rgb[rc[:, 0], rc[:, 1]], cl, conf[rc[:, 0], rc[:, 1]] * dconf,
                                np.full(len(world), pi), np.full(len(world), grey)))
        log(f'[{k + 1}/{len(names)}] {name}: {len(world)} points, fit inliers {inl:.2f}, residual {med:.3f}')
    return cams, pts, cols, errs, sparse_cls, Observations.concat(out), fits, cache


def _visible_reference(cams, T, ref, max_range=150.0):
    from .camera import zbuffer_visible
    vis = np.zeros(len(ref), bool)
    for cam in cams:
        c = transform_camera(cam, T)
        near = np.linalg.norm(ref - c.centre, axis=1) < max_range
        idx = np.flatnonzero(near)
        if len(idx):
            vis[idx[zbuffer_visible(c, ref[idx], tolerance=1.0, downsample=8)]] = True
    return ref[vis]


def anchor_subject(cams, pts, sparse_cls, errs, ref_enz, photoset, grid, subject_enu, radius, ground, log=print,
                   subject_points=None, walls=None):
    """``walls`` = (face_points Nx3, normals Nx3) of the subject: switches to street-view
    registration (see register.subject_register_walls)."""
    """Object-centric anchoring: the photo set is about one building at ``subject_enu`` (grid CRS)."""
    from scipy.spatial import cKDTree
    camlist = list(cams.values())
    up = estimate_up(camlist)
    centre = axes_convergence(camlist)
    T0, n_gps = _gps_init(cams, photoset, grid, up)
    if np.isscalar(ground):
        gz = float(ground)          # ground elevation of the subject given directly
    else:
        cells = grid.to_cells(np.array([[subject_enu[0], subject_enu[1], 0.0]]))[0]
        gz = float(ground[np.clip(cells[2], 0, grid.depth - 1), np.clip(cells[0], 0, grid.width - 1)])
    sub = subject_points if subject_points is not None else \
        ref_enz[np.hypot(ref_enz[:, 0] - subject_enu[0], ref_enz[:, 1] - subject_enu[1]) <= radius]
    if len(sub) < 50:
        raise ValueError(f'Only {len(sub)} LiDAR points on the subject; widen --subject-radius')
    b = pts[np.isin(sparse_cls, GEOM_CLASSES) & (errs < 2.0)]
    # Scale prior: geotags if any, else LiDAR subject height / SfM extent along up.
    lev_h = np.subtract(*np.percentile((b - centre) @ up, [98, 2]))
    s_height = (np.percentile(sub[:, 2], 99) - gz) / max(lev_h, 1e-9)
    s0 = T0.s if T0 is not None else s_height
    if walls is not None:
        priors = [s_height] + ([T0.s] if T0 is not None else [])
        cam_c = np.array([c.centre for c in camlist])
        T, score, rep = subject_register_walls(b, cam_c, sub, walls[0], walls[1], up, centre, gz,
                                               min(priors) * 0.8, max(priors) * 1.25)
        sub = np.concatenate([sub, walls[0]])
    else:
        T, score, rep = subject_register(b, sub, up, centre, gz, s0, scales=s0 * np.geomspace(0.4, 2.5, 33))
    gate = lambda it: max(0.5, 2.0 * 0.9 ** it)
    near = np.linalg.norm(T(b)[:, :2] - subject_enu[:2], axis=1) <= radius * 1.5
    r = scale_icp(b[near], sub, T, trim=0.8, max_dist=gate, scale_bounds=(0.9, 1.1))
    a, _ = cKDTree(sub).query(r.transform(b[near]))
    if walls is not None:
        cw = r.transform(cam_c)
        v = cw[None] - walls[0][:, None]
        dd = np.linalg.norm(v, axis=2)
        seen = (((v * walls[1][:, None]).sum(2) / np.maximum(dd, 1e-9) > 0.3) & (dd < 150)).any(1)
        c, _ = cKDTree(r.transform(b[near])).query(walls[0][seen] if seen.sum() >= 20 else walls[0])
    else:
        c, _ = cKDTree(r.transform(b[near])).query(sub)
    log(f'anchor (subject): scale {r.transform.s:.4f} (prior {s0:.3f} from {"geotags" if T0 is not None else "height"}), '
        f'search {rep}, symmetric {score:.2f} m; ICP accuracy med {np.median(a):.2f} m, coverage med {np.median(c):.2f} m')
    turn = None
    if T0 is not None:      # a nearly square building fits a quarter-turn off almost as well; geotags tell them apart
        d = r.transform.R @ T0.R.T
        turn = float(abs(np.degrees(np.arctan2(d[1, 0] - d[0, 1], d[0, 0] + d[1, 1]))))
        if turn > 45:
            log(f'WARNING: anchor heading differs from the geotags by {turn:.0f} degrees; check it before use')
    return r.transform, {'heading_vs_geotags_deg': turn,
                         'method': 'object-centric: axes convergence + symmetric chamfer search vs subject LiDAR + ICP',
                         'subject_enu': list(map(float, subject_enu)), 'subject_radius_m': radius,
                         'subject_lidar_points': len(sub), 'scale_prior': s0, 'scale_from_height': float(s_height),
                         'gps_cameras_inliers': n_gps, 'search': rep, 'search_symmetric_m': score,
                         'icp': r.to_dict(), 'accuracy_median_m': float(np.median(a)),
                         'coverage_median_m': float(np.median(c))}


def anchor(cams, pts, sparse_cls, errs, ref_enz, photoset, grid, log=print, use_lidar=True, dense=None, seed=0,
           ground=None):
    """Similarity SfM frame -> grid CRS. Returns (Similarity, report).

    With GPS: geotag fit -> per-scale coarse search -> fixed-scale ICP -> pick the scale with
    the best symmetric (accuracy + visible-coverage) score -> bounded 7-DoF ICP.
    """
    up = estimate_up(list(cams.values()))
    T0, n_gps = _gps_init(cams, photoset, grid, up)
    report = {'gps_cameras_inliers': n_gps, 'up_vector_sfm': up.tolist()}
    b = pts[np.isin(sparse_cls, GEOM_CLASSES) & (errs < 2.0)]
    rng = np.random.default_rng(seed)
    if T0 is not None:
        # GPS gives no altitude: drop the building onto the reference ground.
        moved = T0(b)
        T0 = Similarity(T0.s, T0.R, T0.t + [0, 0, np.percentile(ref_enz[:, 2], 2) - np.percentile(moved[:, 2], 2)])
        report['gps_init'] = T0.to_dict()
    if not use_lidar:
        if T0 is None:
            raise ValueError('No GPS and LiDAR anchoring disabled: cannot set scale')
        return T0, {**report, 'method': 'gps-only'}
    if T0 is None:
        r = global_register(b, ref_enz, up)
        log(f'anchor: yaw-search + scale-ICP, scale {r.transform.s:.4f}, RMS {r.rms:.3f} m')
        return r.transform, {**report, 'method': 'yaw-search + scale-ICP vs LiDAR', 'icp': r.to_dict()}
    from .lidar import top_raster
    top = top_raster(ref_enz, grid)
    gr = ground if ground is not None else np.full_like(top, np.nanpercentile(ref_enz[:, 2], 2))
    # Incremental SfM on internet photos drifts with distance from where cameras cluster;
    # register on the near field.
    cc = np.array([T0(c.centre[None])[0] for c in cams.values()])
    near = np.linalg.norm(T0(b)[:, :2] - np.median(cc[:, :2], axis=0), axis=1) < 120
    b = b[near]
    T1, score, srep = dsm_search(b, top, gr, grid, T0)
    log(f'  occupancy search: {srep}')
    gate = lambda it: max(1.0, 4.0 * 0.9 ** it)
    r = scale_icp(b, ref_enz, T1, trim=0.7, fix_up=True, with_scale=False, max_dist=gate)
    r = scale_icp(b, ref_enz, r.transform, trim=0.7, max_dist=gate, scale_bounds=(0.9, 1.1))
    rng2 = np.random.default_rng(seed)
    dsrc = dense if dense is not None and len(dense) else b
    dsrc = dsrc[rng2.choice(len(dsrc), min(40000, len(dsrc)), replace=False)]
    refs = ref_enz[rng2.choice(len(ref_enz), min(60000, len(ref_enz)), replace=False)]
    cam_list = list(cams.values())[:12]
    vis = _visible_reference(cam_list, r.transform, refs)
    _, acc, comp = symmetric_score(r.transform(dsrc), refs, vis, cap=5.0)
    log(f'anchor: scale {r.transform.s:.4f}, ICP RMS {r.rms:.3f} m, median {r.median:.3f} m, '
        f'dense accuracy {acc:.2f} m, coverage {comp:.2f} m')
    report.update({'method': 'geotags (scale, rough pose) + LiDAR occupancy search + ICP',
                   'occupancy_search': {**srep, 'score': score}, 'icp': r.to_dict(),
                   'final_score': {'accuracy_m_capped5': acc, 'coverage_m_capped5': comp},
                   'sparse_building_points': len(b)})
    return r.transform, report


def cached_dense(model_dir, photoset, stride=4, log=print, max_images=None, cache=None, predictor=None):
    """dense_observations, memoised to ``cache`` (.npz) because inference dominates runtime."""
    if cache is not None and Path(cache).exists():
        cams, pts, cols, errs, _ = read_model(model_dir)
        d = np.load(cache, allow_pickle=True)
        obs = Observations(*(d[f] for f in ('enz', 'rgb', 'cls', 'conf', 'photo', 'grey')))
        fits = json.loads(str(d['fits']))
        depths = dict(zip(d['depth_names'], d['depths']))
        log(f'loaded dense cache {cache}')
        return cams, pts, cols, errs, d['sparse_cls'], obs, fits, depths
    res = dense_observations(model_dir, photoset, stride, log, max_images, predictor)
    if cache is not None:
        cams, pts, cols, errs, scls, obs, fits, depths = res
        names = list(depths)
        np.savez(cache, enz=obs.enz, rgb=obs.rgb, cls=obs.cls, conf=obs.conf, photo=obs.photo, grey=obs.grey,
                 sparse_cls=scls, fits=json.dumps(fits), depth_names=np.array(names),
                 depths=np.array([depths[n] for n in names] + [None], dtype=object)[:-1])
    return res


def reconstruct(model_dir, photoset: PhotoSet, grid: TargetGrid, ref_enz, ref_ground=None, stride=4,
                use_lidar=True, log=print, max_images=None, cache=None, subject=None, subject_radius=15.0,
                subject_points=None, predictor=None):
    cams, pts, cols, errs, scls, obs, fits, depths = cached_dense(model_dir, photoset, stride, log, max_images, cache,
                                                                  predictor)
    geom = np.isin(obs.cls, GEOM_CLASSES)
    if subject is not None:
        T, areport = anchor_subject({k: cams[k] for k in fits} or cams, pts, scls, errs, ref_enz, photoset, grid,
                                    subject, subject_radius, ref_ground, log, subject_points)
    else:
        T, areport = anchor({k: cams[k] for k in fits} or cams, pts, scls, errs, ref_enz, photoset, grid, log,
                            use_lidar, dense=obs.enz[geom], ground=ref_ground)
    world = Observations(T(obs.enz), obs.rgb, obs.cls, obs.conf, obs.photo, obs.grey)
    if ref_ground is not None:
        # Points well below the reference ground are depth blow-outs (sky/reflections), and the
        # ground itself is the DEM's job: fused paving would export as a layer of false building.
        cells = grid.to_cells(world.enz)
        ok = grid.inside(cells)
        g = np.full(len(cells), np.nan)
        g[ok] = ref_ground[cells[ok, 2], cells[ok, 0]]
        bad = (np.isfinite(g) & (world.enz[:, 2] < g - 1.0)) | (world.cls == Cls.GROUND)
        world = Observations(*(getattr(world, f)[~bad] for f in ('enz', 'rgb', 'cls', 'conf', 'photo', 'grey')))
    vox = fuse(world, grid)
    names = [n for n in fits if n in depths]
    vox = carve(vox, [transform_camera(cams[n], T) for n in names], [depths[n] * T.s for n in names])
    report = {'registered_images': len(cams), 'depth_fits': fits, 'anchor': areport,
              'observations': len(world), 'voxels_raw': len(vox.cells)}
    return vox, world, T, report


def single_view(image, cam: Camera, ref_enz, photo_index=0, stride=4, grey=None, conf_scale=0.5):
    """One photo with a known grid-frame camera (e.g. a historical photo localised by hand or
    against the SfM model) -> observations.

    Monocular depth is fitted to the reference points (LiDAR for buildings that still stand,
    or footprint-extruded walls for demolished ones) visible from the camera, using a z-buffer
    so occluded reference points don't vote. ``conf_scale`` keeps lone-view evidence below
    multi-view evidence in fusion.
    """
    from . import neural
    from .camera import zbuffer_visible
    img = image.convert('RGB').resize((cam.width, cam.height))
    cls, conf = neural.segment(img)
    disp = neural.relative_depth(img)
    vis = zbuffer_visible(cam, ref_enz)
    uv, z = cam.project(ref_enz[vis])
    r, c = uv[:, 1].astype(int), uv[:, 0].astype(int)
    on_building = np.isin(cls[r, c], GEOM_CLASSES)
    a, b, inl, med = neural.fit_inverse_depth(disp, r[on_building], c[on_building], z[on_building])
    depth = neural.metric_depth(disp, a, b, max_depth=np.percentile(z, 99) * 2)
    world, rc = cam.backproject(depth, np.isin(cls, GEOM_CLASSES), stride)
    rgb = np.asarray(img)
    if grey is None:
        grey = bool(np.ptp(rgb[::16, ::16].astype(int), axis=2).mean() < 6)
    w = conf[rc[:, 0], rc[:, 1]] * conf_scale * np.exp(-med / 0.05)
    obs = Observations(world, rgb[rc[:, 0], rc[:, 1]], cls[rc[:, 0], rc[:, 1]], w,
                       np.full(len(world), photo_index), np.full(len(world), grey))
    return obs, {'a': a, 'b': b, 'inliers': inl, 'median_rel_residual': med, 'anchors': int(on_building.sum())}
