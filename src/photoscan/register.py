"""Metric anchoring: similarity transforms from photo space to a reference.

Photos have no scale, so every reconstruction is mapped into the target CRS by a
7-DoF similarity (s, R, t) estimated against a reference (LiDAR points, or
camera GPS as an initial guess). All of it is classical and reports residuals.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Similarity:
    s: float
    R: np.ndarray
    t: np.ndarray

    def __call__(self, xyz):
        return self.s * np.asarray(xyz, float) @ self.R.T + self.t

    def compose(self, other: 'Similarity') -> 'Similarity':
        """self after other."""
        return Similarity(self.s * other.s, self.R @ other.R, self.s * self.R @ other.t + self.t)

    def to_dict(self):
        return {'scale': float(self.s), 'R': self.R.tolist(), 't': self.t.tolist()}

    def inverse(self) -> 'Similarity':
        return Similarity(1 / self.s, self.R.T, -self.R.T @ self.t / self.s)

    @classmethod
    def from_dict(cls, d) -> 'Similarity':
        return cls(d['scale'], np.asarray(d['R'], float), np.asarray(d['t'], float))

    @classmethod
    def identity(cls):
        return cls(1.0, np.eye(3), np.zeros(3))


def umeyama(src, dst, weights=None, with_scale=True) -> Similarity:
    """Least-squares similarity mapping src -> dst (Umeyama 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    a, b = src - mu_s, dst - mu_d
    cov = (b * w[:, None]).T @ a
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (w * (a ** 2).sum(1)).sum()
    s = float(np.trace(np.diag(D) @ S) / var) if with_scale else 1.0
    return Similarity(s, R, mu_d - s * R @ mu_s)


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def align_up(up):
    """Rotation taking unit vector ``up`` to +Z."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    v, c = np.cross(up, [0, 0, 1]), up[2]
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


@dataclass
class ICPResult:
    transform: Similarity
    rms: float           # trimmed RMS point-to-point residual (m)
    median: float
    inlier_fraction: float
    iterations: int

    def to_dict(self):
        d = asdict(self); d['transform'] = self.transform.to_dict(); return d


def scale_icp(src, dst, init: Similarity, iters=60, trim=0.8, max_dist=None, with_scale=True,
              fix_up=False, weights=None, scale_bounds=(0.67, 1.5)) -> ICPResult:
    """Trimmed point-to-point ICP with optional scale.

    ``trim`` keeps the closest fraction each iteration (robust to partial overlap and
    to photo points with no LiDAR counterpart). ``fix_up`` restricts rotation to yaw,
    used when the vertical direction is already known.

    Trimmed ICP with free scale has a degenerate optimum: shrink the cloud onto a small
    patch of the reference and every residual becomes tiny. ``scale_bounds`` (relative
    to ``init.s``) forbids that; ``max_dist`` may be a callable ``iteration -> metres``
    for a coarse-to-fine gate.
    """
    tree = cKDTree(dst)
    T = init
    w_all = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    for it in range(iters):
        moved = T(src)
        d, j = tree.query(moved, workers=-1)
        keep = d <= np.quantile(d, trim)
        if max_dist is not None:
            keep &= d <= (max_dist(it) if callable(max_dist) else max_dist)
        if keep.sum() < 10:
            break
        if fix_up:
            step = _yaw_scale_fit(moved[keep], dst[j[keep]], w_all[keep], with_scale)
        else:
            step = umeyama(moved[keep], dst[j[keep]], w_all[keep], with_scale)
        T = step.compose(T)
        lo, hi = init.s * scale_bounds[0], init.s * scale_bounds[1]
        if not lo <= T.s <= hi:
            c = T(src).mean(0)
            s_new = float(np.clip(T.s, lo, hi))
            T = Similarity(s_new, T.R, T.t * 1.0)
            T = Similarity(T.s, T.R, T.t + c - T(src).mean(0))   # keep centroid, clamp scale
        if abs(step.s - 1) < 1e-5 and np.linalg.norm(step.t) < 1e-4 and np.allclose(step.R, np.eye(3), atol=1e-6):
            break
    d, _ = tree.query(T(src), workers=-1)
    keep = d <= np.quantile(d, trim)
    return ICPResult(T, float(np.sqrt((d[keep] ** 2).mean())), float(np.median(d)), float(keep.mean()), it + 1)


def _yaw_scale_fit(src, dst, w, with_scale):
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    a, b = src - mu_s, dst - mu_d
    h = (w[:, None] * a[:, :2]).T @ b[:, :2]
    theta = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    R = rot_z(theta)
    s = float((w * ((a @ R.T) * b).sum(1)).sum() / (w * (a ** 2).sum(1)).sum()) if with_scale else 1.0
    return Similarity(s, R, mu_d - s * R @ mu_s)


def global_register(src, dst, up_src, yaw_steps=36, trim=0.7) -> ICPResult:
    """Register an unscaled, unoriented cloud to a metric one without GPS.

    1. rotate the estimated photo 'up' (mean camera up vector) onto +Z;
    2. initial scale from robust vertical extents, translation from centroids;
    3. try ``yaw_steps`` yaw starts with up-constrained scale-ICP, keep the best;
    4. refine with full 7-DoF trimmed ICP.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    Rup = align_up(up_src)
    level = src @ Rup.T
    ext = lambda p: np.subtract(*np.percentile(p[:, 2], [97, 3]))
    s0 = ext(dst) / max(ext(level), 1e-9)
    best = None
    for k in range(yaw_steps):
        R = rot_z(2 * np.pi * k / yaw_steps) @ Rup
        c = s0 * np.median(src @ R.T, axis=0)
        t = np.median(dst, axis=0) - c
        t[2] = np.percentile(dst[:, 2], 3) - s0 * np.percentile((src @ R.T)[:, 2], 3)
        r = scale_icp(src, dst, Similarity(s0, R, t), iters=30, trim=trim, fix_up=True)
        if best is None or r.rms < best.rms:
            best = r
    return scale_icp(src, dst, best.transform, iters=60, trim=trim)


def local_search(src, dst, init: Similarity, radius=24.0, step=3.0, yaw_deg=(-30, 30, 7.5),
                 scales=(0.8, 0.9, 1.0, 1.1, 1.25), cap=3.0, sample=3000, seed=0):
    """Coarse grid search of yaw/scale/horizontal shift around a noisy initial guess
    (e.g. Commons geotags, ~10-20 m error) scored by mean truncated NN distance.
    Gives ICP a start inside its basin of convergence."""
    rng = np.random.default_rng(seed)
    s = src[rng.choice(len(src), min(sample, len(src)), replace=False)]
    tree = cKDTree(dst)
    c = init(s).mean(0)
    best = (np.inf, init)
    shifts = np.arange(-radius, radius + 1e-9, step)
    for yaw in np.deg2rad(np.arange(yaw_deg[0], yaw_deg[1] + 1e-9, yaw_deg[2])):
        for k in scales:
            # rotate/scale about the cloud centre so shifts stay interpretable
            S = Similarity(k, rot_z(yaw), c - k * rot_z(yaw) @ c).compose(init)
            base = S(s)
            for dx in shifts:
                for dy in shifts:
                    d, _ = tree.query(base + [dx, dy, 0], distance_upper_bound=cap, workers=-1)
                    score = np.minimum(d, cap).mean()
                    if score < best[0]:
                        best = (score, Similarity(S.s, S.R, S.t + [dx, dy, 0]))
    return best[1], float(best[0])


def symmetric_score(src_world, dst, visible_dst, cap=3.0):
    """Mean truncated distance photo->LiDAR plus LiDAR(visible from the cameras)->photo.

    Accuracy alone rewards shrinking the photo cloud onto a patch; the second term
    penalises LiDAR surfaces the cameras should have seen but the photos don't explain."""
    a, _ = cKDTree(dst).query(src_world, distance_upper_bound=cap, workers=-1)
    if not len(visible_dst):
        return np.inf, 1.0, 1.0
    c, _ = cKDTree(src_world).query(visible_dst, distance_upper_bound=cap, workers=-1)
    acc, comp = np.minimum(a, cap).mean() / cap, np.minimum(c, cap).mean() / cap
    return acc + comp, float(acc * cap), float(comp * cap)


def estimate_up(cameras):
    """World 'up' from camera orientations.

    Photographers keep the horizon level but pitch up at tall buildings, so the mean
    image-up vector leans backwards (a 30 degree tilt on the Water Tower set). Camera
    x-axes (image rows) stay horizontal, so up is the direction most orthogonal to all
    of them: the smallest right singular vector. Sign from the mean image-up."""
    X = np.array([c.R[0] for c in cameras])
    up = np.linalg.svd(X, full_matrices=False)[2][-1]
    if up @ np.mean([c.up_vector() for c in cameras], axis=0) < 0:
        up = -up
    return up / np.linalg.norm(up)


def dsm_search(src, top, ground, grid, init: Similarity, scales=(0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25),
               yaw_step=5.0, radius=80.0, shift_step=4.0, sample=3000, min_height=8.0, slack=3.0, seed=0):
    """Register a levelled, roughly scaled photo cloud to a LiDAR surface model by occupancy.

    For each candidate (scale, yaw, shift) a photo point is
      * consistent   if it is >= ``min_height`` above ground and below the (dilated) roof of a
                     column whose roof is that high: tall points can only sit on tall buildings;
      * inconsistent if it floats more than ``slack`` above the dilated roof (free air).
    Score = consistent - inconsistent. Shrinking the cloud loses consistent tall points and
    inflating it pushes points into free air, so neither degenerate direction wins.
    Returns (Similarity, score, report)."""
    from scipy.ndimage import maximum_filter
    rng = np.random.default_rng(seed)
    pts = src[rng.choice(len(src), min(sample, len(src)), replace=False)]
    roof = np.where(np.isfinite(top), top, -np.inf)
    roof = maximum_filter(roof, size=5)                      # +-2 cells: facades sit on roof edges
    g = np.where(np.isfinite(ground), ground, np.nanmedian(ground))
    H, W = roof.shape
    centre = init(pts).mean(0)
    best = (-np.inf, init, None)
    shifts = np.arange(-radius, radius + 1e-9, shift_step)
    sx, sy = np.meshgrid(shifts, shifts)
    sx, sy = sx.ravel(), sy.ravel()
    for k in scales:
        for yaw in np.deg2rad(np.arange(0, 360, yaw_step)):
            R = rot_z(yaw)
            S = Similarity(k, R, centre - k * R @ centre).compose(init)
            p = S(pts)
            # z correction: put the 2nd-percentile point on the median ground (no altitude prior)
            p[:, 2] += np.median(g) - np.percentile(p[:, 2], 2)
            cx = np.floor((p[None, :, 0] + sx[:, None] - grid.west) / grid.cell).astype(int)
            cz = np.floor((grid.north - p[None, :, 1] - sy[:, None]) / grid.cell).astype(int)
            ok = (cx >= 0) & (cx < W) & (cz >= 0) & (cz < H)
            cxc, czc = np.clip(cx, 0, W - 1), np.clip(cz, 0, H - 1)
            r, gg = roof[czc, cxc], g[czc, cxc]
            z = np.broadcast_to(p[None, :, 2], cx.shape)
            high = z - gg >= min_height
            cons = ok & high & (z <= r + slack) & (r - gg >= min_height)
            bad = (ok & (z > r + slack) & high) | ~ok      # leaving the surveyed crop is not free
            score = cons.sum(1) - bad.sum(1)
            i = int(score.argmax())
            if score[i] > best[0]:
                T = Similarity(S.s, S.R, S.t + [sx[i], sy[i], np.median(g) - np.percentile(S(pts)[:, 2], 2)])
                best = (float(score[i]), T, {'scale_factor': k, 'yaw_deg': float(np.degrees(yaw)),
                                             'shift': [float(sx[i]), float(sy[i])],
                                             'consistent': int(cons[i].sum()), 'free_air': int(bad[i].sum()),
                                             'points': len(pts)})
    return best[1], best[0], best[2]


def axes_convergence(cameras):
    """Least-squares point closest to all optical axes: the subject of an object-centric set."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cameras:
        d = c.R[2] / np.linalg.norm(c.R[2])
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ c.centre
    return np.linalg.lstsq(A, b, rcond=None)[0]


def subject_register(src, dst, up, centre_src, ground_z, scale0, scales=None, yaw_step=5.0, cap=3.0,
                     keep=0.7, seed=0, starts=8):
    """Register photo points of ONE building to that building's LiDAR (object-centric anchoring).

    ``src``: SfM points of the subject (unscaled frame); ``dst``: subject LiDAR points (metric);
    ``up``: SfM up vector; ``centre_src``: subject centre in SfM frame (axes convergence);
    ``ground_z``: LiDAR ground elevation at the subject; ``scale0``: rough scale (geotags or height).
    Score is the *symmetric* truncated chamfer, so shrinking or inflating the photo cloud is
    penalised by the reverse term. A coarse grid can rank a quarter-turn of a nearly square
    building above the true yaw, so every yaw is seated with a short ICP and the best ``starts``
    are refined and scored again. Returns (Similarity, score_m, report)."""
    Rup = align_up(up)
    lev = (src - centre_src) @ Rup.T
    near = np.linalg.norm(lev[:, :2], axis=1)
    near = near <= np.quantile(near, keep)
    lev = lev[near]
    dst_c = np.r_[np.median(dst[:, :2], axis=0), ground_z]
    tree = cKDTree(dst)
    rng = np.random.default_rng(seed)
    dsub = dst[rng.choice(len(dst), min(4000, len(dst)), replace=False)]
    scales = scales if scales is not None else scale0 * np.geomspace(0.5, 2.0, 25)

    def score(q):
        a, _ = tree.query(q, distance_upper_bound=cap, workers=-1)
        c, _ = cKDTree(q).query(dsub, distance_upper_bound=cap, workers=-1)
        return float((np.minimum(a, cap).mean() + np.minimum(c, cap).mean()) / 2)

    # The grid seats each pose by medians and the lowest photo points, which is metres off when
    # photos miss the foot of the walls. Ranking those poses directly can put a quarter-turn of a
    # nearly square building first, so a short ICP seats every yaw before they are compared.
    gate = lambda it: max(0.5, 2.0 * 0.9 ** it)
    src = src[near]
    few = src[rng.choice(len(src), min(1500, len(src)), replace=False)]
    seated = []
    for yaw in np.deg2rad(np.arange(0, 360, yaw_step)):
        R = rot_z(yaw)
        row = []
        for s in scales:
            p = s * lev @ R.T
            t = dst_c - np.r_[np.median(p[:, :2], axis=0), np.percentile(p[:, 2], 2)]
            row.append((score(p + t), s, t))
        _, s, t = min(row, key=lambda c: c[0])
        T = Similarity(s, R @ Rup, t - s * R @ Rup @ centre_src)
        for cand in (T, scale_icp(few, dst, T, iters=20, max_dist=lambda it: max(1.0, 4.0 * 0.85 ** it),
                                  scale_bounds=(0.9, 1.1)).transform):
            seated.append((score(cand(src)), len(seated), cand))
    seated.sort(key=lambda c: c[:2])
    best = seated[0]
    for _, k, T in seated[:starts]:
        cand = scale_icp(src, dst, T, max_dist=gate, scale_bounds=(0.9, 1.1)).transform
        best = min(best, (score(cand(src)), k, cand), key=lambda c: c[:2])
    level = best[2].R @ Rup.T
    return best[2], best[0], {'scale': float(best[2].s), 'starts': starts,
                              'yaw_deg': float(np.degrees(np.arctan2(level[1, 0], level[0, 0])) % 360)}


def facing_coverage(cams_world, faces, normals, photo_pts, cap=3.0, max_range=150.0, min_cos=0.3):
    """Mean truncated distance from reference wall faces that face at least one camera to the
    nearest photo point. Faces nobody could see (back walls, roofs) don't count against photos."""
    v = cams_world[None, :, :] - faces[:, None, :]                      # F x C x 3
    d = np.linalg.norm(v, axis=2)
    cos = (v * normals[:, None, :]).sum(2) / np.maximum(d, 1e-9)
    seen = ((cos > min_cos) & (d < max_range)).any(1)
    if seen.sum() < 20:
        return cap, int(seen.sum())
    c, _ = cKDTree(photo_pts).query(faces[seen], distance_upper_bound=cap, workers=-1)
    return float(np.minimum(c, cap).mean()), int(seen.sum())


def subject_register_walls(src, cams_src, ref, faces, normals, up, centre_src, ground_z, s_lo, s_hi,
                           yaw_step=5.0, cap=3.0, keep=0.7, top=20, seed=0):
    """Object-centric registration for a building seen from the street.

    Reference = subject LiDAR + synthetic wall faces (footprint edges extruded to the LiDAR roof).
    Stage 1 scores accuracy only (photo -> reference) over yaw and a bounded scale range.
    Stage 2 re-scores the best ``top`` candidates adding coverage of *camera-facing* wall faces,
    which forbids shrinking onto a patch without demanding roofs that photos cannot see."""
    Rup = align_up(up)
    lev = (src - centre_src) @ Rup.T
    rad = np.linalg.norm(lev[:, :2], axis=1)
    lev = lev[rad <= np.quantile(rad, keep)]
    camlev = (cams_src - centre_src) @ Rup.T
    allref = np.concatenate([ref, faces])
    tree = cKDTree(allref)
    dst_c = np.r_[np.median(faces[:, :2], axis=0), ground_z]
    rng = np.random.default_rng(seed)
    sub = lev[rng.choice(len(lev), min(3000, len(lev)), replace=False)]
    cand = []
    for s in np.geomspace(s_lo, s_hi, 17):
        for yaw in np.deg2rad(np.arange(0, 360, yaw_step)):
            R = rot_z(yaw)
            p = s * sub @ R.T
            t = dst_c - np.r_[np.median(p[:, :2], axis=0), np.percentile(p[:, 2], 2)]
            a, _ = tree.query(p + t, distance_upper_bound=cap, workers=-1)
            cand.append((float(np.minimum(a, cap).mean()), s, yaw, t))
    cand.sort(key=lambda c: c[0])
    best = None
    for acc, s, yaw, t in cand[:top]:
        R = rot_z(yaw)
        cov, nseen = facing_coverage(s * camlev @ R.T + t, faces, normals, s * sub @ R.T + t, cap)
        score = (acc + cov) / 2
        if best is None or score < best[0]:
            T = Similarity(s, R @ Rup, t - s * R @ Rup @ centre_src)
            best = (score, T, {'scale': float(s), 'yaw_deg': float(np.degrees(yaw)), 'accuracy_m': acc,
                               'facing_coverage_m': cov, 'faces_facing': nseen})
    return best[1], best[0], best[2]
