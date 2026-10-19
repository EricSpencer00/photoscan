"""Pinhole cameras in the OpenCV/COLMAP convention.

Camera frame: +X right, +Y down, +Z forward. ``R, t`` map world -> camera
(``x_cam = R @ x_world + t``), so the centre is ``-R.T @ t``. EarthCraft's
handedness bug class (a mirrored camera that still fits a silhouette) is
caught by requiring ``det(R) == +1``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    K: np.ndarray       # 3x3 intrinsics
    R: np.ndarray       # 3x3 world->camera rotation
    t: np.ndarray       # 3 translation
    width: int
    height: int

    def __post_init__(self):
        self.K, self.R, self.t = (np.asarray(a, float) for a in (self.K, self.R, self.t))
        if abs(np.linalg.det(self.R) - 1) > 1e-6:
            raise ValueError('Camera rotation must be proper (det = +1); mirrored cameras are rejected')

    @classmethod
    def look_at(cls, centre, target, f, width, height, up=(0, 0, 1)):
        """World is east/north/up; builds a right-handed camera looking at target."""
        c, tgt, up = (np.asarray(v, float) for v in (centre, target, up))
        z = tgt - c; z /= np.linalg.norm(z)
        x = np.cross(z, up); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        return cls(K, R, -R @ c, width, height)

    @property
    def centre(self):
        return -self.R.T @ self.t

    def project(self, xyz):
        """World Nx3 -> (pixels Nx2 as (u, v), depth N). Depth <= 0 is behind the camera."""
        cam = np.asarray(xyz, float) @ self.R.T + self.t
        z = cam[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = (cam[:, :2] / z[:, None]) @ self.K[:2, :2].T + self.K[:2, 2]
        return uv, z

    def visible(self, uv, z):
        return (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)

    def backproject(self, depth, mask=None, stride=1):
        """Depth map HxW (metres along +Z) -> world points Nx3 plus their (row, col) pixels."""
        h, w = depth.shape
        rows, cols = np.mgrid[0:h:stride, 0:w:stride]
        d = depth[rows, cols]
        ok = np.isfinite(d) & (d > 0)
        if mask is not None:
            ok &= mask[rows, cols]
        rows, cols, d = rows[ok], cols[ok], d[ok]
        sx, sy = self.width / w, self.height / h   # depth may be lower-res than the photo
        pix = np.column_stack(((cols + 0.5) * sx, (rows + 0.5) * sy, np.ones(len(d))))
        rays = pix @ np.linalg.inv(self.K).T
        cam = rays * d[:, None]
        return (cam - self.t) @ self.R, np.column_stack((rows, cols))

    def up_vector(self):
        """World direction the image's 'up' points at (photos are mostly upright)."""
        return -self.R[1]


def zbuffer_visible(cam: Camera, xyz, tolerance=0.5, downsample=4):
    """Occlusion test: which points are the nearest surface along their pixel ray."""
    uv, z = cam.project(xyz)
    ok = cam.visible(uv, z)
    w, h = cam.width // downsample + 1, cam.height // downsample + 1
    buf = np.full(w * h, np.inf)
    idx = (uv[ok, 1] // downsample).astype(int) * w + (uv[ok, 0] // downsample).astype(int)
    np.minimum.at(buf, idx, z[ok])
    out = np.zeros(len(xyz), bool)
    out[np.flatnonzero(ok)] = z[ok] <= buf[idx] + tolerance
    return out
