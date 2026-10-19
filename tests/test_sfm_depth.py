import numpy as np

from photoscan.camera import Camera
from photoscan.neural import fit_inverse_depth, metric_depth
from photoscan.pipeline import transform_camera
from photoscan.register import Similarity, rot_z
from photoscan.sfm import read_model


def test_inverse_depth_fit_with_outliers():
    rng = np.random.default_rng(0)
    true = rng.uniform(5, 60, 300)
    disp = (1 / true - 0.01) / 0.5            # relative disparity: 1/d = 0.5*disp + 0.01
    img = np.zeros((10, 30)); rows, cols = np.divmod(np.arange(300), 30)
    img[rows, cols] = disp
    obs = true.copy(); obs[:40] *= 3          # tree / car points that slipped through
    a, b, inl, med = fit_inverse_depth(img, rows, cols, obs)
    assert abs(a - 0.5) < 1e-6 and abs(b - 0.01) < 1e-6 and 0.8 < inl < 0.9
    assert np.allclose(metric_depth(img[rows, cols], a, b), true)


def test_transform_camera_matches_points():
    cam = Camera.look_at((0, -10, 1), (0, 0, 2), 500, 400, 300)
    pts = np.array([[0.5, 0, 2], [-1, 1, 3]])
    T = Similarity(4.0, rot_z(0.7), np.array([100, 200, 30.0]))
    uv0, z0 = cam.project(pts)
    uv1, z1 = transform_camera(cam, T).project(T(pts))
    assert np.allclose(uv0, uv1) and np.allclose(z1, 4 * z0)


def test_read_colmap_text(tmp_path):
    (tmp_path / 'cameras.txt').write_text('# c\n1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n')
    (tmp_path / 'images.txt').write_text('# i\n1 1 0 0 0 0 0 5 1 a.jpg\n320 240 7 10 10 -1\n')
    (tmp_path / 'points3D.txt').write_text('# p\n7 0 0 0 200 100 50 0.4 1 0\n')
    cams, pts, cols, errs, obs = read_model(tmp_path)
    c = cams['a.jpg']
    uv, z = c.project(pts)
    assert np.allclose(uv[0], [320, 240]) and z[0] == 5 and obs['a.jpg'][0].tolist() == [0]
    assert cols.tolist() == [[200, 100, 50]] and errs[0] == 0.4
