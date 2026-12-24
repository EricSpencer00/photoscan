import json

import numpy as np
import pytest

from photoscan.blocks import quantise, srgb_to_lab
from photoscan.camera import Camera, zbuffer_visible
from photoscan.evaluate import evaluate, point_metrics, raster_metrics
from photoscan.export import write, load
from photoscan.fuse import Cls, Observations, fuse, carve
from photoscan.grid import TargetGrid
from photoscan.lidar import voxelize, top_raster, ground_raster, node_bounds
from photoscan.provenance import PhotoRecord, PhotoSet, sha256
from photoscan.register import Similarity, umeyama, scale_icp, global_register, rot_z, align_up

GRID = TargetGrid('EPSG:32616', 1000.0, 2000.0, 64, 64)


def box(cx=1032, cy=1968, w=10, d=8, h=25, step=0.25, z0=180.0):
    """Points on the four walls and roof of a box building."""
    xs, ys, zs = np.arange(-w / 2, w / 2, step), np.arange(-d / 2, d / 2, step), np.arange(0, h, step)
    walls = []
    for x in (-w / 2, w / 2):
        Y, Z = np.meshgrid(ys, zs); walls.append(np.column_stack((np.full(Y.size, x), Y.ravel(), Z.ravel())))
    for y in (-d / 2, d / 2):
        X, Z = np.meshgrid(xs, zs); walls.append(np.column_stack((X.ravel(), np.full(X.size, y), Z.ravel())))
    X, Y = np.meshgrid(xs, ys); walls.append(np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, h))))
    p = np.concatenate(walls)
    return p + [cx, cy, z0]


# --- grid -----------------------------------------------------------------

def test_grid_roundtrip_and_axes():
    p = np.array([[1000.5, 1999.5, 10.2], [1063.9, 1936.1, 0.0]])
    c = GRID.to_cells(p)
    assert c.tolist() == [[0, 10, 0], [63, 0, 63]]          # +x east, +z south
    assert np.allclose(GRID.to_cells(GRID.cell_centres(c)), c)


def test_grid_rejects_feet():
    with pytest.raises(ValueError):
        TargetGrid('EPSG:6455', 0, 0, 10, 10)                 # Illinois East, US survey feet


def test_grid_around_snaps():
    g = TargetGrid.around(42.0010, -87.6612, 50)
    assert g.west == int(g.west) and g.width == 100


# --- camera ---------------------------------------------------------------

def test_camera_rejects_mirror():
    with pytest.raises(ValueError):
        Camera(np.eye(3), np.diag([1, 1, -1]), np.zeros(3), 10, 10)


def test_camera_handedness_and_projection():
    cam = Camera.look_at((0, -50, 1.7), (0, 0, 10), 1000, 1600, 1200)
    uv, z = cam.project(np.array([[5, 0, 10], [0, 0, 20]]))
    assert z[0] > 0
    assert uv[0, 0] > 800              # east appears to the right when looking north
    assert uv[1, 1] < uv[0, 1]         # higher points appear higher in the image (smaller v)
    assert np.allclose(cam.up_vector(), [0, -0.16, 0.99], atol=0.05)  # pitched up: image-up leans back toward the viewer


def test_backproject_inverts_project():
    cam = Camera.look_at((3, -40, 2), (0, 0, 12), 900, 320, 240)
    pts = np.array([[1, 0, 8], [-2, 1, 15]])
    uv, z = cam.project(pts)
    depth = np.full((240, 320), np.nan)
    for (u, v), d in zip(uv, z):
        depth[int(v), int(u)] = d
    back, _ = cam.backproject(depth)
    assert np.abs(np.sort(back, 0) - np.sort(pts, 0)).max() < 0.1


def test_zbuffer_occlusion():
    cam = Camera.look_at((0, -30, 0), (0, 0, 0), 500, 400, 400)
    near, far = np.array([0, -5, 0.0]), np.array([0, 5, 0.0])
    vis = zbuffer_visible(cam, np.array([near, far]))
    assert vis.tolist() == [True, False]


# --- registration ---------------------------------------------------------

def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(200, 3))
    T = Similarity(3.7, rot_z(0.8) @ align_up([0.1, 0.2, 1]), np.array([500, 4000, 180.0]))
    est = umeyama(src, T(src))
    assert abs(est.s - 3.7) < 1e-9 and np.allclose(est.R, T.R) and np.allclose(est.t, T.t)


def test_scale_icp_from_perturbed_start():
    ref = box()
    src = (ref - ref.mean(0)) / 4.0          # unscaled 'SfM' copy
    true = umeyama(src, ref)
    init = Similarity(true.s * 1.15, rot_z(0.15) @ true.R, true.t + [2, -1.5, 1])
    r = scale_icp(src, ref, init, trim=0.9)
    assert abs(r.transform.s - 4.0) < 0.05 and r.rms < 0.1


def test_global_register_without_gps():
    rng = np.random.default_rng(1)
    ref = box(w=14, d=6, h=30)
    up = np.array([0.3, -0.2, 0.93]); up /= np.linalg.norm(up)
    R = np.linalg.inv(align_up(up)) @ rot_z(2.1)
    src = ((ref - ref.mean(0)) / 7.0) @ R.T + rng.normal(scale=0.005, size=ref.shape)
    r = global_register(src, ref, up)
    assert abs(r.transform.s - 7.0) < 0.2 and r.median < 0.2


# --- fusion ---------------------------------------------------------------

def _obs(enz, cls, photo=0, rgb=(200, 100, 50), grey=False, conf=1.0):
    n = len(enz)
    return Observations(np.asarray(enz, float), np.tile(np.array(rgb, np.uint8), (n, 1)), np.full(n, cls),
                        np.full(n, conf), np.full(n, photo), np.full(n, grey))


def test_fuse_ignores_transients_and_counts_views():
    wall = [[1010.5, 1990.5, 5.5]] * 3
    tree = [[1020.5, 1990.5, 5.5]] * 50
    v = fuse(Observations.concat([_obs(wall, Cls.BUILDING, 0), _obs(wall, Cls.BUILDING, 1),
                                  _obs(tree, Cls.VEGETATION, 2), _obs(tree, Cls.TRANSIENT, 3)]), GRID)
    assert v.cells.tolist() == [[10, 5, 9]]
    assert v.views[0] == 2 and v.support[0] == 6


def test_greyscale_photos_never_set_hue():
    p = [[1010.5, 1990.5, 5.5]]
    v = fuse(_obs(p, Cls.BUILDING, 0, rgb=(120, 120, 120), grey=True), GRID)
    assert not v.hue_known[0]
    v = fuse(Observations.concat([_obs(p, Cls.BUILDING, 0, rgb=(120, 120, 120), grey=True),
                                  _obs(p, Cls.BUILDING, 1, rgb=(150, 90, 70))]), GRID)
    assert v.hue_known[0] and np.allclose(v.rgb[0], (150, 90, 70))


def test_colour_is_robust_to_one_outlier_photo():
    p = [[1010.5, 1990.5, 5.5]]
    v = fuse(Observations.concat([_obs(p, Cls.BUILDING, i, rgb=(150, 90, 70)) for i in range(4)]
                                 + [_obs(p, Cls.BUILDING, 9, rgb=(255, 255, 0))]), GRID)
    assert np.allclose(v.rgb[0], (150, 90, 70))


def test_carving_votes_against_seen_through_voxels():
    cam = Camera.look_at((1032, 1900, 5), (1032, 2000, 5), 300, 200, 200)
    v = fuse(_obs([[1032.5, 1950.5, 5.5]], Cls.BUILDING), GRID)
    depth = np.full((200, 200), 80.0)        # camera saw a surface 80 m away, past the voxel at ~50 m
    carve(v, [cam], [depth], weight=2.0)
    assert v.confidence[0] < 0.5 and not v.select()[0]


# --- blocks / lidar / evaluate / export -----------------------------------

def test_quantise_brick_and_greyscale():
    names, _ = quantise([[150, 97, 83], [236, 230, 223]])
    assert names == ['minecraft:bricks', 'minecraft:quartz_block'] or names[0] == 'minecraft:bricks'
    names, _ = quantise([[60, 60, 60]], greyscale=[True])
    assert abs(srgb_to_lab([60, 60, 60])[0] - 25) < 5 and names[0]


def test_voxelize_and_rasters():
    pts = box(z0=0)
    cells = voxelize(pts, GRID)
    assert cells[:, 1].max() == 25
    top = top_raster(pts, GRID)
    assert np.nanmax(top) == pytest.approx(25.0)
    g = ground_raster(np.array([[1001, 1999, 3.0]]), np.array([2]), GRID)
    assert g[1, 1] == 3.0


def test_node_bounds():
    assert node_bounds([0, 0, 0, 8, 8, 8], '1-1-0-1') == [4, 0, 4, 8, 4, 8]


def test_evaluate_identity_and_offset():
    pts = box(z0=0)
    rep = evaluate(pts, pts, GRID)
    assert rep['points']['accuracy_median_m'] == 0 and rep['voxels_1m']['iou'] == 1
    rep = evaluate(pts + [0, 0, 0.5], pts, GRID)
    assert rep['roof_raster_1m']['bias_m'] == pytest.approx(0.5, abs=0.01)
    assert raster_metrics(np.full((2, 2), np.nan), np.ones((2, 2))) == {'cells': 0}


def test_export_roundtrip(tmp_path):
    v = fuse(_obs([[1010.5, 1990.5, 5.5], [1011.5, 1990.5, 5.5]], Cls.BUILDING, rgb=(150, 97, 83)), GRID)
    write(tmp_path / 'e', v, np.ones(2, bool), {'attribution': ['x']})
    cells, names, man = load(tmp_path / 'e')
    assert cells.shape == (2, 3) and man['voxels'] == 2 and names[0].startswith('minecraft:')
    with pytest.raises(FileExistsError):
        write(tmp_path / 'e', v, np.ones(2, bool), {})


def test_photoset_checksum_and_epoch(tmp_path):
    (tmp_path / 'a.jpg').write_bytes(b'abc')
    rec = PhotoRecord('a', 'a.jpg', sha256(tmp_path / 'a.jpg'), date_from='1965', date_to='1970')
    (tmp_path / 'photos.json').write_text(json.dumps([rec.__dict__]))
    ps = PhotoSet(tmp_path).verify()
    assert ps.select(('1960', '1966')) and not ps.select(('1990', '2000'))
    (tmp_path / 'a.jpg').write_bytes(b'abd')
    with pytest.raises(ValueError):
        ps.verify()


def test_scale_icp_does_not_collapse_onto_a_patch():
    # A wide photo cloud where only part overlaps the LiDAR: free trimmed ICP would shrink it.
    rng = np.random.default_rng(3)
    ref = box(w=10, d=10, h=40)
    extra = rng.uniform([-60, -60, 0], [60, 60, 40], size=(4000, 3)) + [1032, 1968, 180]
    src = np.concatenate([ref, extra])
    r = scale_icp(src, ref, Similarity(1.0, np.eye(3), np.zeros(3)), trim=0.7)
    assert 0.67 <= r.transform.s <= 1.5


def test_grouped_weighted_median():
    from photoscan.fuse import grouped_weighted_median
    g = np.array([0, 0, 0, 2, 2]); v = np.array([5., 1, 3, 7, 9]); w = np.array([1., 1, 1, 1, 3])
    out = grouped_weighted_median(g, v, w, 3)
    assert out[0] == 3 and np.isnan(out[1]) and out[2] == 9


def test_local_search_recovers_geotag_offset():
    from photoscan.register import local_search
    ref = box(w=12, d=12, h=30)
    src = ref - ref.mean(0)
    true = Similarity(1.0, np.eye(3), ref.mean(0))
    noisy = Similarity(1.0, rot_z(np.deg2rad(15)), true.t + [14, -9, 0])
    T, score = local_search(src, ref, noisy)
    r = scale_icp(src, ref, T, trim=0.9)
    assert r.median < 0.2


def test_estimate_up_ignores_pitch():
    from photoscan.register import estimate_up
    rng = np.random.default_rng(4)
    cams = []
    for _ in range(20):
        c = rng.uniform(-50, 50, 3) * [1, 1, 0] + [0, 0, 1.6]
        tgt = rng.uniform(-20, 20, 3) * [1, 1, 0] + [0, 0, rng.uniform(20, 120)]  # looking up at towers
        cams.append(Camera.look_at(c, tgt, 800, 1000, 800))
    R = rot_z(0.4) @ align_up([0.3, 0.1, 0.95]).T          # arbitrary SfM frame
    framed = [Camera(c.K, c.R @ R.T, c.t, c.width, c.height) for c in cams]
    up = estimate_up(framed)
    assert np.degrees(np.arccos(np.clip(up @ (R @ [0, 0, 1]), -1, 1))) < 0.5
    mean_up = np.mean([c.up_vector() for c in framed], 0)
    assert np.degrees(np.arccos(mean_up @ (R @ [0, 0, 1]) / np.linalg.norm(mean_up))) > 5


def test_axes_convergence_finds_subject():
    from photoscan.register import axes_convergence
    target = np.array([10.0, 20.0, 15.0])
    cams = [Camera.look_at(target + [40 * np.cos(a), 40 * np.sin(a), -13], target, 800, 1000, 800)
            for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    assert np.allclose(axes_convergence(cams), target, atol=1e-6)


def test_subject_register_recovers_scale_and_yaw():
    from photoscan.register import subject_register
    tower = box(cx=0, cy=0, w=6, d=6, h=40, step=0.5, z0=180)
    base = box(cx=0, cy=0, w=16, d=10, h=12, step=0.5, z0=180)   # asymmetric base breaks 90 deg symmetry
    dst = np.concatenate([tower, base])
    R = rot_z(1.1) @ align_up([0.2, 0.1, 0.97]).T
    src = ((dst - [0, 0, 180]) / 9.0) @ R.T
    up = R @ [0, 0, 1]
    centre = R @ np.array([0, 0, 2.0])
    T, score, rep = subject_register(src, dst, up, centre, 180.0, 12.0, scales=np.geomspace(6, 14, 17))
    assert abs(T.s - 9.0) < 0.6 and score < 0.6


def test_subject_register_nearly_square_building_without_the_foot_of_its_walls():
    """Photos that miss the lowest 2 m used to leave the pose seated 3 m off."""
    from photoscan.register import subject_register
    dst = np.concatenate([box(cx=0, cy=0, w=16, d=14, h=8, step=0.5, z0=180),
                          box(cx=1.5, cy=1, w=8, d=8, h=50, step=0.5, z0=180)])
    dst = dst + np.random.default_rng(5).normal(scale=0.15, size=dst.shape)      # no lattice to lock onto
    R = rot_z(0.7) @ align_up([0.2, 0.1, 0.97]).T
    seen = dst[dst[:, 2] > 182]
    src = ((seen - [0, 0, 180]) / 9.0) @ R.T
    T, _, rep = subject_register(src, dst, R @ [0, 0, 1], R @ np.array([0.1, 0.1, 2.5]), 180.0, 10.0,
                               scales=np.geomspace(7, 13, 11), yaw_step=10)
    assert np.linalg.norm(T(src) - seen, axis=1).max() < 1.5 and abs(rep['yaw_deg'] - (360 - np.degrees(0.7))) < 1


def test_subject_points_keep_misclassified_shaft(tmp_path):
    from shapely.geometry import box as sbox
    from photoscan.footprints import subject_points
    fp = sbox(1010, 1990, 1016, 1996)
    enz = np.array([[1013, 1993, 220.0], [1013, 1993, 180.0], [1030, 1993, 200.0], [1013, 1993, 300.0]])
    cls = np.array([5, 2, 5, 7])      # shaft labelled vegetation, ground, tree outside, noise
    out = subject_points(enz, cls, fp)
    assert out.tolist() == [[1013, 1993, 220.0]]


def test_subject_points_survive_missing_ground_under_roof():
    from shapely.geometry import box as sbox
    from photoscan.footprints import subject_points
    ground = np.full((GRID.depth, GRID.width), np.nan)      # no ground returns under the building
    out = subject_points(np.array([[1013, 1993, 220.0]]), np.array([6]), sbox(1010, 1990, 1016, 1996),
                         ground=ground, grid=GRID)
    assert len(out) == 1


def test_wall_faces_exposed_sides_only():
    from photoscan.facade import wall_faces, face_points
    lab = np.zeros((6, 8), int)
    lab[2:4, 1:3] = 1          # 2x2 building
    lab[2:4, 3:5] = 2          # touching neighbour: shared wall is hidden
    roofY = np.where(lab > 0, 70, -1)
    f = wall_faces(lab, roofY, {1: 65, 2: 65})
    assert set(f['y']) == {66, 67, 68, 69, 70}
    b1 = f['bid'] == 1
    assert not ((f['nx'] == 1) & b1).any()              # east side of 1 touches 2
    assert ((f['nx'] == -1) & b1).sum() == 2 * 5         # west side: 2 cells x 5 levels
    pts, nrm = face_points(f, GRID)
    i = np.flatnonzero((f['nx'] == -1) & b1)[0]
    assert pts[i, 0] == GRID.west + 1.0 and nrm[i].tolist() == [-1, 0, 0]


def test_area_column_rasters_trees_vs_roofs():
    from photoscan.area import column_rasters
    tg = TargetGrid('EPSG:32616', 0.0, 10.0, 4, 2)
    lab = np.array([[1, 1, 0, 0], [1, 1, 0, 0]])
    enz = np.array([[0.5, 9.5, 100.0], [0.5, 9.5, 110.0], [0.5, 9.5, 115.0],   # roof 110 + tree 115 over it
                    [2.5, 9.5, 100.0], [2.5, 9.5, 108.0],                       # ground + tree outside
                    [3.5, 9.5, 300.0]])                                         # noise
    cls = np.array([2, 6, 5, 2, 5, 7])
    r = column_rasters(enz, cls, tg, lab)
    assert r['roof'][0, 0] == 110 and r['vegfrac'][0, 0] == 0.5
    assert r['canopy'][0, 2] == 108 and np.isnan(r['canopy'][0, 0]) and np.isnan(r['top'][0, 3])
    assert r['ground'][0, 2] == 100 and r['ng'][0, 0] == 1


def test_fill_within_does_not_cross_buildings():
    from photoscan.buildings import fill_within as _fill_within
    lab = np.array([[1, 1, 2, 2]])
    v = np.array([[10.0, np.nan, np.nan, 30.0]])
    out, filled = _fill_within(v, lab)
    assert out.tolist() == [[10.0, 10.0, 30.0, 30.0]] and filled.tolist() == [[False, True, True, False]]


def test_building_colours_erode_edges():
    from photoscan.naip import building_colours
    lab = np.zeros((5, 5), int); lab[1:4, 1:4] = 7
    rgb = np.zeros((5, 5, 3), np.uint8); rgb[lab == 7] = (200, 50, 50); rgb[2, 2] = (10, 200, 10)
    c = building_colours(rgb, np.ones((5, 5), bool), lab, None, erode=0)
    assert list(c[7][:3]) == [200, 50, 50] and c[7][3] == 9
    c = building_colours(rgb, np.ones((5, 5), bool), lab, None, erode=1)
    assert c[7] == (10, 200, 10, 1)


def test_spikes_removed_but_edges_and_towers_kept():
    from photoscan.buildings import remove_spikes
    lab = np.zeros((12, 12), int); lab[2:10, 2:10] = 1
    roof = np.where(lab > 0, 120.0, np.nan)
    roof[5, 5] = 160.0                                  # crane / antenna: 1 cell, +40 m
    roof[2:5, 7:10] = 135.0                             # a real 3x3 penthouse: kept (> max_cells)
    out, sp = remove_spikes(roof, lab)
    assert np.isnan(out[5, 5]) and sp.sum() == 1
    assert out[3, 8] == 135.0 and out[2, 2] == 120.0     # edges and penthouse untouched
    out, sp = remove_spikes(roof, lab, keep_ids=[1])     # tagged tower/spire: keep its spike
    assert out[5, 5] == 160.0


def test_tiers_and_roof_shapes():
    from photoscan.buildings import find_tiers, roof_shape
    rr, cc = np.mgrid[0:20, 0:20]
    r, c = rr.ravel().astype(float), cc.ravel().astype(float)
    stepped = np.where(c < 10, 230.0, 200.0)              # setback: two flat levels
    t = find_tiers(stepped)
    assert [round(x['elev']) for x in t] == [200, 230]
    assert roof_shape(stepped, r, c, t) == 'stepped'
    flat = np.full(400, 200.0)
    assert roof_shape(flat, r, c, find_tiers(flat)) == 'flat'
    gable = 200 + 6 - 0.6 * np.abs(r - 9.5)               # ridge along columns
    assert roof_shape(gable, r, c, find_tiers(gable)) == 'pitched'
    dome = 200 + 9 - 0.08 * ((r - 9.5) ** 2 + (c - 9.5) ** 2)
    assert roof_shape(dome, r, c, find_tiers(dome)) == 'dome'


def test_tag_height_units_and_levels():
    from photoscan.buildings import tag_height
    assert tag_height({'height': '30'}) == 30.0
    assert abs(tag_height({'height': '100 ft'}) - 30.48) < 0.01
    assert tag_height({'building:levels': '3'}) == 3 * 3.3 + 1
    assert tag_height({}) is None
    assert abs(tag_height({'height': "82'"}) - 24.99) < 0.01 and tag_height({'height': '12m'}) == 12


def test_columns_gap_fill_and_tag_fallback():
    from photoscan.buildings import Footprints, columns
    g = TargetGrid('EPSG:32616', 0.0, 20.0, 20, 20, y_offset=0.0)
    lab = np.zeros((20, 20), np.int32); lab[2:8, 2:8] = 1; lab[12:16, 12:16] = 2
    nan = np.full((20, 20), np.nan, np.float32)
    roof = nan.copy(); roof[2:8, 2:8] = 150.0; roof[4, 4] = np.nan          # one gap in building 1
    r = {'roof': roof, 'bld': roof.copy(), 'ground': np.where(lab == 0, 100.0, np.nan).astype(np.float32),
         'base': nan, 'canopy': nan, 'ng': np.zeros((20, 20)), 'vegfrac': np.zeros((20, 20))}
    fp = Footprints.from_labels(lab, [{'id': 'a', 'props': {}}, {'id': 'b', 'props': {'building:levels': '2'}}])
    prod, aux = columns(g, fp, r, log=lambda m: None)
    assert prod['roofY'][4, 4] == 150 and prod['inferred'][4, 4] == 1 and prod['inferred'][3, 3] == 0
    assert prod['inferred'][13, 13] == 2 and prod['roofY'][13, 13] == int(100 + 2 * 3.3 + 1)
    assert prod['groundY'][0, 0] == 100 and prod['roofY'][0, 0] == -1


def test_footprints_from_features_rasterises():
    from photoscan.buildings import Footprints
    g = TargetGrid('EPSG:32616', 1000.0, 2000.0, 20, 20)
    sq = lambda x0, y0, s: {'type': 'Feature', 'properties': {'id': f'{x0}'}, 'geometry': {'type': 'Polygon',
        'coordinates': [[[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]]]}}
    fp = Footprints.from_features([sq(1002, 1990, 6), sq(1010, 1985, 4)], g, crs='EPSG:32616')
    assert (fp.label == 1).sum() == 36 and (fp.label == 2).sum() == 16 and len(fp.records) == 2
    assert fp.label[5, 3] == 1        # north edge 2000-1996 = row 4..9 of building 1


def _toy_points():
    """Two buildings on a 20x20 grid: a 6x6 flat roof at 150 and a 4x4 roof at 120, ground 100."""
    rng = np.random.default_rng(0)
    pts, cls = [], []
    for x in range(20):
        for z in range(20):
            e, n = 0.5 + x, 19.5 - z
            if 2 <= x < 8 and 2 <= z < 8:
                h, c = 150.0, 6
            elif 12 <= x < 16 and 12 <= z < 16:
                h, c = 120.0, 6
            else:
                h, c = 100.0, 2
            for _ in range(3):
                pts.append((e + rng.uniform(-.4, .4), n + rng.uniform(-.4, .4), h)); cls.append(c)
    return np.array(pts), np.array(cls)


def test_build_buildings_from_points_offline(tmp_path):
    from photoscan.buildings import Footprints, build_buildings, read
    g = TargetGrid('EPSG:32616', 0.0, 20.0, 20, 20, y_offset=-36.0)        # floor rule, EarthCraft-style
    lab = np.zeros((20, 20), np.int32); lab[2:8, 2:8] = 1; lab[12:16, 12:16] = 2
    fp = Footprints.from_labels(lab, [{'id': 'a', 'props': {}}, {'id': 'b', 'props': {}}])
    enz, cls = _toy_points()
    recs = build_buildings(g, fp, tmp_path / 'p', points=(enz, cls, {'src': 'test'}), log=lambda m: None)
    r, b, m = read(tmp_path / 'p', expect_grid=g)
    assert r['roofY'][3, 3] == 114 and r['roofY'][13, 13] == 84 and r['groundY'][0, 0] == 64
    assert r['support'][3, 3] == 3 and r['support'][0, 0] == 0 and r['support'].dtype == np.uint16
    assert m['grid'] == g.to_dict() and m['lidar']['source'] == 'caller-supplied points'
    assert 'git' in m['version'] and b[0]['height_m']['p95'] == 50.0 and b[0]['confidence'] > 0.9
    with pytest.raises(FileExistsError):
        build_buildings(g, fp, tmp_path / 'p', points=(enz, cls, {}), log=lambda m: None)
    other = TargetGrid('EPSG:32616', 1.0, 20.0, 20, 20, y_offset=-36.0)
    with pytest.raises(ValueError):
        read(tmp_path / 'p', expect_grid=other)


def test_build_buildings_requires_explicit_lidar_source(tmp_path):
    from photoscan.buildings import Footprints, build_buildings
    g = TargetGrid('EPSG:32616', 0.0, 20.0, 20, 20)
    fp = Footprints.from_labels(np.zeros((20, 20), np.int32), [])
    with pytest.raises(ValueError):
        build_buildings(g, fp, tmp_path / 'q', ept='auto', log=lambda m: None)     # no cache given


def test_byte_budget():
    from photoscan.lidar import ByteBudget
    b = ByteBudget(100); b.take(60, 'a')
    with pytest.raises(ValueError):
        b.take(50, 'b')
    ByteBudget(None).take(10**12, 'unbounded')
