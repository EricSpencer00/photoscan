"""The whole pipeline, offline, on bundled data: ``photoscan demo --out runs/demo``.

Real: the USGS LiDAR crop and OSM footprint of the Chicago Water Tower (``data/water_tower``)
and every line of photoscan from the photo files on: LiDAR buildings, provenance checks,
per-image depth fitting, LiDAR anchoring, fusion, carving, block colours, export, evaluation.
They run through the same command functions a user calls.

Simulated: the photos are renders of the one-metre building model from that LiDAR in invented
colours, and they are anchored to a simulated scan of the same model, so the right answer is
known exactly (one-metre columns are up to a metre fatter than the real tower). The two neural
networks are replaced by the renderer's own classes and by its depth with an unknown
scale, shift and smooth error per photo (weights are ~2 GB). Structure from motion is
simulated too unless ``sfm='sift'`` runs COLMAP on the renders. So the scores say that the
pipeline is wired correctly and recovers a known answer. They do not measure accuracy on real
photographs; the README's Water Tower evaluation does.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from .camera import Camera
from .fuse import Cls
from .grid import TargetGrid
from .provenance import PhotoRecord, sha256
from .register import Similarity, align_up, rot_z

DATA = Path(__file__).parent / 'data' / 'water_tower'
SUBJECT = (41.8972, -87.62443)
SKY = (150, 185, 225)


# ----------------------------------------------------------------------------- rendering

@dataclass
class Scene:
    """Solid columns on a grid: roof and ground elevation (metres) and building labels, [z, x]."""
    grid: TargetGrid
    top: np.ndarray
    ground: np.ndarray
    label: np.ndarray
    seed: int = 0

    @classmethod
    def from_product(cls, rasters, grid, seed=0):
        y = lambda name: (rasters[name] + 1.0) * grid.cell - grid.y_offset     # top face of the block
        ground = y('groundY')
        built = (rasters['label'] > 0) & (rasters['roofY'] > rasters['groundY'])
        return cls(grid, np.where(built, y('roofY'), ground), ground, np.where(built, rasters['label'], 0), seed)

    def columns(self, enz):
        """(row, col) of points; outside the grid the nearest edge column is used."""
        g = self.grid
        return (np.clip((g.north - enz[:, 1]) / g.cell, 0, g.depth - 1).astype(np.intp),
                np.clip((enz[:, 0] - g.west) / g.cell, 0, g.width - 1).astype(np.intp))

    def surface(self, enz):
        """Height under points; the edge columns continue beyond the grid."""
        return self.top[self.columns(enz)]

    def colour(self, enz, building):
        """Invented limestone with darker window bands, and mottled paving; fixed in world space."""
        lattice = lambda p: np.sin(p @ np.array([127.1, 311.7, 74.7]) + self.seed) * 43758.5453 % 1
        coarse, fine = lattice(np.floor(enz / 1.5)), lattice(np.floor(enz / 0.4 + 0.01))
        shade = 0.72 + 0.28 * coarse + 0.3 * (fine - 0.5)
        window = building & (np.floor(enz[:, 2] / 2) % 3 == 0) & (np.floor((enz[:, 0] + enz[:, 1]) / 2) % 2 == 0)
        base = np.where(building[:, None], (214, 200, 158), (120, 122, 118)) * np.where(window, 0.35, 1.0)[:, None]
        return (base * shade[:, None]).clip(0, 255).astype(np.uint8)

    def render(self, cam: Camera, max_depth=160.0, step=0.4):
        """(rgb, depth along +Z with NaN for sky, classes) by marching rays through the columns."""
        rows, cols = np.mgrid[0:cam.height, 0:cam.width]
        pix = np.column_stack((cols.ravel() + 0.5, rows.ravel() + 0.5, np.ones(cam.width * cam.height)))
        rays = pix @ np.linalg.inv(cam.K).T @ cam.R
        hit = np.full(len(rays), np.nan)
        live = np.arange(len(rays))
        ceiling = self.top.max()
        for t in np.arange(step, max_depth, step):
            p = cam.centre + rays[live] * t
            inside = p[:, 2] < self.surface(p)
            hit[live[inside]] = t
            live = live[~inside & ~((p[:, 2] > ceiling) & (rays[live, 2] > 0))]
            if not len(live):
                break
        ok = np.flatnonzero(np.isfinite(hit))
        lo, hi = hit[ok] - step, hit[ok]
        for _ in range(8):
            mid = (lo + hi) / 2
            p = cam.centre + rays[ok] * mid[:, None]
            inside = p[:, 2] < self.surface(p)
            lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
        hit[ok] = hi
        p = cam.centre + rays[ok] * hi[:, None]
        r, c = self.columns(p)
        building = (self.label[r, c] > 0) & (p[:, 2] > self.ground[r, c] + 0.05)
        rgb = np.tile(np.array(SKY, np.uint8), (len(rays), 1))
        rgb[ok] = self.colour(p, building)
        cls = np.full(len(rays), int(Cls.SKY))
        cls[ok] = np.where(building, int(Cls.BUILDING), int(Cls.GROUND))
        shape = (cam.height, cam.width)
        return rgb.reshape(*shape, 3), hit.reshape(shape), cls.reshape(shape)


class RenderedPredictor:
    """Stands in for the networks: the renderer's classes, and its inverse depth under an unknown
    scale and shift with a smooth relative error, which is what a monocular network returns."""

    def __init__(self, renders, rng, error=0.01):
        self.classes, self.disparity = {}, {}
        for name, (_, depth, cls) in renders.items():
            inverse = np.nan_to_num(1 / depth)
            wobble = ndi.zoom(rng.normal(size=(5, 6)), (depth.shape[0] / 5, depth.shape[1] / 6), order=3)
            scale, shift = rng.uniform(0.02, 0.2), rng.uniform(-0.01, 0.0)
            self.disparity[name] = (inverse * (1 + error * wobble) - shift) / scale
            self.classes[name] = cls

    def segment(self, image, name):
        cls = self.classes[name]
        return cls, np.full(cls.shape, 0.95, np.float32)

    def relative_depth(self, image, name):
        return self.disparity[name]


# ----------------------------------------------------------------------------- inputs

def ring_cameras(scene, centre, rng, n=14, width=360, height=480):
    """People walking round the building: eye height, varying distance, camera pitched up."""
    cams = {}
    ground = float(np.median(scene.ground))
    mid = (scene.top.max() + ground) / 2
    for i in range(n):
        a = 2 * np.pi * (i + rng.uniform(-0.2, 0.2)) / n
        d = rng.uniform(42, 54)
        eye = (centre[0] + d * np.cos(a), centre[1] + d * np.sin(a), ground + 1.6)
        cams[f'render-{i:02d}.png'] = Camera.look_at(eye, (*centre, mid + rng.uniform(-3, 3)), 0.8 * height, width, height)
    return cams


def simulate_scan(out, scene, rng, roof_density=8, wall_density=3, noise=0.03):
    """An airborne scan of the scene, laid out like ``photoscan lidar`` output."""
    g = scene.grid
    lift = lambda d: (d // 1 + (rng.random(d.shape) < d % 1)).astype(int)       # fractional counts
    row, col = (np.repeat(a.ravel(), roof_density) for a in np.indices(scene.top.shape))
    pts = [np.column_stack((g.west + (col + rng.random(len(col))) * g.cell, g.north - (row + rng.random(len(row))) * g.cell,
                            scene.top[row, col]))]
    cls = [np.where(scene.label[row, col] > 0, 6, 2)]
    for axis in (0, 1):                             # vertical faces where neighbouring columns differ
        a, b = (scene.top[:-1], scene.top[1:]) if axis == 0 else (scene.top[:, :-1], scene.top[:, 1:])
        step = np.abs(a - b)
        r, c = np.nonzero(step > 1)
        count = lift(step[r, c] * wall_density)
        r, c = np.repeat(r, count), np.repeat(c, count)
        z = np.minimum(a, b)[r, c] + rng.random(len(r)) * step[r, c]
        along = rng.random(len(r))
        e, n = (c + along, r + 1.0) if axis == 0 else (c + 1.0, r + along)
        pts.append(np.column_stack((g.west + e * g.cell, g.north - n * g.cell, z)))
        cls.append(np.full(len(r), 6))
    out.mkdir(parents=True)
    xyz = np.concatenate(pts)
    np.savez_compressed(out / 'points.npz', xyz=xyz + rng.normal(scale=noise, size=xyz.shape), classification=np.concatenate(cls))
    (out / 'grid.json').write_text(json.dumps(g.to_dict(), indent=1))
    (out / 'manifest.json').write_text(json.dumps({'source': 'simulated scan of the demo building model', 'points': len(xyz)}))


def write_photos(out, renders, cams, grid, rng, gps_noise=8.0):
    """photos.json + PNGs, with geotags as poor as real ones."""
    out.mkdir(parents=True)
    to = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    records = []
    for name, (rgb, _, _) in renders.items():
        Image.fromarray(rgb).save(out / name)
        e, n = cams[name].centre[:2] + rng.normal(scale=gps_noise, size=2)
        lon, lat = to.transform(e, n)
        records.append(PhotoRecord(id=name, file=name, sha256=sha256(out / name), author='photoscan demo renderer',
                                   licence='CC0', source_url='synthetic', gps=(float(lat), float(lon)),
                                   notes=['Synthetic render, not a photograph']).__dict__)
    (out / 'photos.json').write_text(json.dumps(records, indent=1))


def simulate_sfm(out, renders, cams, to_grid: Similarity, rng, per_image=500, point_noise=0.03, pixel_noise=0.4):
    """A COLMAP text model of the renders in an arbitrary frame: ``to_grid`` maps it onto the grid."""
    from .pipeline import transform_camera
    inverse = to_grid.inverse()
    points = []
    for name, (_, depth, cls) in renders.items():
        world, _ = cams[name].backproject(depth, cls != Cls.SKY)
        points.append(world[rng.choice(len(world), min(per_image, len(world)), replace=False)])
    points = np.concatenate(points)
    seen = {}
    for name, (_, depth, _) in renders.items():
        uv, z = cams[name].project(points)
        ok = np.flatnonzero(cams[name].visible(uv, z))
        d = depth[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        ok = ok[np.abs(d - z[ok]) < 0.3]
        seen[name] = (ok, uv[ok] + rng.normal(scale=pixel_noise, size=(len(ok), 2)))
    tracks = np.bincount(np.concatenate([ok for ok, _ in seen.values()]), minlength=len(points))
    model = out / 'model'
    model.mkdir(parents=True)
    local = inverse(points + rng.normal(scale=point_noise, size=points.shape))
    model.joinpath('points3D.txt').write_text(''.join(
        f'{i + 1} {p[0]} {p[1]} {p[2]} 200 190 160 {pixel_noise}\n' for i, p in enumerate(local) if tracks[i] >= 2))
    cameras, images = [], []
    for i, (name, cam) in enumerate(cams.items(), 1):
        c = transform_camera(cam, inverse)
        x, y, z, w = Rotation.from_matrix(c.R).as_quat()
        cameras.append(f'{i} PINHOLE {c.width} {c.height} {c.K[0, 0]} {c.K[1, 1]} {c.K[0, 2]} {c.K[1, 2]}\n')
        ok, uv = seen[name]
        images.append(f'{i} {w} {x} {y} {z} {c.t[0]} {c.t[1]} {c.t[2]} {i} {name}\n' +
                      ' '.join(f'{u:.3f} {v:.3f} {k + 1 if tracks[k] >= 2 else -1}' for (u, v), k in zip(uv, ok)) + '\n')
    model.joinpath('cameras.txt').write_text(''.join(cameras))
    model.joinpath('images.txt').write_text(''.join(images))


# ----------------------------------------------------------------------------- report

def side_view(cells, colours, grid, facing, ylo, yhi, scale=6):
    """Orthographic elevation of voxels seen from the south (z decreasing) or the east."""
    across, depth = (cells[:, 0], cells[:, 2]) if facing == 'south' else (grid.depth - 1 - cells[:, 2], cells[:, 0])
    ok = (cells[:, 1] >= ylo) & (cells[:, 1] < yhi)
    order = np.argsort(depth[ok], kind='stable')      # nearest voxel painted last
    img = np.full((yhi - ylo, max(grid.width, grid.depth), 3), 245, np.uint8)
    img[yhi - 1 - cells[ok, 1][order], across[ok][order]] = colours[ok][order]
    return Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)


def preview(path, photo, rasters, cells, blocks, grid):
    """photo | LiDAR roof heights | reconstruction from the south | from the east."""
    from .blocks import PALETTE
    base = int(np.median(rasters['groundY']))
    top = int(rasters['roofY'].max()) + 3
    rgb = np.array([PALETTE[b] for b in blocks], np.uint8).reshape(-1, 3)
    views = [side_view(cells, rgb, grid, f, base, top) for f in ('south', 'east')]
    h = views[0].height
    height = np.where(rasters['label'] > 0, rasters['roofY'] - rasters['groundY'], 0).clip(0)
    grey = (255 * height / max(height.max(), 1)).astype(np.uint8)
    tiles = [photo.resize((round(photo.width * h / photo.height), h)),
             Image.fromarray(grey).convert('RGB').resize((h, h), Image.NEAREST), *views]
    sheet = Image.new('RGB', (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), h), 'white')
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 8
    sheet.save(path)


def run(out, sfm='simulated', seed=0, log=print):
    """Run every stage into a new directory ``out`` and return the summary dict."""
    from . import cli, export
    from .buildings import read
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; choose a new --out')
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    command = lambda *args: cli.parser().parse_args([str(a) for a in args])
    subject = f'{SUBJECT[0]},{SUBJECT[1]}'

    log('1/5 LiDAR buildings from the bundled USGS crop')
    cli.cmd_lidar_buildings(command('lidar-buildings', '--points', DATA, '--osm', DATA / 'osm.json', '--out', out / 'buildings'))
    grid = TargetGrid.from_json(DATA / 'grid.json')
    rasters, buildings, _ = read(out / 'buildings', expect_grid=grid)

    log('2/5 rendering synthetic photos and a scan of the same model')
    scene = Scene.from_product(rasters, grid, seed)
    centre = Transformer.from_crs(4326, grid.crs, always_xy=True).transform(SUBJECT[1], SUBJECT[0])
    cams = ring_cameras(scene, centre, rng, n=14 if sfm == 'simulated' else 40)     # SIFT needs views ~10 degrees apart
    renders = {name: scene.render(cam) for name, cam in cams.items()}
    write_photos(out / 'photos', renders, cams, grid, rng)
    simulate_scan(out / 'scan', scene, rng)

    log(f'3/5 structure from motion ({sfm})')
    truth = None
    if sfm == 'simulated':
        frame = align_up([0.2, -0.3, 0.93]) @ rot_z(rng.uniform(-np.pi, np.pi))
        truth = Similarity(float(rng.uniform(5, 15)), frame, np.array([*centre, float(np.median(scene.ground))]))
        simulate_sfm(out / 'sfm', renders, cams, truth, rng)
    else:
        cli.cmd_sfm(command('sfm', out / 'photos', out / 'sfm', '--features', sfm))

    log('4/5 anchoring, fusion and export')
    cli.cmd_reconstruct(command('reconstruct', '--photos', out / 'photos', '--sfm', out / 'sfm', '--lidar', out / 'scan',
                                '--subject', subject, '--osm', DATA / 'osm.json', '--out', out / 'export'),
                        predictor=RenderedPredictor(renders, rng))

    log('5/5 evaluation against the scan')
    cli.cmd_eval(command('eval', '--export', out / 'export', '--ref', out / 'scan' / 'points.npz', '--subject', subject,
                         '--osm', DATA / 'osm.json'))
    shutil.copy(DATA / 'frame.json', out / 'frame.json')
    cells, blocks, manifest = export.load(out / 'export')
    preview(out / 'preview.png', Image.open(out / 'photos' / 'render-00.png'), rasters, cells, blocks, grid)
    summary = {'synthetic_photos': True, 'neural_networks_run': False, 'sfm': sfm,
               'buildings': [{k: b.get(k) for k in ('id', 'name', 'status', 'height_m', 'confidence')} for b in buildings],
               'voxels': manifest['voxels'], 'registered_images': manifest['reconstruction']['registered_images'],
               'anchor': {k: manifest['reconstruction']['anchor'][k] for k in ('accuracy_median_m', 'coverage_median_m')},
               'evaluation': json.loads((out / 'export' / 'evaluation.json').read_text())}
    if truth is not None:
        found = Similarity.from_dict(manifest['transform_sfm_to_grid'])
        lo, hi = scene.ground.min(), scene.top.max()
        corners = np.array([[centre[0] + dx, centre[1] + dy, z] for dx in (-8, 8) for dy in (-8, 8) for z in (lo, hi)])
        probe = truth.inverse()(corners)
        summary['anchor_error_m'] = float(np.linalg.norm(found(probe) - truth(probe), axis=1).max())
        summary['anchor_scale_error'] = float(abs(found.s / truth.s - 1))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    log(f"demo finished: {summary['voxels']} voxels; open {out / 'preview.png'} and {out / 'summary.json'}")
    return summary

