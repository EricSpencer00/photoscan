"""The offline demo is the end-to-end test: every stage, through the CLI's own command functions."""
import json

import numpy as np
import pytest

from photoscan import cli, export
from photoscan.buildings import Footprints, columns, rasters_from_points, read
from photoscan.demo import DATA, SUBJECT, run
from photoscan.grid import TargetGrid
from photoscan.lidar import load_points

pytestmark = pytest.mark.xdist_group('demo')        # one worker, so the demo runs once


@pytest.fixture(scope='module')
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp('demo') / 'run'
    return out, run(out, log=lambda m: None)


def test_demo_recovers_the_known_transform(demo):
    out, summary = demo
    assert summary['registered_images'] == 14
    assert summary['anchor_error_m'] < 1.0 and summary['anchor_scale_error'] < 0.01
    anchor = json.loads((out / 'export' / 'manifest.json').read_text())['reconstruction']['anchor']
    assert anchor['heading_vs_geotags_deg'] < 30


def test_demo_voxels_lie_on_the_building(demo):
    out, summary = demo
    score = summary['evaluation']['voxels_1m']
    assert score['pred_within_1_cell'] > 0.98 and score['iou'] > 0.5
    assert summary['evaluation']['points']['recall@1.0m'] > 0.9
    cells, blocks, manifest = export.load(out / 'export')
    rasters, _, _ = read(out / 'buildings')
    z, x = np.nonzero(rasters['label'])
    # Paving is the DEM's job: nothing is exported away from the building.
    assert x.min() - 2 <= cells[:, 0].min() and cells[:, 0].max() <= x.max() + 2
    assert z.min() - 2 <= cells[:, 2].min() and cells[:, 2].max() <= z.max() + 2
    assert len(blocks) == len(cells) == manifest['voxels'] and len(set(blocks)) > 3
    assert len(manifest['attribution']) == 14 and (out / 'preview.png').stat().st_size > 1000


def test_demo_refuses_to_overwrite(demo):
    with pytest.raises(SystemExit):
        run(demo[0], log=lambda m: None)


def test_water_tower_shaft_is_not_a_tree():
    """The survey labels the 55 m stone shaft vegetation; the wings beside it are labelled building."""
    grid = TargetGrid.from_json(DATA / 'grid.json')
    xyz, cls = load_points(DATA / 'points.npz')
    fp = Footprints.from_osm(grid, cache=DATA / 'osm.json')
    prod, aux = columns(grid, fp, rasters_from_points(grid, fp.label, xyz, cls))
    height = np.nanmax(aux['roof'][fp.label > 0]) - np.median(aux['gfill'])
    assert 50 < height < 58            # OSM says 55.4 m


def test_frame_grid_cells_are_whole_blocks_of_the_frame():
    frame = json.loads((DATA / 'frame.json').read_text())
    grid = TargetGrid.in_frame(frame, *SUBJECT, 20)
    assert (grid.west - frame['west']) % 1 == 0 and (frame['north'] - grid.north) % 1 == 0
    assert grid.y_offset == frame['vertical_offset_m'] and (grid.width, grid.cell) == (40, 1.0)
    lon_lat = grid.transformer_from(4326).transform(SUBJECT[1], SUBJECT[0])
    cell = grid.to_cells([[*lon_lat, 0]])[0]
    assert abs(cell[0] - 20) <= 1 and abs(cell[2] - 20) <= 1
    with pytest.raises(ValueError):
        TargetGrid.in_frame({'crs': 'EPSG:32616', 'west': 0, 'north': 0}, *SUBJECT, 20)


def test_lidar_command_reports_an_empty_crop(tmp_path, monkeypatch):
    from photoscan import lidar
    monkeypatch.setattr(lidar, 'ept_crop', lambda *a, **k: (np.empty((0, 3)), np.empty(0, np.uint8), {}))
    with pytest.raises(SystemExit, match='--project auto'):
        cli.main(['lidar', '--near', '37.77,-122.42', '--out', str(tmp_path / 'x')])
