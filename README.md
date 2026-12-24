# photoscan

Turn photographs into **metric, grid-aligned voxels with Minecraft block colours**,
anchored to airborne LiDAR. Shared by two projects:

* **EarthCraft**: Chicago in Minecraft (world-local transverse Mercator grid)
* **loyola-timelapse**: Chunky-rendered film of Loyola's Lake Shore Campus (UTM 16N, EPSG:32616)

Chunky renders blocks, not display-entity panels, so the output is block-level
geometry plus one block ID per voxel. It is not a texture skin.

Status: research prototype. One building (Chicago Water Tower) is reconstructed and
scored against a held-out LiDAR survey. Granada Center is **not** reconstructed yet
because Commons doesn't have the photos for it (see [Limits](#limits)).

## Try it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/photoscan demo --out runs/demo        # about 40 s, offline, no model weights
.venv/bin/python -m pytest -q -n auto --dist loadgroup
```

![Demo: a rendered photo, LiDAR roof heights, and the reconstruction from the south and the east](docs/demo.png)

The demo measures the Chicago Water Tower from a bundled USGS LiDAR crop, then takes photos through
every remaining stage: provenance, depth fitting, anchoring, fusion, carving, block colours, export
and evaluation. **Its photos are renders of the LiDAR building model in invented colours**, and the
renderer stands in for the two neural networks. So it shows that the pipeline works and recovers a
known answer; it says nothing about accuracy on real photos. For that, see the results below.

| Demo check (seed 0) | Simulated SfM | `--sfm sift` (real COLMAP, needs `.[sfm]`) |
|---|---|---|
| Photos registered | 14 of 14 | 40 of 40 |
| Largest anchor error | 0.34 m | not known: COLMAP picks its own frame |
| Voxels within one block of the model | 100% | 100% |
| Voxel IoU at 1 m | 0.63 | 0.64 |

## How it works

```
photos ─ provenance (sha256, licence, author, date, geotag)          classical
       ─ DISK + LightGlue matching            → COLMAP database        NEURAL
       ─ COLMAP incremental SfM / bundle adj. → poses + sparse points  classical
       ─ Mask2Former (ADE20K) segmentation    → class + confidence     NEURAL
       ─ Depth Anything V2 relative depth, RANSAC-fitted per image
         to that image's SfM points (1/d = a·disp + b)                 NEURAL + classical fit
       ─ anchor to LiDAR: similarity (scale, rotation, shift)          classical
       ─ confidence-weighted fusion on the target grid + free-space carving
       ─ CIELAB quantisation to blocks → voxels.npz, heights.npz, manifest.json
```

**Where a neural net helps, and where it doesn't** (see [docs/DESIGN.md](docs/DESIGN.md)):

| Step | Choice | Why |
|---|---|---|
| Matching | **Learned** (DISK + LightGlue) | Internet photos span decades, seasons and cameras. On the same 147 Water Tower photos, SIFT registered 22 and DISK+LightGlue registered 106. |
| Poses / structure | Classical COLMAP bundle adjustment | It reports reprojection error (1.18 px here); networks give no calibrated uncertainty. |
| Dense depth | **Learned** monocular depth, fitted to SfM | COLMAP's PatchMatch MVS needs CUDA (not available on an M1). Fitting per image to SfM points removes the network's unknown scale and shift, and rejects images whose fit is inconsistent. |
| Segmentation | **Learned** Mask2Former | Classes set fusion weights: trees, cars, people and sky get geometry weight 0. |
| Anchoring | Classical search + ICP | Inspectable and has residuals. Photos have no scale. |
| Fusion, carving, colour | Classical | Deterministic and unit-tested. |

### Reconciliation and balancing

Each observation gets weight = class weight × segmentation confidence × depth-fit
quality × distance falloff. Grey-scale (B&W film) photos add geometry and lightness,
**never hue**. A voxel keeps:
* `support`: summed positive evidence
* `views`: distinct photos that support it (default export needs at least 2)
* `against`: free-space votes, where another camera saw *through* it (trees, cars, bad depth)
* `confidence` = support / (support + against)
* colour as a weighted median over colour photos, plus a CIELAB spread that flags disagreement

Photos carry a date interval, and `PhotoSet.select(epoch)` keeps a 1930s photo from
being fused with a 2025 one.

### Metric anchoring: what worked and what didn't

All of these were tried on real data. The failures are kept as guards and tests:

1. **Mean camera "up" is biased.** People pitch up at towers, so the average image-up
   leans backward (a 30° tilt here). We instead use the direction most orthogonal to all
   camera x-axes, because horizons are held level (`register.estimate_up`).
2. **Geotag RANSAC with free scale is degenerate.** Commons geotags are 10–30 m off and the
   cameras cluster, so shrinking every camera onto one point still "fits". Scale comes from
   long-baseline distance ratios, refined by least squares on MSAC inliers (`pipeline._gps_init`).
3. **Trimmed ICP with free scale collapses** onto a patch of LiDAR (scale 1.0 → 0.07).
   Scale is now bounded, and every search score is *symmetric* (photo→LiDAR plus
   LiDAR→photo).
4. **Scene-wide registration of internet photos was unreliable.** The 106-image model
   drifts and folds near-symmetric façades. **Object-centric anchoring** worked: the cameras'
   optical axes converge on the subject, the subject's LiDAR is selected by its OSM
   footprint, and a symmetric-chamfer search over scale and yaw, followed by bounded
   ICP, aligns the two (`pipeline.anchor_subject`).
5. **Provider LiDAR classes are wrong per building.** The 2017 USGS survey labels the
   Water Tower's stone shaft as class 5 (high vegetation). Subject points are therefore every
   non-ground, non-noise return inside the footprint (`footprints.subject_points`), as in
   EarthCraft's `point_geometry.py`.

## Evaluation: Chicago Water Tower

Photos: 28 Commons photos whose titles name the tower; 24 were registered. Anchor: USGS EPT
`USGS_LPC_IL_4County_Cook_2017_LAS_2019` (18,794 subject points). **Holdout reference:
2022 ISGS Cook County LiDAR** (20,680 subject points, a different survey; ground surfaces
agree with 2017 to a median −0.011 m). All values are metres, inside the OSM footprint
(way 130147025). Reproduce with `scripts/eval_water_tower.py`.

| Experiment | Output | n | accuracy median | accuracy p90 | completeness median | F@0.5 m | F@1 m |
|---|---|---|---|---|---|---|---|
| **A** anchor on 2017, whole tower | sparse SfM points | 1,709 | 0.91 | 2.22 | 1.62 | 0.15 | 0.39 |
| | dense photo points | 1.31 M | 1.21 | 4.21 | 0.24 | 0.31 | 0.57 |
| | **exported 1 m voxels** | 4,204 | **1.18** | 2.90 | 0.73 | – | 0.51 |
| **B** anchor on 2017 below 200 m only; scored on the upper 30 m, which the anchor never saw | sparse SfM points | 551 | 0.90 | 1.91 | 1.71 | 0.15 | 0.37 |
| | exported 1 m voxels | 1,857 | 1.35 | 3.42 | 0.60 | – | 0.53 |
| **C** geotags + DEM only, no LiDAR geometry | dense photo points | 1,642 | 8.95 | 10.50 | 6.24 | 0.00 | 0.01 |
| floor: 2017 LiDAR vs 2022 LiDAR | points | 18,794 | 0.19 | 0.40 | 0.14 | 0.94 | 0.99 |

* Tower top height (99.5th percentile): **+4.3 m (A)**, **−1.2 m (B)**. Without LiDAR (C) the scale is 33% off and the top is 60 m off.
* Voxel IoU at 1 m is 0.23. 73% of photo voxels are within one cell of a LiDAR voxel.
* The per-column roof raster is **not** good for this slender tower: MAE 18 m (A). Photo points
  scatter 1–3 m around a 6 m shaft, so shaft-height voxels land over columns whose true
  top is the 20 m base. The figure below shows the shaft about 10 m wide against a true 6 m.

![Water Tower: photo voxels vs 2022 LiDAR](docs/water-tower-eval.png)

What this means: with LiDAR anchoring, photos recover a present-day building's shape to
about **1.2 m median / 3 m p90** at 1 m voxel resolution. That's enough for massing and
silhouette, not façade detail. Without LiDAR, Commons geotags give ~9 m errors.

## LiDAR buildings library (`photoscan.buildings`, schema `photoscan-buildings-v1`)

One implementation for any area, shared by EarthCraft and loyola-timelapse:

```bash
photoscan lidar-buildings --bbox=-87.6262,41.8962,-87.6226,41.8982 --naip 2023 --out runs/lb-water-tower
photoscan lidar-buildings --grid grid.json --footprints buildings.geojson --ept auto --out DIR
photoscan lidar-buildings --bbox=W,S,E,N --list-ept        # USGS EPT projects covering the area
```

```python
from photoscan.grid import TargetGrid
from photoscan.buildings import Footprints, build_buildings, read
grid = TargetGrid(crs, west, north, width, depth, cell=1.0, y_offset=0.0, y_round='floor')  # any metric CRS/WKT
fp = Footprints.from_geojson(path, grid)      # or Footprints.from_osm(grid), Footprints.from_labels(L, records)
build_buildings(grid, fp, out_dir, ept='auto', naip_years=[2023])   # resumable tiles in out_dir/tiles
rasters, buildings, manifest = read(out_dir)
```

**Inputs:**
* Any metric grid: origin, cell size, Y offset, and floor or round.
* Footprints from GeoJSON, OSM (Overpass) or an existing label raster.
* Any USGS EPT project; `auto` picks the newest one that fully covers the grid.
* Optional NAIP years for roof colour.

**`rasters.npz`** (all arrays `[z, x]`, world Y as int16, -1 = none):

| Key | Meaning |
|---|---|
| `roofY` | roof top per column |
| `baseY` | underside where the column is open below |
| `groundY` | ground per column |
| `canopyY` | tree tops outside buildings |
| `roof_block` | uint8 index into `blocks`; 255 = none |
| `inferred` | 0 measured / 1 filled from the same building / 2 tags / 3 type default |
| `label` | footprint index |
| `schema` | format version |

**`buildings.json`**, per footprint:
* `height_m` (median, p95, max), `tiers` (roof levels and setbacks, with area fractions)
* `roof_shape`: flat, pitched, dome, stepped or complex
* `observed_fraction`, `spike_cells_removed`, `confidence`, `inferred` source
* tag height and its difference from LiDAR, main roof block, roof RGB per NAIP year

**`manifest.json`**: inputs and licences.

**Rules** (classical and unit-tested):
* **Roof:** 98th percentile of non-vegetation returns inside the footprint.
* **Vegetation-labelled returns** count as roof only where NAIP isn't green, or where the
  provider labelled more than 80% of a building as vegetation (the 2017 Cook survey's
  Water Tower shaft).
* **Spikes** (cranes, antennas, stray returns): whatever a 3×3 grey opening removes that sits
  more than 6 m above the roof, unless the footprint is tagged tower/spire. Penthouses
  3 m or wider survive.
* **Gaps:** filled from the same building's measured columns. Footprints with no LiDAR get a
  flat roof from `height`/`building:levels` tags, else a type default; both are flagged.
* **Confidence:** observed fraction × spike penalty × footprint-size factor. It's 0.4 for
  tag-derived roofs and 0.15 for type defaults.

**Check against an independent survey:** around the Water Tower, roofY built from 2017 USGS
LiDAR was compared with the 2022 ISGS survey over 185 building columns. Bias −0.58 blocks,
MAE 1.43 blocks, 82% within one block.

**Presets:**
* `photoscan.loyola_build` is the loyola-timelapse preset. Its rasters format and Y
  convention are unchanged; it adds `label` and `schema`, and `inferred` can now also be 2 or 3.
* An EarthCraft adapter is being drafted in the EarthCraft session.

## Loyola area product: every building

For loyola-timelapse (1 mile around Sheridan & Devon, worldgen's 3408×3232 grid at E0/N0),
`runs/loyola-product/` holds geometry and colour for **all 8,440 worldgen footprints**:

| File | Content |
|---|---|
| `rasters.npz` | `[z, x]` arrays in world Y: `roofY` (LiDAR roof per column), `baseY` (underside where open below: canopies, carports), `roof_block` (NAIP 2023 colour per 1 m cell → block index in `blocks`), `inferred` (roof filled from neighbours), `canopyY` (tree tops), `groundY` |
| `buildings.json` | per id: LiDAR height (median/p95/max), roof shape (flat/pitched/stepped), main roof block, roof RGB for each NAIP year 2011–2023, open-below cells, LiDAR-minus-OSM height |
| `facades.npz` | photo-coloured wall voxels `x, y, z, block, window, views, bid` |
| `photo_report.json` | per photo group: status, anchor residuals, holdout, attribution |

Load with `photoscan.loyola.read_product(dir)`. Build: `scripts/loyola_lidar_tiles.py`
(resumable, one 256 m tile per run), `naip.resample`, `scripts/loyola_build.py`,
`scripts/loyola_photos.py` (plan / next), `scripts/loyola_merge.py`.

How it's built:
- **Roofs:** 2017 USGS LiDAR at full density, all classes. Vegetation-labelled returns count
  as roof only where NAIP isn't green (NDVI), which recovers misclassified masonry without
  putting trees on roofs.
- **Ground:** median of a 1–4 m ring around each footprint.
- **Coverage:** 8,408/8,440 buildings have LiDAR, median 99% of each footprint directly observed.
- **Heights vs worldgen:** LiDAR p95 height minus worldgen's OSM-derived `h` has median
  +1.0 m, but 29% of buildings differ by more than 5 m. Towers come out 10–25 m lower than
  OSM `height`. Examples: Malibu East 126 m (OSM 150 m), Granada Centre 55.6 m.

Photos: 403 open-licence Commons photos inside the grid, grouped by the building named in
the title (18 groups) or by geotag (16 groups):

| Outcome | Groups |
|---|---|
| Anchored and used | 1 (Mundelein Center: 34 photos registered; accuracy 0.95 m median against LiDAR + footprint walls; coverage of camera-facing walls 1.31 m; 6,006 wall voxels coloured on 7 buildings) |
| Anchored on fewer than 8 images, so discarded | 1 |
| Rejected by the gate (accuracy < 1.5 m, coverage < 2.5 m) | 18 |
| SfM failed (too few overlapping photos) | 13 |
| No anchor candidate | 1 |

The lower-half → upper-half holdout fails for Mundelein (10.8 m). Anchoring on only the
lower 7 storeys of a façade-only view is not stable, so treat its 0.95 m as a fit
residual, not an independent accuracy.

**Per era:**
- Roof colour per NAIP year (2011–2023) is in `buildings.json`.
- Geometry is present-day (2017 LiDAR) only.
- Demolished buildings: no open-licence dated photos placed any of them, so worldgen's own
  footprint/event model still applies to them.

## Use from the two projects

```python
from photoscan import export
from photoscan.grid import TargetGrid

cells, blocks, manifest = export.load('runs/export-tower')
# cells: Mx3 int (x east, y up, z south) on manifest['grid']; blocks: 'minecraft:quartz_block', ...
# Place directly when your world uses the same grid; otherwise re-voxelise:
grid = TargetGrid.from_json(manifest['grid'])
enz = grid.cell_centres(cells)                       # UTM 16N east/north/elevation
loyola = TargetGrid('EPSG:32616', 443669.0, 4651390.0, 2048, 2048, y_offset=-150)  # e.g. your DEM origin
loyola_cells = loyola.to_cells(enz)
```

`manifest.json` carries every photo's attribution (CC BY / BY-SA need it), the
transform, the anchor residuals and the limits. `heights.npz` holds a per-column top
raster (NaN where unobserved). EarthCraft's grid is a world-local transverse Mercator,
which `TargetGrid` accepts as WKT.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e '.[neural,sfm,dev]'
.venv/bin/photoscan photos --near 41.8972,-87.62443 --radius 150 --out runs/photos-water-tower
.venv/bin/photoscan lidar  --near 41.8972,-87.62443 --radius 250 --out runs/lidar-water-tower-2017-all
ls runs/photos-water-tower | grep -i "water.\?tower" | grep -v -i -E "place|pumping|station|hancock|ritz" > runs/tower-names.txt
.venv/bin/python -c "from photoscan.learned_match import extract_and_match as e; e('runs/photos-water-tower','runs/sfm-tower/matches.npz',names=open('runs/tower-names.txt').read().split())"
.venv/bin/python -m photoscan.sfm runs/photos-water-tower runs/sfm-tower --features learned --images $(cat runs/tower-names.txt)
.venv/bin/photoscan reconstruct --photos runs/photos-water-tower --sfm runs/sfm-tower \
    --lidar runs/lidar-water-tower-2017-all --subject 41.8972,-87.62443 --out runs/export-tower
.venv/bin/python scripts/eval_water_tower.py --ref 2022-crop.npz --ref-crs crop.wkt
.venv/bin/python -m pytest -q                      # no model weights needed
```

`pycolmap` and `torch` must not be imported in one process on macOS (two OpenMP
runtimes abort), so SfM runs as a subprocess. Weights (~2 GB) and the EPT cache live
in `~/.cache/photoscan` (override with `PHOTOSCAN_CACHE`).

## Handing a building to EarthCraft

EarthCraft places blocks in a frame: a CRS, a west and north origin, and a vertical offset. Give that
frame to the first step and every later cell is one of its blocks:

```bash
photoscan lidar --near LAT,LON --radius 40 --frame frame.json --project auto --out runs/lidar
photoscan reconstruct ... --lidar runs/lidar --subject LAT,LON --out runs/export
```

`frame.json` holds `crs`, `west`, `north` and `vertical_offset_m`. The export (`photoscan-export-v1`)
is the contract between the projects; photoscan does not write EarthCraft's own files.

## Limits

* **Results above predate two fixes.** The Water Tower and Loyola figures were measured before
  anchoring compared several headings and before ground pixels were left out of exports. They have
  not been measured again.
* **Nearly square buildings** fit a quarter-turn off almost as well when the LiDAR has few wall
  returns. `reconstruct` records `heading_vs_geotags_deg` and warns above 45°.

* **Granada Center:** LiDAR/NAIP geometry and colour are in the Loyola product (55.6 m); no photo reconstruction. Commons has no usable photos of it. 35 geotagged
  photos within 300 m register only 3 (a gymnasium set). The 2017 LiDAR is fetched and the
  pipeline runs, but it needs a walk-around capture: 30–60 overlapping phone photos, every
  façade, level horizon.
* Lone historical photos: `pipeline.single_view` fits monocular depth to reference
  points visible from a *known* camera. Recovering that camera automatically
  (localising against the SfM model) is not implemented, and nothing historical has been evaluated.
* Accuracy above is for a present-day building that has LiDAR. Demolished buildings would
  anchor to footprints and DEM only, which is closer to experiment C (metres to tens of metres).
* Colour is photographed appearance (lighting, season, white balance), not reflectance.
  The block palette is approximate texture means.
* Monocular depth smears thin structures by 1–3 m. Exports with fewer than 2 views or
  confidence below 0.6 are dropped, not filled. Unobserved surfaces are absent.

## Provenance

Ported from EarthCraft: EPT cropping (`ept_buildings.py`), observed-only voxelisation
(`point_geometry.py`), CIELAB block matching (`detail_facade.py`), camera handedness and
occlusion rules (`photo_layer` tests), Commons attribution and checksums
(`facade_photos.py`). Licence: MIT. Photo licences are recorded per file in
`photos.json` and in each export manifest. OSM footprints: © OpenStreetMap
contributors, ODbL.
