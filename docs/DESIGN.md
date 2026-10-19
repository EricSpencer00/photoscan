# photoscan — design (draft for review)

Turn photos (modern and dated historical) into **metric, grid-aligned 3D
geometry plus colour samples** for voxel worlds. Shared by `~/earthcraft`
(EarthCraft, Minecraft Chicago) and `~/loyola-timelapse` (Chunky film).
Status: design only. Nothing is implemented until this is approved.

## 1. Principles carried over from EarthCraft

The Water Tower photo-skin experiment (`earthcraft/docs/FACADE_PHOTO_EXPERIMENT.md`)
taught four rules that this package keeps:

1. **LiDAR is the metric truth; photos add detail and history.** Photos carry
   no scale. Every reconstruction gets an explicit similarity transform
   (scale, rotation, translation) to a reference, or it is refused.
2. **Unknown stays unknown.** No gap filling or extrusion unless asked for, and
   then it is tagged `inferred`, never `observed`. Every voxel records its
   source and confidence.
3. **Provenance is frozen.** Each input photo has SHA-256, source URL, author,
   licence, capture date and date confidence. Commons attribution goes into every
   output manifest. Inputs must already exist; outputs refuse to overwrite.
4. **Report what you measured.** Accuracy claims come only from the evaluation
   harness against held-out LiDAR, never from training overlap. (The Water Tower
   silhouette fit scored 0.90 IoU but was never independently validated.)

Lesson from v3: recolouring a coarse 1 m shell gives a staircase look, and
display entities don't render in Chunky. So the output here is **blocks**:
geometry and per-face colour, quantised to a block palette.

## 2. Pipeline

```
photos + metadata ──► ingest (provenance, EXIF, date, licence)
        │
        ├─► segment (per-pixel class + confidence)            [neural]
        │
        ├─► multi-view group? ──yes──► match + SfM + MVS        [neural matching, classical BA]
        │                    └─no───► monocular depth           [neural]
        │
        ├─► register to reference (LiDAR / OSM footprint / DEM)  [classical]
        │        → metric similarity transform + residuals
        │
        ├─► fuse into a confidence-weighted TSDF / voxel grid on the target grid
        │
        └─► export: height/roof raster, voxel set, per-face colour → block IDs
                     + manifest (provenance, transforms, error report)
```

### 2.1 Where a neural net helps and where it doesn't

| Step | Choice | Why |
|---|---|---|
| Feature matching | **Learned** (MASt3R; fallback SuperPoint+LightGlue) | Historical vs modern, B&W vs colour, decades of lighting change: SIFT fails. EarthCraft's west→south-A test found **0** SIFT homography inliers. |
| Pose + structure | **Classical** (COLMAP/pycolmap bundle adjustment, or MASt3R-SfM global alignment refined by BA) | BA gives reprojection residuals and covariances we can trust and report. Networks don't give calibrated uncertainty. |
| Dense depth, multi-view | Classical PatchMatch MVS (COLMAP) when ≥3 good views; otherwise MASt3R dense pointmaps | MVS is metric-consistent with BA. MASt3R is the fallback for sparse, wide-baseline sets. |
| Single photo depth | **Learned** (Depth Anything V2 Metric/Relative, ViT-L) | Nothing else exists for a lone 1930s photo. Treated as *relative* depth, then scale/shift fitted to LiDAR/footprint. Low weight. |
| Segmentation | **Learned** (Mask2Former/OneFormer on ADE20K or Cityscapes classes; SAM 2 to refine edges) | Classical colour rules (the GrabCut buff-stone seed) don't generalise. |
| Registration to reference | **Classical** (RANSAC + ICP / scale-ICP on building points; footprint-edge alignment for 2D) | Small, inspectable, has residuals. |
| Fusion, voxelisation, block colour | **Classical** (weighted TSDF, robust median in CIELAB, palette nearest neighbour) | Deterministic and testable. |

Everything runs locally on the M1 Max (PyTorch MPS). Models are fetched once,
their checksums are pinned, and they are cached on the internal disk (`~/.cache/photoscan` or a caller-supplied directory; the LaCie is retired). No hosted
inference.

### 2.2 Semantic balancing

Each pixel gets a class and a softmax confidence. Fusion weight =
`class_weight × seg_conf × view_weight × depth_conf`.

| Class | Geometry weight | Colour weight | Note |
|---|---|---|---|
| building / wall / roof | 1.0 | 1.0 | target |
| window / door | 1.0 | 0.6 | reflections |
| ground / street / sidewalk | 0.3 (used for registration only) | 0.3 | DEM wins |
| vegetation | 0 | 0 | masked out. Tree points are carved as free space only if seen through. |
| vehicle / person / sign | 0 | 0 | transient |
| sky | 0 (free space only) | 0 | |
| interior (through glass) | 0 | 0 | |

`view_weight` covers grazing angle (cos θ), distance (pixels per metre),
blur, JPEG/film-grain level, and whether the photo is greyscale. Greyscale photos
add geometry but **no hue**, only luminance as a weak prior.

Disagreement between photos: per voxel, keep a weighted histogram of
signed distance and colour samples. Use a robust (Huber/median) estimate, and
flag voxels whose spread exceeds a threshold as `contested`. Contested voxels
are not exported unless `--allow-contested` is set.

**Time.** Each photo has a date interval. Fusion only mixes photos whose
intervals overlap a requested epoch (for example `--epoch 1965`), so a 1930s
photo never fights a 2025 one. For Loyola, the present-day LiDAR anchors
buildings that still stand. Demolished ones are anchored by footprint (Sanborn
maps / OSM history) plus single-view depth, and are marked low confidence.

### 2.3 Metric anchoring

In order of preference:
1. **LiDAR** (USGS EPT `IL_4County_Cook_2017_LAS_2019`, plus the frozen 2022
   county points EarthCraft already holds): 7-DoF scale-ICP of the SfM cloud
   against class-6 building returns.
2. **Footprint + height** (OSM, Cook County building footprints): fit scale and
   yaw so the projected wall edges match footprint edges, and use the ground line from the DEM.
3. **Known dimension** typed by the user (for example "doorway 2.1 m"), as a last resort.

Output: transform, RMS residual and inlier count. Reconstructions with residual
over 1 m (configurable) are refused.

## 3. Package layout

```
photoscan/
  grid.py         TargetGrid: CRS, origin, cell size, axis convention
                  (EarthCraft EPSG:6455-derived frame, Loyola EPSG:32616 E0/N0)
  provenance.py   PhotoRecord, Commons fetch + attribution, checksums (from facade_photos.py)
  camera.py       pinhole, handedness, projection, UV (from facade_registration / tests)
  lidar/ept.py    EPT crop + index (from ept_buildings.py), voxelize (point_geometry.py)
  segment.py      semantic masks + confidences
  depth.py        monocular depth + scale/shift fit
  sfm.py          matching (MASt3R / LightGlue) + pycolmap BA + MVS
  register.py     scale-ICP, footprint alignment, DEM ground
  fuse.py         weighted TSDF / voxel histogram, epochs, contested flags
  blocks.py       CIELAB → block palette (from detail_facade.py nearest_block)
  export.py       height raster (GeoTIFF + .npy), voxel set (.npz), face colours, manifest.json
  evaluate.py     vs LiDAR: height RMSE, roof-raster MAE, voxel IoU, chamfer (m)
  cli.py          photoscan ingest | reconstruct | register | fuse | export | eval
```

Heavy dependencies (torch, pycolmap, MASt3R) are optional extras
(`pip install photoscan[neural,sfm]`). The core (grid, LiDAR, fuse, blocks,
evaluate) depends only on numpy, scipy, pyproj, shapely, laspy and rasterio, so
the tests run quickly without model weights.

Integration: both projects import `photoscan` and read only `export/`
artifacts plus `manifest.json`. EarthCraft's existing photo layer stays as it is.
Loyola's `worldgen.py` can replace its fixed `granada` material and height with the
exported voxel set and block IDs.

## 4. Evaluation

Holdout: the LiDAR that is scored is **never** the LiDAR used for anchoring.
Anchor with OSM footprint + DEM (or with spatially disjoint LiDAR tiles / the 2017
set), then score against the 2022 points (or the reverse). Metrics, all in metres:

- roof-height raster: MAE, RMSE, p95 over the footprint at 1 m
- façade points: chamfer distance, % within 0.5 m / 1 m
- voxel IoU at 1 m against LiDAR voxelisation
- coverage: % of LiDAR façade cells observed by photos

Targets: **Chicago Water Tower** (existing frozen photos and LiDAR) and **Granada
Centre** (~42.0010, -87.6612; Commons + user-owned photos if available).

Expected accuracy (to be confirmed by eval, not promised): multi-view
modern photos about 0.3–0.7 m façade RMSE after LiDAR anchoring. A single-view
historical photo is likely 1–3 m and only good enough for massing and colour.

## 5. Open questions for you

1. **Name / licence**: `photoscan` + MIT? The repo stays local; nothing goes to GitHub until you confirm.
2. **Granada photos**: Commons only, or will you take a calibrated phone walk-around
   (best possible input: 30–60 overlapping shots)?
3. **COLMAP**: OK to `brew install colmap` (or use `pycolmap` wheels) and download
   MASt3R / Depth Anything V2 / Mask2Former weights (~3 GB) to `/Volumes/LaCie`? (Superseded: the LaCie is retired; see section 6.)
4. **Granada scope**: present-day only first, or also the 1991-era epoch the film needs?

## 6. Implementation notes (2026-10-18, after approval)

Decisions taken by the user: name `photoscan`, MIT, local-only repo; Commons photos first;
pycolmap + weights OK; present-day Granada first.

Deviations from the plan above, and why:

* **Storage:** caches live in `~/.cache/photoscan`, not `/Volumes/LaCie`. EarthCraft's
  AGENTS.md retires the LaCie and forbids writing to external drives.
* **Matching:** the pycolmap 4.2 macOS wheel has no ONNX, so COLMAP's ALIKED/LightGlue
  aborts. DISK + LightGlue run in kornia on MPS, and the matches are imported into
  COLMAP's database for RANSAC verification and BA.
* **MASt3R:** not used. DISK+LightGlue+COLMAP registered 106/147 photos, and its BA
  residuals are reportable.
* **MVS:** COLMAP PatchMatch needs CUDA. Dense depth is Depth Anything V2 (relative),
  RANSAC-fitted per image to SfM points.
* **EPT project name:** the bucket prefix is `USGS_LPC_IL_4County_Cook_2017_LAS_2019`.
* **Anchoring:** scene-wide anchoring of internet photo sets failed (tilt, geotag scale
  degeneracy, ICP collapse, SfM drift). Object-centric anchoring to one building's
  footprint LiDAR is the working path. See README "Metric anchoring".
* **Granada:** blocked on photos (see README Limits).
