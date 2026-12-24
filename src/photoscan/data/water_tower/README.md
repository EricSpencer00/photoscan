# Chicago Water Tower sample

A 64 × 64 m crop used by `photoscan demo` and the tests, laid out like the output of `photoscan lidar`.

| File | Source | Licence |
|---|---|---|
| `points.npz`, `manifest.json` | USGS 3DEP, `USGS_LPC_IL_4County_Cook_2017_LAS_2019`: every return but noise, rounded to 1 cm | Public domain |
| `osm.json` | OpenStreetMap way 130147025, read from Overture Maps 2026-12-16.0 | ODbL 1.0, © OpenStreetMap contributors, Overture Maps Foundation |
| `frame.json`, `grid.json` | EarthCraft's original Chicago frame; `vertical_offset_m` was fitted to the saved ground around the tower | n/a |

Recreate the points with
`photoscan lidar --near 41.8972,-87.62443 --radius 32 --frame src/photoscan/data/water_tower/frame.json --out DIR`.
