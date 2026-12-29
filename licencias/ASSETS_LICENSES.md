# Asset and licence manifest

## Original content (this repository)

Everything below was written for this project and contains no third-party art, sound or code
copied from other simulators.

| Asset group | Where | How it is made |
|---|---|---|
| Aircraft exteriors, cockpits, instrument faces, liveries (fictional operators) | `crates/app/src/aircraft/` | procedural meshes and canvas-drawn textures generated in code at start-up |
| Aircraft definitions and flight model coefficients | `crates/sim/src/aircraft/` | class-representative estimates, see `docs/FLIGHT_MODEL_VALIDATION.md` |
| Airport furniture, lights, markings, landmark models, vegetation, vehicles | `crates/app/src/scenery/` | procedural meshes; placement from open data, appearance authored (exception: the Higer lighthouse, see below) |
| Sounds (engines, airflow, ground roll, warnings, switches, rain) | `crates/app/src/audio/dsp.rs` | synthesised in code, no recordings |
| Shaders (water, clouds, surfaces) and sky, weather effects | `assets/shaders/`, `crates/app/src/` | original |
| Facade modules | `tools/assets/bake_facades.py` -> `assets/materials/facade_a.png`, `facade_n.png` | original: 40 generic window, door and wall modules modelled as boxes and baked to colour weights, normal, occlusion and height. horrd.com (CC0) was looked at as a source and not used |
| Leaf cards | `tools/assets/bake_leaves.py` -> `assets/materials/leaves.png` | original: broadleaf and conifer sprays, bare twigs, hedge and reeds drawn leaf by leaf by the script (brightness, tilt, coverage). No external source, no photographs. |
| User interface | `crates/app/src/ui/` | original layout and palette (egui) |

Aircraft are generic representatives of their class (`L-172`, `P-28`, `T-62`, `TB-9`, `B-72`,
`CJ`, `K-320`) with fictional names and operators. No manufacturer or airline trademarks,
logos or liveries are used.

## Geographic data

See `docs/DATA_SOURCES.md` for the full table (dataset, version, resolution, licence,
attribution, coverage). Summary of obligations for anyone redistributing `assets/world`:

- Copernicus DEM GLO-30: attribution to DLR / Airbus / Copernicus programme.
- ESA WorldCover 2021: CC BY 4.0.
- Copernicus Sentinel-2: "Contains modified Copernicus Sentinel data 2026".
- Overture Maps (OpenStreetMap-derived themes): ODbL 1.0, "© OpenStreetMap contributors,
  Overture Maps Foundation"; the extracted vector data stays under ODbL (share-alike).
- EGM96 geoid: public domain.
- PNOA máxima actualidad orthophoto (IGN España / CNIG): CC BY 4.0, required credit "PNOA
  cedido por © Instituto Geográfico Nacional". MDT05 / MDT02 elevation model (IGN España):
  CC BY 4.0 scne.es, credited to the Instituto Geográfico Nacional de España. Fetched from the WMS
  `https://www.ign.es/wms-inspire/pnoa-ma` (layer `OI.OrthoimageCoverage`) and the WCS
  `https://servicios.idee.es/wcs-inspire/mdt` by `tools/gis/hires.py`.
- BD ORTHO orthophoto and RGE ALTI elevation model (IGN France): Licence Ouverte / Open Licence
  2.0 (Etalab), credit "© IGN". Fetched from `https://data.geopf.fr/wms-r` (layer
  `ORTHOIMAGERY.ORTHOPHOTOS`) by the same script.
- Buildings of Gipuzkoa (b5m, Diputación Foral de Gipuzkoa / Gipuzkoako Foru Aldundia): **CC BY-SA 4.0**.
  The Gipuzkoa records of `assets/world/b3` are derived from them and are offered under CC BY-SA 4.0 too.
- b5m LiDAR 2017 (Diputación Foral de Gipuzkoa): CC BY 4.0. Roof shapes and trees.
- BD TOPO and LiDAR HD (IGN France): Licence Ouverte / Open Licence 2.0, credit "© IGN". Buildings and
  trees on the French side.

The orthophotos and the detailed elevation cover only the rectangles of
`tools/gis/hires_areas.json` (airport, Txingudi bay and the nearby coast); everywhere else the
imagery is Sentinel-2 and the relief is Copernicus DEM.

The same credits are shown in the game (main menu > Datos, licencias y créditos).

## Live weather (Open-Meteo, CC BY 4.0)

Optional "Tiempo real" weather: "Weather data by Open-Meteo.com", CC BY 4.0, fetched at run time
from `api.open-meteo.com` (nothing is redistributed with the game). Model data, not an official
METAR. Licence text and the non-commercial condition of the free API are still to be verified on
the provider's site: see `docs/LIVE_WEATHER.md`.

## Surface materials (Poly Haven, CC0 1.0)

PBR texture sets downloaded from Poly Haven by `tools/assets/fetch_polyhaven.py` into
`assets/materials` (not in git; the script records source and licence in
`assets/materials/index.json`, from which this table is copied). CC0 needs no attribution; the
sources are listed anyway. The web build ships them reduced to 512 px
(`tools/assets/pack_web_assets.py`).

| Material in the game | Source | Licence | Maps |
|---|---|---|---|
| `runway_asphalt` | https://polyhaven.com/a/asphalt_02 | CC0 1.0 | ao, diff, nor, rough |
| `road_asphalt` | https://polyhaven.com/a/asphalt_track | CC0 1.0 | ao, diff, nor, rough |
| `apron_concrete` | https://polyhaven.com/a/concrete_floor_worn_001 | CC0 1.0 | ao, diff, nor, rough |
| `grass` | https://polyhaven.com/a/leafy_grass | CC0 1.0 | ao, diff, nor, rough |
| `grass_rock` | https://polyhaven.com/a/aerial_grass_rock | CC0 1.0 | ao, diff, nor, rough |
| `forest_floor` | https://polyhaven.com/a/forrest_ground_01 | CC0 1.0 | ao, diff, nor, rough |
| `farmland` | https://polyhaven.com/a/brown_mud_dry | CC0 1.0 | ao, diff, nor, rough |
| `sand` | https://polyhaven.com/a/sand_01 | CC0 1.0 | ao, diff, nor, rough |
| `beach` | https://polyhaven.com/a/aerial_beach_01 | CC0 1.0 | ao, diff, nor, rough |
| `rock` | https://polyhaven.com/a/rock_face_03 | CC0 1.0 | ao, diff, nor, rough |
| `gravel` | https://polyhaven.com/a/rocks_ground_02 | CC0 1.0 | ao, diff, nor, rough |
| `roof_clay` | https://polyhaven.com/a/clay_roof_tiles_02 | CC0 1.0 | ao, diff, nor, rough |
| `roof_metal` | https://polyhaven.com/a/corrugated_iron | CC0 1.0 | ao, diff, nor, rough |
| `roof_grey` | https://polyhaven.com/a/grey_roof_01 | CC0 1.0 | ao, diff, nor, rough |
| `wall_plaster` | https://polyhaven.com/a/white_plaster_02 | CC0 1.0 | ao, diff, nor, rough |
| `wall_painted` | https://polyhaven.com/a/painted_plaster_wall | CC0 1.0 | ao, diff, nor, rough |
| `wall_brick` | https://polyhaven.com/a/red_brick_03 | CC0 1.0 | ao, diff, nor, rough |
| `wall_stone` | https://polyhaven.com/a/sandstone_blocks_05 | CC0 1.0 | ao, diff, nor, rough |
| `wall_concrete` | https://polyhaven.com/a/concrete_tile_facade | CC0 1.0 | ao, diff, nor, rough |
| `paving` | https://polyhaven.com/a/cobblestone_floor_04 | CC0 1.0 | ao, diff, nor, rough |
| `bark` | https://polyhaven.com/a/bark_brown_02 | CC0 1.0 | ao, diff, nor, rough |

## Higer lighthouse model

`crates/app/src/scenery/higer_lighthouse.mesh` and `assets/models/higer_lighthouse.jpg` were
generated on 2026-12-27 with the Higgsfield image and image-to-3D tools, from a reference
picture drawn after photographs of the lighthouse. No photograph or third-party model is
included. It is a visual approximation, not a survey model: proportions, colours and details
are not measured.

## Software dependencies

Rust crates are listed in `Cargo.lock`; the engine is Bevy (MIT or Apache-2.0), the UI uses
egui / bevy_egui (MIT or Apache-2.0). The default UI font shipped with Bevy/egui is under its
own open licence (see those projects). No licence audit tool (`cargo deny`) was run in the
build session, so this list is by declaration, not by automated verification.

## Not used

No map tiles, imagery, photogrammetry, 3D models, textures, sounds or code from commercial
map services or commercial flight simulators. The simulation is recreational and is not a
substitute for approved aviation training or real-world navigation information.

The pictures in `assets/menu/` are captures of this simulator (`tools/dev/fleet_shots.mjs` makes the ones of the
aircraft). The ground in them comes from the imagery credited above.
