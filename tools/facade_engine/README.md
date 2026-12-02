# Facade engine (Phases 1 and 2)

Real-world facade textures for BeamNG.Earth's buildings from open street-level imagery (Mapillary), and roof textures
from the aerial photos (USDA NAIP). Standalone: no game and no running server. It plans the buildings with the
server's own code, so the textures fit the walls the game draws. The design is in
[docs/facade-engine/phase0-report.md](../../docs/facade-engine/phase0-report.md).

## Licences

- This code is MIT, like the rest of the repository.
- **The textures it makes are not.** Facades are derived from Mapillary images, © their contributors, under
  **CC BY-SA 4.0**. Generated textures are CC BY-SA 4.0 and must credit Mapillary and the contributors; each wall's
  `facade.json` lists them. Roofs come from USDA NAIP (public domain).
- Generated textures are written to the cache folder (`~/.cache/beamng-earth/facades/`) and to the `--out` folder,
  **never into this repository**.
- The segmentation model (SegFormer-B2, Cityscapes; NVIDIA, ONNX export by Xenova on Hugging Face) is downloaded at
  first use. NVIDIA's SegFormer licence allows non-commercial use only.

## Setup (Linux; on Bazzite inside a venv, no layered packages)

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r server/requirements.txt opencv-python-headless onnxruntime pytest
python3 tools/build_native.py            # the server's Rust module (Rust from rustup.rs)
echo "MAPILLARY_TOKEN='MLY|...'" > .env  # your Mapillary client token (git-ignored; quote it: it contains '|')
```

GPU: onnxruntime uses ROCm (`onnxruntime-rocm`) or CUDA providers when installed, and falls back to the CPU on its
own. The RX 7700S is gfx1102; ROCm builds may need `HSA_OVERRIDE_GFX_VERSION=11.0.0`.

## Run

```sh
cd tools
python -m facade_engine build --area cherry_street --out ../out/cherry     # test_area_cherry_street.json
python -m facade_engine build --bbox=-95.9712,36.1428,-95.9688,36.1446 --out ../out/small
python -m facade_engine serve ../out/cherry                               # http://127.0.0.1:8765/
python -m pytest facade_engine/tests -q
```

Options: `--texel-cm` (the texel size cap, default 4), `--max-dist` (m, default 60), `--workers` (default 2; each
uses ~1.3 GB), `--pano-thumb original|2048`, `--no-refine`, `--no-segment`, `--no-roofs`, `--keep-views`.

## Output

- `out/index.html` + `scene.json` + `textures/`: the three.js preview. It shows the server's building meshes with the
  photo walls and roofs swapped in, and fallback walls flagged by colour. Click a wall to see its source images.
- `out/coverage.json`, `coverage.md`: walls textured against fallback, and why.
- `out/walls.json`: per wall, the source images, scores, valid share and texel size.
- `out/alignment.json`: per image, the pose refinement's edge error (px) before and after.
- `out/skipped.jsonl`: everything skipped and why: no imagery, no usable view, occluded, low valid share, no SfM
  pose, download failure.
- The cache: `~/.cache/beamng-earth/facades/v1/`
  - `buildings/<bid[1:3]>/<bid>/facade.json`, `wall_<i>.webp`, `roof.webp`
  - `sources/` (Mapillary search results and images, NAIP)
  - `segment/` (label maps)
  - `models/`
  - `runs/<time>/report.json`

## Pipeline

| Stage | Module |
|---|---|
| Buildings: the server's planned buildings for the area's 256 m tiles; walls are the drawn ring's edges, from the lowest ground to the eave | `server_bridge.py` |
| Images: Mapillary search in 0.004° tiles, split while a tile returns the 2000 limit, with retries; SfM pose (`computed_geometry`, `computed_rotation`) and a camera height over the DEM | `mapillary.py`, `camera.py` |
| Visibility: front side, distance 5–60 m, angle ≤ 70°, in frame, unoccluded by the other footprints (2.5D); the score weighs angle, resolution, age and Mapillary's quality score | `geometry.py` |
| Segmentation: SegFormer label maps; building and wall are kept, everything else is masked | `segment.py` |
| Alignment: per image, yaw, pitch, roll and position searched so the projected wall corners and eaves meet the image's edges | `align.py` |
| Rectification: each texel's world point projected into the image (perspective, fisheye, 360°) and sampled | `rectify.py` |
| Cleanup: views laid best first with feathered edges and matched colours; small holes inpainted; walls of a building colour-matched | `compose.py` |
| Roofs: NAIP at 0.3 m from the ImageServers, cropped top-down per roof | `roofs.py` |
| Output | `report.py`, `preview.py` |

## In the game (Phase 2)

1. Install the engine's packages into the **same Python the world server runs with** (the install's `.venv`), and
   put your Mapillary client token in the repository's `.env` (above).
2. Settings > Experimental > **Photo facades**. It takes effect from the next start of BeamNG.Earth. Its options:
   - detail: the texel size cap, 4 cm by default;
   - video memory: the facades near you share it, 256 MB by default;
   - cache: the downloaded street photos, 10 GB by default.
3. Pre-bake the places you drive (recommended for Tulsa), or let the server ask for them as you go:

```sh
cd tools
python -m facade_engine prebake --area tulsa_cherry_street            # a test area
python -m facade_engine prebake --bbox=-96.00,36.13,-95.95,36.16       # any bbox (several hours a km2 on a CPU)
python -m facade_engine pack export --bbox=... --out cherry.tar.gz     # share it (CC BY-SA: ATTRIBUTION.md inside)
python -m facade_engine pack import cherry.tar.gz
python -m facade_engine server-check --area cherry_street --out ../out/check   # the server's own tiles, no game
```

How it works in the server (`server/facades.py`): a road tile's buildings are matched to the facade cache by
position, never generated inline.
- **Walls:** a matched wall's triangles take the tile's atlas (one DXT1 DDS with mips per tile, named by its
  content) and UVs into its rectangle. The windows laid over it and the door model on it are dropped.
- **Roofs:** upward-facing triangles take the NAIP crop.
- **Fallback:** every other wall keeps its procedural look, tinted toward the photos' colour on a building that has
  photo walls.
- **Far tiles:** they get their own atlas at a quarter of the size.
- **Missing areas:** places not processed yet are queued for `python -m facade_engine worker`, which the server
  starts on its own at low priority. Those tiles are rebuilt on a later visit, and cached tiles are re-checked
  after 30 days.
- **Credits:** the credits overlay shows "Mapillary contributors (CC BY-SA)" wherever photo facades are near.
