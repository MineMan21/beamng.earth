# Facade engine — Phase 2 report (integration)

Status: built and tested **outside the game** (the server's own tiles written and read back, unit and stub tests).
**Not yet run in BeamNG.drive**; that needs your machine. The toggle is off by default.

## What was built

| Piece | Where | What |
|---|---|---|
| Server hook | `server/facades.py` (new) | Cache-only: matches a tile's buildings to the facade cache by position (centre within 1.5 m, area within 20 %; walls by end points within 0.8 m, in lat/lon, so any anchor or geotile frame), packs the tile's wall and roof textures into one atlas (power-of-two DXT1 DDS with mips, named by its content), and rewrites each building's mesh. |
| Mesh rewrite | `facades.TileFacades.apply` | A photo wall's triangles (in its plane, under its eave) take the atlas material and UVs into its rectangle; v runs from the eave down over the textured height, so the server's eave anchors the photo. The windows laid 3 cm over that wall are dropped, and so is the door model on it (`drop_doors`). Upward-facing roof triangles take the NAIP crop (an affine of the crop's corners). Re-textured triangles get their own vertices, white vertex colour, and the tile material appended to the material list. |
| Per-wall fallback and seams | same | Walls without a photo keep the procedural look. On a building with photo walls they're tinted 70 % toward the photos' mean colour, so a corner doesn't jump from a red-brick photo to white siding. |
| LODs | same + `buildings.far_tile` | The near shape's lite LOD uses the same atlas (mips). Far tiles (out to 1.6 km) get their own atlas at a quarter of the size. Skyline packs stay procedural. |
| VRAM budget | `facades.tile_budget_px` | `BNE_FACADE_VRAM_MB` (default 256) shared by the 48 near tiles that can show at once; a tile's atlas is scaled until its power-of-two sheet fits its share. |
| Streaming never blocks | `facades.ask`, `revisit.fault` / `expires` | A tile whose cells aren't processed yet is built procedurally, queues those cells (`queue/<cell>.json`), and is not kept in the revisit cache, so a later visit builds it again with the facades. A tile built from finished cells is kept until they're 30 days old (new imagery may have come). |
| Background worker | `tools/facade_engine/service.py` `worker` | Started by the server on demand (`facades.ensure_worker`, `nice 10`, one image worker); processes queued 0.0025° cells oldest first; exits after 15 minutes idle. |
| Pre-bake | `prebake` | A whole bbox ahead of time; every cell it covers wholly is marked done. |
| Packs | `pack export` / `pack import` | A bbox's finished facades + index entries + `MANIFEST.json` + `ATTRIBUTION.md` (CC BY-SA, contributors listed); no source photos. |
| Cache cap | `prune` (worker every 10 min, after a pre-bake) | `BNE_FACADE_CACHE_GB` (default 10): source photos, label maps and run folders go least recently used first; finished facades and the index are never pruned. |
| Settings | `experimental.py`, `settings.lua`, settings page | Experimental > Photo facades (`expFacades` → `BNE_FACADES=on`), plus detail (cm/px), video memory (MB) and cache (GB), passed as `BNE_FACADE_*` only while the toggle is on. |
| Material | `mod/.../facademat.lua` (new), `roads.lua` | A tile's `facadeMat` {name, texture} makes its runtime Material (colorMap = the atlas, no vertex colours) before the tile's shapes spawn: road tiles, geotiles, far tiles, far geotiles. |
| Credits | `credits.py`, `CREDITS.md`, `README.md` | "Mapillary contributors (CC BY-SA)" in the overlay wherever photo facades are within 1.5 km; the licence split noted in the README. |

Upstream files changed, all marked `facade-engine (fork)`:
- `buildings.py` (+15): the `post` hook in `build_parts`, the calls in `road_tile` / `far_tile`;
- `roads.py` (+3): the atlas and `facadeMat` written with the tile;
- `blockworker.py` (+10): the geotile copies its atlas out of its staging folder and keeps it in the revisit cache;
  doors;
- `earthd.py` (+2): doors;
- `experimental.py` (+20): the toggle and value options;
- `credits.py` (+10);
- `roads.lua` (+9);
- `settings.lua` (+7);
- `earthSettingsStore.js` (+9);
- `README.md`, `CREDITS.md`.

## Measured on Cherry Street (1 km², 16 road tiles)

`python -m facade_engine server-check --area cherry_street`: the server's own `buildings.road_tile` and `far_tile`
with facades on, the `.cdae` and DDS written as the game would load them, then read back.

| | |
|---|---|
| Buildings in the tiles | 733 (685 inside the patch) |
| Matched to the facade cache | **685 / 685**; **433 / 433 photo walls** found their mesh walls; 685 roofs |
| Texture memory, near tiles (BC1 + mips) | **21.5 MB** for the km² (16 atlases, the largest 2048 × 2048 = 4.2 Mpx; budget 8.0 Mpx a tile at 256 MB) |
| Texture memory, far tiles | 2.8 MB |
| Tile build time with facades (all 16, plans included) | 3.2 s |
| Worker, one unprocessed edge cell (120 buildings, no imagery) | 80 s, mostly the NAIP fetch for the cell |
| Facade pack of the patch | 3.3 MB (685 buildings, 3 contributors in ATTRIBUTION.md) |

A render made only from the written `.cdae` and DDS files shows the photo walls (the Hillcrest garage, the HVAC
wall) on the server's own geometry, UVs right, and NAIP roofs on every building.

Tests: `server/tests/test_facades.py` (7: the wall and roof rewrite, UV rectangles, dropped windows and doors, the
atlas, pending cells queued and not kept, off = unchanged, budget, credits), `mod/tests/test_facademat.lua` (13). The
upstream server suites (buildings, credits, experimental, protocol agreement, revisit, cdae, geotiles) and all 128
Lua modules pass.

## Not done, or needs the game

- **In-game check.** Material fields (`vertColor`, roughness), the atlas's look under the game's lighting, frame
  time, and the real VRAM taken all need a drive. A first test: pre-bake Cherry Street, toggle on, teleport there.
- **Material pooling.** Each atlas is its own runtime Material, kept for the session. The engine's per-frame cost
  grows with every Material ever made (satmat.lua's note), so a long drive through many photo-faced tiles could
  add up. `facademat` logs a warning at 300. If it shows in the frame time, the fix is pooled names as `matslots.py`
  does for the far terrain (more server work: names in the `.cdae` per session).
- **Night.** Photo walls have no lit windows (the procedural sheets' emissive maps). Glass detection is Phase 3.
- **Gables, signs, porches.** Gable triangles above the eave stay procedural. Shop sign bands and porches still
  stand in front of photo walls (doors are dropped).
- **Your neighbourhood:** still no imagery; your own captures would fix that.
