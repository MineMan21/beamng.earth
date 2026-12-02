# Facade engine — Phase 0 report

Status: exploration only, no feature code yet. Fork: `MineMan21/beamng.earth`, branch `facade-engine`, based on
upstream `main` at `b33769b` (2026-11-29). Line numbers below refer to that commit.

## TL;DR

- **Blocker for the test patch.** The 1 km² patch around 7428 S 86th East Ave has **no street-level imagery at all**.
  Mapillary has 0 images inside the box. The nearest is 789 m from the address. Everything within 3 km is 13
  perspective sequences from 2015–2019, mostly along arterials. KartaView also has 0. Phase 1's acceptance test can't
  pass there. See [§7](#7-imagery-coverage-of-the-test-patch) for the options. The strongest alternative in Tulsa is
  **Cherry Street (15th St)**: 869 images in 1 km², 794 of them 360° panoramas from 2025.
- **The server already does most of the plumbing we need.** Buildings are built in Python (`server/buildings.py`) as
  one `.cdae` per 256 m road tile. Per-tile runtime Materials with generated DDS textures are an established pattern
  (`satmat.lua`, pooled names). The aerial-photo reader already crops roofs in the tile's own frame (`RoofPhoto`). The
  Experimental settings page maps a toggle to a `BNE_*` variable in one line.
- **Recommended hook:** a post-process pass over each building's finished mesh in `buildings.build_parts()`. It
  re-materials and re-UVs the triangles of walls (and roofs) that have a cached facade, into a per-tile atlas. It
  **only reads a disk cache and never generates anything inline**. A separate worker process (on-demand) or a CLI
  (pre-bake) fills that cache. Fallback is per wall by construction: walls without a texture keep their procedural
  triangles.
- **Things in the brief that clash with the code** (details in [§8](#8-where-the-brief-conflicts-with-the-codebase)):
  - The 2 cm/px default is finer than the source photos can deliver.
  - Roofs in Tulsa come from NAIP at ~0.6–1 m/px.
  - Predicted building heights won't match the photos everywhere.
  - Phase 1 should reuse the server's own planning code. That needs the Rust module built, which `install.py` already
    does.

---

## 1. Where building geometry is generated, and in what form

All in `server/buildings.py` (7,796 lines). Its docstring and `docs/ARCHITECTURE.md` "Buildings" (line 1624) describe
the design.

**Data in.** Overture `buildings/building` and `building_part` GeoParquet, read per map cell through DuckDB
(`server/overture.py`, `server/mapdata.py`). Each building has an Overture GERS `id`. Rows are deduplicated by id and
sorted, and a building spanning cells is taken once, by id (`tile_buildings`, line 5043). Optional extras fill gaps:
OSM construction years (`osmyears.py`) and colours (`osmcolours.py`), plus measured roofs in some countries
(`lod2roofs`, `threedbag`, `nycmassing`, `bdtopo`). None of those extras cover Tulsa.

**Per-tile pipeline** (road tile = `roads.TILE` = 256 m square of the anchor's ENU frame):

| Step | Function | Output |
|---|---|---|
| Gather | `road_tile_items()` (line 6475) | starts the roof-photo fetch (`RoofPhotoFuture`), reads the cells, calls `tile_buildings` |
| Plan | `tile_buildings()` (5043) → `plan()` (995) | `[(Spec, gmin, gmax)]`: one `Spec` per building or part, ring **relative to the tile origin (x0, y0)** |
| Mesh | `build_parts()` (2868) → `build([item])` (3158) per building | meshes of ≤ 60k verts (`MAX_MESH_VERTS`), each with a lite LOD mesh |
| Write | `road_tile()` (6940) → `roads.py:13209` → `buildings.write()` (5714) → `cdae.write` | `bld_<a>_<tx>_<ty>[_k].cdae` (drawn), `bldcol_*.cdae` (lean collision) |

- `Spec` (line 814) is a `__slots__` record: `ring`, `floors`, `floor_h`, `height`, `roof`, `roof_mat`, `facade`,
  `band`, `shop`, `door`, `front`, `street`, `seed`, `holes`, `min_h` and others. **It has no building id.** `seed`
  is a hash of the footprint's position (`_hash01`), so it's stable across anchors. The Overture id is dropped after
  `tile_buildings` uses it for deduplication.
- **The ring is not the raw footprint.** `clean_ring` (the Rust `clean_ring_core`) drops near-collinear vertices
  (`SIMPLIFY_M` = 0.35 m) until at most `MAX_VERTS` = 64 remain, and `drawn_ring(spec)` (1997) can adjust it further. Facade texturing has to use the drawn ring, not
  Overture's.
- **Wall quads** come from `_walls()` (1697), which calls the Rust kernel
  `earthfast.building_walls_np(ring, z0, z_eave, ...)` (`native/earthfast`). It returns quads as flat arrays (`P`: 12
  floats per quad, `UV`: 8, `mid`: material slot). For each edge of the ring, the wall is cut **floor by floor and bay
  by bay**:
  - window-sheet bands are 12 m of wall per 1024 px (`TILE_PX_M`);
  - houses get plain siding/stucco quads (`SIDING_UV_M` = 3 m repeat) with separate window quads laid **3 cm proud**
    of the wall (`WIN_OUT_M`);
  - there's a plinth from `z0` = lowest ground − 3 m skirt (`SKIRT_M`) up to the floors;
  - floors stand on the footprint's **highest** ground (`base_z`, 1922), and the eave is `base_z + min_h + height`.
- **Extras on walls:** cornices (`_cornice`), shop sign bands 18 cm out (`_signs`), front-door Forest items 9 cm out
  (`doors()`, `DOOR_OUT_M`), porches, stoops, chimneys and roof clutter.
- **Roofs** come from `_roof()` (2685): flat, gabled, hipped, half-hipped, pyramidal, skillion, mansard, gambrel and
  round. Mapped `roof:shape` / `roof:direction` are honoured (`ridge_frame`). Roof UVs are world-scaled
  (`ROOF_UV_M` = 6 m).
- **The mesh container** is `Mesh` (1572), with flat lists plus numpy blocks. `Mesh.arrays()` returns
  `(P, UV, T, M, C)`: positions, UVs, triangles, a **per-triangle material index into the global `MATERIALS` tuple**,
  and per-vertex RGBA colours (the building's tint). `build()` returns `(P, UV, T, M, MATERIALS, C)`. Optionally
  `shells.close` caps each building into a closed solid (`BNE_WATERTIGHT`).
- **Identity in the mesh:** none. Once `build_parts` concatenates buildings (`_concat`), you can't tell which
  triangle belongs to which building or wall. But `build_parts` builds **one building at a time** (`build([item])`),
  so that's the natural place to intercept.
- **Other building paths that this design leaves alone in v1:** far building tiles (`far_tile`, render-only lite
  mesh, 256 m squares out to 1.6 km), far packs (`bp_*`, past 1 km, drawn as "sky" walls by default) and the skyline
  (`skyline_tile`).
- Road tiles are built in two places. Both go through `road_tile()` → `build_parts()`, so one hook covers both:
  - in-process: `earthd.py:3425`;
  - in the block worker process for road geotiles: `blockworker.py:1815`.

## 2. How materials and textures are assigned

- **The material format is BeamNG's PBR `Material` JSON (version 1.5)** in
  `mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/buildings.materials.json` (36 materials). Example:
  `bne_bld_facade` has `Stages[0]`:
  - `baseColorMap` pointing at the stock `t_highrise_plaster_b.color.png`;
  - `normalMap`, `roughnessMap`, `ambientOcclusionMap` and `metallicMap`;
  - a night `emissiveMap` (`bne_facade_night_e.dds`);
  - `vertColor: true`.

  Stock BeamNG textures are used throughout. Our own textures live under `art/shapes/beamngEarth/`.
- **The shape-to-material link is by name.** A `.cdae` primitive carries a material *name* (`mapTo`), and the engine
  resolves it against the loaded Material objects. `cdae.py` writes one primitive per material, with 16-bit indices
  (`VERTS_MAX` = 65535).
- **Tinting:** buildings share a handful of materials and get their colour from **vertex colours** (`_Looks`, `JITTER`
  ± 6 %). Roofs can take their colour from the aerial photo (`photo_tint`, `ROOF_TEX_MEAN`) where a *regional* photo
  source exists (see §4).
- **Runtime materials with server-written textures already exist**, which is what we need for photo atlases:
  - `satmat.lua` (far terrain tiles) does `createObject('Material')`, `setField('mapTo', ...)`,
    `colorMap = <session .dds>`, `canSave = false` and `registerObject`, and the mod creates it before the tile's
    TSStatic spawns;
  - **names are pooled** (`server/matslots.py`, `bngEarthFar_<session>_<n>`), because *"the engine's per-frame cost
    grows with every Material ever created, deleted ones included"* (satmat.lua header, 2026-10-16);
  - live retexture (`requestRetex`, `retexNext`) swaps a material's `colorMap` time-sliced via a governor unit;
  - `townsigns.lua` and `dirsigns.lua` do the same for sign faces.
- **Texture output:** `imagery.write_dds(path, rgb)` / `encode_dds`: BC1 (DXT1) with a full linear-light, sharpened
  mip chain, encoded by the Rust kernels (`earthfast.dds_levels`). That's reusable for facade atlases as-is.

## 3. Streaming, caching and invalidation

- **Process model:**
  - `earthd.py` (13k lines) is the asyncio server that the mod talks to over localhost TCP;
  - heavy builds run in a `ProcessPoolExecutor` (`blockworker.py`) to escape the GIL;
  - outputs are atomic files in the session folder (`<user>/temp/beamngEarth/<session>/`, written via `staging`)
    plus a JSON manifest per road tile. The mod's `roads.lua` spawns TSStatics from that manifest (`bld`, `bld2..4`,
    `bldcol`).
- **Download cache:** `<cache>/` (default `~/.cache/beamng-earth`), managed by `server/cache.py`. It has a size cap
  (20 GB default, `--cache-cap`, settable from the page), LRU eviction per directory, a `VERSION` file, and
  producer versions in paths (`colormatch/v1/`) so old outputs age out.
- **Revisit cache** (`server/revisit.py`): built road tiles, plans and far tiles are kept on disk by place (pack
  files, 2 GB, `BNE_REVISIT_MB`), keyed by:
  - `code_key()`: a hash of the server source files and native module, so *any code change starts afresh*;
  - `switches_key()`: every `BNE_*` variable set.

  A build is only kept if it was **complete**: anything that failed or wasn't there yet calls `revisit.fault()`, and
  answers that can expire call `revisit.expires(until)`. `RoofPhotoFuture.colours()` (buildings.py:427) is the
  model to follow: it waits up to 8 s for the photo, and if the photo isn't there it faults so a later visit rebuilds
  with it.
- **Live refresh patterns** exist for the ground (`roads_refresh` → `terrain_refresh`, earthd.py:10747) and far tiles
  (`retexture` / `_send_retex`). Road tiles have none yet. Once built and shown they stay until dropped, and a
  rebuild happens on the next visit.
- **Where a post-process stage can hook in:** there are three candidates, and **(b) is recommended**.
  - (a) After `road_tile()` returns, rewriting the written `.cdae`. Rejected: building and wall identity is lost by
    then.
  - (b) **Inside `build_parts()`, right after `one = build([item], lite)`** (buildings.py:2887): one building's
    mesh, its `Spec` (ring, heights, ground) and the tile origin are all at hand, for both the full and the lite
    LOD. This costs a ~3-line change in an upstream file.
  - (c) A separate overlay shape `bldfac_<a>_<tx>_<ty>.cdae` of textured quads floated ~5 cm off the walls. Fully
    decoupled, but it has to clear the 3 cm laid-over windows, so doors, signs and porches poke through the photo,
    and it adds overdraw. Keep it as a fallback if (b) turns out too invasive.

## 4. Aerial imagery: fetching, storage, and roof crops

- `server/imagery.py` renders a texture for any ENU box: each texel → lat/lon (the same mapping as the geometry) →
  Web-Mercator pixel → bilinear. It works through a **chain of sources** (`DEFAULT_CHAIN`): `md6in`, the regional
  sources (`imagery_regional.py`: state and national orthophotos), `bcortho`, then `naipusda`, `naip`, `usgs`, and
  Sentinel-2 (EOX / own CDN). Raw tiles are cached under `<cache>/imagery/<source>/<z>/<x>/<y>.*`, and finished,
  corrected tiles under `fin<ver>-<settings>/`.
- **NAIP:** USDA's and USGS's ArcGIS ImageServers (`exportImage`), fetched lazily per z15 parent at 1024 px, **capped
  at z17**. At Tulsa's 36° N that's **~0.97 m/px**. NAIP is flown at 0.6 m (some states 0.3 m), and the server can
  be asked for any bbox and size.
- **There's no Oklahoma regional source**, so Tulsa uses NAIP.
- **Roof crops in the same frame: yes, already done.** `roof_photo()` / `RoofPhoto` (buildings.py:371–550) renders the
  tile's box (plus 8 m of margin, 512 px ≈ 0.53 m/px) **in the anchor ENU frame the rings are in**. The Rust kernel
  `roof_photo_colours` reads each roof's average colour (inset 1 m, shadow-rejected). Cropping a roof texture instead
  of a colour is the same frame and the same reader, so it's a small step.
- **Caveat 1:** `_photo_sources()` only considers `md6in` and the *regional* sources. **NAIP is excluded**, so in
  Tulsa today the roof-photo step returns nothing and roofs stay procedural. The facade engine would add NAIP for
  roof crops (behind our toggle).
- **Caveat 2:** at ~0.6–1 m/px a typical 15 × 10 m house roof is about 15–25 px across. That's enough for colour and
  big shapes, blurry up close. Leaf-on NAIP (summer) also puts tree canopy over many suburban roofs. The cleanup
  needs a "vegetation over roof" mask, falling back to the procedural roof plus photo tint.

## 5. Data credits and settings

**Credits**
- `server/credits.py` builds a per-connection `credits` message: imagery and DEM sources from the tiles near the
  player, plus `FEATURES` (map datasets, roof sources and so on, `"roof:3dbag": "3DBAG (tudelft3d, 3DGI)"` and
  similar), with long wordings in `LONG`.
- The mod's `credits.lua` draws them in a corner, and there's a credits UI app
  (`ui/modules/apps/BeamNGEarthCredits`).
- `CREDITS.md` is the human-readable list. **Mapillary is already listed, but as a reference only**: "kept local, not
  redistributed" (line 187, and table line 148: "planned (reference)"). Generated textures change that, so the entry
  must be rewritten.

**Settings**
- The mod's settings live in `<user>/settings/beamngEarth.json` (`settings.lua` SCHEMA, the Vue page
  `ui/ui-vue/mods/beamngEarth/earthSettingsStore.js`).
- **Experimental toggles** are one row in `server/experimental.py` `FEATURES` (`("expPhotoSurface", {"BNE_PHOTO_SURFACE":
  "1"}, None)`), plus the schema line and the page entry. `start.py` and the launcher put the variables into the
  server's environment at start. An "off" switch adds nothing, so the cache keys don't change.
- Non-boolean options (quality, budgets) have no generic path. The cache cap travels over the protocol (`cache`
  message).

## 6. Proposed integration design

### 6.1 Module layout (rebase-friendly)

```
tools/facade_engine/            # Phase 1: standalone pipeline + CLI (python -m facade_engine ...)
  test_area.json                #   geocoded once (this phase)
  facade_engine/                #   package: sources/, geometry/, rectify/, cleanup/, roofs/, preview/, cli.py
  tests/
server/facades.py               # Phase 2: the only server-side module the hook imports (cache reader + atlas + apply)
mod/.../beamngEarth/facademat.lua   # Phase 2: per-tile atlas Materials (pooled names, as satmat.lua)
docs/facade-engine/             # reports, design notes
```

Generated textures and packs are **never in the repo**. They go in the cache directory and in packs exported outside
the tree.

### 6.2 Hook and data flow

```
                 pre-bake CLI ─┐
                               ├─► facade cache (<cache>/facades/v1/...) ◄── on-demand worker process
road tile build ─► build_parts ─► build([item]) ─► facades.apply(item, mesh)   (reads cache only; never blocks)
                                                     │  walls with a texture: material -> tile atlas, UV -> atlas rect
                                                     │  laid-over windows/doors on those walls dropped
                                                     │  roofs with a crop: UV = top-down projection into the roof atlas
                                                     ▼
                                     tile JSON gains {"facadeMat": {name, texture}} ─► mod facademat.lua creates the
                                     Material (pooled name) before roads.lua spawns bld*
```

- **Identity:**
  - add one slot to `Spec` (`bid`: Overture id + a short hash of the drawn ring), set where `tile_buildings` makes
    the Spec;
  - each building's triangles map to wall *i* geometrically: a vertical triangle whose plane matches ring edge *i*
    within a few cm;
  - so the facade texture is stored **per building per drawn-ring edge**, in metres: u from edge start, v from
    `base_z`. No anchor frame is involved, so a texture works from any anchor.
- **Per-wall fallback:** only walls with a texture change, and all other triangles keep the procedural look. At a
  seam (textured wall next to a procedural one) the procedural wall keeps its vertex tint. The engine also writes
  that building's mean facade colour as the procedural tint, so neighbours match. Later: a short alpha feather at
  wall edges.
- **Never blocks:**
  - `apply()` does a dict lookup plus a small file read per building with a facade, and the atlas pack and BC1
    encode run per tile (fast kernels). Atlases are cached by (tile, member facade versions).
  - With the toggle on and facades still pending for a tile's buildings, the build calls `revisit.fault()`, exactly
    as `RoofPhotoFuture` does, so the tile isn't stored in the revisit cache and the next visit picks the facades up.
  - Phase 2 can add a live `bld_refresh`, modelled on `roads_refresh`, for tiles still on screen.
- **Background worker:** a separate process (CPU/GPU-heavy, own venv deps), fed a queue of building keys from tiles
  the server built. It's low priority and rate-limited against Mapillary. Results go to the cache.
- **LODs:**
  - the near shape's lite LOD (`with_lod`, `BLD_LOD_PX`) uses the same atlas, and mips do the rest;
  - far tiles and packs stay procedural in v1;
  - a half-resolution atlas for far tiles can come in Phase 2 if it looks worth it.
- **Collision:** unaffected. `bldcol` is a separate lean mesh.

### 6.3 Cache layout

```
<cache>/facades/v1/
  VERSION
  sources/mapillary/<image_id>/{meta.json, 2048.jpg, original.jpg?}   # raw downloads (CC BY-SA, never shipped as-is)
  buildings/<bid[:2]>/<bid>/
      facade.json        # walls: edge endpoints (lat/lon), length/height in m, texel density, per-wall score,
                         # source image ids + creators + capture dates, alignment error before/after, imagery version
      wall_<i>.webp      # rectified + cleaned texture (RGB) and its validity mask (alpha or wall_<i>_mask.png)
      roof.webp          # roof crop in the roof's top-down frame
  atlases/<tile key>.dds # per-tile atlases (rebuildable; LRU-evicted)
  runs/<timestamp>/report.json   # what was skipped and why (no imagery, occluded, bad pose ...)
```

- *Imagery version* is a hash of the engine version plus the sorted ids of the candidate images. New Mapillary
  uploads near a building, or an engine change, mean a rebuild.
- Registered with `cache.py`'s LRU, under its own cap.
- A **facade pack** (pre-bake) is a tarball of `buildings/` for a bbox, plus `ATTRIBUTION.txt` (Mapillary and the
  contributor usernames, CC BY-SA 4.0). It's imported by unpacking into the cache.

### 6.4 Toggle, options and credits

- **Toggle:** `("expFacades", {"BNE_FACADES": "on"}, None)` in `experimental.py`, plus a `settings.lua` line and an
  `earthSettingsStore.js` entry. Off by default. When off, nothing changes, including the cache keys.
- **Quality, cache cap and VRAM budget** are read by `server/facades.py` from the same settings file
  (`experimental.read_settings`), so the upstream settings plumbing doesn't change. A page section is added in
  Phase 2.
- **Credits:** add `"fac:mapillary": "Mapillary contributors (CC BY-SA 4.0)"` to `credits.FEATURES`, reported when a
  near tile has photo facades. Rewrite the Mapillary line in `CREDITS.md`. Add a README section on the license split:
  code MIT, generated textures CC BY-SA 4.0.

### 6.5 Changes to upstream files (all marked `# facade-engine`)

| File | Change |
|---|---|
| `server/buildings.py` | `Spec` gains a `bid` slot; it's set in `tile_buildings`; 3 lines in `build_parts` call `facades.apply` when `facades.ON` |
| `server/roads.py` | tile JSON gets `facadeMat` when the mesh used an atlas (~4 lines) |
| `server/experimental.py` | one `FEATURES` row |
| `server/credits.py` | one `FEATURES` entry, one line in `feature_ids` |
| `mod/.../roads.lua` | before spawning `bld*`: `facademat.ensure(t.facadeMat)` (~3 lines) |
| `mod/.../settings.lua`, `earthSettingsStore.js` | one setting each |
| `CREDITS.md`, `README.md`, `.gitignore` | credits, license split, `.env` (done) |

## 7. Imagery coverage of the test patch

Measured 2026-12-02 with the Mapillary Graph API v4 (your token) and KartaView API 2.0 (no key):

| Area | Mapillary images | 360° | Sequences | Years |
|---|---:|---:|---:|---|
| **Test patch** (1 km², centre 36.05571, −95.88162) | **0** | 0 | 0 | – |
| ~5.4 × 6.7 km around it | 2,129 (16 within 1 km of the centre, nearest 789 m) | 0 | 13 | 2015–2019 |
| Downtown Tulsa (1 km²) | 1,218 | 90 | 14 | 2018, 2020, 2026 |
| Cherry Street / 15th St (1 km²) | 869 | 794 | 8 | mostly 2025 |
| Brookside / Peoria Ave (1 km²) | 35 | 35 | 1 | 2025 |
| KartaView, test patch | 0 | | | |
| KartaView, downtown Tulsa | 1 | | | |

(Mapillary also returned intermittent HTTP 500s on some boxes, so the fetcher needs retries and small tiles.)

Options:
1. **Use Cherry Street as the Phase 1 test patch** (recommended). Its 2025 360° panoramas exercise the hardest path
   (spherical → perspective) and give several views per wall. Keep your patch as the "no imagery → everything falls
   back cleanly" test.
2. **Capture your own imagery** of the patch and upload it to Mapillary. A phone works, a 360° camera is better.
   About a 15-minute walk or drive covers 1 km² of suburban streets. Mapillary's processing (SfM-refined poses) takes
   hours to days. That also makes your uploads CC BY-SA, which fits the license model.
3. Both: develop on Cherry Street now, re-run on your patch once your captures are processed.

## 8. Where the brief conflicts with the codebase

1. **Texel density.** Mapillary's largest thumbnail is 2048 px. At 2048 px across a ~70° field of view, a wall 10 m
   away gets ~0.7 cm/px, 20 m ~1.4 cm/px, and 40 m ~2.7 cm/px. A 360° panorama at 2048 px wide gets ~3 cm/px at 10 m.
   Originals are larger but not always available. Storing everything at 2 cm/px mostly stores upsampled pixels, and
   VRAM grows with the square of the density. **Proposal:** store each wall at the density its best source supports,
   capped by the quality option (default **4 cm/px**, configurable down to 2).
2. **Roofs in Tulsa are NAIP at ~0.6–1 m/px** (§4), often under summer tree canopy, so photo roofs will be soft. The
   option is in place, but expect "right colour and layout", not detail.
3. **Building heights are predicted.** Overture rarely has heights, so `plan()` guesses storeys from class and area.
   The texture is mapped onto the server's wall (base to eave). Where the guess is wrong, the photo's eave line lands
   on the wrong height (a band of roof on the wall, or the wall cut off). Phase 1 will rectify onto the server's own
   wall geometry, then detect the real eave in the photo and log the mismatch. Feeding measured eave heights back into
   `plan()` would be a separate, later feature.
4. **"Load footprints the same way the mod does."** The shapes that get textured are the server's *drawn rings* and
   *planned heights*, not raw Overture. So the Phase 1 tool should import the server's own modules (`mapdata`, `dem`,
   `buildings.plan`) rather than re-implement them. Those need the Rust module `native/earthfast`, which `install.py`
   / `tools/build_native.py` builds (Rust is available in this cloud session too). Phase 1 can still run without the
   game and without earthd running.
5. **Per-tile atlases and material count.** Runtime Materials accumulate cost in the engine, so atlases have to reuse
   pooled Material names (as `matslots.py` does). "Atlases per tile" works, but each tile's atlas is one Material
   slot from a fixed pool.
6. **A Mapillary credit already exists**, but it says "not redistributed". That has to change.

## 9. Phase 1 dependencies to approve

| Need | Proposal | Size |
|---|---|---|
| Geometry, imaging | `numpy`, `Pillow` (already server deps), `opencv-python-headless` (warping, edges, features, inpainting) | ~60 MB |
| Segmentation | **onnxruntime** (CPU) + a SegFormer ONNX trained on Mapillary Vistas or Cityscapes | ~20 MB runtime + **~15–110 MB model** (B0…B2) |
| GPU (optional, later) | PyTorch ROCm wheels on Bazzite (in the venv; the RX 7700S is gfx1102, which may need `HSA_OVERRIDE_GFX_VERSION=11.0.0`), with clean CPU fallback | **~3–4 GB** |
| Preview | three.js loaded from a CDN in the generated HTML (nothing installed) | – |
| Server modules | build `native/earthfast` (`tools/build_native.py`) + `duckdb` from `server/requirements.txt` | ~100 MB build |

**Recommendation:** start with onnxruntime on CPU. A few hundred walls segment in minutes on CPU. Add ROCm PyTorch
only if speed becomes the bottleneck.

## 10. Questions for review

1. Test patch: switch Phase 1 to **Cherry Street** (option 1 or 3 in §7)?
2. Texel density: OK with **4 cm/px default**, 2 cm/px optional?
3. Hook (b) in `build_parts` plus the per-tile atlas Material, rather than the overlay shape (c)?
4. Dependencies in §9: OK to install `opencv-python-headless` and `onnxruntime`, and to download a SegFormer ONNX
   model (~15–110 MB; I'd start with the smallest that segments cars, people, vegetation, poles and sky well)?
5. Phase 1 builds `native/earthfast` and imports the server's planning code (§8.4). OK?
6. Branch: I'm working on `facade-engine` in your fork, as the brief asks.
