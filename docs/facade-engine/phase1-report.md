# Facade engine — Phase 1 report (standalone prototype)

Status: prototype done, waiting for review before Phase 2. Code: `tools/facade_engine/` (README there). Test patch:
Cherry Street, Tulsa (`test_area_cherry_street.json`, 1 km × 1 km centred on E 15th St).

## Results on Cherry Street

Full run, 2026-12-02 (`python -m facade_engine build --area cherry_street`; preview hosted privately for review):

| | |
|---|---|
| Buildings in the patch | 685 |
| … with a usable street-level view of at least one wall | 268 |
| … of those, at least one wall textured | **206 (77 %)** |
| … of those, most of their covered walls textured | 148 (55 %) |
| Walls (≥ 2 m) | 3,433 |
| Walls with imagery (a view passing the geometric checks) | 844 |
| **Walls textured** | **433 (51 % of the covered ones)**; 40,967 m² of 79,775 m² covered |
| Fallback reasons | no imagery in range 2,025; no usable view 564; too masked or occluded 349 + 62; too short 209 |
| Images | 2,256 posed (2,109 panoramas), 1,413 used. Textured walls come from two contributors (GEdwardJohnson's 2025 panoramas, nthp_gis) |
| Texel size of the textured walls | median 5.2 cm (38 % reach the 4 cm cap); median 6 views per wall; median valid share 0.86 |
| Alignment | refined pose kept for 455 of 1,413 images; edge error 13.5 → 9.9 px median on those |
| Camera height fixes | −0.43 … +0.46 m over 10 sequences |
| Walls drawn taller than they are (sky in their top band) | 83 |
| Texture memory, BC1 with mips | walls 14.8 Mpx ≈ **9.9 MB**; roofs 3.3 Mpx ≈ 2.2 MB; about 12 MB for the km² |
| Time (4 CPU cores, no GPU) | 83 min for the images (segmentation; cached after), 2 min downloads, under 1 min for the rest |

What it looks like: where the 2025 panoramas pass close (15th St, the Hillcrest Medical Center campus, the cross
street), the buildings are recognisably themselves: the hospital's parking garage with its floor openings and signs,
the green-sided building behind its wooden fence, brick and siding houses with their real windows. The weak cases:
- walls seen only from 40–60 m at a steep angle (soft, low contrast);
- ghosting where two views disagree by a metre (pose error);
- blocky mask edges;
- tall walls where the photos cover only a band, so the rest is smooth fill.

Fallback walls are flagged in the preview (orange: no imagery; red: no usable view; magenta: too masked or occluded).
The patch's imagery covers only 15th St, one cross street and the hospital, so most of the km² stays procedural. That
matches the "unmatched walls clearly flagged" part of the acceptance test.

## What the pipeline does

| Stage | How |
|---|---|
| Buildings | The server's own planning (`buildings.road_tile_items` → `drawn_ring`, `base_z`, eave) for every 256 m road tile of the area, and each building's real mesh (`buildings.build`). Walls are the drawn ring's edges, from the lowest ground along the wall to the eave. |
| Images | Mapillary search in 0.004° tiles. A tile that returns the 2000 limit is split, because bbox searches can't be paged. 5xx answers are retried. Poses come from `computed_geometry` plus `computed_rotation` (OpenSfM, world → camera); on all 824 images in the patch, the heading this rotation gives matched `computed_compass_angle` to 0.00°. The camera height is the DEM plus 2.3 m (panoramas) or 1.8 m. |
| Visibility | Front side, 5–60 m, ≤ 70° off the wall's normal, in frame, and unoccluded by the other footprints (2.5D: per column of the wall, the height below which a footprint hides it). The score weighs viewing angle, the resolution reached at the wall, age (e^(−years/8)) and Mapillary's `quality_score`. Up to 6 views per wall, never two from the same spot of one sequence. |
| Segmentation | SegFormer-B2 (Cityscapes) through onnxruntime, in 1024×512 tiles (whole panoramas at once ran out of memory). Panoramas are segmented within 40° of the horizon, wrapped at the ±180° seam. Building and wall pixels are kept; everything else in front of a wall is masked. |
| Alignment | Per image, heading and horizontal position (±2.5°, ±2 m) searched so the walls' projected vertical corners meet the image's edges (Canny, distance transform). A refined pose is kept only if the edge error drops ≥ 12 % and more of the projected walls land on "building" pixels. |
| Camera height | Per sequence: the median offset between where each wall's building labels meet the ground (measured on the wall rendered 2 m deeper than its base) and the modelled base. A height error moves every wall by the same metres. |
| Rectification | Each texel's world point projected straight into the image (perspective, fisheye, 360°) and sampled. A 360° panorama is the virtual view aimed at the wall, in one resampling. Pre-blurred where the source is denser than the texels. |
| Cleanup | The views laid best first with feathered masks, each colour-matched to the composite where they overlap. Small holes are inpainted (Telea); larger ones are filled pull-push with the wall's own colours and stay transparent in the alpha. A building's walls are colour-matched, then gently lifted (shaded photos). A wall with < 55 % valid texels falls back. |
| Roofs | NAIP from USDA's ImageServer at 0.3 m/px for the whole area, cropped top-down per roof in the same frame. |
| Output | Per-building `facade.json` + `wall_<i>.webp` + `roof.webp` in the cache; `coverage.json`/`.md`, `walls.json`, `alignment.json`, `skipped.jsonl`; the three.js preview. |

## What I learned (and changed) on the way

1. **The first patch had no imagery.** I moved to Cherry Street, as you chose. My first Cherry Street box was also
   400 m too far south: the imagery follows only 15th St and one cross street. The patch is now centred on 15th St.
2. **A free six-parameter pose search did harm.** Pitch, roll and height moved by up to 3° and 1.5 m to fit lawn edges,
   kerbs and trees, and the walls of the views it kept started a median 32 % of their height too low. SfM's pitch and
   roll are better than our edge fit, so only heading and horizontal position are refined now, with the building-label
   check as a guard.
3. **The camera-height corrections are small** (about ±0.4 m per sequence). The band of non-facade at the bottom of many
   walls is mostly foundation shrubs and lawn edges, which segmentation masks correctly.
4. **Segmentation memory:** a 3072-px panorama strip at once took several GB per worker (SegFormer's attention grows
   with the square of the tokens). Tiles keep each worker at about 1.3 GB.
5. **NAIP is 0.3 m/px**, not the ~0.6–1 m/px I assumed in Phase 0, so roofs are sharper than expected. Summer canopy
   still covers many roofs.

## Known limits (for Phase 2/3)

- **Trees** are the main reason covered walls fall back: Cherry Street's side streets are lined with mature trees.
  More viewpoints (your own captures, winter imagery) help more than any algorithm.
- **Heights are predicted**, and the texture is mapped to the server's wall. `walls.json` records `sky_top` (sky in a
  wall's top band means the wall is drawn taller than it is). Feeding measured eaves back into `plan()` is a separate
  feature.
- **Mask edges are blocky** at about 8 source pixels, because labels come from a 1/4-resolution output. A finer pass
  near mask edges, or Mask2Former, is Phase 3 material.
- **Gable ends** above the eave stay procedural (the texture covers base to eave).
- **Speed:** CPU only here (4 cores): segmentation is about 9 s per panorama per worker. Segmentation is cached per
  image, so re-runs are fast. On your RX 7700S, `onnxruntime-rocm` (or the MIGraphX provider) should take this to under
  a second.
- **Licence:** NVIDIA's SegFormer weights are non-commercial. Fine for personal use; for an upstream PR the model
  should be swapped for a permissively licensed one, or stay an optional download.
