# Facade engine — Phase 3 (quality, after the first drives)

Your feedback after driving Cherry Street: "places just look weird, the pictures aren't great". The causes, and what
was changed (all in `tools/facade_engine/`, the server's `facades.py` and the mod's `facademat.lua`):

## Round 1: fewer, better walls

| Problem | Cause | Fix |
|---|---|---|
| Skewed, smeared walls (Hillcrest's slanted green band) | Walls textured from views 54–70° off and 50–70 m away; at that angle a footprint a metre off the real facade turns into skew | **Quality gate** (`pipeline._gate`): best view ≤ 55°, resolving ≤ 8 cm/px, views not plainly contradicting each other (agreement ≥ 0.05 when 3+ pairs compare), not drawn far taller than the real building; views over 60° no longer fill textures |
| Facade content slid sideways between photos | The real facade stands in front of or behind the mapped footprint | **Plane sweep** (`depth.py`): each wall's views rectified on planes ±2.5 m along its normal; the depth where they agree best is used when it's a clear interior peak (112 walls on Cherry Street) |
| Sky over walls; facades squashed into the bottom half | The server predicts heights (Overture rarely has them); some buildings were drawn twice as tall | **Measured heights**: the base and roof line in the segmented photos give a flat-roofed building's real wall height (camera-height errors cancel); `facade.json` `eave_delta_m` makes the server build it at that height (51 buildings corrected, median −1.5 m) |

## Round 2: cleaner textures, night and glass

| Problem | Fix |
|---|---|
| Blocky patches at mask edges (labels at ¼ resolution) | Masks snapped to the photo's own edges with a guided filter (`compose.refine_mask`) |
| Blur: one photo laid over a whole long wall | Each region of a wall now comes from the photo that sees it in the most detail (texel density from the rectification maps); regions are large (40 texels) with soft 2.5-texel seams. A first, texel-by-texel blend doubled misaligned details ("Mon Amie" written twice) and was replaced |
| Smooth grey filler in holes | Holes narrower than 1.5 repeats are filled by copying the facade's own repeat (window bays, floors), found by autocorrelation; then inpainting, then pull-push |
| Shadows and lighting baked into the photos | Large-scale light (over 1.5 m) divided out of the luminance, 40 % of the way (`compose.delight`): tree shadows and sunlit vs shaded ends even out, windows and paint stay |
| Smears that passed the gate | Two more rules: under 65 % of the wall actually seen → procedural; low fine detail (`compose.detail`) and under 80 % seen → procedural ("blurry") |
| Photo walls dark at night; flat glass | **Windows** detected on each finished texture (`windows.py`: dark, rectangular, window-sized, not on the plinth). The server packs two extra half-size atlases in the same layout: a night glow (45 % of windows lit, each its own warm tint) and a roughness map (glass 0.12, wall 0.85). The mod sets them on the facade's Material and registers it with `nightlights.lua` |

## Needs your eyes in the game

- **Night windows and glass** use the Material fields `emissiveMap`, `emissiveFactor` and `roughnessMap` (and
  `baseColorMap`) on the runtime Material. The mod's JSON materials use these names, but runtime Materials made by
  Lua had only been verified with `colorMap`. If the night windows don't light, or the walls look wrong by day, set
  `BNE_FACADE_NIGHT=off` to go back, and tell me.
- Window detection is conservative: it finds dark windows, misses ones bright with reflections, and sometimes
  counts a dark door.

## Still open

- Seams where two photos meet inside a feature (lettering) can still show a slight step.
- Buildings made of several structures in one footprint get one height (Hillcrest's garage and hospital).
- Normal maps (relief) from the photos aren't generated.
