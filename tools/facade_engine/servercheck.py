"""The world server's own output with photo facades, checked without the game (python -m facade_engine server-check).

For each 256 m road tile of an area: buildings.road_tile with BNE_FACADES=on (the hook in build_parts, facades.py) and
buildings.write, as roads.write_tile does, plus the far tile (buildings.far_tile, its coarser atlas): the .cdae shapes
and DDS atlases the game would load, written to <out>/tiles/. Then they are read back (cdae.read, Pillow's DDS reader):
texture memory (the atlases' DDS bytes, near and far, against facades.tile_budget_px) and a three.js preview made from
those files alone (the photo triangles with their atlas UVs as written; the rest flat in their materials' rough colours
times their vertex colours).
"""
import json
import logging
import math
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np

from .config import PKG, default_cache_dir

log = logging.getLogger("facade.servercheck")


def _objects(shape):
    n, size, data = shape["objects"]
    return [struct.unpack_from("<6i", data, k * size) for k in range(n)]   # (name, numMeshes, startMesh, node, ...)


def _read_shape(path):
    import cdae
    sh = cdae.read(path)
    mats = [m["name"] for m in sh["materials"]]
    out = []
    for _name, nmesh, start, *_ in _objects(sh):
        if nmesh <= 0:
            continue
        m = sh["meshes"][start]             # (detail 0: the full mesh)
        if m.get("type") != 0:
            continue
        a = cdae.mesh_arrays(m)
        n, sz, cdata = m["colors"]
        col = np.frombuffer(cdata, np.uint8).reshape(n, 4) if n else np.full((len(a["verts"]), 4), 255, np.uint8)
        for start_i, count, mat in a["primitives"]:
            idx = a["indices"][start_i:start_i + count]
            out.append((mats[mat & 0x0FFFFFFF], a["verts"], a["tverts"], col, idx))
    return out


def check(area, out_dir, cache_dir=None):
    os.environ["BNE_FACADES"] = "on"
    os.environ.setdefault("BNE_FACADE_WORKER", "off")
    from .server_bridge import Area
    import buildings as B
    import facades
    import roads
    facades.ON = True
    facades.WORKER_ON = os.environ["BNE_FACADE_WORKER"] != "off"
    out = Path(out_dir)
    tiles_dir = out / "tiles"
    if tiles_dir.exists():
        shutil.rmtree(tiles_dir)
    tiles_dir.mkdir(parents=True)
    A = Area(area, cache_dir or default_cache_dir())
    stats = {"tiles": 0, "tiles_with_facades": 0, "buildings": 0, "matched": 0, "photo_walls": 0, "photo_roofs": 0,
             "pending_cells": 0, "near_atlas_bytes": 0, "far_atlas_bytes": 0, "near_atlas_px": 0, "far_atlas_px": 0,
             "atlas_sizes": [], "build_s": 0.0}
    shapes = []
    for tx, ty in A.tiles():
        t0 = time.time()
        items, _custom = B.road_tile_items(A.frame, tx, ty, A.md, A.ground, cache_dir=None)
        bld, _ = B.road_tile(A.frame, tx, ty, A.md, A.ground, items=items, custom=[])
        stats["build_s"] += time.time() - t0
        stats["tiles"] += 1
        stats["buildings"] += len(items)
        if bld is None:
            continue
        x0, y0, _, _ = roads.tile_bbox(tx, ty)
        fac = bld[3] if len(bld) > 3 else None
        for k, mesh in enumerate(bld[0]):
            p = tiles_dir / (f"bld_0_{tx}_{ty}.cdae" if k == 0 else f"bld_0_{tx}_{ty}_{k + 1}.cdae")
            B.write(str(p), mesh)
            shapes.append((p, (x0, y0)))
        if fac is not None:
            dds = fac.write(str(tiles_dir))
            stats["tiles_with_facades"] += 1
            stats["matched"] += fac.stats["matched"]
            stats["photo_walls"] += fac.stats["walls"]
            stats["photo_roofs"] += fac.stats["roofs"]
            stats["pending_cells"] += fac.stats["pending_cells"]
            stats["near_atlas_bytes"] += os.path.getsize(dds)
            stats["near_atlas_px"] += int(fac.atlas.shape[0] * fac.atlas.shape[1])
            stats["atlas_sizes"].append(list(fac.atlas.shape[1::-1]))
        # (the far tile of the same square: its own, coarser atlas)
        try:
            res = B.far_tile(A.frame, tx, ty, A.md, A.ground, str(tiles_dir), "/vfs", 0)
            fj = json.loads((tiles_dir / f"bldfar_0_{tx}_{ty}.json").read_text())
            if fj.get("facadeMat"):
                f = tiles_dir / (fj["facadeMat"]["name"] + ".dds")
                stats["far_atlas_bytes"] += f.stat().st_size
                from PIL import Image
                with Image.open(f) as im:
                    stats["far_atlas_px"] += im.width * im.height
        except Exception as e:
            log.warning("far tile %s_%s: %s: %s", tx, ty, type(e).__name__, e)
        log.info("tile %s_%s: %d buildings, facades %s", tx, ty, len(items), fac.stats if fac is not None else None)
    stats["near_atlas_mb"] = round(stats["near_atlas_bytes"] / 1e6, 1)
    stats["far_atlas_mb"] = round(stats["far_atlas_bytes"] / 1e6, 1)
    stats["budget"] = {"vram_mb": facades.VRAM_MB, "near_tiles_sharing_it": facades.NEAR_TILES,
                       "tile_budget_mpx": round(facades.tile_budget_px() / 1e6, 2),
                       "largest_tile_mpx": round(max((w * h for w, h in stats["atlas_sizes"]), default=0) / 1e6, 2)}
    stats["build_s"] = round(stats["build_s"], 1)
    _preview(shapes, tiles_dir, out, A, stats)
    (out / "server_check.json").write_text(json.dumps(stats, indent=1))
    return stats


def _preview(shapes, tiles_dir, out, A, stats):
    """A three.js preview of the written files (preview_template.html: the photo triangles as its textured soups)."""
    from PIL import Image
    from .preview import ALBEDO, _albedo, _libs
    tex = out / "textures"
    if tex.exists():
        shutil.rmtree(tex)
    tex.mkdir()
    atlases, soups = [], []
    proc_p, proc_c = [], []
    z_ref = None
    for path, (x0, y0) in shapes:
        for name, V, TV, COL, idx in _read_shape(str(path)):
            P = V[idx].astype(np.float64) + [x0, y0, 0.0]
            if z_ref is None:
                z_ref = float(np.median(P[:, 2]))
            P[:, 2] -= z_ref
            if name.startswith("bne_fac_"):
                if name not in atlases:
                    with Image.open(tiles_dir / f"{name}.dds") as im:
                        im.convert("RGB").save(tex / f"{name}.webp", quality=88)
                    atlases.append(name)
                soups.append({"ai": atlases.index(name), "r": [0, 0, 1, 1], "p": np.round(P, 3).ravel().tolist(),
                              "uv": np.round(TV[idx].astype(np.float64), 5).ravel().tolist()})
            else:
                c = COL[idx][:, :3].astype(np.float64) / 255.0 * np.asarray(_albedo(name))
                proc_p.append(P)
                proc_c.append(c)
    _libs(out)
    scene = {"area": f"{A.area.get('name')} (server output)", "walls": [], "flags": [], "roofs": soups,
             "atlases": [f"{n}.webp" for n in atlases], "ground": None, "credits": ["see the facade cache's facade.json"],
             "proc": {"p": np.round(np.concatenate(proc_p), 3).ravel().tolist() if proc_p else [],
                      "c": np.round(np.concatenate(proc_c), 3).ravel().tolist() if proc_c else []},
             "coverage": {"buildings": stats["buildings"], "buildings_with_imagery": stats["matched"],
                          "walls_textured": stats["photo_walls"], "texture_mb_bc1_with_mips": stats["near_atlas_mb"]}}
    (out / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    (out / "index.html").write_text((PKG / "preview_template.html").read_text())
