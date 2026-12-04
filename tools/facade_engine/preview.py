"""The HTML / three.js preview: the server's own building meshes (buildings.build, as the game draws them) with the
photo textures swapped in, so the result can be judged outside the game.

What Phase 2's apply step will do in the server is done here on the preview's copy: a textured wall's triangles (the
wall's plane, within WALL_TOL_M: its floors, bays and the windows laid 3 cm over it) are dropped and one quad with the
wall's texture takes their place; roof triangles (facing up) take UVs into the building's NAIP crop. Everything else
keeps its procedural look, drawn flat in an approximation of its material's colour times the building's vertex tint
(the game's textures are not shipped here). Walls that fall back are flagged by a coloured overlay (toggle).

Serve the folder (browsers do not load WebGL textures from file://): python -m facade_engine serve <out>
"""
import json
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import PKG

THREE_VER = "0.170.0"
LIBS = {"three.module.js": f"https://cdn.jsdelivr.net/npm/three@{THREE_VER}/build/three.module.js",
        "OrbitControls.js": f"https://cdn.jsdelivr.net/npm/three@{THREE_VER}/examples/jsm/controls/OrbitControls.js"}
WALL_TOL_M = 0.2
ALBEDO = {   # rough linear colours of the game's materials (before the vertex tint)
    "roof_flat": (0.43, 0.43, 0.43), "roof_slate": (0.36, 0.36, 0.39), "roof_shingle": (0.58, 0.58, 0.57),
    "roof_metal": (0.64, 0.64, 0.64), "roof_tiles": (0.62, 0.46, 0.36), "roof_wood": (0.6, 0.5, 0.4),
    "siding": (0.86, 0.86, 0.84), "stucco": (0.86, 0.83, 0.77), "facade": (0.82, 0.8, 0.75), "shop": (0.5, 0.52, 0.55),
    "office": (0.45, 0.52, 0.58), "lobby": (0.45, 0.5, 0.55), "panel": (0.8, 0.8, 0.8), "metalwall": (0.62, 0.63, 0.64),
    "brick": (0.56, 0.32, 0.26), "stone": (0.7, 0.66, 0.6), "marble": (0.9, 0.9, 0.88), "cinder": (0.7, 0.7, 0.68),
    "concrete": (0.7, 0.7, 0.68), "glasshouse": (0.8, 0.84, 0.84),
}
FLAG = {"no_imagery_in_range": (1.0, 0.55, 0.0), "no_usable_view": (1.0, 0.25, 0.25),
        "low_valid_share": (0.85, 0.2, 0.85), "no_usable_pixels": (0.85, 0.2, 0.85), "too_short": None,
        # (the quality gate's: seen, but not well enough to show; pipeline._gate)
        "too_oblique": (1.0, 0.25, 0.25), "too_far": (1.0, 0.25, 0.25), "views_disagree": (1.0, 0.25, 0.25),
        "drawn_taller": (1.0, 0.25, 0.25), "blurry": (0.85, 0.2, 0.85)}


def _albedo(name):
    for k, v in ALBEDO.items():
        if k in name:
            return v
    return (0.75, 0.75, 0.73)


def _libs(out):
    d = out / "lib"
    d.mkdir(exist_ok=True)
    cache = PKG / ".cache_lib"
    cache.mkdir(exist_ok=True)
    for name, url in LIBS.items():
        c = cache / f"{THREE_VER}_{name}"
        if not c.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "beamng-earth-facade-engine/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                c.write_bytes(r.read())
        shutil.copyfile(c, d / name)


def _on_wall(P, tri, w, b_origin):
    """Triangles (T (n, 3) indices into P) lying in wall w's plane, within its extent."""
    Q = P[tri]                                  # (n, 3, 3)
    d = (w.b - w.a) / w.length
    rel = Q[..., :2] - w.a
    off = rel @ w.normal                        # distance out of the wall's plane
    s = rel @ d
    nrm = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
    ln = np.linalg.norm(nrm, axis=1) + 1e-12
    nz = np.abs(nrm[:, 2]) / ln
    facing = (nrm[:, :2] @ w.normal) / ln
    return (np.all(np.abs(off) < WALL_TOL_M, 1) & np.all((s > -0.05) & (s < w.length + 0.05), 1)
            & np.all(Q[..., 2] <= w.z1 + 0.05, 1) & (nz < 0.1) & (facing > 0.9))


def write(run):
    out = run.out
    _libs(out)
    tex_dir = out / "textures"
    if tex_dir.exists():
        shutil.rmtree(tex_dir)
    tex_dir.mkdir()
    cx = cy = 0.0
    z_ref = float(np.median([b.base_z for b in run.blds])) if run.blds else 0.0
    proc_P, proc_C, flags, walls, roofs_out = [], [], [], [], []
    n_tex = 0
    for bi, b in enumerate(run.blds):
        if b.mesh is None:
            continue
        P, UV, T, M, mats, C = b.mesh
        P = np.asarray(P, np.float64) + [b.origin[0], b.origin[1], 0.0]
        T = np.asarray(T, np.int64)
        M = np.asarray(M, np.int64)
        col = np.asarray(C, np.float64)[:, :3] / 255.0
        drop = np.zeros(len(T), bool)
        for w in b.walls:
            r = run.results.get((bi, w.index))
            if r and r.get("file"):
                drop |= _on_wall(P, T, w, b.origin)
                name = f"{b.bid}_w{w.index}.webp"
                shutil.copyfile(r["file"], tex_dir / name)
                walls.append({"t": name, "a": [w.a[0] - cx, w.a[1] - cy], "b": [w.b[0] - cx, w.b[1] - cy],
                              "z0": w.z0 - z_ref, "z1": w.z1 - z_ref, "n": [float(w.normal[0]), float(w.normal[1])],
                              "info": {"bid": b.bid, "wall": w.index, "valid": r["valid_share"],
                                       "src": [s["image"] for s in r["sources"]][:3],
                                       "by": sorted({s["creator"] for s in r["sources"] if s.get("creator")})}})
                n_tex += 1
            elif w.length >= run.cfg.min_wall_len_m:
                reason = (r or {}).get("fallback") or next(
                    (s["reason"] for s in run.skips if s["what"] == "wall" and s["key"] == f"{b.bid}/{w.key}"),
                    "no_imagery_in_range")
                if FLAG.get(reason):
                    flags.append({"a": [w.a[0] - cx, w.a[1] - cy], "b": [w.b[0] - cx, w.b[1] - cy],
                                  "z0": w.z0 - z_ref, "z1": w.z1 - z_ref, "n": [float(w.normal[0]), float(w.normal[1])],
                                  "c": FLAG[reason], "r": reason})
        # roofs: upward-facing triangles above the walls' bottom take the NAIP crop
        nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        up = (nrm[:, 2] / (np.linalg.norm(nrm, axis=1) + 1e-12) > 0.25) & (P[T].mean(1)[:, 2] > b.base_z + 0.3) & ~drop
        rf = getattr(run, "roof_files", {}).get(bi)
        if rf is not None and up.any():
            path, (x0, y1, t) = rf
            im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            Hh, Ww = im.shape[:2]
            name = f"{b.bid}_roof.webp"
            shutil.copyfile(path, tex_dir / name)
            tri = T[up]
            Q = P[tri].reshape(-1, 3)
            uv = np.c_[(Q[:, 0] - x0) / (Ww * t), (y1 - Q[:, 1]) / (Hh * t)]
            roofs_out.append({"t": name, "p": np.round(np.c_[Q[:, 0] - cx, Q[:, 1] - cy, Q[:, 2] - z_ref], 3)
                              .ravel().tolist(), "uv": np.round(uv, 4).ravel().tolist()})
            drop |= up
        keep = T[~drop]
        if len(keep):
            alb = np.array([_albedo(mats[m]) for m in M[~drop]])
            Q = P[keep].reshape(-1, 3)
            cc = (col[keep] * alb[:, None, :]).reshape(-1, 3)
            proc_P.append(np.c_[Q[:, 0] - cx, Q[:, 1] - cy, Q[:, 2] - z_ref])
            proc_C.append(cc)
    ground = _ground(run, out, z_ref)
    atlases = pack_atlases(tex_dir, walls + roofs_out)
    scene = {"area": run.area.get("name"), "coverage": run.coverage, "walls": walls, "flags": flags, "atlases": atlases,
             "roofs": roofs_out, "ground": ground,
             "proc": {"p": np.round(np.concatenate(proc_P), 3).ravel().tolist() if proc_P else [],
                      "c": np.round(np.concatenate(proc_C), 3).ravel().tolist() if proc_C else []},
             "credits": sorted({s.get("creator") for r in run.results.values() for s in r.get("sources", [])
                                if s.get("creator")})}
    (out / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    (out / "index.html").write_text((PKG / "preview_template.html").read_text())
    return n_tex


def _ground(run, out, z_ref, cell=10.0, px=2048):
    """The ground under the area: a DEM grid every cell m, textured with the area's NAIP photo (if any)."""
    x0, y0, x1, y1 = run.A.box_xy()
    xs = np.arange(x0, x1 + cell, cell)
    ys = np.arange(y0, y1 + cell, cell)
    X, Y = np.meshgrid(xs, ys)
    Z = np.asarray(run.A.ground_xy(X.ravel(), Y.ravel())).reshape(X.shape) - z_ref
    g = {"nx": len(xs), "ny": len(ys), "x0": float(x0), "y0": float(y0), "cell": cell,
         "z": np.round(Z, 2).ravel().tolist(), "t": None}
    o = getattr(run, "ortho", None)
    if o is not None:
        t = max(x1 - x0, y1 - y0) / px
        W, H = int((x1 - x0) / t), int((y1 - y0) / t)
        gx = x0 + (np.arange(W) + 0.5) * t
        gy = y1 - (np.arange(H) + 0.5) * t
        GX, GY = np.meshgrid(gx, gy)
        la, lo = run.A.to_ll(GX.ravel(), GY.ravel())
        mx, my = o.sample(np.asarray(la).reshape(H, W), np.asarray(lo).reshape(H, W))
        rgb = cv2.remap(o.rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(out / "textures" / "ground.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        g.update(t="ground.jpg", x1=float(x1), y1=float(y1))
    return g


ATLAS_PX = 4096
ATLAS_PAD = 2
ATLAS_MAX_ITEM = 1024


def pack_atlases(tex_dir, items):
    """The items' textures (item["t"] in tex_dir) packed into ATLAS_PX sheets (shelf packing, tallest first, each
    texture's edge extended by ATLAS_PAD against mip bleeding, none past ATLAS_MAX_ITEM a side): each item gets
    "ai" (its sheet's index) and "r" (u0, v0, u1, v1, v from the top); the single files are removed. Returns the
    sheets' file names. (The preview's version of Phase 2's per-tile atlases.)"""
    imgs = {}
    for it in items:
        im = cv2.imread(str(tex_dir / it["t"]), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        k = min(1.0, ATLAS_MAX_ITEM / max(h, w))
        if k < 1:
            im = cv2.resize(im, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        imgs[it["t"]] = im
    order = sorted(set(imgs), key=lambda t: -imgs[t].shape[0])
    sheets, place = [], {}
    x = y = row_h = 0
    cur = None
    for t in order:
        im = imgs[t]
        h, w = im.shape[0] + 2 * ATLAS_PAD, im.shape[1] + 2 * ATLAS_PAD
        if cur is None or x + w > ATLAS_PX:
            x, y, row_h = 0, y + row_h, 0
        if cur is None or y + h > ATLAS_PX:
            cur = np.zeros((ATLAS_PX, ATLAS_PX, 3), np.uint8)
            sheets.append(cur)
            x = y = row_h = 0
        cur[y:y + h, x:x + w] = cv2.copyMakeBorder(im, ATLAS_PAD, ATLAS_PAD, ATLAS_PAD, ATLAS_PAD, cv2.BORDER_REPLICATE)
        place[t] = (len(sheets) - 1, ((x + ATLAS_PAD) / ATLAS_PX, (y + ATLAS_PAD) / ATLAS_PX,
                                      (x + ATLAS_PAD + im.shape[1]) / ATLAS_PX, (y + ATLAS_PAD + im.shape[0]) / ATLAS_PX))
        x += w
        row_h = max(row_h, h)
    names = []
    for i, sh in enumerate(sheets):
        used = sh.any(2).any(1).nonzero()[0]
        sh = sh[: int(used.max()) + 1 if len(used) else 1]      # (the last sheet cut to its used rows)
        name = f"atlas_{i}.webp"
        cv2.imwrite(str(tex_dir / name), sh, [cv2.IMWRITE_WEBP_QUALITY, 88])
        names.append({"t": name, "h": sh.shape[0] / ATLAS_PX})
    for it in items:
        a, r = place[it["t"]]
        hs = names[a]["h"]
        it["ai"], it["r"] = a, [round(r[0], 6), round(r[1] / hs, 6), round(r[2], 6), round(r[3] / hs, 6)]
        (tex_dir / it["t"]).unlink(missing_ok=True)
        del it["t"]
    return [n["t"] for n in names]
