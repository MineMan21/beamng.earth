"""Facade engine in the world server (fork addition, docs/facade-engine/; the generator is tools/facade_engine).

Off unless BNE_FACADES=on (Settings > Experimental > Photo facades: experimental.FEATURES). Then each road tile's
buildings take the real facades and roofs the facade engine made from Mapillary's street-level photos (CC BY-SA 4.0)
and NAIP, where it made them, and keep the procedural look everywhere else, wall by wall.

Never blocks and never generates: a tile reads only what is in the facade cache (<cache>/facades/v1/):
  index/<i>_<j>.json    per 0.0025 degree cell (cell_of): the buildings the engine processed there (centre, area, folder)
                        and done_at once the whole cell was processed
  buildings/<..>/<bid>/ facade.json (walls by their end points in lat / lon, the textured height under the eave;
                        the roof crop's corners), wall_<i>.webp, roof.webp
A building is matched by its drawn ring's centre (within MATCH_M) and area, a wall by its end points (within
WALL_MATCH_M): no ids, so the same facade fits from any anchor's frame and in the geotiles'. A tile whose cells are not
all done asks for them (queue/<cell>.json, read by `python -m facade_engine worker`, which earthd starts on its own:
ensure_worker) and is not kept in the revisit cache (revisit.fault), so a later visit builds it again with them; a
built tile is kept until its cells' results are RECHECK_DAYS old (revisit.expires), when new imagery may have come.

The textures of a tile go into one atlas (a power-of-two DXT1 DDS with mips, imagery.encode_dds) named by its content
(FAC_PREFIX + hash: the same atlas is one file and one Material wherever it shows), scaled to the VRAM budget's share
of a tile (tile_budget_px). apply() rewrites a building's mesh: the triangles of a textured wall (in its plane, under
its eave) take the atlas material and UVs into the wall's rectangle (v from the eave down, the textured height), the
windows laid over it are dropped; roof triangles facing up take the roof crop's; the other walls of a building with
photo walls are tinted toward the photos' colour (the seam at the corner). The far tiles use a coarser atlas
(FAR_SCALE). The mod makes the atlas's Material (facademat.lua) from the tile's "facadeMat" before its shapes.
"""
import glob
import hashlib
import io
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np

log = logging.getLogger("earthd.facades")

ON = os.environ.get("BNE_FACADES", "").strip().lower() in ("1", "on", "true", "yes")
VRAM_MB = float(os.environ.get("BNE_FACADE_VRAM_MB", "256"))    # the facades' texture budget near the player
NEAR_TILES = 48             # the near road tiles showing at once that share it (roads.DROP_M ~960 m round the car)
ATLAS_MAX = 4096
ATLAS_PAD = 8               # px each texture's edge is extended (mips: BC1 blocks, the coarser levels' bleeding)
ITEM_MAX = 2048             # a texture's side at most in an atlas
FAR_SCALE = 0.25            # the far tiles' atlas: this share of the near one's size
WORKER_ON = os.environ.get("BNE_FACADE_WORKER", "on").strip().lower() not in ("0", "off", "false", "no")
ENGINE = 1
CELL_DEG = 0.0025
MATCH_M = 1.5
AREA_TOL = 0.2
WALL_MATCH_M = 0.8
WALL_TOL_M = 0.2            # a triangle within this of a wall's plane is the wall's (its windows are 3 cm out)
WINDOW_OUT_M = 0.015        # ... and one standing out more than this is a window laid over it: dropped
DOOR_TOL_M = 0.4            # a door model this close to a photo wall is its (drop_doors)
RECHECK_DAYS = 30.0
EAVE_FLOOR_M = 2.5          # a building's height after the photos' eave correction, at least (facade.json eave_delta_m)
FAC_PREFIX = "bne_fac_"
SEAM_TINT = 0.7             # how far the other walls of a building with photo walls are tinted toward the photos
CREDIT_ID = "fac:mapillary"
NIGHT_ON = os.environ.get("BNE_FACADE_NIGHT", "on").strip().lower() not in ("0", "off", "false", "no")
NIGHT_LIT_SHARE = 0.45      # the share of a photo wall's windows lit at night
NIGHT_TINTS = ((1.0, 0.82, 0.58), (1.0, 0.9, 0.72), (0.95, 0.95, 1.0), (1.0, 0.76, 0.5))
GLASS_ROUGH = 0.12          # roughness of the windows' glass (smooth: it reflects the sky) ...
WALL_ROUGH = 0.85           # ... and of the rest of a photo wall
# rough linear colours of the wall materials' textures (the seam tint's base; vertex colours multiply them)
WALL_ALBEDO = {"siding": 0.86, "stucco": 0.84, "facade": 0.8, "brick": 0.42, "panel": 0.8, "metalwall": 0.63,
               "stone": 0.66, "shop": 0.52, "office": 0.5, "cinder": 0.7}

_lock = threading.Lock()
_index_mem = {}             # path -> (mtime, data)
_asked = set()              # cells this process queued
_worker = [None]


def root(cache_dir):
    return os.path.join(os.fspath(cache_dir), "facades", f"v{ENGINE}")


def cell_of(lat, lon):
    return int(math.floor(lat / CELL_DEG)), int(math.floor(lon / CELL_DEG))


def cell_bbox(c):
    i, j = c
    return (j * CELL_DEG, i * CELL_DEG, (j + 1) * CELL_DEG, (i + 1) * CELL_DEG)     # (minlon, minlat, maxlon, maxlat)


def _index(cache_dir, c):
    """The cell's index ({} when none), re-read when its file changed."""
    p = os.path.join(root(cache_dir), "index", f"{c[0]}_{c[1]}.json")
    try:
        m = os.stat(p).st_mtime
    except OSError:
        return {}
    with _lock:
        got = _index_mem.get(p)
        if got is not None and got[0] == m:
            return got[1]
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    with _lock:
        _index_mem[p] = (m, data)
    return data


def _done(idx):
    d = idx.get("done_at")
    return d if isinstance(d, (int, float)) and idx.get("engine") == ENGINE else None


def ask(cache_dir, cells):
    """Queue cells for the worker (once per process; a file per cell)."""
    q = os.path.join(root(cache_dir), "queue")
    new = [c for c in cells if c not in _asked]
    if not new:
        return
    os.makedirs(q, exist_ok=True)
    for c in new:
        _asked.add(c)
        p = os.path.join(q, f"{c[0]}_{c[1]}.json")
        if not os.path.exists(p):
            tmp = p + f".{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump({"cell": list(c), "bbox": cell_bbox(c), "asked_at": time.time()}, f)
            os.replace(tmp, p)
    ensure_worker(cache_dir)


def ensure_worker(cache_dir):
    """Start the facade worker (tools/facade_engine, its own process at low priority) unless one runs (its pid file)."""
    if not WORKER_ON:
        return
    pidf = os.path.join(root(cache_dir), "worker.pid")
    try:
        with open(pidf) as f:
            pid = int(f.read().strip() or 0)
        if pid > 0:
            os.kill(pid, 0)
            return                      # (running)
    except (OSError, ValueError):
        pass
    with _lock:
        if _worker[0] is not None and _worker[0].poll() is None:
            return
        tools = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
        if not os.path.isdir(os.path.join(tools, "facade_engine")):
            log.warning("facades: tools/facade_engine missing: no worker")
            return
        logf = open(os.path.join(root(cache_dir), "worker.log"), "ab")
        try:
            _worker[0] = subprocess.Popen([sys.executable, "-m", "facade_engine", "worker",
                                           "--cache-dir", os.fspath(cache_dir)], cwd=tools, stdout=logf,
                                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            log.info("facades: worker started (pid %d)", _worker[0].pid)
        except OSError as e:
            log.warning("facades: worker not started: %s", e)


def tile_budget_px(far=False):
    """The texels a tile's atlas may hold: its share of VRAM_MB (BC1 with mips: 2/3 byte a texel)."""
    px = VRAM_MB * 1e6 / (0.5 * 4 / 3) / NEAR_TILES
    return px * (FAR_SCALE ** 2 if far else 1.0)


def _load_rgb(path, scale=1.0):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        if scale < 0.999:
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
        return np.asarray(im)


def _pack(sizes, width):
    """Shelf packing, tallest first: {key: (x, y)} and the height used; sizes {key: (w, h)} include the padding."""
    order = sorted(sizes, key=lambda k: (-sizes[k][1], -sizes[k][0]))
    x = y = row = 0
    at = {}
    for k in order:
        w, h = sizes[k]
        if w > width:
            return None, None
        if x + w > width:
            x, y, row = 0, y + row, 0
        at[k] = (x, y)
        x += w
        row = max(row, h)
    return at, y + row


def _components(m):
    """(count, labels) of a boolean mask's 4-connected blobs (the server has no OpenCV)."""
    lab = np.zeros(m.shape, np.int32)
    n = 0
    H, W = m.shape
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(int(y0), int(x0))]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return n, lab


def _pow2(n):
    return 1 << max(2, int(math.ceil(math.log2(max(n, 4)))))


class TileFacades:
    """The facades of one tile's buildings: the atlas, its material, and apply() for build_parts."""

    def __init__(self, frame, x0, y0, items, cache_dir, far=False):
        self.frame, self.x0, self.y0, self.far = frame, float(x0), float(y0), far
        self.cache_dir = cache_dir
        self.walls = {}             # id(spec) -> [(wall end a, end b, normal, length, texture height, key)]
        self.roof = {}              # id(spec) -> (affine (2, 3): tile xy -> pixel, key)
        self.rects = {}             # texture key -> (u0, v0, u1, v1) in the atlas (v from the top)
        self.mean = {}              # id(spec) -> the photo walls' mean colour (0..1)
        self.atlas = None
        self.name = None
        self.pending = []
        self.photo_walls = []       # [(a, b)] tile frame: the photo walls (drop_doors)
        self.win_px = {}            # texture key -> its window mask (the night and glass atlases)
        self.night = None           # (h, w, 3) uint8: the windows' night glow, half the atlas's size
        self.rough = None           # ... and the roughness (glass smooth)
        self.stats = {"buildings": len(items), "matched": 0, "walls": 0, "roofs": 0, "pending_cells": 0}
        if not ON or not items or cache_dir is None:
            return
        try:
            self._prepare(items)
        except Exception as e:          # (the procedural look rather than no tile)
            log.warning("facades: tile at %.0f, %.0f: %s: %s", x0, y0, type(e).__name__, e)
            self.rects = {}

    # --- matching ----------------------------------------------------------------------------------------------------
    def _ll(self, xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        la, lo, _ = self.frame.enu_to_geodetic(xy[:, 0] + self.x0, xy[:, 1] + self.y0, np.zeros(len(xy)))
        return np.asarray(la, np.float64), np.asarray(lo, np.float64)

    def _xy(self, lat, lon):
        x, y, _ = self.frame.geodetic_to_enu(np.asarray(lat, np.float64), np.asarray(lon, np.float64),
                                             np.zeros(np.size(lat)))
        return np.c_[np.asarray(x, np.float64).ravel() - self.x0, np.asarray(y, np.float64).ravel() - self.y0]

    def _prepare(self, items):
        import buildings as B
        import revisit
        rings, cells = [], set()
        for spec, _g0, _g1 in items:
            try:
                r = np.asarray(B.drawn_ring(spec), np.float64)[:, :2]
            except Exception:
                r = None
            rings.append(r)
        cents = [r.mean(0) for r in rings if r is not None]
        if not cents:
            return
        la, lo = self._ll(np.array(cents))
        k = 0
        recs_of = []
        until = None
        for r in rings:
            if r is None:
                recs_of.append(None)
                continue
            c = cell_of(float(la[k]), float(lo[k]))
            k += 1
            idx = _index(self.cache_dir, c)
            d = _done(idx)
            if d is None:
                cells.add(c)
            else:
                exp = d + RECHECK_DAYS * 86400
                until = exp if until is None else min(until, exp)
            recs_of.append((c, idx))
        if cells:
            self.pending = sorted(cells)
            self.stats["pending_cells"] = len(cells)
            revisit.fault()             # (not kept: built again once the worker did these cells)
            try:
                ask(self.cache_dir, self.pending)
            except OSError as e:
                log.debug("facades: queue: %s", e)
        elif until is not None:
            revisit.expires(until)
        items_px = {}
        k = 0
        for (spec, _g0, _g1), r, rc in zip(items, rings, recs_of):
            if r is None or rc is None:
                continue
            cla, clo = float(la[k]), float(lo[k])
            k += 1
            rec = self._match(spec, r, cla, clo, rc[0])
            if rec is None:
                continue
            self._take(spec, r, rec, items_px)
        if not items_px:
            return
        self._atlas(items_px)

    def _match(self, spec, ring, lat, lon, c):
        area = abs(float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))) / 2
        best, bd = None, MATCH_M
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                idx = _index(self.cache_dir, (c[0] + di, c[1] + dj))
                for e in idx.get("buildings", ()):
                    dy = (e["c"][0] - lat) * 110950.0
                    dx = (e["c"][1] - lon) * 111320.0 * math.cos(math.radians(lat))
                    d = math.hypot(dx, dy)
                    if d < bd and abs(e.get("area", area) - area) <= AREA_TOL * max(area, 1.0):
                        best, bd = e, d
        if best is None:
            return None
        p = os.path.join(root(self.cache_dir), best["dir"], "facade.json")
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            return None
        rec["_dir"] = os.path.dirname(p)
        return rec

    def _take(self, spec, ring, rec, items_px):
        sid = id(spec)
        d = rec.get("eave_delta_m")
        if d and spec.roof == "flat" and (spec.min_h or 0.0) <= 0.5 and spec.height:
            # (the photos' roof line: the building drawn at its real height, before it is built; its floors follow)
            h = max(EAVE_FLOOR_M, float(spec.height) + float(d))
            spec.height = h
            if spec.floor_h:
                spec.floors = max(1, int(round(h / float(spec.floor_h))))
            self.stats["heights"] = self.stats.get("heights", 0) + 1
        ws = []
        n = len(ring)
        for w in rec.get("walls", ()):
            if not w.get("texture"):
                continue
            ab = self._xy([w["a_ll"][0], w["b_ll"][0]], [w["a_ll"][1], w["b_ll"][1]])
            for i in range(n):
                a, b = ring[i], ring[(i + 1) % n]
                if np.hypot(*(a - ab[0])) < WALL_MATCH_M and np.hypot(*(b - ab[1])) < WALL_MATCH_M:
                    L = float(np.hypot(*(b - a)))
                    if L < 0.5:
                        continue
                    d = (b - a) / L
                    key = f"{rec['bid']}/w{w['index']}"
                    ws.append((a, b, np.array([d[1], -d[0]]), L, float(w["z1"] - w["z0"]), key))
                    self.photo_walls.append((a, b))
                    items_px[key] = os.path.join(rec["_dir"], w["texture"])
                    if w.get("win_mask") and os.path.exists(os.path.join(rec["_dir"], w["win_mask"])):
                        self.win_px[key] = os.path.join(rec["_dir"], w["win_mask"])
                    break
        roof = rec.get("roof")
        if roof and roof.get("corners_ll") and os.path.exists(os.path.join(rec["_dir"], roof["texture"])):
            tl, tr, bl = (np.asarray(v, np.float64) for v in roof["corners_ll"])
            P = self._xy([tl[0], tr[0], bl[0]], [tl[1], tr[1], bl[1]])
            W, H = roof["size_px"]
            # (tile xy -> roof pixel: the affine of the crop's corners, its edges a texel's outer sides)
            A = np.array([[P[1, 0] - P[0, 0], P[2, 0] - P[0, 0]], [P[1, 1] - P[0, 1], P[2, 1] - P[0, 1]]])
            try:
                Ainv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                Ainv = None
            if Ainv is not None:
                key = f"{rec['bid']}/roof"
                self.roof[sid] = (Ainv, P[0], key)
                items_px[key] = os.path.join(rec["_dir"], roof["texture"])
                self.stats["roofs"] += 1
        if ws:
            self.walls[sid] = ws
            self.stats["walls"] += len(ws)
            m = [w.get("mean_rgb") for w in rec.get("walls", ()) if w.get("texture") and w.get("mean_rgb")]
            if m:
                self.mean[sid] = np.mean(np.asarray(m, np.float64), 0)
        if ws or sid in self.roof:
            self.stats["matched"] += 1

    # --- atlas -------------------------------------------------------------------------------------------------------
    def _atlas(self, items_px):
        from PIL import Image
        dims = {}
        for k, p in items_px.items():
            try:
                with Image.open(p) as im:
                    dims[k] = (im.width, im.height)
            except OSError:
                continue
        total = sum(w * h for w, h in dims.values())
        if not total:
            return
        budget = tile_budget_px(self.far)
        if NIGHT_ON and self.win_px:        # (the night and roughness atlases: a quarter of its texels each)
            budget /= 1.5
        s = min(1.0, math.sqrt(budget / total))
        while True:
            sizes = {k: (max(1, int(min(w * s, ITEM_MAX))) + 2 * ATLAS_PAD, max(1, int(min(h * s, ITEM_MAX))) + 2 * ATLAS_PAD)
                     for k, (w, h) in dims.items()}
            width = min(ATLAS_MAX, _pow2(math.sqrt(sum(a * b for a, b in sizes.values())) * 1.1))
            at, used = _pack(sizes, width)
            # (the budget holds for the sheet as stored: its power-of-two sides, padding and gaps included)
            if at is not None and used <= ATLAS_MAX and (width * _pow2(used) <= budget or s < 0.05):
                break
            s *= 0.9
        H = _pow2(used)
        atlas = np.zeros((H, width, 3), np.uint8)
        for k, (x, y) in at.items():
            w, h = sizes[k][0] - 2 * ATLAS_PAD, sizes[k][1] - 2 * ATLAS_PAD
            rgb = _load_rgb(items_px[k], min(1.0, w / dims[k][0], h / dims[k][1]))
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.LANCZOS)) if rgb.shape[:2] != (h, w) else rgb
            atlas[y:y + h + 2 * ATLAS_PAD, x:x + w + 2 * ATLAS_PAD] = np.pad(rgb, ((ATLAS_PAD,) * 2, (ATLAS_PAD,) * 2,
                                                                                  (0, 0)), mode="edge")
            self.rects[k] = ((x + ATLAS_PAD) / width, (y + ATLAS_PAD) / H, (x + ATLAS_PAD + w) / width,
                             (y + ATLAS_PAD + h) / H)
        self.atlas = atlas
        if NIGHT_ON and self.win_px:
            self._night_rough(at, sizes, width, H)
        hsh = hashlib.sha1()
        for k in sorted(self.rects):
            hsh.update(k.encode())
            hsh.update(np.float32(self.rects[k]).tobytes())
            hsh.update(str(os.path.getmtime(items_px[k])).encode())
        hsh.update(b"far" if self.far else b"near")
        self.name = FAC_PREFIX + hsh.hexdigest()[:20]
        self.stats.update(atlas=[width, H], scale=round(s, 3))

    def drop_doors(self, rows, tol=DOOR_TOL_M):
        """Prop rows without the front door models (buildings.G_DOOR) that stand on a photo wall: the photo has its own
        door. rows: the tile's prop rows ([group, x, y, ...], tile frame)."""
        if not self.photo_walls or not rows:
            return rows
        import buildings as B
        out = []
        for r in rows:
            if r and r[0] == B.G_DOOR:
                p = np.array([float(r[1]), float(r[2])])
                hit = False
                for a, b in self.photo_walls:
                    d = b - a
                    L2 = float(d @ d)
                    t = min(1.0, max(0.0, float((p - a) @ d) / L2)) if L2 > 0 else 0.0
                    if float(np.hypot(*(a + d * t - p))) < tol:
                        hit = True
                        break
                if hit:
                    continue
            out.append(r)
        return out

    def _night_rough(self, at, sizes, width, H):
        """The windows' night glow and the roughness, at half the colour atlas's size, in its layout: each window lit
        or not (NIGHT_LIT_SHARE, hashed per window), a warm tint of its own; glass GLASS_ROUGH, the rest WALL_ROUGH."""
        from PIL import Image
        h2, w2 = max(4, H // 2), max(4, width // 2)
        night = np.zeros((h2, w2, 3), np.uint8)
        rough = np.full((h2, w2, 3), int(WALL_ROUGH * 255), np.uint8)
        for k, (x, y) in at.items():
            p = self.win_px.get(k)
            if p is None:
                continue
            w, h = sizes[k][0] - 2 * ATLAS_PAD, sizes[k][1] - 2 * ATLAS_PAD
            x2, y2, ww, hh = (x + ATLAS_PAD) // 2, (y + ATLAS_PAD) // 2, max(1, w // 2), max(1, h // 2)
            ww, hh = min(ww, w2 - x2), min(hh, h2 - y2)
            if ww <= 0 or hh <= 0:
                continue
            with Image.open(p) as im:
                m = np.asarray(im.convert("L").resize((ww, hh), Image.NEAREST)) > 127
            rough[y2:y2 + hh, x2:x2 + ww][m] = int(GLASS_ROUGH * 255)
            # (each window its own: the mask's blobs, lit or not by a hash of the wall and the blob's place)
            n, lab = _components(m)
            for i in range(1, n + 1):
                sel = lab == i
                ys, xs = np.nonzero(sel)
                hv = int(hashlib.sha1(f"{k}:{int(xs.min()) * 7 + int(ys.min())}".encode()).hexdigest()[:8], 16)
                if (hv % 1000) / 1000.0 >= NIGHT_LIT_SHARE:
                    continue
                tint = NIGHT_TINTS[hv % len(NIGHT_TINTS)]
                level = 0.55 + 0.45 * ((hv >> 10) % 100) / 100.0
                night[y2:y2 + hh, x2:x2 + ww][sel] = (np.asarray(tint) * level * 255).astype(np.uint8)
        self.night, self.rough = night, rough

    @property
    def active(self):
        return self.name is not None

    def material(self, vfs_dir):
        """The tile JSON's facadeMat: the Material's name, its texture and, with windows, its night glow and roughness
        (the mod's facademat.lua). "files" repeats those as "texture" entries: the revisit cache keeps the files a
        tile's JSON names that way (revisit.SHAPE_RE)."""
        out = {"name": self.name, "texture": f"{vfs_dir}/{self.name}.dds", "credit": CREDIT_ID}
        if self.night is not None:
            out["emissive"] = f"{vfs_dir}/{self.name}_e.dds"
            out["roughness"] = f"{vfs_dir}/{self.name}_r.dds"
            out["files"] = [{"texture": out["emissive"]}, {"texture": out["roughness"]}]
        return out

    def write(self, out_dir):
        """The atlas as <name>.dds in out_dir (once: a content name)."""
        import imagery
        import staging
        p = os.path.join(out_dir, f"{self.name}.dds")
        for path, img in ((p, self.atlas), (os.path.join(out_dir, f"{self.name}_e.dds"), self.night),
                          (os.path.join(out_dir, f"{self.name}_r.dds"), self.rough)):
            if img is None or os.path.exists(path):
                continue
            data = imagery.encode_dds(img)
            tmp = staging.tmp_for(path)
            with open(tmp, "wb") as f:
                f.write(data)
            staging.replace(tmp, path)
        return p

    # --- the mesh ----------------------------------------------------------------------------------------------------
    def apply(self, item, mesh, lite=False):
        """build()'s mesh of one building (P, UV, T, M, mats, C [, ...]) with its photo walls and roof: the tile's
        material appended to mats (every building of the tile, so build_parts can join them)."""
        if mesh is None or not self.active:
            return mesh
        import buildings as B
        P, UV, T, M, mats, C = mesh[:6]
        mats = tuple(mats) + (self.name,)
        mi = len(mats) - 1
        spec, gmin, gmax = item
        walls = self.walls.get(id(spec))
        roof = self.roof.get(id(spec))
        if not walls and roof is None:
            return (P, UV, T, M, mats, C) + tuple(mesh[6:])
        P = np.asarray(P, np.float64)
        T = np.asarray(T, np.int64)
        M = np.asarray(M, np.int64).copy()
        UV = np.asarray(UV, np.float64)
        C = np.asarray(C, np.uint8)
        Q = P[T]                                         # (t, 3, 3)
        nrm = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
        ln = np.linalg.norm(nrm, axis=1) + 1e-12
        nz = nrm[:, 2] / ln
        eave = B.base_z(spec, gmin, gmax) + (spec.min_h or 0.0) + float(spec.height or 0.0)
        new_uv = {}                                      # triangle -> (3, 2) uvs
        drop = np.zeros(len(T), bool)
        on_photo = np.zeros(len(T), bool)
        for a, b, n, L, Ht, key in (walls or ()):
            r = self.rects.get(key)
            if r is None:
                continue
            d = (b - a) / L
            rel = Q[..., :2] - a
            off = rel @ n
            s = rel @ d
            facing = (nrm[:, :2] @ n) / ln
            sel = (np.all(np.abs(off) < WALL_TOL_M, 1) & np.all((s > -0.05) & (s < L + 0.05), 1)
                   & np.all(Q[..., 2] <= eave + 0.05, 1) & (np.abs(nz) < 0.1) & (facing > 0.9) & ~on_photo)
            if not sel.any():
                continue
            win = sel & (off.mean(1) > WINDOW_OUT_M)
            drop |= win
            sel &= ~win
            on_photo |= sel
            u = np.clip(s[sel] / L, 0, 1)
            v = np.clip((eave - Q[sel][..., 2]) / max(Ht, 0.5), 0, 1)
            uu = r[0] + u * (r[2] - r[0])
            vv = r[1] + v * (r[3] - r[1])
            for t, uvt in zip(np.nonzero(sel)[0], np.stack([uu, 1.0 - vv], -1)):
                new_uv[int(t)] = uvt
        if roof is not None and self.rects.get(roof[2]) is not None:
            Ainv, p0, key = roof
            r = self.rects[key]
            up = (nz > 0.25) & (Q[..., 2].mean(1) > B.base_z(spec, gmin, gmax) + (spec.min_h or 0.0) + 0.3) \
                & ~on_photo & ~drop
            for t in np.nonzero(up)[0]:
                uv = (Ainv @ (Q[t, :, :2] - p0).T).T     # (0..1 over the crop: u right, v down)
                uv = np.clip(uv, 0, 1)
                new_uv[int(t)] = np.stack([r[0] + uv[:, 0] * (r[2] - r[0]), 1.0 - (r[1] + uv[:, 1] * (r[3] - r[1]))], -1)
        if not new_uv and not drop.any():
            return (P, UV, T, M, mats, C) + tuple(mesh[6:])
        # (each re-textured triangle its own three vertices: a vertex may be shared with a procedural one)
        ts = np.array(sorted(new_uv), np.int64)
        base = len(P)
        P2 = np.concatenate([P, Q[ts].reshape(-1, 3)])
        UV2 = np.concatenate([UV, np.stack([new_uv[int(t)] for t in ts]).reshape(-1, 2)])
        C2 = np.concatenate([C, np.full((3 * len(ts), C.shape[1]), 255, np.uint8)])
        T2 = T.copy()
        T2[ts] = base + np.arange(3 * len(ts)).reshape(-1, 3)
        M[ts] = mi
        tint = self.mean.get(id(spec))
        if tint is not None and walls:
            C2 = self._seam_tint(C2, T2, M, mats, nz, tint, ts)
        keep = ~drop
        return (P2, UV2, T2[keep], M[keep], mats, C2) + tuple(mesh[6:])

    @staticmethod
    def _seam_tint(C, T, M, mats, nz, tint, photo_ts):
        """The other walls of a building with photo walls: their vertex colours moved toward the photos' colour."""
        C = C.copy()
        photo = np.zeros(len(T), bool)
        photo[photo_ts] = True
        for k, name in enumerate(mats):
            alb = next((v for key, v in WALL_ALBEDO.items() if key in name), None)
            if alb is None:
                continue
            sel = (M == k) & ~photo & (np.abs(nz) < 0.1)
            if not sel.any():
                continue
            target = np.clip(np.asarray(tint) / alb, 0.2, 1.0) * 255.0
            vs = np.unique(T[sel])
            C[vs, :3] = np.clip(C[vs, :3] * (1 - SEAM_TINT) + target * SEAM_TINT, 0, 255).astype(np.uint8)
        return C


_said = [False]


def _hello(cache_dir):
    """Once per process: that photo facades are on, and what the cache holds (the log's first answer to "why none")."""
    if _said[0]:
        return
    _said[0] = True
    d = os.path.join(root(cache_dir), "index")
    try:
        n = len([f for f in os.listdir(d) if f.endswith(".json")])
    except OSError:
        n = 0
    log.info("facades: on (pid %d); cache %s: %d cells indexed; budget %.0f MB; worker %s", os.getpid(),
             root(cache_dir), n, VRAM_MB, "on" if WORKER_ON else "off")


def tile(frame, x0, y0, items, cache_dir, far=False):
    """A TileFacades of the tile's items, or None when off or nothing applies (its pending cells are asked for)."""
    if not ON or not items or cache_dir is None:
        if ON and cache_dir is None and not _said[0]:
            _said[0] = True
            log.warning("facades: on, but no cache folder reached the tile builder: none can be applied")
        return None
    _hello(cache_dir)
    tf = TileFacades(frame, x0, y0, items, cache_dir, far=far)
    if tf.stats["matched"] or tf.stats["pending_cells"]:
        log.info("facades: %s tile at %.0f, %.0f: %d of %d buildings matched, %d photo walls, %d roofs, %d cells "
                 "pending%s", "far" if far else "near", x0, y0, tf.stats["matched"], len(items), tf.stats["walls"],
                 tf.stats["roofs"], tf.stats["pending_cells"],
                 f", atlas {tf.stats['atlas'][0]}x{tf.stats['atlas'][1]}" if tf.active else "")
    return tf if tf.active else None


def credited_near(cache_dir, lat, lon, radius_m):
    """Any photo facade within radius_m of lat / lon (the credits' Mapillary line)."""
    if not ON or cache_dir is None:
        return False
    dl = radius_m / 110950.0
    do = radius_m / (111320.0 * max(0.1, math.cos(math.radians(lat))))
    i0, j0 = cell_of(lat - dl, lon - do)
    i1, j1 = cell_of(lat + dl, lon + do)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            if any(e.get("textured") for e in _index(cache_dir, (i, j)).get("buildings", ())):
                return True
    return False
