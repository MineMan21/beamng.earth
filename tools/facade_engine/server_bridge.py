"""The world server's own buildings for an area: the footprints, heights and meshes the game draws (buildings.py),
planned outside the game (no earthd, no mod).

A work frame (geodesy.EnuFrame at the area's centre) plays the anchor; the area is covered by its 256 m road tiles
(roads.tile_bbox), each planned by buildings.road_tile_items as the server plans it (Overture through mapdata, the DEM
through dem.Dem at grading.PROFILE_ZOOM; no road grading: the buildings stand on the ungraded ground, which differs from
the game's by the road lift near roads only). Each building's mesh is buildings.build([item]).
"""
import hashlib
import logging
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

from .config import SERVER

if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

log = logging.getLogger("facade.server")


@dataclass
class Wall:
    index: int                  # edge index in the building's drawn ring
    a: np.ndarray               # (x, y) start, work frame (ring counter-clockwise: the outside is to the right)
    b: np.ndarray               # (x, y) end
    z0: float                   # texture bottom: the lowest ground along the wall
    z1: float                   # texture top: the eave
    length: float
    normal: np.ndarray          # outward unit normal (x, y)

    def point(self, s, t):
        """World point at s metres along the wall, t metres above z0 (arrays broadcast)."""
        s, t = np.asarray(s, np.float64), np.asarray(t, np.float64)
        d = (self.b - self.a) / self.length
        x = self.a[0] + d[0] * s
        y = self.a[1] + d[1] * s
        z = self.z0 + t + 0 * s
        return np.stack(np.broadcast_arrays(x, y, z), -1)

    @property
    def height(self):
        return self.z1 - self.z0

    @property
    def key(self):
        return f"w{self.index}"


@dataclass
class Building:
    bid: str
    spec: object                # buildings.Spec
    gmin: float
    gmax: float
    origin: tuple               # the tile origin (x0, y0) its spec.ring is relative to
    ring: np.ndarray            # the drawn ring, work frame (k, 2), counter-clockwise
    walls: list
    base_z: float
    eave_z: float
    centroid_ll: tuple
    mesh: tuple = None          # buildings.build([item]) in the tile frame (P, UV, T, M, MATERIALS, C)
    lite_mesh: tuple = None
    meta: dict = field(default_factory=dict)


def _ring_ccw(r):
    r = np.asarray(r, np.float64)
    a2 = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])
    return r if a2 > 0 else r[::-1]


class Area:
    """The server's view of an area: frame, ground, map data."""

    def __init__(self, area, cache_dir, offline=False):
        import dem as demmod
        import geodesy
        import grading
        import mapdata as mapdatamod
        import netfetch
        import revisit
        revisit.CACHE_DIR = str(cache_dir)
        self.area = area
        self.bbox = tuple(area["bbox"])
        c = area["center"]
        self.frame = geodesy.EnuFrame(c["lat"], c["lon"], 0.0)
        self.cache_dir = str(cache_dir)
        net = netfetch.Fetcher(offline=offline)
        self.md = mapdatamod.MapData(self.cache_dir, fetcher=net)
        self.dem = demmod.Dem(os.path.join(self.cache_dir, "dem"), fetcher=net)
        self.zoom = grading.PROFILE_ZOOM

    def ground(self, lat, lon):
        return self.dem.sample(lat, lon, self.zoom)

    def to_xy(self, lat, lon):
        x, y, _ = self.frame.geodetic_to_enu(np.asarray(lat, np.float64), np.asarray(lon, np.float64), 0.0)
        return x, y

    def to_ll(self, x, y):
        la, lo, _ = self.frame.enu_to_geodetic(np.asarray(x, np.float64), np.asarray(y, np.float64), 0.0)
        return la, lo

    def ground_xy(self, x, y):
        la, lo = self.to_ll(x, y)
        return self.ground(la, lo)

    def box_xy(self):
        w, s, e, n = self.bbox
        xs, ys = self.to_xy(np.array([s, s, n, n]), np.array([w, e, w, e]))
        return float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys))

    def tiles(self):
        import roads
        x0, y0, x1, y1 = self.box_xy()
        T = roads.TILE
        return [(tx, ty) for tx in range(math.floor(x0 / T), math.floor(x1 / T) + 1)
                for ty in range(math.floor(y0 / T), math.floor(y1 / T) + 1)]

    def buildings(self, with_mesh=True, tiles=None):
        """[Building] whose footprint centroid lies in the area's box (the tiles' items; a building is in exactly one
        tile: tile_buildings keeps those whose centroid is in the tile)."""
        import buildings as B
        import roads
        out = []
        bx0, by0, bx1, by1 = self.box_xy()
        for tx, ty in (tiles or self.tiles()):
            x0, y0, _, _ = roads.tile_bbox(tx, ty)
            try:
                items, _custom = B.road_tile_items(self.frame, tx, ty, self.md, self.ground, cache_dir=None)
            except Exception:
                log.exception("tile %s_%s: planning failed", tx, ty)
                continue
            for item in items:
                spec, gmin, gmax = item
                if spec.cls in ("toll_booth",) or spec.cls in B.BRIDGE_CLASSES or spec.cls == "ship":
                    continue
                ring = _ring_ccw(np.asarray(B.drawn_ring(spec), np.float64)[:, :2] + (x0, y0))
                c = ring.mean(0)
                if not (bx0 <= c[0] < bx1 and by0 <= c[1] < by1):
                    continue
                b = self._building(B, spec, gmin, gmax, (x0, y0), ring)
                if b is None:
                    continue
                if with_mesh:
                    try:
                        b.mesh = B.build([item])
                        b.lite_mesh = B.build([item], lite=True)
                    except Exception:
                        log.exception("building %s: mesh failed", b.bid)
                out.append(b)
            log.info("tile %s_%s: %d buildings", tx, ty, len(items))
        return out

    def _building(self, B, spec, gmin, gmax, origin, ring):
        mh = spec.min_h or 0.0
        base = B.base_z(spec, gmin, gmax) + mh
        eave = base + float(spec.height or 0.0)
        if eave - base < 1.5:
            return None
        la, lo = self.to_ll(ring[:, 0], ring[:, 1])
        key = ";".join(f"{a:.6f},{o:.6f}" for a, o in zip(np.round(la, 6), np.round(lo, 6)))
        bid = "b" + hashlib.sha1(key.encode()).hexdigest()[:16]
        walls = []
        k = len(ring)
        for i in range(k):
            a, b = ring[i], ring[(i + 1) % k]
            L = float(np.hypot(*(b - a)))
            if L < 1e-3:
                continue
            d = (b - a) / L
            n = np.array([d[1], -d[0]])         # (counter-clockwise ring: outward is to the right)
            s = np.linspace(0, L, max(2, int(L / 2) + 1))
            pts = a + np.outer(s, d)
            zg = float(np.min(self.ground_xy(pts[:, 0], pts[:, 1]))) if mh <= 0.5 else base
            walls.append(Wall(i, a.copy(), b.copy(), min(zg, base) if mh <= 0.5 else base, eave, L, n))
        cla, clo = self.to_ll(*ring.mean(0))
        return Building(bid, spec, float(gmin), float(gmax), origin, ring, walls, float(base), float(eave),
                        (float(cla), float(clo)),
                        meta={"cls": spec.cls, "floors": spec.floors, "height": float(spec.height or 0),
                              "roof": spec.roof, "facade": spec.facade, "min_h": float(mh)})
