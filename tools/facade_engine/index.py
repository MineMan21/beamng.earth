"""The facade cache's index, read by the world server (server/facades.py): per CELL_DEG cell of the buildings' centres,
index/<i>_<j>.json = {"engine", "done_at" (the whole cell processed), "buildings": [{bid, c [lat, lon], area, dir,
textured}]}. Written under a lock file (one writer at a time: the worker, a pre-bake, a pack import), atomically."""
import fcntl
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .config import ENGINE_VERSION

CELL_DEG = 0.0025           # (server/facades.py CELL_DEG)
SAME_M = 0.75               # an entry this close to a new one (and of a similar area) is the same building: replaced


def cell_of(lat, lon):
    return int(math.floor(lat / CELL_DEG)), int(math.floor(lon / CELL_DEG))


def cell_bbox(c):
    i, j = c
    return [j * CELL_DEG, i * CELL_DEG, (j + 1) * CELL_DEG, (i + 1) * CELL_DEG]


def cells_in(bbox, whole=True):
    """The cells within bbox (minlon, minlat, maxlon, maxlat): whole ones only, or every one it touches."""
    w, s, e, n = bbox
    eps = 1e-9
    i0, j0 = cell_of(s + eps, w + eps)
    i1, j1 = cell_of(n - eps, e - eps)
    out = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            cw, cs, ce, cn = cell_bbox((i, j))
            if not whole or (cw >= w - eps and cs >= s - eps and ce <= e + eps and cn <= n + eps):
                out.append((i, j))
    return out


@contextmanager
def locked(cache):
    d = Path(cache) / "index"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield d
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read(cache, c):
    p = Path(cache) / "index" / f"{c[0]}_{c[1]}.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {"engine": ENGINE_VERSION, "buildings": []}


def _write(d, c, data):
    p = d / f"{c[0]}_{c[1]}.json"
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, p)


def _near(a, b):
    dy = (a["c"][0] - b["c"][0]) * 110950.0
    dx = (a["c"][1] - b["c"][1]) * 111320.0 * math.cos(math.radians(a["c"][0]))
    return math.hypot(dx, dy) < SAME_M and abs(a.get("area", 0) - b.get("area", 0)) <= 0.2 * max(a.get("area", 1), 1)


def update(cache, entries, bbox, done=True):
    """Add the run's buildings to their cells (replacing the same building's older entry) and, with done, mark the
    cells wholly inside bbox as processed now."""
    by_cell = {}
    for e in entries:
        by_cell.setdefault(cell_of(*e["c"]), []).append(e)
    whole = set(cells_in(bbox, whole=True)) if done else set()
    now = time.time()
    with locked(cache) as d:
        for c in set(by_cell) | whole:
            data = read(cache, c)
            if data.get("engine") != ENGINE_VERSION:
                data = {"engine": ENGINE_VERSION, "buildings": []}
            new = by_cell.get(c, [])
            keep = [b for b in data.get("buildings", []) if b.get("bid") not in {n["bid"] for n in new}
                    and not any(_near(b, n) for n in new)]
            data["buildings"] = keep + new
            if c in whole:
                data["done_at"] = now
            _write(d, c, data)
