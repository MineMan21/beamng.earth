"""The facade engine as a service of the world server (Phase 2): the background worker, pre-baking, facade packs and the
cache's size cap.

worker   python -m facade_engine worker: the cells the server asks for (<cache>/facades/v1/queue/<i>_<j>.json, written
         by server/facades.py when a road tile's buildings fall in cells not processed yet), oldest first, one at a
         time, at low priority; each cell is a pipeline run over its bbox (no preview) that writes the buildings'
         facades and marks the cell done in the index. earthd starts it (facades.ensure_worker); it exits after
         IDLE_EXIT_S without work and earthd starts it again when needed.
prebake  python -m facade_engine prebake --area tulsa_cherry_street | --bbox ...: the same for a whole area ahead of
         time (all its whole cells marked done), with an optional preview.
pack     python -m facade_engine pack export --bbox ... --out pack.tar.gz / pack import pack.tar.gz: a bbox's finished
         facades (facade.json + textures + index entries) with ATTRIBUTION.md (CC BY-SA 4.0: Mapillary and every
         contributor whose images are in it); no source photos.
prune    the cache's cap (BNE_FACADE_CACHE_GB, default 10): the source photos, label maps and run folders, least
         recently used first; the finished facades and the index are never removed by it.
"""
import io
import json
import logging
import os
import shutil
import tarfile
import time
from pathlib import Path

from . import index as indexmod
from .config import ENGINE_VERSION, Settings, default_cache_dir, load_dotenv

log = logging.getLogger("facade.service")

IDLE_EXIT_S = 900
RECHECK_DAYS = 30.0
PRUNE_EVERY_S = 600
PRUNABLE = ("sources/mapillary/img", "segment", "runs", "plans")


def facade_root(cache_dir=None):
    return Path(cache_dir or default_cache_dir()) / "facades" / f"v{ENGINE_VERSION}"


def settings_from_env(cfg=None):
    """Settings with the server's options (experimental.VALUES): BNE_FACADE_TEXEL_CM."""
    cfg = cfg or Settings()
    try:
        cm = float(os.environ.get("BNE_FACADE_TEXEL_CM", "") or 0)
        if cm > 0:
            cfg.texel_m = cm / 100.0
    except ValueError:
        pass
    return cfg


def cap_bytes():
    try:
        return float(os.environ.get("BNE_FACADE_CACHE_GB", "10")) * 1e9
    except ValueError:
        return 10e9


def prune(cache_dir=None, cap=None):
    """The prunable files (PRUNABLE) removed least recently used first until the whole facade cache is under 90 % of
    cap. Returns the bytes removed."""
    root = facade_root(cache_dir)
    cap = cap_bytes() if cap is None else cap
    files, total = [], 0
    for p in root.rglob("*"):
        if p.is_file():
            st = p.stat()
            total += st.st_size
            rel = p.relative_to(root).as_posix()
            if rel.startswith(PRUNABLE):
                files.append((max(st.st_atime, st.st_mtime), st.st_size, p))
    if total <= cap:
        return 0
    files.sort()
    freed = 0
    for _t, size, p in files:
        if total - freed <= 0.9 * cap:
            break
        try:
            p.unlink()
            freed += size
        except OSError:
            pass
    log.info("cache: %.1f GB over the cap of %.1f GB: %.1f GB of source photos and scratch removed",
             total / 1e9, cap / 1e9, freed / 1e9)
    return freed


def _cell_area(c):
    bb = indexmod.cell_bbox(c)
    return {"name": f"cell_{c[0]}_{c[1]}", "bbox": bb,
            "center": {"lat": (bb[1] + bb[3]) / 2, "lon": (bb[0] + bb[2]) / 2}}


def run_cell(c, cache_dir=None, cfg=None):
    """One cell through the pipeline (no preview); the cell is marked done even when the run fails (logged), so it
    is not asked for again before RECHECK_DAYS."""
    from .pipeline import Run
    area = _cell_area(c)
    try:
        Run(area, None, settings_from_env(cfg), cache_dir).build(preview_on=False)
        return True
    except Exception:
        log.exception("cell %s: failed (marked done; asked again after %d days)", c, RECHECK_DAYS)
        indexmod.update(facade_root(cache_dir), [], area["bbox"], done=True)
        return False


def worker(cache_dir=None, workers=1, idle_exit_s=IDLE_EXIT_S, once=False):
    """The queue's cells, oldest first, until idle for idle_exit_s (once: until the queue is empty)."""
    load_dotenv()
    root = facade_root(cache_dir)
    q = root / "queue"
    q.mkdir(parents=True, exist_ok=True)
    try:
        os.nice(10)                     # (the game's frames first)
    except (AttributeError, OSError):
        pass
    pidf = root / "worker.pid"
    pidf.write_text(str(os.getpid()))
    cfg = settings_from_env(Settings(workers=workers))
    idle_since, pruned_at = time.time(), 0.0
    try:
        while True:
            if time.time() - pruned_at > PRUNE_EVERY_S:
                prune(cache_dir)
                pruned_at = time.time()
            reqs = []
            for p in q.glob("*.json"):
                try:
                    reqs.append((json.loads(p.read_text()).get("asked_at", 0), p))
                except (OSError, ValueError):
                    p.unlink(missing_ok=True)
            if not reqs:
                if once or time.time() - idle_since > idle_exit_s:
                    break
                time.sleep(5)
                continue
            _t, p = min(reqs)
            c = tuple(json.loads(p.read_text())["cell"])
            done = indexmod.read(root, c).get("done_at")
            if done is None or time.time() - done > RECHECK_DAYS * 86400:
                log.info("cell %s: processing (%d waiting)", c, len(reqs) - 1)
                run_cell(c, cache_dir, cfg)
            p.unlink(missing_ok=True)
            idle_since = time.time()
    finally:
        try:
            if pidf.read_text().strip() == str(os.getpid()):
                pidf.unlink()
        except OSError:
            pass


def prebake(area, out_dir=None, cfg=None, cache_dir=None):
    """A whole area ahead of time: every cell it covers wholly is marked done (the server never asks for them).
    out_dir: also the preview and reports there."""
    from .pipeline import Run
    cov = Run(area, out_dir, settings_from_env(cfg), cache_dir).build(preview_on=out_dir is not None)
    prune(cache_dir)
    return cov


# --- packs -----------------------------------------------------------------------------------------------------------
def export_pack(bbox, out_path, cache_dir=None):
    """The finished facades whose buildings' centres are in bbox, as a .tar.gz with MANIFEST.json and ATTRIBUTION.md."""
    root = facade_root(cache_dir)
    w, s, e, n = bbox
    entries, creators, done = [], {}, []
    for c in indexmod.cells_in(bbox, whole=False):
        data = indexmod.read(root, c)
        if c in set(indexmod.cells_in(bbox, whole=True)) and data.get("done_at"):
            done.append(list(c))
        for b in data.get("buildings", []):
            la, lo = b["c"]
            if s <= la <= n and w <= lo <= e:
                entries.append(b)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tar:
        for b in entries:
            d = root / b["dir"]
            try:
                rec = json.loads((d / "facade.json").read_text())
            except (OSError, ValueError):
                continue
            for wl in rec.get("walls", []):
                for src in wl.get("sources", []):
                    if src.get("creator"):
                        creators[src["creator"]] = creators.get(src["creator"], 0) + 1
            for f in d.iterdir():
                if f.suffix in (".json", ".webp"):
                    tar.add(f, arcname=f"{b['dir']}/{f.name}")
        manifest = {"engine": ENGINE_VERSION, "bbox": list(bbox), "made_at": time.time(), "buildings": entries,
                    "done_cells": done}
        _add_bytes(tar, "MANIFEST.json", json.dumps(manifest, indent=1).encode())
        _add_bytes(tar, "ATTRIBUTION.md", _attribution(bbox, creators, len(entries)).encode())
    log.info("pack: %d buildings, %d contributors -> %s (%.1f MB)", len(entries), len(creators), out_path,
             out_path.stat().st_size / 1e6)
    return out_path


def _add_bytes(tar, name, data):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime = len(data), int(time.time())
    tar.addfile(ti, io.BytesIO(data))


def _attribution(bbox, creators, n):
    lines = ["# Facade pack: attribution and licence", "",
             f"Area (minlon, minlat, maxlon, maxlat): {', '.join(f'{v:.6f}' for v in bbox)}; {n} buildings.", "",
             "The wall textures in this pack are derived (rectified, masked, colour-matched) from street-level images "
             "on Mapillary (https://www.mapillary.com), (c) their contributors, licensed CC BY-SA 4.0 "
             "(https://creativecommons.org/licenses/by-sa/4.0/). The textures are licensed CC BY-SA 4.0 too: you may "
             "share and adapt them if you give credit and share alike. Each building's facade.json lists the images "
             "each wall came from.", "",
             "Roof textures: USDA NAIP aerial imagery (public domain).", "",
             "Made by the BeamNG.Earth facade engine (code: MIT; the textures are not MIT).", "",
             "## Mapillary contributors (images used)", ""]
    lines += [f"- {c} ({k} wall view{'' if k == 1 else 's'})" for c, k in sorted(creators.items(), key=lambda x: (-x[1], x[0]))]
    return "\n".join(lines) + "\n"


def import_pack(path, cache_dir=None):
    """A pack's facades into the cache (their index entries merged; its done cells marked done)."""
    root = facade_root(cache_dir)
    with tarfile.open(path, "r:gz") as tar:
        names = tar.getnames()
        if "MANIFEST.json" not in names:
            raise ValueError("not a facade pack (no MANIFEST.json)")
        man = json.loads(tar.extractfile("MANIFEST.json").read())
        if man.get("engine") != ENGINE_VERSION:
            raise ValueError(f"pack of engine {man.get('engine')}, this is {ENGINE_VERSION}")
        for m in tar.getmembers():
            # (only building folders' plain files: nothing outside buildings/, no links)
            if not m.isfile() or not m.name.startswith("buildings/") or ".." in m.name.split("/"):
                continue
            dst = root / m.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
    indexmod.update(root, man.get("buildings", []), man["bbox"], done=False)
    if man.get("done_cells"):
        with indexmod.locked(root) as d:
            for c in man["done_cells"]:
                data = indexmod.read(root, tuple(c))
                data["engine"] = ENGINE_VERSION
                data["done_at"] = man.get("made_at", time.time())
                indexmod._write(d, tuple(c), data)
    log.info("pack: %d buildings imported from %s", len(man.get("buildings", [])), path)
    return len(man.get("buildings", []))
