"""Mapillary Graph API v4: image search over a bbox and cached downloads.

Field names as documented at https://www.mapillary.com/developer/api-documentation (read 2026-12-02):
  computed_geometry (GeoJSON Point after processing), computed_altitude ("from sea level"), computed_rotation (axis-angle,
  OpenSfM), computed_compass_angle, camera_type ("perspective" | "fisheye" | "equirectangular" / "spherical"),
  camera_parameters ("focal length, k1, k2", OpenSfM), captured_at (ms), width / height (the original's), is_pano,
  sequence, creator {username, id}, thumb_<256|512|1024|2048>_url, thumb_original_url, quality_score.
Search: bbox must be smaller than 0.01 square degrees; limit max (and default) 2000; bbox searches are not paged
(paging only with creator_username), so a tile that returns the limit is split in four until it does not.
Rate limits: search 10,000 / min, entity 60,000 / min per app. Intermittent HTTP 5xx answers happen (seen 2026-12-02):
retried with backoff.

Images are (c) their Mapillary contributors, CC BY-SA 4.0 (Mapillary Terms 3(b)); derived textures are CC BY-SA too.
The token comes from MAPILLARY_TOKEN (the repository's git-ignored .env) and is only sent in the Authorization header.
"""
import json
import logging
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger("facade.mapillary")

GRAPH = "https://graph.mapillary.com"
FIELDS = ("id,captured_at,camera_type,camera_parameters,computed_geometry,computed_altitude,computed_rotation,"
          "computed_compass_angle,compass_angle,geometry,altitude,width,height,is_pano,sequence,creator,quality_score,"
          "make,model")
LIMIT = 2000
MAX_AREA_DEG2 = 0.01
TILE_DEG = 0.004                    # search tiles (0.004 x 0.004 = 1.6e-5 deg2, well under the cap; split when full)
USER_AGENT = "beamng-earth-facade-engine/0.1"


class MapillaryError(RuntimeError):
    pass


def _token():
    tok = os.environ.get("MAPILLARY_TOKEN", "")
    if not tok.startswith("MLY|"):
        raise MapillaryError("MAPILLARY_TOKEN is missing or not a client token (MLY|...): put it in the repo's .env")
    return tok


def _get(url, tries=5, timeout=60, auth=True, raw=False):
    hdr = {"User-Agent": USER_AGENT}
    if auth:
        hdr["Authorization"] = "OAuth " + _token()
    delay = 1.0
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout) as r:
                data = r.read()
            return data if raw else json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                body = e.read()[:300].decode("utf-8", "replace")
                raise MapillaryError(f"HTTP {e.code}: {body}") from None
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = f"{type(e).__name__}: {e}"
        if k == tries - 1:
            raise MapillaryError(f"giving up after {tries} tries: {err}")
        time.sleep(delay + random.random() * delay)
        delay *= 2


def _search_box(bb, depth=0):
    w, s, e, n = bb
    q = urllib.parse.urlencode({"fields": FIELDS, "bbox": f"{w:.7f},{s:.7f},{e:.7f},{n:.7f}", "limit": LIMIT})
    got = _get(f"{GRAPH}/images?{q}").get("data", [])
    if len(got) < LIMIT or depth >= 6:
        if len(got) >= LIMIT:
            log.warning("bbox %s still full at depth %d: some images may be missing", bb, depth)
        return got
    mx, my = (w + e) / 2, (s + n) / 2
    out = []
    for sub in ((w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n)):
        out += _search_box(sub, depth + 1)
    return out


def search(bbox, cache_dir, refresh=False):
    """Every image in bbox (minlon, minlat, maxlon, maxlat): a list of dicts (FIELDS), cached as
    <cache>/sources/mapillary/search/<bbox>.json."""
    w, s, e, n = bbox
    path = Path(cache_dir) / "sources" / "mapillary" / "search" / f"{w:.6f}_{s:.6f}_{e:.6f}_{n:.6f}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    tiles = []
    x = w
    while x < e:
        y = s
        while y < n:
            tiles.append((x, y, min(x + TILE_DEG, e), min(y + TILE_DEG, n)))
            y += TILE_DEG
        x += TILE_DEG
    imgs = {}
    with ThreadPoolExecutor(4) as ex:
        for got in ex.map(_search_box, tiles):
            for im in got:
                imgs[im["id"]] = im
    out = sorted(imgs.values(), key=lambda im: im["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    log.info("mapillary: %d images in %d search tiles", len(out), len(tiles))
    return out


def image_path(cache_dir, image_id, width):
    return Path(cache_dir) / "sources" / "mapillary" / "img" / str(image_id)[-2:] / f"{image_id}_{width}.jpg"


def download(cache_dir, image_id, width=2048):
    """The image's thumb_<width>_url JPEG on disk (cached; the URL is asked for fresh, it expires). Path or None."""
    path = image_path(cache_dir, image_id, width)
    if path.exists() and path.stat().st_size > 0:
        return path
    key = "thumb_original_url" if width == "original" else f"thumb_{width}_url"
    try:
        meta = _get(f"{GRAPH}/{image_id}?fields={key}")
        url = meta.get(key)
        if not url:
            return None
        data = _get(url, auth=False, raw=True)
    except MapillaryError as e:
        log.warning("image %s: %s", image_id, e)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def download_many(cache_dir, ids, width=2048, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(ids, ex.map(lambda i: download(cache_dir, i, width), ids)))
