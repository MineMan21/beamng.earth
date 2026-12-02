"""Roof textures cropped from NAIP (USDA, public domain), in the same work frame as the walls.

The server's own imagery chain caps NAIP at z17 (~1 m at 36 N) and leaves it out of the roof photo (_photo_sources: the
regional sources only); NAIP itself is 0.3-0.6 m, so the area is fetched once from the ImageServers' exportImage
(USDA's first, then USGS's, as imagery.SOURCES "naipusda" / "naip") in Web Mercator at about ROOF_TEXEL_M on the
ground, and each roof is resampled from it top-down: texel (i, j) of a roof's crop is the work-frame point
(x0 + (i + 0.5) t, y1 - (j + 0.5) t) -> lat / lon -> Mercator -> the photo's pixel. A roof triangle's UV is then its
vertices' (x, y) in that box (preview.py; Phase 2's apply).
"""
import io
import json
import logging
import math
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("facade.roofs")

SERVICES = (
    ("naipusda", "https://apps.geo.fpac.usda.gov/geo-imagery/rest/services/naip/conus_naip/ImageServer/exportImage"),
    ("naip", "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"),
)
R_MERC = 6378137.0
MAX_PX = 4000
MARGIN_M = 30.0


def merc(lat, lon):
    lat = np.clip(np.asarray(lat, np.float64), -85.05, 85.05)
    x = R_MERC * np.radians(lon)
    y = R_MERC * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


class Ortho:
    """The area's NAIP photo: rgb (h, w, 3) over the Mercator box (mx0, my0, mx1, my1), rows north to south."""

    def __init__(self, rgb, box, source):
        self.rgb, self.box, self.source = rgb, box, source

    def sample(self, lat, lon):
        """(map_x, map_y) float32 pixel coordinates of lat / lon arrays."""
        x, y = merc(lat, lon)
        mx0, my0, mx1, my1 = self.box
        h, w = self.rgb.shape[:2]
        return (((x - mx0) / (mx1 - mx0) * w - 0.5).astype(np.float32),
                ((my1 - y) / (my1 - my0) * h - 0.5).astype(np.float32))


def fetch(area, cache_dir, ground_m=0.3):
    """The area's Ortho (cached under <cache>/sources/naip/), or None."""
    w, s, e, n = area["bbox"]
    lat_c = (s + n) / 2
    dlat = MARGIN_M / 111000.0
    dlon = MARGIN_M / (111000.0 * math.cos(math.radians(lat_c)))
    (mx0, mx1), (my0, my1) = merc([s - dlat, n + dlat], [w - dlon, e + dlon])
    mx0, mx1 = float(min(mx0, mx1)), float(max(mx0, mx1))
    my0, my1 = float(min(my0, my1)), float(max(my0, my1))
    # (Mercator metres per ground metre: 1 / cos(lat))
    px_w = int(min(MAX_PX, math.ceil((mx1 - mx0) * math.cos(math.radians(lat_c)) / ground_m)))
    px_h = int(min(MAX_PX, math.ceil((my1 - my0) * math.cos(math.radians(lat_c)) / ground_m)))
    d = Path(cache_dir) / "sources" / "naip"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"{area.get('name', 'area')}_{w:.5f}_{s:.5f}_{e:.5f}_{n:.5f}_{px_w}x{px_h}"
    for name, url in SERVICES:
        p, meta = d / f"{tag}_{name}.jpg", d / f"{tag}_{name}.json"
        if not p.exists():
            q = (f"{url}?bbox={mx0},{my0},{mx1},{my1}&bboxSR=3857&imageSR=3857&size={px_w},{px_h}"
                 f"&format=jpg&f=image")
            try:
                req = urllib.request.Request(q, headers={"User-Agent": "beamng-earth-facade-engine/0.1"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                Image.open(io.BytesIO(data)).verify()
            except Exception as ex:
                log.warning("naip %s: %s: %s", name, type(ex).__name__, ex)
                continue
            p.write_bytes(data)
            meta.write_text(json.dumps({"box": [mx0, my0, mx1, my1], "source": name, "size": [px_w, px_h]}))
        rgb = np.asarray(Image.open(p).convert("RGB"))
        lum = rgb.mean(2)
        if (lum < 8).mean() > 0.5 or (lum > 248).mean() > 0.5:      # (blank: black or white nodata)
            log.warning("naip %s: blank over the area", name)
            continue
        box = json.loads(meta.read_text())["box"]
        return Ortho(rgb, tuple(box), name)
    return None


def crop(ortho, ring, to_ll, texel=0.3, pad=0.6):
    """(rgba (h, w, 4) uint8, (x0, y1, texel)): the roof's top-down texture over the ring's box (+pad), alpha inside
    the ring (dilated by pad, so the eaves' overhang is covered)."""
    r = np.asarray(ring, np.float64)
    x0, y0 = r.min(0) - pad
    x1, y1 = r.max(0) + pad
    W = max(2, int(math.ceil((x1 - x0) / texel)))
    H = max(2, int(math.ceil((y1 - y0) / texel)))
    xs = x0 + (np.arange(W) + 0.5) * texel
    ys = y1 - (np.arange(H) + 0.5) * texel
    X, Y = np.meshgrid(xs, ys)
    la, lo = to_ll(X.ravel(), Y.ravel())
    mx, my = ortho.sample(np.asarray(la).reshape(H, W), np.asarray(lo).reshape(H, W))
    rgb = cv2.remap(ortho.rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    poly = np.c_[(r[:, 0] - x0) / texel, (y1 - r[:, 1]) / texel]
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(poly * 8).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=3)
    k = max(1, int(round(pad / texel)))
    mask = cv2.dilate(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    return np.dstack([rgb, mask]), (float(x0), float(y1), float(texel))
