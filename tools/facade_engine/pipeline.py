"""The facade engine's build over an area (python -m facade_engine build).

1  buildings    the server's own planned buildings (server_bridge.Area.buildings): drawn rings, base, eave, meshes
2  images       Mapillary images in the area grown by the view distance (mapillary.search), posed (camera.Camera)
3  candidates   per wall: the views that pass the geometric checks (geometry.assess), best scored first
4  per image    download, segmentation (segment.Segmenter), pose refinement against image edges (align.refine), then
                every wall it is a candidate for rectified (rectify) into the run's scratch folder
5  per wall     the views composed (compose.compose), the building's walls colour-matched (normalize_building), kept
                when valid enough, else the wall falls back (the reason logged)
6  roofs        cropped from NAIP (roofs)
7  output       the facade cache (buildings/<bid>/...), the coverage report, the skip log and the preview
"""
import datetime
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import align, compose, geometry, mapillary, rectify, roofs
from .camera import Camera
from .config import ENGINE_VERSION, Settings, default_cache_dir, load_dotenv

log = logging.getLogger("facade.pipeline")

CAM_HEIGHT = {"spherical": 2.3, "perspective": 1.8, "fisheye": 1.8}     # m over the ground (before refinement)
# The camera height is corrected per sequence from where the walls meet the ground in the segmentation: a camera too
# high by dh samples every wall dh too low (a band of lawn under the facade: 21 % of the wall's height in the first
# Cherry Street runs). Each view of a wall measures it on the wall rendered GROUND_PROBE_M deeper than its base: the
# lowest building / wall label of a column with ground (road, sidewalk, terrain) right under it.
GROUND_PROBE_M = 2.0
TOP_PROBE_M = 4.0           # m the label probe reaches over the eave (at least; 60 % of the wall's height for tall ones)
MIN_GROUND_COLS = 12
MIN_DZ_VIEWS = 4
MIN_HEIGHT_VIEWS = 3        # views of a building's walls that measured its roof line (_eave_deltas)
EAVE_MIN_M = 1.0            # a building's eave is moved only when the photos put it this far off
EAVE_FLOOR_M = 2.5          # ... never under this over its base
HEIGHT_FIX_MAX_M = 1.6

_G = {}         # the per-image workers' shared state (fork)


class Run:
    def __init__(self, area, out_dir, cfg=None, cache_dir=None):
        load_dotenv()
        self.area = area
        self.cfg = cfg or Settings()
        self.cache = Path(cache_dir or default_cache_dir()) / "facades" / f"v{ENGINE_VERSION}"
        self.server_cache = Path(cache_dir or default_cache_dir())
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.run_dir = self.cache / "runs" / stamp
        self.out = Path(out_dir) if out_dir else self.run_dir       # (the worker: the run's folder only)
        self.out.mkdir(parents=True, exist_ok=True)
        self.scratch = self.run_dir / "views"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.skips = []
        self.timing = {}

    # --- log ---------------------------------------------------------------------------------------------------------
    def skip(self, what, key, reason, **kw):
        self.skips.append({"what": what, "key": key, "reason": reason, **kw})

    def _t(self, name, t0):
        self.timing[name] = round(time.time() - t0, 1)
        log.info("%s: %.1f s", name, self.timing[name])

    # --- 1 -----------------------------------------------------------------------------------------------------------
    def load_buildings(self):
        from .server_bridge import Area
        t0 = time.time()
        self.A = Area(self.area, self.server_cache)
        key = json.dumps([self.area["bbox"], ENGINE_VERSION])
        pk = self.cache / "plans" / f"{abs(hash(key)) % 10**12}_{self.area.get('name', 'area')}.pkl"
        if pk.exists():
            with open(pk, "rb") as f:
                self.blds = pickle.load(f)
        else:
            self.blds = self.A.buildings()
            pk.parent.mkdir(parents=True, exist_ok=True)
            with open(pk, "wb") as f:
                pickle.dump(self.blds, f)
        self.occ = geometry.Occluders(self.blds)
        self._t("buildings", t0)
        log.info("%d buildings, %d walls", len(self.blds), sum(len(b.walls) for b in self.blds))

    # --- 2 -----------------------------------------------------------------------------------------------------------
    def load_images(self):
        t0 = time.time()
        w, s, e, n = self.area["bbox"]
        lat = (s + n) / 2
        dl = self.cfg.max_dist_m / 111000.0
        do = self.cfg.max_dist_m / (111000.0 * math.cos(math.radians(lat)))
        imgs = mapillary.search((w - do, s - dl, e + do, n + dl), self.cache)
        self.cams = {}
        now = time.time()
        for im in imgs:
            kind = im.get("camera_type") or ""
            if kind in ("equirectangular",):
                kind = "spherical"
            if kind not in ("spherical", "perspective", "fisheye"):
                self.skip("image", im["id"], "camera_type", camera_type=kind)
                continue
            if not im.get("computed_rotation"):
                self.skip("image", im["id"], "no_sfm_pose")
                continue
            try:
                cam = Camera.from_mapillary(im, self.A.to_xy, lambda la, lo: float(self.A.ground(la, lo)),
                                            CAM_HEIGHT[kind])
            except Exception as ex:
                self.skip("image", im["id"], "bad_pose", error=str(ex))
                continue
            cam.meta.update(age=(now - im["captured_at"] / 1000) / (365.25 * 86400), quality=im.get("quality_score"),
                            creator=(im.get("creator") or {}).get("username"), captured_at=im.get("captured_at"),
                            sequence=im.get("sequence"), pano=kind == "spherical")
            self.cams[im["id"]] = cam
        self._t("images", t0)
        log.info("%d posed images (%s)", len(self.cams), dict(Counter(c.kind for c in self.cams.values())))

    # --- 3 -----------------------------------------------------------------------------------------------------------
    def candidates(self):
        t0 = time.time()
        ids = list(self.cams)
        C = np.array([self.cams[i].C[:2] for i in ids]) if ids else np.zeros((0, 2))
        self.cands = {}          # (b index, wall index) -> [View]
        self.wall_texel = {}
        reasons = Counter()
        for bi, b in enumerate(self.blds):
            for w in b.walls:
                key = (bi, w.index)
                if w.length < self.cfg.min_wall_len_m:
                    self.skip("wall", f"{b.bid}/{w.key}", "too_short", length=round(w.length, 2))
                    continue
                mid = (w.a + w.b) / 2
                near = np.nonzero(np.hypot(*(C - mid).T) <= self.cfg.max_dist_m + w.length / 2)[0] if len(C) else []
                views, why = [], Counter()
                for j in near:
                    cam = self.cams[ids[j]]
                    v = geometry.assess(cam, w, self.occ, bi, self.cfg, cam.meta["age"], cam.meta["quality"])
                    if v.reason:
                        why[v.reason] += 1
                    else:
                        views.append(v)
                if not views:
                    r = "no_imagery_in_range" if not len(near) else "no_usable_view"
                    reasons[r] += 1
                    self.skip("wall", f"{b.bid}/{w.key}", r, near=len(near), rejected=dict(why))
                    continue
                views.sort(key=lambda v: -v.score)
                views = self._spread(views)[: self.cfg.max_candidates]
                self.cands[key] = views
                self.wall_texel[key] = float(min(0.2, max(self.cfg.texel_m, min(v.texel_m for v in views[:2]))))
        self._t("candidates", t0)
        log.info("walls with candidates: %d (%s)", len(self.cands), dict(reasons))

    def _spread(self, views, min_gap_m=2.0):
        """Best first, but not two from nearly the same spot of one sequence (they add nothing)."""
        out = []
        for v in views:
            c = self.cams[v.image_id]
            if any(self.cams[o.image_id].meta.get("sequence") == c.meta.get("sequence")
                   and np.hypot(*(self.cams[o.image_id].C[:2] - c.C[:2])) < min_gap_m for o in out):
                continue
            out.append(v)
        return out

    # --- 4 -----------------------------------------------------------------------------------------------------------
    def per_image(self):
        t0 = time.time()
        by_img = defaultdict(list)
        for key, views in self.cands.items():
            for v in views:
                by_img[v.image_id].append(key)
        self.align_log = {}
        ids = sorted(by_img)
        log.info("%d images to process", len(ids))
        widths = {i: (self.cfg.extra.get("pano_thumb", "original") if self.cams[i].kind == "spherical"
                      else self.cfg.thumb) for i in ids}
        t1 = time.time()
        paths = {}
        for w in set(widths.values()):
            sub = [i for i in ids if widths[i] == w]
            paths.update(mapillary.download_many(self.cache, sub, w, workers=8))
        self.timing["download"] = round(time.time() - t1, 1)
        missing = [i for i in ids if not paths.get(i)]
        for i in missing:
            self.skip("image", i, "download_failed")
        _G.update(blds=self.blds, occ=self.occ, cams=self.cams, cfg=self.cfg, cache=str(self.cache),
                  scratch=str(self.scratch), texel=self.wall_texel, segment=self.cfg.segment)
        jobs = [(i, str(paths[i]), by_img[i]) for i in ids if paths.get(i)]
        ctx = mp.get_context("fork")
        nproc = max(1, self.cfg.workers)
        with ProcessPoolExecutor(nproc, mp_context=ctx, initializer=_init_worker, initargs=(nproc,)) as ex:
            # pass 1: segment, refine the pose, measure each wall's ground line (the camera height's error)
            poses, dz_views, seen_h = {}, {}, defaultdict(list)
            for k, f in enumerate(as_completed([ex.submit(_measure_job, *j) for j in jobs])):
                try:
                    iid, info, pose, dzs, hs = f.result()
                    self.align_log[iid] = info
                    poses[iid] = pose
                    dz_views[iid] = dzs
                    for key, h in hs.items():
                        seen_h[key].append(h)
                except Exception as exn:
                    log.exception("image job failed: %s", exn)
                if (k + 1) % 50 == 0:
                    log.info("measured: %d / %d", k + 1, len(jobs))
            self.height_fix = self._height_fix(dz_views)
            self.eave_delta = self._eave_deltas(seen_h)
            ed = lambda keys: {kk: self.eave_delta.get(kk[0], 0.0) for kk in keys}
            # pass 2: each view's walls on planes shifted along their normals (depth.sweep), for the real facade's plane
            for k, f in enumerate(as_completed([ex.submit(_sweep_job, i, p, keys, poses.get(i),
                                                          self.height_fix.get(i, 0.0), ed(keys))
                                                for i, p, keys in jobs if i in poses])):
                try:
                    f.result()
                except Exception as exn:
                    log.exception("sweep job failed: %s", exn)
                if (k + 1) % 100 == 0:
                    log.info("swept: %d / %d", k + 1, len(jobs))
            self._planes()
            # pass 3: rectify with the refined pose, the corrected camera height and each wall's plane
            for k, f in enumerate(as_completed([ex.submit(_rectify_job, i, p, keys, poses.get(i),
                                                          self.height_fix.get(i, 0.0),
                                                          {kk: self.wall_plane.get(kk, (0.0,))[0] for kk in keys},
                                                          ed(keys))
                                                for i, p, keys in jobs if i in poses])):
                try:
                    f.result()
                except Exception as exn:
                    log.exception("rectify job failed: %s", exn)
                if (k + 1) % 50 == 0:
                    log.info("rectified: %d / %d", k + 1, len(jobs))
        for iid, dz in self.height_fix.items():
            self.align_log.setdefault(iid, {})["height_fix_m"] = round(dz, 3)
        self._t("per_image", t0)

    def _planes(self):
        """Each wall's plane offset and its views' agreement (depth.agreement over its best MAX_VIEWS swept views):
        self.wall_plane[key] = (offset m, agreement, agreement on the footprint, pairs)."""
        from . import depth
        t0 = time.time()
        self.wall_plane = {}
        moved = 0
        for key, views in self.cands.items():
            b = self.blds[key[0]]
            stacks = []
            for v in views[: depth.MAX_VIEWS]:
                p = self.scratch / f"{b.bid}_{key[1]}_{v.image_id}_sweep.npz"
                if p.exists():
                    z = np.load(p)
                    stacks.append((z["g"], z["m"]))
            scores, pairs = depth.agreement(stacks)
            if scores is None:
                self.wall_plane[key] = (0.0, None, None, 0)
                continue
            off, agree, base = depth.choose(scores)
            moved += off != 0.0
            self.wall_plane[key] = (off, agree, base, pairs)
        log.info("planes: %d walls with agreeing views measured, %d moved off their footprint (%.1f s)",
                 sum(1 for v in self.wall_plane.values() if v[1] is not None), moved, time.time() - t0)

    def _eave_deltas(self, seen_h):
        """Per building (index): how much its eave should move (m) to match the photos' roof line: the median over its
        walls' views of (height seen - height drawn), for a flat-roofed building standing on the ground (a pitched
        roof's ridge is not its eave), measured in MIN_HEIGHT_VIEWS views or more, when it is off by EAVE_MIN_M or
        more; the building never under EAVE_FLOOR_M. The server applies it before it builds the building (facades.py),
        so the building takes its real height and the photos fit it."""
        per_b = defaultdict(list)
        for (bi, wi), hs in seen_h.items():
            b = self.blds[bi]
            w = b.walls[[x.index for x in b.walls].index(wi)]
            per_b[bi] += [h - w.height for h in hs]
        out = {}
        for bi, ds in per_b.items():
            b = self.blds[bi]
            if len(ds) < MIN_HEIGHT_VIEWS or b.meta.get("roof") != "flat" or b.meta.get("min_h", 0) > 0.5:
                continue
            d = float(np.median(ds))
            if abs(d) >= EAVE_MIN_M and b.eave_z + d - b.base_z >= EAVE_FLOOR_M:
                out[bi] = round(d, 2)
        log.info("heights: %d buildings measured, %d corrected (median change %+.1f m)", len(per_b), len(out),
                 float(np.median(list(out.values()))) if out else 0.0)
        return out

    def _height_fix(self, dz_views):
        """Per image: the camera height's correction (m, subtracted from its z), the median ground-line offset of its
        sequence's views (one rig, one height), else of its own, else 0; clipped to +-HEIGHT_FIX_MAX_M."""
        by_seq = defaultdict(list)
        for iid, dzs in dz_views.items():
            by_seq[self.cams[iid].meta.get("sequence")].extend(dzs)
        fix = {}
        self.seq_height_fix = {}
        for seq, vals in by_seq.items():
            if len(vals) >= MIN_DZ_VIEWS:
                self.seq_height_fix[seq] = float(np.clip(np.median(vals), -HEIGHT_FIX_MAX_M, HEIGHT_FIX_MAX_M))
        for iid, dzs in dz_views.items():
            seq = self.cams[iid].meta.get("sequence")
            if seq in self.seq_height_fix:
                fix[iid] = self.seq_height_fix[seq]
            elif len(dzs) >= 2:
                fix[iid] = float(np.clip(np.median(dzs), -HEIGHT_FIX_MAX_M, HEIGHT_FIX_MAX_M))
        log.info("camera height fixes by sequence (m): %s",
                 {str(k)[:8]: round(v, 2) for k, v in self.seq_height_fix.items()})
        return fix

    # --- 5 -----------------------------------------------------------------------------------------------------------
    def per_wall(self):
        t0 = time.time()
        self.results = {}       # (bi, wi) -> dict
        by_b = defaultdict(list)
        for key in self.cands:
            by_b[key[0]].append(key)
        for bi, keys in by_b.items():
            b = self.blds[bi]
            rgba_of = {}
            for key in keys:
                views, meta = [], []
                for v in self.cands[key]:
                    p = self.scratch / f"{b.bid}_{key[1]}_{v.image_id}.png"
                    if not p.exists():
                        continue
                    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    info = json.loads(p.with_suffix(".json").read_text())
                    rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
                    m = im[..., 3] > 127
                    if m.mean() < 0.05:
                        continue
                    dp = p.with_name(p.stem + "_d.png")
                    dens = compose.decode_density(cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)) if dp.exists() else None
                    views.append((rgb, m, dens))
                    meta.append((v, info))
                if not views:
                    self.skip("wall", f"{b.bid}/w{key[1]}", "no_usable_pixels")
                    continue
                # (the views laid on: the not too oblique ones, best first; an oblique view smears what it fills in)
                keep = [k_ for k_, (v, _i) in enumerate(meta) if v.angle_deg <= self.cfg.compose_max_angle_deg] \
                    or [0]
                views = [views[k_] for k_ in keep]
                meta = [meta[k_] for k_ in keep]
                rgba, share, src, inp = compose.compose(views, self.wall_texel[key])
                sky = [i.get("sky_top") for _v, i in meta if i.get("sky_top") is not None]
                res = {"valid_share": round(share, 3), "inpainted": round(inp, 3), "texel_m": self.wall_texel[key],
                       "sources": [{"image": v.image_id, "score": round(v.score, 3), "dist": round(v.dist, 1),
                                    "angle": round(v.angle_deg, 1), "texel_m": round(v.texel_m, 4),
                                    "usable": round(i.get("usable", 0), 3), "creator": self.cams[v.image_id].meta.get("creator"),
                                    "captured_at": self.cams[v.image_id].meta.get("captured_at")}
                                   for v, i in meta],
                       "sky_top": round(float(np.median(sky)), 3) if sky else None}
                plane = self.wall_plane.get(key, (0.0, None, None, 0))
                res.update(plane_offset_m=plane[0], agreement=None if plane[1] is None else round(plane[1], 3),
                           agreement_footprint=None if plane[2] is None else round(plane[2], 3), pairs=plane[3])
                res["detail"] = round(compose.detail(rgba, self.wall_texel[key]), 2)
                why = self._gate(meta, share, res)
                if why:
                    res["fallback"] = why
                    self.skip("wall", f"{b.bid}/w{key[1]}", why, share=round(share, 3),
                              best_angle=round(min(v.angle_deg for v, _i in meta), 1),
                              best_texel=round(min(v.texel_m for v, _i in meta), 3), agreement=res["agreement"],
                              sky_top=res["sky_top"])
                else:
                    rgba_of[key] = rgba
                self.results[key] = res
            if rgba_of:
                compose.normalize_building(rgba_of)
                compose.lift_building(rgba_of)
                d = self.cache / "buildings" / b.bid[1:3] / b.bid
                d.mkdir(parents=True, exist_ok=True)
                for key, rgba in rgba_of.items():
                    p = d / f"wall_{key[1]}.webp"
                    cv2.imwrite(str(p), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_WEBP_QUALITY, 90])
                    self.results[key]["file"] = str(p)
                    from . import windows
                    win, boxes = windows.detect(rgba, self.wall_texel[key])
                    if boxes:       # (night lights and glass: the server's emissive and roughness atlases)
                        cv2.imwrite(str(d / f"wall_{key[1]}_win.png"), win)
                        self.results[key]["windows"] = len(boxes)
                        self.results[key]["win_mask"] = f"wall_{key[1]}_win.png"
                    m = rgba[..., 3] > 127
                    if m.any():     # (the server's seam tint: facades.py)
                        self.results[key]["mean_rgb"] = [round(float(v) / 255, 4)
                                                         for v in rgba[..., :3][m].reshape(-1, 3).mean(0)]
        self._t("per_wall", t0)

    def _gate(self, meta, share, res):
        """Why a wall's texture is not good enough to show (None: it is): the quality gate (Phase 3). A wrong photo
        wall looks worse than the procedural one, so a wall is shown only when well seen: a view not too oblique and
        close enough, its views agreeing (where two or more could be compared), not drawn much taller than the real
        building, enough of it seen."""
        c = self.cfg
        if share < c.min_valid_share:
            return "low_valid_share"
        if min(v.angle_deg for v, _i in meta) > c.gate_angle_deg:
            return "too_oblique"
        if min(v.texel_m for v, _i in meta) > c.gate_texel_m:
            return "too_far"
        if res.get("agreement") is not None and res.get("pairs", 0) >= 3 and res["agreement"] < c.gate_agreement:
            return "views_disagree"
        if res.get("sky_top") is not None and res["sky_top"] > c.gate_sky_top:
            return "drawn_taller"
        if res.get("detail") is not None and res["detail"] < c.gate_detail and share < c.gate_detail_seen:
            return "blurry"
        return None

    # --- 6 -----------------------------------------------------------------------------------------------------------
    def roofs(self):
        t0 = time.time()
        self.roof_files = {}
        self.ortho = roofs.fetch(self.area, self.cache, self.cfg.roof_texel_m) if self.cfg.roofs else None
        if self.ortho is None:
            log.warning("no NAIP: roofs stay procedural")
            self._t("roofs", t0)
            return
        for bi, b in enumerate(self.blds):
            rgba, box = roofs.crop(self.ortho, b.ring, self.A.to_ll, self.cfg.roof_texel_m)
            d = self.cache / "buildings" / b.bid[1:3] / b.bid
            d.mkdir(parents=True, exist_ok=True)
            p = d / "roof.webp"
            cv2.imwrite(str(p), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_WEBP_QUALITY, 90])
            self.roof_files[bi] = (str(p), box)
        self._t("roofs", t0)

    # --- 7 -----------------------------------------------------------------------------------------------------------
    def write(self, preview_on=True):
        """Each building's facade.json (walls by their end points in lat / lon; the roof crop's corners), the cells'
        index (index.update: the server's lookup, facades.py), the coverage report and, with preview_on, the preview."""
        from . import index as indexmod
        from . import preview, report
        t0 = time.time()
        entries = []
        for bi, b in enumerate(self.blds):
            walls = []
            for w in b.walls:
                r = self.results.get((bi, w.index))
                la, lo = self.A.to_ll(np.array([w.a[0], w.b[0]]), np.array([w.a[1], w.b[1]]))
                walls.append({"index": w.index, "a_ll": [float(la[0]), float(lo[0])], "b_ll": [float(la[1]), float(lo[1])],
                              "length_m": round(w.length, 3), "z0": round(w.z0, 3),
                              "z1": round(w.z1 + getattr(self, "eave_delta", {}).get(bi, 0.0), 3),
                              **({"texture": Path(r["file"]).name} if r and r.get("file") else {}),
                              **({k: v for k, v in r.items() if k != "file"} if r else {})})
            d = self.cache / "buildings" / b.bid[1:3] / b.bid
            d.mkdir(parents=True, exist_ok=True)
            rf = self.roof_files.get(bi)
            roof = None
            if rf:
                x0, y1, t = rf[1]
                H, W = cv2.imread(rf[0], cv2.IMREAD_UNCHANGED).shape[:2]
                cla, clo = self.A.to_ll(np.array([x0, x0 + W * t, x0]), np.array([y1, y1, y1 - H * t]))
                roof = {"texture": "roof.webp", "size_px": [W, H], "texel_m": t, "source": self.ortho.source,
                        "corners_ll": [[float(cla[k]), float(clo[k])] for k in range(3)]}     # (top left, top right,
                                                                                               # bottom left: outer edges)
            textured = any("texture" in w for w in walls)
            area = float(abs(np.sum(b.ring[:, 0] * np.roll(b.ring[:, 1], -1) - np.roll(b.ring[:, 0], -1) * b.ring[:, 1])) / 2)
            rec = {"bid": b.bid, "engine": ENGINE_VERSION, "made_at": time.time(), "centroid_ll": b.centroid_ll,
                   "area_m2": round(area, 2), "base_z": b.base_z, "eave_z": b.eave_z, "meta": b.meta, "walls": walls,
                   "roof": roof, "imagery_version": self.imagery_version(bi),
                   "eave_delta_m": getattr(self, "eave_delta", {}).get(bi),
                   "licence": "CC BY-SA 4.0 (walls: Mapillary contributors, listed per wall); roofs: USDA NAIP, "
                              "public domain"}
            tmp = d / "facade.json.tmp"
            tmp.write_text(json.dumps(rec, indent=1))
            os.replace(tmp, d / "facade.json")
            entries.append({"bid": b.bid, "c": [round(b.centroid_ll[0], 7), round(b.centroid_ll[1], 7)],
                            "area": round(area, 2), "dir": f"buildings/{b.bid[1:3]}/{b.bid}", "textured": textured})
        indexmod.update(self.cache, entries, self.area["bbox"])
        self.coverage = report.coverage(self)
        report.write(self)
        if preview_on:
            preview.write(self)
        self._t("write", t0)

    def imagery_version(self, bi):
        """A hash of the engine's version and the images that could see the building (its walls' candidates): new
        uploads near it, or a new engine, make another."""
        import hashlib
        ids = sorted({v.image_id for (k, wi), vs in self.cands.items() if k == bi for v in vs})
        return hashlib.sha1(f"{ENGINE_VERSION}:{','.join(ids)}".encode()).hexdigest()[:16]

    def build(self, preview_on=True):
        self.load_buildings()
        self.load_images()
        self.candidates()
        self.per_image()
        self.per_wall()
        self.roofs()
        self.write(preview_on)
        if not self.cfg.extra.get("keep_views"):
            shutil.rmtree(self.scratch, ignore_errors=True)
        return self.coverage


def _init_worker(nproc):
    cv2.setNumThreads(1)
    _G["seg"] = None
    if _G.get("segment"):
        from .segment import Segmenter
        _G["seg"] = Segmenter(_G["cache"], threads=max(1, (os.cpu_count() or 2) // nproc))


def _load(iid, path):
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    cam = _G["cams"][iid].scaled(img.shape[1], img.shape[0])
    labels = _G["seg"].labels(iid, img, cam.kind == "spherical") if _G.get("seg") else None
    return img, cam, labels


def _wall(bi, wi):
    b = _G["blds"][bi]
    return b, b.walls[[x.index for x in b.walls].index(wi)]


def ground_line_dz(lab, valid, wall, probe, texel):
    """The wall's base as seen (lowest building label over ground) minus its modelled base, in m; None if unseen.
    lab, valid: the labels rectified on the wall extended probe m down (row 0 at its top)."""
    from .segment import GROUND, KEEP
    H = lab.shape[0]
    bld = np.isin(lab, KEEP) & valid
    cols = np.nonzero(bld.any(0))[0]
    zs = []
    for j in cols:
        r = int(np.nonzero(bld[:, j])[0].max())
        below = lab[r + 1:r + 4, j]
        if r + 1 >= H or not len(below) or not np.isin(below, GROUND).all():
            continue
        zs.append((H - 1 - r) * (wall.height + probe) / H - probe)     # (height of the base above the modelled base)
    if len(zs) < MIN_GROUND_COLS:
        return None
    return float(np.median(zs))


def wall_lines(lab, valid, zbot, ztop):
    """(ground z, top z, columns of each) of a wall's labels rectified over [zbot, ztop] (row 0 at ztop): the base
    as seen (the lowest building / wall label with ground under it) and the roof line (the highest with sky over it),
    medians over the columns that show them; None where too few do (MIN_GROUND_COLS)."""
    from .segment import GROUND, KEEP, SKY
    H = lab.shape[0]
    if H < 4:
        return None, None, 0, 0
    bld = np.isin(lab, KEEP) & valid
    zrow = lambda r: ztop - (r + 0.5) * (ztop - zbot) / H
    gz, tz = [], []
    for j in np.nonzero(bld.any(0))[0]:
        rows = np.nonzero(bld[:, j])[0]
        rb, rt = int(rows.max()), int(rows.min())
        below = lab[rb + 1:rb + 4, j]
        if rb + 1 < H and len(below) and np.isin(below, GROUND).all():
            gz.append(zrow(rb))
        above = lab[max(0, rt - 3):rt, j]
        if rt >= 3 and len(above) == 3 and (above == SKY).all():
            tz.append(zrow(rt))
    g = float(np.median(gz)) if len(gz) >= MIN_GROUND_COLS else None
    t = float(np.median(tz)) if len(tz) >= MIN_GROUND_COLS else None
    return g, t, len(gz), len(tz)


def _measure_job(iid, path, keys):
    """Pass 1 of image iid: segment, refine the pose, measure the ground line on each candidate wall. Returns
    (iid, align info, (R, C) of the refined pose, [dz of each wall where measured])."""
    blds, occ, cfg = _G["blds"], _G["occ"], _G["cfg"]
    img, cam, labels = _load(iid, path)
    info = {"kind": cam.kind, "walls": len(keys)}
    if cfg.refine:
        Xs, ws, As = [], [], []
        for bi, wi in keys:
            _b, w = _wall(bi, wi)
            X, wt = rectify.outline_points(w)
            thr = occ.column_thresholds(cam.C, X[:, :2], bi, w.index)
            keep = X[:, 2] >= thr
            Xs.append(X[keep])
            ws.append(wt[keep])
            Ap = rectify.area_points(w)
            As.append(Ap[Ap[:, 2] >= occ.column_thresholds(cam.C, Ap[:, :2], bi, w.index)])
        if Xs:
            cam, ainfo = align.refine(cam, np.concatenate(Xs), np.concatenate(ws), img, labels, np.concatenate(As))
            info["align"] = ainfo
    dzs, heights = [], {}
    if labels is not None:
        from dataclasses import replace
        for bi, wi in keys:
            _b, w = _wall(bi, wi)
            texel = max(_G["texel"][(bi, wi)], 0.05)
            up = max(TOP_PROBE_M, 0.6 * w.height)
            wx = replace(w, z0=w.z0 - GROUND_PROBE_M, z1=w.z1 + up)
            mx, my, valid, W, H = rectify.wall_maps(cam, wx, texel, occ, bi)
            if valid.mean() < 0.1:
                continue
            sx, sy = labels.shape[1] / img.shape[1], labels.shape[0] / img.shape[0]
            lab = cv2.remap(labels, mx * sx, my * sy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=255)
            gz, tz, _ng, _nt = wall_lines(lab, valid, wx.z0, wx.z1)
            if gz is not None:
                dzs.append(gz - w.z0)       # (the camera height's error: the base seen over the modelled one)
                if tz is not None and tz < wx.z1 - 0.3 * up:     # (a roof line short of the probe's top: real)
                    heights[(bi, wi)] = tz - gz     # (the wall's height as seen: camera height errors cancel)
    info["ground_dz"] = [round(d, 3) for d in dzs]
    info["heights"] = {f"{k[0]}/{k[1]}": round(v, 2) for k, v in heights.items()}
    return iid, info, (cam.R, cam.C), dzs, heights


def _sweep_job(iid, path, keys, pose, dz, eave=None):
    """Pass 2 of image iid: each candidate wall on the shifted planes (depth.sweep), saved for the per-wall vote."""
    from . import depth
    occ = _G["occ"]
    img, cam, labels = _load(iid, path)
    if pose is not None:
        cam = cam.with_pose(pose[0], np.asarray(pose[1]) - np.array([0.0, 0.0, dz]))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    for bi, wi in keys:
        b, w = _wall(bi, wi)
        w = _with_eave(w, (eave or {}).get((bi, wi), 0.0))
        g, m = depth.sweep(cam, gray, labels, w, occ, bi)
        if m.mean() < 0.02:
            continue
        np.savez_compressed(Path(_G["scratch"]) / f"{b.bid}_{wi}_{iid}_sweep.npz", g=g, m=m)


def _with_eave(w, d):
    if not d:
        return w
    from dataclasses import replace
    return replace(w, z1=w.z1 + d)


def _rectify_job(iid, path, keys, pose, dz, offsets=None, eave=None):
    """Pass 3 of image iid: every candidate wall rectified with the refined pose, the camera dz lower, on its plane
    (offsets: (bi, wi) -> m along its normal, depth._planes; the texture still covers the server's wall)."""
    from . import depth
    occ = _G["occ"]
    img, cam, labels = _load(iid, path)
    if pose is not None:
        cam = cam.with_pose(pose[0], np.asarray(pose[1]) - np.array([0.0, 0.0, dz]))
    for bi, wi in keys:
        b, w = _wall(bi, wi)
        w = _with_eave(w, (eave or {}).get((bi, wi), 0.0))
        off = (offsets or {}).get((bi, wi), 0.0)
        if off:
            w = depth.shifted(w, off)
        texel = _G["texel"][(bi, wi)]
        mx, my, valid, W, H = rectify.wall_maps(cam, w, texel, occ, bi)
        if valid.mean() < 0.05:
            continue
        rgb, ok, lab = rectify.rectify(img, mx, my, valid, labels)
        m = compose.refine_mask(rgb, compose.usable(ok, lab))
        out = np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (m * 255).astype(np.uint8)])
        p = Path(_G["scratch"]) / f"{b.bid}_{wi}_{iid}.png"
        cv2.imwrite(str(p), out)
        cv2.imwrite(str(p.with_name(p.stem + "_d.png")), compose.encode_density(compose.density_map(mx, my, ok)))
        p.with_suffix(".json").write_text(json.dumps({
            "usable": float(m.mean()), "seen": float(ok.mean()), "camera_dz": dz,
            "sky_top": compose.sky_share_top(lab, ok) if lab is not None else None}))
