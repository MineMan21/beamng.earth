"""Pure geometry: occlusion by footprints, wall visibility and scoring, the wall's texel grid.

Occlusion is 2.5D: every building is its drawn ring extruded to its eave. A ray from the camera to a point on a wall is
blocked where it crosses another footprint edge (or one of the wall's own building's other edges) below that edge's top.
Along one column of a wall texture (a fixed s) the 2D crossings are the same for every height, so the column has one
threshold: points below it are hidden (column_thresholds).
"""
import math
from dataclasses import dataclass

import numpy as np


class Occluders:
    """Footprint edges of all buildings: A, B (E, 2), top z (E,), owner index (E,), edge index in its ring (E,)."""

    def __init__(self, buildings):
        A, B, top, own, idx = [], [], [], [], []
        for k, b in enumerate(buildings):
            r = b.ring
            n = len(r)
            for i in range(n):
                A.append(r[i])
                B.append(r[(i + 1) % n])
                top.append(b.eave_z)
                own.append(k)
                idx.append(i)
        self.A = np.asarray(A, np.float64).reshape(-1, 2)
        self.B = np.asarray(B, np.float64).reshape(-1, 2)
        self.top = np.asarray(top, np.float64)
        self.own = np.asarray(own, np.int64)
        self.idx = np.asarray(idx, np.int64)
        self.lo = np.minimum(self.A, self.B)
        self.hi = np.maximum(self.A, self.B)
        self.nring = np.bincount(self.own, minlength=len(buildings)) if len(self.own) else np.zeros(0, np.int64)

    def column_thresholds(self, cam, pts_xy, owner=None, edge=None):
        """For each target point (N, 2) on the ground plan: the height below which the point is hidden from cam (3,),
        -inf where nothing blocks. owner / edge: the wall's building and edge index (that edge and its two neighbours
        are left out: a ray to a wall point meets them at its own corners)."""
        P = np.asarray(pts_xy, np.float64).reshape(-1, 2)
        C = np.asarray(cam, np.float64)
        out = np.full(len(P), -np.inf)
        if not len(self.A) or not len(P):
            return out
        lo = np.minimum(P.min(0), C[:2]) - 0.01
        hi = np.maximum(P.max(0), C[:2]) + 0.01
        sel = np.all(self.hi >= lo, 1) & np.all(self.lo <= hi, 1)
        if owner is not None and edge is not None:
            n = int(self.nring[owner]) if owner < len(self.nring) else 0
            mine = self.own == owner
            near = (self.idx == edge) | (self.idx == (edge - 1) % max(n, 1)) | (self.idx == (edge + 1) % max(n, 1))
            sel &= ~(mine & near)
        if not sel.any():
            return out
        A, B, top = self.A[sel], self.B[sel], self.top[sel]
        d = P - C[:2]                                   # (N, 2) ray directions (to the point at u = 1)
        e = B - A                                       # (E, 2)
        den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]      # (N, E)
        w = A[None, :, :] - C[None, None, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
            v = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
            hit = (np.abs(den) > 1e-12) & (u > 1e-4) & (u < 1 - 1e-3) & (v >= 0) & (v <= 1)
            # (the ray's height at u is cz + (pz - cz) u; hidden where that is under top: pz < cz + (top - cz) / u)
            thr = np.where(hit, C[2] + (top[None, :] - C[2]) / np.where(hit, u, 1), -np.inf)
        return thr.max(1)


def wall_grid(wall, texel):
    """(W, H, s (W,), t (H,)): the texture's texel centres along the wall (s from a) and up from z0, row 0 at the top."""
    W = max(2, int(round(wall.length / texel)))
    H = max(2, int(round(wall.height / texel)))
    s = (np.arange(W) + 0.5) * wall.length / W
    t = wall.height - (np.arange(H) + 0.5) * wall.height / H
    return W, H, s, t


@dataclass
class View:
    """A camera's view of a wall (visibility, score) and why it was rejected (reason, or None)."""
    image_id: str
    score: float = 0.0
    dist: float = 0.0
    angle_deg: float = 0.0
    in_frame: float = 0.0
    unoccluded: float = 0.0
    texel_m: float = 0.0        # the finest texel this view supports at the wall's middle
    reason: str = None


def px_per_radian(cam):
    if cam.kind == "spherical":
        return cam.w / (2 * math.pi)
    return cam.f * max(cam.w, cam.h)


def assess(cam, wall, occ, owner, cfg, age_years=0.0, quality=None, samples=(9, 5)):
    """View of wall from cam: geometric checks, the in-frame and unoccluded shares of a samples grid, the score."""
    v = View(str(cam.meta.get("id")))
    mid = (wall.a + wall.b) / 2
    to_cam = cam.C[:2] - mid
    v.dist = float(np.hypot(*to_cam))
    front = float(np.dot(to_cam, wall.normal))
    if front <= 0.3:
        v.reason = "behind"
        return v
    # (closest distance to the segment: the walls longer than they are far are seen whole from close up)
    d = (wall.b - wall.a) / wall.length
    s_close = float(np.clip(np.dot(cam.C[:2] - wall.a, d), 0, wall.length))
    dmin = float(np.hypot(*(cam.C[:2] - (wall.a + d * s_close))))
    if dmin < cfg.min_dist_m or v.dist > cfg.max_dist_m + wall.length / 2:
        v.reason = "distance"
        return v
    v.angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, front / max(v.dist, 1e-9)))))
    if v.angle_deg > cfg.max_angle_deg:
        v.reason = "angle"
        return v
    ns, nt = samples
    s = (np.arange(ns) + 0.5) * wall.length / ns
    t = (np.arange(nt) + 0.5) * wall.height / nt
    S, Tt = np.meshgrid(s, t)
    X = wall.point(S, Tt)
    _uv, ok = cam.project(X)
    v.in_frame = float(ok.mean())
    if v.in_frame < 0.25:
        v.reason = "out_of_frame"
        return v
    thr = occ.column_thresholds(cam.C, wall.point(s, 0.0)[:, :2], owner, wall.index)
    vis = (X[..., 2] >= thr[None, :]) & ok
    v.unoccluded = float(vis.mean() / max(v.in_frame, 1e-9))
    if vis.mean() < 0.2:
        v.reason = "occluded"
        return v
    cosang = math.cos(math.radians(v.angle_deg))
    pxm = px_per_radian(cam) * cosang / max(v.dist, 1e-6)       # pixels per metre along the wall at its middle
    v.texel_m = 1.0 / max(pxm, 1e-9)
    res = min(1.0, cfg.texel_m / v.texel_m)
    age = math.exp(-max(age_years, 0.0) / 8.0)
    q = 1.0 if quality is None else 0.5 + 0.5 * float(quality)
    v.score = float(vis.mean() * (0.3 + 0.7 * cosang) * (0.35 + 0.65 * res) * age * q)
    return v
