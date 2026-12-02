"""Pose refinement: a camera's pose (Mapillary's SfM pose plus our height guess) is off by up to metres and degrees, so
the walls it sees are snapped onto the image's edges before rectification.

Per image: the vertical corners of every wall it is a candidate for are projected (eaves are left out: the heights are
predicted, and an eave line locked onto kerbs and lawns); their error is the mean distance (pixels of the downloaded
image, capped at CAP_PX) to the nearest image edge (Canny on a downscaled grey image, distance transform). Searched
coordinate-wise, coarse to fine: yaw and the centre's x, y. Pitch, roll and height stay Mapillary's SfM pose plus our
camera height: in the first Cherry Street run (2026-12-02) a six-parameter search moved pitch and roll by up to 3
degrees to fit lawn edges and trees, and the walls of the views it kept began a median 32 % of their height too low
(3.5 % for the views it did not keep). A result is kept when it lowers the error by at least MIN_GAIN, stays inside the
bounds, and (with labels) does not lower the share of the projected walls that is segmented as building (label_share).
"""
import math

import cv2
import numpy as np

from .camera import rodrigues

CAP_PX = 24.0
WORK_W = 1024                # edges found on the image downscaled to this width
FREE = (0, 3, 4)            # the parameters searched: yaw, x, y (of yaw, pitch, roll, x, y, z)
BOUNDS = (math.radians(2.5), 0.0, 0.0, 2.0, 2.0, 0.0)
STEPS = ((math.radians(0.8), 0, 0, 0.6, 0.6, 0),
         (math.radians(0.3), 0, 0, 0.25, 0.25, 0),
         (math.radians(0.1), 0, 0, 0.1, 0.1, 0))
MIN_GAIN = 0.12              # relative error drop needed to keep a refined pose
MIN_POINTS = 30               # (corner points: two 0.25 m columns per wall)


def edge_distance(img):
    """(distance transform (h, w) float32 in downscaled pixels, scale downscaled / original)."""
    h, w = img.shape[:2]
    k = min(1.0, WORK_W / w)
    small = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    med = float(np.median(g))
    e = cv2.Canny(g, int(max(10, 0.66 * med)), int(min(255, 1.33 * med + 20)))
    dt = cv2.distanceTransform(255 - e, cv2.DIST_L2, 3)
    return dt, k


def _pose(cam, p):
    dyaw, dpitch, droll, dx, dy, dz = p
    # (small rotations about the camera's own axes: yaw about its y (down), pitch about x (right), roll about z)
    Rd = rodrigues((dpitch, dyaw, droll))
    return cam.with_pose(Rd @ cam.R, cam.C + np.array([dx, dy, dz]))


def error(cam, X, w, dt, k):
    uv, ok = cam.project(X)
    if ok.sum() < MIN_POINTS:
        return float("inf"), int(ok.sum())
    u = np.clip(uv[ok, 0] * k, 0, dt.shape[1] - 1).astype(np.int32)
    v = np.clip(uv[ok, 1] * k, 0, dt.shape[0] - 1).astype(np.int32)
    d = np.minimum(dt[v, u] / k, CAP_PX)
    ww = w[ok]
    return float(np.sum(d * ww) / np.sum(ww)), int(ok.sum())


def label_share(cam, X, labels, keep=(2, 3)):
    """The share of the points X (visible wall texels) that land on pixels segmented as building / wall."""
    uv, ok = cam.project(X)
    if ok.sum() < 20 or labels is None:
        return None
    sx, sy = labels.shape[1] / cam.w, labels.shape[0] / cam.h
    u = np.clip((uv[ok, 0] * sx).astype(np.int32), 0, labels.shape[1] - 1)
    v = np.clip((uv[ok, 1] * sy).astype(np.int32), 0, labels.shape[0] - 1)
    return float(np.isin(labels[v, u], keep).mean())


def refine(cam, X, w, img, labels=None, area_pts=None):
    """(camera, info): the refined camera (or cam itself) and {before, after, kept, params, points, labels before /
    after}. area_pts: wall texel points (visible) for the label check."""
    dt, k = edge_distance(img)
    p = np.zeros(6)
    e0, n = error(cam, X, w, dt, k)
    info = {"before_px": e0, "points": n, "kept": False}
    if not math.isfinite(e0):
        info["after_px"] = e0
        info["why"] = "too few outline points in frame"
        return cam, info
    best = e0
    for steps in STEPS:
        improved = True
        rounds = 0
        while improved and rounds < 8:
            improved = False
            rounds += 1
            for i in FREE:
                for sgn in (1, -1):
                    q = p.copy()
                    q[i] += sgn * steps[i]
                    if abs(q[i]) > BOUNDS[i]:
                        continue
                    e, _ = error(_pose(cam, q), X, w, dt, k)
                    if e < best - 1e-6:
                        best, p, improved = e, q, True
                        break
    info["after_px"] = best
    info["params"] = [math.degrees(p[0]), math.degrees(p[1]), math.degrees(p[2]), p[3], p[4], p[5]]
    at_bound = any(abs(p[i]) >= BOUNDS[i] - 1e-9 for i in FREE)
    new = _pose(cam, p)
    lb = la = None
    if labels is not None and area_pts is not None and len(area_pts):
        lb, la = label_share(cam, area_pts, labels), label_share(new, area_pts, labels)
        info["label_share_before"], info["label_share_after"] = lb, la
    if best <= e0 * (1 - MIN_GAIN) and not at_bound and not (lb is not None and la is not None and la < lb - 0.01):
        info["kept"] = True
        return new, info
    info["why"] = ("at the search bounds" if at_bound else "no clear gain" if best > e0 * (1 - MIN_GAIN)
                   else "fewer building pixels")
    return cam, info
