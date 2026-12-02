"""Rectification: a wall's texel grid projected into an image and resampled to a front-on texture.

Every camera model is handled the same way: each texel centre (a world point on the wall) is projected by the
camera (camera.Camera.project: perspective, fisheye, spherical) and the image is sampled there (cv2.remap). For a 360
degree panorama this is the virtual perspective view aimed at the wall, taken in one step straight from the
equirectangular image (no intermediate crop, so no second resampling).
"""
import math

import cv2
import numpy as np

from .geometry import wall_grid


def wall_maps(cam, wall, texel, occ=None, owner=None):
    """(mapx, mapy, valid, W, H): float32 pixel maps of the wall's texels in cam's image, and where each is seen
    (in frame and not hidden behind a footprint)."""
    W, H, s, t = wall_grid(wall, texel)
    S, Tt = np.meshgrid(s, t)
    X = wall.point(S, Tt)
    uv, ok = cam.project(X)
    if occ is not None:
        thr = occ.column_thresholds(cam.C, wall.point(s, 0.0)[:, :2], owner, wall.index)
        ok &= X[..., 2] >= thr[None, :]
    mapx = np.where(ok, uv[..., 0], -1).astype(np.float32)
    mapy = np.where(ok, uv[..., 1], -1).astype(np.float32)
    return mapx, mapy, ok, W, H


def source_scale(mapx, mapy, valid):
    """Source pixels per texel (median over the valid texels): above ~1.5 the image is pre-blurred against aliasing."""
    if valid.sum() < 4:
        return 1.0
    dx = np.hypot(np.diff(mapx, axis=1), np.diff(mapy, axis=1))[valid[:, 1:] & valid[:, :-1]]
    dy = np.hypot(np.diff(mapx, axis=0), np.diff(mapy, axis=0))[valid[1:, :] & valid[:-1, :]]
    vals = np.concatenate([dx, dy])
    return float(np.median(vals)) if len(vals) else 1.0


def rectify(img, mapx, mapy, valid, labels=None):
    """(rgb (H, W, 3) uint8, valid (H, W) bool, labels (H, W) or None) of the wall from img (H0, W0, 3)."""
    k = source_scale(mapx, mapy, valid)
    src = img
    if k > 1.5:
        sigma = 0.45 * k
        src = cv2.GaussianBlur(img, (0, 0), sigma)
    out = cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lab = None
    if labels is not None:
        sx = labels.shape[1] / img.shape[1]
        sy = labels.shape[0] / img.shape[0]
        lab = cv2.remap(labels, mapx * sx, mapy * sy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=255)
    return out, valid.copy(), lab


def outline_points(wall, step=0.25, z_margin=0.3, eave_w=0.0):
    """World points along the wall's outline for alignment: its two vertical corners (weight 1) and, with eave_w, its
    eave (the eave height is predicted, often wrong: off by default). Returns (X (N, 3), w (N,))."""
    zs = np.arange(wall.z0 + z_margin, wall.z1 - 0.05, step)
    a = wall.point(0.0, zs - wall.z0)
    b = wall.point(wall.length, zs - wall.z0)
    ss = np.arange(step, wall.length - step / 2, step) if eave_w > 0 else np.zeros(0)
    e = wall.point(ss, wall.height).reshape(-1, 3)
    X = np.concatenate([a, b, e]).reshape(-1, 3)
    w = np.concatenate([np.ones(len(a) + len(b)), np.full(len(e), eave_w)])
    return X, w


def area_points(wall, n=(12, 6)):
    """A grid of world points over the wall (the label check of align.refine)."""
    s = (np.arange(n[0]) + 0.5) * wall.length / n[0]
    t = (np.arange(n[1]) + 0.5) * wall.height / n[1]
    S, T = np.meshgrid(s, t)
    return wall.point(S, T).reshape(-1, 3)
