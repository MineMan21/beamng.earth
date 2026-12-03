"""The real facade's plane, and whether a wall's views agree (Phase 3: the user's drive, 2026-12-03: "places just look
weird"; Hillcrest's walls came out skewed and smeared).

A wall is drawn on the server's footprint edge, but the real facade can stand in front of or behind it (a footprint
from another source, a setback, an awning line). Rectified on the wrong plane, each view smears its content sideways by
its own parallax, so the views disagree and an oblique one shows the facade skewed. Plane sweep: each view of the wall
is rendered on planes shifted along the wall's normal (OFFSETS), coarsely (SWEEP_TEXEL); where the views agree best
(the mean normalized cross-correlation of their high-passed images, pairwise, over the texels both see as building),
there is the facade. Its agreement is also the wall's confidence: views that agree nowhere mean a bad pose, a wrong
footprint or a moving occluder, and the wall keeps its procedural look (pipeline.per_wall's gate).
"""
from dataclasses import replace

import cv2
import numpy as np

from . import rectify
from .segment import KEEP

OFFSETS = np.round(np.arange(-2.5, 2.51, 0.5), 2)     # m along the wall's outward normal (+: in front of the footprint)
SWEEP_TEXEL = 0.1
MIN_OVERLAP = 300           # texels two views must both see for their pair to count
MIN_GAIN = 0.08             # a shifted plane is taken only when it agrees this much better than the footprint's
MIN_AGREE = 0.2             # ... and at least this well
MAX_VIEWS = 5               # the best scored views that vote


def shifted(wall, d):
    n = np.array([wall.normal[0], wall.normal[1]])
    return replace(wall, a=wall.a + n * d, b=wall.b + n * d)


def sweep(cam, gray, labels, wall, occ, owner):
    """(stack (k, H, W) uint8, masks (k, H, W) bool) of the wall on each offset plane, as this view sees it."""
    imgs, masks = [], []
    for d in OFFSETS:
        w = shifted(wall, float(d))
        mx, my, valid, W, H = rectify.wall_maps(cam, w, SWEEP_TEXEL, occ, owner)
        g = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = valid.copy()
        if labels is not None:
            sx, sy = labels.shape[1] / gray.shape[1], labels.shape[0] / gray.shape[0]
            lab = cv2.remap(labels, mx * sx, my * sy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=255)
            m &= np.isin(lab, KEEP)
        imgs.append(g)
        masks.append(m)
    return np.stack(imgs), np.stack(masks)


def _highpass(g):
    f = g.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), 2.0)


def _ncc(a, b, m):
    if m.sum() < MIN_OVERLAP:
        return None
    x, y = a[m], b[m]
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-6 else None


def agreement(stacks):
    """stacks: [(imgs, masks)] of the views (same wall, same grid). Returns (scores per offset (k,) or None, pairs
    counted at the best offset)."""
    if len(stacks) < 2:
        return None, 0
    hp = [np.stack([_highpass(g) for g in imgs]) for imgs, _m in stacks]
    k = len(OFFSETS)
    scores = np.full(k, np.nan)
    npairs = np.zeros(k, int)
    for o in range(k):
        vals = []
        for i in range(len(stacks)):
            for j in range(i + 1, len(stacks)):
                v = _ncc(hp[i][o], hp[j][o], stacks[i][1][o] & stacks[j][1][o])
                if v is not None:
                    vals.append(v)
        if vals:
            scores[o] = float(np.mean(vals))
            npairs[o] = len(vals)
    if np.all(np.isnan(scores)):
        return None, 0
    return scores, int(npairs[int(np.nanargmax(scores))])


def choose(scores):
    """(offset m, agreement there, agreement on the footprint's plane): the best plane, unless it is not clearly
    better than the footprint's, does not agree well (MIN_AGREE), or is not a peak inside the swept range (the first
    Cherry Street run: 141 of 652 walls "best" at exactly +-2.5 m, the range's edges, where fewer texels overlap and
    noise wins)."""
    z = int(np.argmin(np.abs(OFFSETS)))
    base = float(scores[z]) if np.isfinite(scores[z]) else -1.0
    sc = np.where(np.isfinite(scores), scores, -np.inf)
    b = int(np.argmax(sc))
    inner = 0 < b < len(sc) - 1 and sc[b] >= sc[b - 1] and sc[b] >= sc[b + 1]
    if b != z and (not inner or sc[b] < base + MIN_GAIN or sc[b] < MIN_AGREE):
        b = z
    return float(OFFSETS[b]), float(sc[b]) if np.isfinite(sc[b]) else base, base
