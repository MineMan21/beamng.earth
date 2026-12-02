"""Cleanup of a wall's rectified views: masks, multi-image fill, inpainting, exposure across a building's walls.

compose(): the views best first; each one's usable texels (in frame, not hidden by a footprint, segmented as building
or wall) feathered at their edges and laid UNDER what is already there (best on top), its colour first matched to the
composite where they overlap (per-channel gains). Small holes left are inpainted (OpenCV Telea); large ones stay
transparent and count against the wall's valid share.
normalize_building(): every wall of a building scaled toward the building's median colour (gains clipped), so one
building does not change exposure at a corner.
"""
import cv2
import numpy as np

from .segment import KEEP, SKY

FEATHER_PX = 6
INPAINT_MAX_SHARE = 0.25        # inpaint the holes only while they are at most this share of the wall
INPAINT_MAX_BLOB = 0.06         # ... and no one hole is larger than this share
GAIN_CLIP = (0.6, 1.6)


def usable(valid, labels):
    """valid (in frame, unoccluded) and, with labels, segmented as a facade (building / wall)."""
    m = valid.copy()
    if labels is not None:
        m &= np.isin(labels, KEEP)
    return m


def sky_share_top(labels, valid, band=0.15):
    """The share of sky in the top band of a wall's rectified labels: the wall is drawn taller than it is."""
    if labels is None:
        return None
    h = labels.shape[0]
    top = labels[: max(1, int(h * band))]
    v = valid[: max(1, int(h * band))]
    if v.sum() < 10:
        return None
    return float((top[v] == SKY).mean())


def _feather(mask):
    if not mask.any():
        return mask.astype(np.float32)
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(d / FEATHER_PX, 0, 1).astype(np.float32)


def _gains(base, base_a, img, img_a):
    both = (base_a > 0.5) & (img_a > 0.5)
    if both.sum() < 200:
        return np.ones(3, np.float32)
    a = base[both].reshape(-1, 3).astype(np.float64)
    b = img[both].reshape(-1, 3).astype(np.float64)
    g = (np.median(a, 0) + 1) / (np.median(b, 0) + 1)
    return np.clip(g, *GAIN_CLIP).astype(np.float32)


def compose(views):
    """views: [(rgb uint8 (H, W, 3), usable mask (H, W) bool)] best first. Returns (rgba uint8, valid_share,
    sources: index of the view each texel came from (-1 none), inpainted share)."""
    H, W = views[0][0].shape[:2]
    acc = np.zeros((H, W, 3), np.float32)
    a_acc = np.zeros((H, W), np.float32)
    src = np.full((H, W), -1, np.int16)
    for k, (rgb, m) in enumerate(views):
        if not m.any():
            continue
        a = _feather(m)
        img = rgb.astype(np.float32)
        if k > 0:
            img = np.clip(img * _gains(acc / np.maximum(a_acc, 1e-6)[..., None], a_acc, img, a), 0, 255)
        w = a * (1 - a_acc)
        acc += img * w[..., None]
        src[(w > 0.25) & (src < 0)] = k
        a_acc += w
    out = acc / np.maximum(a_acc, 1e-6)[..., None]
    valid = a_acc > 0.5
    share = float(valid.mean())
    hole = ~valid
    inpainted = 0.0
    if hole.any() and hole.mean() <= INPAINT_MAX_SHARE:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), 8)
        big = stats[1:, cv2.CC_STAT_AREA].max() / hole.size if n > 1 else 0
        if big <= INPAINT_MAX_BLOB:
            img8 = np.clip(out, 0, 255).astype(np.uint8)
            out = cv2.inpaint(img8, hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
            inpainted = float(hole.mean())
            valid = np.ones_like(valid)
    if not valid.all() and valid.any():
        out = pull_push(out, valid)             # (holes left: the wall's own colours, smoothly; alpha keeps them)
    rgba = np.dstack([np.clip(out, 0, 255).astype(np.uint8), (valid * 255).astype(np.uint8)])
    return rgba, share, src, inpainted


def pull_push(img, valid):
    """img with its invalid texels filled from the valid ones by a pull-push pyramid (each level the valid texels'
    mean; filled coarse to fine): smooth colours that continue the wall, no hard edge, nothing invented."""
    levels = []
    c = img.astype(np.float32) * valid[..., None]
    w = valid.astype(np.float32)
    while True:
        levels.append((c, w))
        if min(c.shape[:2]) <= 2:
            break
        h2, w2 = (c.shape[0] + 1) // 2, (c.shape[1] + 1) // 2
        c = cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA)
        w = cv2.resize(w, (w2, h2), interpolation=cv2.INTER_AREA)
    fill = None
    for c, w in reversed(levels):
        mean = c / np.maximum(w, 1e-6)[..., None]
        if fill is None:
            fill = np.where(w[..., None] > 1e-6, mean, mean.reshape(-1, 3)[w.ravel() > 1e-6].mean(0)
                            if (w > 1e-6).any() else 128.0)
        else:
            up = cv2.resize(fill, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
            a = np.clip(w, 0, 1)[..., None]
            fill = mean * a + up * (1 - a)
    return np.where(valid[..., None], img, fill)


def normalize_building(walls_rgba):
    """{key: rgba} of one building -> the same with colours scaled toward the building's median (in place)."""
    stats = {}
    for k, im in walls_rgba.items():
        m = im[..., 3] > 127
        if m.sum() < 100:
            continue
        px = im[..., :3][m].astype(np.float64)
        lum = px.mean(1)
        sel = (lum > np.percentile(lum, 5)) & (lum < np.percentile(lum, 95))
        stats[k] = (np.median(px[sel], 0) if sel.any() else np.median(px, 0), int(m.sum()))
    if len(stats) < 2:
        return walls_rgba
    vals = np.array([v[0] for v in stats.values()])
    wts = np.array([v[1] for v in stats.values()], np.float64)
    order = np.argsort(vals.mean(1))
    cum = np.cumsum(wts[order]) / wts.sum()
    target = vals[order[np.searchsorted(cum, 0.5)]]
    for k, (med, _n) in stats.items():
        g = np.clip((target + 1) / (med + 1), 0.75, 1.33)
        g = 1 + 0.7 * (g - 1)               # (most of the way: lighting differs between real walls too)
        im = walls_rgba[k]
        im[..., :3] = np.clip(im[..., :3].astype(np.float32) * g, 0, 255).astype(np.uint8)
    return walls_rgba


TARGET_LUM = 105.0              # the building's median facade luminance lifted toward this at most (8-bit)
MAX_LIFT = 1.5


def lift_building(walls_rgba):
    """A gentle exposure lift of a building's walls (one gain for all, so they stay matched): shaded street-level
    photos came out darker than the game's lit facades. Never darkens."""
    px = [im[..., :3][im[..., 3] > 127] for im in walls_rgba.values()]
    px = [p for p in px if len(p)]
    if not px:
        return walls_rgba
    lum = float(np.median(np.concatenate(px).astype(np.float32).mean(1)))
    g = min(MAX_LIFT, max(1.0, TARGET_LUM / max(lum, 1.0)))
    if g > 1.01:
        for im in walls_rgba.values():
            x = im[..., :3].astype(np.float32) / 255.0
            # (a lift in gamma, not a plain gain: the highlights do not clip)
            im[..., :3] = np.clip(255.0 * x ** (1.0 / g ** 0.9), 0, 255).astype(np.uint8)
    return walls_rgba
