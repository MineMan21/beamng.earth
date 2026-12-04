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


DENSITY_POWER = 4.0             # a view's weight grows with its texel density to this power (the sharpest wins)
REGION_PX = 40.0                # ... smoothed over this many texels: each region one photo
RANK_LEAN = 0.6                 # ... and each rank down the scores this much less (a clearly sharper view still wins)
SEAM_PX = 2.5                   # the seams between two regions' photos softened over this


def encode_density(d):
    """Source pixels per texel (linear) as uint8 (64 + 32 log2): 1/4 .. 128 px."""
    return np.clip(np.round(64 + 32 * np.log2(np.maximum(d, 1e-3))), 0, 255).astype(np.uint8)


def decode_density(u8):
    return np.exp2((u8.astype(np.float32) - 64) / 32)


def density_map(mapx, mapy, valid):
    """Per texel: how many source pixels (linear) it takes from the image (sqrt of the map's Jacobian's area)."""
    gx_x, gx_y = np.gradient(mapx.astype(np.float32), axis=1), np.gradient(mapx.astype(np.float32), axis=0)
    gy_x, gy_y = np.gradient(mapy.astype(np.float32), axis=1), np.gradient(mapy.astype(np.float32), axis=0)
    d = np.sqrt(np.abs(gx_x * gy_y - gx_y * gy_x))
    d[~valid] = 0
    return d


def refine_mask(rgb, mask, r=6, eps=1e-3):
    """The facade mask snapped to the image's own edges: a guided filter (He et al. 2010) of the mask with the image's
    grey as its guide, thresholded at a half. The segmentation's labels come at a quarter of its input's resolution,
    upsampled: blocks of up to 8 source pixels at the mask's edges (the user's drive, 2026-12-03: blocky patches)."""
    if not mask.any() or mask.all():
        return mask
    I = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = mask.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.blur(I, k), cv2.blur(p, k)
    cov = cv2.blur(I * p, k) - mI * mp
    var = cv2.blur(I * I, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    q = cv2.blur(a, k) * I + cv2.blur(b, k)
    out = q > 0.5
    # (never wider than the segmentation by more than r: a guide's edge far off is not the mask's)
    near = cv2.dilate(mask.astype(np.uint8), np.ones(k, np.uint8)).astype(bool)
    return out & near


def compose(views, texel_m=0.05):
    """views: [(rgb uint8 (H, W, 3), usable mask (H, W) bool[, density (H, W) float])] best first. Every view's colours
    matched to the best one's where they overlap (per-channel gains), then blended texel by texel with weights that
    grow with its feathered mask and its texel density to DENSITY_POWER: each part of a wall comes from the view that
    sees it sharpest (a long wall's near end from one photo, its far end from another), not one view laid over all.
    Returns (rgba uint8, valid_share, sources: index of the view with the most weight (-1 none), filled share)."""
    H, W = views[0][0].shape[:2]
    imgs, ws, masks = [], [], []
    ref, ref_a = None, None
    for k, v in enumerate(views):
        rgb, m = v[0], v[1]
        dens = v[2] if len(v) > 2 and v[2] is not None else np.ones((H, W), np.float32)
        if not m.any():
            continue
        a = _feather(m)
        img = rgb.astype(np.float32)
        if ref is None:
            ref, ref_a = img, a
        else:
            img = np.clip(img * _gains(ref, ref_a, img, a), 0, 255)
        # (a region's photo: the sharpest there, smoothed over REGION_PX so the choice is a region's, not a texel's,
        # leaning to the best scored one (RANK_LEAN a rank): texel-wise blending doubled what two photos placed a
        # few centimetres apart, the user's drive 2026-12-03 follow-up: "Mon Amie" written twice)
        w = (m.astype(np.float32) * np.power(np.maximum(dens, 1e-3), DENSITY_POWER)) * (RANK_LEAN ** k)
        w = cv2.GaussianBlur(w, (0, 0), REGION_PX)
        imgs.append(img)
        ws.append(np.where(m, w, 0.0))
        masks.append((m, a))
    if not imgs:
        return np.zeros((H, W, 4), np.uint8), 0.0, np.full((H, W), -1, np.int16), 0.0
    W_ = np.stack(ws)
    win = np.argmax(W_, 0)
    anyv = W_.max(0) > 0
    # (each view over the region it won, its edge softened over SEAM_PX, only where it sees the facade)
    alphas = [cv2.GaussianBlur(((win == k) & anyv).astype(np.float32), (0, 0), SEAM_PX) * (m_a[1] > 0)
              for k, m_a in enumerate(masks)]
    asum = np.sum(alphas, 0)
    out = np.sum([i * al[..., None] for i, al in zip(imgs, alphas)], 0) / np.maximum(asum, 1e-6)[..., None]
    cover = np.max([_feather(v[1]) for v in views if v[1].any()], 0)
    valid = cover > 0.5
    src = np.where(valid, win, -1).astype(np.int16)
    share = float(valid.mean())
    filled = 0.0
    if not valid.all():
        out, filled = fill_holes(out, valid, texel_m)
    out = delight(out, valid, texel_m)
    rgba = np.dstack([np.clip(out, 0, 255).astype(np.uint8), (valid * 255).astype(np.uint8)])
    return rgba, share, src, filled


def _period(profile, lo, hi):
    """The strongest repeat of a 1-D profile between lo and hi samples (its normalized autocorrelation's peak), or
    (None, 0)."""
    x = profile - profile.mean()
    n = len(x)
    if n < 2 * lo + 4 or not np.any(x):
        return None, 0.0
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / max(ac[0], 1e-9)
    hi = min(hi, n // 2)
    if hi <= lo:
        return None, 0.0
    k = int(np.argmax(ac[lo:hi])) + lo
    return k, float(ac[k])


def fill_holes(img, valid, texel_m=0.05):
    """img's invalid texels filled, best first: from the same facade one or more of its repeats away (window bays
    along a floor, floors up a wall: the autocorrelation of its edges, PERIOD_MIN_CORR), then small holes inpainted
    (OpenCV Telea), the rest pull-push (the wall's own colours, smooth). Returns (img, the share filled)."""
    out = img.copy()
    have = valid.copy()
    H, W = valid.shape
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) * valid
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)) * valid
    t = max(texel_m, 1e-3)
    # (window bays along a floor: 1.2-12 m; floors up a wall: 2.5-6 m)
    for axis, prof, size, lo, hi in ((1, gx.sum(0) / np.maximum(valid.sum(0), 1), W, 1.2 / t, 12.0 / t),
                                     (0, gy.sum(1) / np.maximum(valid.sum(1), 1), H, 2.5 / t, 6.0 / t)):
        p, c = _period(prof, max(4, int(lo)), int(hi) + 1)
        if p is None or c < PERIOD_MIN_CORR:
            continue
        # (only the holes narrower than PERIOD_MAX_GAP repeats along this axis: wider ones copied a misfit stripe)
        hole_ = (~have).astype(np.uint8)
        run = cv2.distanceTransform(hole_, cv2.DIST_L1, 3) if axis == 1 else cv2.distanceTransform(hole_, cv2.DIST_L1, 3)
        narrow = run <= PERIOD_MAX_GAP * p / 2
        for kk in (1, -1, 2, -2):
            sh = kk * p
            if abs(sh) >= size:
                continue
            src = np.roll(out, sh, axis=axis)
            src_ok = np.roll(have, sh, axis=axis)
            # (no wrap-around: the rolled-in edge is not the facade's)
            if axis == 1:
                if sh > 0:
                    src_ok[:, :sh] = False
                else:
                    src_ok[:, sh:] = False
            else:
                if sh > 0:
                    src_ok[:sh] = False
                else:
                    src_ok[sh:] = False
            take = ~have & src_ok & narrow
            if take.any():
                out[take] = src[take]
                have |= take
        if have.all():
            break
    hole = ~have
    if hole.any() and hole.mean() <= INPAINT_MAX_SHARE:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), 8)
        small = np.zeros_like(hole)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] / hole.size <= INPAINT_MAX_BLOB:
                small |= lab == i
        if small.any():
            out = cv2.inpaint(np.clip(out, 0, 255).astype(np.uint8), small.astype(np.uint8) * 255, 5,
                              cv2.INPAINT_TELEA).astype(np.float32)
            have |= small
    if not have.all() and have.any():
        out = pull_push(out, have)
    # (the seams of what was filled softened a little)
    seam = cv2.dilate((~valid).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & \
        cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if seam.any():
        bl = cv2.GaussianBlur(out, (0, 0), 1.2)
        out[seam] = bl[seam]
    return out, float((~valid).mean())


PERIOD_MIN_CORR = 0.5
PERIOD_MAX_GAP = 1.5           # a hole wider than this many repeats is not filled by copying


DELIGHT_SIGMA_M = 1.5           # the lighting's scale: smoother than a window, rougher than a whole wall
DELIGHT_STRENGTH = 0.4
DELIGHT_CLIP = (0.65, 1.7)


def delight(img, valid, texel_m=None):
    """Large-scale light taken out of a facade: its luminance divided by its own low-pass (over the valid texels,
    normalized convolution) toward the wall's median, DELIGHT_STRENGTH of the way: tree shadows, a sunlit end and a
    shaded one even out; windows, bricks and paint edges (smaller than DELIGHT_SIGMA_M) stay. The game lights the
    wall itself."""
    if not valid.any():
        return img
    lum = img.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    texel = texel_m or 0.05
    sig = max(2.0, DELIGHT_SIGMA_M / texel)
    v = valid.astype(np.float32)
    low = cv2.GaussianBlur(lum * v, (0, 0), sig) / np.maximum(cv2.GaussianBlur(v, (0, 0), sig), 1e-3)
    target = float(np.median(lum[valid]))
    gain = np.clip((target / np.maximum(low, 1.0)) ** DELIGHT_STRENGTH, *DELIGHT_CLIP)
    return np.clip(img * gain[..., None], 0, 255)


def detail(rgba, texel_m):
    """A wall texture's fine detail, comparable across texel sizes: the mean absolute high-pass (about 10 cm) of its
    seen texels, resampled to 2.5 cm. Plain walls and blurred or filled ones score low (pipeline._gate: low detail
    and little seen is a smear)."""
    a = rgba[..., 3] > 127 if rgba.shape[2] == 4 else np.ones(rgba.shape[:2], bool)
    if not a.any():
        return 0.0
    g = cv2.cvtColor(np.ascontiguousarray(rgba[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = max(texel_m, 1e-3) / 0.025
    g2 = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    a2 = cv2.resize(a.astype(np.uint8), (g2.shape[1], g2.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    hp = g2 - cv2.GaussianBlur(g2, (0, 0), 4)
    return float(np.abs(hp[a2]).mean()) if a2.any() else 0.0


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
