"""Windows on a photo wall (Phase 3: night lights and glass): the dark, rectangular, window-sized parts of a facade.

A facade texture (rectified, cleaned) is darker in its windows than in its wall by day: glass shows the dark rooms
behind it, or the sky's reflection on its upper panes. Candidates: texels darker than DARK_SHARE of the wall's local
median (the median over WALL_WIN_M, so a dark brick wall is measured against itself), opened and closed at a tenth
of a window; the connected blobs of a window's size (WIN_W_M, WIN_H_M), filled enough of their box (MIN_FILL), not
lying on the wall's bottom edge (a shadow, a dark plinth), each replaced by its box. The mask is the server's night
glow (about half lit, each window its own, facades.py) and its glass (smooth: roughness).
"""
import cv2
import numpy as np

DARK_SHARE = 0.72
WALL_WIN_M = 3.0
WIN_W_M = (0.45, 4.5)
WIN_H_M = (0.6, 3.2)
MIN_FILL = 0.55
MIN_ABOVE_GROUND_M = 0.25


def detect(rgba, texel_m):
    """(mask uint8 (H, W) 255 in windows, [(x0, y0, x1, y1)] boxes in texels) of a wall texture (RGBA, alpha the
    texels seen; unseen ones are never windows)."""
    H, W = rgba.shape[:2]
    rgb = rgba[..., :3].astype(np.float32)
    seen = rgba[..., 3] > 127 if rgba.shape[2] == 4 else np.ones((H, W), bool)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    k = max(3, int(round(WALL_WIN_M / texel_m)) | 1)
    # (a local median by a large blur of a light-biased image: windows are under half the area, the wall wins)
    v = seen.astype(np.float32)
    local = cv2.GaussianBlur(lum * v, (0, 0), k / 3) / np.maximum(cv2.GaussianBlur(v, (0, 0), k / 3), 1e-3)
    dark = (lum < DARK_SHARE * local) & seen
    m = max(1, int(round(0.08 / texel_m)))
    ker = np.ones((2 * m + 1, 2 * m + 1), np.uint8)
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, ker)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = np.zeros((H, W), np.uint8)
    boxes = []
    bottom = H - int(round(MIN_ABOVE_GROUND_M / texel_m))
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        wm, hm = w * texel_m, h * texel_m
        if not (WIN_W_M[0] <= wm <= WIN_W_M[1] and WIN_H_M[0] <= hm <= WIN_H_M[1]):
            continue
        if area / float(w * h) < MIN_FILL or y + h >= bottom:
            continue
        out[y:y + h, x:x + w] = 255
        boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return out, boxes
