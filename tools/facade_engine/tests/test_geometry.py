"""Pure geometry of the facade engine: camera projection (perspective, fisheye, spherical), wall quads, visibility,
occlusion and rectification. Run: cd tools && python -m pytest facade_engine/tests -q"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from facade_engine.camera import Camera, look_rotation, rodrigues, rot_to_axis_angle
from facade_engine.config import Settings
from facade_engine.geometry import Occluders, assess, wall_grid
from facade_engine.rectify import rectify, wall_maps
from facade_engine.server_bridge import Wall


def make_wall(a, b, z0=0.0, z1=6.0, index=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    d = (b - a) / L
    return Wall(index, a, b, z0, z1, L, np.array([d[1], -d[0]]))


def make_bld(ring, eave):
    return SimpleNamespace(ring=np.asarray(ring, float), eave_z=eave)


def cam_at(kind, C, look_at, w=2000, h=1000, params=(0.8, 0.0, 0.0)):
    R = look_rotation(np.asarray(look_at, float) - np.asarray(C, float))
    return Camera(kind, w, h, params if kind != "spherical" else (), R, C, meta={"id": "t"})


# --- rotations ------------------------------------------------------------------------------------------------------

def test_rodrigues_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        v = rng.normal(size=3)
        v *= rng.uniform(0.01, 3.0) / np.linalg.norm(v)
        R = rodrigues(v)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(rodrigues(rot_to_axis_angle(R)), R, atol=1e-9)


def test_look_rotation_axes():
    R = look_rotation((0.0, 1.0, 0.0))            # looking north
    assert np.allclose(R[2], (0, 1, 0))           # camera z = forward
    assert np.allclose(R[0], (1, 0, 0))           # camera x = right = east
    assert np.allclose(R[1], (0, 0, -1))          # camera y = down
    c = Camera("perspective", 100, 100, (1, 0, 0), R, (0, 0, 0))
    assert math.isclose(c.heading_deg(), 0.0, abs_tol=1e-9)


def test_mapillary_style_rotation_heading():
    # computed_rotation of a level camera facing east (heading 90): forward (1, 0, 0)
    R = look_rotation((1.0, 0.0, 0.0))
    c = Camera("perspective", 100, 100, (1, 0, 0), rodrigues(rot_to_axis_angle(R)), (0, 0, 0))
    assert math.isclose(c.heading_deg(), 90.0, abs_tol=1e-6)


# --- projection -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["perspective", "fisheye", "spherical"])
def test_centre_projects_to_image_centre(kind):
    c = cam_at(kind, (0, 0, 2), (0, 10, 2))
    uv, ok = c.project(np.array([[0.0, 10.0, 2.0]]))
    assert ok[0]
    assert np.allclose(uv[0], ((c.w - 1) / 2, (c.h - 1) / 2), atol=1e-6)


@pytest.mark.parametrize("kind,params", [("perspective", (0.8, -0.05, 0.01)), ("perspective", (1.1, 0.0, 0.0)),
                                         ("fisheye", (0.5, 0.02, -0.01)), ("spherical", ())])
def test_bearing_inverts_project(kind, params):
    c = cam_at(kind, (1, 2, 2), (5, 12, 3), params=params)
    rng = np.random.default_rng(2)
    X = np.c_[rng.uniform(-4, 10, 200), rng.uniform(8, 20, 200), rng.uniform(0, 8, 200)]
    uv, ok = c.project(X)
    assert ok.sum() > 50
    b = c.bearing(uv[ok])
    d = X[ok] - c.C
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert np.allclose(b, d, atol=1e-6)


def test_perspective_pinhole_numbers():
    # f = 1 (normalised by max(w, h) = 1000): a point 1 m right at 10 m lands 100 px right of the centre
    c = cam_at("perspective", (0, 0, 0), (0, 10, 0), w=1000, h=500, params=(1.0, 0.0, 0.0))
    uv, ok = c.project(np.array([[1.0, 10.0, 0.0], [0.0, 10.0, 1.0]]))
    assert ok.all()
    assert np.allclose(uv[0], (499.5 + 100, 249.5))
    assert np.allclose(uv[1], (499.5, 249.5 - 100))     # up in the world is up (smaller v) in the image


def test_spherical_numbers():
    c = cam_at("spherical", (0, 0, 0), (0, 10, 0), w=2048, h=1024)
    # 90 degrees to the right (east): a quarter of the width right of the centre
    uv, ok = c.project(np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 10.0], [0.0, -10.0, 0.0]]))
    assert ok.all()
    assert np.allclose(uv[0], (1023.5 + 512, 511.5))
    assert np.allclose(uv[1], (1023.5, 511.5 - 256))    # 45 degrees up: a quarter of the height up
    assert np.isclose(abs(uv[2][0] - 1023.5), 1024)    # behind: the left / right edge


def test_perspective_rejects_behind():
    c = cam_at("perspective", (0, 0, 0), (0, 10, 0))
    _uv, ok = c.project(np.array([[0.0, -10.0, 0.0]]))
    assert not ok[0]


# --- walls ----------------------------------------------------------------------------------------------------------

def test_wall_normal_points_out_of_ccw_ring():
    ring = np.array([(0, 0), (10, 0), (10, 8), (0, 8)], float)     # counter-clockwise
    w = make_wall(ring[0], ring[1])                                 # the south wall
    assert np.allclose(w.normal, (0, -1))
    p = w.point([0.0, 10.0], [0.0, 6.0])
    assert np.allclose(p, [(0, 0, 0), (10, 0, 6)])


def test_wall_grid_texel_centres():
    w = make_wall((0, 0), (8, 0), 0.0, 4.0)
    W, H, s, t = wall_grid(w, 0.5)
    assert (W, H) == (16, 8)
    assert np.isclose(s[0], 0.25) and np.isclose(s[-1], 7.75)
    assert np.isclose(t[0], 3.75) and np.isclose(t[-1], 0.25)      # row 0 at the top


# --- occlusion and visibility ---------------------------------------------------------------------------------------

def test_occlusion_threshold_by_height():
    # a 4 m high block between the camera (y = -20, z = 2) and a wall at y = 0
    occ = Occluders([make_bld([(-5, -12), (5, -12), (5, -8), (-5, -8)], 4.0)])
    thr = occ.column_thresholds((0, -20, 2), np.array([[0.0, 0.0], [20.0, 0.0]]))
    # first crossing at y = -12 (u = 8/20): hidden below 2 + (4 - 2) / 0.4 = 7 m; the far column is clear
    assert np.isclose(thr[0], 7.0)
    assert thr[1] == -np.inf


def test_own_corner_edges_ignored():
    ring = [(0, 0), (10, 0), (10, 8), (0, 8)]
    occ = Occluders([make_bld(ring, 6.0)])
    # the camera south of the south wall: the wall's own edge and its neighbours do not hide it
    thr = occ.column_thresholds((5, -10, 2), np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]), owner=0, edge=0)
    assert np.all(thr == -np.inf)


def test_assess_front_back_and_occluded():
    cfg = Settings()
    w = make_wall((0, 0), (10, 0), 0.0, 6.0)        # facing south (-y)
    occ = Occluders([])
    front = assess(cam_at("spherical", (5, -15, 2), (5, 0, 2)), w, occ, None, cfg)
    assert front.reason is None and front.score > 0 and front.angle_deg < 1
    back = assess(cam_at("spherical", (5, 15, 2), (5, 0, 2)), w, occ, None, cfg)
    assert back.reason == "behind"
    far = assess(cam_at("spherical", (5, -200, 2), (5, 0, 2)), w, occ, None, cfg)
    assert far.reason == "distance"
    wall_block = Occluders([make_bld([(-20, -8), (30, -8), (30, -6), (-20, -6)], 20.0)])
    hid = assess(cam_at("spherical", (5, -15, 2), (5, 0, 2)), w, wall_block, None, cfg)
    assert hid.reason == "occluded"


def test_assess_prefers_front_on():
    cfg = Settings()
    w = make_wall((0, 0), (10, 0), 0.0, 6.0)
    occ = Occluders([])
    a = assess(cam_at("spherical", (5, -15, 2), (5, 0, 2)), w, occ, None, cfg)
    b = assess(cam_at("spherical", (25, -12, 2), (5, 0, 2)), w, occ, None, cfg)
    assert a.score > b.score


# --- rectification --------------------------------------------------------------------------------------------------

def _checker_wall_image(cam, wall, cell=1.0):
    """A synthetic photo of a wall painted with a 1 m checkerboard (ray-traced per pixel)."""
    H, W = cam.h, cam.w
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    rays = cam.bearing(np.stack([uu, vv], -1))
    # intersect with the wall's plane: n . (C + l r - a) = 0
    n = np.array([wall.normal[0], wall.normal[1], 0.0])
    a = np.array([wall.a[0], wall.a[1], wall.z0])
    den = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = ((a - cam.C) @ n) / den
    P = cam.C + rays * lam[..., None]
    d = np.array([*((wall.b - wall.a) / wall.length), 0.0])
    s = (P - a) @ d
    t = P[..., 2] - wall.z0
    inside = (lam > 0) & (s >= 0) & (s <= wall.length) & (t >= 0) & (t <= wall.height)
    chk = ((np.floor(s / cell) + np.floor(t / cell)) % 2 == 0)
    img = np.full((H, W, 3), 60, np.uint8)
    img[inside & chk] = 230
    img[inside & ~chk] = 20
    return img


@pytest.mark.parametrize("kind,params", [("perspective", (0.7, -0.03, 0.0)), ("fisheye", (0.45, 0.01, 0.0)),
                                         ("spherical", ())])
def test_rectify_recovers_checkerboard(kind, params):
    w = make_wall((0, 0), (8, 0), 0.0, 4.0)
    cam = cam_at(kind, (2.5, -9, 1.7), (4, 0, 2), w=1200, h=900 if kind != "spherical" else 600, params=params)
    img = _checker_wall_image(cam, w)
    texel = 0.1
    mx, my, valid, W, H = wall_maps(cam, w, texel)
    assert valid.mean() > 0.95
    rgb, ok, _ = rectify(img, mx, my, valid)
    W_, H_, s, t = wall_grid(w, texel)
    S, T = np.meshgrid(s, t)
    want = ((np.floor(S) + np.floor(T)) % 2 == 0)
    got = rgb[..., 0] > 125
    # (away from the cell borders, where resampling blurs)
    core = (np.abs(S - np.round(S)) > 0.12) & (np.abs(T - np.round(T)) > 0.12) & ok
    assert (got[core] == want[core]).mean() > 0.99


# --- alignment ------------------------------------------------------------------------------------------------------

def test_refine_recovers_a_perturbed_pose():
    from facade_engine import align
    from facade_engine.rectify import outline_points
    w = make_wall((0, 0), (12, 0), 0.0, 7.0)
    true = cam_at("spherical", (6, -14, 2.0), (6, 0, 3), w=2048, h=1024)
    img = _checker_wall_image(true, w, cell=3.0)
    # (yaw and the horizontal position: what align searches; pitch, roll and height are left to the SfM pose)
    off = true.with_pose(rodrigues((0.0, math.radians(1.5), 0.0)) @ true.R, true.C + np.array([0.6, 0.4, 0.0]))
    X, wt = outline_points(w)
    fixed, info = align.refine(off, X, wt, img)
    assert info["kept"], info
    assert info["after_px"] < 0.5 * info["before_px"]
    uv_true, _ = true.project(X)
    uv_off, _ = off.project(X)
    uv_fix, _ = fixed.project(X)
    assert np.median(np.hypot(*(uv_fix - uv_true).T)) < 0.5 * np.median(np.hypot(*(uv_off - uv_true).T))


def test_ground_line_dz():
    from facade_engine.pipeline import ground_line_dz
    from facade_engine.segment import GROUND
    w = make_wall((0, 0), (10, 0), 100.0, 104.0)        # 4 m wall, probed 2 m deeper: 6 m, 60 rows at 0.1 m
    lab = np.full((60, 50), 2, np.uint8)                 # building
    lab[45:, :] = GROUND[0]                              # the base seen 1.5 m above the probe's bottom ...
    valid = np.ones_like(lab, bool)
    dz = ground_line_dz(lab, valid, w, 2.0, 0.1)
    assert np.isclose(dz, -0.5, atol=0.11)               # ... = 0.5 m under the modelled base
    lab[:, :] = 8                                        # vegetation everywhere: nothing measured
    assert ground_line_dz(lab, valid, w, 2.0, 0.1) is None


def test_pull_push_fills_holes_with_neighbour_colours():
    from facade_engine.compose import pull_push
    img = np.zeros((40, 60, 3), np.float32)
    img[:, :30] = (200, 100, 50)
    img[:, 30:] = (20, 40, 60)
    valid = np.ones((40, 60), bool)
    valid[10:30, 5:20] = False                  # a hole inside the left colour
    out = pull_push(img * valid[..., None], valid)
    assert np.allclose(out[20, 12], (200, 100, 50), atol=25)
    assert np.allclose(out[valid], (img * valid[..., None])[valid])


def test_plane_sweep_finds_the_real_facade():
    from facade_engine import depth
    from facade_engine.geometry import Occluders
    real = make_wall((0, 1.0), (12, 1.0), 0.0, 7.0)        # the real facade: 1 m behind the footprint (y = 0)
    foot = make_wall((0, 0.0), (12, 0.0), 0.0, 7.0)        # the footprint's wall (normal -y: real is at -1 m)
    stacks = []
    for cx in (2.0, 10.0):                                 # two views from different spots: different parallax
        cam = cam_at("spherical", (cx, -12, 2.0), (6, 0, 3), w=2048, h=1024)
        img = _checker_wall_image(cam, real, cell=0.7)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        stacks.append(depth.sweep(cam, gray, None, foot, Occluders([]), None))
    scores, pairs = depth.agreement(stacks)
    assert pairs == 1
    off, agree, base = depth.choose(scores)
    assert off == -1.0, (off, scores)
    assert agree > base + 0.2


def test_wall_lines_ground_and_roof():
    from facade_engine.pipeline import wall_lines
    from facade_engine.segment import GROUND, SKY
    # a wall probed over [98, 110] m in 120 rows of 0.1 m: ground below 100.5 m, building to 106.0 m, sky above
    z = 110 - (np.arange(120) + 0.5) * 0.1
    lab = np.full((120, 40), 2, np.uint8)
    lab[z < 100.5] = GROUND[0]
    lab[z > 106.0] = SKY
    g, t, ng, nt = wall_lines(lab, np.ones_like(lab, bool), 98.0, 110.0)
    assert ng == nt == 40
    assert abs(g - 100.55) < 0.06 and abs(t - 105.95) < 0.06
    lab[:] = 8                                              # trees everywhere: neither line
    assert wall_lines(lab, np.ones_like(lab, bool), 98.0, 110.0)[:2] == (None, None)


# --- cleanup (Phase 3) ----------------------------------------------------------------------------------------------

def test_refine_mask_snaps_to_the_image_edge():
    from facade_engine.compose import refine_mask
    rgb = np.full((60, 80, 3), 200, np.uint8)
    rgb[:, 37:] = 30                                      # the real edge at column 37
    blocky = np.zeros((60, 80), bool)
    blocky[:, :40] = True                                 # a blocky mask 3 texels past it
    out = refine_mask(rgb, blocky)
    assert out[:, :35].all() and not out[:, 38:].any()


def test_fill_holes_copies_the_facade_repeat():
    from facade_engine.compose import fill_holes
    img = np.full((40, 200, 3), 180.0, np.float32)
    for c in range(10, 200, 25):                          # dark windows every 25 texels (1.25 m at 5 cm)
        img[10:25, c:c + 10] = 40
    valid = np.ones((40, 200), bool)
    valid[5:30, 60:90] = False                            # a hole over a window
    hole_truth = img.copy()
    damaged = img.copy()
    damaged[~valid] = 0
    out, share = fill_holes(damaged, valid, 0.05)
    assert np.abs(out[~valid] - hole_truth[~valid]).mean() < 15


def test_compose_takes_the_sharper_view_per_region():
    from facade_engine.compose import compose
    a = np.full((60, 600, 3), 100, np.uint8)             # a 30 m wall at 5 cm
    b = np.full((60, 600, 3), 200, np.uint8)
    m = np.ones((60, 600), bool)
    da = np.ones((60, 600), np.float32)
    db = np.ones((60, 600), np.float32)
    da[:, :300], db[:, 300:] = 4.0, 4.0                  # a is sharp on the left, b on the right
    rgba, share, src, _ = compose([(a, m, da), (b, m, db)])
    assert share == 1.0
    assert (src[:, :200] == 0).all() and (src[:, 400:] == 1).all()


def test_delight_evens_a_shadow():
    from facade_engine.compose import delight
    img = np.full((60, 200, 3), 160.0, np.float32)
    img[:, :100] *= 0.5                                   # half the wall in shadow
    out = delight(img, np.ones((60, 200), bool), 0.05)
    left, right = out[:, :60].mean(), out[:, 140:].mean()
    assert abs(left - right) < 0.7 * abs(80 - 160)      # (DELIGHT_STRENGTH: most of the way, not all)


def test_windows_detect_dark_rectangles():
    from facade_engine.windows import detect
    t = 0.05
    img = np.full((120, 300, 4), 255, np.uint8)
    img[..., :3] = (190, 170, 150)                        # a plaster wall, 6 x 15 m
    for x in range(20, 300, 60):                          # five windows, 1.2 x 1.6 m, sills at 2 m
        img[40:72, x:x + 24, :3] = (40, 45, 55)
    img[110:, :, :3] = (60, 60, 60)                       # a dark plinth along the bottom: no window
    img[5:8, 100:110, :3] = 20                            # a tiny dark spot: no window
    mask, boxes = detect(img, t)
    assert len(boxes) == 5
    assert all(abs((x1 - x0) * t - 1.2) < 0.15 and abs((y1 - y0) * t - 1.6) < 0.15 for x0, y0, x1, y1 in boxes)
    assert mask[115].max() == 0
