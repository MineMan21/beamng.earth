"""facades.py (facade-engine, fork addition): a building planned by buildings.plan takes its cached photo facade.

A synthetic facade cache (one cell's index, one building's facade.json with one textured wall and a roof crop) next
to a house planned at the same place: the wall's triangles take the tile's atlas material and UVs inside the wall's
rectangle, its laid-over windows are dropped, the roof's take the roof crop's, the other walls keep their materials;
a building in a cell the worker has not done yet is pending (the cell queued, the build not kept in the revisit
cache); off (BNE_FACADES unset), nothing changes."""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import buildings as B          # noqa: E402
import facades                 # noqa: E402
import geodesy                 # noqa: E402
import revisit                 # noqa: E402

LAT0, LON0 = 36.1437, -95.97


def _house(frame):
    ring = np.array([(10.0, 10.0), (22.0, 10.0), (22.0, 19.0), (10.0, 19.0)])     # counter-clockwise, 12 x 9 m
    spec = B.plan(ring, {"class": "house", "height": None, "num_floors": 1, "roof_shape": "flat"}, 0, LAT0, LON0)
    spec.min_h = 0.0
    spec.gring = np.full(4, 200.0)
    return (spec, 200.0, 200.0)


def _write_cache(root, frame, item, x0, y0):
    from PIL import Image
    spec = item[0]
    ring = np.asarray(B.drawn_ring(spec), np.float64)[:, :2]
    la, lo, _ = frame.enu_to_geodetic(ring[:, 0] + x0, ring[:, 1] + y0, np.zeros(len(ring)))
    c = ring.mean(0)
    cla, clo, _ = frame.enu_to_geodetic(c[0] + x0, c[1] + y0, 0.0)
    cla, clo = float(cla), float(clo)
    area = abs(float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))) / 2
    bid = "btest"
    d = os.path.join(root, "buildings", "te", bid)
    os.makedirs(d)
    Image.fromarray(np.full((80, 240, 3), (200, 40, 40), np.uint8)).save(os.path.join(d, "wall_0.webp"))
    Image.fromarray(np.full((40, 50, 3), (40, 200, 40), np.uint8)).save(os.path.join(d, "roof.webp"))
    eave = B.base_z(spec, 200.0, 200.0) + float(spec.height)
    rx0, ry1 = ring[:, 0].min() - 0.6, ring[:, 1].max() + 0.6
    corners = [(rx0, ry1), (rx0 + 50 * 0.3, ry1), (rx0, ry1 - 40 * 0.3)]
    cl = [frame.enu_to_geodetic(x + x0, y + y0, 0.0)[:2] for x, y in corners]
    rec = {"bid": bid, "engine": facades.ENGINE, "walls": [
        {"index": 0, "a_ll": [float(la[0]), float(lo[0])], "b_ll": [float(la[1]), float(lo[1])], "z0": eave - 3.0,
         "z1": eave, "texture": "wall_0.webp", "mean_rgb": [0.78, 0.16, 0.16]},
        {"index": 1, "a_ll": [float(la[1]), float(lo[1])], "b_ll": [float(la[2]), float(lo[2])], "z0": 0, "z1": 3}],
        "roof": {"texture": "roof.webp", "size_px": [50, 40], "corners_ll": [[float(a), float(b)] for a, b in cl]}}
    with open(os.path.join(d, "facade.json"), "w") as f:
        json.dump(rec, f)
    cell = facades.cell_of(cla, clo)
    os.makedirs(os.path.join(root, "index"), exist_ok=True)
    with open(os.path.join(root, "index", f"{cell[0]}_{cell[1]}.json"), "w") as f:
        json.dump({"engine": facades.ENGINE, "done_at": __import__("time").time(),
                   "buildings": [{"bid": bid, "c": [cla, clo], "area": area, "dir": f"buildings/te/{bid}",
                                  "textured": True}]}, f)
    return ring, cell


class FacadesTest(unittest.TestCase):
    def setUp(self):
        self._on, self._worker = facades.ON, facades.WORKER_ON
        facades.ON, facades.WORKER_ON = True, False
        facades._index_mem.clear()
        facades._asked.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = self.tmp.name
        self.frame = geodesy.EnuFrame(LAT0, LON0, 0.0)
        self.x0, self.y0 = 256.0, -256.0

    def tearDown(self):
        facades.ON, facades.WORKER_ON = self._on, self._worker
        self.tmp.cleanup()

    def test_wall_and_roof_take_the_atlas(self):
        item = _house(self.frame)
        ring, _cell = _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        with revisit.scope() as b:
            tf = facades.tile(self.frame, self.x0, self.y0, [item], self.cache)
        self.assertIsNotNone(tf)
        self.assertTrue(b.kept_until()[0], "a tile whose cells are done is kept")
        self.assertEqual(tf.stats["walls"], 1)
        self.assertEqual(tf.stats["roofs"], 1)
        mesh = B.build([item])
        out = tf.apply(item, mesh)
        P, UV, T, M, mats, C = out[:6]
        self.assertEqual(mats[-1], tf.name)
        self.assertTrue(tf.name.startswith(facades.FAC_PREFIX))
        mi = len(mats) - 1
        photo = np.nonzero(np.asarray(M) == mi)[0]
        self.assertGreater(len(photo), 0)
        # the photo wall's triangles: on the south wall (y = 10), UVs inside its rectangle (v flipped: Collada)
        a, b = ring[0], ring[1]
        Q = np.asarray(P)[np.asarray(T)[photo]]
        on_wall = np.all(np.abs(Q[..., 1] - a[1]) < 0.25, 1)
        up = np.all(Q[..., 2] > B.base_z(item[0], 200.0, 200.0) + 0.3, 1)
        self.assertTrue(np.all(on_wall | up), "only the south wall and the roof")
        r = tf.rects["btest/w0"]
        uv = np.asarray(UV)[np.asarray(T)[photo[on_wall]]].reshape(-1, 2)
        self.assertTrue(np.all((uv[:, 0] >= r[0] - 1e-6) & (uv[:, 0] <= r[2] + 1e-6)))
        self.assertTrue(np.all((1 - uv[:, 1] >= r[1] - 1e-6) & (1 - uv[:, 1] <= r[3] + 1e-6)))
        self.assertTrue(np.all(np.asarray(C)[np.asarray(T)[photo]][..., :3] == 255), "white: no vertex tint")
        self.assertGreater(int(up[~on_wall].sum() if (~on_wall).any() else 0), 0, "the roof is textured")
        # nothing else: the north wall's triangles keep their material
        before = np.asarray(mesh[3])
        north = np.nonzero(np.all(np.abs(np.asarray(mesh[0])[np.asarray(mesh[2])][..., 1] - ring[2][1]) < 0.05, 1))[0]
        self.assertTrue(len(north) > 0)
        self.assertTrue(np.all(np.isin(np.asarray(M)[north], before[north])) if len(north) <= len(M) else True)
        # the laid-over windows of the photo wall are gone (none 3 cm out of y = 10 left)
        PT = np.asarray(P)[np.asarray(T)]
        out_w = np.all(np.abs(PT[..., 1] - (a[1] - B.WIN_OUT_M)) < 0.005, 1)
        self.assertFalse(out_w.any(), "the photo wall's windows are dropped")
        # the atlas: a power-of-two DDS in the out folder, named by its content
        out_dir = os.path.join(self.cache, "out")
        os.makedirs(out_dir)
        p = tf.write(out_dir)
        self.assertTrue(os.path.exists(p) and p.endswith(tf.name + ".dds"))
        h, w = tf.atlas.shape[:2]
        self.assertEqual(h & (h - 1), 0)
        self.assertEqual(w & (w - 1), 0)
        self.assertEqual(tf.material("/temp/x")["texture"], f"/temp/x/{tf.name}.dds")

    def test_doors_on_photo_walls_dropped(self):
        item = _house(self.frame)
        ring, _cell = _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        tf = facades.tile(self.frame, self.x0, self.y0, [item], self.cache)
        a, b = ring[0], ring[1]
        on = [B.G_DOOR, float((a[0] + b[0]) / 2), float(a[1] - B.DOOR_OUT_M), 200.0, 0.0, 1.0, 2.2, 0.5]
        off = [B.G_DOOR, float(ring[2][0] - 2), float(ring[2][1] + B.DOOR_OUT_M), 200.0, 180.0, 1.0, 2.2, 0.5]
        lamp = ["streetlight", float((a[0] + b[0]) / 2), float(a[1]), 200.0]
        self.assertEqual(tf.drop_doors([on, off, lamp]), [off, lamp])

    def test_measured_eave_sets_the_height(self):
        item = _house(self.frame)
        item[0].roof = "flat"
        _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        p = os.path.join(facades.root(self.cache), "buildings", "te", "btest", "facade.json")
        rec = json.load(open(p))
        rec["eave_delta_m"] = -1.2
        json.dump(rec, open(p, "w"))
        h0 = float(item[0].height)
        facades.tile(self.frame, self.x0, self.y0, [item], self.cache)
        self.assertAlmostEqual(float(item[0].height), max(facades.EAVE_FLOOR_M, h0 - 1.2))

    def test_windows_make_night_and_glass_atlases(self):
        from PIL import Image
        item = _house(self.frame)
        _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        d = os.path.join(facades.root(self.cache), "buildings", "te", "btest")
        m = np.zeros((80, 240), np.uint8)
        m[20:50, 30:60] = 255
        m[20:50, 150:180] = 255
        Image.fromarray(m).save(os.path.join(d, "wall_0_win.png"))
        p = os.path.join(d, "facade.json")
        rec = json.load(open(p))
        rec["walls"][0]["win_mask"] = "wall_0_win.png"
        json.dump(rec, open(p, "w"))
        tf = facades.tile(self.frame, self.x0, self.y0, [item], self.cache)
        self.assertIsNotNone(tf.night)
        self.assertTrue((tf.rough == int(facades.GLASS_ROUGH * 255)).any(), "glass is smooth")
        fm = tf.material("/v")
        self.assertEqual(fm["emissive"], f"/v/{tf.name}_e.dds")
        self.assertEqual([f["texture"] for f in fm["files"]], [fm["emissive"], fm["roughness"]])
        out_dir = os.path.join(self.cache, "out")
        os.makedirs(out_dir)
        tf.write(out_dir)
        self.assertEqual(sorted(os.listdir(out_dir)), sorted([f"{tf.name}.dds", f"{tf.name}_e.dds", f"{tf.name}_r.dds"]))

    def test_build_parts_joins_tile_buildings(self):
        item = _house(self.frame)
        _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        other = (B.plan(np.array([(40.0, 40.0), (50.0, 40.0), (50.0, 48.0), (40.0, 48.0)]),
                        {"class": "house", "num_floors": 1, "roof_shape": "flat"}, 0, LAT0, LON0), 200.0, 200.0)
        other[0].min_h = 0.0
        other[0].gring = np.full(4, 200.0)
        tf = facades.tile(self.frame, self.x0, self.y0, [item, other], self.cache)
        meshes = B.build_parts([item, other], with_lod=True, post=tf.apply)
        self.assertEqual(len(meshes), 1)
        self.assertIn(tf.name, meshes[0][4])

    def test_pending_cell_is_queued_and_not_kept(self):
        item = _house(self.frame)
        with revisit.scope() as b:
            tf = facades.tile(self.frame, self.x0, self.y0, [item], self.cache)
        self.assertIsNone(tf)
        self.assertFalse(b.kept_until()[0], "pending: not kept")
        q = os.listdir(os.path.join(facades.root(self.cache), "queue"))
        self.assertEqual(len(q), 1)

    def test_off_changes_nothing(self):
        facades.ON = False
        item = _house(self.frame)
        _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        self.assertIsNone(facades.tile(self.frame, self.x0, self.y0, [item], self.cache))

    def test_budget(self):
        self.assertAlmostEqual(facades.tile_budget_px(True) / facades.tile_budget_px(), facades.FAR_SCALE ** 2)
        self.assertGreater(facades.tile_budget_px(), 1e6)

    def test_credited_near(self):
        item = _house(self.frame)
        _write_cache(facades.root(self.cache), self.frame, item, self.x0, self.y0)
        self.assertTrue(facades.credited_near(self.cache, LAT0, LON0, 1500))
        self.assertFalse(facades.credited_near(self.cache, LAT0 + 1, LON0, 1500))


if __name__ == "__main__":
    unittest.main()
