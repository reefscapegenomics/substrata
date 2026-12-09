"""Top-surface intercepts (``get_z_intercept(s)(surface="top")``, in memory and on a stratified PLY) and
``Annotations.get_visibility_from_above``.

Scene: flat ground (z = 0, 1 cm grid, 2 x 2 m) with a 40 x 40 cm "table" 30 cm above it (x, y 0.8-1.2 m).
"""

# Standard Library
import importlib
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

# Third-party
import numpy as np

try:  # heavy deps (open3d, ...) only in the conda env
    import open3d as o3d
    st = importlib.import_module("substrata.stratified")
    geom = importlib.import_module("substrata.geom")
except Exception:  # noqa: BLE001
    st = None

TABLE = (0.8, 1.2)
TABLE_Z = 0.30


def _scene():
    g = np.arange(0.0, 2.0, 0.01)
    X, Y = np.meshgrid(g, g)
    ground = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    t = np.arange(TABLE[0], TABLE[1], 0.01)
    TX, TY = np.meshgrid(t, t)
    table = np.c_[TX.ravel(), TY.ravel(), np.full(TX.size, TABLE_Z)]
    return np.vstack([ground, table])


# (name, world xyz, visible with a 3 cm footprint)
POINTS = [
    ("open", (0.30, 0.30, 0.0), True),
    ("under_table", (1.00, 1.00, 0.0), False),
    ("on_table", (1.00, 1.00, TABLE_Z), True),
    ("beside_table_2cm", (0.775, 1.00, 0.0), False),   # table edge 2.5 cm away: inside the 3 cm footprint
    ("beside_table_5cm", (0.75, 1.00, 0.0), True),
    ("off_cloud", (5.0, 5.0, 0.0), None),
]


def _write_ply(path, xyz):
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    rec = np.zeros(len(xyz), dtype)
    rec["x"], rec["y"], rec["z"] = xyz.T
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(rec.tobytes())


class _RealModules(unittest.TestCase):
    """Other test modules may leave stub substrata modules in sys.modules; use the real ones here."""

    def setUp(self):
        self._mods = mock.patch.dict(sys.modules)
        self._mods.start()
        for name in ("substrata.annotations", "substrata.pointclouds"):
            mod = sys.modules.get(name)
            if mod is not None and not hasattr(mod, "__file__"):
                sys.modules.pop(name, None)
        self.A = importlib.import_module("substrata.annotations")
        self.P = importlib.import_module("substrata.pointclouds")

    def tearDown(self):
        self._mods.stop()

    def _pcd(self, xyz):
        pc = self.P.PointCloud()
        pc.o3d_pcd.points = o3d.utility.Vector3dVector(xyz)
        return pc

    def _anns(self, transform=None):
        anns = self.A.Annotations()
        for name, xyz, _ in POINTS:
            a = self.A.Annotation(np.array(xyz, float))
            a.id = name
            anns.append(a)
        if transform is not None:
            anns.reverse_transform(transform)
        return anns

    def _check(self, df):
        got = df.set_index("id")
        for name, _, visible in POINTS:
            if visible is None:
                self.assertTrue(np.isnan(got.loc[name, "obstruction_height"]), name)
                self.assertTrue(got.loc[name, "visible_from_above"] is np.nan
                                or str(got.loc[name, "visible_from_above"]) == "<NA>", name)
            else:
                self.assertEqual(bool(got.loc[name, "visible_from_above"]), visible, name)
        self.assertAlmostEqual(got.loc["under_table", "obstruction_height"], TABLE_Z, places=3)
        self.assertAlmostEqual(got.loc["open", "obstruction_height"], 0.0, places=3)


@unittest.skipIf(st is None, "requires the open3d/substrata environment")
class TestSurfaceZ(unittest.TestCase):
    def test_median_and_top(self):
        self.assertEqual(geom.surface_z([1, 2, 3], "median"), 2.0)
        self.assertEqual(geom.surface_z([0, 0, 0, 0.3, 0.3, 0.3], "top"), 0.3)
        # two stray points above the surface do not decide the top (rank 3)
        self.assertEqual(geom.surface_z([0, 0, 0, 0.0, 5.0, 6.0], "top"), 0.0)
        self.assertEqual(geom.surface_z([2.0], "top"), 2.0)          # fewer than rank 3: the lowest
        with self.assertRaises(ValueError):
            geom.surface_z([1.0], "max")


@unittest.skipIf(st is None, "requires the open3d/substrata environment")
class TestInMemory(_RealModules):
    def test_top_vs_median_under_overhang(self):
        pc = self._pcd(_scene())
        # under the table edge, a 3 cm search radius holds ground and table points
        top = pc.get_z_intercept(np.array([0.79, 1.0]), 0.03, surface="top")
        self.assertAlmostEqual(top.coords[2], TABLE_Z, places=6)
        med = pc.get_z_intercept(np.array([0.79, 1.0]), 0.03)        # default unchanged: the median
        self.assertAlmostEqual(med.coords[2], 0.0, places=6)

    def test_z_range(self):
        pc = self._pcd(_scene())
        got = pc.get_z_intercept(np.array([1.0, 1.0]), 0.03, surface="top", z_range=(-0.05, 0.1))
        self.assertAlmostEqual(got.coords[2], 0.0, places=6)          # the table is outside the range
        self.assertIsNone(pc.get_z_intercept(np.array([1.0, 1.0]), 0.03, z_range=(1.0, 2.0)))
        with self.assertRaises(ValueError):
            pc.get_z_intercept(np.array([1.0, 1.0]), 0.03, z_range=(0, 1), always_return=True)
        with self.assertRaises(ValueError):
            pc.get_z_intercept(np.array([1.0, 1.0]), 0.03, surface="highest")

    def test_visibility(self):
        df = self._anns().get_visibility_from_above(self._pcd(_scene()), progress=False)
        self._check(df)
        # a 1 cm footprint no longer reaches the table 2.5 cm away
        small = self._anns().get_visibility_from_above(self._pcd(_scene()), radius=0.01, progress=False)
        self.assertTrue(bool(small.set_index("id").loc["beside_table_2cm", "visible_from_above"]))


@unittest.skipIf(st is None, "requires the open3d/substrata environment")
class TestStratified(_RealModules):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def _stratified(self, xyz, name):
        src = os.path.join(self.dir, f"{name}_src.ply")
        _write_ply(src, xyz)
        return st.stratify_ply(src, os.path.join(self.dir, f"{name}.ply"), cluster_size=5_000, progress=False)

    def test_same_as_in_memory(self):
        ply = st.StratifiedPly(self._stratified(_scene(), "flat"))
        df = self._anns().get_visibility_from_above(ply, progress=False)
        self._check(df)
        mem = self._anns().get_visibility_from_above(self._pcd(_scene()), progress=False)
        np.testing.assert_allclose(df.obstruction_height.to_numpy(float), mem.obstruction_height.to_numpy(float),
                                   atol=1e-6, equal_nan=True)

    def test_world_transform(self):
        # the PLY is in a model frame: rotated, at a different scale and offset; the annotations are in the
        # world frame (metres), linked by their world_transform
        a = np.radians(25)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        W = np.eye(4)
        W[:3, :3] = 0.25 * R          # 0.25 m per model unit
        W[:3, 3] = [10.0, -4.0, -40.0]
        world = _scene() + [0, 0, -40.0]
        Winv = np.linalg.inv(W)
        model = world @ Winv[:3, :3].T + Winv[:3, 3]
        ply = st.StratifiedPly(self._stratified(model, "model"))
        anns = self.A.Annotations()
        for name, xyz, _ in POINTS:
            p = self.A.Annotation(np.array(xyz, float) + [0, 0, -40.0])
            p.id = name
            anns.append(p)
        anns.reverse_transform(W)
        self._check(anns.get_visibility_from_above(ply, progress=False))


if __name__ == "__main__":
    unittest.main()
