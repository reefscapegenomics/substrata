"""``Segmentation.query_tilt`` and ``Segmentation.query_slope``: per-cell surface tilt and ground slope of a grid map.

- On a plane sloping 30 degrees both give 30 degrees.
- ``query_tilt`` folds downward-facing planes to 0-90 degrees and gives NaN for too few points; it equals the chain it wraps (``to_annotations`` -> ``load_stratified_neighborhoods`` ->
  ``measure_all("get_plane_angles")``), keeps the order of ``indices`` and gives NaN for an unclassified cell.
"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    from substrata import annotations  # the real module: other test files stub or swap it in sys.modules
    from substrata import stratified as st
    from substrata.segmentation import Segmentation
except Exception:  # noqa: BLE001 - heavy deps (open3d, cv2) missing: skip
    Segmentation = None

SLOPE = 30.0
C = 0.05


def _plane(rng, n=300_000, side=4.0):
    xy = rng.uniform(0, side, (n, 2))
    return np.c_[xy, np.tan(np.radians(SLOPE)) * xy[:, 1]]


def _ply(path, xyz):
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec = np.zeros(len(xyz), dtype)
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["red"] = rec["green"] = rec["blue"] = 128
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(xyz))
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(rec.tobytes())


def _map(labels):
    """One query point per 5 cm cell at the centre of a 1 x 1 m patch of the plane."""
    ij = [(i, j) for i in range(30, 50) for j in range(30, 50)][:len(labels)]
    xy = (np.array(ij, float) + 0.5) * C
    xyz = np.c_[xy, np.tan(np.radians(SLOPE)) * xy[:, 1]].astype(np.float32)
    codebook = sorted({x for x in labels if x})
    return Segmentation(xyz, np.array(labels, dtype=object), np.ones(len(labels)), codebook,
                        {k: (0, 0, 0) for k in codebook}, cell_size=C)


@unittest.skipIf(Segmentation is None, "heavy deps missing")
class TestQueryTiltSlope(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, {"substrata.annotations": annotations})
        patcher.start()
        self.addCleanup(patcher.stop)

    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.points = _plane(np.random.default_rng(0))
        _ply(os.path.join(cls.d, "src.ply"), cls.points)
        cls.ply = st.stratify_ply(os.path.join(cls.d, "src.ply"), os.path.join(cls.d, "plot.ply"),
                                  cluster_size=50_000, progress=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d)

    def test_plane_gives_its_slope(self):
        seg = _map(["A"] * 20)
        t = seg.query_tilt(np.arange(20), self.ply, radius=0.10, progress=False)
        np.testing.assert_allclose(t["tilt"], SLOPE, atol=0.5)
        self.assertTrue((t["n_points"] > 100).all())
        np.testing.assert_allclose(seg.query_slope(self.points, np.arange(20), window_m=1.0), SLOPE, atol=0.5)
        self.assertEqual(len(seg.query_slope(self.points, window_m=1.0)), 20)    # default: all query points

    def test_equals_the_chain_keeps_order_and_skips_unclassified(self):
        seg = _map(["A", "B", "", "A", "B", "A"])
        idx = np.array([5, 0, 2, 3])
        t = seg.query_tilt(idx, self.ply, radius=0.10, progress=False)
        self.assertEqual(t["index"].tolist(), idx.tolist())
        self.assertTrue(np.isnan(t.loc[2, "tilt"]) and t.loc[2, "n_points"] == 0)    # cell 2 has no class
        anns = seg.to_annotations(indices=idx)
        anns.load_stratified_neighborhoods(self.ply, radius=0.10, progress=False)
        anns.measure_all("get_plane_angles", generate_image=False)
        for k in (0, 1, 3):
            a = anns.data[f"seg_{idx[k]}"]
            self.assertEqual(t.loc[k, "tilt"], a.measurements["elevation"])
            self.assertEqual(t.loc[k, "n_points"], len(a.simple_pcd.points))


@unittest.skipIf(Segmentation is None, "heavy deps missing")
class TestTiltFolding(unittest.TestCase):
    """An elevation above 90 (a downward-facing surface) is folded to its angle from horizontal; too few points: NaN."""

    def test_fold_and_min_points(self):
        from unittest import mock

        seg = _map(["A", "A", "A"])

        class FakeAnn:
            def __init__(self, el, n):
                self.measurements = {"elevation": el}
                self.simple_pcd = type("P", (), {"points": np.zeros((n, 3))})()

        anns = type("A", (), {})()
        anns.data = {"seg_0": FakeAnn(170.0, 50), "seg_1": FakeAnn(30.0, 50), "seg_2": FakeAnn(30.0, 5)}
        anns.load_stratified_neighborhoods = lambda *a, **k: None
        anns.measure_all = lambda *a, **k: None
        with mock.patch.object(Segmentation, "to_annotations", return_value=anns):
            t = seg.query_tilt([0, 1, 2], "unused.ply", progress=False)
        self.assertEqual(t["tilt"].tolist()[:2], [10.0, 30.0])
        self.assertTrue(np.isnan(t["tilt"].iloc[2]))


if __name__ == "__main__":
    unittest.main()
