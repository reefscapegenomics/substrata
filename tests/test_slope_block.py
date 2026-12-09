"""``visualizations.slope_block``: a slope drawn as a block diagram around an oblique OrthoMap.

On a plane sloping down towards -y (30 x 100 m, 10-60 m deep), seen from the side looking upslope:
- the downslope direction is found from the surface (or taken from ``downslope``);
- the side face runs under the edge nearest the camera, from the shallow to the deep end;
- the base defaults to 10 m below the deepest point; depth lines are labelled where they meet the surface
  (not the 60 m line, which the surface reaches only at the very end);
- ``cut="straight"`` puts the side face on one straight line on the regional surface, the unmapped strip hatched;
- an OrthoMap without ``surface_xyz`` is refused.
"""
import unittest

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from substrata.ortho import OrthoMap
    from substrata.pointclouds import SimplePointCloud
    from substrata.visualizations import slope_block
except Exception:  # noqa: BLE001 - heavy deps missing: skip
    OrthoMap = None


def _slope(n=200_000):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 30, n), rng.uniform(-100, 0, n)
    p = np.c_[x, y, -10 + 0.5 * y]                               # 10 m deep at y = 0, 60 m at y = -100
    return SimplePointCloud(p, np.full((n, 3), 0.5), normals=np.tile([0, 0.5, 1.0], (n, 1)))


@unittest.skipIf(OrthoMap is None, "substrata not importable")
class TestSlopeBlock(unittest.TestCase):
    def setUp(self):
        self.om = OrthoMap.from_view(_slope(), azimuth=60, elevation=30, pixel_width=600)   # looking upslope-ish
        self.fig, self.ax = plt.subplots()

    def tearDown(self):
        plt.close(self.fig)

    def test_frame_edge_and_base(self):
        info = slope_block(self.ax, self.om)
        np.testing.assert_allclose(info["downslope"], [0, -1], atol=0.01)
        self.assertAlmostEqual(info["base_z"], -70, delta=0.5)
        e = info["edge_xyz"]
        self.assertTrue(np.all(np.diff(e[:, 1]) < 0))                    # shallow to deep (towards -y)
        self.assertLess(np.median(e[:, 0]), 2)                           # the x = 0 side faces the camera
        np.testing.assert_allclose(e[:, 2], -10 + 0.5 * e[:, 1], atol=0.5)
        labels = sorted(t.get_text() for t in self.ax.texts if t.get_text().endswith(" m"))
        self.assertEqual(labels, ["20 m", "40 m"])                        # 60 m: not reached inside the plot

    def test_straight_cut(self):
        p = _slope().points
        keep = ~((p[:, 0] < 10) & (p[:, 1] < -50))                       # the deep half is 10 m narrower
        pcd = type(_slope())(p[keep], np.full((keep.sum(), 3), 0.5), normals=np.tile([0, 0.5, 1.0], (keep.sum(), 1)))
        om = OrthoMap.from_view(pcd, azimuth=60, elevation=30, pixel_width=600)
        n_before = len(self.ax.patches)
        e = slope_block(self.ax, om, cut="straight")["edge_xyz"]
        self.assertLess(np.ptp(e[:, 0]), 0.5)                            # one straight line, at the near extent
        self.assertLess(np.median(e[:, 0]), 1)
        np.testing.assert_allclose(e[:, 2], -10 + 0.5 * e[:, 1], atol=1.5)   # on the regional surface
        hatched = [q for q in self.ax.patches[n_before:] if q.get_hatch()]
        self.assertEqual(len(hatched), 1)                                # the unmapped strip
        with self.assertRaises(ValueError):
            slope_block(self.ax, om, cut="curved")

    def test_given_downslope_and_refusal(self):
        info = slope_block(self.ax, self.om, downslope=180, depth_step=None, distance_step=None)
        np.testing.assert_allclose(info["downslope"], [0, -1], atol=1e-9)
        with self.assertRaises(ValueError):
            slope_block(self.ax, OrthoMap(_slope(), pixel_width=100))      # mean mode: no surface_xyz


if __name__ == "__main__":
    unittest.main()
