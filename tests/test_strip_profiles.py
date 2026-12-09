"""``measurements.downslope_azimuth`` and ``OrthoMap.show_with_profiles`` (``visualizations.slopes.strip_with_profiles``).

A plane sloping down towards -y (40 x 100 m, 10-60 m deep), mapped as class "A" above 30 m and "B" below:
- the downslope azimuth is 180 degrees;
- seen top-down with the upslope azimuth at the top, depth runs down the image, and ``to_distance`` maps depth to
  distance down the slope (0.5 m deeper per metre);
- the map colours the cells of the highlighted group only, where it dominates;
- the depth axis is labelled every ``depth_step``; an OrthoMap without ``surface_xyz`` is refused.
"""
import unittest

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from substrata import measurements
    from substrata.ortho import OrthoMap
    from substrata.pointclouds import SimplePointCloud
    from substrata.segmentation import Segmentation
except Exception:  # noqa: BLE001 - heavy deps missing: skip
    OrthoMap = None


def _plane(n=150_000):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-20, 20, n), rng.uniform(-100, 0, n)
    return np.c_[x, y, -10 + 0.5 * y]


def _map():
    xs, ys = np.meshgrid(np.arange(-19.9, 20, 0.5), np.arange(-99.9, 0, 0.5))
    xyz = np.c_[xs.ravel(), ys.ravel(), -10 + 0.5 * ys.ravel()].astype(np.float32)
    labels = np.where(xyz[:, 2] > -30, "A", "B").astype(object)
    return Segmentation(xyz, labels, np.ones(len(labels)), ["A", "B"], {"A": (0, 0, 0), "B": (0, 0, 0)}, cell_size=0.5)


@unittest.skipIf(OrthoMap is None, "substrata not importable")
class TestStripWithProfiles(unittest.TestCase):
    def test_downslope_azimuth(self):
        self.assertAlmostEqual(measurements.downslope_azimuth(_plane()), 180.0, places=6)
        p = _plane()[:, [1, 0, 2]]                                  # slope down towards -x
        self.assertAlmostEqual(measurements.downslope_azimuth(p), 270.0, places=6)

    def test_axes_mapping_and_map(self):
        pcd = SimplePointCloud(_plane(), np.full((150_000, 3), 0.5))
        om = OrthoMap.from_view(pcd, azimuth=0, elevation=90, pixel_width=80)
        depth = np.arange(10, 61, 1.0)
        profile = pd.DataFrame({"depth": depth, "A": (depth < 30).astype(float), "B": (depth >= 30).astype(float)})
        fig, axes = plt.subplots(1, 3)
        out = om.show_with_profiles(_map(), profile, {"A": "#2a78d6", "B": "#eda100"}, highlight=["A"],
                                    axes=axes, depth_step=20)
        to_d = out["to_distance"]
        self.assertAlmostEqual(to_d(30) - to_d(20), 20.0, delta=1.0)  # 0.5 m deeper per metre down the slope
        self.assertAlmostEqual(to_d(10), 0.0, delta=1.0)
        cells = axes[0].images[1].get_array()                       # the coloured cells
        coloured = cells[..., 3] > 0
        rows = np.flatnonzero(coloured.any(axis=1))
        frac = (rows.max() + 1) / cells.shape[0]
        self.assertAlmostEqual(frac, 0.4, delta=0.03)              # "A" covers the upper 40 m of 100 m
        self.assertEqual([t.get_text() for t in out["depth"].get_yticklabels()], ["20", "40"])
        plt.close(fig)
        with self.assertRaises(ValueError):
            OrthoMap(pcd, pixel_width=50).show_with_profiles(_map(), profile, {"A": "#000"})


if __name__ == "__main__":
    unittest.main()
