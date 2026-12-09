"""Patch cover and structural complexity of a surface.

- ``measurements.dem``: the highest point per cell, NaN where empty, grid aligned to the cell size.
- ``measurements.vrm_grid``: 0 on a plane at any slope, above 0 on a rough surface; NaN kept.
- ``measurements.rugosity_height_fractal``: a tilted plane gives R = 1, H = 0 (slope removed; D is undefined there);
  a corrugated surface gives its analytic R and H.
- ``measurements.patch_complexity``: whole patches from the grid corner, empty ones left out.
- ``Segmentation.patch_cover`` / ``query_patch``: covers per patch, each cell once (by its highest point), the same
  ids as ``patch_complexity`` on ``Segmentation.dem``.
"""
import unittest

import numpy as np

try:
    from substrata import measurements as m
    from substrata.segmentation import Segmentation
except Exception:  # noqa: BLE001 - heavy deps missing: skip
    m = None

C = 0.05


@unittest.skipIf(m is None, "substrata not importable")
class TestSurfaceMeasures(unittest.TestCase):
    def test_dem(self):
        pts = np.array([[0.12, 0.01, 1.0], [0.13, 0.02, 3.0], [0.31, 0.11, 2.0]])
        z, (x0, y0) = m.dem(pts, 0.1)
        self.assertEqual((x0, y0), (0.1, 0.0))
        self.assertEqual(z.shape, (2, 3))
        self.assertEqual(z[0, 0], 3.0)                       # the highest point of the cell
        self.assertEqual(z[1, 2], 2.0)
        self.assertTrue(np.isnan(z[1, 0]))

    def test_vrm(self):
        yy, xx = np.mgrid[0:40, 0:40] * C
        plane = 0.7 * xx + 0.3 * yy
        self.assertLess(np.nanmax(m.vrm_grid(plane, C)), 1e-12)
        rough = plane + 0.05 * np.random.default_rng(0).standard_normal(plane.shape)
        rough[5, 5] = np.nan
        v = m.vrm_grid(rough, C)
        self.assertTrue(np.isnan(v[5, 5]))
        self.assertGreater(np.nanmean(v), 0.05)

    def test_rugosity_height_fractal(self):
        yy, xx = np.mgrid[0:40, 0:40] * C
        R, H, D = m.rugosity_height_fractal(0.5 * xx - 0.2 * yy, C)
        self.assertAlmostEqual(R, 1.0, places=9)
        self.assertAlmostEqual(H, 0.0, places=9)
        # triangular corrugation along x, rising and falling by 5 cm per cell: R = sqrt(2), H = 5 cm
        zig = np.r_[np.tile([0.0, 0.05], 20), 0.0][None, :].repeat(40, axis=0)   # symmetric: no slope to remove
        R, H, D = m.rugosity_height_fractal(zig, C)
        self.assertAlmostEqual(R, np.sqrt(2), places=2)
        self.assertAlmostEqual(H, 0.05, delta=0.002)

    def test_patch_complexity(self):
        z = np.random.default_rng(1).standard_normal((85, 130)) * 0.02
        z[40:80, 0:40] = np.nan                              # patch (ix 0, iy 1) empty
        t = m.patch_complexity(z, C, 2.0)
        self.assertEqual(len(t), 2 * 3 - 1)                  # 85 x 130 cells: 2 x 3 whole 40-cell patches
        self.assertNotIn(1 * 3 + 0, t.index)
        self.assertEqual(t.loc[1 * 3 + 2, ["ix", "iy"]].tolist(), [2, 1])
        self.assertEqual(list(t.columns), ["ix", "iy", "vrm", "R", "H", "D"])


def _map(rows):
    """A grid map from (x, y, z, label) rows."""
    xyz = np.array([r[:3] for r in rows], dtype=np.float32)
    labels = np.array([r[3] for r in rows], dtype=object)
    codebook = sorted(set(labels))
    return Segmentation(xyz, labels, np.ones(len(rows)), codebook, {k: (0, 0, 0) for k in codebook}, cell_size=C)


@unittest.skipIf(m is None, "substrata not importable")
class TestPatchCover(unittest.TestCase):
    def setUp(self):
        # 4 x 2 cells of 5 cm (two 10 cm patches side by side); cell (0, 0) holds two points, the higher one "B"
        rows = [((i + 0.5) * C, (j + 0.5) * C, -10.0 - 0.01 * i, "A") for i in range(4) for j in range(2)]
        rows[0] = (0.025, 0.025, -10.0, "A")
        rows.append((0.02, 0.02, -9.9, "B"))
        rows.append((0.42, 0.02, -10.0, "A"))                # beyond the whole patches
        self.seg = _map(rows)

    def test_cover_counts_each_cell_once(self):
        t = self.seg.patch_cover(0.1)
        self.assertEqual(t.index.tolist(), [0, 1])
        self.assertEqual(t.loc[0, "n_cells"], 4)
        self.assertAlmostEqual(t.loc[0, "B"], 0.25)
        self.assertAlmostEqual(t.loc[0, "A"], 0.75)
        self.assertAlmostEqual(t.loc[1, "A"], 1.0)
        self.assertAlmostEqual(t.loc[0, "mapped"], 1.0)
        np.testing.assert_allclose(t.loc[1, ["x", "y"]].tolist(), [0.15, 0.05])

    def test_groups_and_unmapped_classes(self):
        t = self.seg.patch_cover(0.1, groups={"A": "G"})     # B has no group: still a mapped cell
        self.assertEqual([c for c in t.columns if c not in ("ix", "iy", "x", "y", "depth", "mapped", "n_cells")], ["G"])
        self.assertAlmostEqual(t.loc[0, "G"], 0.75)

    def test_labels_at(self):
        got = self.seg.labels_at(np.array([[0.02, 0.02], [0.17, 0.07], [2.0, 2.0]]), max_dist=0.05)
        self.assertEqual(got.tolist(), ["B", "A", ""])                   # nearest point; none within reach

    def test_query_patch_and_ids_match_complexity(self):
        pid = self.seg.query_patch(0.1)
        self.assertEqual(pid[0], -1)                         # the lower point of the shared cell
        self.assertEqual(pid[-1], -1)                        # outside the whole patches
        self.assertEqual(int((pid == 0).sum()), 4)
        z, _, _, cs = self.seg.dem()
        self.assertEqual(m.patch_complexity(z, cs, 0.1).index.tolist(), self.seg.patch_cover(0.1).index.tolist())


if __name__ == "__main__":
    unittest.main()
