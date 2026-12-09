"""``Segmentation.cover_profile`` and ``Segmentation.depth_quantiles``: cover against depth from a classified map."""

# Standard Library
import importlib
import unittest

# Third-Party Libraries
import numpy as np

try:
    seg_mod = importlib.import_module("substrata.segmentation")
except Exception:  # noqa: BLE001
    seg_mod = None


def _map(rows):
    """A Segmentation from (depth, x, y, label) rows (world z = -depth)."""
    d = np.array([[x, y, -z] for z, x, y, _ in rows], float)
    labels = np.array([lab for *_, lab in rows], dtype=object)
    return seg_mod.Segmentation.from_query_labels(d, labels, np.ones(len(rows)))


def _layered(rng, share_shallow=0.25, share_deep=0.75, n=8000):
    """Cells over 0-20 m depth spread over a 50 x 50 m area: class A makes up 25 % of the cells above 10 m and 75 %
    below."""
    rows = []
    for _ in range(n):
        z = rng.uniform(0, 20)
        share = share_shallow if z < 10 else share_deep
        rows.append((z, rng.uniform(0, 50), rng.uniform(0, 50), "A" if rng.random() < share else "B"))
    return rows


@unittest.skipIf(seg_mod is None, "substrata not importable")
class TestCoverProfile(unittest.TestCase):
    def test_cover_by_depth_and_intervals(self):
        seg = _map(_layered(np.random.default_rng(1)))
        p = seg.cover_profile(n_boot=100, seed=3).set_index("depth")
        self.assertAlmostEqual(p.loc[5.0, "A"], 0.25, delta=0.05)
        self.assertAlmostEqual(p.loc[15.0, "A"], 0.75, delta=0.05)
        np.testing.assert_allclose(p["A"] + p["B"], 1.0)                   # shares of the classified cells
        inside = p.dropna()
        self.assertTrue(((inside["A_lo"] <= inside["A"]) & (inside["A"] <= inside["A_hi"])).all())

    def test_groups_order_and_min_cells(self):
        seg = _map(_layered(np.random.default_rng(1), n=3000))
        p = seg.cover_profile(groups={"A": "TARGET", "B": "OTHER"}, order=["TARGET", "OTHER"], n_boot=10,
                              min_cells=200)
        self.assertEqual([c for c in p.columns if not c.endswith(("_lo", "_hi"))],
                         ["depth", "n_cells", "TARGET", "OTHER"])
        self.assertTrue(p.loc[p["n_cells"] < 200, "TARGET"].isna().all())  # too few cells: no value
        self.assertTrue(p.loc[p["n_cells"] >= 200, "TARGET"].notna().all())

    def test_order_selects_but_does_not_drop(self):
        seg = _map(_layered(np.random.default_rng(1), n=3000))
        only = seg.cover_profile(order=["A"], n_boot=5).set_index("depth")
        both = seg.cover_profile(n_boot=5).set_index("depth")
        self.assertNotIn("B", only.columns)
        np.testing.assert_allclose(only["A"], both["A"])                   # still a share of all cells

    def test_same_seed_same_intervals(self):
        seg = _map(_layered(np.random.default_rng(1), n=3000))
        a, b = seg.cover_profile(n_boot=20, seed=5), seg.cover_profile(n_boot=20, seed=5)
        np.testing.assert_array_equal(a["A_lo"].to_numpy(), b["A_lo"].to_numpy())


@unittest.skipIf(seg_mod is None, "substrata not importable")
class TestDepthQuantiles(unittest.TestCase):
    def test_uniform_cover_gives_evenly_spaced_quantiles(self):
        rng = np.random.default_rng(2)
        rows = [(z, rng.uniform(0, 50), rng.uniform(0, 50), "A" if rng.random() < 0.5 else "B")
                for z in rng.uniform(10, 20, 6000)]
        q = seg_mod.Segmentation.depth_quantiles(_map(rows), n_boot=20).set_index("group")
        self.assertAlmostEqual(q.loc["A", "d50"], 15.0, delta=0.3)
        self.assertAlmostEqual(q.loc["A", "d10"], 11.0, delta=0.3)
        self.assertAlmostEqual(q.loc["A", "d90"], 19.0, delta=0.3)

    def test_bands_count_by_cover_not_by_cells(self):
        rng = np.random.default_rng(2)
        rows = [(z, rng.uniform(0, 50), rng.uniform(0, 50), "A" if rng.random() < 0.5 else "B")
                for z in rng.uniform(10, 20, 6000)]
        base = _map(rows).depth_quantiles(n_boot=10).set_index("group").loc["A", "d50"]
        # ten times as many cells at 11-12 m, with the same 50 % cover: the quantiles do not move towards them
        rows += [(z, rng.uniform(0, 50), rng.uniform(0, 50), "A" if rng.random() < 0.5 else "B")
                 for z in rng.uniform(11, 12, 6000)]
        crowded = _map(rows).depth_quantiles(n_boot=10).set_index("group").loc["A", "d50"]
        self.assertAlmostEqual(crowded, base, delta=0.3)


if __name__ == "__main__":
    unittest.main()
