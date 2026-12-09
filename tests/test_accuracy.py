"""``substrata.accuracy``: stratified blind evaluation samples of a classified map, and the design-based accuracy and
cover estimates (Stehman 2014) from a labelled sample."""

# Standard Library
import importlib
import unittest

# Third-Party Libraries
import numpy as np
import pandas as pd

try:
    acc = importlib.import_module("substrata.accuracy")
except Exception:  # noqa: BLE001
    acc = None


def _cells():
    """1,000 cells: A (the rare target) in 10-50 m, B everywhere, C and D (no share: REST) deep; one unlabelled."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(1000):
        depth = rng.uniform(0, 100)
        cls = "A" if (10 < depth < 50 and i % 5 == 0) else ("C" if depth > 60 and i % 3 == 0 else
                                                             ("D" if depth > 80 and i % 7 == 0 else "B"))
        rows.append(dict(id=f"c{i}", pred_label=cls, pred_conf=0.9, depth=depth, world_x=float(i), world_y=0.0,
                         world_z=-depth, cam_filepath=f"/p/{i}.png", cam_x=1, cam_y=2))
    rows.append(dict(id="none", pred_label=None, depth=20.0, world_x=0.0, world_y=0.0, world_z=-20.0))
    return pd.DataFrame(rows)


@unittest.skipIf(acc is None, "substrata not importable")
class TestStratifiedSample(unittest.TestCase):
    ZONES = [0, 30, 60, 100]
    SHARES = {"A": 0.5, "B": 0.2, "REST": 0.3}

    def _sample(self, seed=1, **kw):
        return acc.stratified_sample(_cells(), self.ZONES, self.SHARES, 60, seed, **kw)

    def test_strata_and_inclusion_probabilities(self):
        s = self._sample()
        self.assertNotIn("none", s["id"].tolist())                          # unlabelled cells left out
        self.assertEqual(set(s["group"]), {"A", "B", "REST"})               # C and D fall into REST
        self.assertTrue(set(s.loc[s["group"] == "REST", "pred_label"]) <= {"C", "D"})
        per = s.groupby("stratum").agg(k=("id", "size"), cells=("stratum_cells", "first"), p=("incl_prob", "first"))
        np.testing.assert_allclose(per["p"], per["k"] / per["cells"])
        self.assertTrue((per["k"] >= 3).all())                                # minimum per stratum
        self.assertAlmostEqual(len(s[s["group"] == "A"]), 30, delta=3)      # 50 % of 60, give or take rounding

    def test_same_seed_same_sample(self):
        self.assertEqual(self._sample(1)["id"].tolist(), self._sample(1)["id"].tolist())
        self.assertNotEqual(self._sample(1)["id"].tolist(), self._sample(2)["id"].tolist())

    def test_groups_mapping(self):
        s = self._sample(groups={"A": "TARGET", "B": "B", "C": "C", "D": "C"})
        self.assertNotIn("A", set(s["group"]))                               # A maps to TARGET, which has no share

    def test_blind_set_shows_nothing_of_the_map(self):
        blind, key = acc.blind_set_and_key(self._sample(), "plot_blind")
        self.assertEqual(blind["id"].iloc[0], "plot_blind_0")
        self.assertFalse({"pred_label", "pred_conf", "stratum", "incl_prob"} & set(blind.columns))
        self.assertTrue((blind["label"] == "").all())
        self.assertEqual(blind["id"].tolist(), key["id"].tolist())
        self.assertIn("incl_prob", key.columns)

    def test_parse_shares(self):
        self.assertEqual(list(acc.parse_shares(["A=0.4", "REST=0.6"]).items()), [("A", 0.4), ("REST", 0.6)])
        with self.assertRaises(ValueError):
            acc.parse_shares(["A:0.4"])


@unittest.skipIf(acc is None, "substrata not importable")
class TestEstimators(unittest.TestCase):
    def test_single_stratum_is_simple_random_sampling(self):
        d = pd.DataFrame({"stratum": ["s"] * 4})
        strata = pd.Series({"s": 100})
        y = pd.Series([1, 0, 1, 1])
        p, se = acc.proportion(d, strata, y)
        self.assertAlmostEqual(p, 0.75)
        self.assertAlmostEqual(se, np.sqrt((1 - 4 / 100) * y.var(ddof=1) / 4))

    def test_strata_are_weighted_by_their_size(self):
        # stratum a: 900 cells, all sampled points y = 1; stratum b: 100 cells, all y = 0
        d = pd.DataFrame({"stratum": ["a", "a", "b", "b"]})
        p, se = acc.proportion(d, pd.Series({"a": 900, "b": 100}), pd.Series([1, 1, 0, 0]))
        self.assertAlmostEqual(p, 0.9)
        self.assertAlmostEqual(se, 0.0)

    def test_unbiased_on_a_simulated_map(self):
        """Known truth: a map whose class X is over-called; the estimated true share of X, averaged over many
        stratified samples, matches the population's, and the 95 % intervals cover it about 95 % of the time."""
        rng = np.random.default_rng(3)
        n_cells = 20000
        true = rng.choice(["X", "Y", "Z"], n_cells, p=[0.2, 0.5, 0.3])
        mapped = np.where((true == "Y") & (rng.random(n_cells) < 0.2), "X", true)     # 20 % of Y mapped as X
        depth = rng.uniform(0, 100, n_cells)
        cells = pd.DataFrame({"id": [f"c{i}" for i in range(n_cells)], "pred_label": mapped, "depth": depth,
                              "true": true})
        truth = float((true == "X").mean())
        ests, covered = [], 0
        for seed in range(120):
            s = acc.stratified_sample(cells, [0, 50, 100], {"X": 0.5, "REST": 0.5}, 200, seed)
            key = s[["id", "stratum", "stratum_cells", "pred_label"]]
            lab = s[["id"]].assign(label=s["true"])
            cov = acc.map_accuracy(key, lab)["cover"]
            row = cov[(cov["zone"] == "all") & (cov["class"] == "X")].iloc[0]
            ests.append(row["adj_cover"])
            covered += row["lo"] <= truth <= row["hi"]
        self.assertAlmostEqual(float(np.mean(ests)), truth, delta=0.006)
        self.assertGreater(covered / 120, 0.88)
        self.assertGreater(float((mapped == "X").mean()), truth + 0.05)              # (the map itself is biased)

    def test_unknown_labels_dropped_and_unlabelled_rejected(self):
        key = pd.DataFrame({"id": ["a", "b", "c"], "stratum": ["X|0-10"] * 3, "stratum_cells": [10] * 3,
                            "pred_label": ["X", "X", "Y"]})
        res = acc.map_accuracy(key, pd.DataFrame({"id": ["a", "b", "c"], "label": ["X", "UNK", "Y"]}))
        self.assertEqual(len(res["dropped"]), 1)
        self.assertEqual(res["accuracy"].set_index(["class", "measure"]).loc[("OVERALL", "overall"), "est"], 1.0)
        with self.assertRaises(ValueError):
            acc.map_accuracy(key, pd.DataFrame({"id": ["a", "b"], "label": ["X", "X"]}))


@unittest.skipIf(acc is None, "substrata not importable")
class TestCorrectCover(unittest.TestCase):
    """Stratum X (1,000 cells mapped X, above 80 m): 3 of its 4 sampled points are really X, 1 is Y. Stratum Y: all 4
    really Y. Below 80 m (band 1) X is always right. Z is never sampled."""

    def setUp(self):
        rows = [("x1", "X|0-80", "X", "X"), ("x2", "X|0-80", "X", "X"), ("x3", "X|0-80", "X", "X"),
                ("x4", "X|0-80", "X", "Y"), ("y1", "Y|0-80", "Y", "Y"), ("y2", "Y|0-80", "Y", "Y"),
                ("y3", "Y|0-80", "Y", "Y"), ("y4", "Y|0-80", "Y", "Y"), ("d1", "X|80-200", "X", "X"),
                ("d2", "X|80-200", "X", "X"), ("u1", "Y|0-80", "Y", "UNK")]
        self.key = pd.DataFrame({"id": [r[0] for r in rows], "stratum": [r[1] for r in rows],
                                 "stratum_cells": 1000, "pred_label": [r[2] for r in rows]})
        self.labels = pd.DataFrame({"id": [r[0] for r in rows], "label": [r[3] for r in rows]})

    def test_rates_per_band_and_unsampled(self):
        rates = acc.misclassification_rates(self.key, self.labels, ["X", "Y", "Z"])
        np.testing.assert_allclose(rates[0][0][0], [0.75, 0.25, 0])           # mapped X above 80 m
        np.testing.assert_allclose(rates[0][0][1], [0, 1, 0])
        np.testing.assert_allclose(rates[1][0][0], [1, 0, 0])                 # mapped X below 80 m
        self.assertEqual(rates[0][1], ["Z"])                                  # never sampled: left uncorrected
        np.testing.assert_allclose(rates[0][0][2], [0, 0, 1])

    def test_corrected_cover(self):
        cover = pd.DataFrame({"X": [0.4, 0.4], "Y": [0.6, 0.6], "Z": [0.0, 0.0]})
        res = acc.correct_cover(cover, [10.0, 100.0], self.key, self.labels, ["X", "Y", "Z"], n_boot=50, seed=1)
        np.testing.assert_allclose(res.loc[0, ["X", "Y"]].astype(float), [0.3, 0.7])   # 0.4 x 0.75; 0.6 + 0.4 x 0.25
        np.testing.assert_allclose(res.loc[1, ["X", "Y"]].astype(float), [0.4, 0.6])   # below 80 m: no change
        self.assertTrue((res["X_lo"] <= res["X"]).all() and (res["X"] <= res["X_hi"]).all())
        again = acc.correct_cover(cover, [10.0, 100.0], self.key, self.labels, ["X", "Y", "Z"], n_boot=50, seed=1)
        np.testing.assert_array_equal(res["X_lo"].to_numpy(), again["X_lo"].to_numpy())


if __name__ == "__main__":
    unittest.main()
