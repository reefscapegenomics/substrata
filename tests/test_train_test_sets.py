"""``substrata train --test-sets`` (an external test set: a fixed split column) and ``--feature-cache`` (another
classifier's cached features, read only).

Photos: left half red, right half blue; points on the red half are class A, on the blue half class B. Training
photos and test photos are different files, as for two sites.
"""

# Standard Library
import csv
import os
import tempfile
import unittest
from unittest import mock

# Third-Party Libraries
import numpy as np
from PIL import Image

import test_pointfeatures as tpf  # loads substrata.pointfeatures / classification without the package

pf, cl, torch = tpf.pf, tpf.cl, tpf.torch
settings = pf.settings


def _photo(path):
    arr = np.zeros((280, 560, 3), np.uint8)
    arr[:, :280, 0] = 255
    arr[:, 280:, 2] = 255
    Image.fromarray(arr).save(path)
    return path


def _write_set(path, photo, prefix, n=6):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "cam_filepath", "cam_x", "cam_y"])
        for i in range(n):
            left = i % 2 == 0
            w.writerow([f"{prefix}_{i}", "A" if left else "B", photo, 60 + 20 * i if left else 340 + 20 * i, 140])


class TestCollation(unittest.TestCase):
    def test_split_column_only_with_test_files(self):
        with tempfile.TemporaryDirectory() as d:
            ptr, pte = _photo(os.path.join(d, "tr.png")), _photo(os.path.join(d, "te.png"))
            a, b = os.path.join(d, "site1.csv"), os.path.join(d, "site2.csv")
            _write_set(a, ptr, "s1")
            _write_set(b, pte, "s2")
            out = os.path.join(d, "train.csv")
            cl.collate_training_annotations([a, b], "*.csv", {"A", "B"}, out, d, prompt=False, test_files=[b])
            with open(out) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r["split"] for r in rows if r["id"].startswith("s1")}, {"train"})
            self.assertEqual({r["split"] for r in rows if r["id"].startswith("s2")}, {"test"})
            cl.collate_training_annotations([a, b], "*.csv", {"A", "B"}, out, d, prompt=False)
            with open(out) as f:
                header = next(csv.reader(f))
            self.assertEqual(header, list(settings.TRAIN_ANN_COLUMNS))      # default: no split column

    def test_read_training_points_honours_split(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.csv")
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "label", "cam_filepath", "cam_x", "cam_y", "split"])
                w.writerow(["x1", "A", "/a.png", 1, 1, "test"])
                w.writerow(["x2", "A", "/a.png", 1, 1, "train"])
                w.writerow(["x3", "A", "/a.png", 1, 1, ""])              # empty: the hash decides
            rows = pf.read_training_points(p, None)
            self.assertEqual([r["_split"] for r in rows[:2]], [2, 0])
            self.assertEqual(rows[2]["_split"], cl.split_for_id("x3", settings.TRAIN_SPLIT))


class TestGsdCache(unittest.TestCase):
    def test_extra_gsd_cache_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            row = {"id": "p1", "cam_filepath": "/x/a.png", "_x": 1.0, "_y": 2.0}
            other = os.path.join(d, "other.json")
            with open(other, "w") as f:
                f.write('{"%s": 0.25}' % pf.row_key(row))
            own = os.path.join(d, "own", "gsd.json")
            os.makedirs(os.path.dirname(own))
            with open(own, "w") as f:                       # unknown here (e.g. a plot since rebuilt)
                f.write('{"%s": null}' % pf.row_key(row))
            with mock.patch.object(pf, "estimate_gsd_from_projects", side_effect=AssertionError("not cached")):
                got = pf.resolve_training_gsd([row], own, extra_cache_path=other)
            self.assertEqual(got.tolist(), [0.25])
            with open(other) as f:
                self.assertEqual(f.read(), '{"%s": 0.25}' % pf.row_key(row))     # the other cache is untouched


@unittest.skipIf(torch is None, "requires torch")
class TestTrainWithTestSets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ptr, self.pte = _photo(os.path.join(d, "train.png")), _photo(os.path.join(d, "test.png"))
        a, b = os.path.join(d, "site1.csv"), os.path.join(d, "site2.csv")
        _write_set(a, self.ptr, "s1")
        _write_set(b, self.pte, "s2")
        self.ann = os.path.join(d, "training_annotations.csv")
        cl.collate_training_annotations([a, b], "*.csv", {"A", "B"}, self.ann, d, prompt=False, test_files=[b])
        self.model = tpf.FakeBackbone()

    def tearDown(self):
        self.tmp.cleanup()

    def _train(self, out, **kw):
        os.makedirs(out, exist_ok=True)
        calib_rows = []
        real = pf._calibration_features

        def spy(rows, *a, **k):
            calib_rows.extend(rows)
            return real(rows, *a, **k)

        with mock.patch.object(pf, "load_backbone", lambda *a, **k: self.model), \
                mock.patch.object(pf, "_calibration_features", spy):
            clf, run = pf.train_point_classifier(self.ann, {"A": "A", "B": "B"}, out, os.path.join(out, "m.pt"),
                                                 feature_scale=0.5, window=56, n_jobs=1, **kw)
        return clf, run, calib_rows

    def test_train_on_sets_test_on_test_sets(self):
        out = os.path.join(self.d, "run1")
        clf, run, calib_rows = self._train(out)
        self.assertEqual(sum(run["counts"]["train"].values()), 6)            # every --sets point trains
        self.assertEqual(sum(run["counts"]["validation"].values()), 0)
        self.assertEqual(sum(run["counts"]["test"].values()), 6)
        self.assertEqual(run["evaluation"]["test"]["accuracy"], 1.0)         # red vs blue: separable
        self.assertEqual({r["cam_filepath"] for r in calib_rows}, {self.ptr})  # calibration: training photos only
        with open(os.path.join(out, "test_predictions.csv")) as f:
            preds = list(csv.DictReader(f))
        self.assertEqual(sorted(r["id"] for r in preds), [f"s2_{i}" for i in range(6)])
        self.assertTrue(all(r["predicted"] == r["training_class"] for r in preds))
        self.assertIn("p_A", preds[0])

    def test_feature_cache_reused(self):
        first = os.path.join(self.d, "run1")
        self._train(first)
        calls = self.model.calls
        self._train(os.path.join(self.d, "run2"), feature_cache=first)
        self.assertEqual(self.model.calls, calls)                             # nothing extracted again


if __name__ == "__main__":
    unittest.main()
