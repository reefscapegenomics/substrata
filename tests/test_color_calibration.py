"""Colour calibration from ColorChecker cards read at full resolution (substrata.color_calibration).

A synthetic plot: four cards (tilted, in model units of 0.2 m) whose chart faces carry the reference patch
colours through a known degradation, plus off-face clutter, written as a PLY (scanned) and as a stratified
copy (read box by box).
"""

import os
import shutil
import tempfile
import unittest

import numpy as np

from substrata import settings
from substrata import color_calibration as cc

MPU = 0.2  # metres per model unit
REF = np.array([p[3:6] for p in settings.COLORCHECKER_CLASSIC_PATCHES], float)
# the "camera": measured = degrade(reference); the fitted correction should undo it
DEGRADE = {"model": "srgb_affine", "matrix": np.array([[0.55, 0.05, 0.0], [0.02, 0.85, 0.03], [0.0, 0.08, 0.8]]),
           "offset": np.array([8.0, 20.0, 20.0])}
CARDS = [["t1", "t2", "t3", "t4", "a"], ["t5", "t6", "t7", "t8", "b"],
         ["t9", "t10", "t11", "t12", "c"], ["t13", "t14", "t15", "t16", "d"]]


def _frame(origin, tilt):
    """(eu, ev, n) unit axes of a card plane tilted about x by `tilt` radians."""
    eu = np.array([1.0, 0, 0])
    ev = np.array([0, np.cos(tilt), np.sin(tilt)])
    return eu, ev, np.cross(eu, ev)


def _card_points(origin, tilt, degrade=DEGRADE, shift_mm=(0.0, 0.0), step_mm=0.7, rng=None,
                 saturate=(), holes=()):
    """Face points (model units) and colours of one card, its four targets (tl, bl, tr, br), and clutter."""
    rng = rng or np.random.default_rng(0)
    eu, ev, n = _frame(origin, tilt)
    u0, v0 = settings.COLORCHECKER_MARKER_U_MIN, settings.COLORCHECKER_MARKER_V_MIN
    u1, v1 = settings.COLORCHECKER_MARKER_U_MAX, settings.COLORCHECKER_MARKER_V_MAX
    W, H = 0.090, 0.060  # patch grid size (m): chart uv 0..1
    to_m = lambda u, v: (np.asarray(u) * W, np.asarray(v) * H)  # noqa: E731
    ox = origin / MPU
    point = lambda u, v: ox[None] + (np.outer(to_m(u, v)[0], eu) + np.outer(to_m(u, v)[1], ev)) / MPU  # noqa
    targets = point(np.array([u0, u0, u1, u1]), np.array([v0, v1, v0, v1]))
    # face points on a grid over the marker quad (+ margin)
    us = np.arange(u0 - 0.1, u1 + 0.1, step_mm / 1000 / W)
    vs = np.arange(v0 - 0.1, v1 + 0.1, step_mm / 1000 / H)
    U, V = np.meshgrid(us, vs)
    U, V = U.ravel(), V.ravel()
    xyz = point(U, V) + n[None] * rng.normal(0, 0.0003 / MPU, len(U))[:, None]
    # colours: the pattern is drawn shifted by shift_mm relative to the targets
    pu, pv = U - shift_mm[0] / 1000 / W, V - shift_mm[1] / 1000 / H
    col = np.full((len(U), 3), 25.0)
    ci, ri = np.floor(pu * 6).astype(int), np.floor(pv * 4).astype(int)
    fu, fv = pu * 6 - ci, pv * 4 - ri
    inside = (ci >= 0) & (ci < 6) & (ri >= 0) & (ri < 4) & (np.abs(fu - 0.5) < 0.42) & (np.abs(fv - 0.5) < 0.42)
    idx = ri * 6 + ci
    col[inside] = cc.apply_correction(REF[idx[inside]], degrade)
    for j in saturate:
        col[inside & (idx == j)] = 255.0
    keep = ~np.isin(np.where(inside, idx, -1), holes)
    col = np.clip(col + rng.normal(0, 2.0, col.shape), 0, 255)
    xyz, col = xyz[keep], col[keep]
    # clutter 1-3 cm in front of the face (e.g. a diver's hand): random colours, must be ignored
    k = 4000
    cl = point(rng.uniform(0, 1, k), rng.uniform(0, 1, k)) + n[None] * rng.uniform(0.01, 0.03, k)[:, None] / MPU
    return np.vstack([xyz, cl]), np.vstack([col, rng.uniform(0, 255, (k, 3))]), targets


def _write_ply(path, xyz, rgb):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec = np.empty(len(xyz), dt)
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["red"], rec["green"], rec["blue"] = np.round(np.clip(rgb, 0, 255)).astype(np.uint8).T
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rec)}\nproperty float x\n"
                 "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
                 "property uchar blue\nend_header\n").encode())
        f.write(rec.tobytes())


def _plot(d, name="plot", odd_card=None, card_kw=None, cards=CARDS):
    """Write a 4-card plot PLY and markers; returns (ply path, markers dict)."""
    rng = np.random.default_rng(1)
    xs, cs, markers = [], [], {}
    for i, labels in enumerate(cards):
        kw = dict((card_kw or {}).get(i, {}))
        if odd_card == i:
            kw["degrade"] = {"model": "srgb_affine", "matrix": np.diag([1.1, 0.5, 0.4]),
                             "offset": np.array([60.0, 0.0, 0.0])}
        x, c, t = _card_points(np.array([i * 0.5, i * 0.3, 0.1 * i]) / MPU, 0.3 + 0.2 * i, rng=rng, **kw)
        xs.append(x)
        cs.append(c)
        markers.update({lab: tt for lab, tt in zip(labels[:4], t)})
    bg = rng.uniform(-1, 15, (20000, 3))  # the rest of the plot
    xs.append(bg)
    cs.append(rng.uniform(0, 255, (20000, 3)))
    path = os.path.join(d, f"{name}.ply")
    _write_ply(path, np.vstack(xs), np.vstack(cs))
    return path, markers


class TestColourMaths(unittest.TestCase):
    def test_delta_e2000_reference_pairs(self):
        # Sharma, Wu & Dalal (2005), table 1, pairs 1-3
        lab1 = np.array([[50, 2.6772, -79.7751], [50, 3.1571, -77.2803], [50, 2.8361, -74.0200]])
        lab2 = np.array([[50, 0, -82.7485]] * 3)
        np.testing.assert_allclose(cc.delta_e2000(lab1, lab2), [2.0425, 2.8615, 3.4412], atol=1e-4)

    def test_srgb_round_trip(self):
        v = np.linspace(0, 255, 52)[:, None].repeat(3, 1)
        np.testing.assert_allclose(cc.linear_to_srgb(cc.srgb_to_linear(v)), v, atol=1e-9)

    def test_models_recover_their_own_distortion(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(20, 230, (40, 3))
        for model, true in (("srgb_affine", {"matrix": np.array([[0.9, 0.1, 0], [0, 1.1, 0.05], [0.02, 0, 0.8]]),
                                              "offset": np.array([5.0, -3.0, 10.0])}),
                            ("linear_affine", {"matrix": np.array([[1.3, 0.1, 0], [0, 0.9, 0.05], [0.0, 0, 0.7]]),
                                               "offset": np.array([0.01, 0.0, 0.02])}),
                            ("linear_diagonal", {"matrix": np.diag([1.5, 1.0, 0.8]),
                                                 "offset": np.array([0.0, 0.01, 0.0])})):
            with self.subTest(model=model):
                y = cc.apply_correction(x, dict(true, model=model))
                ok = (y > 1).all(1) & (y < 254).all(1)  # (no clipping)
                fit = cc.fit_correction(x[ok], y[ok], model)
                np.testing.assert_allclose(cc.apply_correction(x[ok], fit), y[ok], atol=1e-6)

    def test_robust_fit_down_weights_outliers(self):
        rng = np.random.default_rng(4)
        x = rng.uniform(20, 230, (60, 3))
        y = cc.apply_correction(x, {"matrix": np.eye(3) * 0.9, "offset": np.full(3, 10.0)})
        y[:5] = rng.uniform(0, 255, (5, 3))
        corr, w = cc.fit_correction_robust(x, y, "srgb_affine")
        self.assertTrue((w[:5] < 0.5).all() and (w[5:] > 0.9).mean() > 0.9)
        np.testing.assert_allclose(corr["matrix"], np.eye(3) * 0.9, atol=0.02)

    def test_validate_correction(self):
        c = cc.validate_correction({"matrix": np.eye(3).tolist(), "offset": [0, 0, 0]})
        self.assertEqual(c["model"], "srgb_affine")  # (the default)
        with self.assertRaises(ValueError):
            cc.validate_correction({"model": "cubic", "matrix": np.eye(3), "offset": np.zeros(3)})
        with self.assertRaises(ValueError):
            cc.validate_correction({"matrix": np.eye(2), "offset": np.zeros(3)})


class TestCardCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.ply, cls.markers = _plot(cls.tmp, card_kw={1: {"shift_mm": (2.0, -1.5)}, 2: {"saturate": [18]},
                                                       3: {"holes": [5]}})
        cls.strat = os.path.join(cls.tmp, "strat", "plot.ply")
        os.makedirs(os.path.dirname(cls.strat))
        from substrata.stratified import stratify_ply

        stratify_ply(cls.ply, cls.strat, cluster_size=20000, progress=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, ply=None, **kw):
        return cc.ColorCalibration(ply or self.strat, self.markers, MPU, cards=CARDS, progress=False, **kw).run()

    def test_recovers_the_correction(self):
        cal = self._run()
        self.assertEqual(cal.stats["n_cards"], 4)
        self.assertLess(cal.stats["de_after"], 1.0)
        self.assertGreater(cal.stats["de_before"], 8)
        self.assertLess(cal.stats["de_card_out"], 1.5)
        inv = cc.apply_correction(cc.apply_correction(REF, DEGRADE), cal.correction)
        self.assertLess(np.median(cc.delta_e(inv, REF)), 1.0)
        self.assertEqual(set(cal.comparison["model"]), set(cc.MODELS))

    def test_face_ignores_clutter(self):
        cal = self._run()
        for card in cal.cards:
            self.assertLess(card.plane_rms_m, 0.001)
        t = cal.table[cal.table["status"] == "ok"]
        self.assertLess(t["mad"].max(), 10)  # (clutter colours are random)

    def test_refinement_finds_the_shifted_grid(self):
        cal = self._run()
        np.testing.assert_allclose(cal.cards[1].shift_m * 1000, [2.0, -1.5], atol=0.51)
        np.testing.assert_allclose(cal.cards[0].shift_m * 1000, [0.0, 0.0], atol=0.51)
        self.assertTrue((self._run(refine=False).cards[1].shift_m == 0).all())

    def test_saturated_and_sparse_patches_are_left_out(self):
        t = self._run().table.set_index(["card", "patch"])
        self.assertEqual(t.loc[(2, 18), "status"], "saturated")
        self.assertEqual(t.loc[(3, 5), "status"], "few_points")
        self.assertEqual((t["status"] == "ok").sum(), 94)

    def test_stratified_and_scanned_reads_agree(self):
        a, b = self._run().table, self._run(ply=self.ply).table
        np.testing.assert_allclose(a[["meas_r", "meas_g", "meas_b"]].to_numpy(float),
                                   b[["meas_r", "meas_g", "meas_b"]].to_numpy(float), atol=1e-9)
        np.testing.assert_array_equal(a["n"], b["n"])

    def test_exclude_and_missing_targets(self):
        cal = self._run(exclude=["b", 3])
        self.assertEqual(cal.stats["n_cards"], 2)
        self.assertTrue(cal.cards[1].excluded and cal.cards[3].excluded)
        markers = {k: v for k, v in self.markers.items() if k != "t1"}
        cal = cc.ColorCalibration(self.strat, markers, MPU, cards=CARDS, progress=False).run()
        self.assertTrue((cal.table[cal.table["card"] == 0]["status"] == "no_card").all())
        with self.assertRaises(ValueError):
            cc.ColorCalibration(self.strat, self.markers, MPU, cards=CARDS, exclude=["nope"])

    def test_yaml_entry_and_pdf(self):
        cal = self._run()
        e = cal.yaml_entry()
        self.assertEqual(e["model"], settings.COLOR_CALIBRATION_MODEL)
        self.assertEqual(e["fit_patches"], "94/96")
        np.testing.assert_allclose(cc.validate_correction(e)["matrix"], cal.correction["matrix"], atol=1e-5)
        pdf = os.path.join(self.tmp, "qc.pdf")
        cal.save_pdf(pdf)
        self.assertGreater(os.path.getsize(pdf), 10000)


class TestOutlierCard(unittest.TestCase):
    def test_odd_card_is_flagged_and_can_be_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            ply, markers = _plot(d, odd_card=2)
            cal = cc.ColorCalibration(ply, markers, MPU, cards=CARDS, progress=False).run()
            t = cal.table
            self.assertLess(t.loc[t["card"] == 2, "weight"].mean(), t.loc[t["card"] != 2, "weight"].mean())
            self.assertEqual(cal.stats["inconsistent_cards"], ["c"])
            self.assertIn("check: c", cal.summary())
            cal = cc.ColorCalibration(ply, markers, MPU, cards=CARDS, exclude=["c"], progress=False).run()
        self.assertEqual(cal.stats["inconsistent_cards"], [])
        self.assertLess(cal.stats["de_after"], 1.0)


class TestCommand(unittest.TestCase):
    def test_colors_writes_pdf_and_yaml(self):
        import sys
        from unittest import mock

        import yaml

        # other test files leave stub substrata.* modules (no file) in sys.modules: use the real ones here
        with mock.patch.dict(sys.modules), tempfile.TemporaryDirectory() as d:
            for name in [n for n in sys.modules if n == "substrata" or n.startswith("substrata.")]:
                if getattr(sys.modules[name], "__file__", None) is None:
                    del sys.modules[name]
            from substrata import cli
            from substrata.initializer import ProjectInitializer

            proj = os.path.join(d, "plot")
            os.makedirs(proj)
            _ply, markers = _plot(proj, cards=settings.RGL_COLOR_CALIBRATIONS)  # (the project's card labels)
            with open(os.path.join(proj, "plot_markers.csv"), "w") as f:
                f.write("id,x,y,z,label\n")
                for i, (k, v) in enumerate(markers.items()):
                    f.write(f"{i},{v[0]},{v[1]},{v[2]},{k}\n")
            W = np.diag([MPU, MPU, MPU, 1.0])
            with open(os.path.join(proj, "plot.yaml"), "w") as f:
                f.write("# keep\nid: plot\nply: plot.ply\nmarkers: plot_markers.csv\n"
                        f"world_transform: {W.tolist()}\n")
            cwd = os.getcwd()
            try:
                os.chdir(proj)
                cli.handle_colors(cli.build_parser().parse_args(["colors", "--no-preview"]))
            finally:
                os.chdir(cwd)
            self.assertTrue(os.path.exists(os.path.join(proj, "plot_colorcal.pdf")))
            with open(os.path.join(proj, "plot.yaml")) as f:
                text = f.read()
            self.assertTrue(text.startswith("# keep\n"))
            entry = yaml.safe_load(text)["color_correction"]
            self.assertEqual(entry["model"], "srgb_affine")
            self.assertLess(entry["fit_de00"], 1.0)
            self.assertEqual(ProjectInitializer(path=proj).color_correction["model"], "srgb_affine")


if __name__ == "__main__":
    unittest.main()
