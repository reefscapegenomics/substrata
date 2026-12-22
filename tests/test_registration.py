"""Tests for the surface registration behind ``substrata align``.

They need open3d, scipy and torch, so they are skipped outside the conda
environment. The reef is synthetic: a slope with random colonies.
"""

# Standard Library
import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

# Third-Party
import numpy as np

try:
    import open3d  # noqa: F401
    import scipy  # noqa: F401
    import torch  # noqa: F401

    from substrata import registration, settings
except Exception:  # noqa: BLE001 - any import failure -> skip
    registration = None

needs_deps = unittest.skipIf(registration is None, "needs open3d, scipy and torch")


def _reef(n, seed, x=(0, 12), y=(0, 6), changed=0, bend=0.0):
    """n points (m) of one reef surface; ``changed`` colonies differ per seed."""
    fixed, rng = np.random.default_rng(5), np.random.default_rng(seed)
    c = np.c_[fixed.uniform(-1, 13, 260), fixed.uniform(-1, 7, 260)]
    r, h = fixed.uniform(0.12, 0.5, 260), fixed.uniform(0.05, 0.45, 260)
    if changed:
        c[:changed] = np.c_[rng.uniform(0, 12, changed), rng.uniform(0, 6, changed)]
    p = np.c_[rng.uniform(*x, n), rng.uniform(*y, n)]
    z = 0.25 * p[:, 1] + bend * ((p[:, 0] - 6) / 6) ** 2
    for (cx, cy), ri, hi in zip(c, r, h):
        d2 = ((p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2) / ri**2
        near = d2 < 1
        z[near] += hi * np.sqrt(1 - d2[near])
    return np.c_[p, z + rng.normal(0, 0.003, n)]


def _similarity(scale, yaw, tilt=0.1, shift=(30.0, -12.0, 5.0)):
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(tilt), np.sin(tilt)
    R = np.array([[1, 0, 0], [0, a, -b], [0, b, a]]) @ np.array(
        [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    )
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale * R, shift
    return T


def _apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


@needs_deps
class TestRegisterSurfaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # a coarser scale search than the default: enough here, and quick on a CPU
        cls.patches = [mock.patch.object(settings, "ALIGN_SCALE_RANGE", (0.75, 1.4))]
        for p in cls.patches:
            p.start()
        cls.dst = _reef(250_000, 1)
        # later survey: part of the area, 40 colonies elsewhere, another frame
        cls.world = _reef(200_000, 2, x=(2, 12), y=(0, 5.5), changed=40)
        cls.to_src = _similarity(scale=7.0, yaw=2.4)
        cls.src = _apply(cls.to_src, cls.world)
        cls.up = cls.to_src[:3, 2] / 7.0
        cls.fit = registration.register_surfaces(
            cls.src, cls.dst, cls.up, np.array([0, 0, 1.0]),
            src_scale=1 / 7.0 / 1.25,  # scale bars 25 % off
            dst_scale=1.0,
        )

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()

    def _error(self, transform):
        moved = _apply(transform, self.src)
        return np.linalg.norm(moved - self.world, axis=1)

    def test_recovers_pose_and_scale_despite_change_and_wrong_scale_bars(self):
        self.assertLess(np.percentile(self._error(self.fit.transform), 95), 0.01)
        self.assertAlmostEqual(self.fit.scale, 1 / 7.0, delta=0.001 / 7)
        self.assertAlmostEqual(self.fit.scale_vs_hint, 1.25, delta=0.01)

    def test_reports_a_reliable_fit(self):
        self.assertTrue(self.fit.is_reliable)
        self.assertGreater(self.fit.distinctness, settings.ALIGN_DISTINCT)
        self.assertIn("score", self.fit.metrics())

    def test_other_reef_is_not_reliable(self):
        rng = np.random.default_rng(9)
        k = rng.uniform(-3, 3, (40, 2))
        ph = rng.uniform(0, 6.28, 40)
        p = np.c_[rng.uniform(0, 12, 200_000), rng.uniform(0, 6, 200_000)]
        z = 0.05 * np.sin(p @ k.T * 2 + ph).sum(1)
        fit = registration.register_surfaces(
            np.c_[p, z], self.dst, np.array([0, 0, 1.0]), np.array([0, 0, 1.0]),
            src_scale=1.0, dst_scale=1.0,
        )
        self.assertFalse(fit.is_reliable)

    def test_refine_improves_a_close_start(self):
        start = np.eye(4)
        start[:3, 3] = 0.05, -0.06, 0.04
        start = start @ np.linalg.inv(self.to_src)
        fit = registration.refine_registration(
            self.src, self.dst, start, dst_scale=1.0
        )
        self.assertLess(np.percentile(self._error(fit.transform), 95), 0.01)
        self.assertIsNone(fit.score)
        self.assertTrue(fit.is_reliable)

    def test_refine_without_overlap_raises(self):
        far = np.eye(4)
        far[0, 3] = 500
        with self.assertRaises(ValueError):
            registration.refine_registration(self.dst, self.dst, far, dst_scale=1.0)

    def test_rigid_keeps_scale(self):
        T = _similarity(1.0, 1.0)
        fit = registration.register_surfaces(
            _apply(T, self.world), self.dst, T[:3, 2], np.array([0, 0, 1.0]),
            dst_scale=1.0, fit_scale=False,
        )
        self.assertAlmostEqual(fit.scale, 1.0, places=9)
        err = np.linalg.norm(_apply(fit.transform @ T, self.world) - self.world, axis=1)
        self.assertLess(np.percentile(err, 95), 0.01)

    def test_works_without_cameras(self):
        fit = registration.register_surfaces(
            self.src, self.dst, src_scale=1 / 7.0, dst_scale=1.0
        )
        self.assertLess(np.percentile(self._error(fit.transform), 95), 0.01)

    def test_bend_shows_in_residual_shifts(self):
        flat = registration.residual_shifts(self.world, self.dst, np.eye(4), 1.0)
        bent = _reef(200_000, 3, bend=0.08)
        shifts = registration.residual_shifts(bent, self.dst, np.eye(4), 1.0)
        self.assertLess(flat.rms_m, 0.01)
        self.assertGreater(shifts.rms_m, 0.02)
        self.assertLess(shifts.unexplained_m, 0.6 * shifts.rms_m)

    def test_full_gpu_falls_back_to_the_cpu(self):
        real, used = registration._search_on, []

        def full(*args):
            used.append(args[-2:])
            if args[-2] != "cpu":
                raise torch.cuda.OutOfMemoryError("full")
            return real(*args)

        up = np.array([0, 0, 1.0])
        x = registration._level(self.dst, up, 1.0)[1]
        with mock.patch.object(registration, "_search_on", full):
            found = registration._search(
                x, x, [1.0], 0.25, 128, 30.0, 1, 20_000, "cuda"
            )
        self.assertEqual(used, [("cuda", 1), ("cuda", 4), ("cuda", 16), ("cpu", 1)])
        self.assertEqual((found[0].yaw, found[0].x, found[0].y), (0.0, 0.0, 0.0))

    def test_too_few_points(self):
        with self.assertRaises(ValueError):
            registration.register_surfaces(self.src[:50], self.dst)


@needs_deps
class TestInputs(unittest.TestCase):
    def test_camera_up_vector(self):
        # cameras look along their own +z: straight down here
        down = np.diag([1.0, -1.0, -1.0, 1.0]).tolist()
        cams = {
            "0": {"transform": down, "center": [0, 0, 1]},
            "1": {"transform": None, "center": None},
        }
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.json")
            with open(path, "w") as f:
                json.dump({"cameras": cams}, f)
            np.testing.assert_allclose(registration.camera_up_vector(path), [0, 0, 1])
            with open(path, "w") as f:
                json.dump({"cameras": {"1": cams["1"]}}, f)
            self.assertIsNone(registration.camera_up_vector(path))

    def _write_ply(self, path, xyz):
        rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
        rec["x"], rec["y"], rec["z"] = xyz.T
        with open(path, "wb") as f:
            f.write(
                b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                b"property float x\nproperty float y\nproperty float z\n"
                b"end_header\n" % len(xyz)
            )
            f.write(rec.tobytes())

    def test_sample_ply_points_is_even(self):
        xyz = np.c_[np.arange(10_000.0), np.zeros(10_000), np.zeros(10_000)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.ply")
            self._write_ply(path, xyz)
            some = registration.sample_ply_points(path, 1000)
            self.assertLessEqual(len(some), 1000)
            self.assertAlmostEqual(some[:, 0].mean(), 5000, delta=100)
            # any first part covers the whole cloud too
            self.assertGreater(np.ptp(some[:200, 0]), 9000)
            self.assertEqual(len(registration.sample_ply_points(path, 50_000)), 10_000)


@needs_deps
class TestAlignCommand(unittest.TestCase):
    """A fit that is probably wrong is not stored unless forced."""

    def _run(self, reliable, force):
        from substrata import cli

        fit = registration.RegistrationResult(
            np.eye(4), 0.8, 0.9, 1.0, 1.0, score=0.8 if reliable else 0.1,
            distinctness=2.0,
        )
        init = SimpleNamespace(
            world_transform=np.eye(4), save_config_to_yaml=mock.Mock()
        )
        info = {"ply": __file__, "cams_meta_json": None, "init": init,
                "world_transform": np.eye(4), "scale_factor": 1.0}
        args = SimpleNamespace(
            source="a", target="b", cameras=False, refine=False, max_residual=None,
            output_yaml="out.yaml", as_parent=False, as_baseline=False, pdf=None,
            points=None, method="surface", no_scaling=False, voxel_size=None,
            force=force,
        )
        with mock.patch.object(cli, "_load_align_input", return_value=info), \
                mock.patch.object(cli, "_align_on_surfaces", return_value=fit), \
                mock.patch.object(registration, "sample_ply_points"), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.handle_align(args)
        return init.save_config_to_yaml

    def test_reliable_fit_is_written(self):
        self._run(True, False).assert_called_once_with("out.yaml")

    def test_unreliable_fit_is_refused(self):
        with self.assertRaises(SystemExit):
            self._run(False, False)

    def test_force_writes_it(self):
        self._run(False, True).assert_called_once_with("out.yaml")

    def _saved_run(self, d, **options):
        """handle_align on a saved fit; returns the mocked YAML writer."""
        from substrata import cli

        init = SimpleNamespace(
            world_transform=np.eye(4), save_config_to_yaml=mock.Mock(), id=None
        )
        info = {"ply": __file__, "cams_meta_json": None, "init": init,
                "world_transform": np.eye(4), "scale_factor": 1.0}
        args = dict(
            source="a", target="b", cameras=False, refine=False, max_residual=None,
            output_yaml=None, as_parent=False, as_baseline=False, pdf=None,
            points=None, method="surface", no_scaling=False, voxel_size=None,
            force=False, fit=None, save_fit=None,
        )
        args.update(options)
        T = np.eye(4)
        T[:3, 3] = (1, 2, 3)
        fit = registration.RegistrationResult(
            T, 0.8, 0.9, 1.0, 1.0, score=self.score, distinctness=2.0,
            shifts=registration.ResidualShifts(np.ones((4, 3)), np.zeros((4, 3)),
                                               0.02, 0.01),
        )
        with mock.patch.object(cli, "_load_align_input", return_value=info), \
                mock.patch.object(cli, "_align_on_surfaces", return_value=fit) as f, \
                mock.patch.object(registration, "sample_ply_points"), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.handle_align(SimpleNamespace(**args))
        return init, f

    def test_saved_fit_is_used_again_without_fitting(self):
        self.score = 0.8
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "fit.json")
            self._saved_run(d, save_fit=path)
            init, fitted = self._saved_run(d, fit=path, output_yaml="out.yaml")
        fitted.assert_not_called()
        init.save_config_to_yaml.assert_called_once_with("out.yaml")
        np.testing.assert_allclose(init.world_transform[:3, 3], (1, 2, 3))

    def test_saved_unreliable_fit_still_needs_force(self):
        self.score = 0.1
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "fit.json")
            self._saved_run(d, save_fit=path)
            with self.assertRaisesRegex(SystemExit, "probably wrong"):
                self._saved_run(d, fit=path, output_yaml="out.yaml")
            init, _ = self._saved_run(d, fit=path, output_yaml="out.yaml", force=True)
        init.save_config_to_yaml.assert_called_once_with("out.yaml")

    def test_saved_fit_of_another_pair_is_refused(self):
        self.score = 0.8
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "fit.json")
            self._saved_run(d, save_fit=path)
            with self.assertRaisesRegex(SystemExit, "is the fit of a to b"):
                self._saved_run(d, fit=path, source="b", target="a")

    def test_result_survives_json(self):
        import json

        a = registration.RegistrationResult(
            np.diag([2.0, 2, 2, 1]), 0.7, 0.8, 2.0, 1.01,
            shifts=registration.ResidualShifts(np.ones((2, 3)), np.ones((2, 3)), 1, 2),
        )
        b = registration.RegistrationResult.from_dict(json.loads(json.dumps(a.to_dict())))
        self.assertEqual(a.metrics(), b.metrics())
        np.testing.assert_array_equal(a.transform, b.transform)
        np.testing.assert_array_equal(a.shifts.centres, b.shifts.centres)


if __name__ == "__main__":
    unittest.main()
