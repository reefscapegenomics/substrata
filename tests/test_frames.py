"""Tests for ``substrata.frames`` (NumPy only: loaded straight from src/)."""

# Standard Library
import importlib.util
import unittest
from pathlib import Path

# Third-party
import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "src" / "substrata" / "frames.py"
_spec = importlib.util.spec_from_file_location("_frames_under_test", _PATH)
frames = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frames)


def _rot(axis, deg):
    """3x3 rotation about a unit axis (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class TestRotationPart(unittest.TestCase):
    def test_similarity(self):
        R = _rot([1, 2, 3], 70)
        T = np.eye(4)
        T[:3, :3] = 0.2134 * R
        T[:3, 3] = [27.0, 6.6, -16.7]
        np.testing.assert_allclose(frames.rotation_part(T), R, atol=1e-12)
        self.assertAlmostEqual(frames.uniform_scale(T), 0.2134)

    def test_identity_and_3x3(self):
        np.testing.assert_allclose(frames.rotation_part(np.eye(4)), np.eye(3))
        np.testing.assert_allclose(frames.rotation_part(3 * np.eye(3)), np.eye(3))

    def test_nearest_rotation_of_a_skewed_block(self):
        R = _rot([0, 0, 1], 30)
        M = R @ np.diag([1.0, 1.02, 0.99])
        Q = frames.rotation_part(M)
        np.testing.assert_allclose(Q @ Q.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(Q), 1.0)
        self.assertLess(np.abs(Q - R).max(), 0.02)

    def test_reflection_or_singular_is_none(self):
        self.assertIsNone(frames.rotation_part(np.diag([1.0, 1.0, -1.0, 1.0])))
        self.assertIsNone(frames.rotation_part(np.diag([1.0, 1.0, 0.0, 1.0])))


if __name__ == "__main__":
    unittest.main()
