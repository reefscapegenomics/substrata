"""OrthoMap surface views: ``color_mode="surface"``, ``surface_xyz``, ``shading``, ``view_matrix`` and ``from_view``.

- surface mode shows the layer nearest the viewer (the upper of two planes from above, the lower from below), where
  the mean mixes them.
- ``surface_xyz`` holds the world position of the point shown in each pixel; ``fill_gaps`` fills it too.
- ``from_view`` keeps world up pointing up in the image, and puts the chosen azimuth at the top of a top-down view.
- with a camera ``distance`` the view is in perspective (nearer things larger, raster and ``project`` agree; a far
  camera gives the parallel view);
- shading darkens a slope facing away from the light; a non-rotation ``view_matrix`` is refused.
"""
import unittest

import numpy as np

try:
    from substrata.ortho import OrthoMap
    from substrata.pointclouds import SimplePointCloud
except Exception:  # noqa: BLE001 - heavy deps missing: skip
    OrthoMap = None


def _two_planes(n=20_000):
    """A red plane at z = 1 over a blue plane at z = 0, both 1 x 1 m."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1, (2 * n, 2))
    z = np.r_[np.ones(n), np.zeros(n)]
    col = np.r_[np.tile([1.0, 0, 0], (n, 1)), np.tile([0, 0, 1.0], (n, 1))]
    return SimplePointCloud(np.c_[xy, z], col)


@unittest.skipIf(OrthoMap is None, "substrata not importable")
class TestSurfaceMode(unittest.TestCase):
    def test_nearest_layer_wins(self):
        pcd = _two_planes()
        top = OrthoMap(pcd, pixel_width=40, color_mode="surface")
        mid = top.image[5:35, 5:35].reshape(-1, 3)
        self.assertTrue((mid[:, 0] == 255).all() and (mid[:, 2] == 0).all())     # red only
        below = OrthoMap(pcd, up_vector=[0, 0, -1], pixel_width=40, color_mode="surface")
        self.assertTrue((below.image[5:35, 5:35, 2] == 255).all())               # blue from below
        mean = OrthoMap(pcd, pixel_width=40, color_mode="mean")
        self.assertTrue((mean.image[5:35, 5:35, 0] < 255).all())                 # the mean mixes them
        self.assertIsNone(mean.surface_xyz)

    def test_surface_xyz_and_fill(self):
        pcd = _two_planes()
        om = OrthoMap(pcd, pixel_width=40, color_mode="surface")
        xyz = om.surface_xyz
        self.assertEqual(xyz.shape, (om.height, om.width, 3))
        np.testing.assert_allclose(xyz[5:35, 5:35, 2], 1.0)                      # the upper plane
        px = np.floor(om.project(xyz[20, 10])).astype(int)
        self.assertEqual(tuple(px), (10, 20))                                    # the point shown is in its pixel
        om.image[20, 10] = 255
        om.surface_xyz[20, 10] = np.nan
        self.assertEqual(om.fill_gaps(max_gap_px=4, method="average"), 1)
        self.assertTrue(np.isfinite(om.surface_xyz[20, 10]).all())


    def test_close_gaps(self):
        pcd = _two_planes()
        om = OrthoMap(pcd, pixel_width=70, color_mode="surface", mask_bbox=([-0.2, -0.2], [1.2, 1.2]))
        cols = np.flatnonzero(np.isfinite(om.surface_xyz[35, :, 0]))
        slit = (slice(33, 37), slice(cols[-1] - 7, cols[-1] + 1))             # 4 px wide, open to the background
        om.image[slit] = 255
        om.surface_xyz[slit] = np.nan
        background = int((~np.isfinite(om.surface_xyz[..., 0])).sum()) - 4 * 8
        self.assertGreaterEqual(om.close_gaps(width_px=3), 0.75 * 4 * 8)        # the slit (its mouth rounds off)
        self.assertLessEqual(int((~np.isfinite(om.surface_xyz[..., 0])).sum()), background + 8)   # background kept


@unittest.skipIf(OrthoMap is None, "substrata not importable")
class TestFromView(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0, 10, (30_000, 3))
        p[:, 2] = -0.5 * p[:, 1]                                                 # slope down towards +y
        self.pcd = SimplePointCloud(p, np.full((len(p), 3), 0.5))

    def test_world_up_is_image_up(self):
        for az, el in ((0, 35), (90, 20), (200, 60)):
            om = OrthoMap.from_view(self.pcd, azimuth=az, elevation=el, pixel_width=200)
            a, b = om.project([5.0, 5.0, 0.0]), om.project([5.0, 5.0, 1.0])
            self.assertAlmostEqual(a[0], b[0], places=6)                        # same column
            self.assertLess(b[1], a[1])                                          # higher z: higher on the image

    def test_top_down_azimuth_at_top(self):
        om = OrthoMap.from_view(self.pcd, azimuth=90, elevation=90, pixel_width=200)
        west, east = om.project([0.0, 5.0, 0.0]), om.project([10.0, 5.0, 0.0])
        self.assertLess(east[1], west[1])                                        # +x (azimuth 90) at the top

    def test_perspective(self):
        par = OrthoMap.from_view(self.pcd, azimuth=0, elevation=30, pixel_width=300)
        per = OrthoMap.from_view(self.pcd, azimuth=0, elevation=30, pixel_width=300, distance=30.0)
        # two equal 2 m segments across the view, near and far: equal in the parallel view, the near one longer
        near = [np.array([4.0, 1.0, -0.5]), np.array([6.0, 1.0, -0.5])]
        far = [np.array([4.0, 9.0, -4.5]), np.array([6.0, 9.0, -4.5])]
        length = lambda om, seg: np.linalg.norm(om.project(seg[1]) - om.project(seg[0]))   # noqa: E731
        self.assertAlmostEqual(length(par, near), length(par, far), places=6)
        self.assertGreater(length(per, near), 1.1 * length(per, far))
        xyz = per.surface_xyz[per.height // 2, per.width // 2]                  # project() agrees with the raster
        self.assertTrue(np.all(np.abs(per.project(xyz) - [per.width // 2 + 0.5, per.height // 2 + 0.5]) <= 0.5 + 1e-9))
        far_cam = OrthoMap.from_view(self.pcd, azimuth=0, elevation=30, pixel_width=300, distance=1e7)
        np.testing.assert_allclose(far_cam.project(far[0]), par.project(far[0]), atol=0.05)   # far camera: parallel

    def test_view_matrix_must_be_a_rotation(self):
        with self.assertRaises(ValueError):
            OrthoMap(self.pcd, view_matrix=np.diag([1.0, 1.0, -1.0]))

    def test_shading(self):
        p = self.pcd.points
        n = np.tile([0.0, 0.5, 1.0], (len(p), 1))                                # facing +y (down the slope)
        n[p[:, 0] < 5] = [0.0, -0.5, 1.0]                                        # left half facing -y
        pcd = SimplePointCloud(p, np.full((len(p), 3), 0.8), normals=n)
        om = OrthoMap(pcd, pixel_width=100, color_mode="surface", shading=1.0, light=[0, 1.0, 0.3])
        left = om.image[:, : om.width // 2 - 5][om.image[:, : om.width // 2 - 5, 0] < 255].mean()
        right = om.image[:, om.width // 2 + 5:][om.image[:, om.width // 2 + 5:, 0] < 255].mean()
        self.assertNotAlmostEqual(left, right, delta=5)
        with self.assertRaises(ValueError):
            OrthoMap(self.pcd, shading=0.5)                                      # no normals


if __name__ == "__main__":
    unittest.main()
