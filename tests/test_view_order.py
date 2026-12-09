"""``Annotation.get_image_matches`` / ``select_views`` with ``camera_group=`` and ``sort=``, and the camera-group
lookup in ``substrata.cameras`` (moved from ``grouppredict``).

Scene: a point 5 m in front of camera A (centred in its image) and 3 m from camera B (off-centre). A is the more
relevant view, B the nearer. B and C are disabled "auv" cameras (as AUV photos aligned into a diver plot).
"""

# Standard Library
import importlib
import unittest

# Third-Party Libraries
import numpy as np

try:  # Heavy deps (cv2, …) are only present in the conda envs.
    cm = importlib.import_module("substrata.cameras")
    an = importlib.import_module("substrata.annotations")
    gp = importlib.import_module("substrata.grouppredict")
except Exception:  # noqa: BLE001 - any import failure -> skip the module.
    cm = None


def _sensor(sid, w, h, f):
    params = {k: 0.0 for k in ("cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2", "p3", "p4")}
    return cm.Sensor(sid, f"s{sid}", {"width": w, "height": h}, dict(params, f=float(f)))


def _cameras(specs):
    """(name, folder, centre xyz, enabled) per camera, each looking along +z; one sensor."""
    sensor = _sensor(0, 1000, 1000, 800)
    cams = cm.Cameras.__new__(cm.Cameras)
    cams.sensors, cams.data = {}, {}
    cams.world_transform = np.eye(4)
    for name, folder, centre, enabled in specs:
        T = np.eye(4)
        T[:3, 3] = centre
        c = cm.Camera(cam_id=name, camera_transform=T, coords=T[:3, 3].copy(), path=f"/plot/{folder}/{name}.jpg")
        c.orig_camera_transform, c.orig_coords, c.sensor = T, T[:3, 3].copy(), sensor
        c.enabled, c.parent = enabled, cams
        cams.data[name] = c
    return cams


@unittest.skipIf(cm is None, "substrata not importable")
class TestViewOrder(unittest.TestCase):
    def setUp(self):
        self.cams = _cameras([
            ("A", "p.photos", (0.0, 0.0, 0.0), True),
            ("B", "p.auv", (0.5, 0.0, 2.0), False),
            ("C", "p.auv", (1.5, 0.0, -1.0), False),       # far and off-centre
        ])
        self.p = np.array([0.1, 0.0, 5.0])

    def _ann(self):
        a = an.Annotation(self.p.copy())
        a.orig_coords = self.p.copy()
        return a

    def _names(self, ms):
        return [m.cam.cam_id for m in ms]

    def test_default_order_unchanged(self):
        # disabled cameras are left out by default; relevance order
        ms = self._ann().get_image_matches(list(self.cams.data.values()))
        self.assertEqual(self._names(ms), ["A"])
        ms = self._ann().get_image_matches(list(self.cams.data.values()), enabled_cameras_only=False)
        self.assertEqual(self._names(ms), ["A", "B", "C"])
        rel = [m.relevance for m in ms]
        self.assertEqual(rel, sorted(rel))

    def test_sort_by_distance(self):
        ms = self._ann().get_image_matches(list(self.cams.data.values()), enabled_cameras_only=False,
                                           sort="distance")
        self.assertEqual(self._names(ms), ["B", "A", "C"])
        np.testing.assert_allclose([m.distance for m in ms],
                                   [np.linalg.norm([0.4, 0, 3]), np.linalg.norm([0.1, 0, 5]), np.linalg.norm([1.4, 0, 6])], rtol=1e-9)
        with self.assertRaises(ValueError):
            self._ann().get_image_matches(list(self.cams.data.values()), sort="sharpness")

    def test_distance_in_world_units(self):
        # a model scaled by 0.25 into the world: the distance is in world units whichever frame is projected in
        W = np.diag([0.25, 0.25, 0.25, 1.0])
        for c in self.cams.data.values():
            c.camera_transform = W @ c.orig_camera_transform
            c.coords = c.camera_transform[:3, 3].copy()
        a = self._ann()
        a.coords = (W @ np.r_[self.p, 1])[:3]
        for orig in (True, False):
            ms = a.get_image_matches(list(self.cams.data.values()), enabled_cameras_only=False, sort="distance",
                                     use_orig_coords=orig)
            np.testing.assert_allclose([m.distance for m in ms], 0.25 * np.array(
                [np.linalg.norm([0.4, 0, 3]), np.linalg.norm([0.1, 0, 5]), np.linalg.norm([1.4, 0, 6])]), rtol=1e-9)

    def test_camera_group_includes_disabled(self):
        ms = self._ann().get_image_matches(self.cams, camera_group="auv")
        self.assertEqual(self._names(ms), ["B", "C"])                      # disabled, but in the group
        ms = self._ann().get_image_matches(self.cams, camera_group="enabled")
        self.assertEqual(self._names(ms), ["A"])
        with self.assertRaises(ValueError):
            self._ann().get_image_matches(self.cams, camera_group="no_such_group")

    def test_select_views_group_and_sort(self):
        _, train = self._ann().select_views(self.cams, camera_group="auv")
        self.assertEqual(train.cam.cam_id, "B")                             # most relevant of B and C
        _, train = self._ann().select_views(self.cams, camera_group="auv", sort="distance")
        self.assertEqual(train.cam.cam_id, "B")
        _, train = self._ann().select_views(self.cams, enabled_cameras_only=False, sort="distance")
        self.assertEqual(train.cam.cam_id, "B")                             # nearest of all
        _, train = self._ann().select_views(self.cams, enabled_cameras_only=False)
        self.assertEqual(train.cam.cam_id, "A")                             # most relevant of all

    def test_group_lookup_cached_and_aliases(self):
        first = cm.cameras_in_group(self.cams, "auv")
        self.assertIs(cm.cameras_in_group(self.cams, "auv"), first)        # remembered on the Cameras
        self.assertEqual([c.cam_id for c in first[2]], ["B", "C"])
        self.assertIs(gp.resolve_camera_group, cm.resolve_camera_group)    # grouppredict keeps the names
        self.assertIs(gp.camera_groups, cm.camera_groups)


if __name__ == "__main__":
    unittest.main()
