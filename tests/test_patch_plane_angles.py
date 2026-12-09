"""Known-answer tests for colony patches from a grid segmentation and plane angles relative to a reference.

- ``Segmentation.to_patch_annotations``: patches, groups, minimum area, centroid, area, connectivity, orig coords.
- ``measurements.plane_orientation_relative``: a plane parallel to / level on / facing across a 30 deg slope.
- ``measurements.smoothed_surface_normals``: the normal of a planar 30 deg slope.
- ``Annotations.get_reference_normals`` + ``measure_all("get_plane_angles")``: relative angles end to end, and the
  6-tuple of ``get_plane_angles`` unchanged without a reference.
- ``visualizations.plane_angle_examples`` runs.
"""
import unittest

import numpy as np

try:
    from substrata import measurements as m
    from substrata import pointclouds
    from substrata.annotations import Annotation, Annotations
    from substrata.segmentation import Segmentation
except Exception:  # noqa: BLE001 - heavy deps (open3d, cv2) missing: skip
    m = None

C = 0.05


def _seg(cells, labels):
    """A grid segmentation: one query point per cell (i, j) at a position inside the cell."""
    rng = np.random.default_rng(0)
    xyz = np.array([[(i + rng.uniform(0.1, 0.9)) * C, (j + rng.uniform(0.1, 0.9)) * C, 0.01 * i] for i, j in cells])
    codebook = sorted(set(labels))
    return Segmentation(xyz.astype(np.float32), np.array(labels, dtype=object), np.ones(len(labels)), codebook,
                        {k: (0, 0, 0) for k in codebook}, cell_size=C)


def _pcd(pts):
    import open3d as o3d
    pc = pointclouds.PointCloud()
    pc.o3d_pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, float))
    return pc


def _slope(deg=30.0, half=10.0, step=0.1):
    """Points of a plane rising along +y at ``deg`` (downslope = -y)."""
    x = np.arange(-half, half, step)
    X, Y = np.meshgrid(x, x)
    return np.c_[X.ravel(), Y.ravel(), np.tan(np.radians(deg)) * Y.ravel()]


class _RealAnnotations(unittest.TestCase):
    """Other test modules may leave a stub substrata.annotations in sys.modules; Segmentation's lazy imports need the
    real one."""

    def setUp(self):
        # other test modules may leave a stub substrata.annotations in sys.modules; use the real one here
        import importlib
        import sys
        from unittest import mock

        self._mods = mock.patch.dict(sys.modules)
        self._mods.start()
        if not hasattr(sys.modules.get("substrata.annotations"), "Annotation"):
            sys.modules.pop("substrata.annotations", None)
            importlib.import_module("substrata.annotations")

    def tearDown(self):
        self._mods.stop()


@unittest.skipIf(m is None, "heavy deps missing")
class TestPatches(_RealAnnotations):
    def test_patches_groups_area_centroid(self):
        a = [(i, j) for i in range(4) for j in range(5)]               # 20 cells
        b = [(10, 10), (11, 11)]                                       # 2 cells, diagonal (8-connected)
        o = [(20 + i, 0) for i in range(6)]                           # 6 cells of a class merged into "Other"
        seg = _seg(a + b + o, ["ACRO"] * len(a) + ["ACRO"] * len(b) + ["ENC"] * len(o))
        anns = seg.to_patch_annotations(groups={"ACRO": "Acropora", "ENC": "Other"})
        got = sorted((x.label, x.meta_data["n_cells"]) for x in anns.data.values())
        self.assertEqual(got, [("Acropora", 2), ("Acropora", 20), ("Other", 6)])
        big = next(x for x in anns.data.values() if x.meta_data["n_cells"] == 20)
        self.assertAlmostEqual(big.measurements["SA_in_cm2"], 20 * C * C * 1e4, places=6)
        self.assertAlmostEqual(big.coords[0], 2 * C, delta=0.3 * C)          # cells 0..3 -> centre near 2 cells
        self.assertAlmostEqual(big.coords[1], 2.5 * C, delta=0.3 * C)
        self.assertAlmostEqual(big.coords[2], 0.015, places=6)              # median of z = 0.01 i
        # 4-connectivity splits the diagonal pair; min area drops small patches; groups drop unlisted classes
        four = seg.to_patch_annotations(groups={"ACRO": "Acropora"}, connectivity=4)
        self.assertEqual(sorted(x.meta_data["n_cells"] for x in four.data.values()), [1, 1, 20])
        big_only = seg.to_patch_annotations(min_area_m2=10 * C * C)
        self.assertEqual(sorted(x.meta_data["n_cells"] for x in big_only.data.values()), [20])

    def test_orig_coords(self):
        seg = _seg([(0, 0), (0, 1)], ["A", "A"])
        T = np.eye(4); T[:3, :3] *= 2.0; T[:3, 3] = [1, 2, 3]
        ann = next(iter(seg.to_patch_annotations(world_transform=T).data.values()))
        np.testing.assert_allclose(T[:3, :3] @ ann.orig_coords + T[:3, 3], ann.coords, atol=1e-9)


@unittest.skipIf(m is None, "heavy deps missing")
class TestRelativeAngles(unittest.TestCase):
    def setUp(self):
        t = np.radians(30)
        self.ref = np.array([0.0, -np.sin(t), np.cos(t)])          # 30 deg slope rising along +y

    def test_parallel_level_and_across(self):
        r = m.plane_orientation_relative(self.ref, self.ref)
        self.assertAlmostEqual(r["elevation_rel"], 0, places=6); self.assertAlmostEqual(r["slope"], 30, places=6)
        self.assertAlmostEqual(r["azimuth_rel"], 0, places=6)          # facing downslope
        r = m.plane_orientation_relative([0, 0, 1], self.ref)          # level surface on the slope
        self.assertAlmostEqual(r["elevation_rel"], 30, places=6); self.assertIsNone(r["azimuth_rel"])
        r = m.plane_orientation_relative([0, 0.5, np.sqrt(0.75)], -self.ref)   # facing upslope; sign-free inputs
        self.assertAlmostEqual(abs(r["azimuth_rel"]), 180, places=6); self.assertAlmostEqual(r["elevation_rel"], 60, places=6)
        r = m.plane_orientation_relative([0.5, 0, np.sqrt(0.75)], self.ref)    # facing +x: 90 deg from downslope (-y)
        self.assertAlmostEqual(r["azimuth_rel"], 90, places=6)

    def test_smoothed_surface_normals(self):
        n = m.smoothed_surface_normals(_slope(30), [[0, 0], [2, -3], [100, 100]], window_m=4.0)
        np.testing.assert_allclose(n[:2], np.tile(self.ref, (2, 1)), atol=1e-3)
        self.assertTrue(np.isnan(n[2]).all())

    def test_end_to_end(self):
        pcd = _pcd(_slope(30))
        anns = Annotations()
        anns.append(Annotation(np.array([0.0, 0.0, 0.0]), id="a"))
        anns.get_reference_normals(pcd, window_m=4.0)
        anns.get_point_cloud_by_radius(pcd, radius=0.5)
        anns.measure_all("get_plane_angles", generate_image=False)
        ms = anns.data["a"].measurements
        self.assertAlmostEqual(ms["elevation"], 30, delta=0.5)
        self.assertAlmostEqual(ms["elevation_rel"], 0, delta=0.5)
        self.assertAlmostEqual(ms["slope"], 30, delta=0.5)
        self.assertEqual(len(m.get_plane_angles(pcd, generate_image=False)), 6)

    def test_examples_figure(self):
        import matplotlib
        matplotlib.use("Agg")
        from substrata import visualizations
        pcd = _pcd(_slope(30))
        anns = Annotations()
        for k, xy in enumerate([(0, 0), (2, 1)]):
            a = Annotation(np.array([xy[0], xy[1], np.tan(np.radians(30)) * xy[1]]), id=f"a{k}"); a.radius = 0.4
            anns.append(a)
        anns.get_reference_normals(pcd, window_m=4.0)
        anns.get_point_cloud_by_radius(pcd)
        anns.measure_all("get_plane_angles", generate_image=False)
        fig = visualizations.plane_angle_examples(anns, n=2)
        self.assertEqual(len(fig.axes), 4)



@unittest.skipIf(m is None, "heavy deps missing")
class TestPlaneAngleExamplesOptions(unittest.TestCase):
    """plane_angle_examples per map cell: plan view as an ortho image of a stratified context cloud, the map cell
    outlined, no titles, and a legend of only what is drawn."""

    def test_ortho_cell_and_legend(self):
        import os
        import shutil
        import tempfile

        from substrata import stratified as st
        from substrata import visualizations

        d = tempfile.mkdtemp()
        try:
            rng = np.random.default_rng(2)
            n = 200_000
            dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
            rec = np.zeros(n, dtype)
            rec["x"], rec["y"] = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
            rec["z"] = 0.3 * rec["y"]
            rec["red"], rec["green"], rec["blue"] = (rec["x"] * 255).astype(np.uint8), 120, 60
            src = os.path.join(d, "src.ply")
            head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                    "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % n)
            with open(src, "wb") as f:
                f.write(head.encode())
                f.write(rec.tobytes())
            ply = st.stratify_ply(src, os.path.join(d, "plot.ply"), cluster_size=20_000, progress=False)
            anns = Annotations()
            for i, xy in enumerate(([0.4, 0.4], [0.6, 0.55])):
                a = Annotation(np.array([xy[0], xy[1], 0.3 * xy[1]]))
                a.id = f"seg_{i}"
                anns.append(a)
            anns.reverse_transform(np.eye(4))
            anns.load_stratified_neighborhoods(ply, radius=0.10, progress=False)
            anns.measure_all("get_plane_angles", generate_image=False)
            fig = visualizations.plane_angle_examples(anns, ids=["seg_0", "seg_1"], context_ply=ply, plan="ortho",
                                                      view_m=0.4, cell_size=0.05, titles=False)
            tops = fig.axes[:2]
            self.assertTrue(all(len(ax.images) == 1 for ax in tops))                  # an image, not dots
            self.assertTrue(all(ax.get_title() == "" for ax in tops))
            self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()],
                             ["sampling sphere (10 cm radius)", "map cell (5 cm)"])
            dots = visualizations.plane_angle_examples(anns, ids=["seg_0"], context_ply=ply, plan="points")
            self.assertEqual(len(dots.axes[0].images), 0)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(m is None, "heavy deps missing")
class TestStratifiedNeighborhoods(unittest.TestCase):
    """load_stratified_neighborhoods returns exactly the points within the radius (and their colours), in world coords."""

    def test_matches_brute_force(self):
        import os
        import shutil
        import tempfile

        from substrata import stratified as st

        d = tempfile.mkdtemp()
        try:
            rng = np.random.default_rng(1)
            n = 60_000
            dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
            rec = np.zeros(n, dtype)
            rec["x"], rec["y"] = rng.uniform(0, 20, n), rng.uniform(0, 10, n)
            rec["z"] = 0.3 * np.sin(rec["x"])
            rec["red"] = (rec["x"] * 12).astype(np.uint8)
            props = "".join(f"property {'uchar' if dtype[k].kind == 'u' else 'float'} {k}\n" for k in dtype.names)
            src = os.path.join(d, "src.ply")
            with open(src, "wb") as f:
                f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{props}end_header\n".encode())
                f.write(rec.tobytes())
            dst = os.path.join(d, "plot.ply")
            st.stratify_ply(src, dst, cluster_size=5_000, progress=False)
            T = np.eye(4); T[:3, :3] *= 2.0; T[:3, 3] = [100.0, 50.0, -30.0]        # world = 2 x orig + shift
            anns = Annotations()
            for k, c in enumerate([(5, 5), (15.2, 2.1)]):
                o = np.array([c[0], c[1], 0.3 * np.sin(c[0])])
                a = Annotation(T[:3, :3] @ o + T[:3, 3], id=f"a{k}"); a.radius = 1.0 if k == 0 else 0.6
                anns.append(a)
            anns.reverse_transform(T)
            anns.load_stratified_neighborhoods(dst, progress=False)
            xyz = np.c_[rec["x"], rec["y"], rec["z"]].astype(float)
            for a in anns.data.values():
                want = np.linalg.norm(xyz - a.orig_coords, axis=1) <= a.radius / 2.0
                got = a.simple_pcd.points
                self.assertEqual(len(got), int(want.sum()))
                np.testing.assert_allclose(np.sort((xyz[want] @ T[:3, :3].T + T[:3, 3])[:, 0]), np.sort(got[:, 0]), atol=1e-4)
                self.assertTrue(np.all(np.linalg.norm(got - a.coords, axis=1) <= a.radius + 1e-6))
                self.assertEqual(a.simple_pcd.colors.shape, got.shape)
        finally:
            shutil.rmtree(d)


@unittest.skipIf(m is None, "heavy deps missing")
class TestPatchFootprint(_RealAnnotations):
    """footprint="patch": the points over the patch's own cells; z_band drops the ground under a canopy."""

    def test_table_over_ground(self):
        import os
        import shutil
        import tempfile

        from substrata import stratified as st

        d = tempfile.mkdtemp()
        try:
            rng = np.random.default_rng(2)
            g = np.c_[rng.uniform(0, 4, 80_000), rng.uniform(0, 4, 80_000), np.zeros(80_000)]       # ground z = 0
            t = np.c_[rng.uniform(1, 2, 20_000), rng.uniform(1, 2, 20_000), np.full(20_000, 0.5)]    # table 1 x 1 m at 0.5
            xyz = np.r_[g, t]
            dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
            rec = np.zeros(len(xyz), dtype); rec["x"], rec["y"], rec["z"] = xyz.T
            props = "".join(f"property {'uchar' if dtype[k].kind == 'u' else 'float'} {k}\n" for k in dtype.names)
            src, dst = os.path.join(d, "src.ply"), os.path.join(d, "plot.ply")
            with open(src, "wb") as f:
                f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rec)}\n{props}end_header\n".encode())
                f.write(rec.tobytes())
            st.stratify_ply(src, dst, cluster_size=5_000, progress=False)
            ii, jj = np.meshgrid(np.arange(20, 40), np.arange(20, 40))                               # the table's 5 cm cells
            cells = np.c_[(ii.ravel() + 0.5) * C, (jj.ravel() + 0.5) * C, np.full(ii.size, 0.5)]
            seg = Segmentation(cells.astype(np.float32), np.array(["T"] * len(cells), dtype=object), np.ones(len(cells)),
                               ["T"], {"T": (0, 0, 0)}, cell_size=C)
            for band, want in ((0.1, 20_000), (None, 20_000 + int(((g[:, 0] >= 1) & (g[:, 0] < 2) & (g[:, 1] >= 1) & (g[:, 1] < 2)).sum()))):
                anns = seg.to_patch_annotations()
                anns.load_stratified_neighborhoods(dst, footprint="patch", z_band=band, progress=False)
                a = next(iter(anns.data.values()))
                self.assertEqual(len(a.simple_pcd.points), want)
                self.assertEqual(a.meta_data["footprint"], "patch")
        finally:
            shutil.rmtree(d)


@unittest.skipIf(m is None, "heavy deps missing")
class TestTpi(_RealAnnotations):
    """tpi_grid / Segmentation.query_tpi: 0 on a planar slope; a raised block reads its height x (1 - its window share)."""

    def test_slope_and_block(self):
        n = 60
        ii, jj = np.meshgrid(np.arange(n), np.arange(n))
        z = np.tan(np.radians(35)) * jj * C                                   # 35 deg slope along y
        t = m.tpi_grid(z, 11)
        np.testing.assert_allclose(t[10:-10, 10:-10], 0, atol=1e-9)
        z2 = z.copy(); z2[28:31, 28:31] += 0.2                                # 15 x 15 cm block, 20 cm high
        t2 = m.tpi_grid(z2, 11)
        self.assertAlmostEqual(t2[29, 29], 0.2 * (1 - 8 / 120), places=9)     # 8 of the 120 other window cells are block
        z3 = z.copy(); z3[5, 5] = np.nan
        self.assertTrue(np.isnan(m.tpi_grid(z3, 3)[5, 5]))
        with self.assertRaises(ValueError):
            m.tpi_grid(z, 4)

    def test_query_tpi_and_indices(self):
        rng = np.random.default_rng(0)
        cells = [(i, j) for i in range(30) for j in range(30)]
        labels = ["A" if 13 <= i <= 16 and 13 <= j <= 16 else "S" for i, j in cells]
        xyz = np.array([[(i + rng.uniform(0.1, 0.9)) * C, (j + rng.uniform(0.1, 0.9)) * C,
                         0.3 if l == "A" else 0.0] for (i, j), l in zip(cells, labels)])
        seg = Segmentation(xyz.astype(np.float32), np.array(labels, dtype=object), np.ones(len(labels)), ["A", "S"],
                           {"A": (0, 0, 0), "S": (0, 0, 0)}, cell_size=C)
        t = seg.query_tpi(window_m=0.55)
        a = np.array(labels) == "A"
        self.assertTrue(np.all(t[a] > 0.1)); s_ = t[~a]; self.assertTrue(np.all(s_[np.isfinite(s_)] <= 1e-6))
        self.assertTrue(np.isfinite(s_).mean() > 0.5)
        anns = seg.to_annotations(indices=np.flatnonzero(a)[:5])
        self.assertEqual(len(anns.data), 5)
        self.assertTrue(all(x.pred_label == "A" for x in anns.data.values()))


@unittest.skipIf(m is None, "heavy deps missing")
class TestCellFootprint(_RealAnnotations):
    """footprint="cell": exactly the points in the annotation's own grid cell."""

    def test_cell_column(self):
        import os
        import shutil
        import tempfile

        from substrata import stratified as st

        d = tempfile.mkdtemp()
        try:
            rng = np.random.default_rng(3)
            xyz = np.c_[rng.uniform(0, 1, 50_000), rng.uniform(0, 1, 50_000), np.zeros(50_000)]
            dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
            rec = np.zeros(len(xyz), dtype); rec["x"], rec["y"], rec["z"] = xyz.T
            src, dst = os.path.join(d, "src.ply"), os.path.join(d, "plot.ply")
            with open(src, "wb") as f:
                f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rec)}\nproperty float x\nproperty float y\n"
                        "property float z\nend_header\n".encode())
                f.write(rec.tobytes())
            st.stratify_ply(src, dst, cluster_size=5_000, progress=False)
            anns = Annotations(); anns.append(Annotation(np.array([0.512, 0.537, 0.0]), id="a"))
            anns.load_stratified_neighborhoods(dst, footprint="cell", cell_size=C, z_band=0.1, progress=False)
            x = rec["x"].astype(float); y = rec["y"].astype(float)
            want = ((np.floor(x / C) == 10) & (np.floor(y / C) == 10)).sum()
            self.assertEqual(len(anns.data["a"].simple_pcd.points), int(want))
            anns.load_stratified_neighborhoods(dst, footprint="cell", cell_size=C, cell_window=3, z_band=0.1, progress=False)
            want3 = ((np.abs(np.floor(x / C) - 10) <= 1) & (np.abs(np.floor(y / C) - 10) <= 1)).sum()
            self.assertEqual(len(anns.data["a"].simple_pcd.points), int(want3))
            with self.assertRaises(ValueError):
                anns.load_stratified_neighborhoods(dst, footprint="cell", progress=False)
        finally:
            shutil.rmtree(d)
