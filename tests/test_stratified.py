"""Tests for stratified PLYs (``substrata.stratified``).

The module itself only needs numpy and tqdm, but importing it goes through the
``substrata`` package (open3d, cv2, …), so the tests are skipped without the
conda environment.
"""

# Standard Library
import importlib
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

# Third-party
import numpy as np

try:  # Heavy deps (open3d, cv2, …) are only present in the conda env.
    st = importlib.import_module("substrata.stratified")
except Exception:  # noqa: BLE001 - any import failure -> skip the module.
    st = None

# The real modules the neighbourhood reads and scale-bar figures import lazily, kept
# from collection time: other test modules leave stubs of them in sys.modules.
_REAL = {}
if st is not None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        for _name in ("substrata.pointclouds", "substrata.ortho",
                      "substrata.visualizations.reports"):
            _REAL[_name] = importlib.import_module(_name)
    except Exception:  # noqa: BLE001
        _REAL = {}


def _real_modules():
    """``sys.modules`` with the real modules of ``_REAL`` for the duration."""
    return mock.patch.dict(sys.modules, _REAL)

N = 300_000


def _write_ply(path, n=N, seed=1):
    """A wavy 20 x 10 m surface with colours and normals (float32 / uchar)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 20, n)
    y = rng.uniform(0, 10, n)
    z = 0.5 * np.sin(x) * np.cos(y) + rng.normal(0, 0.01, n)
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
         ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
         ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    rec = np.zeros(n, dtype)
    rec["x"], rec["y"], rec["z"] = x, y, z
    rec["nz"] = 1
    rec["red"] = (x * 12).astype(np.uint8)
    rec["green"] = (y * 25).astype(np.uint8)
    rec["blue"] = 128
    props = "".join(
        f"property {'uchar' if dtype[k].kind == 'u' else 'float'} {k}\n"
        for k in dtype.names
    )
    head = (
        "ply\nformat binary_little_endian 1.0\ncomment made by test\n"
        f"element vertex {n}\n{props}end_header\n"
    )
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(rec.tobytes())
    return rec


@unittest.skipUnless(st is not None, "requires the open3d/substrata environment")
class TestStratifiedPly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.src = os.path.join(cls.dir, "plot.ply")
        cls.orig = _write_ply(cls.src)
        with open(cls.src, "rb") as f:
            cls.orig_bytes = f.read()
        cls.dst_dir = os.path.join(cls.dir, "fast")
        os.makedirs(cls.dst_dir)
        cls.copy = st.stratify_ply(
            cls.src, os.path.join(cls.dst_dir, "plot.ply"), cluster_size=10_000,
            progress=False,
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def test_copy_leaves_source_alone(self):
        self.assertFalse(st.is_stratified(self.src))
        with open(self.src, "rb") as f:
            self.assertEqual(f.read(), self.orig_bytes)
        self.assertTrue(st.is_stratified(self.copy))
        self.assertTrue(os.path.isfile(os.path.join(self.dst_dir, "plot.strat.npz")))

    def test_same_records_and_properties(self):
        lp = st.StratifiedPly(self.copy)
        self.assertEqual(lp.header.props, st.read_ply_header(self.src).props)
        self.assertEqual(lp.n, N)
        v = f"V{lp.header.record_size}"
        a = np.sort(np.asarray(lp.records).view(v))
        b = np.sort(self.orig.view(v))
        self.assertTrue((a == b).all())

    def test_open3d_reads(self):
        o3d = importlib.import_module("open3d")
        pc = o3d.io.read_point_cloud(self.copy)
        self.assertEqual(len(pc.points), N)
        self.assertTrue(pc.has_colors() and pc.has_normals())

    def test_prefix_is_uniform(self):
        lp = st.StratifiedPly(self.copy)
        k = int(lp.index.round_ends[lp.index.rounds - 3])  # ~1/4 of the cloud
        pre = st.ply_xyz(lp.read_prefix(k))
        full = st.ply_xyz(self.orig)

        def hist(p):
            h, *_ = np.histogram2d(p[:, 0], p[:, 1], bins=8, range=[[0, 20], [0, 10]])
            return h / h.sum()

        self.assertLess(np.abs(hist(pre) - hist(full)).max(), 0.004)

    def test_query_box_matches_bruteforce(self):
        lp = st.StratifiedPly(self.copy)
        lo, hi = np.array([3.0, 4.0, -1.0]), np.array([7.5, 6.0, 0.2])
        xyz = st.ply_xyz(self.orig)
        expect = self.orig[((xyz >= lo) & (xyz <= hi)).all(1)]
        got = lp.query_box(lo, hi)
        self.assertLess(len(lp.clusters_in_box(lo, hi)), lp.index.n_clusters)
        v = f"V{lp.header.record_size}"
        self.assertEqual(len(got), len(expect))
        self.assertTrue((np.sort(got.view(v)) == np.sort(expect.view(v))).all())

    @unittest.skipUnless(_REAL, "requires matplotlib and the substrata modules")
    def test_subsample_by_radius_matches_bruteforce(self):
        with _real_modules():
            self._subsample_by_radius()

    def _subsample_by_radius(self):
        lp = st.StratifiedPly(self.copy)
        xyz = st.ply_xyz(self.orig)
        rgb = st.ply_rgb(self.orig)
        c, r = xyz[1234], 0.6

        def key(p):  # rows in a comparable order
            return p[np.lexsort(p.T[::-1])]

        for cylinder in (False, True):
            d = xyz[:, :2] - c[:2] if cylinder else xyz - c
            inside = (d ** 2).sum(1) <= r * r
            inside[1234] = False  # the query point itself is left out
            got = lp.subsample_pointcloud_by_radius(c, r, cylinder=cylinder)
            self.assertEqual(len(got.points), inside.sum())
            np.testing.assert_array_equal(key(got.points), key(xyz[inside]))
            np.testing.assert_allclose(
                key(np.c_[got.points, got.colors])[:, 3:],
                key(np.c_[xyz[inside], rgb[inside] / 255.0])[:, 3:])
            self.assertEqual(got.normals.shape, (inside.sum(), 3))
        kept = lp.subsample_pointcloud_by_radius(c, r, exclude_query_point=False)
        self.assertTrue((kept.points == c).all(1).any())

    @unittest.skipUnless(_REAL, "requires matplotlib and the substrata modules")
    def test_scalebars_pdf_from_stratified(self):
        with _real_modules():
            self._scalebars_pdf()

    def _scalebars_pdf(self):
        from types import SimpleNamespace

        import matplotlib.pyplot as plt

        reports = _REAL["substrata.visualizations.reports"]
        lp = st.StratifiedPly(self.copy)
        xyz = st.ply_xyz(self.orig)
        a, b = xyz[10], xyz[20]
        # a located bar as Scalebars holds it (other test modules stub
        # substrata.annotations)
        bar = SimpleNamespace(target1_label="a", target2_label="b", target1_coords=a,
                              target2_coords=b, length=0.4)
        sb = SimpleNamespace(data=[bar], scalebars=1, scalefactor=1.0, var=0.0,
                             sterr=0.0)
        # one figure: the image follows the point density, embedded unresampled
        target = lp.subsample_pointcloud_by_radius(a, 2.0)  # ~19k points
        fig = reports._scalebar_target_figure(target, a)
        im = fig.axes[0].images[0]
        self.assertEqual(im.get_interpolation(), "none")
        pixels = np.prod(im.get_array().shape[:2])
        self.assertTrue(len(target.points) / 8 < pixels < len(target.points), pixels)
        plt.close(fig)
        # the PDF: a summary page and one page per target, figures closed
        out = os.path.join(self.dir, "scalebars.pdf")
        open_before = len(plt.get_fignums())
        reports.save_scalebars_pdf(sb, lp, out)
        with open(out, "rb") as f:
            self.assertEqual(len(re.findall(rb"/Type\s*/Page(?![a-z])", f.read())), 3)
        self.assertEqual(len(plt.get_fignums()), open_before)

    @unittest.skipUnless(_REAL, "requires matplotlib and the substrata modules")
    def test_scalebar_views_in_metres_and_world_frame(self):
        with _real_modules():
            self._scalebar_views()

    def _scalebar_views(self):
        from types import SimpleNamespace

        import matplotlib.pyplot as plt

        reports = _REAL["substrata.visualizations.reports"]
        SimplePointCloud = _REAL["substrata.pointclouds"].SimplePointCloud
        # A flat world plot (red increasing along world x) stored in an original
        # frame at 0.5 m per unit and turned 90 deg about x: there it stands on
        # edge, so a view down the original z sees a line.
        rng = np.random.default_rng(0)
        world = np.c_[rng.uniform(-1, 1, (40_000, 2)), rng.normal(0, 1e-3, 40_000)]
        rx = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # 90 deg about x
        W = np.eye(4)
        W[:3, :3], W[:3, 3] = 0.5 * rx, [10.0, -3.0, 2.0]
        orig = (world - W[:3, 3]) @ np.linalg.inv(W[:3, :3]).T
        colors = np.c_[(world[:, 0] + 1) / 2, np.full((len(world), 2), 0.5)]
        c = (np.zeros(3) - W[:3, 3]) @ np.linalg.inv(W[:3, :3]).T  # world origin

        class Cloud:  # records the radii asked for
            radii = []

            def subsample_pointcloud_by_radius(self, coords, radius):
                self.radii.append(radius)
                keep = np.linalg.norm(orig - coords, axis=1) <= radius
                return SimplePointCloud(orig[keep], colors[keep])

        bar = SimpleNamespace(target1_label="a", target2_label="b", target1_coords=c,
                              target2_coords=c, length=0.2)
        sb = SimpleNamespace(data=[bar], scalebars=1, scalefactor=0.5, var=0.0,
                             sterr=0.0)  # (metres per unit)
        cloud = Cloud()

        def image(**kwargs):
            figs = reports.scalebar_figures(sb, cloud, **kwargs)
            try:
                return np.asarray(figs[0].axes[0].images[0].get_array()), \
                    figs[0].axes[0].get_title()
            finally:
                for f in figs:
                    plt.close(f)

        # the radius is in metres, whatever the bar's length
        img, title = image(transform=W, radius_m=0.5)
        self.assertEqual(cloud.radii, [1.0, 1.0])  # 0.5 m / (0.5 m per unit)
        self.assertIn("100 cm across", title)
        cloud.radii.clear()
        image()
        default = reports.settings.SCALEBAR_VIEW_RADIUS_M
        self.assertAlmostEqual(cloud.radii[0], default / 0.5)
        # with the transform: face-on, world x to the right
        h, w = img.shape[:2]
        self.assertLess(max(h, w) / min(h, w), 1.3)
        red = np.where((img < 255).any(-1), img[..., 0].astype(float), np.nan)
        self.assertLess(np.nanmean(red[:, : w // 3]) + 60, np.nanmean(red[:, -w // 3:]))
        # without: down the original z, the plot on edge
        img, _ = image(radius_m=0.5)
        self.assertGreater(max(img.shape[:2]) / min(img.shape[:2]), 5)

    def test_summary(self):
        text = st.StratifiedPly(self.copy).summary()
        self.assertIn(f"{N:,} x 27 B", text)
        self.assertIn("prefix ends:", text)

    def test_clusters_cover_everything(self):
        lp = st.StratifiedPly(self.copy)
        total = sum(len(lp.read_cluster(c)) for c in range(lp.index.n_clusters))
        self.assertEqual(total, lp.n)

    def test_in_place(self):
        path = os.path.join(self.dir, "inplace.ply")
        shutil.copy(self.src, path)
        self.assertEqual(st.stratify_ply(path, cluster_size=10_000, progress=False),
                         os.path.abspath(path))
        self.assertTrue(st.is_stratified(path))
        with open(path, "rb") as a, open(self.copy, "rb") as b:
            self.assertEqual(a.read(), b.read())  # same seed: same file
        self.assertEqual(
            sorted(os.listdir(self.dir)),
            sorted(["fast", "inplace.ply", "inplace.strat.npz", "plot.ply"]),
        )

    def test_keep_original(self):
        path = os.path.join(self.dir, "kept.ply")
        shutil.copy(self.src, path)
        seen = []
        st.stratify_ply(path, cluster_size=10_000, progress=False, keep_original=True,
                        on_progress=lambda f, stage: seen.append(f))
        backup = os.path.join(self.dir, "backup_kept.ply")
        self.assertEqual(st.original_backup_path(path), backup)
        with open(backup, "rb") as f:
            self.assertEqual(f.read(), self.orig_bytes)
        self.assertTrue(st.is_stratified(path))
        self.assertEqual(seen[-1], 1.0)
        self.assertTrue(all(a <= b for a, b in zip(seen, seen[1:])))
        for f in (path, backup, os.path.join(self.dir, "kept.strat.npz")):
            os.remove(f)

    def test_space(self):
        size = os.path.getsize(self.src)
        sp = st.stratify_space(self.src, mode="stream")  # + the temp file
        self.assertEqual((sp["mode"], sp["need"]), ("stream", 2 * size))
        sp = st.stratify_space(self.src, mode="memory")  # only the new PLY
        self.assertEqual((sp["mode"], sp["need"]), ("memory", size))
        self.assertGreater(sp["free"], 0)
        self.assertGreater(sp["mem_need"], N * (27 + 8))
        self.assertGreater(sp["mem_free"], 0)

    def test_modes(self):
        self.assertEqual(st.stratify_mode(self.src), "memory")  # small: fits in RAM
        self.assertEqual(st.stratify_mode(self.src, "stream"), "stream")
        with self.assertRaises(ValueError):
            st.stratify_mode(self.src, "fast")

    def test_modes_write_the_same_file(self):
        out = os.path.join(self.dir, "modes")
        os.makedirs(out)
        with open(self.copy, "rb") as f:
            expect = f.read()
        runs = {
            "memory": dict(mode="memory", chunk=7_000),
            "stream": dict(mode="stream"),
            "stream_small": dict(mode="stream", chunk=7_000, buffer_bytes=1 << 16),
        }
        for name, kw in runs.items():
            os.makedirs(os.path.join(out, name))
            path = st.stratify_ply(self.src, os.path.join(out, name, "plot.ply"),
                                   cluster_size=10_000, progress=False, **kw)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), expect, name)
            self.assertEqual(sorted(os.listdir(os.path.dirname(path))),
                             ["plot.ply", "plot.strat.npz"], name)
        shutil.rmtree(out)

    def test_work_dir(self):
        out = os.path.join(self.dir, "wd")
        work = os.path.join(self.dir, "wd_work")
        os.makedirs(out)
        os.makedirs(work)
        path = os.path.join(out, "plot.ply")
        for mode in ("memory", "stream"):
            shutil.copy(self.src, path)
            seen = []
            st.stratify_ply(path, mode=mode, work_dir=work, cluster_size=10_000,
                            progress=False, on_progress=lambda f, stage: seen.append(f))
            with open(path, "rb") as a, open(self.copy, "rb") as b:
                self.assertEqual(a.read(), b.read(), mode)
            self.assertEqual(os.listdir(work), [], mode)  # nothing left behind
            self.assertEqual(sorted(os.listdir(out)), ["plot.ply", "plot.strat.npz"])
            self.assertEqual(seen[-1], 1.0)
            self.assertTrue(all(a <= b for a, b in zip(seen, seen[1:])))
        shutil.rmtree(out)
        shutil.rmtree(work)

    def test_not_stratified_when_index_missing_or_stale(self):
        path = os.path.join(self.dir, "stale.ply")
        shutil.copy(self.copy, path)
        self.assertFalse(st.is_stratified(path))  # no index
        with self.assertRaises(ValueError):
            st.StratifiedPly(path)
        shutil.copy(os.path.join(self.dst_dir, "plot.strat.npz"),
                    os.path.join(self.dir, "stale.strat.npz"))
        self.assertTrue(st.is_stratified(path))
        with open(path, "ab") as f:
            f.write(b"\0" * 27)  # one extra record: index no longer matches
        self.assertFalse(st.is_stratified(path))
        with self.assertRaises(ValueError):
            st.StratifiedPly(path)
        self.assertFalse(st.is_stratified(None))


if __name__ == "__main__":
    unittest.main()
