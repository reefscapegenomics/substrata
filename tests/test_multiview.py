"""Tests for whole-plot overviews: ``substrata views`` from a stratified PLY and
``substrata multiview`` (project discovery, overview clouds, the page figure).

The figure and cloud code needs the conda environment (open3d, …); the project
discovery is tested on the real ``initializer.py`` loaded under a private name
(other test modules register a stub ``substrata.initializer``).
"""

# Standard Library
import contextlib
import importlib
import importlib.util
import io
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# Third-party
import numpy as np

_SUB = Path(__file__).resolve().parents[1] / "src" / "substrata"

# The real modules, kept from collection time: other test modules leave stubs of
# some of them in sys.modules.
_REAL = {}
try:  # Heavy deps (open3d, cv2, …) are only present in the conda env.
    import matplotlib

    matplotlib.use("Agg")
    for _name in ("substrata.annotations", "substrata.pointclouds", "substrata.ortho",
                  "substrata.stratified", "substrata.measurements",
                  "substrata.visualizations.clouds", "substrata.cli"):
        _REAL[_name] = importlib.import_module(_name)
    _spec = importlib.util.spec_from_file_location(
        "substrata._real_initializer_for_multiview_tests", _SUB / "initializer.py")
    _init_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_init_mod)
except Exception:  # noqa: BLE001 - any import failure -> skip those tests.
    _REAL, _init_mod = {}, None

_needs_env = unittest.skipUnless(_REAL, "requires the open3d/substrata environment")


def _real_modules():
    """``sys.modules`` with the real modules of ``_REAL`` for the duration."""
    return mock.patch.dict(sys.modules, _REAL)


def _write_ply(path, n=60_000, seed=1, size=(20.0, 10.0)):
    """A flat plot with colours (red increasing along x), float32 / uchar."""
    rng = np.random.default_rng(seed)
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec = np.zeros(n, dtype)
    rec["x"] = rng.uniform(0, size[0], n)
    rec["y"] = rng.uniform(0, size[1], n)
    rec["z"] = rng.normal(0, 0.01, n)
    rec["red"] = (rec["x"] / size[0] * 255).astype(np.uint8)
    rec["green"], rec["blue"] = 100, 50
    props = "".join(f"property {'uchar' if dtype[k].kind == 'u' else 'float'} {k}\n"
                    for k in dtype.names)
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n{props}end_header\n")
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(rec.tobytes())
    return rec


def _cloud(size, n=20_000, seed=0, colors=True):
    """A SimplePointCloud of a flat size[0] x size[1] plot (no normals)."""
    SimplePointCloud = _REAL["substrata.pointclouds"].SimplePointCloud
    rng = np.random.default_rng(seed)
    pts = np.c_[rng.uniform(0, size[0], n), rng.uniform(0, size[1], n), np.zeros(n)]
    return SimplePointCloud(pts, np.full((n, 3), 0.4) if colors else None)


def _tilted(deg, size, n=20_000, seed=0, bump=None):
    """A plot sloping down towards +x at ``deg`` (optionally bent: ``bump(x, y)``)."""
    SimplePointCloud = _REAL["substrata.pointclouds"].SimplePointCloud
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 1, (n, 2)) * size
    z = -np.tan(np.radians(deg)) * xy[:, 0]
    if bump is not None:
        z = z + bump(xy[:, 0], xy[:, 1])
    return SimplePointCloud(np.c_[xy, z], np.full((n, 3), 0.4))


@unittest.skipUnless(_init_mod is not None, "requires the substrata environment")
class TestFindProjects(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)

    def _project(self, *parts, ext=".yaml"):
        d = os.path.join(self.root, *parts)
        os.makedirs(d)
        if ext:
            open(os.path.join(d, parts[-1] + ext), "w").close()
        return d

    def test_parse_project_id(self):
        parse = _init_mod.parse_project_id
        self.assertEqual(parse("cur_sna_20m_20200303"),
                         {"location": "cur_sna", "depth_m": 20.0, "date": "20200303"})
        self.assertEqual(parse("/a/b/sam_sa3_05m_20250928/"),
                         {"location": "sam_sa3", "depth_m": 5.0, "date": "20250928"})
        self.assertEqual(parse("sam_sa3_20m")["date"], None)
        for name in ("foo", "cur_sna", "cur_sna_20_20200303", "cur_sna_20m_x.photos"):
            self.assertIsNone(parse(name), name)

    def test_folder_and_prefix(self):
        find = _init_mod.find_projects
        # the nested layout of a survey: location / depth / project
        a20 = self._project("cur", "cur_sna", "cur_sna_20m", "cur_sna_20m_20200303")
        a5 = self._project("cur", "cur_sna", "cur_sna_5m", "cur_sna_5m_20200303",
                           ext=".ply")
        b10 = self._project("cur", "cur_snb_10m_20200304")
        c10 = self._project("cur", "cur_sna10_10m_20200304")  # not cur_sna
        self._project("cur", "cur_sna_40m_20200303", ext=None)  # no yaml/ply
        # nothing inside a project is searched (a folder there named like one)
        self._project("cur", "cur_snb_10m_20200304", "cur_snb_10m_20200304.photos",
                      "cur_snb_30m_20200304")
        self._project("bon", "bon_kal_20m_20210101")

        # a folder: everything below it, by location, then depth (numerically)
        self.assertEqual(find(os.path.join(self.root, "cur")), [a5, a20, c10, b10])
        self.assertEqual(len(find(self.root)), 5)
        # a project folder: itself
        self.assertEqual(find(a20), [a20])
        # a prefix: whole parts of the id, below the current folder
        os.chdir(self.root)
        rel = lambda paths: [os.path.relpath(p, self.root) for p in paths]  # noqa: E731
        self.assertEqual(rel(find("cur_sna")), rel([a5, a20]))
        self.assertEqual(rel(find("cur_sna_")), rel([a5, a20]))
        self.assertEqual(len(find("cur")), 4)
        self.assertEqual(find("cur_sn"), [])
        self.assertEqual(rel(find("bon")), ["bon/bon_kal_20m_20210101"])
        # a prefix with a folder
        os.chdir(os.path.join(self.root, "bon"))
        self.assertEqual(rel(find(os.path.join("..", "cur", "cur_snb"))), rel([b10]))
        # depth limit: folders two levels down are looked at, not searched
        bon = os.path.join(self.root, "bon", "bon_kal_20m_20210101")
        self.assertEqual(find(self.root, max_depth=2), [bon, c10, b10])


@_needs_env
class TestOverviewClouds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = _REAL["substrata.stratified"]
        cls.dir = tempfile.mkdtemp()
        src = os.path.join(cls.dir, "src.ply")
        cls.rec = _write_ply(src)
        cls.ply = st.stratify_ply(src, os.path.join(cls.dir, "plot.ply"),
                                  cluster_size=5_000, progress=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def test_sample_pointcloud_is_a_transformed_prefix(self):
        with _real_modules():
            st = _REAL["substrata.stratified"]
            lp = st.StratifiedPly(self.ply)
            W = np.eye(4)
            W[:3, :3] = 0.5 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
            W[:3, 3] = [1, 2, 3]
            pcd = lp.sample_pointcloud(20_000, transform=W)
            n = lp.prefix_for_budget(20_000)
            self.assertEqual(len(pcd.points), n)
            rec = lp.read_prefix(n)
            np.testing.assert_allclose(
                pcd.points, st.ply_xyz(rec) @ W[:3, :3].T + W[:3, 3])
            np.testing.assert_allclose(pcd.colors, st.ply_rgb(rec) / 255.0)
            self.assertEqual(pcd.filepath, self.ply)
            self.assertIsNone(getattr(pcd, "normals", None))
            # a budget above the cloud: all of it
            self.assertEqual(len(lp.sample_pointcloud(10**9).points), len(self.rec))

    def test_overview_pointcloud(self):
        with _real_modules():
            PI = _init_mod.ProjectInitializer
            W = np.diag([2.0, 2.0, 2.0, 1.0])
            corr = {"model": "srgb_affine", "matrix": np.eye(3) * 0.5,
                    "offset": np.zeros(3)}
            fake = SimpleNamespace(id="plot", ply_full_path=self.ply,
                                   ply_stratified=True,
                                   ply_filepath=None, world_transform=W,
                                   color_correction=None)
            pcd = PI.overview_pointcloud(fake, max_points=20_000)
            st = _REAL["substrata.stratified"]
            lp = st.StratifiedPly(self.ply)
            rec = lp.read_prefix(lp.prefix_for_budget(20_000))
            np.testing.assert_allclose(pcd.points, 2 * st.ply_xyz(rec))
            # the colour correction (halved colours)
            fake.color_correction = corr
            corrected = PI.overview_pointcloud(fake, max_points=20_000)
            np.testing.assert_allclose(corrected.colors, pcd.colors * 0.5, atol=1e-9)
            fake.color_correction = None
            # in the original frame
            raw = PI.overview_pointcloud(fake, max_points=20_000, world=False)
            np.testing.assert_allclose(raw.points, st.ply_xyz(rec))
            fake.ply_full_path, fake.ply_stratified = None, False
            with self.assertRaises(ValueError):
                PI.overview_pointcloud(fake)

    def test_cli_multiview(self):
        """``substrata multiview`` on two small projects: PDF and per-plot CSV."""
        import csv
        import yaml

        st = _REAL["substrata.stratified"]
        root = tempfile.mkdtemp(dir=self.dir)
        W = np.diag([0.5, 0.5, 0.5, 1.0])
        W[:3, 3] = [0, 0, -20.0]
        for depth in (20, 40):
            pid = f"tst_loc_{depth}m_20240101"
            d = os.path.join(root, "tst_loc", pid)
            os.makedirs(d)
            src = os.path.join(d, "src.ply")
            _write_ply(src, n=30_000, seed=depth)
            st.stratify_ply(src, os.path.join(d, f"{pid}.ply"), cluster_size=5_000,
                            progress=False)
            os.remove(src)
            config = {}
            if depth == 20:  # three cameras, one disabled
                with open(os.path.join(d, f"{pid}.cams.xml"), "w") as f:
                    f.write('<document><chunk><cameras>'
                            '<camera id="0" label="a"/>'
                            '<camera id="1" label="b" enabled="false"/>'
                            '<group label="g"><camera id="2" label="c" '
                            'enabled="true"/></group></cameras></chunk></document>')
                config["cams_xml"] = f"{pid}.cams.xml"
            with open(os.path.join(d, f"{pid}.yaml"), "w") as f:
                yaml.safe_dump({**config, "id": pid, "path": d, "ply": f"{pid}.ply",
                                "world_transform": W.tolist(), "depth_offset": -20.0,
                                "up_vector": [0.0, 0.0, 0.5],
                                "depth_per_unit": 0.5}, f)
        out = os.path.join(root, "out.pdf")
        args = _REAL["substrata.cli"].build_parser().parse_args(
            ["multiview", os.path.join(root, "tst_loc"), "--slope", "--auto-contrast",
             "-n", "20000", "--output-pdf", out])
        modules = dict(_REAL, **{"substrata.initializer": _init_mod})
        with mock.patch.dict(sys.modules, modules), \
                contextlib.redirect_stdout(io.StringIO()):
            _REAL["substrata.cli"].handle_multiview(args)
        with open(out, "rb") as f:
            self.assertEqual(len(re.findall(rb"/Type\s*/Page(?![a-z])", f.read())), 1)
        with open(os.path.join(root, "out.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["nominal_depth_m"] for r in rows], ["20", "40"])
        for r in rows:
            self.assertEqual(r["error"], "")
            # a 20 x 10 unit plot at 0.5 m per unit, flat at the depth offset
            self.assertAlmostEqual(float(r["length_m"]), 10, delta=0.1)
            self.assertAlmostEqual(float(r["width_m"]), 5, delta=0.1)
            # the full PLY's points
            self.assertEqual(r["points"], "30000")
            self.assertAlmostEqual(float(r["centroid_depth_m"]), -20, delta=0.05)
            self.assertLess(float(r["slope_deg"]), 1)
        # the enabled cameras of the cams.xml; none without cams.xml or photos
        self.assertEqual([r["photos"] for r in rows], ["2", ""])

    def test_decimate_without_normals(self):
        with _real_modules():
            pc = _REAL["substrata.pointclouds"]
            for colors in (True, False):
                out = pc.get_decimated_pcd(_cloud((2, 1), n=1000, colors=colors), 100)
                self.assertEqual(len(out.points), 100)


@_needs_env
class TestSlopePlane(unittest.TestCase):
    def test_slope_plane_fit(self):
        m = _REAL["substrata.measurements"]
        rng = np.random.default_rng(1)
        # a rough plane: the slope exactly, the roughness in the RMS, no tilt
        rough = _tilted(25, (20, 8), n=200_000,
                        bump=lambda x, y: rng.normal(0, 0.05, len(x)))
        fit = m.slope_plane_fit(rough)
        self.assertAlmostEqual(fit.slope_deg, 25, delta=0.1)
        self.assertAlmostEqual(fit.rms_m, 0.05 * np.cos(np.radians(25)), delta=0.01)
        self.assertLess(fit.tilt_p90_deg, 3)
        self.assertGreater(fit.plane[2], 0)  # normal up
        self.assertEqual(fit.deviation.shape, (200_000,))
        # the same plane as orient --slope (PCA, normal up)
        a, b, c, d, _ = m.get_best_fit_plane_pca(rough, align_normals=False)
        np.testing.assert_allclose(fit.plane, (a, b, c, d), atol=1e-9)
        # a plot that bends (a terrace below a 45 deg wall): tilted parts
        bent = _tilted(0, (20, 8), n=200_000,
                       bump=lambda x, y: -np.clip(x - 10, 0, None))
        fit = m.slope_plane_fit(bent)
        self.assertGreater(fit.tilt_p90_deg, 15)
        # an array works too
        self.assertAlmostEqual(m.slope_plane_fit(np.asarray(rough.points)).slope_deg,
                               25, delta=0.1)

    def test_aspect_variation(self):
        """A rough straight slope keeps one downslope direction; a horseshoe's
        (an amphitheatre opening to +x) turns across the plot."""
        m = _REAL["substrata.measurements"]
        # rough straight slope: 30 deg towards +x with 0.5 m metre-scale relief
        straight = _tilted(30, (30, 10), n=60_000, seed=4,
                           bump=lambda x, y: 0.5 * np.sin(2 * x) * np.cos(2.5 * y))
        # horseshoe: down towards a centre line from both sides as well
        horseshoe = _tilted(20, (30, 10), n=60_000, seed=4,
                            bump=lambda x, y: 0.8 * np.abs(y - 5))
        fs, fh = m.slope_plane_fit(straight), m.slope_plane_fit(horseshoe)
        self.assertLess(fs.aspect_p90_deg, 15)
        self.assertGreater(fh.aspect_p90_deg, 30)
        # the mean downslope direction: +x (azimuth 0)
        for f in (fs, fh):
            self.assertLess(min(f.aspect_mean_deg, 360 - f.aspect_mean_deg), 5)
        # per-cell directions are unit vectors
        self.assertTrue(np.allclose(np.hypot(*fs.downslope_dir.T), 1))
        self.assertEqual(len(fs.downslope_xy), len(fs.aspect_dev_deg))

    def test_footprint_dimensions(self):
        m = _REAL["substrata.measurements"]
        rng = np.random.default_rng(2)
        # a 30 x 8 m plot turned 30 deg, with a 10 x 4 m hole
        n = 200_000
        xy = rng.uniform(0, 1, (n, 2)) * [30, 8]
        xy = xy[~((np.abs(xy[:, 0] - 15) < 5) & (np.abs(xy[:, 1] - 4) < 2))]
        t = np.radians(30)
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        pts = np.c_[xy @ rot.T, rng.normal(0, 0.1, len(xy))]
        fp = m.footprint_dimensions(pts, cell_m=0.25)
        # the box turned with the plot (the axis-aligned box is much larger)
        self.assertAlmostEqual(fp.length_m, 30, delta=0.05)
        self.assertAlmostEqual(fp.width_m, 8, delta=0.05)
        self.assertAlmostEqual(fp.azimuth_deg, 30, delta=1)
        self.assertGreater(np.prod(np.ptp(pts[:, :2], axis=0)), 1.8 * 30 * 8)
        # covered area: the plot without its hole, plus the edge cells counted
        # whole (~104 m of edge x half a cell)
        self.assertAlmostEqual(fp.area_m2, 30 * 8 - 10 * 4 + 104 * 0.125, delta=4)

    def test_ortho_values_and_colormap(self):
        with _real_modules():
            OrthoMap = _REAL["substrata.ortho"].OrthoMap
            pcd = _tilted(0, (4, 2), n=50_000)
            vals = np.asarray(pcd.points)[:, 0] - 2  # -2 .. 2 along x
            for mode in ("mean", "surface"):
                om = OrthoMap(pcd, pixel_width=40, values=vals, color_mode=mode)
                self.assertEqual(om.values.shape, (om.height, om.width))
                # each column holds the values of its x
                cols = np.nanmean(om.values, axis=0)
                self.assertTrue(np.all(np.diff(cols) > 0))
                self.assertAlmostEqual(cols[0], -2 + om.resolution / 2, delta=0.06)
                img = om.apply_colormap("RdBu_r", -2, 2)
                self.assertIs(img, om.image)
                self.assertEqual(om.value_range, (-2.0, 2.0))
                # blue on the left, red on the right
                self.assertGreater(img[:, 0, 2].mean(), img[:, 0, 0].mean())
                self.assertGreater(img[:, -1, 0].mean(), img[:, -1, 2].mean())
            # default range: symmetric about 0
            om.apply_colormap()
            self.assertAlmostEqual(om.value_range[0], -om.value_range[1])
            with self.assertRaises(ValueError):
                OrthoMap(pcd, values=vals[:10])
            with self.assertRaises(ValueError):
                OrthoMap(pcd, values=vals, color_mode="brightest")
            with self.assertRaises(ValueError):
                OrthoMap(pcd).apply_colormap()

    def test_ortho_contrast(self):
        with _real_modules():
            OrthoMap = _REAL["substrata.ortho"].OrthoMap
            SimplePointCloud = _REAL["substrata.pointclouds"].SimplePointCloud
            rng = np.random.default_rng(0)
            n = 50_000
            pts = np.c_[rng.uniform(0, 4, n), rng.uniform(0, 2, n), np.zeros(n)]
            # dark, low-contrast colours; a disc with no points in the middle
            keep = np.hypot(pts[:, 0] - 2, pts[:, 1] - 1) > 0.5
            pts = pts[keep]
            dull = 0.2 + 0.1 * rng.random((len(pts), 3))
            pcd = SimplePointCloud(pts, dull)
            plain = OrthoMap(pcd, pixel_width=80)
            empty = np.all(plain.image == 255, axis=-1)
            self.assertTrue(empty.any())
            om = OrthoMap(pcd, pixel_width=80, contrast="stretch")
            self.assertEqual(om.contrast, "stretch")
            # the background stays white, points never become pure white
            np.testing.assert_array_equal(np.all(om.image == 255, axis=-1), empty)
            filled = om.image[~empty].astype(float)
            self.assertLess(filled.max(), 255)
            # stretched from the points only (not the white background)
            before = plain.image[~empty].astype(float)
            self.assertGreater(np.ptp(filled), 2 * np.ptp(before))
            # the same reference gives the same adjustment
            ref = plain.filled_pixels()
            other = OrthoMap(pcd, pixel_width=80)
            other.apply_contrast("stretch", reference=ref)
            np.testing.assert_array_equal(other.image, om.image)
            # none: unchanged
            np.testing.assert_array_equal(
                OrthoMap(pcd, pixel_width=80, contrast="none").image, plain.image)
            for method in ("stretch-rgb", "clahe"):
                img = OrthoMap(pcd, pixel_width=80, contrast=method).image
                np.testing.assert_array_equal(np.all(img == 255, axis=-1), empty)


@_needs_env
class TestFigures(unittest.TestCase):
    def setUp(self):
        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, "all")

    def test_views_ortho_is_dense_and_unresampled(self):
        with _real_modules():
            clouds = _REAL["substrata.visualizations.clouds"]
            pcd = _cloud((4, 1), n=40_000)
            fig = clouds.plot_views(pcd)
            im = fig.axes[0].images[0]
            self.assertEqual(im.get_interpolation(), "none")
            img = np.asarray(im.get_array())
            # density-matched: ~3 points per pixel, and no pinholes inside
            pixels = img.shape[0] * img.shape[1]
            self.assertTrue(40_000 / 6 < pixels < 40_000, img.shape)
            self.assertFalse((img[2:-2, 2:-2] == 255).all(-1).any())

    def test_nice_length(self):
        clouds = _REAL["substrata.visualizations.clouds"]
        self.assertEqual(clouds._nice_length(7.7), 5)
        self.assertEqual(clouds._nice_length(1.3), 1)
        self.assertAlmostEqual(clouds._nice_length(0.031), 0.02)
        self.assertEqual(clouds._nice_length(10), 10)

    def test_layout(self):
        layout = _REAL["substrata.visualizations.clouds"]._multiview_layout
        a4 = (8.27, 11.69)
        # long, narrow plots: stacked
        lay = layout(4, (40, 8), a4)
        self.assertEqual((lay["rows"], lay["cols"]), (4, 1))
        # one very long plot: landscape
        lay = layout(1, (40, 2), a4)
        self.assertGreater(lay["page"][0], lay["page"][1])
        # square plots: a grid
        lay = layout(4, (10, 10), a4)
        self.assertEqual((lay["rows"], lay["cols"]), (2, 2))
        # every cell holds the span at the chosen scale
        for n, span in ((3, (30, 10)), (5, (12, 9))):
            lay = layout(n, span, a4)
            self.assertLessEqual(span[0] * lay["scale"], lay["cell"][0] + 1e-9)
            self.assertLessEqual(span[1] * lay["scale"], lay["cell"][1] + 1e-9)

    def test_layout_with_side_views(self):
        layout = _REAL["substrata.visualizations.clouds"]._multiview_layout
        a4 = (8.27, 11.69)
        plain = layout(4, (40, 8), a4)
        lay = layout(4, (40, 8), a4, side=True)
        # a column of a fixed share of the panel, next to the top-down view
        self.assertAlmostEqual(lay["side_in"], 0.3 * lay["cell_w"])
        self.assertAlmostEqual(
            lay["cell_w"], lay["cell"][0] + lay["side_in"] + lay["side_gap_in"])
        self.assertLess(lay["scale"], plain["scale"])
        self.assertEqual(plain["side_in"], 0)
        # one plot on a page: the column does not crowd out the plot
        lay = layout(1, (40, 14), a4, side=True)
        self.assertGreater(lay["cell"][0], 2 * lay["side_in"])

    def test_side_view_matrix(self):
        clouds = _REAL["substrata.visualizations.clouds"]
        # a plane rising 30 deg towards +y: downslope is -y
        t = np.radians(30)
        view = clouds._side_view_matrix([0, -np.sin(t), np.cos(t)])
        np.testing.assert_allclose(view @ view.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(view), 1)
        np.testing.assert_allclose(view[0], [0, -1, 0], atol=1e-12)  # right: downslope
        np.testing.assert_allclose(view[1], [0, 0, 1])  # up: z
        # the sign of the normal does not matter
        np.testing.assert_allclose(
            clouds._side_view_matrix([0, np.sin(t), -np.cos(t)]), view)
        # no normal or a level plane: along y, x to the right
        for normal in (None, [0, 0, 1]):
            view = clouds._side_view_matrix(normal)
            np.testing.assert_allclose(view[0], [1, 0, 0])
            self.assertAlmostEqual(np.linalg.det(view), 1)

    def test_multiview_slope_column(self):
        with _real_modules():
            clouds = _REAL["substrata.visualizations.clouds"]
            m = _REAL["substrata.measurements"]
            panels = [{"label": f"{d} m", "pcd": _tilted(d, (8, 3)),
                       "metres_per_unit": 1.0} for d in (10, 40)]
            for p in panels:
                p["slope_fit"] = m.slope_plane_fit(p["pcd"])
                p["photos"], p["points"] = 1234, 2_826_172_181
                p["centroid_depth_m"] = -12.34
            panels.append({"label": "60 m", "pcd": _tilted(20, (8, 3)),
                           "metres_per_unit": None})  # not oriented: no fit
            panels.append({"label": "80 m", "pcd": None, "metres_per_unit": None})
            fig = clouds.plot_multiview(panels, dpi=60, slope=True, contrast="stretch")
            # top-down, side and heatmap per plot; the error panel alone; colour bar
            self.assertEqual(len(fig.axes), 3 * 3 + 1 + 1)
            (top10, side10, heat10, top40, side40, heat40, _, side60,
             heat60) = fig.axes[1:10]
            for deg, ax in ((10, side10), (40, side40)):
                self.assertIn(f"{deg}\N{DEGREE SIGN} slope", ax.get_title())
                self.assertIn("tilt P90", ax.get_title())
                self.assertIn("RMS", ax.get_title())
            self.assertIn("not oriented", side60.get_title())
            # the counts in the title, the depth on the level line
            self.assertIn("(1,234 photos, 2.8 B points)", top10.get_title())
            self.assertIn("-12.3 m", [t.get_text() for t in side10.texts])
            self.assertIn("aspect P90", side10.get_title())
            self.assertEqual(len(heat60.images), 0)
            # side views: true proportions (the limits fill the box), one scale;
            # heatmaps one scale too
            w_in, h_in = fig.get_size_inches()
            for ax in (side10, side40):
                pos = ax.get_position()
                (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
                self.assertAlmostEqual((x1 - x0) / (y1 - y0),
                                       (pos.width * w_in) / (pos.height * h_in))
                self.assertEqual(ax.get_aspect(), 1.0)
            self.assertEqual(side10.get_xlim(), side40.get_xlim())
            self.assertEqual(heat10.get_xlim(), heat40.get_xlim())

            def height(ax):  # the plot's height in its side view
                img = np.asarray(ax.images[0].get_array())
                rows = np.flatnonzero((img < 255).any(-1).any(1))
                y0, y1 = ax.images[0].get_extent()[2:]
                return (rows[-1] - rows[0] + 1) / img.shape[0] * (y1 - y0)

            for deg, ax in ((10, side10), (40, side40)):
                self.assertAlmostEqual(height(ax), 8 * np.tan(np.radians(deg)),
                                       delta=0.3)
            # the heatmap shows the distances to the plane (a plane: all ~0, white)
            img = np.asarray(heat40.images[0].get_array()).astype(float)
            inside = (img < 255).any(-1)
            self.assertLess(np.abs(img[inside] - img[inside].mean(0)).max(), 40)
            # no arrow any more
            self.assertEqual([t.get_text() for t in top40.texts], [])

    def test_multiview_shares_the_scale(self):
        with _real_modules():
            clouds = _REAL["substrata.visualizations.clouds"]
            panels = [
                {"label": "5 m", "pcd": _cloud((30, 8)), "metres_per_unit": 1.0},
                {"label": "20 m", "pcd": _cloud((12, 6), seed=1),
                 "metres_per_unit": 1.0},
                {"label": "40 m", "pcd": _cloud((300, 80), seed=2),
                 "metres_per_unit": None},  # not scaled: its own scale
                {"label": "60 m", "pcd": None, "metres_per_unit": None,
                 "error": "no point cloud"},
            ]
            fig = clouds.plot_multiview(panels, title="cur_sna", dpi=100)
            axes = fig.axes
            self.assertEqual(len(axes), 4)
            w_in = fig.get_size_inches()[0]

            def metres_per_inch(ax):
                x0, x1 = ax.get_xlim()
                return (x1 - x0) / (ax.get_position().width * w_in)

            self.assertAlmostEqual(metres_per_inch(axes[0]), metres_per_inch(axes[1]))
            self.assertNotAlmostEqual(metres_per_inch(axes[2]),
                                      metres_per_inch(axes[0]))
            self.assertIn("not scaled", axes[2].get_title())
            self.assertEqual(len(axes[3].images), 0)
            self.assertIn("no point cloud", [t.get_text() for t in axes[3].texts])
            for ax in axes[:3]:
                self.assertEqual(ax.images[0].get_interpolation(), "none")
            # the 30 m plot fills its cell's width (it sets the shared span)
            x0, x1 = axes[0].images[0].get_extent()[:2]
            fill = (x1 - x0) / np.diff(axes[0].get_xlim())[0]
            self.assertAlmostEqual(fill, 1, delta=0.02)

    def test_cli_parser(self):
        cli = _REAL["substrata.cli"]
        args = cli.build_parser().parse_args(["multiview", "cur_sna"])
        self.assertEqual((args.target, args.points, args.output_pdf),
                         ("cur_sna", None, None))
        self.assertEqual(cli.build_parser().parse_args(["multiview"]).target, ".")
        self.assertFalse(args.slope)
        self.assertIsNone(args.auto_contrast)
        parse = cli.build_parser().parse_args
        self.assertEqual(parse(["multiview", "x", "--auto-contrast"]).auto_contrast,
                         "stretch")
        args = parse(["multiview", "--auto-contrast", "clahe", "x"])
        self.assertEqual((args.auto_contrast, args.target), ("clahe", "x"))
        self.assertTrue(cli.build_parser().parse_args(["multiview", "--slope"]).slope)
        args = cli.build_parser().parse_args(["views", "-n", "1000"])
        self.assertEqual(args.points, 1000)


if __name__ == "__main__":
    unittest.main()
