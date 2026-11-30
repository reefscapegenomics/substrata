"""Colonies (colonies.py) on a synthetic scene: two dome-shaped colonies on a plane,
seen by twelve cameras looking down, with a stand-in for SAM2 whose masks are the
colony's projection (and, among its three per point, a part and an oversize mask
that differ from photo to photo, as SAM2's do)."""

import os

import numpy as np
import pytest

from substrata import colonies as col
from substrata.cameras import _HITS_CACHE, Camera, Sensor

SPACING = 0.005  # m (identity world transform: model units are metres)
DISKS = [((0.0, 0.0), 0.10), ((0.26, 0.0), 0.08)]  # (centre, radius) of the colonies
DOME = 0.02  # m, colony height


def _scene():
    g = np.arange(-0.6, 0.6 + 1e-9, SPACING)
    xx, yy = np.meshgrid(g, g)
    pts = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)]
    which = np.full(len(pts), -1)
    for k, ((cx, cy), r) in enumerate(DISKS):
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        on = d <= r
        pts[on, 2] = DOME * (1 - (d[on] / r) ** 2)
        which[on] = k
    return pts, which


def _cameras(n=12, ring=0.35, height=0.8):
    sensor = Sensor(0, "s", {"width": 1000, "height": 750},
                    {"f": 900.0, "cx": 0.0, "cy": 0.0, "k1": 0.0, "k2": 0.0, "k3": 0.0,
                     "p1": 0.0, "p2": 0.0})
    cams = []
    for i in range(n):
        a = 2 * np.pi * i / n
        pos = np.array([ring * np.cos(a), ring * np.sin(a), height])
        # looking down (camera z -> world -z), tilted towards the centre, turned by a
        tilt = np.arctan2(ring, height)
        Rx = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
        Ry = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = pos
        c = Camera(cam_id=i, camera_transform=T, coords=pos.copy(), path=f"/p/plot.photos/{i}.jpg")
        c.sensor = sensor
        cams.append(c)
    return cams


class FakeSam:
    """SAM2 stand-in: the mask of the colony a prompt falls on is its projection;
    of three masks per point, one is a part of it (the image's left half) and one
    adds a box that moves with the photo, so only the whole colony agrees in 3-D."""

    def __init__(self, cams, pts, which):
        self.cams = {c.filepath: c for c in cams}
        self.pts, self.which = pts, which
        self.cam = None
        self.calls = []

    def set_image(self, key, image):
        self.cam = self.cams[key]

    def _colony_mask(self, k):
        from scipy import ndimage
        x, y, _d, _r, iv = self.cam.project_points(self.pts[self.which == k], use_orig_coords=True)
        m = np.zeros((750, 1000), bool)
        x, y = np.rint(x[iv]).astype(int), np.rint(y[iv]).astype(int)
        ok = (x >= 0) & (x < 1000) & (y >= 0) & (y < 750)
        m[y[ok], x[ok]] = True
        return ndimage.binary_fill_holes(ndimage.binary_dilation(m, iterations=3))

    def _hit(self, xy):
        for k in range(len(DISKS)):
            m = self._colony_mask(k)
            xi, yi = int(round(xy[0])), int(round(xy[1]))
            if 0 <= yi < 750 and 0 <= xi < 1000 and m[yi, xi]:
                return m
        m = np.zeros((750, 1000), bool)
        m[max(0, int(xy[1]) - 20):int(xy[1]) + 20, max(0, int(xy[0]) - 20):int(xy[0]) + 20] = True
        return m

    def point_masks(self, xy):
        whole = self._hit(xy)
        part = whole.copy()
        part[:, int(xy[0]):] = False  # (the image's left half of it)
        big = whole.copy()
        i = int(self.cam.cam_id)
        big[100 + 30 * (i % 5):300 + 30 * (i % 5), 50 * (i % 7):200 + 50 * (i % 7)] = True
        return np.array([part, whole, big]), np.array([0.95, 0.9, 0.85])  # (the part scores best)

    def points_mask(self, xys, labels=None):
        self.calls.append((self.cam.cam_id, np.asarray(xys, float), list(labels or [])))
        return self._hit(xys[0])


@pytest.fixture()
def real_modules():
    """The real substrata modules for the duration of a test (other test files leave
    stand-ins such as a bare ``substrata.annotations`` in ``sys.modules``)."""
    import sys
    stubs = {k: m for k, m in sys.modules.items()
             if k.startswith("substrata.") and getattr(m, "__file__", None) is None}
    for k in stubs:
        del sys.modules[k]
    yield
    sys.modules.update(stubs)


@pytest.fixture()
def scene():
    _HITS_CACHE.clear()
    pts, which = _scene()
    cams = _cameras()

    def source(lo, hi):
        return pts[((pts >= lo) & (pts <= hi)).all(1)]

    seg = col.ColonySegmenter(cams, source, np.eye(4), FakeSam(cams, pts, which),
                              image_loader=lambda path, mx: np.zeros((750, 1000, 3), np.uint8))
    return seg, pts, which


def _truth_iou(c, pts, which, k):
    from scipy.spatial import cKDTree
    truth = pts[which == k]
    got = cKDTree(c.points).query(truth, distance_upper_bound=1e-6)[0] < np.inf
    return got.sum() / (len(truth) + len(c.points) - got.sum())


def test_colony_from_its_seed(scene):
    """The whole colony (not the part SAM2 scores best, nor the oversize mask),
    its size, and an anchor near its middle."""
    seg, pts, which = scene
    c = seg.segment([0.0, 0.0, DOME], "s1", "CS_ACR")
    assert c is not None, seg.last_error
    assert _truth_iou(c, pts, which, 0) > 0.9
    assert c.agreement > 0.85 and "views_disagree" not in c.flags
    m = c.metrics
    assert m["planar_area_m2"] == pytest.approx(np.pi * 0.1 ** 2, rel=0.15)
    assert m["max_diameter_m"] == pytest.approx(0.2, rel=0.1)
    assert m["height_m"] == pytest.approx(DOME, abs=0.005)
    assert np.linalg.norm(np.asarray(m["anchor"])[:2]) < 0.02 and m["centroid_on_colony"]
    assert not m["truncated"]
    assert c.seed_ids == ["s1"] and c.seed_labels == ["CS_ACR"] and len(c.views) >= 2


def test_neighbour_left_out(scene):
    seg, pts, which = scene
    c = seg.segment([0.26, 0.0, DOME], "s2")
    assert c is not None, seg.last_error
    assert _truth_iou(c, pts, which, 1) > 0.9
    assert np.all(np.hypot(c.points[:, 0], c.points[:, 1]) > 0.11)  # (none of the other colony)


def test_classifier_vote(scene):
    seg, pts, which = scene

    class Clf:
        classes = ["ALGAE", "CORAL_X"]

        def classify_points(self, paths, xs, ys, gsd_mm=None, progress=False):
            n = len(paths)
            p = np.tile([0.2, 0.8], (n, 1)).astype(np.float32)
            p[::8] = [0.95, 0.05]  # (one in four points, read in two views: algae)
            return p, np.ones(n, bool)

    seg.classifier = Clf()
    seg.coral = ["CORAL_X"]
    c = seg.segment([0.0, 0.0, DOME], "s1")
    cl = c.classification
    assert cl["label"] == "CORAL_X" and cl["n"] == seg.params.classify_points
    assert cl["coral_share"] == pytest.approx(0.75, abs=0.05) and cl["label_share"] == cl["coral_share"]
    assert cl["votes"]["CORAL_X"] + cl["votes"]["ALGAE"] == cl["n"]


def test_visible_points_hide_what_is_behind():
    _HITS_CACHE.clear()
    g = np.arange(-0.2, 0.2, 0.005)
    xx, yy = np.meshgrid(g, g)
    top = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, 0.1)]
    bottom = top.copy()
    bottom[:, 2] = 0.0
    cam = _cameras(1, ring=0.0)[0]
    vis, x, y = col.visible_points(cam, np.vstack([top, bottom]), 1.0, (750, 1000), 0.005, 0.01)
    n = len(top)
    assert vis[:n].mean() > 0.95 and vis[n:].mean() < 0.05


def test_flags():
    c = col.Colony(id="x", seed=np.zeros(3), points=np.zeros((0, 3), np.float32), agreement=0.9,
                   classification={"coral_share": 0.4, "label_share": 0.5}, metrics={"truncated": True})
    assert col.colony_flags(c) == ["not_coral", "mixed_label", "truncated"]
    c.agreement, c.classification, c.metrics = 0.5, None, {}
    assert col.colony_flags(c) == ["views_disagree"]


def test_rounds_for_spacing():
    class Idx:
        counts = np.array([[100], [100], [200], [400]])  # (rounds x clusters)
        area = np.array([1.0])

    class Lp:
        index = Idx()

        def query_box(self, lo, hi, rounds=None):  # a grid twice as fine per round
            step = 0.04 / 2 ** (rounds - 1)
            g = np.arange(-0.1, 0.1, step)
            xx, yy = np.meshgrid(g, g)
            rec = np.zeros(xx.size, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
            rec["x"], rec["y"] = xx.ravel() + lo[0] + 0.1, yy.ravel() + lo[1] + 0.1
            return rec

    # from the index: half the mean spacing, 0.5 sqrt(1/n) m: 0.05, 0.0354, 0.025, 0.0177
    assert col.rounds_for_spacing(Lp(), 0.05, 1.0) == 1
    assert col.rounds_for_spacing(Lp(), 0.03, 1.0) == 3
    assert col.rounds_for_spacing(Lp(), 0.001, 1.0) == 4
    assert col.rounds_for_spacing(Lp(), 0.06, 2.0) == 3  # (2 m per unit)
    # measured around probes: nearest-point spacing 0.04, 0.02, 0.01, 0.005 m
    assert col.rounds_for_spacing(Lp(), 0.012, 1.0, probes=[[0, 0, 0], [1, 1, 0]]) == 3
    assert col.rounds_for_spacing(Lp(), 0.001, 1.0, probes=[[0, 0, 0]]) == 4


def test_cameras_in_groups():
    from types import SimpleNamespace
    cams = [SimpleNamespace(group=g) for g in ("photos_A", "photos_B", "photos_A", "photos_B")]
    assert len(col.cameras_in_groups(cams, ["photos_A"])) == 2
    assert len(col.cameras_in_groups(cams, ["photos_*"])) == 4
    assert len(col.cameras_in_groups(cams, None)) == 4


def test_round_one_picks_the_mask_the_photos_agree_on(scene):
    """Without round 2 (its masks empty: the round-1 colony is kept), the colony is
    the whole one: of SAM2's three masks, the part scores best but only the whole
    colony agrees between photos."""
    seg, pts, which = scene
    seg.masker.points_mask = lambda xys, labels=None: np.zeros((750, 1000), bool)
    c = seg.segment([0.0, 0.0, DOME], "s1")
    assert c is not None, seg.last_error
    assert _truth_iou(c, pts, which, 0) > 0.9


def test_correction_clicks_reach_sam(scene):
    """``exclude`` / ``include`` clicks are negative / positive prompts in the photos
    where they are visible, at their pixel."""
    seg, pts, which = scene
    off = [0.26, 0.0, DOME]  # (on the other colony)
    on = [0.05, 0.05, DOME * 0.5]
    c = seg.segment([0.0, 0.0, DOME], "s1", exclude=[off], include=[on])
    assert c is not None
    calls = seg.masker.calls
    assert calls and all(lab.count(0) == 1 and lab[-1] == 0 for _cam, _xy, lab in calls)
    cams = {cm.cam_id: cm for cm in seg.cams}
    for cam_id, xy, lab in calls:
        x, y, *_r = cams[cam_id].project_points(np.array([off, on]), use_orig_coords=True)
        assert np.hypot(xy[-1, 0] - x[0], xy[-1, 1] - y[0]) < 2  # (the negative at the click)
        assert np.hypot(xy[-2, 0] - x[1], xy[-2, 1] - y[1]) < 2  # (the extra positive)


def test_corrections_reuse_the_session(scene):
    """Grown again under the same session name, the patch is not read again and round 1 does not run again (only
    round 2 with the clicks); another name starts afresh."""
    seg, pts, which = scene
    reads = []
    src = seg.points_source
    seg.points_source = lambda lo, hi: reads.append(1) or src(lo, hi)
    rounds1 = []
    pm = seg.masker.point_masks
    seg.masker.point_masks = lambda xy: rounds1.append(1) or pm(xy)
    a = seg.segment([0.0, 0.0, DOME], session="c1")
    n1 = len(rounds1)
    b = seg.segment([0.0, 0.0, DOME], session="c1", exclude=[[0.26, 0.0, DOME]], classify=False)
    assert len(reads) == 1 and len(rounds1) == n1 and b is not None
    assert _truth_iou(b, pts, which, 0) > 0.9 and len(b.views) == len(a.views)
    seg.segment([0.26, 0.0, DOME], session="c2")
    assert len(reads) == 2 and len(rounds1) > n1


def test_sam2_encodings_are_kept():
    class Pred:
        def __init__(self):
            self.encoded = []

        def set_image(self, image):
            self.encoded.append(int(image[0, 0, 0]))
            self._features, self._orig_hw, self._is_image_set = {"f": int(image[0, 0, 0])}, [(1, 1)], True

    m = col.Sam2Masker(predictor=Pred(), cache=2)
    img = lambda v: np.full((2, 2, 3), v, np.uint8)  # noqa: E731
    for key, v in [("a", 1), ("b", 2), ("a", 1), ("b", 2), ("c", 3), ("a", 1)]:
        m.set_image(key, img(v))
        assert m.predictor._features["f"] == v  # (the image's own encoding in place)
    assert m.predictor.encoded == [1, 2, 3, 1]  # (a and b once each; a again once c pushed it out)


def test_a_colony_at_the_box_edge_is_grown_in_a_larger_box(scene):
    seg, pts, which = scene
    seg.params.patch_half_m, seg.params.max_patch_half_m = 0.08, 0.32  # (the colony's radius: 0.1)
    reads = []
    src = seg.points_source
    seg.points_source = lambda lo, hi: reads.append(hi[0] - lo[0]) or src(lo, hi)
    c = seg.segment([0.0, 0.0, DOME], "s1")
    assert reads == pytest.approx([0.16, 0.32]) and not c.metrics["truncated"]  # (radius 0.1 fits the half 0.16)
    assert _truth_iou(c, pts, which, 0) > 0.9


def test_sizes_do_not_depend_on_the_patch_read():
    """The planar area's plane is the colony's own surroundings: a patch read further out (here onto a 45° slope)
    gives the same size."""
    g = np.arange(-1.0, 1.0, 0.005)
    xx, yy = np.meshgrid(g, g)
    pts = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)]
    far = pts[:, 0] > 0.3
    pts[far, 2] = pts[far, 0] - 0.3  # (the slope starts 0.3 m away)
    d = np.hypot(pts[:, 0], pts[:, 1])
    colony = pts[d <= 0.1]
    near = pts[np.abs(pts[:, :2]).max(1) <= 0.25]
    up = np.array([0, 0, 1.0])
    a = col.colony_metrics(colony, near, up, 1.0)["planar_area_m2"]
    b = col.colony_metrics(colony, pts, up, 1.0)["planar_area_m2"]
    assert a == pytest.approx(np.pi * 0.01, rel=0.1) and b == pytest.approx(a, rel=0.01)


def test_prepare_makes_the_colony_ready(scene):
    """prepare() reads the patch and the first photos, encodes them and grows the colony; segment() at that seed
    then returns it (nothing read or asked of SAM2 again), as it would have grown it; the last colony's session
    (for its corrections) is not touched by prepare()."""
    seg, pts, which = scene
    reads, sam = [], []
    src = seg.points_source
    seg.points_source = lambda lo, hi: reads.append(1) or src(lo, hi)
    pm, pk = seg.masker.point_masks, seg.masker.points_mask
    seg.masker.point_masks = lambda xy: sam.append(1) or pm(xy)
    seg.masker.points_mask = lambda xys, labels=None: sam.append(1) or pk(xys, labels)
    a = seg.segment([0.26, 0.0, DOME], session="c1")  # (the colony being reviewed)
    seed = [0.0, 0.0, DOME]
    reads.clear()
    assert seg.prepare(seed) == seg.params.initial_views and len(reads) == 1
    n = len(sam)
    c = seg.segment(seed, "s1", "CS", session="c2")
    assert c is not None and len(reads) == 1 and len(sam) == n  # (ready: nothing done again)
    assert c.seed_ids == ["s1"] and c.seed_labels == ["CS"] and _truth_iou(c, pts, which, 0) > 0.9
    assert seg.session["name"] == "c2"
    fresh = seg.segment(seed, "s1", "CS")  # (grown afresh: the same colony)
    assert len(c.points) == len(fresh.points) and c.agreement == fresh.agreement

    # prepare() leaves the colony under correction alone
    seg.segment([0.26, 0.0, DOME], session="c1")
    reads.clear()
    seg.prepare(seed)
    b = seg.segment([0.26, 0.0, DOME], session="c1", exclude=[seed])
    assert b is not None and len(reads) == 1 and len(b.views) == len(a.views)  # (only prepare's read)


def test_prepare_stopped(scene):
    """Stopped (stop() true), prepare() stops between photos: no colony ready, the session as it was; segment()
    grows the colony from what is ready. grow=False: the photos only."""
    seg, pts, which = scene
    reads = []
    src = seg.points_source
    seg.points_source = lambda lo, hi: reads.append(1) or src(lo, hi)
    seg.segment([0.26, 0.0, DOME], session="c1")
    before = seg.session
    calls = []
    seg.prepare([0.0, 0.0, DOME], stop=lambda: calls.append(1) or len(calls) > 2)
    assert len(seg._prepared["views"]) == 2 and seg._ready is None and seg.session is before
    c = seg.segment([0.0, 0.0, DOME], "s1")
    assert _truth_iou(c, pts, which, 0) > 0.9 and len(reads) == 2  # (the prepared patch used)
    calls.clear()
    seg.prepare([0.0, 0.0, DOME], stop=lambda: calls.append(1) or len(calls) > 7)  # (stopped while growing)
    assert seg._ready is None and seg.session["seed"][0] == 0.0
    seg.prepare([0.26, 0.0, DOME], grow=False)
    assert seg._ready is None and len(seg._prepared["views"]) == seg.params.initial_views
    seg.segment([0.0, 0.0, DOME], "s2")  # (not the prepared seed: read afresh; the prepared one dropped)
    assert seg._prepared is None


def test_vote_later(scene):
    """classify="later": no vote in the colony, its inputs in pending_vote; vote() of them is the vote
    classify=True gives (colonylayer.set_vote writes it: test_colonylayer)."""
    seg, pts, which = scene

    class Clf:
        classes = ["ALGAE", "CORAL_X"]

        def classify_points(self, paths, xs, ys, gsd_mm=None, progress=False):
            return np.tile([0.9, 0.1], (len(paths), 1)), np.ones(len(paths), bool)  # (all algae)

    seg.classifier = Clf()
    seg.coral = ["CORAL_X"]
    now = seg.segment([0.0, 0.0, DOME], "s1")
    later = seg.segment([0.0, 0.0, DOME], "s1", classify="later")
    assert later.classification is None and "not_coral" not in later.flags
    assert seg.vote(seg.pending_vote) == now.classification and now.classification["label"] == "ALGAE"
