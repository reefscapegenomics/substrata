"""The colony layer of annotation sets (colonylayer.py): colonies grown in place at a
set's points, moved to their anchors on acceptance and back, rows on one colony,
colonies added as rows, the classifier's vote and the set's flags, points of
another set linked to the colonies they lie on (match-annotations' columns) and
the colonies' labels from them, and a set derived from intercepts.

Most tests grow colonies with a stand-in segmenter (a colony is the disk of the
synthetic scene of test_colonies that the seed is on); one uses the real one."""

import csv
import os

import numpy as np
import pytest

from substrata import colonies as col
from substrata import colonylayer as lay
from test_colonies import DISKS, DOME, _scene, real_modules, scene  # noqa: F401 (fixtures)

W = np.diag([2.0, 2.0, 2.0, 1.0])
W[:3, 3] = [1.0, 2.0, 3.0]
HEAD = ["id", "orig_x", "orig_y", "orig_z", "label", "label_conf", "world_x", "world_y", "world_z",
        "cam_filepath", "cam_x", "cam_y"]


def _z(x, y):
    """The scene's surface height at (x, y)."""
    for (cx, cy), r in DISKS:
        d = np.hypot(x - cx, y - cy)
        if d <= r:
            return DOME * (1 - (d / r) ** 2)
    return 0.0


def _p(x, y):
    return [x, y, _z(x, y)]


def _write_set(path, rows, extra=(), sidecar=None):
    """An annotation CSV: rows {id, xyz, label?, cam?, other columns}."""
    from substrata import sidecars

    path = str(path)
    head = HEAD + list(extra)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            x, y, z = r["xyz"]
            wx, wy, wz = (W @ [x, y, z, 1.0])[:3]
            cam = r.get("cam") or ("", "", "")
            cells = {"id": r["id"], "orig_x": x, "orig_y": y, "orig_z": z, "label": r.get("label", ""),
                     "label_conf": "", "world_x": wx, "world_y": wy, "world_z": wz,
                     "cam_filepath": cam[0], "cam_x": cam[1], "cam_y": cam[2],
                     **{k: r.get(k, "") for k in extra}}
            w.writerow([cells[h] for h in head])
    sidecars.write_annotation_sidecar(path, {"world_transform": W, **(sidecar or {})})
    return path


def _rows(path):
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


class FakeSeg:
    """A colony is the scene disk the seed is on (all of it); None off them."""

    m_per_unit = 1.0

    def __init__(self):
        self.pts, self.which = _scene()
        self.calls = []
        self.last_error = None

    def segment(self, seed, seed_id="", seed_label="", **kw):
        self.calls.append(seed_id)
        seed = np.asarray(seed, float)
        for k, ((cx, cy), r) in enumerate(DISKS):
            if np.hypot(seed[0] - cx, seed[1] - cy) <= r and seed[2] > -0.01:
                p = self.pts[self.which == k].astype(np.float32)
                c = col.Colony(id="", seed=seed, points=p, seed_ids=[seed_id] if seed_id else [],
                               views=["/p/1.jpg", "/p/2.jpg"], agreement=0.9)
                c.metrics = {"anchor": [cx, cy, DOME], "centroid": [cx, cy, DOME / 2],
                             "planar_area_m2": round(np.pi * r * r, 4), "n_points": len(p),
                             "truncated": False}
                c.flags = col.colony_flags(c)
                return c
        self.last_error = "not in any photo"
        return None


def test_in_place(tmp_path, real_modules):
    """Each row's colony at its point, written as it goes; a point on no colony is flagged; a second run
    grows nothing, regrow only the unreviewed ones."""
    path = _write_set(tmp_path / "corals.csv", [
        {"id": "c0001", "xyz": _p(0.03, 0.0), "label": "CS_A", "cam": ("/p/3.jpg", 10.5, 20.5)},
        {"id": "c0002", "xyz": _p(0.26, 0.0), "label": "CS_B"},
        {"id": "c0003", "xyz": [0.45, 0.45, 0.0], "label": "CS_A"}])
    path = str(path)
    assert lay.default_workflow(path) == "in_place" and not lay.has_layer(path)
    st = lay.start_layer(path, "in_place")
    assert st["workflow"] == "in_place" and st["move_to_anchor"] is False and lay.has_layer(path)
    seg = FakeSeg()
    done = []
    r = lay.segment_in_place(seg, path, progress=False, on_done=lambda i, c: done.append(i))
    assert r == {"grown": ["c0001", "c0002"], "no_colony": ["c0003"], "left": []} and len(done) == 3
    rows = lay.read_layer(path)
    assert list(rows) == ["c0001", "c0002", "c0003"]
    a = rows["c0001"]
    assert a["status"] == "auto" and a["flags"] == "" and a["seed_id"] == "c0001" and a["moved"] == ""
    assert float(a["annot_x"]) == pytest.approx(0.03) and a["annot_cam_filepath"] == "/p/3.jpg"
    assert float(a["annot_cam_x"]) == 10.5 and float(a["anchor_z"]) == pytest.approx(DOME)
    assert a["views"] == "1.jpg;2.jpg" and a["n_views"] == "2" and a["agreement"] == "0.900"
    assert rows["c0003"]["flags"] == "no_colony" and rows["c0003"]["note"] == "not in any photo"
    pts = lay.load_colony_points(path)
    assert sorted(pts) == ["c0001", "c0002"] and len(pts["c0002"]) == (seg.which == 1).sum()
    assert lay.segment_in_place(seg, path, progress=False)["left"] == ["c0001", "c0002", "c0003"]
    lay.set_status(path, ["c0001"], "accepted")
    seg.calls.clear()
    r = lay.segment_in_place(seg, path, regrow=True, progress=False)
    assert seg.calls == ["c0002", "c0003"] and r["left"] == ["c0001"]
    seg.calls.clear()
    lay.segment_in_place(seg, path, regrow=True, labels=["CS_B"], progress=False)
    assert seg.calls == ["c0002"]


def test_accept_moves_the_point_and_reject_puts_it_back(tmp_path, real_modules):
    path = str(_write_set(tmp_path / "corals.csv", [
        {"id": "c1", "xyz": _p(0.03, 0.0), "label": "CS_A", "cam": ("/p/3.jpg", 10.5, 20.5)}]))
    lay.start_layer(path, move_to_anchor=True)
    lay.segment_in_place(FakeSeg(), path, progress=False)
    out = lay.set_status(path, ["c1"], "accepted")
    assert out["c1"]["moved"] and np.allclose(out["c1"]["xyz"], [0, 0, DOME])
    r = _rows(path)["c1"]
    assert np.allclose([float(r[k]) for k in ("orig_x", "orig_y", "orig_z")], [0, 0, DOME])
    assert np.allclose([float(r[k]) for k in ("world_x", "world_y", "world_z")], [1, 2, 3 + 2 * DOME])
    assert r["cam_filepath"] == "" and r["label"] == "CS_A"
    lr = lay.read_layer(path)["c1"]
    assert lr["moved"] == "1" and float(lr["annot_x"]) == pytest.approx(0.03)
    # grown again (a correction): the point stays at the old anchor until accepted again
    c = FakeSeg().segment(_p(0.0, 0.0), "c1")
    c.id, c.metrics["anchor"] = "c1", [0.01, 0.0, DOME]
    lay.write_colonies(path, [c])
    lr = lay.read_layer(path)["c1"]
    assert lr["status"] == "edited" and lr["moved"] == "1" and float(lr["annot_x"]) == pytest.approx(0.03)
    assert float(_rows(path)["c1"]["orig_x"]) == 0.0
    lay.set_status(path, ["c1"], "accepted")
    assert float(_rows(path)["c1"]["orig_x"]) == pytest.approx(0.01)
    out = lay.set_status(path, ["c1"], "rejected")
    r = _rows(path)["c1"]
    assert not out["c1"]["moved"] and float(r["orig_x"]) == pytest.approx(0.03)
    assert r["cam_filepath"] == "/p/3.jpg" and float(r["cam_x"]) == 10.5
    assert float(r["world_x"]) == pytest.approx(1.06)
    # moving off (e.g. sequenced colonies: the sampling position stays)
    lay.start_layer(path, move_to_anchor=False)
    assert not lay.set_status(path, ["c1"], "accepted")["c1"]["moved"]
    assert float(_rows(path)["c1"]["orig_x"]) == pytest.approx(0.03)
    lay.set_status(path, ["c1"], "accepted", move=True)
    assert lay.restore_positions(path, ["c1"]) == ["c1"] and float(_rows(path)["c1"]["orig_x"]) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        lay.set_status(path, ["c1"], "maybe")


def test_two_rows_on_one_colony(tmp_path, real_modules):
    path = str(_write_set(tmp_path / "corals.csv", [
        {"id": "a", "xyz": _p(0.0, 0.0)}, {"id": "b", "xyz": _p(0.05, 0.02)}, {"id": "c", "xyz": _p(0.26, 0.0)}]))
    lay.start_layer(path)
    lay.segment_in_place(FakeSeg(), path, progress=False)

    def flags():
        return {i: r["flags"] for i, r in lay.read_layer(path).items()}

    assert flags() == {"a": "same_colony:b", "b": "same_colony:a", "c": ""}
    lay.set_status(path, ["b"], "rejected")
    assert flags() == {"a": "", "b": "", "c": ""}
    lay.set_status(path, ["b"], "accepted")
    assert flags() == {"a": "same_colony:b", "b": "same_colony:a", "c": ""}
    lay.set_fragment_of(path, {"a": "b"})
    lay.remove_colonies(path, ["b"], rows_too=True)
    assert flags() == {"a": "", "c": ""} and "b" not in _rows(path)
    assert lay.read_layer(path)["a"]["fragment_of"] == ""
    with pytest.raises(KeyError):
        lay.set_fragment_of(path, {"a": "zz"})
    with pytest.raises(ValueError):
        lay.set_fragment_of(path, {"a": "a"})


def test_colonies_added_as_rows(tmp_path, real_modules):
    """A colony found by a click: a new row at the click, with the set's next id (after removed ones)."""
    path = str(_write_set(tmp_path / "corals.csv", [{"id": "c0001", "xyz": _p(0.0, 0.0)},
                                                     {"id": "c0002", "xyz": [0.4, 0.4, 0.0]}]))
    lay.start_layer(path)
    c = FakeSeg().segment(_p(0.27, 0.01))
    assert lay.add_colony_rows(path, [c], at="seed", world_transform=np.eye(4)) == ["c0003"]
    r = _rows(path)["c0003"]
    assert np.allclose([float(r[k]) for k in ("orig_x", "orig_y")], [0.27, 0.01])
    assert float(r["world_x"]) == pytest.approx(1.54)  # (the sidecar's world transform)
    assert lay.read_layer(path)["c0003"]["status"] == "auto"
    from substrata import sidecars
    assert sidecars.read_annotation_sidecar(path)["last_highest_id"] == 3
    lay.remove_colonies(path, ["c0003"], rows_too=True)
    assert lay.add_colony_rows(path, [FakeSeg().segment(_p(0.27, 0.01))]) == ["c0004"]
    assert lay.add_colony_rows(path, [FakeSeg().segment(_p(0.0, 0.0))], at="anchor", prefix="p_colony") \
        == ["p_colony_1"]
    assert float(_rows(path)["p_colony_1"]["orig_z"]) == pytest.approx(DOME)
    with pytest.raises(KeyError):
        lay.add_colony_rows(path, [FakeSeg().segment(_p(0.0, 0.0))], ids=["c0001"])


def test_vote_and_the_sets_flags(tmp_path, real_modules):
    path = str(_write_set(tmp_path / "corals.csv", [{"id": "c1", "xyz": _p(0.0, 0.0), "label": "CS_A"},
                                                     {"id": "c2", "xyz": _p(0.26, 0.0), "label": "CS?"}]))
    lay.start_layer(path, classifier_classes=["CS_A", "ALGAE"])
    lay.segment_in_place(FakeSeg(), path, progress=False)
    algae = {"label": "ALGAE", "label_share": 1.0, "coral_share": 0.1, "votes": {"ALGAE": 40}, "n": 40}
    cells = lay.set_vote(path, "c1", algae)
    assert cells["vote_label"] == "ALGAE" and cells["votes"] == "ALGAE:40"
    assert lay.read_layer(path)["c1"]["flags"] == "not_coral;label_vs_vote"
    lay.set_vote(path, "c2", algae)  # (CS? is none of the classifier's classes: not compared)
    assert lay.read_layer(path)["c2"]["flags"] == "not_coral"
    # grown again without the classifier: the vote stays; the colony's own flags first
    c = FakeSeg().segment(_p(0.0, 0.0), "c1")
    c.id, c.agreement, c.metrics["truncated"] = "c1", 0.5, True
    c.flags = col.colony_flags(c)
    lay.write_colonies(path, [c])
    r = lay.read_layer(path)["c1"]
    assert r["vote_label"] == "ALGAE" and r["flags"] == "views_disagree;not_coral;truncated;label_vs_vote"
    lay.set_vote(path, "c1", {"label": "CS_A", "label_share": 1.0, "coral_share": 1.0,
                              "votes": {"CS_A": 40}, "n": 40})
    assert lay.read_layer(path)["c1"]["flags"] == "views_disagree;truncated"
    from substrata.annotations import delete_annotation_csv_row
    delete_annotation_csv_row(path, "c2")  # (removed elsewhere)
    lay.set_vote(path, "c1", None)
    assert lay.read_layer(path)["c2"]["flags"] == "not_coral;orphan"
    with pytest.raises(KeyError):
        lay.set_vote(path, "nope", None)
    table = lay.layer_table(path)
    assert [t["id"] for t in table] == ["c1", "c2"] and table[0]["label"] == "CS_A" and table[1]["x"] == ""
    out = lay.export_wide(path, str(tmp_path / "wide.csv"))
    assert list(_rows(out)) == ["c1", "c2"] and _rows(out)["c1"]["planar_area_m2"]


def _intercepts(tmp_path, rows):
    return str(_write_set(tmp_path / "ints.csv", rows, extra=("manual_id", "manual_id_conf"),
                          sidecar={"type": "intercepts"}))


def test_links_and_labels_from_points(tmp_path, real_modules):
    """Intercepts linked to the colonies they lie on (manual_id; links made before are kept), the colonies'
    labels from them (a label set by hand is kept), one colonies set per point set, links worked out again."""
    from substrata import sidecars

    corals = str(_write_set(tmp_path / "corals.csv", [{"id": "k1", "xyz": _p(0.0, 0.0)},
                                                       {"id": "k2", "xyz": _p(0.26, 0.0), "label": "CS_B"}]))
    lay.start_layer(corals)
    lay.segment_in_place(FakeSeg(), corals, progress=False)
    ints = _intercepts(tmp_path, [
        {"id": "i1", "xyz": _p(0.02, 0.0), "label": "CS_A"}, {"id": "i2", "xyz": _p(-0.03, 0.01), "label": "CS_A"},
        {"id": "i3", "xyz": _p(0.05, 0.05), "label": "CS_C"}, {"id": "i4", "xyz": [0.45, 0.45, 0.0], "label": "CS_A"},
        {"id": "i5", "xyz": _p(0.27, 0.0), "label": "CS_B"},
        {"id": "i6", "xyz": _p(0.0, 0.03), "label": "CS_A", "manual_id": "k9", "manual_id_conf": "reviewed"},
        {"id": "i7", "xyz": _p(0.01, -0.01)}])
    r = lay.link_points(corals, ints)
    assert r["linked"] == {"i1": "k1", "i2": "k1", "i3": "k1", "i5": "k2", "i7": "k1"}
    assert r["kept"] == ["i6"] and [u[0] for u in r["unlinked"]] == ["i4"]
    rows = _rows(ints)
    assert rows["i1"]["manual_id"] == "k1" and rows["i1"]["manual_id_conf"] == "colony"
    assert rows["i6"]["manual_id"] == "k9" and rows["i4"]["manual_id"] == ""
    assert float(rows["i1"]["orig_x"]) == pytest.approx(0.02) and rows["i1"]["label"] == "CS_A"
    assert os.path.abspath(sidecars.read_annotation_sidecar(ints)["matched_to"]) == os.path.abspath(corals)
    assert lay.layer_settings(corals)["linked"] == [os.path.abspath(ints)]
    assert os.listdir(tmp_path / "backup")
    assert lay.derive_labels(corals) == {"k1": "CS_A"}
    k = lay.read_layer(corals)
    assert k["k1"]["point_labels"] == "CS_A:2;CS_C:1" and k["k1"]["flags"] == "points_disagree"
    assert k["k1"]["derived_label"] == "CS_A" and _rows(corals)["k1"]["label"] == "CS_A"
    assert k["k2"]["point_labels"] == "CS_B:1" and k["k2"]["flags"] == "" and _rows(corals)["k2"]["label"] == "CS_B"
    from substrata.annotations import update_annotation_csv_rows
    update_annotation_csv_rows(corals, {"k1": {"label": "CS_Z"}})  # (by hand)
    assert lay.derive_labels(corals) == {} and _rows(corals)["k1"]["label"] == "CS_Z"
    # a second run links nothing new; another colonies set: refused
    assert lay.link_points(corals, ints)["linked"] == {}
    other = str(_write_set(tmp_path / "other.csv", []))
    lay.start_layer(other)
    with pytest.raises(ValueError, match="one colonies set per point set"):
        lay.link_points(other, ints)
    # the colony k2 gone: relinking clears i5's link
    lay.remove_colonies(corals, ["k2"])
    r = lay.link_points(corals, ints, relink=True)
    assert "i5" not in r["linked"] and "i5" in [u[0] for u in r["unlinked"]]
    assert _rows(ints)["i5"]["manual_id"] == "" and _rows(ints)["i6"]["manual_id"] == "k9"


def test_derived_from_intercepts(tmp_path, real_modules):
    ints = _intercepts(tmp_path, [
        {"id": "a", "xyz": _p(0.0, 0.0), "label": "CS_A"}, {"id": "b", "xyz": _p(0.05, 0.0), "label": "CS_A"},
        {"id": "c", "xyz": _p(0.26, 0.0), "label": "CS_B"}, {"id": "d", "xyz": [0.0, 0.0, -0.3], "label": "CS_A"},
        {"id": "e", "xyz": _p(0.25, 0.01), "label": "SAND"}])
    assert lay.default_workflow(ints) == "derived"
    target = str(tmp_path / "annos" / "p_colonies.csv")
    seg = FakeSeg()
    r = lay.derive_colonies(seg, target, ints, labels=["CS*"], prefix="p_colony", world_transform=W,
                            progress=False)
    assert r["grown"] == ["p_colony_1", "p_colony_2"] and seg.calls == ["a", "c", "d"]
    assert r["linked"] == 3 and [s["point_id"] for s in r["skipped"]] == ["d"]
    st = lay.layer_settings(target)
    assert st["workflow"] == "derived" and st["move_to_anchor"] is True and st["m_per_unit"] == 1.0
    assert [s["point_id"] for s in st["skipped"]] == ["d"]
    rows = _rows(target)
    assert list(rows) == ["p_colony_1", "p_colony_2"]
    assert np.allclose([float(rows["p_colony_1"][k]) for k in ("orig_x", "orig_y", "orig_z")], [0, 0, DOME])
    assert float(rows["p_colony_2"]["world_x"]) == pytest.approx(1.52)
    assert rows["p_colony_1"]["label"] == "CS_A" and rows["p_colony_2"]["label"] == "CS_B"
    links = {i: r["manual_id"] for i, r in _rows(ints).items()}
    assert links == {"a": "p_colony_1", "b": "p_colony_1", "c": "p_colony_2", "d": "", "e": ""}
    seg.calls.clear()
    r = lay.derive_colonies(seg, target, ints, labels=["CS*"], prefix="p_colony", progress=False)
    assert r["grown"] == [] and seg.calls == ["d"]


def test_derived_into_a_set_grown_in_place(tmp_path, real_modules):
    """Intercepts linked into targeted annotations grown in place: only points on none of their colonies
    grow one, added as a row with the set's next id."""
    corals = str(_write_set(tmp_path / "corals.csv", [{"id": "c0001", "xyz": _p(0.0, 0.0), "label": "CS_A"}]))
    lay.start_layer(corals)
    lay.segment_in_place(FakeSeg(), corals, progress=False)
    ints = _intercepts(tmp_path, [{"id": "a", "xyz": _p(0.02, 0.0), "label": "CS_A"},
                                  {"id": "b", "xyz": _p(0.27, 0.0), "label": "CS_B"}])
    seg = FakeSeg()
    r = lay.derive_colonies(seg, corals, ints, progress=False)
    assert seg.calls == ["b"] and r["grown"] == ["c0002"]
    assert {i: r["manual_id"] for i, r in _rows(ints).items()} == {"a": "c0001", "b": "c0002"}
    assert _rows(corals)["c0002"]["label"] == "CS_B" and _rows(corals)["c0001"]["label"] == "CS_A"
    assert lay.layer_settings(corals)["workflow"] == "in_place"


def test_in_place_with_the_segmenter(scene, tmp_path, real_modules):
    seg, pts, which = scene
    path = str(_write_set(tmp_path / "corals.csv", [{"id": "c1", "xyz": [0.0, 0.0, DOME]},
                                                     {"id": "c2", "xyz": [0.26, 0.0, DOME]}]))
    lay.start_layer(path)
    assert lay.segment_in_place(seg, path, progress=False)["grown"] == ["c1", "c2"]
    rows, back = lay.read_layer(path), lay.load_colony_points(path)
    assert rows["c1"]["flags"] == "" and float(rows["c1"]["planar_area_m2"]) > 0
    assert abs(len(back["c1"]) - (which == 0).sum()) < 0.1 * (which == 0).sum()


def test_start_layer_makes_a_new_set(tmp_path, real_modules):
    path = str(tmp_path / "new" / "sequenced.csv")
    with pytest.raises(FileNotFoundError):
        lay.start_layer(path)
    lay.start_layer(path, create=True, world_transform=W, move_to_anchor=False)
    assert list(csv.reader(open(path)))[0] == list(lay.NEW_SET_COLUMNS)
    assert lay.read_layer(path) == {} and lay.load_colony_points(path) == {}
    c = FakeSeg().segment(_p(0.0, 0.0))
    assert lay.add_colony_rows(path, [c], prefix="p_seq") == ["p_seq_1"]
    assert float(_rows(path)["p_seq_1"]["world_x"]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        lay.start_layer(path, "sideways")
    assert lay.is_layer_file(lay.table_path(path)) and not lay.is_layer_file(path)


def test_a_stopped_run_keeps_what_was_done(tmp_path, real_modules):
    path = str(_write_set(tmp_path / "corals.csv", [{"id": "a", "xyz": _p(0.0, 0.0)}, {"id": "b", "xyz": _p(0.26, 0.0)}]))
    lay.start_layer(path)
    seg = FakeSeg()
    real = seg.segment

    def once(*a, **kw):
        if seg.calls:
            raise lay.Stopped()
        return real(*a, **kw)
    seg.segment = once
    r = lay.segment_in_place(seg, path, progress=False)
    assert r["grown"] == ["a"] and r["no_colony"] == [] and list(lay.read_layer(path)) == ["a"]


class SpreadSeg(FakeSeg):
    """Off the disks: an outline over the whole scene, still at the largest box's edge (truncated)."""

    def segment(self, seed, seed_id="", seed_label="", **kw):
        if np.hypot(seed[0] - 0.45, seed[1] - 0.45) < 0.05:
            self.calls.append(seed_id)
            c = col.Colony(id="", seed=np.asarray(seed, float), points=self.pts.astype(np.float32),
                           seed_ids=[seed_id], views=["/p/1.jpg"], agreement=0.9)
            c.metrics = {"anchor": [0.0, 0.0, 0.0], "n_points": len(self.pts), "truncated": True}
            c.flags = col.colony_flags(c)
            return c
        return super().segment(seed, seed_id, seed_label, **kw)


def test_an_outline_over_its_neighbours(tmp_path, real_modules):
    """Grown out to the largest box over colonies already found: derived, it is added rejected (overgrown) and
    neither absorbs later points nor gets links, so the colonies under it are not flagged same_colony; in place,
    the row's colony is flagged overgrown only (to grow again)."""
    ints = _intercepts(tmp_path, [{"id": "a", "xyz": _p(0.0, 0.0), "label": "CS"},
                                  {"id": "c", "xyz": _p(0.26, 0.0), "label": "CS"},
                                  {"id": "g", "xyz": [0.45, 0.45, 0.0], "label": "CS"},
                                  {"id": "h", "xyz": [0.46, 0.44, 0.0], "label": "CS"}])
    target = str(tmp_path / "p_colonies.csv")
    seg = SpreadSeg()
    r = lay.derive_colonies(seg, target, ints, prefix="p_colony", progress=False)
    assert r["grown"] == ["p_colony_1", "p_colony_2", "p_colony_3", "p_colony_4"], r
    assert r["overgrown"] == ["p_colony_3", "p_colony_4"] and seg.calls == ["a", "c", "g", "h"]
    rows = lay.read_layer(target)
    assert rows["p_colony_3"]["status"] == "rejected" and rows["p_colony_3"]["flags"] == "truncated;overgrown"
    assert "covers 2 other colonies (p_colony_1, p_colony_2)" in rows["p_colony_3"]["note"]
    assert rows["p_colony_1"]["flags"] == rows["p_colony_2"]["flags"] == ""
    links = {i: x["manual_id"] for i, x in _rows(ints).items()}
    assert links == {"a": "p_colony_1", "c": "p_colony_2", "g": "", "h": ""}
    # in place: flagged, left to review
    path = str(_write_set(tmp_path / "corals.csv", [{"id": "a", "xyz": _p(0.0, 0.0)}, {"id": "b", "xyz": _p(0.26, 0.0)},
                                                     {"id": "z", "xyz": [0.45, 0.45, 0.0]}]))
    lay.start_layer(path)
    lay.segment_in_place(SpreadSeg(), path, progress=False)
    rows = lay.read_layer(path)
    assert rows["z"]["status"] == "auto" and "overgrown" in rows["z"]["flags"].split(";")
    assert "same_colony:a" in rows["z"]["flags"]
