"""The colony layer of an annotation set: one 3-D colony per row (``substrata colonies``).

Any point set can carry a colony layer. Each colony is keyed by its row's id and
grown with :class:`substrata.colonies.ColonySegmenter`. A set gets one in one of
two ways (its sidecar's ``colonies.workflow``):

- **in place** (targeted annotations: one point per colony, e.g. corals scored
  one by one, or sequenced colonies): each row's colony is grown at its point.
  Colonies found by hand are added as new rows. Accepting a colony can move its
  point to the colony's anchor (``move_to_anchor``). The point's own position
  (and the photo it was placed in) stays in the layer, so a moved point can be
  put back.
- **derived** (from a sampling set, e.g. intercepts or random image points): a
  new set whose rows are colonies, at their anchors, grown from the sampling
  points. The sampling points are never moved. They are linked to the colony
  they lie on as ``match-annotations`` links them (``manual_id``,
  ``manual_id_conf = "colony"``, the point set's sidecar ``matched_to``), and a
  colony's label is the majority of its linked points' labels.

Files next to the annotation CSV ``<stem>.csv``:

- ``<stem>.colonies.csv``: one row per colony (:data:`COLUMNS`). Coordinates are
  in the annotation CSV's own frame for ``x, y, z`` (the original frame).
- ``<stem>.colonies.npz``: each colony's points (original frame).
- the sidecar's ``colonies:`` section: the workflow, ``move_to_anchor``, the
  classifier and its classes, metres per unit, the linked point sets, the
  camera groups and the parameters.

Review flags are the colony's own (:func:`substrata.colonies.colony_flags`,
``no_colony``, and ``overgrown``: grown out to the largest box over colonies
already found) and the set's: ``same_colony:<id>`` (two rows on one colony: a
duplicate, a fission, or two touching colonies merged into one outline),
``label_vs_vote`` (the row's label is one of the classifier's classes and is
not its vote), ``points_disagree`` (linked points with other labels) and
``orphan`` (the row is no longer in the annotation CSV).
"""

from __future__ import annotations

# Standard Library
import csv
import fnmatch
import io
import os
from collections import Counter, OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Third-Party Libraries
import numpy as np

# Local Modules
from substrata import settings
from substrata.fileio import path_lock
from substrata.logging import logger

__all__ = [
    "COLUMNS",
    "REVIEW_COLUMNS",
    "STATUSES",
    "WORKFLOWS",
    "LINK_CONF",
    "table_path",
    "points_path",
    "has_layer",
    "layer_settings",
    "update_layer_settings",
    "default_workflow",
    "start_layer",
    "read_layer",
    "load_colony_points",
    "write_colonies",
    "mark_no_colony",
    "add_colony_rows",
    "remove_colonies",
    "set_vote",
    "set_status",
    "restore_positions",
    "set_fragment_of",
    "segment_in_place",
    "derive_colonies",
    "link_points",
    "derive_labels",
    "layer_table",
    "export_wide",
    "Stopped",
]

TABLE_SUFFIX = ".colonies.csv"
POINTS_SUFFIX = ".colonies.npz"
WORKFLOWS = ("in_place", "derived")
STATUSES = ("auto", "edited", "accepted", "rejected")
LINK_CONF = "colony"  # manual_id_conf of a point linked to the colony it lies on
# sidecar types of sampling sets: segmented as a derived set by default
SAMPLING_TYPES = ("intercepts", "image_points")

_XYZ = ("x", "y", "z")
COLUMNS = (
    "id", "status", "flags", "fragment_of", "note", "seed_id", "moved",
    "agreement", "n_views", "views",
    "vote_label", "vote_share", "vote_n", "coral_share", "votes",
    "planar_area_m2", "topdown_area_m2", "max_diameter_m", "height_m", "n_points",
    "truncated", "anchor_edge_m",
    *(f"anchor_{a}" for a in _XYZ), *(f"centroid_{a}" for a in _XYZ), "centroid_on_colony",
    *(f"annot_{a}" for a in _XYZ), "annot_cam_filepath", "annot_cam_x", "annot_cam_y",
    "point_labels", "derived_label",
)
# the cells a review (or the row's history) sets: kept when a colony is grown again
REVIEW_COLUMNS = ("status", "fragment_of", "moved", *(f"annot_{a}" for a in _XYZ),
                  "annot_cam_filepath", "annot_cam_x", "annot_cam_y", "point_labels", "derived_label")
_VOTE_COLUMNS = ("vote_label", "vote_share", "vote_n", "coral_share", "votes")
_SIZE_COLUMNS = ("planar_area_m2", "topdown_area_m2", "max_diameter_m", "height_m", "n_points",
                 "truncated", "anchor_edge_m", "centroid_on_colony")
# cells of a moved point that no longer apply (as a point moved by hand: substrata-explore)
_CLEARED_ON_MOVE = ("cam_filepath", "cam_x", "cam_y", "depth", "pred_label", "pred_conf", "pred_n",
                    "pred_model", "pred_agree", "pred_top")


class Stopped(Exception):
    """Raised by a segmenter to end a run (:func:`segment_in_place`,
    :func:`derive_colonies`) at once; what was done is kept."""


# ----------------------------------------------------------------------------- paths, settings
def table_path(csv_path: str) -> str:
    """The colony table of an annotation CSV: ``<stem>.colonies.csv``."""
    return os.path.splitext(csv_path)[0] + TABLE_SUFFIX


def points_path(csv_path: str) -> str:
    """The colony points of an annotation CSV: ``<stem>.colonies.npz``."""
    return os.path.splitext(csv_path)[0] + POINTS_SUFFIX


def has_layer(csv_path: str) -> bool:
    """Whether the annotation set has a colony layer."""
    return os.path.isfile(table_path(csv_path))


def is_layer_file(path: str) -> bool:
    """Whether ``path`` is a colony layer's own file (not an annotation set)."""
    return str(path).endswith((TABLE_SUFFIX, POINTS_SUFFIX))


def layer_settings(csv_path: str) -> Dict[str, Any]:
    """The sidecar's ``colonies`` section, with paths absolute (``classifier``,
    ``linked``)."""
    from substrata import sidecars

    sc = dict(sidecars.read_annotation_sidecar(csv_path).get("colonies") or {})
    folder = os.path.dirname(os.path.abspath(csv_path))
    if sc.get("classifier"):
        sc["classifier"] = os.path.normpath(os.path.join(folder, sc["classifier"]))
    sc["linked"] = [os.path.normpath(os.path.join(folder, p)) for p in sc.get("linked") or []]
    return sc


def update_layer_settings(csv_path: str, **values: Any) -> Dict[str, Any]:
    """Merge ``values`` into the sidecar's ``colonies`` section (None removes a
    key; paths stored relative to the CSV's folder)."""
    from substrata import sidecars

    folder = os.path.dirname(os.path.abspath(csv_path))

    def rel(p):
        try:
            return os.path.relpath(os.path.abspath(p), folder)
        except ValueError:  # (another drive on Windows)
            return os.path.abspath(p)

    with path_lock(csv_path):
        sc = dict(sidecars.read_annotation_sidecar(csv_path).get("colonies") or {})
        for k, v in values.items():
            if v is None:
                sc.pop(k, None)
            elif k == "classifier":
                sc[k] = rel(v)
            elif k == "linked":
                sc[k] = list(dict.fromkeys(rel(p) for p in v))
            else:
                sc[k] = v
        sidecars.write_annotation_sidecar(csv_path, {"colonies": sc})
    return layer_settings(csv_path)


def default_workflow(csv_path: str) -> str:
    """``derived`` for a sampling set (sidecar type intercepts or image_points),
    else ``in_place``; a set with a layer: its own."""
    from substrata import sidecars

    sc = sidecars.read_annotation_sidecar(csv_path) if os.path.isfile(csv_path) else {}
    own = (sc.get("colonies") or {}).get("workflow")
    if own in WORKFLOWS:
        return own
    return "derived" if sc.get("type") in SAMPLING_TYPES else "in_place"


# the header of a new (empty) annotation set
NEW_SET_COLUMNS = ("id", "orig_x", "orig_y", "orig_z", "label", "label_conf",
                   "world_x", "world_y", "world_z")


def start_layer(csv_path: str, workflow: str = "in_place", move_to_anchor: Optional[bool] = None,
                create: bool = False, world_transform: Any = None, **values: Any) -> Dict[str, Any]:
    """Give an annotation set a colony layer (empty), or update its settings.

    Args:
        csv_path: The annotation CSV.
        workflow: ``in_place`` or ``derived``.
        move_to_anchor: Accepting a colony moves its point to the anchor (default:
            off in place, on for a derived set, whose rows are made at the anchors).
        create: Write a new, empty annotation CSV if there is none.
        world_transform: The plot's: written into a new set's sidecar.
        **values: Other settings (``classifier``, ``classifier_classes``,
            ``m_per_unit``, ``camera_groups``, ``params``, ...).

    Returns:
        The settings (:func:`layer_settings`).
    """
    from substrata import sidecars
    from substrata.annotations import write_csv_rows

    if workflow not in WORKFLOWS:
        raise ValueError(f"workflow {workflow!r}: one of {', '.join(WORKFLOWS)}")
    with path_lock(csv_path):
        if not os.path.isfile(csv_path):
            if not create:
                raise FileNotFoundError(csv_path)
            os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
            write_csv_rows(csv_path, [list(NEW_SET_COLUMNS)])
            if world_transform is not None:
                sidecars.write_annotation_sidecar(csv_path, {"world_transform": world_transform})
        old = layer_settings(csv_path) if has_layer(csv_path) else {}
        if move_to_anchor is None:
            move_to_anchor = old.get("move_to_anchor", workflow == "derived")
        if not has_layer(csv_path):
            _write_table(csv_path, OrderedDict())
            _write_points(csv_path, {})
        return update_layer_settings(csv_path, workflow=workflow, move_to_anchor=bool(move_to_anchor),
                                     **values)


# ----------------------------------------------------------------------------- files
def read_layer(csv_path: str) -> "OrderedDict[str, Dict[str, str]]":
    """The colony table: ``{id: {column: cell}}`` in file order (every
    :data:`COLUMNS` present; other columns kept). Empty without a layer."""
    path = table_path(csv_path)
    out: "OrderedDict[str, Dict[str, str]]" = OrderedDict()
    if not os.path.isfile(path):
        return out
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not (r.get("id") or "").strip():
                continue
            row = {c: "" for c in COLUMNS}
            row.update({k: ("" if v is None else v) for k, v in r.items() if k is not None})
            out[row["id"].strip()] = row
    return out


def _write_table(csv_path: str, rows: "OrderedDict[str, Dict[str, str]]") -> None:
    from substrata.fileio import atomic_write

    head = list(COLUMNS) + [k for k in dict.fromkeys(k for r in rows.values() for k in r)
                            if k not in COLUMNS]
    with atomic_write(table_path(csv_path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows.values():
            w.writerow(["" if r.get(c) is None else r.get(c) for c in head])


def load_colony_points(csv_path: str) -> Dict[str, np.ndarray]:
    """The colony points: ``{id: (N, 3)}`` (original frame). Empty without a layer."""
    path = points_path(csv_path)
    if not os.path.isfile(path):
        return {}
    with np.load(path) as z:
        ids, counts, pts = z["ids"], z["counts"], z["points"]
    ends = np.cumsum(counts)
    return {str(i): pts[e - n:e] for i, n, e in zip(ids, counts, ends)}


def _write_points(csv_path: str, points: Dict[str, np.ndarray]) -> None:
    from substrata.fileio import atomic_write_bytes

    points = {k: v for k, v in points.items() if v is not None and len(v)}
    ids = np.array(list(points), dtype=str)
    counts = np.array([len(v) for v in points.values()], dtype=np.int64)
    pts = (np.concatenate(list(points.values())).astype(np.float32).reshape(-1, 3)
           if points else np.zeros((0, 3), np.float32))
    buf = io.BytesIO()
    np.savez_compressed(buf, ids=ids, counts=counts, points=pts)
    atomic_write_bytes(points_path(csv_path), buf.getvalue())


def _annotations(csv_path: str):
    from substrata.annotations import Annotations

    return Annotations(csv_path, orig_coords_only=True)


def _cell(ann: Any, name: str) -> str:
    """A cell of a loaded annotation that substrata does not model."""
    v = ann.meta_data.get(name)
    if v is None:
        v = (getattr(ann, "other_cols", None) or {}).get(name, "")
    return "" if v is None else str(v).strip()


def _f(v: Any) -> str:
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else repr(float(v))


def _xyz(r: Dict[str, str], prefix: str) -> Optional[np.ndarray]:
    try:
        return np.array([float(r[f"{prefix}_{a}"]) for a in _XYZ])
    except (KeyError, ValueError):
        return None


def _flags(r: Dict[str, str]) -> List[str]:
    return [f for f in (r.get("flags") or "").split(";") if f]


def _votes_text(votes: Dict[str, int]) -> str:
    return ";".join(f"{k}:{v}" for k, v in votes.items())


# ----------------------------------------------------------------------------- frames, positions
def _csv_frame(csv_path: str, world_transform: Any = None) -> Optional[np.ndarray]:
    """Original frame -> the frame of the CSV's ``world_*`` columns: the sidecar's
    grid transform (slope intercepts) after its world transform, else its world
    transform, else ``world_transform`` (the plot's)."""
    from substrata import sidecars

    sc = sidecars.read_annotation_sidecar(csv_path)
    W = sc.get("world_transform")
    W = np.asarray(W if W is not None else world_transform, float).reshape(4, 4) \
        if (W is not None or world_transform is not None) else None
    G = (sc.get("intercepts") or {}).get("grid_transform")
    if G is not None and W is not None:
        return np.asarray(G, float).reshape(4, 4) @ W
    return W


def _position_cells(low: Sequence[str], orig: Sequence[float], frame: Optional[np.ndarray]) -> Dict[str, str]:
    """The coordinate cells of a point at ``orig`` (original frame), in the
    CSV's own columns (``orig_x`` or ``x``; ``world_*`` if it has them)."""
    from substrata.geom import transform_coords

    names = [f"orig_{a}" if f"orig_{a}" in low else a for a in _XYZ]
    cells = {n: repr(float(v)) for n, v in zip(names, orig)}
    if "world_x" in low:
        w = transform_coords(np.asarray(orig, float), frame) if frame is not None else [None] * 3
        cells.update({f"world_{a}": _f(v) for a, v in zip(_XYZ, np.ravel(w))})
    return cells


# ----------------------------------------------------------------------------- writing colonies
def _colony_cells(c: Any) -> Dict[str, str]:
    """A grown colony's computed cells."""
    m, cl = c.metrics, c.classification or {}
    cen = m.get("centroid") or [None] * 3
    out = {
        "id": c.id, "flags": ";".join(c.flags), "note": getattr(c, "note", "") or "",
        "seed_id": c.seed_ids[0] if c.seed_ids else "",
        "agreement": f"{c.agreement:.3f}" if np.isfinite(c.agreement) else "",
        "n_views": str(len(c.views)), "views": ";".join(os.path.basename(v) for v in c.views),
        **{k: ("" if m.get(k) is None else str(m.get(k))) for k in _SIZE_COLUMNS},
        **{f"anchor_{a}": _f(v) for a, v in zip(_XYZ, c.anchor)},
        **{f"centroid_{a}": _f(v) for a, v in zip(_XYZ, cen)},
    }
    out.update(_vote_cells(cl) if cl else {k: "" for k in _VOTE_COLUMNS})
    return out


def _vote_cells(cl: Optional[Dict[str, Any]]) -> Dict[str, str]:
    cl = cl or {}
    cells = {"vote_label": cl.get("label", ""), "vote_share": cl.get("label_share", ""),
             "vote_n": cl.get("n", ""), "coral_share": cl.get("coral_share", ""),
             "votes": _votes_text(cl.get("votes") or {})}
    return {k: "" if v is None else str(v) for k, v in cells.items()}


def _annot_cells(a: Any) -> Dict[str, str]:
    """A row's own position and photo (kept so a moved point can be put back)."""
    return {**{f"annot_{k}": _f(v) for k, v in zip(_XYZ, a.orig_coords)},
            "annot_cam_filepath": a.cam_filepath or "",
            "annot_cam_x": _f(a.cam_x), "annot_cam_y": _f(a.cam_y)}


def write_colonies(csv_path: str, colonies: Sequence[Any], status: str = "edited") -> List[str]:
    """Write grown colonies into the layer, one per row of the annotation CSV
    (a colony's ``id`` is its row's).

    A new colony gets its own ``status`` (``auto`` as grown) and its row's
    position and photo (``annot_*``). A colony grown again keeps the review's
    cells (:data:`REVIEW_COLUMNS`; a moved point stays where it is) and gets
    ``status``; grown without the classifier, its vote stays. The set's flags are
    worked out again.

    Raises:
        KeyError: A colony's id is not a row of the annotation CSV.
    """
    with path_lock(csv_path):
        anns = _annotations(csv_path)
        rows, pts = read_layer(csv_path), load_colony_points(csv_path)
        for c in colonies:
            a = anns.data.get(c.id)
            if a is None:
                raise KeyError(c.id)
            new = _colony_cells(c)
            old = rows.get(c.id)
            if old is None:
                new.update({k: "" for k in REVIEW_COLUMNS}, status=c.status or "auto",
                           fragment_of=c.fragment_of or "", **_annot_cells(a))
            else:
                new = {**old, **new, **{k: old.get(k, "") for k in REVIEW_COLUMNS}, "status": status}
                if c.classification is None:
                    new.update({k: old.get(k, "") for k in _VOTE_COLUMNS})
                    new["flags"] = ";".join(_with_vote_flags(c.flags, old))
            rows[c.id] = new
            pts[c.id] = np.asarray(c.points, np.float32)
        _refresh(csv_path, rows, pts, anns, changed=[c.id for c in colonies])
        _write_table(csv_path, rows)
        _write_points(csv_path, pts)
    return [c.id for c in colonies]


def _with_vote_flags(flags: List[str], vote_row: Dict[str, str]) -> List[str]:
    """``flags`` with the vote flags of a row's vote cells instead of their own."""
    from substrata.colonies import _vote_flags

    def num(k):
        try:
            return float(vote_row.get(k, ""))
        except ValueError:
            return None

    cl = {"coral_share": num("coral_share"), "label_share": num("vote_share")}
    vf = _vote_flags(cl) if vote_row.get("vote_label") else []
    rest = [f for f in flags if f not in ("not_coral", "mixed_label")]
    return [f for f in rest if f == "views_disagree"] + vf + [f for f in rest if f != "views_disagree"]


def mark_no_colony(csv_path: str, ids: Iterable[str], reason: str = "") -> None:
    """Rows whose point grew no colony: flagged ``no_colony`` (``note``: why), for review."""
    with path_lock(csv_path):
        anns = _annotations(csv_path)
        rows, pts = read_layer(csv_path), load_colony_points(csv_path)
        ids = list(ids)
        for i in ids:
            a = anns.data[i]
            old = rows.get(i)
            if old is not None and old["status"] in ("accepted", "edited"):
                continue  # (a reviewed colony is not replaced by a failed regrow)
            r = {c: "" for c in COLUMNS}
            r.update(_annot_cells(a), id=i, status="auto", flags="no_colony", note=reason or "no colony")
            if old is not None:
                r.update({k: old.get(k, "") for k in ("fragment_of", "point_labels", "derived_label")})
            rows[i] = r
            pts.pop(i, None)
        _refresh(csv_path, rows, pts, anns, changed=ids)
        _write_table(csv_path, rows)
        _write_points(csv_path, pts)


def add_colony_rows(csv_path: str, colonies: Sequence[Any], at: str = "seed",
                    ids: Optional[Sequence[str]] = None, prefix: Optional[str] = None,
                    world_transform: Any = None, label: str = "") -> List[str]:
    """Add colonies found without a row (a click, or a derived set's new
    colonies) as new rows of the annotation set, then into the layer.

    Args:
        csv_path: The annotation CSV (with a layer).
        colonies: The colonies (their ``id`` is set here).
        at: The new row's position: ``seed`` (the click) or ``anchor``.
        ids: Their ids; default: ``<prefix>_<n>`` after the largest with a
            ``prefix``, else the set's next id (as a point added by hand:
            :meth:`~substrata.annotations.Annotations.get_new_id`, after the
            sidecar's ``last_highest_id``, which is kept up to date).
        world_transform: The plot's (``world_*`` cells, when the sidecar has none).
        label: The new rows' label.

    Returns:
        The ids.
    """
    import re

    from substrata import sidecars
    from substrata.annotations import annotation_csv_columns, append_annotation_csv_row
    from substrata.colonies import next_colony_id

    if at not in ("seed", "anchor"):
        raise ValueError(f"at={at!r}")
    with path_lock(csv_path):
        anns = _annotations(csv_path)
        have = list(anns.data)
        low = annotation_csv_columns(csv_path)
        frame = _csv_frame(csv_path, world_transform)
        highest = sidecars.read_annotation_sidecar(csv_path).get("last_highest_id")
        out = []
        for k, c in enumerate(colonies):
            if ids:
                cid = ids[k]
            elif prefix:
                cid = next_colony_id(have, prefix)
            else:
                cid = anns.get_new_id(last_highest_id=None if highest is None else int(highest))
                highest = int(re.search(r"(\d+)$", cid).group(1))
                sidecars.write_annotation_sidecar(csv_path, {"last_highest_id": highest})
            if cid in have:
                raise KeyError(f"{cid} exists")
            have.append(cid)
            anns.data[cid] = None  # (taken: get_new_id counts it)
            c.id = cid
            pos = np.asarray(c.seed if at == "seed" else c.anchor, float)
            append_annotation_csv_row(csv_path, {"id": cid, "label": label,
                                                 **_position_cells(low, pos, frame)})
            out.append(cid)
        write_colonies(csv_path, colonies, status="auto")
    return out


def remove_colonies(csv_path: str, ids: Iterable[str], rows_too: bool = False) -> None:
    """Remove colonies from the layer (``rows_too``: and their rows from the
    annotation CSV); references to them (``same_colony``, ``fragment_of``) go too."""
    from substrata.annotations import delete_annotation_csv_row

    ids = set(ids)
    with path_lock(csv_path):
        rows, pts = read_layer(csv_path), load_colony_points(csv_path)
        for i in ids:
            rows.pop(i, None)
            pts.pop(i, None)
            if rows_too:
                try:
                    delete_annotation_csv_row(csv_path, i)
                except KeyError:
                    pass
        for r in rows.values():
            r["flags"] = ";".join(f for f in _flags(r)
                                  if not (f.startswith("same_colony:") and f.split(":", 1)[1] in ids))
            if r.get("fragment_of") in ids:
                r["fragment_of"] = ""
        _refresh(csv_path, rows, pts, _annotations(csv_path), changed=[])
        _write_table(csv_path, rows)
        _write_points(csv_path, pts)


# ----------------------------------------------------------------------------- set flags
def _refresh(csv_path, rows, pts, anns, changed: Sequence[str]) -> None:
    """The set's flags: ``same_colony`` for the ``changed`` colonies (``pts``
    None: left as they are), and ``label_vs_vote`` / ``orphan`` for every row."""
    st = layer_settings(csv_path)
    if pts is not None:
        _same_colony(rows, pts, set(changed))
    classes = set(st.get("classifier_classes") or ())
    for i, r in rows.items():
        fl = [f for f in _flags(r) if f not in ("label_vs_vote", "orphan")]
        a = anns.data.get(i)
        if a is None:
            fl.append("orphan")
        elif classes and a.label and a.label in classes and r.get("vote_label") \
                and r["vote_label"] != a.label:
            fl.append("label_vs_vote")
        r["flags"] = ";".join(fl)


def _spacing(p: np.ndarray) -> float:
    """The points' typical spacing (median nearest-neighbour distance of a sample)."""
    from scipy.spatial import cKDTree

    if len(p) < 2:
        return 0.0
    s = p[np.linspace(0, len(p) - 1, min(len(p), 200)).astype(int)]
    d = cKDTree(p).query(s, k=2)[0][:, 1]
    return float(np.median(d))


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """The share of the smaller colony's points on the other (within its spacing)."""
    from scipy.spatial import cKDTree

    small, big = (a, b) if len(a) <= len(b) else (b, a)
    tol = max(_spacing(big), 1e-9)
    d = cKDTree(big).query(small, distance_upper_bound=tol * 1.01)[0]
    return float(np.isfinite(d).mean())


def _same_colony(rows, pts, changed: set) -> None:
    """``same_colony:<other>`` on both rows of every pair of colonies (not
    rejected) that are mostly the same points, for pairs with a changed one."""
    active = {i for i, r in rows.items()
              if r.get("status") != "rejected" and i in pts and len(pts[i])}
    for i, r in rows.items():
        fl = _flags(r)
        if i in changed or i not in active:
            fl = [f for f in fl if not f.startswith("same_colony:")]
        else:
            fl = [f for f in fl if not (f.startswith("same_colony:")
                                        and (f.split(":", 1)[1] in changed
                                             or f.split(":", 1)[1] not in active))]
        r["flags"] = ";".join(fl)
    box = {i: (pts[i].min(0), pts[i].max(0)) for i in active}
    for i in sorted(changed & active):
        for j in active - {i}:
            (lo1, hi1), (lo2, hi2) = box[i], box[j]
            if (lo1 > hi2).any() or (lo2 > hi1).any():
                continue
            if _overlap(pts[i], pts[j]) > 0.5:
                for x, y in ((i, j), (j, i)):
                    fl = _flags(rows[x])
                    if f"same_colony:{y}" not in fl:
                        rows[x]["flags"] = ";".join(fl + [f"same_colony:{y}"])


# ----------------------------------------------------------------------------- review
def set_vote(csv_path: str, colony_id: str, classification: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Write a colony's classifier vote (:meth:`ColonySegmenter.vote`, e.g. made
    after the colony was written) and its flags. None: the vote cleared.

    Returns:
        The cells written.

    Raises:
        KeyError: No colony ``colony_id``.
    """
    with path_lock(csv_path):
        rows = read_layer(csv_path)
        r = rows[colony_id]
        r.update(_vote_cells(classification))
        r["flags"] = ";".join(_with_vote_flags(_flags(r), r))
        _refresh(csv_path, rows, None, _annotations(csv_path), changed=[])
        _write_table(csv_path, rows)
        return {k: r[k] for k in (*_VOTE_COLUMNS, "flags")}


def set_status(csv_path: str, ids: Iterable[str], status: str, move: Optional[bool] = None,
               world_transform: Any = None) -> Dict[str, Dict[str, Any]]:
    """Set colonies' ``status``. Accepting one moves its point to the anchor when
    the set says so (``move_to_anchor``; ``move`` overrides); rejecting a moved
    one puts its point back.

    Returns:
        ``{id: {"status", "moved", "xyz"}}`` (``xyz``: the row's position now,
        original frame).
    """
    if status not in STATUSES:
        raise ValueError(f"status {status!r}: one of {', '.join(STATUSES)}")
    from substrata.annotations import annotation_csv_columns, update_annotation_csv_rows

    with path_lock(csv_path):
        if move is None:
            move = bool(layer_settings(csv_path).get("move_to_anchor"))
        rows = read_layer(csv_path)
        anns = _annotations(csv_path)
        low = annotation_csv_columns(csv_path)
        frame = _csv_frame(csv_path, world_transform)
        updates, out, flip = {}, {}, []
        for i in ids:
            r = rows[i]
            if "rejected" in (r["status"], status) and r["status"] != status:
                flip.append(i)  # (a rejected colony is no one's same_colony)
            r["status"] = status
            pos = anns.data[i].orig_coords if i in anns.data else None
            anchor = _xyz(r, "anchor")
            if status == "accepted" and move and anchor is not None and i in anns.data:
                if pos is None or np.abs(np.asarray(pos, float) - anchor).max() > 0:
                    updates[i] = {**_position_cells(low, anchor, frame),
                                  **{c: None for c in _CLEARED_ON_MOVE if c in low}}
                r["moved"] = "1"
                pos = anchor
            elif status == "rejected" and r.get("moved") == "1" and i in anns.data:
                updates[i] = _restore_cells(r, low, frame)
                r["moved"] = ""
                pos = _xyz(r, "annot")
            out[i] = {"status": status, "moved": r.get("moved") == "1",
                      "xyz": None if pos is None else [float(v) for v in pos]}
        if updates:
            update_annotation_csv_rows(csv_path, updates)
            anns = _annotations(csv_path)
        _refresh(csv_path, rows, load_colony_points(csv_path) if flip else None, anns, changed=flip)
        _write_table(csv_path, rows)
    return out


def _restore_cells(r: Dict[str, str], low: Sequence[str], frame) -> Dict[str, Any]:
    cells: Dict[str, Any] = _position_cells(low, _xyz(r, "annot"), frame)
    for c in ("cam_filepath", "cam_x", "cam_y"):
        if c in low:
            cells[c] = r.get(f"annot_{c}") or None
    return cells


def restore_positions(csv_path: str, ids: Iterable[str], world_transform: Any = None) -> List[str]:
    """Put moved points back where they were (and their photo); returns the ids moved."""
    from substrata.annotations import annotation_csv_columns, update_annotation_csv_rows

    with path_lock(csv_path):
        rows = read_layer(csv_path)
        low = annotation_csv_columns(csv_path)
        frame = _csv_frame(csv_path, world_transform)
        updates = {}
        for i in ids:
            r = rows[i]
            if r.get("moved") == "1" and _xyz(r, "annot") is not None:
                updates[i] = _restore_cells(r, low, frame)
                r["moved"] = ""
        if updates:
            update_annotation_csv_rows(csv_path, updates)
            _write_table(csv_path, rows)
    return list(updates)


def set_fragment_of(csv_path: str, values: Dict[str, str]) -> None:
    """``{id: parent id or ""}``: colonies that are fragments of another one.

    Raises:
        KeyError: An id (or a parent) that is not a colony.
        ValueError: A colony made a fragment of itself.
    """
    with path_lock(csv_path):
        rows = read_layer(csv_path)
        for i, parent in values.items():
            parent = (parent or "").strip()
            if i not in rows or (parent and parent not in rows):
                raise KeyError(i if i not in rows else parent)
            if parent == i:
                raise ValueError(f"{i} cannot be a fragment of itself")
            rows[i]["fragment_of"] = parent
        _write_table(csv_path, rows)


# ----------------------------------------------------------------------------- growing
def _boxes(pts: Dict[str, np.ndarray]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    return {k: (p.min(0), p.max(0)) for k, p in pts.items() if len(p)}


def _overgrown(c: Any, pts: Dict[str, np.ndarray], boxes, near: float) -> List[str]:
    """The colonies (of ``pts``) a colony grown out to the largest box (still
    ``truncated``) mostly covers: an outline that spread over its neighbours and
    the reef. Empty for any other colony."""
    from scipy.spatial import cKDTree

    if not c.metrics.get("truncated") or not len(c.points):
        return []
    lo, hi = c.points.min(0) - near, c.points.max(0) + near
    tree, out = None, []
    for k, (a, b) in boxes.items():
        if (a > hi).any() or (b < lo).any():
            continue
        tree = tree or cKDTree(c.points)
        if np.isfinite(tree.query(pts[k], distance_upper_bound=near)[0]).mean() > 0.5:
            out.append(k)
    return out


def _mark_overgrown(c: Any, covered: List[str], reject: bool) -> None:
    c.flags = [f for f in c.flags if f != "overgrown"] + ["overgrown"]
    c.note = (f"reaches the edge of the largest box and covers {len(covered)} other colonies "
              f"({', '.join(covered[:5])}{', ...' if len(covered) > 5 else ''})")
    if reject:
        c.status = "rejected"


def segment_in_place(segmenter: Any, csv_path: str, ids: Optional[Iterable[str]] = None,
                     labels: Optional[Sequence[str]] = None, regrow: bool = False,
                     progress: bool = True, stop: Optional[Callable[[], bool]] = None,
                     on_done: Optional[Callable[[str, Any], None]] = None) -> Dict[str, List[str]]:
    """Grow the colony of each row at its point, writing each as it is done (so
    a stopped run goes on where it stopped).

    Rows with a colony are left alone (``regrow``: unreviewed ones, status
    ``auto``, are grown again); reviewed ones (accepted, edited, rejected) never
    are. A row whose point grows no colony is flagged ``no_colony``; one whose
    colony reaches the edge of the largest box and mostly covers other rows'
    colonies is flagged ``overgrown`` (to grow again with clicks).

    Args:
        segmenter: A :class:`~substrata.colonies.ColonySegmenter`.
        csv_path: The annotation CSV (with a layer: :func:`start_layer`).
        ids: Only these rows.
        labels: Only rows whose label matches one of these patterns (fnmatch).
        regrow: Grow unreviewed colonies again.
        progress: A progress bar.
        stop: Called between colonies; True stops (as the segmenter raising
            :class:`Stopped`).
        on_done: Called with ``(id, colony or None)`` after each.

    Returns:
        ``{"grown": ids, "no_colony": ids, "left": ids}`` (left: had one already).
    """
    from tqdm import tqdm

    anns = _annotations(csv_path)
    rows = read_layer(csv_path)
    pts = {k: p for k, p in load_colony_points(csv_path).items() if rows.get(k, {}).get("status") != "rejected"}
    boxes = _boxes(pts)
    near = settings.COLONY_ABSORB_M / float(getattr(segmenter, "m_per_unit", 1.0) or 1.0)
    want = None if ids is None else set(ids)
    todo, left = [], []
    for a in anns:
        if want is not None and a.id not in want:
            continue
        if labels and not any(fnmatch.fnmatch(a.label or "", q) for q in labels):
            continue
        r = rows.get(a.id)
        if r is not None and (r["status"] != "auto" or not regrow):
            left.append(a.id)
            continue
        todo.append(a)
    grown, none = [], []
    for a in (tqdm(todo, desc="Colonies") if progress else todo):
        if stop is not None and stop():
            break
        seed = np.asarray(_xyz(rows[a.id], "annot") if a.id in rows and rows[a.id].get("moved") == "1"
                          else a.orig_coords, float)
        try:
            c = segmenter.segment(seed, a.id, a.label or "")
        except Stopped:
            break
        except Exception as e:  # noqa: BLE001 - one row failing does not stop the rest
            logger.warning("Colony of %s failed: %s", a.id, e)
            mark_no_colony(csv_path, [a.id], f"error: {e}")
            none.append(a.id)
            c = None
        else:
            if c is None:
                mark_no_colony(csv_path, [a.id], segmenter.last_error or "no colony")
                none.append(a.id)
            else:
                c.id = a.id
                others = {k: v for k, v in pts.items() if k != a.id}
                covered = _overgrown(c, others, {k: v for k, v in boxes.items() if k != a.id}, near)
                if covered:  # (flagged, not rejected: the row is someone's colony, to grow again with clicks)
                    _mark_overgrown(c, covered, reject=False)
                write_colonies(csv_path, [c], status="auto")
                pts[a.id] = np.asarray(c.points, np.float32)
                boxes.update(_boxes({a.id: pts[a.id]}))
                grown.append(a.id)
        if on_done is not None:
            on_done(a.id, c)
    return {"grown": grown, "no_colony": none, "left": left}


def _trees(pts: Dict[str, np.ndarray], rows) -> Dict[str, Any]:
    from scipy.spatial import cKDTree

    return {i: cKDTree(p) for i, p in pts.items()
            if len(p) and rows.get(i, {}).get("status") != "rejected"}


def derive_colonies(segmenter: Any, colonies_csv: str, point_csv: str,
                    labels: Optional[Sequence[str]] = None, use_predictions: bool = False,
                    progress: bool = True, stop: Optional[Callable[[], bool]] = None,
                    prefix: Optional[str] = None, world_transform: Any = None,
                    absorb_m: float = settings.COLONY_ABSORB_M, limit: Optional[int] = None,
                    on_done: Optional[Callable[[str, Any], None]] = None,
                    backup: bool = True) -> Dict[str, Any]:
    """Colonies of a derived set from a sampling set's points (e.g. intercepts).

    Points already on a colony of the set are linked to it (:func:`link_points`).
    Each other point (in file order) grows a colony unless it is within
    ``absorb_m`` of one, or its colony mostly overlaps one (then it is linked to
    that one). New colonies are added as rows at their anchors, and every point
    on a colony is linked to it. Labels follow (:func:`derive_labels`). Can be run
    again: only what is new is added; colonies are never grown again.

    Args:
        segmenter: A :class:`~substrata.colonies.ColonySegmenter`.
        colonies_csv: The derived set (made, with its layer, if missing).
        point_csv: The sampling set.
        labels: Points whose label matches one of these patterns (default: every
            labelled point).
        use_predictions: Points without a label use their ``pred_label``.
        progress, stop, on_done: As :func:`segment_in_place` (a segmenter
            raising :class:`Stopped` ends the run too).
        prefix: New colony ids ``<prefix>_<n>``.
        world_transform: The plot's.
        absorb_m: A point this close to a colony joins it.
        limit: Grow from the first ``limit`` unlinked points only (a quick look).
        backup: Back the point CSV up before linking (:func:`link_points`).

    A new colony still reaching the edge of the largest box that mostly covers
    colonies already found (an outline spread over its neighbours) is added
    ``rejected``, flagged ``overgrown``, and no point is linked to it.

    Returns:
        ``{"grown": ids, "linked": n, "skipped": [{"point_id", "reason"}],
        "overgrown": ids (of grown)}``.
    """
    from tqdm import tqdm

    if not has_layer(colonies_csv):
        start_layer(colonies_csv, "derived", create=True, world_transform=world_transform,
                    m_per_unit=float(segmenter.m_per_unit))
    first = link_points(colonies_csv, point_csv, labels=labels, use_predictions=use_predictions,
                        backup=backup)
    rows, pts = read_layer(colonies_csv), load_colony_points(colonies_csv)
    trees = _trees(pts, rows)
    pts = {k: p for k, p in pts.items() if k in trees}
    boxes = _boxes(pts)
    near = absorb_m / float(segmenter.m_per_unit)
    grown, skipped, links, overgrown = [], [], {}, []
    seeds = first["unlinked"][:limit] if limit else first["unlinked"]
    for pid, xyz, label in (tqdm(seeds, desc="Colonies") if progress else seeds):
        if stop is not None and stop():
            break
        xyz = np.asarray(xyz, float)
        hit = next((k for k, t in trees.items() if t.query(xyz)[0] <= near), None)
        if hit is not None:
            links[pid] = hit
            continue
        try:
            c = segmenter.segment(xyz, pid, label)
        except Stopped:
            break
        except Exception as e:  # noqa: BLE001 - one point failing does not stop the rest
            logger.warning("Colony at point %s failed: %s", pid, e)
            skipped.append({"point_id": pid, "reason": f"error: {e}"})
            continue
        if c is None:
            skipped.append({"point_id": pid, "reason": segmenter.last_error or "no colony"})
            continue
        dup = next((k for k, t in trees.items()
                    if np.isfinite(t.query(c.points, distance_upper_bound=near)[0]).mean() > 0.5), None)
        if dup is not None:
            links[pid] = dup
            continue
        covered = _overgrown(c, pts, boxes, near)
        if covered:  # (an outline over its neighbours: added rejected, for a look; no point is linked to it)
            _mark_overgrown(c, covered, reject=True)
        cid = add_colony_rows(colonies_csv, [c], at="anchor", prefix=prefix,
                              world_transform=world_transform)[0]
        grown.append(cid)
        if covered:
            overgrown.append(cid)
        else:
            from scipy.spatial import cKDTree
            trees[cid] = cKDTree(c.points)
            pts[cid] = np.asarray(c.points, np.float32)
            boxes.update(_boxes({cid: pts[cid]}))
            links[pid] = cid
        if on_done is not None:
            on_done(cid, c)
    last = link_points(colonies_csv, point_csv, labels=labels, use_predictions=use_predictions,
                       explicit=links, backup=backup and not first["written"])
    if skipped:
        old = {s["point_id"]: s for s in layer_settings(colonies_csv).get("skipped") or []}
        old.update({s["point_id"]: s for s in skipped})
        update_layer_settings(colonies_csv, skipped=list(old.values()))
    derive_labels(colonies_csv)
    return {"grown": grown, "linked": len(first["linked"]) + len(last["linked"]), "skipped": skipped,
            "overgrown": overgrown}


# ----------------------------------------------------------------------------- links, labels
def link_points(colonies_csv: str, point_csv: str, labels: Optional[Sequence[str]] = None,
                use_predictions: bool = False, relink: bool = False,
                explicit: Optional[Dict[str, str]] = None, max_m: float = settings.COLONY_ON_COLONY_M,
                m_per_unit: Optional[float] = None, backup: bool = True) -> Dict[str, Any]:
    """Link a point set's points to the colonies they lie on, as
    ``match-annotations`` links them: ``manual_id`` (the colony) and
    ``manual_id_conf = "colony"`` in the point CSV, its sidecar's ``matched_to``
    the colonies set. Positions and labels are not changed (a backup is made
    before the first change).

    Points that already have a ``manual_id`` (from match-annotations, the match
    tab, or a link made before) are kept; ``relink``: links made here
    (``colony``) are worked out again.

    Args:
        colonies_csv: The set with the colony layer.
        point_csv: The point set (e.g. intercepts).
        labels: Only points whose label matches one of these patterns (default:
            every point).
        use_predictions: Points without a label use their ``pred_label``.
        relink: Work out the ``colony`` links again.
        explicit: ``{point id: colony id}`` linked as given (e.g. the point a
            colony was grown from).
        max_m: A point this close to a colony's points is on it.
        m_per_unit: Metres per unit (default: the layer's ``m_per_unit``, else 1).
        backup: Back the point CSV up before changing it.

    Returns:
        ``{"linked": {point id: colony id} (new), "kept": ids, "unlinked":
        [(point id, xyz, label)] (points to grow colonies from), "written": rows
        changed}``.

    Raises:
        ValueError: The point set is linked to another set already.
    """
    from scipy.spatial import cKDTree

    from substrata import sidecars
    from substrata.annotations import backup_annotation_csv, update_annotation_csv_rows

    st = layer_settings(colonies_csv)
    mpu = float(m_per_unit or st.get("m_per_unit") or 1.0)
    explicit = dict(explicit or {})
    with path_lock(point_csv):
        sc = sidecars.read_annotation_sidecar(point_csv)
        anns = _annotations(point_csv)
        mt = sc.get("matched_to")
        if mt and os.path.abspath(mt) != os.path.abspath(colonies_csv) \
                and any(_cell(a, "manual_id") for a in anns):
            raise ValueError(f"{os.path.basename(point_csv)} is linked to {os.path.basename(mt)} "
                             "(its sidecar's matched_to): one colonies set per point set")
        rows, pts = read_layer(colonies_csv), load_colony_points(colonies_csv)
        active = [i for i in rows if rows[i]["status"] != "rejected" and len(pts.get(i, ()))]
        if active:
            allp = np.concatenate([pts[i] for i in active])
            owner = np.repeat(np.arange(len(active)), [len(pts[i]) for i in active])
            tree = cKDTree(allp)
        linked, kept, unlinked, updates = {}, [], [], {}
        for a in anns:
            lab = a.label or ((a.pred_label or "") if use_predictions else "")
            if labels and not (lab and any(fnmatch.fnmatch(lab, q) for q in labels)):
                continue
            cur, conf = _cell(a, "manual_id"), _cell(a, "manual_id_conf")
            if cur and not (relink and conf == LINK_CONF) and a.id not in explicit:
                kept.append(a.id)
                continue
            cid = explicit.get(a.id)
            if cid is None and active:
                d, k = tree.query(np.asarray(a.orig_coords, float))
                if d <= max_m / mpu:
                    cid = active[int(owner[k])]
            if cid is not None:
                linked[a.id] = cid
                if (cur, conf) != (cid, LINK_CONF):
                    updates[a.id] = {"manual_id": cid, "manual_id_conf": LINK_CONF}
            else:
                if cur:  # (relink: the colony it was on is gone, or no longer reaches it)
                    updates[a.id] = {"manual_id": "", "manual_id_conf": ""}
                if lab:
                    unlinked.append((a.id, np.asarray(a.orig_coords, float), lab))
        if updates:
            if backup:
                backup_annotation_csv(point_csv)
            update_annotation_csv_rows(point_csv, updates)
        if linked or kept or updates:
            sidecars.write_annotation_sidecar(point_csv, {"matched_to": os.path.abspath(colonies_csv)})
    if linked or kept:
        update_layer_settings(colonies_csv, linked=[*st.get("linked", []), point_csv])
    return {"linked": linked, "kept": kept, "unlinked": unlinked, "written": len(updates)}


def _linked_points(colonies_csv: str) -> Dict[str, List[Tuple[str, str, str]]]:
    """``{colony id: [(point set, point id, label)]}`` of the point sets linked
    to this set (their ``matched_to``)."""
    from substrata import sidecars

    out: Dict[str, List[Tuple[str, str, str]]] = {}
    for p in layer_settings(colonies_csv).get("linked") or []:
        if not os.path.isfile(p):
            continue
        mt = sidecars.read_annotation_sidecar(p).get("matched_to")
        if not mt or os.path.abspath(mt) != os.path.abspath(colonies_csv):
            continue
        for a in _annotations(p):
            cid = _cell(a, "manual_id")
            if cid:
                out.setdefault(cid, []).append((p, a.id, a.label or ""))
    return out


def derive_labels(colonies_csv: str) -> Dict[str, str]:
    """Colonies' labels from their linked points' labels.

    Each colony gets ``point_labels`` (``label:count;...``). A colony whose label
    is empty, or is still the one given from its points before
    (``derived_label``), gets the most common one; a label set by hand is kept.
    ``points_disagree``: the linked labels differ, or differ from the colony's.

    Returns:
        ``{colony id: label}`` written.
    """
    from substrata.annotations import update_annotation_csv_rows

    links = _linked_points(colonies_csv)
    with path_lock(colonies_csv):
        rows = read_layer(colonies_csv)
        anns = _annotations(colonies_csv)
        written = {}
        for i, r in rows.items():
            cnt = Counter(lab for _p, _id, lab in links.get(i, ()) if lab)
            r["point_labels"] = ";".join(f"{k}:{v}" for k, v in cnt.most_common())
            a = anns.data.get(i)
            cur = (a.label or "") if a is not None else ""
            top = cnt.most_common(1)[0][0] if cnt else ""
            if a is not None and top and cur != top and (not cur or cur == r.get("derived_label")):
                written[i] = top
                cur = top
            if top and (cur == top or i in written):
                r["derived_label"] = top
            fl = [f for f in _flags(r) if f != "points_disagree"]
            if len(cnt) > 1 or (cnt and cur and set(cnt) != {cur}):
                fl.append("points_disagree")
            r["flags"] = ";".join(fl)
        if written:
            update_annotation_csv_rows(colonies_csv, {i: {"label": v} for i, v in written.items()})
            anns = _annotations(colonies_csv)
        _refresh(colonies_csv, rows, None, anns, changed=[])
        _write_table(colonies_csv, rows)
    return written


# ----------------------------------------------------------------------------- tables
def layer_table(csv_path: str) -> List[Dict[str, str]]:
    """One row per colony, with its annotation's ``label``, ``label_conf`` and
    position (``x, y, z``, original frame) and the layer's columns, in the
    annotation CSV's order (orphans last)."""
    rows = read_layer(csv_path)
    anns = _annotations(csv_path)
    out = []
    for a in anns:
        r = rows.get(a.id)
        if r is None:
            continue
        out.append({"id": a.id, "label": a.label or "", "label_conf": a.label_conf or "",
                    **{k: _f(v) for k, v in zip(_XYZ, a.orig_coords)},
                    **{k: v for k, v in r.items() if k != "id"}})
    for i, r in rows.items():
        if i not in anns.data:
            out.append({"id": i, "label": "", "label_conf": "", "x": "", "y": "", "z": "",
                        **{k: v for k, v in r.items() if k != "id"}})
    return out


def export_wide(csv_path: str, out_path: str) -> str:
    """Write :func:`layer_table` as one CSV (e.g. for analysis)."""
    from substrata.fileio import atomic_write

    table = layer_table(csv_path)
    head = list(dict.fromkeys(k for r in table for k in r)) or ["id"]
    with atomic_write(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head)
        w.writeheader()
        w.writerows(table)
    return out_path
