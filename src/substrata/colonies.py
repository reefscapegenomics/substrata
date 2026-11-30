"""Coral colonies: 3-D colony segmentation from seed points (``substrata colonies``).

A colony is grown from a seed (a point on it, e.g. a labelled intercept or a
click) with SAM2 in the photos that see it, and decided in 3-D:

1. **Patch**: the cloud in a box around the seed (``patch_half_m``), from the
   stratified PLY at about ``point_spacing_mm``.
2. **Views**: the most relevant photos (of the cameras given, e.g. the main
   camera groups) where the seed is visible (a z-buffer of the patch), spread in
   viewing direction.
3. **Round 1**: SAM2 with the seed's pixel gives three masks per photo; each
   photo's mask is the one that agrees best with the other photos in 3-D
   (iterated; a larger mask wins within ``prefer_larger`` of the best).
4. **Round 2**: photos are added until each part of the round-1 colony is seen by
   ``min_seen`` of them; every photo is prompted again with points spread over
   the colony as it projects there, so all outline the same colony.
5. **Consensus**: a patch point belongs to the colony if it is inside the mask in
   at least half of the photos that see it (two or more); the colony is the
   piece connected (``link_m``) to the seed.
6. **Agreement**: each photo's mask against the consensus of the others (IoU on
   the points it sees, leave-one-view-out); low agreement = an unclear outline.
7. **Label** (optional, a point classifier): points spread over the colony are
   classified in their nearest views; the vote gives the label, its share, and
   the share of coral classes (a low one: not a colony, or the wrong object).
8. **Size**: planar area (on the patch's best-fit plane), top-down area, maximum
   diameter, height, the centroid and an anchor (the colony point farthest from
   its edge, on the plane: where its annotation goes).

Colonies are kept as the colony layer of an annotation set, one colony per row
(:mod:`substrata.colonylayer`): grown in place at a set's points (targeted
annotations), or as a set of their own derived from a sampling set's points
(e.g. intercepts), which are linked to them.

Everything is in the original (Metashape) frame of the cameras and the PLY;
metres come from the world transform. SAM2 is used through a masker object
(:class:`Sam2Masker`; tests use a stand-in), images through ``image_loader``.
"""

from __future__ import annotations

# Standard Library
import fnmatch
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Third-Party Libraries
import numpy as np

# Local Modules
from substrata import settings
from substrata.logging import logger

__all__ = [
    "ColonyParams",
    "Colony",
    "ColonySegmenter",
    "Sam2Masker",
    "colony_flags",
    "colony_metrics",
    "colony_view_agreement",
    "visible_points",
    "rounds_for_spacing",
    "stratified_points_source",
    "cameras_in_groups",
    "next_colony_id",
]


@dataclass
class ColonyParams:
    """Settings of :class:`ColonySegmenter` (defaults: ``settings.COLONY_*``)."""

    patch_half_m: float = settings.COLONY_PATCH_HALF_M
    max_patch_half_m: float = settings.COLONY_MAX_PATCH_HALF_M
    initial_views: int = settings.COLONY_INITIAL_VIEWS
    max_views: int = settings.COLONY_MAX_VIEWS
    min_seen: int = settings.COLONY_MIN_SEEN
    min_view_angle_deg: float = settings.COLONY_MIN_VIEW_ANGLE_DEG
    view_gain: float = settings.COLONY_VIEW_GAIN
    visibility_tol_m: float = settings.COLONY_VISIBILITY_TOL_M
    link_m: float = settings.COLONY_LINK_M
    seed_on_colony_m: float = settings.COLONY_SEED_ON_COLONY_M
    prompt_points: int = settings.COLONY_PROMPT_POINTS
    prefer_larger: float = settings.COLONY_PREFER_LARGER
    image_max_px: int = settings.COLONY_IMAGE_MAX_PX
    classify_points: int = settings.COLONY_CLASSIFY_POINTS
    classify_views: int = settings.COLONY_CLASSIFY_VIEWS
    coral_classes: Tuple[str, ...] = settings.COLONY_CORAL_CLASSES
    area_cell_m: float = settings.COLONY_AREA_CELL_M
    seed: int = 0


@dataclass
class Colony:
    """One colony (original frame; metres in ``metrics``).

    Attributes:
        id: Colony id (``<plot>_colony_<n>`` once saved).
        seed: The seed it was grown from (3,).
        points: Its cloud points (N, 3), float32.
        seed_ids / seed_labels: The seeds on it (the first grew it).
        views: Photo paths of the views used.
        agreement: Mean view agreement; ``agreement_per_view`` per view.
        metrics: :func:`colony_metrics` (areas, diameter, height, centroid,
            anchor, ...).
        classification: The classifier vote (``label``, ``label_share``,
            ``coral_share``, ``votes``, ``n``), or None.
        flags: Review flags (:func:`colony_flags`).
        status: ``auto`` (as made); review tools set others.
        fragment_of: Id of the colony this one is a fragment of ("" if none).
    """

    id: str
    seed: np.ndarray
    points: np.ndarray
    seed_ids: List[str] = field(default_factory=list)
    seed_labels: List[str] = field(default_factory=list)
    views: List[str] = field(default_factory=list)
    agreement: float = float("nan")
    agreement_per_view: List[float] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    classification: Optional[Dict[str, Any]] = None
    flags: List[str] = field(default_factory=list)
    status: str = "auto"
    fragment_of: str = ""

    @property
    def anchor(self) -> np.ndarray:
        """Where the colony's annotation goes (the seed until measured)."""
        a = self.metrics.get("anchor")
        return np.asarray(a, float) if a is not None else np.asarray(self.seed, float)


@dataclass
class _View:
    cam: Any
    image: np.ndarray
    scale: float  # native px per image px
    vis: np.ndarray  # (N,) patch points visible
    xi: np.ndarray  # (N,) image px (clipped)
    yi: np.ndarray
    seed_xy: Tuple[float, float]
    masks: Optional[np.ndarray] = None  # round 1: (k, H, W) bool
    lifted: Optional[List[np.ndarray]] = None
    areas: Optional[List[int]] = None
    pick: int = 0  # round 1: the mask chosen


# ----------------------------------------------------------------------------- helpers
def cameras_in_groups(cams: Any, groups: Optional[Sequence[str]]) -> List[Any]:
    """The cameras of these groups (``Camera.group``; fnmatch patterns), all if None."""
    cams = list(cams.data.values()) if hasattr(cams, "data") else list(cams)
    if not groups:
        return cams
    return [c for c in cams if any(fnmatch.fnmatch(str(getattr(c, "group", "")), g)
                                   for g in groups)]


def rounds_for_spacing(lp: Any, spacing_m: float, m_per_unit: float,
                       probes: Optional[Sequence[Sequence[float]]] = None,
                       probe_half_m: float = 0.1) -> int:
    """The fewest stratified rounds whose points are at most ``spacing_m`` apart.

    The spacing is the median distance to the nearest point, measured in small
    boxes (``probe_half_m``) around ``probes`` (e.g. a few seeds; the median over
    them). Without probes it is estimated from the index: half the mean spacing
    ``sqrt(area / n)``, as for points spread at random over the surface.
    """
    idx = lp.index
    n_rounds = int(np.asarray(idx.counts).shape[0])
    if probes is not None and len(probes):
        from scipy.spatial import cKDTree
        from substrata import stratified

        h = probe_half_m / m_per_unit
        for r in range(1, n_rounds + 1):
            sp = []
            for q in probes:
                q = np.asarray(q, float)
                p = stratified.ply_xyz(lp.query_box(q - h, q + h, rounds=r)).astype(float)
                if len(p) >= 50:
                    sp.append(float(np.median(cKDTree(p).query(p, 2)[0][:, 1])))
            if sp and np.median(sp) * m_per_unit <= spacing_m:
                return r
        return n_rounds
    area = float(np.sum(idx.area))
    n = np.cumsum(np.asarray(idx.counts).sum(axis=1))
    for r, k in enumerate(n, start=1):
        if k > 0 and 0.5 * math.sqrt(area / k) * m_per_unit <= spacing_m:
            return r
    return n_rounds


def stratified_points_source(lp: Any, rounds: Optional[int] = None) -> Callable:
    """A points source over a :class:`~substrata.stratified.StratifiedPly`:
    ``f(lo, hi) -> (N, 3)`` points in the box, at ``rounds`` detail."""
    from substrata import stratified

    def source(lo, hi):
        return stratified.ply_xyz(lp.query_box(lo, hi, rounds=rounds)).astype(float)
    return source


def image_scale(cam: Any, max_px: int) -> Tuple[float, Tuple[int, int]]:
    """Native px per working-image px, and the working image's (H, W)."""
    w, h = int(cam.sensor.width), int(cam.sensor.height)
    s = max(w, h) / float(max_px)
    if s <= 1:
        return 1.0, (h, w)
    tw = int(round(w / s))
    return w / float(tw), (int(round(h / (w / float(tw)))), tw)


def load_image(path: str, max_px: int) -> np.ndarray:
    """A photo as RGB, downscaled so its longer side is about ``max_px`` (its
    stored pixel grid: EXIF orientation is not applied, as for the poses)."""
    from PIL import Image

    im = Image.open(path)
    w, h = im.size
    s = max(w, h) / float(max_px)
    if s > 1:
        tw = int(round(w / s))
        th = int(round(h / (w / float(tw))))
        im.draft("RGB", (tw, th))
        im = im.convert("RGB").resize((tw, th), Image.BILINEAR)
    return np.asarray(im.convert("RGB"))


def visible_points(
    cam: Any, pts: np.ndarray, scale: float, shape: Tuple[int, int], spacing: float,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points visible in a photo: a z-buffer of the points themselves.

    The buffer's cells are about three point spacings at the median depth, so the
    surface leaves no gaps; empty cells take their neighbours' nearest depth. A
    point is visible if it is within ``tol`` (model units) of its cell's nearest.

    Args:
        cam: The camera (original frame).
        pts: (N, 3) points, original frame.
        scale: Native px per working-image px.
        shape: The working image's (H, W).
        spacing: Point spacing (model units).
        tol: Depth tolerance (model units).

    Returns:
        ``(visible, x, y)``: (N,) bool and the points' working-image pixels
        (int, clipped to the image).
    """
    from scipy import ndimage

    x, y, d, _r, iv = cam.project_points(pts, use_orig_coords=True)
    x, y = x / scale, y / scale
    iv = iv & (d > 0)
    H, W = shape
    vis = np.zeros(len(pts), bool)
    xi = np.clip(np.nan_to_num(np.rint(x), nan=0).astype(int), 0, W - 1)
    yi = np.clip(np.nan_to_num(np.rint(y), nan=0).astype(int), 0, H - 1)
    if not iv.any():
        return vis, xi, yi
    f = float(cam.sensor.fx) / scale
    k = max(1, int(math.ceil(3 * spacing * f / float(np.median(d[iv])))))
    gx = np.floor(np.where(iv, x, 0) / k).astype(int)
    gy = np.floor(np.where(iv, y, 0) / k).astype(int)
    ok = iv & (gx >= 0) & (gy >= 0) & (gx <= W // k) & (gy <= H // k)
    zb = np.full((H // k + 1, W // k + 1), np.inf)
    np.minimum.at(zb, (gy[ok], gx[ok]), d[ok])
    zb = np.where(np.isinf(zb), ndimage.minimum_filter(zb, 3), zb)  # (fills gaps only)
    vis[ok] = d[ok] <= zb[gy[ok], gx[ok]] + tol
    return vis, xi, yi


def _lift(mask: np.ndarray, v: _View) -> np.ndarray:
    return v.vis & (np.asarray(mask)[v.yi, v.xi] > 0)


def _consensus(sets, vis_list, min_views: int = 2):
    """Points inside the mask in >= half of the views that see them (>= min_views)."""
    seen = np.sum(vis_list, 0)
    inside = np.sum([s & v for s, v in zip(sets, vis_list)], 0)
    frac = np.where(seen > 0, inside / np.maximum(seen, 1), 0.0)
    return (frac >= 0.5) & (seen >= min_views), frac, seen


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else float("nan")


def colony_view_agreement(sets: Sequence[np.ndarray], vis_list: Sequence[np.ndarray]) -> List[float]:
    """Each view's mask (lifted to the points) against the consensus of the other
    views, as IoU on the points that view sees (leave-one-view-out)."""
    out = []
    for i in range(len(sets)):
        others = [j for j in range(len(sets)) if j != i]
        if not others:
            out.append(float("nan"))
            continue
        c, _f, _s = _consensus([sets[j] for j in others], [vis_list[j] for j in others], 1)
        v = vis_list[i]
        out.append(_iou(sets[i] & v, c & v))
    return out


def _connected_piece(mask, pts, link, seed, max_seed_dist) -> np.ndarray:
    """The part of ``mask`` connected (steps <= link) to the point nearest the seed.

    Connected on a grid of cells of half the link (one point per occupied cell
    links to the others within the link), so the cost follows the colony's area,
    not its point count."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    idx = np.flatnonzero(mask)
    out = np.zeros(len(mask), bool)
    if len(idx) == 0:
        return out
    p = pts[idx]
    d, j = cKDTree(p).query(seed)
    if d > max_seed_dist:
        return out
    cell = link / 2.0
    keys = np.floor((p - p.min(0)) / cell).astype(np.int64)
    _u, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    reps = p[first]
    pairs = cKDTree(reps).query_pairs(link + cell * math.sqrt(3), output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                   shape=(len(reps), len(reps)))
    _n, lab = connected_components(g, directed=False)
    out[idx[lab[inv] == lab[inv[j]]]] = True
    return out


def _farthest(points: np.ndarray, n: int, first: int = 0) -> np.ndarray:
    """Farthest-point sample of up to n indices, starting from ``first``."""
    k = [int(first)]
    d = np.linalg.norm(points - points[first], axis=1)
    while len(k) < min(n, len(points)):
        j = int(np.argmax(d))
        if d[j] <= 0:
            break
        k.append(j)
        d = np.minimum(d, np.linalg.norm(points - points[j], axis=1))
    return np.array(k)


def _prompt_points(col: np.ndarray, v: _View, n: int) -> Optional[np.ndarray]:
    """Up to n prompt pixels in view v: inside the colony's projection away from its
    edge, spread out, the one nearest the seed first."""
    from scipy import ndimage

    sel = col & v.vis
    if sel.sum() < 30:
        return None
    H, W = v.image.shape[:2]
    g = np.zeros((H, W), bool)
    g[v.yi[sel], v.xi[sel]] = True
    g = ndimage.binary_closing(ndimage.binary_dilation(g, iterations=2), iterations=3)
    inner = ndimage.binary_erosion(g, iterations=8)
    if inner.sum() < 10:
        inner = ndimage.binary_erosion(g, iterations=3)
    ys, xs = np.nonzero(inner)
    if len(xs) == 0:
        return None
    P = np.c_[xs, ys].astype(float)
    first = int(np.argmin(np.linalg.norm(P - np.asarray(v.seed_xy), axis=1)))
    k = _farthest(P, n, first)
    keep = [k[0]] + [i for i in k[1:] if np.min(np.linalg.norm(P[k[:1]] - P[i], axis=1)) >= 15]
    return P[keep]


def _area_raster(uv: np.ndarray, cell: float):
    from scipy import ndimage

    lo = uv.min(0)
    ij = ((uv - lo) / cell).astype(int)
    g = np.zeros(ij.max(0) + 1, bool)
    g[ij[:, 0], ij[:, 1]] = True
    g = ndimage.binary_fill_holes(ndimage.binary_closing(g, iterations=2))
    return g, lo


def colony_metrics(
    points: np.ndarray, patch: np.ndarray, up: np.ndarray, m_per_unit: float,
    cell_m: float = settings.COLONY_AREA_CELL_M,
    box: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ring_m: float = settings.COLONY_PLANE_RING_M,
) -> Dict[str, Any]:
    """Size and position of a colony (original frame in, metres out).

    * ``planar_area_m2``: the colony's outline on the plane fitted to the colony
      and the surface within ``ring_m`` of it (rasterised at ``cell_m``, small
      gaps closed, holes filled);
      ``topdown_area_m2`` the same on the horizontal plane (``up``).
    * ``max_diameter_m``: the longest chord of its outline on the plane;
      ``height_m``: its extent along ``up`` (1st-99th percentile).
    * ``centroid``: the colony point nearest the outline's centroid;
      ``centroid_on_colony``: the centroid falls inside the outline.
    * ``anchor``: the colony point at the outline's point farthest from its edge
      (``anchor_edge_m`` away): where its annotation goes.
    * ``truncated``: the colony reaches the edge of ``box`` (the patch read): it
      may be larger than measured.

    Args:
        points: (N, 3) colony points.
        patch: (M, 3) the patch they come from (the surface around the colony, for
            the plane).
        up: Up in the original frame (unit vector).
        m_per_unit: Metres per model unit.
        cell_m: Raster cell (m).
        box: The patch box ``(lo, hi)``.
        ring_m: The surface around the colony the plane is fitted to (m).
    """
    from scipy import ndimage
    from scipy.spatial import ConvexHull

    p = np.asarray(points, float)
    out: Dict[str, Any] = {"n_points": int(len(p))}
    if len(p) < 10:
        return out
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    # the plane: the colony and the surface within ring_m around it (not the whole patch read, so the sizes do
    # not depend on how much cloud was read around the colony)
    cs = p[rng.choice(len(p), min(len(p), 20_000), replace=False)]
    d, _i = cKDTree(cs).query(patch, distance_upper_bound=ring_m / m_per_unit)
    sub = patch[np.isfinite(d)]
    sub = sub[rng.choice(len(sub), min(len(sub), 200_000), replace=False)]
    c = sub.mean(0)
    _u, _s, vt = np.linalg.svd(sub - c, full_matrices=False)
    e1 = vt[0]
    n = vt[2] if vt[2] @ up > 0 else -vt[2]
    e2 = np.cross(n, e1)
    cell = cell_m / m_per_unit
    uv = np.c_[(p - c) @ e1, (p - c) @ e2]
    g, lo = _area_raster(uv, cell)
    h1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    h1 /= np.linalg.norm(h1)
    h2 = np.cross(up, h1)
    gt, _ = _area_raster(np.c_[p @ h1, p @ h2], cell)
    try:
        hv = uv[ConvexHull(uv).vertices]
        dmax = float(np.max(np.linalg.norm(hv[:, None] - hv[None], axis=2)))
    except Exception:  # noqa: BLE001 - degenerate (collinear) outline
        dmax = float(np.ptp(uv, axis=0).max())
    hgt = np.percentile(p @ up, 99) - np.percentile(p @ up, 1)
    cen = uv.mean(0)
    ci = np.floor((cen - lo) / cell).astype(int)
    inside = bool((ci >= 0).all() and ci[0] < g.shape[0] and ci[1] < g.shape[1]
                  and g[ci[0], ci[1]])
    dt = ndimage.distance_transform_edt(g)
    ai = np.unravel_index(int(np.argmax(dt)), g.shape)
    a_uv = lo + (np.array(ai) + 0.5) * cell
    anchor = p[int(np.argmin(np.linalg.norm(uv - a_uv, axis=1)))]
    centroid = p[int(np.argmin(np.linalg.norm(uv - cen, axis=1)))]
    trunc = False
    if box is not None:
        edge = 0.02 / m_per_unit
        trunc = bool(((p.min(0) - box[0]) < edge).any() or ((box[1] - p.max(0)) < edge).any())
    a2 = (cell * m_per_unit) ** 2
    out.update(
        planar_area_m2=round(float(g.sum() * a2), 5),
        topdown_area_m2=round(float(gt.sum() * a2), 5),
        max_diameter_m=round(dmax * m_per_unit, 4),
        height_m=round(float(hgt) * m_per_unit, 4),
        centroid=centroid.tolist(), centroid_on_colony=inside,
        anchor=anchor.tolist(), anchor_edge_m=round(float(dt.max() * cell * m_per_unit), 4),
        truncated=trunc,
    )
    return out


def colony_flags(colony: Colony,
                 min_agreement: float = settings.COLONY_MIN_AGREEMENT,
                 min_coral_share: float = settings.COLONY_MIN_CORAL_SHARE,
                 min_label_share: float = settings.COLONY_MIN_LABEL_SHARE) -> List[str]:
    """Review flags: ``views_disagree`` (unclear outline), ``not_coral`` (the
    classifier sees little coral: not a colony, or the wrong object),
    ``mixed_label`` (no clear label: two colonies merged?), ``truncated`` (reaches
    the patch edge)."""
    flags = []
    if not np.isfinite(colony.agreement) or colony.agreement < min_agreement:
        flags.append("views_disagree")
    flags += _vote_flags(colony.classification, min_coral_share, min_label_share)
    if colony.metrics.get("truncated"):
        flags.append("truncated")
    return flags


def _vote_flags(c: Optional[Dict[str, Any]], min_coral_share: float = settings.COLONY_MIN_CORAL_SHARE,
                min_label_share: float = settings.COLONY_MIN_LABEL_SHARE) -> List[str]:
    """The flags from the classifier's vote: ``not_coral``, ``mixed_label``."""
    flags = []
    if c:
        if c.get("coral_share") is not None and c["coral_share"] < min_coral_share:
            flags.append("not_coral")
        if c.get("label_share") is not None and c["label_share"] < min_label_share:
            flags.append("mixed_label")
    return flags


# ----------------------------------------------------------------------------- SAM2
class Sam2Masker:
    """SAM2 on one image at a time; the encodings of the last ``cache`` images are
    kept (on the GPU, ~16 MB each), so going back to a photo costs no encoding.

    ``point_masks(xy)``: the three masks of one positive point, with scores;
    ``points_mask(xys, labels)``: one mask from several points (label 1: on the
    object, 0: not; all 1 by default).
    """

    _STATE = ("_features", "_orig_hw", "_is_image_set", "_is_batch")

    def __init__(self, predictor: Any = None, checkpoint: Optional[str] = None,
                 model_cfg: Optional[str] = None,
                 cache: int = settings.COLONY_ENCODING_CACHE) -> None:
        if predictor is None:
            from substrata.segmentation import get_sam2_predictor

            predictor = get_sam2_predictor(checkpoint, model_cfg)
        self.predictor = predictor
        self._key: Optional[str] = None
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        self._max = cache

    def set_image(self, key: str, image: np.ndarray) -> None:
        if key == self._key:
            return
        got = self._cache.get(key)
        if got is not None:
            self._cache.move_to_end(key)
            for a, v in got.items():
                setattr(self.predictor, a, v)
        else:
            self.predictor.set_image(image)
            if self._max:
                self._cache[key] = {a: getattr(self.predictor, a) for a in self._STATE
                                    if hasattr(self.predictor, a)}
                while len(self._cache) > self._max:
                    self._cache.popitem(last=False)
        self._key = key

    def point_masks(self, xy: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        m, s, _l = self.predictor.predict(point_coords=np.array([xy], float),
                                          point_labels=np.array([1]), multimask_output=True)
        return np.asarray(m) > 0, np.asarray(s, float)

    def points_mask(self, xys: np.ndarray, labels: Optional[Sequence[int]] = None) -> np.ndarray:
        labels = np.ones(len(xys), int) if labels is None else np.asarray(labels, int)
        m, _s, _l = self.predictor.predict(point_coords=np.asarray(xys, float),
                                           point_labels=labels, multimask_output=False)
        return np.asarray(m)[0] > 0


# ----------------------------------------------------------------------------- segmenter
class _Stopped(Exception):
    """prepare() stopped (its stop())."""


class ColonySegmenter:
    """Grows colonies from seeds (see the module docstring).

    Args:
        cams: The cameras to use (e.g. :func:`cameras_in_groups` of the main
            groups), original frame.
        points_source: ``f(lo, hi) -> (N, 3)`` cloud points in a box (original
            frame; :func:`stratified_points_source`).
        world_transform: The project's 4x4 world transform (metres, up).
        masker: A :class:`Sam2Masker` (or anything with its methods).
        classifier: Optional point classifier
            (:class:`~substrata.pointfeatures.PointFeatureClassifier`).
        params: :class:`ColonyParams`.
        image_loader: ``f(path, max_px) -> RGB array`` (:func:`load_image`).
        image_cache: Photos kept in memory.
        m_per_unit: Metres per model unit (default: from ``world_transform``).
    """

    def __init__(self, cams: Sequence[Any], points_source: Callable, world_transform: Any,
                 masker: Any, classifier: Any = None, params: Optional[ColonyParams] = None,
                 image_loader: Callable = load_image, image_cache: int = 32,
                 m_per_unit: Optional[float] = None) -> None:
        from substrata.frames import metres_per_unit

        self.cams = list(cams)
        self.points_source = points_source
        wt = np.asarray(world_transform, float)
        self.m_per_unit = float(m_per_unit or metres_per_unit(wt) or 1.0)
        up = wt[2, :3]
        self.up = up / np.linalg.norm(up)
        self.masker = masker
        self.classifier = classifier
        self.params = params or ColonyParams()
        self.image_loader = image_loader
        self._images: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._image_cache = image_cache
        self.last_error: Optional[str] = None
        self.session: Optional[Dict[str, Any]] = None  # the last colony's patch and views
        self.pending_vote: Optional[Dict[str, Any]] = None  # classify="later": the vote's inputs
        self._prepared: Optional[Dict[str, Any]] = None  # prepare(): a seed's patch and first photos
        self._ready: Optional[Dict[str, Any]] = None  # prepare(): the colony grown at its seed
        self._stop: Optional[Callable[[], bool]] = None  # prepare()'s stop()
        if classifier is not None:
            pats = self.params.coral_classes
            self.coral = [c for c in classifier.classes if any(fnmatch.fnmatch(c, q) for q in pats)]

    # -- small pieces --------------------------------------------------------------
    def _u(self, metres: float) -> float:
        return metres / self.m_per_unit

    def _image(self, cam: Any) -> np.ndarray:
        path = cam.filepath
        if path in self._images:
            self._images.move_to_end(path)
            return self._images[path]
        im = self.image_loader(path, self.params.image_max_px)
        self._images[path] = im
        while len(self._images) > self._image_cache:
            self._images.popitem(last=False)
        return im

    def _visible(self, cam, pts, spacing):
        scale, shape = image_scale(cam, self.params.image_max_px)
        vis, xi, yi = visible_points(cam, pts, scale, shape, spacing,
                                     self._u(self.params.visibility_tol_m))
        return scale, shape, vis, xi, yi

    def _view(self, cam, pts, spacing, seed) -> _View:
        scale, shape, vis, xi, yi = self._visible(cam, pts, spacing)
        im = self._image(cam)
        if im.shape[:2] != shape:  # (the photo differs from its sensor: use the photo)
            scale = cam.sensor.width / float(im.shape[1])
            vis, xi, yi = visible_points(cam, pts, scale, im.shape[:2], spacing,
                                         self._u(self.params.visibility_tol_m))
        sx, sy, *_r = cam.project_points(np.asarray(seed, float)[None], use_orig_coords=True)
        return _View(cam, im, scale, vis, xi, yi, (float(sx[0]) / scale, float(sy[0]) / scale))

    def _cam_centre(self, cam) -> np.ndarray:
        return np.asarray(cam.orig_coords, float).ravel()[:3]

    def _seed_hidden(self, cam, seed, pts, spacing) -> bool:
        """Patch points on the line of sight from the camera to the seed (within two
        point spacings of it, more than the visibility tolerance before the seed)."""
        c = self._cam_centre(cam)
        d = seed - c
        L = float(np.linalg.norm(d))
        d = d / L
        w = pts - c
        t = w @ d
        near = (t > 0) & (t < L - self._u(self.params.visibility_tol_m))
        if not near.any():
            return False
        w, t = w[near], t[near]
        return bool((np.einsum("ij,ij->i", w, w) - t * t < (2 * spacing) ** 2).any())

    def _initial_views(self, seed, pts, spacing) -> List[Any]:
        from substrata import cameras

        hits = sorted(cameras.pixel_hits(self.cams, np.asarray(seed, float),
                                         use_orig_coords=True), key=lambda h: h[4])
        chosen, dirs = [], []
        for cam, *_r in hits[:60]:
            v = self._cam_centre(cam) - seed
            v = v / np.linalg.norm(v)
            if any(np.degrees(np.arccos(np.clip(v @ u, -1, 1))) < self.params.min_view_angle_deg
                   for u in dirs):
                continue
            if self._seed_hidden(cam, seed, pts, spacing):
                continue
            chosen.append(cam)
            dirs.append(v)
            if len(chosen) == self.params.initial_views:
                break
        return chosen

    def _more_views(self, col, views, pts, spacing) -> List[Any]:
        """Greedy: the photos that see most of the colony points seen by fewer than
        ``min_seen`` views so far."""
        from substrata import cameras

        rng = np.random.default_rng(self.params.seed)
        idx = np.flatnonzero(col)
        if len(idx) == 0 or len(views) >= self.params.max_views:
            return []
        sub = idx[rng.choice(len(idx), min(3000, len(idx)), replace=False)]
        seen = np.sum([v.vis[sub] for v in views], 0)
        if (seen >= self.params.min_seen).mean() >= 1 - self.params.view_gain:
            return []  # (seen well enough already)
        have = {v.cam.filepath for v in views}
        cand: Dict[str, Any] = {}
        for q in pts[sub[rng.choice(len(sub), min(8, len(sub)), replace=False)]]:
            hits = sorted(cameras.pixel_hits(self.cams, q, use_orig_coords=True),
                          key=lambda h: h[4])
            for cam, *_r in hits[:15]:
                if cam.filepath not in have:
                    cand[cam.filepath] = cam
        # visibility of the colony sample, on a z-buffer of a sample of the patch
        n = min(len(pts), 150_000)
        occ = pts[rng.choice(len(pts), n, replace=False)]
        both = np.vstack([occ, pts[sub]])
        sp = spacing * math.sqrt(len(pts) / n)
        vis_c = {k: self._visible(c, both, sp)[2][n:] for k, c in cand.items()}
        out = []
        while len(views) + len(out) < self.params.max_views and vis_c:
            need = seen < self.params.min_seen
            k, gain = max(((k, int((x & need).sum())) for k, x in vis_c.items()),
                          key=lambda t: t[1])
            if gain < self.params.view_gain * len(sub):
                break
            out.append(cand[k])
            seen = seen + vis_c.pop(k)
        return out

    def _check(self) -> None:
        """Stop a prepare() whose stop() says so (between photos)."""
        if self._stop is not None and self._stop():
            raise _Stopped()

    def _patch(self, seed, half):
        """The cloud in the box of half-size ``half`` (metres) around the seed, and
        its point spacing there: (pts, lo, hi, spacing), or None (``last_error``)."""
        from scipy.spatial import cKDTree

        h = self._u(half)
        lo, hi = seed - h, seed + h
        pts = np.asarray(self.points_source(lo, hi), float)
        if len(pts) < 100:
            self.last_error = "no cloud around the seed"
            return None
        local = pts[np.abs(pts - seed).max(1) < self._u(0.1)]  # (spacing: around the seed)
        if len(local) < 50:
            local = pts
        rng = np.random.default_rng(self.params.seed)
        sample = local[rng.choice(len(local), min(3000, len(local)), replace=False)]
        spacing = float(np.median(cKDTree(local).query(sample, 2)[0][:, 1]))
        return pts, lo, hi, spacing

    # -- one colony ----------------------------------------------------------------
    def prepare(self, seed: Sequence[float], stop: Optional[Callable[[], bool]] = None,
                grow: bool = True) -> int:
        """Get a colony at ``seed`` (original frame) ready before it is asked for,
        e.g. while someone decides whether to grow one there: the cloud around the
        seed, its first photos (read, with their visible points) and SAM2's
        encodings of them, and (``grow``) the colony itself, grown as
        ``segment(seed, classify="later")`` would. :meth:`segment` at this seed
        (without corrections) then starts from there or returns that colony (once).
        The last colony's session (for its corrections) stays as it was.

        ``stop()`` true: stop after the current photo (the photos done are kept).

        Returns:
            The number of photos made ready.
        """
        self._prepared = self._ready = None
        seed = np.asarray(seed, float)
        half = self.params.patch_half_m
        got = self._patch(seed, half)
        if got is None:
            return 0
        pts, lo, hi, spacing = got
        cams0 = self._initial_views(seed, pts, spacing)
        prep = self._prepared = dict(seed=seed, half=half, pts=pts, lo=lo, hi=hi, spacing=spacing,
                                     cams=cams0, views={})
        for cam in cams0:
            if stop is not None and stop():
                break
            v = self._view(cam, pts, spacing, seed)
            self.masker.set_image(cam.filepath, v.image)
            prep["views"][cam.filepath] = v
        n = len(prep["views"])
        if not grow or n < len(cams0) or n < 2:
            return n
        keep = (self.session, self.pending_vote, self.last_error)
        self._stop = stop
        try:
            c = self.segment(seed, classify="later")
            self._ready = dict(seed=seed, colony=c, session=self.session, vote=self.pending_vote,
                               error=self.last_error)
        except _Stopped:
            pass
        finally:
            self._stop = None
            self.session, self.pending_vote, self.last_error = keep
        return n

    def segment(self, seed: Sequence[float], seed_id: str = "", seed_label: str = "",
                include: Optional[Sequence[Sequence[float]]] = None,
                exclude: Optional[Sequence[Sequence[float]]] = None,
                session: Optional[str] = None, classify: bool = True) -> Optional[Colony]:
        """Grow the colony at ``seed`` (original frame). None if there is none
        (``last_error`` says why).

        Corrections (original frame, e.g. clicks on the cloud): ``include`` points
        are on the colony and ``exclude`` points are not; in the second round each
        photo where they are visible gets them as extra positive / negative
        prompts. (The colony stays the piece connected to the seed: a separate
        fragment is a colony of its own, linked by ``fragment_of``.)

        ``session``: a name for this colony (e.g. its id). The segmenter keeps the
        last colony's patch, photos and first round (``self.session``); grown again
        under the same name (with corrections), only the second round runs again:
        a fraction of a second.

        ``classify``: run the classifier (if any); ``"later"``: not now, but keep
        what it needs in ``pending_vote``, for :meth:`vote` (e.g. once the outline
        is shown).
        """
        p = self.params
        self.last_error = None
        s = self.session
        if session is not None and s is not None and s.get("name") == session:
            return self._round_two(s, include, exclude, seed_id, seed_label, classify)
        r, self._ready = self._ready, None
        if (r is not None and not include and not exclude
                and np.abs(r["seed"] - np.asarray(seed, float)).max() <= self._u(1e-4)):
            return self._from_ready(r, seed_id, seed_label, session, classify)
        half = p.patch_half_m
        while True:  # (a colony reaching the box's edge: grown again in a box twice as large)
            self._check()
            c = self._segment(seed, seed_id, seed_label, include, exclude, session, classify, half)
            if c is None or not c.metrics.get("truncated") or half >= p.max_patch_half_m:
                return c
            half = min(2 * half, p.max_patch_half_m)

    def _from_ready(self, r, seed_id, seed_label, session, classify) -> Optional[Colony]:
        """The colony prepare() grew, as segment() gives it."""
        c = r["colony"]
        self.last_error = r["error"]
        self.pending_vote = None
        if c is None:
            return None
        self.session = r["session"]
        self.session["name"] = session
        c.id = seed_id or ""
        c.seed_ids, c.seed_labels = ([seed_id] if seed_id else []), ([seed_label] if seed_label else [])
        if classify and self.classifier is not None:
            if classify == "later":
                self.pending_vote = r["vote"]
            else:
                c.classification = self.vote(r["vote"])
                c.flags = colony_flags(c)
        return c

    def _segment(self, seed, seed_id, seed_label, include, exclude, session, classify, half):
        p = self.params
        seed = np.asarray(seed, float)
        prep, self._prepared = self._prepared, None
        if (prep is not None and prep["half"] == half
                and np.abs(prep["seed"] - seed).max() <= self._u(1e-4)):  # (made ready: prepare())
            pts, lo, hi, spacing, cams0 = (prep[k] for k in ("pts", "lo", "hi", "spacing", "cams"))
            ready = prep["views"]
        else:
            got = self._patch(seed, half)
            if got is None:
                return None
            pts, lo, hi, spacing = got
            cams0 = self._initial_views(seed, pts, spacing)
            ready = {}
        if len(cams0) < 2:
            self.last_error = f"seed visible in {len(cams0)} photo(s) (2 needed)"
            return None
        views = []
        for c in cams0:
            if c.filepath not in ready:
                self._check()
            views.append(ready.get(c.filepath) or self._view(c, pts, spacing, seed))
        # round 1: the seed's three masks per photo; each photo's mask chosen by 3-D agreement
        for v in views:
            self.masker.set_image(v.cam.filepath, v.image)
            v.masks, scores = self.masker.point_masks(v.seed_xy)
            v.lifted = [_lift(m, v) for m in v.masks]
            v.areas = [int(m.sum()) for m in v.masks]
            v.pick = int(np.argmax(scores))
        for _ in range(4):
            changed = False
            for i, v in enumerate(views):
                others = [w for j, w in enumerate(views) if j != i]
                c, _f, _s = _consensus([w.lifted[w.pick] for w in others],
                                       [w.vis for w in others], 1)
                iou = [_iou(L & v.vis, c & v.vis) for L in v.lifted]
                best = np.nanmax(iou) if np.isfinite(iou).any() else 0.0
                ok = [k for k in range(len(iou)) if np.isfinite(iou[k]) and iou[k] >= best - p.prefer_larger]
                pick = max(ok, key=lambda k: v.areas[k]) if ok else v.pick
                changed |= pick != v.pick
                v.pick = pick
            if not changed:
                break
        c1, _f1, _s1 = _consensus([v.lifted[v.pick] for v in views], [v.vis for v in views])
        link, near = self._u(p.link_m), self._u(p.seed_on_colony_m)
        col = _connected_piece(c1, pts, link, seed, near)
        if not col.any():
            self.last_error = "no colony at the seed (the photos disagree)"
            return None
        # round 2: more photos where needed; each prompted with points of the colony
        self._check()
        for c in self._more_views(col, views, pts, spacing):
            self._check()
            views.append(self._view(c, pts, spacing, seed))
        s = self.session = dict(name=session, seed=seed, pts=pts, lo=lo, hi=hi, spacing=spacing,
                                views=views, col=col)
        return self._round_two(s, include, exclude, seed_id, seed_label, classify)

    def _round_two(self, s, include, exclude, seed_id, seed_label, classify) -> Optional[Colony]:
        """Each photo prompted with points spread over the round-1 colony (and the
        corrections); the consensus; the colony and its measures."""
        p = self.params
        seed, pts, lo, hi, views, col = (s[k] for k in ("seed", "pts", "lo", "hi", "views", "col"))
        link, near = self._u(p.link_m), self._u(p.seed_on_colony_m)
        inc = self._clicks(include, pts, link)
        exc = self._clicks(exclude, pts, link)
        sets = []
        for v in views:
            pp = _prompt_points(col, v, p.prompt_points)
            pos = [(v.xi[i], v.yi[i]) for i in inc if v.vis[i]]
            neg = [(v.xi[i], v.yi[i]) for i in exc if v.vis[i]]
            if pp is None and not pos:
                sets.append(v.lifted[v.pick] if v.lifted else np.zeros(len(pts), bool))
                continue
            xy = np.array(([] if pp is None else pp.tolist()) + pos + neg, float)
            lab = [1] * (len(xy) - len(neg)) + [0] * len(neg)
            self.masker.set_image(v.cam.filepath, v.image)
            sets.append(_lift(self.masker.points_mask(xy, lab), v))
        vis = [v.vis for v in views]
        c2, _f2, _s2 = _consensus(sets, vis)
        col2 = _connected_piece(c2, pts, link, seed, near)
        if col2.any():
            col = col2
        else:  # (round 2 lost the seed: keep round 1)
            sets = [v.lifted[v.pick] if v.lifted else s for v, s in zip(views, sets)]
        agree = colony_view_agreement(sets, vis)
        colony = Colony(
            id=seed_id or "", seed=seed, points=pts[col].astype(np.float32),
            seed_ids=[seed_id] if seed_id else [], seed_labels=[seed_label] if seed_label else [],
            views=[v.cam.filepath for v in views],
            agreement=float(np.nanmean(agree)) if np.isfinite(agree).any() else float("nan"),
            agreement_per_view=[round(float(a), 3) for a in agree],
            metrics=colony_metrics(pts[col], pts, self.up, self.m_per_unit, p.area_cell_m, (lo, hi)),
        )
        self.pending_vote = None
        if classify and self.classifier is not None:
            inputs = self._vote_inputs(col, pts, views)
            if classify == "later":
                self.pending_vote = inputs
            else:
                colony.classification = self.vote(inputs)
        colony.flags = colony_flags(colony)
        return colony

    @staticmethod
    def _clicks(xyz, pts, near) -> List[int]:
        """The patch points at clicked points (within ``near``; others dropped)."""
        if not xyz:
            return []
        from scipy.spatial import cKDTree
        d, i = cKDTree(pts).query(np.asarray(xyz, float).reshape(-1, 3))
        return [int(j) for dj, j in zip(np.atleast_1d(d), np.atleast_1d(i)) if dj <= near]

    def _vote_inputs(self, col, pts, views) -> Optional[Dict[str, Any]]:
        """What :meth:`vote` classifies: points spread over the colony, each in its
        nearest views (photo, pixel, ground resolution; ``owner``: the point)."""
        from substrata.pointfeatures import ground_resolution_mm

        p = self.params
        idx = np.flatnonzero(col)
        sel = idx[_farthest(pts[idx], p.classify_points)]
        paths, xs, ys, gsd, owner = [], [], [], [], []
        for t, i in enumerate(sel):
            cand = []
            for v in views:
                if v.vis[i]:
                    x, y, d, _r, iv = v.cam.project_points(pts[i], use_orig_coords=True)
                    if iv:
                        cand.append((d, v.cam, x, y))
            for d, cam, x, y in sorted(cand, key=lambda c: c[0])[:p.classify_views]:
                paths.append(cam.filepath)
                xs.append(x)
                ys.append(y)
                gsd.append(ground_resolution_mm(d, cam.sensor.fx, self.m_per_unit))
                owner.append(t)
        if not paths:
            return None
        return dict(paths=paths, xs=xs, ys=ys, gsd=gsd, owner=owner, n=len(sel))

    def vote(self, inputs: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """The classifier's vote over a colony (``inputs``: ``pending_vote`` after
        ``segment(..., classify="later")``): each point's label from its views'
        probabilities averaged, the most common label, its share (``label_share``),
        the share of coral labels (``coral_share``) and the ``votes``. None without
        a classifier or inputs."""
        if not inputs or self.classifier is None:
            return None
        probs, ok = self.classifier.classify_points(inputs["paths"], inputs["xs"], inputs["ys"],
                                                    gsd_mm=inputs["gsd"], progress=False)
        owner = np.array(inputs["owner"])
        P = [np.nanmean(probs[(owner == t) & ok], 0) for t in range(inputs["n"])
             if ((owner == t) & ok).any()]
        if not P:
            return None
        classes = np.array(self.classifier.classes)
        lab = classes[np.argmax(np.array(P), 1)]
        vals, cnt = np.unique(lab, return_counts=True)
        votes = {str(a): int(b) for a, b in sorted(zip(vals, cnt), key=lambda t: -t[1])}
        top = next(iter(votes))
        return dict(label=top, label_share=round(votes[top] / len(lab), 3),
                    coral_share=round(float(np.isin(lab, self.coral).mean()), 3),
                    votes=votes, n=int(len(lab)))


# ----------------------------------------------------------------------------- ids
def next_colony_id(ids: Sequence[str], prefix: str) -> str:
    """``<prefix>_<n>`` with n one more than the largest among ``ids``."""
    n = 0
    for i in ids:
        tail = str(i).rsplit("_", 1)[-1]
        if str(i).startswith(prefix + "_") and tail.isdigit():
            n = max(n, int(tail))
    return f"{prefix}_{n + 1}"
