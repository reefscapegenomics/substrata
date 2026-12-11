"""Colour calibration of a plot's point cloud from the ColorChecker cards in it.

Each card (a ColorChecker Classic in a frame with four survey targets, one per
corner, ``settings.RGL_COLOR_CALIBRATIONS``) is read from the plot's
full-resolution PLY: a stratified PLY (:mod:`substrata.stratified`) gives the
points in a box around the card without loading the cloud, an ordinary PLY is
scanned once. Everything is done in the PLY's own (model) frame; lengths are
converted with the project's metres per unit.

Per card:

* the chart face is the plane fitted to the points over the patch grid, and
  only points within ``settings.COLOR_CALIBRATION_FACE_TOL_M`` of it count;
* the chart coordinates come from an affine fit of the four targets, and the
  patch grid's position is refined by a small shift (within
  ``settings.COLOR_CALIBRATION_REFINE_M``) that makes the patches most uniform;
* each patch is measured in the inner square of its cell
  (``settings.COLOR_CALIBRATION_PATCH_FRACTION``): the median colour, the MAD,
  the point count and the fraction of saturated points. Patches with too few
  points or saturated ones are left out of the fit.

The correction is one per plot (the cards differ mainly by the photos' mix of
artificial and ambient light, which a per-region model would not capture): a
robust (Huber IRLS) least-squares fit over every card's patches, of the form
``settings.COLOR_CALIBRATION_MODEL`` (see :data:`MODELS`). Errors are CIEDE2000
(ΔE00) against the reference patches: before, after (on the fitted data) and
leave-one-card-out (each card predicted by the fit to the others, the honest
estimate of the error on the rest of the plot).

Usage::

    cal = ColorCalibration.from_project(init).run()
    cal.correction          # {"model", "matrix", "offset"}: the YAML color_correction
    cal.save_pdf("plot_colorcal.pdf")
    rgb = apply_correction(rgb_255, cal.correction)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from substrata import settings

logger = logging.getLogger(__name__)

#: Correction models. ``srgb_affine``: ``M @ rgb + b`` on the 8-bit sRGB values;
#: ``linear_affine``: the same in linear light (sRGB decoded); ``linear_diagonal``:
#: per-channel gain and offset in linear light (a white balance with an offset).
MODELS = ("srgb_affine", "linear_affine", "linear_diagonal")

#: Patch statuses; only ``ok`` patches are fitted.
STATUSES = ("ok", "few_points", "saturated", "no_card")


# ---------------------------------------------------------------------------
# Colour maths
# ---------------------------------------------------------------------------


def srgb_to_linear(rgb_255: np.ndarray) -> np.ndarray:
    """Linear-light RGB (0-1) of 8-bit sRGB values (IEC 61966-2-1)."""
    c = np.asarray(rgb_255, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((np.clip(c, 0, None) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """8-bit sRGB values (0-255, float) of linear-light RGB (clipped to 0-1)."""
    c = np.clip(np.asarray(linear, dtype=float), 0.0, 1.0)
    return 255.0 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_D65 = np.array([0.95047, 1.0, 1.08883])


def srgb_to_lab(rgb_255: np.ndarray) -> np.ndarray:
    """CIELAB (D65) of 8-bit sRGB values; (..., 3) in, (..., 3) out."""
    xyz = srgb_to_linear(np.clip(rgb_255, 0, 255)) @ _SRGB_TO_XYZ.T / _D65
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference of two CIELAB arrays (..., 3) (Sharma et al. 2005)."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, float), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb7 = ((C1 + C2) / 2) ** 7
    G = 0.5 * (1 - np.sqrt(Cb7 / (Cb7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1 = np.degrees(np.arctan2(b1, a1p)) % 360
    h2 = np.degrees(np.arctan2(b2, a2p)) % 360
    zero = (C1p * C2p) == 0
    dL, dC = L2 - L1, C2p - C1p
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(zero, 0.0, dh)
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lb, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1 + h2
    hb = np.where(zero, hs, np.where(np.abs(h1 - h2) > 180,
                                     np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2), hs / 2))
    T = (1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb))
         + 0.32 * np.cos(np.radians(3 * hb + 6)) - 0.20 * np.cos(np.radians(4 * hb - 63)))
    Sl = 1 + 0.015 * (Lb - 50) ** 2 / np.sqrt(20 + (Lb - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Cbp7 = Cbp ** 7
    Rt = -2 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7)) * np.sin(
        np.radians(60 * np.exp(-(((hb - 275) / 25) ** 2))))
    return np.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2
                   + Rt * (dC / Sc) * (dH / Sh))


def delta_e(rgb1_255: np.ndarray, rgb2_255: np.ndarray) -> np.ndarray:
    """ΔE00 between two arrays of 8-bit sRGB colours."""
    return delta_e2000(srgb_to_lab(rgb1_255), srgb_to_lab(rgb2_255))


# ---------------------------------------------------------------------------
# Correction models
# ---------------------------------------------------------------------------


def _space(model: str) -> str:
    if model not in MODELS:
        raise ValueError(f"unknown colour correction model {model!r}; one of {MODELS}")
    return "srgb" if model.startswith("srgb") else "linear"


def _to_space(rgb_255: np.ndarray, model: str) -> np.ndarray:
    rgb = np.asarray(rgb_255, dtype=float)
    return rgb if _space(model) == "srgb" else srgb_to_linear(rgb)


def _from_space(values: np.ndarray, model: str) -> np.ndarray:
    return np.asarray(values, float) if _space(model) == "srgb" else linear_to_srgb(values)


def validate_correction(correction: Dict[str, Any]) -> Dict[str, Any]:
    """The correction with ``model`` (default ``srgb_affine``), a (3, 3) ``matrix`` and a (3,) ``offset``
    as arrays; raises ValueError otherwise."""
    model = str(correction.get("model") or "srgb_affine")
    _space(model)
    matrix = np.asarray(correction["matrix"], dtype=float)
    offset = np.asarray(correction["offset"], dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"color_correction matrix must be 3x3, got {matrix.shape}")
    if offset.shape != (3,):
        raise ValueError(f"color_correction offset must have 3 values, got {offset.shape}")
    return {"model": model, "matrix": matrix, "offset": offset}


def apply_correction(rgb_255: np.ndarray, correction: Dict[str, Any]) -> np.ndarray:
    """Corrected 8-bit sRGB colours (float, clipped to 0-255) of (N, 3) colours (0-255).

    ``srgb_*`` models: ``matrix @ rgb + offset`` on the sRGB values; ``linear_*``: the same in linear light,
    encoded back to sRGB.
    """
    c = validate_correction(correction)
    values = _to_space(rgb_255, c["model"]) @ c["matrix"].T + c["offset"]
    return np.clip(_from_space(values, c["model"]), 0.0, 255.0)


def fit_correction(
    measured_255: np.ndarray, reference_255: np.ndarray, model: str,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Weighted least-squares correction mapping measured colours onto their references.

    Args:
        measured_255: (N, 3) measured sRGB colours (0-255).
        reference_255: (N, 3) reference sRGB colours.
        model: One of :data:`MODELS`.
        weights: (N,) observation weights (default 1).

    Returns:
        ``{"model", "matrix", "offset"}`` (:func:`apply_correction`).
    """
    X, Y = _to_space(measured_255, model), _to_space(reference_255, model)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)[:, None]
    if model == "linear_diagonal":
        matrix, offset = np.zeros((3, 3)), np.zeros(3)
        for i in range(3):
            A = np.c_[X[:, i], np.ones(len(X))] * sw
            (g, b), *_ = np.linalg.lstsq(A, Y[:, i] * sw[:, 0], rcond=None)
            matrix[i, i], offset[i] = g, b
    else:
        A = np.c_[X, np.ones(len(X))] * sw
        P, *_ = np.linalg.lstsq(A, Y * sw, rcond=None)
        matrix, offset = P[:3].T, P[3]
    return {"model": model, "matrix": matrix, "offset": offset}


def fit_correction_robust(
    measured_255: np.ndarray, reference_255: np.ndarray, model: str,
    k: float = settings.COLOR_CALIBRATION_HUBER_K, iterations: int = 50,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Huber IRLS fit (:func:`fit_correction`): observations whose residual (in the model's space) is more
    than ``k`` robust scales are down-weighted by ``k * scale / residual``.

    Returns:
        (correction, weights): the final weights are 1 for inliers.
    """
    X = np.asarray(measured_255, float)
    Yt = _to_space(reference_255, model)
    w = np.ones(len(X))
    corr = fit_correction(X, reference_255, model, w)
    for _ in range(iterations):
        r = np.linalg.norm(_to_space(X, model) @ corr["matrix"].T + corr["offset"] - Yt, axis=1)
        scale = 1.4826 * np.median(r)
        if not scale > 0:
            break
        w_new = np.minimum(1.0, k * scale / np.maximum(r, 1e-12))
        if np.allclose(w_new, w, atol=1e-4):
            w = w_new
            break
        w = w_new
        corr = fit_correction(X, reference_255, model, w)
    return corr, w


# ---------------------------------------------------------------------------
# Reading the cards
# ---------------------------------------------------------------------------


def read_boxes(
    ply_path: str, boxes: Sequence[Tuple[np.ndarray, np.ndarray]],
    chunk: int = 20_000_000, progress: bool = True,
) -> List[np.ndarray]:
    """The PLY records inside each axis-aligned box ``(lo, hi)`` (the PLY's frame).

    A stratified PLY is read box by box (only the overlapping clusters, at full resolution); any other PLY is
    scanned once in chunks of ``chunk`` records (memory-mapped).
    """
    from substrata import stratified as st

    boxes = [(np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in boxes]
    if st.is_stratified(ply_path):
        lp = st.StratifiedPly(ply_path)
        return [lp.query_box(lo, hi) for lo, hi in boxes]
    header = st.read_ply_header(ply_path)
    rec = st.open_ply_records(header)
    out: List[List[np.ndarray]] = [[] for _ in boxes]
    from tqdm import tqdm

    for s in tqdm(range(0, len(rec), chunk), desc="Scanning PLY for the cards", disable=not progress):
        block = rec[s:s + chunk]
        xyz = st.ply_xyz(block)
        for i, (lo, hi) in enumerate(boxes):
            m = ((xyz >= lo) & (xyz <= hi)).all(1)
            if m.any():
                out[i].append(np.array(block[m]))
    return [np.concatenate(o) if o else np.empty(0, header.dtype) for o in out]


# ---------------------------------------------------------------------------
# One card
# ---------------------------------------------------------------------------


def _patch_grid(patches) -> Tuple[np.ndarray, float, float]:
    """(24, 2) patch centres in chart UV and the cell pitch along u and v."""
    centres = np.array([(p[1], p[2]) for p in patches], float)
    pu = np.diff(np.unique(np.round(centres[:, 0], 9))).min() if len(np.unique(centres[:, 0])) > 1 else 1.0
    pv = np.diff(np.unique(np.round(centres[:, 1], 9))).min() if len(np.unique(centres[:, 1])) > 1 else 1.0
    return centres, float(pu), float(pv)


@dataclass
class Card:
    """One ColorChecker card: its targets and, once measured, its face points and patches.

    Attributes:
        name: Card name (``RGL_COLOR_CALIBRATIONS`` 5th column, else ``card <i>``).
        labels: Target labels (tl, bl, tr, br).
        corners: (4, 3) target coordinates (tl, bl, tr, br) in the PLY frame, or None when a target is missing.
        excluded: Left out by the user (``exclude``).
        n_read: Points read around the card.
        face_uv: (N, 2) chart UV of the points on the chart face (after the refinement shift).
        face_rgb: (N, 3) their colours.
        shift_m: (2,) refinement shift of the patch grid along u and v (metres).
        plane_rms_m: RMS distance of the face points to the fitted plane (metres).
        uv_per_m: (2,) chart UV units per metre along u and v.
        centre_world: Card centre in the world frame (when known).
    """

    name: str
    labels: Tuple[str, str, str, str]
    corners: Optional[np.ndarray] = None
    excluded: bool = False
    n_read: int = 0
    face_uv: Optional[np.ndarray] = None
    face_rgb: Optional[np.ndarray] = None
    shift_m: np.ndarray = field(default_factory=lambda: np.zeros(2))
    plane_rms_m: float = float("nan")
    uv_per_m: Optional[np.ndarray] = None
    centre_world: Optional[np.ndarray] = None

    @property
    def usable(self) -> bool:
        return self.corners is not None and not self.excluded

    def box(self, margin_units: float) -> Tuple[np.ndarray, np.ndarray]:
        return self.corners.min(0) - margin_units, self.corners.max(0) + margin_units


def _quad_to_chart(corners: np.ndarray):
    """Affine map from the PLY frame to chart UV, ``uv = (xyz - t) @ A + uv0``, fitted to the four targets at
    their chart positions (the marker quad bounds in ``settings``).

    The fit is made in the targets' plane (their two principal axes): the targets are never exactly coplanar,
    and a 3-D fit would read their small out-of-plane scatter as a steep UV gradient across the card.
    """
    u0, v0 = settings.COLORCHECKER_MARKER_U_MIN, settings.COLORCHECKER_MARKER_V_MIN
    u1, v1 = settings.COLORCHECKER_MARKER_U_MAX, settings.COLORCHECKER_MARKER_V_MAX
    uv = np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])  # tl, bl, tr, br
    t = corners.mean(0)
    _u, _s, vt = np.linalg.svd(corners - t, full_matrices=False)
    B = vt[:2].T  # (3, 2) in-plane axes
    M, *_ = np.linalg.lstsq((corners - t) @ B, uv - uv.mean(0), rcond=None)  # (2, 2)
    return B @ M, t, uv.mean(0)


def _uv_per_metre(corners: np.ndarray, metres_per_unit: float) -> np.ndarray:
    """(2,) chart UV units per metre along u and v: the quad's UV spans over its mean edge lengths."""
    tl, bl, tr, br = corners
    lu = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2 * metres_per_unit
    lv = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2 * metres_per_unit
    return np.array([(settings.COLORCHECKER_MARKER_U_MAX - settings.COLORCHECKER_MARKER_U_MIN) / lu,
                     (settings.COLORCHECKER_MARKER_V_MAX - settings.COLORCHECKER_MARKER_V_MIN) / lv])


def _fit_plane(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(normal, centroid) of the least-squares plane through points."""
    c = xyz.mean(0)
    _u, _s, vt = np.linalg.svd(xyz - c, full_matrices=False)
    return vt[2], c


def measure_card(
    card: Card, records: np.ndarray, metres_per_unit: float, patches,
    refine: bool = True,
) -> List[Dict[str, Any]]:
    """Find the chart face in the points read around a card and measure its patches.

    Sets ``card.face_uv``, ``face_rgb``, ``shift_m`` and ``plane_rms_m``; returns one row per patch
    (``patch``, ``name``, ``n``, ``median`` (3,), ``mad`` (3,), ``saturated``, ``status``).
    """
    from substrata.stratified import ply_rgb, ply_xyz

    s = float(metres_per_unit)
    xyz, rgb = ply_xyz(records), ply_rgb(records).astype(float)
    card.n_read = len(xyz)
    A, t, uv_c = _quad_to_chart(card.corners)
    uv = (xyz - t) @ A + uv_c
    # the face: the plane through the points over the patch grid near the targets' plane, refitted once tighter
    n0, c0 = _fit_plane(card.corners)
    d = np.abs((xyz - c0) @ n0) * s
    grid = (uv >= 0).all(1) & (uv <= 1).all(1)
    sel = grid & (d < 0.005)
    tol = settings.COLOR_CALIBRATION_FACE_TOL_M
    if sel.sum() >= 3:
        for lim in (0.005, 2 * tol):
            n0, c0 = _fit_plane(xyz[sel])
            d = np.abs((xyz - c0) @ n0) * s
            sel = grid & (d < lim)
            if sel.sum() < 3:
                break
    face = d <= tol
    card.plane_rms_m = float(np.sqrt(np.mean(d[grid & face] ** 2))) if (grid & face).any() else float("nan")
    uv, rgb = uv[face], rgb[face]

    centres, pu, pv = _patch_grid(patches)
    per_m = card.uv_per_m = _uv_per_metre(card.corners, s)

    def stats(shift_uv, fraction=settings.COLOR_CALIBRATION_PATCH_FRACTION):
        """Each patch's square (a mask of the face points; ``fraction`` of the pitch) with the grid shifted."""
        q, half = uv - shift_uv, fraction / 2
        return [(np.abs(q[:, 0] - cu) <= half * pu) & (np.abs(q[:, 1] - cv) <= half * pv)
                for cu, cv in centres]

    best = np.zeros(2)
    min_n = settings.COLOR_CALIBRATION_MIN_POINTS
    # the patches scored are fixed beforehand (those with points at the targets' position), so a shift that
    # moves a square from a reconstruction hole onto the uniform gap between patches does not score
    scored = [j for j, m in enumerate(stats(np.zeros(2))) if m.sum() >= min_n]
    if refine and scored:
        step, lim = settings.COLOR_CALIBRATION_REFINE_STEP_M, settings.COLOR_CALIBRATION_REFINE_M
        offs = np.arange(-lim, lim + step / 2, step)
        best_score = np.inf
        for du in offs:
            for dv in offs:
                masks = stats(np.array([du, dv]) * per_m, settings.COLOR_CALIBRATION_REFINE_FRACTION)
                # the spread of the larger squares (a standard deviation: it grows as soon as a square reaches
                # the gaps, which a median-based spread would ignore)
                score = np.mean([rgb[masks[j]].std(0).sum() if masks[j].sum() >= min_n else 1e3
                                 for j in scored])
                if score < best_score - 1e-9 or (abs(score - best_score) <= 1e-9
                                                 and np.hypot(du, dv) < np.hypot(*best)):
                    best_score, best = score, np.array([du, dv])
    card.shift_m = best
    shift_uv = best * per_m
    card.face_uv, card.face_rgb = uv - shift_uv, rgb
    out = []
    for j, (m, p) in enumerate(zip(stats(shift_uv), patches)):
        c = rgb[m]
        n = len(c)
        med = np.median(c, 0) if n else np.full(3, np.nan)
        mad = np.median(np.abs(c - med), 0) if n else np.full(3, np.nan)
        sat = float((c >= settings.COLOR_CALIBRATION_SATURATED).any(1).mean()) if n else float("nan")
        if n < settings.COLOR_CALIBRATION_MIN_POINTS:
            status = "few_points"
        elif sat > settings.COLOR_CALIBRATION_SATURATED_FRACTION:
            status = "saturated"
        else:
            status = "ok"
        out.append(dict(patch=j, name=p[0], n=n, median=med, mad=mad, saturated=sat, status=status))
    return out


# ---------------------------------------------------------------------------
# The plot's calibration
# ---------------------------------------------------------------------------


def _marker_coords(markers: Any) -> Dict[str, np.ndarray]:
    """label -> (3,) coords from an Annotations object, a CSV path or a dict."""
    if isinstance(markers, str):
        from substrata.annotations import Annotations

        markers = Annotations(markers, orig_coords_only=True)
    if hasattr(markers, "data") and isinstance(markers.data, dict):
        return {str(getattr(a, "label", None) or k): np.asarray(a.coords, float).reshape(3)
                for k, a in markers.data.items() if a.coords is not None}
    return {str(k): np.asarray(v[0] if np.ndim(v) == 2 else v, float).reshape(3) for k, v in markers.items()}


class ColorCalibration:
    """A plot's colour correction from its ColorChecker cards (module docstring).

    Args:
        ply_path: The plot's full-resolution PLY (stratified or not).
        markers: The targets in the PLY's frame: an Annotations object (original coordinates), a markers CSV
            path or a ``label -> coords`` dict.
        metres_per_unit: Metres per PLY unit (:func:`substrata.frames.metres_per_unit`).
        cards: Rows ``[tl, bl, tr, br]`` or ``[tl, bl, tr, br, name]`` of target labels.
        exclude: Cards to leave out: 0-based indices or names.
        model: Correction model (:data:`MODELS`).
        refine: Refine each card's patch grid position.
        world_transform: The project's 4x4 world transform (only for reporting card positions).
        progress: Show progress.

    After :meth:`run`: ``cards`` (:class:`Card`), ``table`` (one row per card and patch), ``correction``,
    ``stats`` and ``comparison`` (every model's errors).
    """

    def __init__(
        self,
        ply_path: str,
        markers: Any,
        metres_per_unit: float,
        cards: Sequence[Sequence[str]] = settings.RGL_COLOR_CALIBRATIONS,
        exclude: Iterable[Union[int, str]] = (),
        model: str = settings.COLOR_CALIBRATION_MODEL,
        refine: bool = True,
        world_transform: Optional[np.ndarray] = None,
        patches=settings.COLORCHECKER_CLASSIC_PATCHES,
        progress: bool = True,
    ) -> None:
        _space(model)
        if not metres_per_unit or metres_per_unit <= 0:
            raise ValueError("metres_per_unit must be positive")
        self.ply_path = ply_path
        self.metres_per_unit = float(metres_per_unit)
        self.model, self.refine, self.progress = model, refine, progress
        self.patches = list(patches)
        self.world_transform = None if world_transform is None else np.asarray(world_transform, float)
        coords = _marker_coords(markers)
        self.cards: List[Card] = []
        for i, row in enumerate(cards):
            if len(row) not in (4, 5):
                raise ValueError("each card row needs 4 target labels and an optional name")
            labels = tuple(str(x) for x in row[:4])
            name = str(row[4]) if len(row) == 5 else f"card {i}"
            corners = np.array([coords[l] for l in labels]) if all(l in coords for l in labels) else None
            self.cards.append(Card(name=name, labels=labels, corners=corners))
        for e in exclude:
            hits = [i for i, c in enumerate(self.cards) if (isinstance(e, (int, np.integer)) and i == e)
                    or (isinstance(e, str) and (c.name == e or (e.isdigit() and i == int(e))))]
            if not hits:
                raise ValueError(f"exclude: no card {e!r} (cards: "
                                 f"{', '.join(f'{i} {c.name}' for i, c in enumerate(self.cards))})")
            for i in hits:
                self.cards[i].excluded = True
        self.table = None
        self.correction: Optional[Dict[str, Any]] = None
        self.stats: Dict[str, Any] = {}
        self.comparison = None

    @classmethod
    def from_project(cls, init: Any, ply_path: Optional[str] = None, markers: Any = None,
                     **kwargs) -> "ColorCalibration":
        """From a :class:`~substrata.initializer.ProjectInitializer` (not initialized): its full-resolution
        PLY, markers file, metres per unit and world transform."""
        from substrata.frames import metres_per_unit

        ply = ply_path or getattr(init, "ply_full_path", None) or init.ply_filepath
        if not ply:
            raise ValueError("no PLY: give ply_path or set ply in the project YAML")
        mk = markers or getattr(init, "markers_filepath", None)
        if not mk:
            raise ValueError("no markers: give markers or set markers in the project YAML")
        mpu = metres_per_unit(init.world_transform, getattr(init, "scale_factor", None))
        if not mpu:
            raise ValueError("unknown scale: the project needs a world_transform or a scale_factor")
        return cls(ply, mk, mpu, world_transform=init.world_transform, **kwargs)

    # -- run -------------------------------------------------------------------------------------------------

    def run(self) -> "ColorCalibration":
        """Read and measure the cards, fit the correction and evaluate it."""
        import pandas as pd

        usable = [c for c in self.cards if c.usable]
        margin = settings.COLOR_CALIBRATION_BOX_MARGIN_M / self.metres_per_unit
        records = read_boxes(self.ply_path, [c.box(margin) for c in usable], progress=self.progress)
        refs = np.array([p[3:6] for p in self.patches], float)
        rows = []
        for i, card in enumerate(self.cards):
            if card.usable:
                rec = records[usable.index(card)]
                if self.world_transform is not None:
                    card.centre_world = (self.world_transform @ np.r_[card.corners.mean(0), 1.0])[:3]
                patch_rows = measure_card(card, rec, self.metres_per_unit, self.patches, refine=self.refine)
            else:
                patch_rows = [dict(patch=j, name=p[0], n=0, median=np.full(3, np.nan), mad=np.full(3, np.nan),
                                   saturated=np.nan, status="no_card") for j, p in enumerate(self.patches)]
            for r in patch_rows:
                rows.append(dict(card=i, card_name=card.name, patch=r["patch"], name=r["name"], n=r["n"],
                                 meas_r=r["median"][0], meas_g=r["median"][1], meas_b=r["median"][2],
                                 mad=float(np.nanmax(r["mad"])) if np.isfinite(r["mad"]).any() else np.nan,
                                 saturated=r["saturated"], status=r["status"],
                                 ref_r=refs[r["patch"], 0], ref_g=refs[r["patch"], 1], ref_b=refs[r["patch"], 2]))
        self.table = pd.DataFrame(rows)
        self._fit()
        return self

    def _arrays(self, mask=None):
        t = self.table if mask is None else self.table[mask]
        return (t[["meas_r", "meas_g", "meas_b"]].to_numpy(float),
                t[["ref_r", "ref_g", "ref_b"]].to_numpy(float), t["card"].to_numpy())

    def _fit(self) -> None:
        import pandas as pd

        t = self.table
        ok = (t["status"] == "ok").to_numpy()
        n_cards = len(np.unique(t.loc[ok, "card"]))
        if ok.sum() < 6:
            logger.warning("Colour calibration: only %d usable patches; no correction fitted", int(ok.sum()))
            self.correction = None
            self.stats = dict(n_patches=int(ok.sum()), n_cards=n_cards)
            return
        X, Y, cards = self._arrays(ok)
        comp = []
        for model in MODELS:
            corr, w = fit_correction_robust(X, Y, model)
            fit_de = delta_e(apply_correction(X, corr), Y)
            out_de = np.full(len(X), np.nan)
            if n_cards >= 2:
                for k in np.unique(cards):
                    m = cards == k
                    c_k, _ = fit_correction_robust(X[~m], Y[~m], model)
                    out_de[m] = delta_e(apply_correction(X[m], c_k), Y[m])
            comp.append(dict(model=model, de_fit=float(np.mean(fit_de)), de_fit_median=float(np.median(fit_de)),
                             de_card_out=float(np.nanmean(out_de)) if n_cards >= 2 else np.nan,
                             de_card_out_max=float(np.nanmax(out_de)) if n_cards >= 2 else np.nan))
            if model == self.model:
                self.correction = corr
                weights, de_after, de_out = w, fit_de, out_de
        self.comparison = pd.DataFrame(comp)
        X_all, Y_all, _ = self._arrays()
        valid = np.isfinite(X_all).all(1)
        t["de_before"] = np.where(valid, delta_e(np.nan_to_num(X_all), Y_all), np.nan)
        corrected = np.full_like(X_all, np.nan)
        corrected[valid] = apply_correction(X_all[valid], self.correction)
        t[["corr_r", "corr_g", "corr_b"]] = corrected
        t["de_after"] = np.where(valid, delta_e(np.nan_to_num(corrected), Y_all), np.nan)
        t["weight"] = np.nan
        t.loc[ok, "weight"] = weights
        t["de_card_out"] = np.nan
        t.loc[ok, "de_card_out"] = de_out
        # a card the others predict far worse than each other (its leave-one-card-out ΔE00 more than
        # INCONSISTENT_FACTOR times the median of the other cards'): flagged, not dropped (the user decides)
        inconsistent = []
        if n_cards >= 3:
            per_card = t.loc[ok].groupby("card")["de_card_out"].mean()
            for k, v in per_card.items():
                rest = per_card.drop(k)
                if v > settings.COLOR_CALIBRATION_INCONSISTENT_FACTOR * rest.median():
                    inconsistent.append(self.cards[int(k)].name)
        neutral = t["name"].isin(["white", "neutral 8", "neutral 6.5", "neutral 5", "neutral 3.5", "black"]) & ok
        lab = srgb_to_lab(t.loc[neutral, ["corr_r", "corr_g", "corr_b"]].to_numpy(float))
        self.stats = dict(
            model=self.model, n_cards=n_cards, n_patches=int(ok.sum()), n_patches_total=len(t),
            de_before=float(t.loc[ok, "de_before"].mean()), de_after=float(t.loc[ok, "de_after"].mean()),
            de_card_out=float(np.nanmean(de_out)) if n_cards >= 2 else None,
            grey_chroma=float(np.mean(np.hypot(lab[:, 1], lab[:, 2]))) if len(lab) else None,
            downweighted=int((weights < 1).sum()), inconsistent_cards=inconsistent,
        )

    # -- outputs ---------------------------------------------------------------------------------------------

    def yaml_entry(self) -> Optional[Dict[str, Any]]:
        """The project YAML ``color_correction`` mapping (correction and fit summary), or None."""
        if self.correction is None:
            return None
        s = self.stats
        out = {"model": self.correction["model"],
               "matrix": np.round(self.correction["matrix"], 6).tolist(),
               "offset": np.round(self.correction["offset"], 6).tolist(),
               "fit_cards": int(s["n_cards"]),
               "fit_patches": f"{s['n_patches']}/{s['n_patches_total']}",
               "fit_de00_before": round(s["de_before"], 2),
               "fit_de00": round(s["de_after"], 2)}
        if s.get("de_card_out") is not None:
            out["fit_de00_card_out"] = round(s["de_card_out"], 2)
        return out

    def summary(self) -> str:
        """A few lines: cards, patches and ΔE00 before/after/leave-one-card-out."""
        if self.table is None:
            return "ColorCalibration (not run)"
        lines = []
        for i, c in enumerate(self.cards):
            t = self.table[self.table["card"] == i]
            if not c.usable:
                lines.append(f"  {c.name}: {'excluded' if c.excluded else 'missing targets'}")
                continue
            ok = t["status"] == "ok"
            lines.append(f"  {c.name}: {c.n_read:,} points read, {len(c.face_uv):,} on the face, "
                         f"{int(ok.sum())}/{len(t)} patches, shift {c.shift_m[0] * 1000:+.1f}/"
                         f"{c.shift_m[1] * 1000:+.1f} mm, ΔE00 {t.loc[ok, 'de_before'].mean():.1f} -> "
                         f"{t.loc[ok, 'de_after'].mean():.1f}")
        s = self.stats
        if self.correction is None:
            lines.append("  no correction (too few usable patches)")
        else:
            out = f", leave-one-card-out {s['de_card_out']:.1f}" if s.get("de_card_out") is not None else ""
            lines.append(f"  {s['model']}: ΔE00 {s['de_before']:.1f} -> {s['de_after']:.1f}{out} "
                         f"({s['n_patches']} patches, {s['n_cards']} cards, {s['downweighted']} down-weighted)")
            if s.get("inconsistent_cards"):
                lines.append(f"  check: {', '.join(s['inconsistent_cards'])} disagree(s) with the other cards "
                             "(leave-one-card-out error over twice theirs); --exclude-card to leave out")
        return "\n".join(lines)

    def preview_points(self, n: int = settings.COLOR_CALIBRATION_PREVIEW_POINTS):
        """(xyz world, rgb) of a uniform sample of the cloud (a stratified PLY's prefix), or None."""
        from substrata import stratified as st

        if not st.is_stratified(self.ply_path):
            return None
        lp = st.StratifiedPly(self.ply_path)
        rec = lp.read_prefix(min(n, lp.n))
        xyz = st.ply_xyz(rec)
        if self.world_transform is not None:
            xyz = xyz @ self.world_transform[:3, :3].T + self.world_transform[:3, 3]
        return xyz, st.ply_rgb(rec)

    def save_pdf(self, filepath: str, preview: bool = True) -> None:
        """QC PDF: summary, before/after preview of the plot (stratified PLY) and one page per card."""
        from substrata import visualizations  # lazy: figures only

        visualizations.save_color_calibration_pdf(self, filepath, preview=preview)
