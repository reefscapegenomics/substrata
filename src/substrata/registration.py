"""Registration of two reconstructions of the same reef (``substrata align``).

Made for repeat surveys, where the reef changes between timepoints, the surveyed
areas differ, colours are not comparable, and scale and orientation are arbitrary.
:func:`register_surfaces` fits a similarity transform in four steps:

1. **Level**: each cloud is turned so that up (from its cameras) is +z and scaled to
   metres with the best scale known (scale bars). Both are only starting hints.
2. **Relief search**: both clouds become maps of the relief that is left after
   removing the smoothed surface, and the maps are compared over all headings, shifts
   and a wide range of scales (masked normalised cross-correlation, by FFT).
3. **Coarse fits**: the best placements are each refined by ICP and scored by the
   share of the surface that matches, so a wrong placement that correlates by chance
   is dropped.
4. **Fine fit**: point-to-plane ICP with Tukey weights, which leaves out changed areas.

The result carries its own confidence (:attr:`RegistrationResult.score`): the ICP
fitness is no use for that, as a cloud metres off still has a neighbour everywhere.

Computation only: figures are in :mod:`substrata.visualizations`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from substrata import settings
from substrata.frames import uniform_scale
from substrata.logging import logger

__all__ = [
    "RegistrationResult",
    "ResidualShifts",
    "register_surfaces",
    "refine_registration",
    "residual_shifts",
    "sample_ply_points",
    "camera_up_vector",
]


# --------------------------------------------------------------------- results
@dataclass
class ResidualShifts:
    """What a single transform leaves over, patch by patch (bent models).

    Attributes:
        centres: (N, 3) patch centres, in target units and frame.
        shifts: (N, 3) shift that would still bring the source patch onto the
            target, in target units and frame.
        rms_m: RMS length of the shifts (m).
        unexplained_m: RMS left when each patch's shift is predicted from the
            patches around it (m). Well below ``rms_m``: the shifts vary smoothly,
            as a bend does. About equal: local change or noise.
    """

    centres: np.ndarray
    shifts: np.ndarray
    rms_m: float
    unexplained_m: float


@dataclass
class RegistrationResult:
    """A fitted source -> target transform and how far to trust it.

    Attributes:
        transform: 4x4 similarity transform, source coords -> target coords.
        score: 0-1, share of the surface that matches at the coarse stage, lowered
            when either cloud is little covered. None after a refinement only.
        distinctness: Correlation score of the best placement over that of the next
            best one (1 = not distinct). None after a refinement only.
        surface_match: Share of the overlapping source surface within
            ``settings.ALIGN_MATCH_M`` of the target, with agreeing normals.
        overlap: Share of the source that has target surface near it.
        scale: Source -> target scale.
        scale_vs_hint: Fitted scale over the scale expected from the hints.
        seconds: Run time.
        shifts: :class:`ResidualShifts`, or None when there were too few patches.
    """

    transform: np.ndarray
    surface_match: float
    overlap: float
    scale: float
    scale_vs_hint: float
    score: Optional[float] = None
    distinctness: Optional[float] = None
    seconds: float = 0.0
    shifts: Optional[ResidualShifts] = field(default=None, repr=False)

    @property
    def is_reliable(self) -> bool:
        """False when the fit is most likely wrong and should not be stored."""
        if self.score is not None:
            return self.score >= settings.ALIGN_MIN_SCORE
        return self.surface_match >= settings.ALIGN_MIN_REFINED_MATCH

    def metrics(self) -> Dict[str, Any]:
        """The numbers to print or report."""
        out: Dict[str, Any] = {}
        if self.score is not None:
            out["score"] = self.score
            out["distinctness"] = self.distinctness
        out["surface_match"] = self.surface_match
        out["overlap"] = self.overlap
        out["scale_vs_hint"] = self.scale_vs_hint
        if self.shifts is not None:
            out["residual_shift_rms_m"] = self.shifts.rms_m
            out["residual_shift_unexplained_m"] = self.shifts.unexplained_m
        out["seconds"] = self.seconds
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Everything as plain values (for JSON), see :meth:`from_dict`."""
        out = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("transform", "shifts")
        }
        out = {k: None if v is None else float(v) for k, v in out.items()}
        out["transform"] = np.asarray(self.transform, dtype=float).tolist()
        out["shifts"] = None
        if self.shifts is not None:
            out["shifts"] = {
                "centres": np.asarray(self.shifts.centres, dtype=float).tolist(),
                "shifts": np.asarray(self.shifts.shifts, dtype=float).tolist(),
                "rms_m": float(self.shifts.rms_m),
                "unexplained_m": float(self.shifts.unexplained_m),
            }
        return out

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "RegistrationResult":
        """The result that :meth:`to_dict` wrote."""
        values = dict(values)
        values["transform"] = np.asarray(values["transform"], dtype=float)
        shifts = values.get("shifts")
        if shifts is not None:
            values["shifts"] = ResidualShifts(
                np.asarray(shifts["centres"], dtype=float),
                np.asarray(shifts["shifts"], dtype=float),
                shifts["rms_m"],
                shifts["unexplained_m"],
            )
        return cls(**values)


# ---------------------------------------------------------------------- inputs
def sample_ply_points(
    path: str, max_points: int = settings.ALIGN_POINTS
) -> np.ndarray:
    """An even sample of a PLY's points, in random order.

    A stratified PLY is read up to the last complete round within ``max_points``
    (a short read, however large the file). Any other PLY is read through once,
    taking every k-th record.

    Args:
        path: Binary PLY.
        max_points: Most points to return.

    Returns:
        (N, 3) float64 coordinates.
    """
    from substrata.stratified import (
        StratifiedPly,
        is_stratified,
        open_ply_records,
        ply_xyz,
        read_ply_header,
    )

    if is_stratified(path):
        ply = StratifiedPly(path)
        records = ply.read_prefix(ply.prefix_for_budget(max_points))
    else:
        mapped = open_ply_records(read_ply_header(path))
        step = max(1, int(np.ceil(len(mapped) / max_points)))
        block = step * max(1, 4_000_000 // step)
        records = np.concatenate(
            [np.array(mapped[i:i + block:step]) for i in range(0, len(mapped), block)]
        )
    xyz = np.asarray(ply_xyz(records), dtype=float)
    xyz = xyz[np.isfinite(xyz).all(1)]
    # a stratified round is stored cluster by cluster: shuffle, so that the first n
    # points are an even sample as well
    order = np.random.default_rng(0).permutation(len(xyz))[:max_points]
    return xyz[order]


def camera_up_vector(cams_meta_json: str) -> Optional[np.ndarray]:
    """Up in a model's own frame: the median direction opposite to the cameras' view.

    Within about 25 degrees between surveys of one plot, which is close enough to
    start from.

    Args:
        cams_meta_json: The project's ``<id>.meta.json``.

    Returns:
        Unit vector, or None when no camera has a pose.
    """
    with open(cams_meta_json) as f:
        cams = json.load(f).get("cameras", {})
    back = [
        -np.asarray(c["transform"], dtype=float)[:3, 2]
        for c in cams.values()
        if c.get("transform") is not None and c.get("center") is not None
    ]
    if not back:
        return None
    v = np.asarray(back)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    up = np.median(v, axis=0)
    norm = np.linalg.norm(up)
    return up / norm if norm > 1e-6 else None


# -------------------------------------------------------------------- geometry
def _apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


def _rotation_to_z(up: np.ndarray) -> np.ndarray:
    """The smallest rotation that turns ``up`` to +z."""
    u = np.asarray(up, dtype=float) / np.linalg.norm(up)
    if u[2] < -0.9999:
        return np.diag([1.0, -1.0, -1.0])
    v = np.array([u[1], -u[0], 0.0])  # u x z
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + u[2])


def _plane_normal(p: np.ndarray) -> np.ndarray:
    q = p[:50_000] - p[:50_000].mean(0)
    return np.linalg.eigh(q.T @ q)[1][:, 0]


def _level(p: np.ndarray, up: np.ndarray, scale: float):
    """(4x4, points): up is +z, in metres, centred on the median."""
    M = np.eye(4)
    M[:3, :3] = scale * _rotation_to_z(up)
    x = _apply(M, p)
    c = np.median(x, axis=0)
    M[:3, 3] = -c
    return M, x - c


class _Surface:
    """Thinned points with normals and, for a target, a search tree."""

    def __init__(self, p, voxel, cap=None, tree=False):
        import open3d as o3d  # lazy: only here

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
        pcd = pcd.voxel_down_sample(voxel)
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30)
        )
        self.p, self.n = np.asarray(pcd.points), np.asarray(pcd.normals)
        if cap and len(self.p) > cap:
            k = np.random.default_rng(0).choice(len(self.p), cap, replace=False)
            self.p, self.n = self.p[k], self.n[k]
        self.tree = None
        if tree:
            from scipy.spatial import cKDTree

            self.tree = cKDTree(self.p)

    def scaled(self, s: float) -> "_Surface":
        """The same surface with its points multiplied by ``s`` (no tree)."""
        out = object.__new__(_Surface)
        out.p, out.n, out.tree = self.p * s, self.n, None
        return out


# --------------------------------------------------------------- relief search
def _blur(a, sigma):
    import torch
    import torch.nn.functional as F

    r = max(1, int(3 * sigma + 0.5))
    k = torch.exp(-torch.arange(-r, r + 1, device=a.device).float() ** 2 / 2 / sigma**2)
    k = k / k.sum()
    a = F.conv2d(a[:, None], k[None, None, None], padding=(0, r))
    return F.conv2d(a, k[None, None, :, None], padding=(r, 0))[:, 0]


def _relief(x, cell, n):
    """(relief, mask) maps of (B, N, 3) points: height minus its local mean."""
    import torch

    B = x.shape[0]
    ij = torch.floor(x[..., :2] / cell).long() + n // 2
    ok = ((ij >= 0) & (ij < n)).all(-1)
    offset = torch.arange(B, device=x.device)[:, None] * n * n
    idx = (ij[..., 1] * n + ij[..., 0] + offset)[ok]
    z = x[..., 2][ok]
    total = torch.zeros(B * n * n, device=x.device)
    count = torch.zeros_like(total)
    total.index_add_(0, idx, z)
    count.index_add_(0, idx, torch.ones_like(z))
    mask = (count > 0).float().view(B, n, n)
    h = (total / count.clamp(min=1)).view(B, n, n)
    sigma = settings.ALIGN_RELIEF_SIGMA_M / cell
    mean = _blur(h * mask, sigma) / _blur(mask, sigma).clamp(min=1e-3)
    clip = settings.ALIGN_RELIEF_CLIP_M
    return (h - mean).clamp(-clip, clip) * mask, mask


def _masked_ncc(a, ma, b, mb):
    """Normalised cross-correlation of maps ``a`` with ``b`` over the shared cells.

    Returns (ncc, shared cells) per shift, as in Padfield (2012).
    """
    import torch

    size = b.shape[-2:]

    def fft(t):
        return torch.fft.rfft2(t)

    def inv(t):
        return torch.fft.irfft2(t, s=size)

    A, A2, M = fft(a).conj(), fft(a * a).conj(), fft(ma).conj()
    B, B2, N = fft(b), fft(b * b), fft(mb)
    n = inv(N * M).clamp(min=1)
    sa, sb = inv(N * A), inv(B * M)
    cov = inv(B * A) - sa * sb / n
    var_b = (inv(B2 * M) - sb**2 / n).clamp(min=1e-6)
    var_a = (inv(N * A2) - sa**2 / n).clamp(min=1e-6)
    return cov / (var_a * var_b).sqrt(), n


@dataclass
class _Placement:
    z: float  # correlation times the root of the shared cells
    yaw: float  # degrees
    scale: float
    x: float  # metres
    y: float
    ncc: float


def _search(xa, xb, scales, cell, n_max, yaw_step, topk, points, device):
    """Best distinct placements of ``xa`` on ``xb`` (levelled, metres).

    A GPU without enough free memory (other programs use it too) gets smaller
    batches, then the CPU takes over. The memory is given back afterwards.
    """
    import torch

    args = (xa, xb, scales, cell, n_max, yaw_step, topk, points)
    if device == "cpu":
        return _search_on(*args, device, 1)
    for divide in (1, 4, 16):
        try:
            return _search_on(*args, device, divide)
        except torch.cuda.OutOfMemoryError:
            pass
        finally:
            torch.cuda.empty_cache()
    logger.warning("align: the GPU is full; searching on the CPU (slower)")
    return _search_on(*args, "cpu", 1)


def _search_on(xa, xb, scales, cell, n_max, yaw_step, topk, points, device, divide):
    import torch

    a = torch.tensor(xa[:points], dtype=torch.float32, device=device)
    b = torch.tensor(xb[:points], dtype=torch.float32, device=device)
    # the map must hold both plots side by side, else shifts wrap around
    span = 2 * float(
        np.percentile(np.hypot(*xb[:points, :2].T), 99)
        + np.percentile(np.hypot(*xa[:points, :2].T), 99)
    )
    n = int(np.clip(64 * np.ceil(span / cell / 64), 128, n_max))
    rb, mb = _relief(b[None], cell, n)
    _, ma0 = _relief(a[None], cell, n)
    min_shared = settings.ALIGN_MIN_OVERLAP * min(float(mb.sum()), float(ma0.sum()))
    yaws = np.arange(0, 360, yaw_step)
    batch = max(1, int(12 * (640 / n) ** 2) // divide)
    found: List[_Placement] = []
    for s in scales:
        for i in range(0, len(yaws), batch):
            y = torch.tensor(
                np.radians(yaws[i:i + batch]), dtype=torch.float32, device=device
            )
            c, sn = (y.cos() * s)[:, None], (y.sin() * s)[:, None]
            x = torch.stack(
                [
                    c * a[:, 0] - sn * a[:, 1],
                    sn * a[:, 0] + c * a[:, 1],
                    (a[:, 2] * s).expand(len(y), -1),
                ],
                -1,
            )
            q, shared = _masked_ncc(*_relief(x, cell, n), rb, mb)
            z = torch.where(shared > min_shared, q * shared.sqrt(), 0 * q).flatten(1)
            best, at = z.max(1)
            ncc = q.flatten(1).gather(1, at[:, None])[:, 0]
            for j, (v, k, r) in enumerate(
                zip(best.tolist(), at.tolist(), ncc.tolist())
            ):
                tx, ty = (
                    ((t + n // 2) % n - n // 2) * cell for t in (k % n, k // n)
                )
                found.append(_Placement(v, float(yaws[i + j]), float(s), tx, ty, r))
    found.sort(key=lambda f: -f.z)
    out: List[_Placement] = []
    for f in found:
        if all(
            abs((f.yaw - o.yaw + 180) % 360 - 180) > 7
            or np.hypot(f.x - o.x, f.y - o.y) > 1.5
            for o in out
        ):
            out.append(f)
        if len(out) == topk:
            break
    return out


def _placement_transform(f: _Placement, xa, xb) -> np.ndarray:
    """4x4 of a placement; its height is the median offset where the plots overlap."""
    from scipy.spatial import cKDTree

    a = np.radians(f.yaw)
    T = np.eye(4)
    T[:3, :3] = f.scale * np.array(
        [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    )
    T[:2, 3] = f.x, f.y
    p = _apply(T, xa[:20_000])
    d, i = cKDTree(xb[:100_000, :2]).query(p[:, :2])
    near = d < 0.15
    if near.any():
        T[2, 3] = np.median(xb[i[near], 2] - p[near, 2])
    return T


# ------------------------------------------------------------------------- ICP
def _icp(T, src, dst, radii, iters, fit_scale=True, min_pairs=300):
    """Point-to-plane ICP over shrinking radii, Tukey weights, optional scale.

    Returns (transform, True), or (last transform, False) when too little of the
    surfaces corresponds.
    """
    T = np.array(T, dtype=float)
    for r in radii:
        for _ in range(iters):
            y = _apply(T, src.p)
            d, i = dst.tree.query(y, distance_upper_bound=r, workers=2)
            w = np.isfinite(d)
            if w.sum() < min_pairs:
                return T, False
            R = T[:3, :3] / uniform_scale(T)
            w[w] &= np.abs(((src.n[w] @ R.T) * dst.n[i[w]]).sum(1)) > 0.7
            if w.sum() < min_pairs:
                return T, False
            y, q, n = y[w], dst.p[i[w]], dst.n[i[w]]
            c = y.mean(0)
            yc = y - c
            e = ((q - y) * n).sum(1)
            sg = 3 * max(1.4826 * np.median(np.abs(e)), 0.004)
            W = np.clip(1 - (e / sg) ** 2, 0, None) ** 2
            J = np.c_[np.cross(yc, n), n, (yc * n).sum(1)]
            if not fit_scale:
                J = J[:, :6]
            H = (J * W[:, None]).T @ J
            H += 1e-9 * np.trace(H) * np.eye(len(H))
            u = np.linalg.solve(H, (J * W[:, None]).T @ e)
            angle = np.linalg.norm(u[:3])
            s = 1 + (u[6] if fit_scale else 0.0)
            dR = np.eye(3)
            if angle > 1e-12:
                k = u[:3] / angle
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                dR = dR + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
            D = np.eye(4)
            D[:3, :3] = s * dR
            D[:3, 3] = c + u[3:6] - s * dR @ c
            T = D @ T
            if angle * 10 + np.linalg.norm(u[3:6]) + abs(s - 1) * 10 < r * 0.004:
                break
    return T, True


def _surface_match(T, src, dst, within, near) -> Tuple[float, float]:
    """(share of the overlapping source that matches, share that overlaps)."""
    d, i = dst.tree.query(_apply(T, src.p), distance_upper_bound=near, workers=2)
    w = np.isfinite(d)
    if w.sum() < 200:
        return 0.0, 0.0
    R = T[:3, :3] / uniform_scale(T)
    same = np.abs(((src.n[w] @ R.T) * dst.n[i[w]]).sum(1)) > 0.8
    return float(((d[w] < within) & same).mean()), float(w.mean())


def _patch_shifts(T, src, dst, size, reach=0.15, min_points=400):
    """Per patch of ``size`` m, the shift still needed after ``T`` (metres)."""
    y = _apply(T, src.p)
    nrm = src.n @ (T[:3, :3] / uniform_scale(T)).T
    keys, inverse = np.unique(
        np.floor(y[:, :2] / size).astype(int), axis=0, return_inverse=True
    )
    inverse = inverse.ravel()
    centres, shifts = [], []
    for k in range(len(keys)):
        s = inverse == k
        if s.sum() < min_points:
            continue
        yy, nn, u = y[s], nrm[s], np.zeros(3)
        for _ in range(20):
            d, i = dst.tree.query(yy + u, distance_upper_bound=reach)
            w = np.isfinite(d)
            w[w] &= np.abs((nn[w] * dst.n[i[w]]).sum(1)) > 0.75
            if w.sum() < 0.6 * min_points:
                break
            n = dst.n[i[w]]
            e = ((dst.p[i[w]] - yy[w] - u) * n).sum(1)
            sg = 3 * max(1.4826 * np.median(np.abs(e)), 0.004)
            W = np.clip(1 - (e / sg) ** 2, 0, None) ** 2
            H = (n * W[:, None]).T @ n
            ev = np.linalg.eigvalsh(H)
            if ev[0] < 0.03 * ev[2]:  # flat: the shift along it is undetermined
                break
            du = np.linalg.solve(H, (n * W[:, None]).T @ e)
            u = u + du
            if np.linalg.norm(du) < 5e-4:
                if np.linalg.norm(u) < 2 * reach:
                    centres.append(yy.mean(0))
                    shifts.append(u)
                break
    return np.array(centres).reshape(-1, 3), np.array(shifts).reshape(-1, 3)


def _shift_summary(T, src, dst, M_dst) -> Optional[ResidualShifts]:
    size = settings.ALIGN_PATCH_M
    C, U = _patch_shifts(T, src, dst, size)
    if len(U) < 8:
        return None
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    K = np.exp(-((D / size) ** 2) / 2)
    np.fill_diagonal(K, 0)
    around = K @ U / np.maximum(K.sum(1, keepdims=True), 1e-9)

    def rms(v):
        return float(np.sqrt((v**2).sum(1).mean()))

    back = np.linalg.inv(M_dst)
    return ResidualShifts(_apply(back, C), U @ back[:3, :3].T, rms(U), rms(U - around))


# ------------------------------------------------------------------ public fits
def _fine_fit(T, xa, xb, Ma, Mb, voxel, fit_scale, radii):
    """(raw transform, levelled transform, src, dst, ok) of the last ICP stage."""
    s = uniform_scale(T)  # thin the source in target metres
    src = _Surface(xa * s, voxel, cap=60_000).scaled(1 / s)
    dst = _Surface(xb, voxel, tree=True)
    T, ok = _icp(T, src, dst, radii, 20, fit_scale)
    return np.linalg.inv(Mb) @ T @ Ma, T, src, dst, ok


def _result(raw, T, src, dst, Mb, hint, t0, **extra) -> RegistrationResult:
    match, overlap = _surface_match(T, src, dst, settings.ALIGN_MATCH_M, 0.3)
    return RegistrationResult(
        transform=raw,
        surface_match=match,
        overlap=overlap,
        scale=uniform_scale(raw),
        scale_vs_hint=uniform_scale(raw) / hint,
        seconds=time.time() - t0,
        shifts=_shift_summary(T, src, dst, Mb),
        **extra,
    )


def _device(device: Optional[str]) -> str:
    import torch  # lazy

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _target_metres(dst: np.ndarray, dst_scale: Optional[float]) -> float:
    if dst_scale:
        return float(dst_scale)
    extent = float(np.ptp(np.percentile(dst, [1, 99], axis=0), axis=0).max())
    logger.warning(
        "align: the target has no known scale; its longest side is taken to be "
        "%g m. Distances in metres are approximate.",
        settings.ALIGN_ASSUMED_LENGTH_M,
    )
    return settings.ALIGN_ASSUMED_LENGTH_M / extent


def register_surfaces(
    src: np.ndarray,
    dst: np.ndarray,
    src_up: Optional[np.ndarray] = None,
    dst_up: Optional[np.ndarray] = None,
    src_scale: Optional[float] = None,
    dst_scale: Optional[float] = None,
    fit_scale: bool = True,
    voxel_m: float = settings.ALIGN_VOXEL_M,
    device: Optional[str] = None,
) -> RegistrationResult:
    """Fit the similarity transform that puts ``src`` on ``dst``, from any start.

    Args:
        src: (N, 3) source points: an even sample in random order (see
            :func:`sample_ply_points`), 1-2 million for a plot of some 100 m2.
        dst: (M, 3) target points, likewise.
        src_up: Up in the source frame (:func:`camera_up_vector`); without it the
            normal of the cloud's plane is tried both ways round.
        dst_up: Up in the target frame, likewise.
        src_scale: Metres per source unit, as far as known. Only a hint: scales
            from a quarter to four times it are searched.
        dst_scale: Metres per target unit. This one defines the metres of all
            distances here.
        fit_scale: False for a rigid transform (both clouds in the same units).
        voxel_m: Point spacing of the final fit (m).
        device: Torch device of the relief search (default: the GPU if there is one).

    Returns:
        RegistrationResult. Check ``is_reliable`` before using the transform.

    Raises:
        ValueError: If a cloud has too few points.
    """
    t0 = time.time()
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if min(len(src), len(dst)) < 1000:
        raise ValueError("too few points to register")
    device = _device(device)
    mb = _target_metres(dst, dst_scale)
    if not fit_scale:
        ma = mb
    elif src_scale:
        ma = float(src_scale)
    else:  # as long as the target
        length = [np.ptp(np.percentile(p, [1, 99], axis=0), axis=0).max()
                  for p in (src, dst)]
        ma = mb * float(length[1] / length[0])
    Mb, xb = _level(dst, _plane_normal(dst) if dst_up is None else dst_up, mb)
    if src_up is None or dst_up is None:
        n = _plane_normal(src) if src_up is None else np.asarray(src_up)
        ups: Sequence[np.ndarray] = (n, -n)
    else:
        ups = (np.asarray(src_up),)

    # placements, for each possible up of the source
    lo, hi = settings.ALIGN_SCALE_RANGE
    steps = int(np.ceil(np.log(hi / lo) / 0.05)) + 1  # 5 % apart
    wide = np.geomspace(lo, hi, steps) if fit_scale else [1.0]
    levelled, options, distinct = [], [], []
    for k, up in enumerate(ups):
        Ma, xa = _level(src, up, ma)
        levelled.append((Ma, xa))
        w = _search(xa, xb, wide, 0.25, 640, 4.0, 6, 80_000, device)
        distinct += [f.z for f in w[:2]]
        start = [1.0]
        for f in w[:3]:
            if all(abs(np.log(f.scale / s)) > 0.08 for s in start):
                start.append(f.scale)
        if len(w) > 1 and w[0].z > 1.5 * w[1].z:
            start = [w[0].scale]
        for s in start:
            near = [s * f for f in (0.95, 1, 1.05)] if fit_scale else [1.0]
            options += [
                (f, k)
                for f in _search(xa, xb, near, 0.15, 1024, 2.5, 4, 200_000, device)
            ]
    distinct.sort(reverse=True)
    options.sort(key=lambda o: -o[0].z)
    options = options[:8]

    # coarse fit of each, scored by how much of both surfaces it explains
    coarse_dst = _Surface(xb, 0.12, tree=True)
    coarse_src: Dict[int, _Surface] = {}
    fits = []
    from scipy.spatial import cKDTree

    for rank, (f, k) in enumerate(options):
        Ma, xa = levelled[k]
        if k not in coarse_src:
            coarse_src[k] = _Surface(xa, 0.12, cap=12_000)
        s = coarse_src[k]
        T, ok = _icp(_placement_transform(f, xa, xb), s, coarse_dst, (1.0, 0.5, 0.25),
                     10, fit_scale)
        match, overlap = _surface_match(T, s, coarse_dst, 0.08, 0.4)
        drift = uniform_scale(T) / f.scale
        score = 0.0
        if ok and 0.7 < drift < 1.4:
            # the target's covered share too, so that a shrunken source cannot win
            d, _ = cKDTree(_apply(T, s.p)).query(
                coarse_dst.p[::4], distance_upper_bound=0.4
            )
            score = match * float(np.sqrt(overlap * np.isfinite(d).mean()))
        fits.append((score, -rank, T, k))
        clear = len(options) == 1 or f.z > 1.6 * options[1][0].z
        if rank == 0 and clear and match > 0.6 and overlap > 0.6 and score > 0:
            break
    score, _, T, k = max(fits, key=lambda o: o[:2])
    Ma, xa = levelled[k]
    raw, T, s, d, _ = _fine_fit(
        T, xa, xb, Ma, Mb, voxel_m, fit_scale, (0.2, 0.1, 2 * voxel_m)
    )
    return _result(
        raw, T, s, d, Mb, ma / mb, t0,
        score=float(score),
        distinctness=float(distinct[0] / max(distinct[1], 1e-9))
        if len(distinct) > 1 else None,
    )


def refine_registration(
    src: np.ndarray,
    dst: np.ndarray,
    init_transform: np.ndarray,
    dst_scale: Optional[float] = None,
    fit_scale: bool = True,
    voxel_m: float = settings.ALIGN_VOXEL_M,
    radii: Optional[Sequence[float]] = None,
) -> RegistrationResult:
    """Refine a transform that is already within some 20 cm (the fine fit only).

    Args:
        src: (N, 3) source points, as for :func:`register_surfaces`.
        dst: (M, 3) target points.
        init_transform: 4x4 source -> target to start from.
        dst_scale: Metres per target unit.
        fit_scale: False keeps the scale of ``init_transform``.
        voxel_m: Point spacing of the fit (m).
        radii: Search radii (m), largest first (default 0.2, 0.1, 2 x ``voxel_m``).

    Raises:
        ValueError: If the start leaves too little overlap.
    """
    t0 = time.time()
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    init = np.asarray(init_transform, dtype=float)
    mb = _target_metres(dst, dst_scale)
    # level both in the target's frame, so that patches are cut in plan view
    normal = _plane_normal(dst)
    Mb, xb = _level(dst, normal, mb)
    Ma = Mb @ init
    xa = _apply(Ma, src)
    lo, hi = xa.min(0) - 0.5, xa.max(0) + 0.5
    xb = xb[((xb >= lo) & (xb <= hi)).all(1)]
    if len(xb) < 1000:
        raise ValueError("the starting transform leaves no overlap with the target")
    raw, T, s, d, ok = _fine_fit(
        np.eye(4), xa, xb, Ma, Mb, voxel_m, fit_scale,
        radii or (0.2, 0.1, 2 * voxel_m),
    )
    if not ok:
        raise ValueError("too little of the surfaces corresponds at the start")
    return _result(raw, T, s, d, Mb, uniform_scale(init), t0)


def residual_shifts(
    src: np.ndarray, dst: np.ndarray, transform: np.ndarray,
    dst_scale: Optional[float] = None,
) -> Optional[ResidualShifts]:
    """The shifts that ``transform`` leaves over, patch by patch.

    Args:
        src: (N, 3) source points, as for :func:`register_surfaces`.
        dst: (M, 3) target points.
        transform: 4x4 source -> target.
        dst_scale: Metres per target unit.

    Returns:
        ResidualShifts, or None with fewer than 8 usable patches.
    """
    dst = np.asarray(dst, dtype=float)
    Mb, xb = _level(dst, _plane_normal(dst), _target_metres(dst, dst_scale))
    xa = _apply(Mb @ np.asarray(transform, dtype=float), np.asarray(src, dtype=float))
    v = settings.ALIGN_VOXEL_M
    return _shift_summary(
        np.eye(4), _Surface(xa, v, cap=60_000), _Surface(xb, v, tree=True), Mb
    )
