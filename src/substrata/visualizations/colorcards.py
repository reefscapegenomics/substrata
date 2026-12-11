"""Colour-calibration QC figures (:mod:`substrata.color_calibration`).

``plot_color_calibration_summary`` (cards, models and per-patch errors), ``plot_color_preview`` (the plot before
and after the correction, from the stratified PLY's prefix) and ``plot_color_card`` (one card: its chart face at
full resolution with the sampling squares, and measured / corrected / reference swatches), collected by
``color_calibration_figures`` and written by ``save_color_calibration_pdf`` (``ColorCalibration.save_pdf``).
"""

from typing import Any, List

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from substrata import settings

_STATUS_COLOR = {"ok": "white", "few_points": "#d62728", "saturated": "#ff7f0e", "no_card": "#7f7f7f"}


def _rgb01(v) -> tuple:
    v = np.asarray(v, float)
    return tuple(np.clip(np.nan_to_num(v, nan=128.0), 0, 255) / 255.0)


def render_card_face(card: Any, px_m: float = settings.COLOR_CALIBRATION_RENDER_PX_M, margin: float = 0.08):
    """Face-on image of a measured card: the mean colour of its face points per pixel of ``px_m`` metres.

    Returns:
        (image (H, W, 3) uint8, black where empty; extent ``(u0, u1, v1, v0)`` in chart UV for imshow).
    """
    u0 = settings.COLORCHECKER_MARKER_U_MIN - margin
    u1 = settings.COLORCHECKER_MARKER_U_MAX + margin
    v0 = settings.COLORCHECKER_MARKER_V_MIN - margin
    v1 = settings.COLORCHECKER_MARKER_V_MAX + margin
    du, dv = px_m * np.asarray(card.uv_per_m, float)
    w, h = max(1, int(np.ceil((u1 - u0) / du))), max(1, int(np.ceil((v1 - v0) / dv)))
    uv, rgb = card.face_uv, card.face_rgb
    i = np.floor((uv[:, 0] - u0) / du).astype(int)
    j = np.floor((uv[:, 1] - v0) / dv).astype(int)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    acc = np.zeros((h, w, 3))
    cnt = np.zeros((h, w))
    np.add.at(acc, (j[ok], i[ok]), rgb[ok])
    np.add.at(cnt, (j[ok], i[ok]), 1)
    img = (acc / np.maximum(cnt, 1)[..., None]).astype(np.uint8)
    return img, (u0, u0 + w * du, v0 + h * dv, v0)


def plot_color_card(cal: Any, index: int, width: float = 16, height: float = 6.5):
    """One card's page: its face with the sampling squares (left) and the swatches (right).

    Swatches: the cell is the reference colour, the inner left half the measured colour and the inner right
    half the corrected one, labelled with ΔE00 after correction (or why the patch was left out).
    """
    card = cal.cards[index]
    t = cal.table[cal.table["card"] == index].sort_values("patch")
    fig, (ax, sx) = plt.subplots(1, 2, figsize=(width, height), gridspec_kw={"width_ratios": [1.45, 1]})
    ok = t["status"] == "ok"
    head = f"{card.name}  ({', '.join(card.labels)})"
    if card.face_uv is not None and len(card.face_uv):
        sub = (f"{card.n_read:,} points read, {len(card.face_uv):,} on the chart face (plane RMS "
               f"{card.plane_rms_m * 1000:.1f} mm); grid shift {card.shift_m[0] * 1000:+.1f} / "
               f"{card.shift_m[1] * 1000:+.1f} mm")
        if ok.any() and "de_after" in t:
            sub += f";  ΔE00 {t.loc[ok, 'de_before'].mean():.1f} → {t.loc[ok, 'de_after'].mean():.1f}"
            if t.loc[ok, "de_card_out"].notna().any():
                sub += f", leave-this-card-out {t.loc[ok, 'de_card_out'].mean():.1f}"
        if card.centre_world is not None:
            sub += f";  world z {card.centre_world[2]:.2f}"
        img, ext = render_card_face(card)
        ax.imshow(img, extent=ext, interpolation="nearest")
        half = settings.COLOR_CALIBRATION_PATCH_FRACTION / 2
        pu, pv = 1 / 6, 1 / 4
        for (_n, cu, cv, *_r), (_, row) in zip(cal.patches, t.iterrows()):
            col = _STATUS_COLOR.get(row["status"], "white")
            ax.add_patch(mpatches.Rectangle((cu - half * pu, cv - half * pv), 2 * half * pu, 2 * half * pv,
                                            fill=False, ec=col, lw=1.2, ls="-" if row["status"] == "ok" else "--"))
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("chart u")
        ax.set_ylabel("chart v")
    else:
        sub = "excluded" if card.excluded else "targets missing from the markers"
        ax.text(0.5, 0.5, sub, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title(f"chart face at {settings.COLOR_CALIBRATION_RENDER_PX_M * 1000:g} mm/px; squares = sampled "
                 "(dashed: left out)", fontsize=9)

    for (_n, cu, cv, *_r), (_, row) in zip(cal.patches, t.iterrows()):
        x, y = int(cu * 6), 3 - int(cv * 4)
        sx.add_patch(mpatches.Rectangle((x, y), 1, 1, fc=_rgb01(row[["ref_r", "ref_g", "ref_b"]]), ec="white"))
        if np.isfinite(row["meas_r"]):
            sx.add_patch(mpatches.Rectangle((x + 0.15, y + 0.2), 0.35, 0.6,
                                            fc=_rgb01(row[["meas_r", "meas_g", "meas_b"]]), ec="none"))
        if np.isfinite(row.get("corr_r", np.nan)):
            sx.add_patch(mpatches.Rectangle((x + 0.5, y + 0.2), 0.35, 0.6,
                                            fc=_rgb01(row[["corr_r", "corr_g", "corr_b"]]), ec="none"))
        if row["status"] == "ok" and np.isfinite(row.get("de_after", np.nan)):
            label = f"ΔE {row['de_after']:.1f}"
        else:
            label = row["status"].replace("_", " ")
        sx.text(x + 0.5, y + 0.05, label, ha="center", va="bottom", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    sx.set_xlim(0, 6)
    sx.set_ylim(0, 4)
    sx.set_aspect("equal")
    sx.set_axis_off()
    sx.set_title("cell = reference;  inner left = measured, inner right = corrected", fontsize=9)
    fig.suptitle(f"{head}\n{sub}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_color_calibration_summary(cal: Any, width: float = 16, height: float = 10):
    """Summary page: the correction and its errors, the model comparison, per-card and per-patch ΔE00."""
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.35, wspace=0.18)
    tx = fig.add_subplot(gs[0, 0])
    tx.set_axis_off()
    s, c = cal.stats, cal.correction
    lines = [f"PLY: {cal.ply_path}", f"metres per unit: {cal.metres_per_unit:.5f}", ""]
    if c is None:
        lines.append(f"No correction: {s.get('n_patches', 0)} usable patches")
    else:
        out = f";  leave-one-card-out {s['de_card_out']:.2f}" if s.get("de_card_out") is not None else ""
        lines += [f"model {c['model']}: {s['n_patches']}/{s['n_patches_total']} patches on {s['n_cards']} cards "
                  f"({s['downweighted']} down-weighted)",
                  f"ΔE00 (mean): before {s['de_before']:.2f};  after {s['de_after']:.2f}{out}",
                  f"neutral patches' chroma after correction: {s['grey_chroma']:.2f}",
                  (f"(!) disagrees with the other cards: {', '.join(s['inconsistent_cards'])} "
                   "(--exclude-card to leave out)") if s.get("inconsistent_cards") else "", "",
                  "matrix | offset" + ("  (linear light)" if c["model"].startswith("linear") else "  (sRGB 0-255)")]
        for i in range(3):
            lines.append("  " + "  ".join(f"{v:8.4f}" for v in c["matrix"][i]) + f"  |  {c['offset'][i]:9.4f}")
    tx.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9)

    tb = fig.add_subplot(gs[0, 1])
    tb.set_axis_off()
    rows = []
    for i, card in enumerate(cal.cards):
        t = cal.table[cal.table["card"] == i]
        ok = t["status"] == "ok"
        z = f"{card.centre_world[2]:.2f}" if card.centre_world is not None else ""
        if not card.usable or card.face_uv is None or "de_after" not in t:
            rows.append([card.name, z, "excluded" if card.excluded else f"{int(ok.sum())}/{len(t)}", "", "", ""])
            continue
        name = card.name + ("  (!)" if card.name in (cal.stats.get("inconsistent_cards") or []) else "")
        rows.append([name, z, f"{int(ok.sum())}/{len(t)}", f"{t.loc[ok, 'de_before'].mean():.1f}",
                     f"{t.loc[ok, 'de_after'].mean():.1f}",
                     f"{t.loc[ok, 'de_card_out'].mean():.1f}" if t.loc[ok, "de_card_out"].notna().any() else ""])
    tab = tb.table(cellText=rows, colLabels=["card", "world z", "patches", "ΔE before", "ΔE after",
                                             "ΔE card out"], loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.4)
    if cal.comparison is not None:
        cmp_rows = [[r.model, f"{r.de_fit:.2f}", f"{r.de_card_out:.2f}" if np.isfinite(r.de_card_out) else "",
                     "← used" if r.model == cal.model else ""] for r in cal.comparison.itertuples()]
        t2 = tb.table(cellText=cmp_rows, colLabels=["model", "ΔE fit", "ΔE card out", ""],
                      loc="lower center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(9)
        t2.scale(1, 1.4)

    ax = fig.add_subplot(gs[1, :])
    t = cal.table[cal.table["status"] == "ok"]
    if len(t) and "de_after" in t:
        g = t.groupby("patch")
        x = np.arange(len(cal.patches))
        ax.bar(x - 0.2, g["de_before"].mean().reindex(x), 0.4, label="before", color="#bbbbbb")
        ax.bar(x + 0.2, g["de_after"].mean().reindex(x), 0.4, label="after",
               color=[_rgb01(p[3:6]) for p in cal.patches], ec="black", lw=0.5)
        if t["de_card_out"].notna().any():
            ax.plot(x + 0.2, g["de_card_out"].mean().reindex(x), "k_", ms=12, mew=2, label="leave-one-card-out")
        ax.set_xticks(x, [p[0] for p in cal.patches], rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("ΔE00 (mean over cards)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    ax.set_title("per patch", fontsize=10)
    fig.suptitle("Colour calibration", fontsize=12)
    return fig


def plot_color_preview(cal: Any, points=None, width: float = 16, height: float = 8, max_px: int = 1400):
    """The plot top-down before and after the correction (world frame), from a uniform sample of the cloud
    (``cal.preview_points()``). Returns None without points or a correction."""
    from substrata.color_calibration import apply_correction

    if cal.correction is None:
        return None
    if points is None:
        points = cal.preview_points()
    if points is None:
        return None
    xyz, rgb = points
    lo, hi = xyz[:, :2].min(0), xyz[:, :2].max(0)
    px = max((hi - lo).max() / max_px, 1e-9)
    w, h = int((hi[0] - lo[0]) / px) + 1, int((hi[1] - lo[1]) / px) + 1
    i = ((xyz[:, 0] - lo[0]) / px).astype(int)
    j = ((hi[1] - xyz[:, 1]) / px).astype(int)
    order = np.argsort(xyz[:, 2])  # higher points drawn last (on top)
    wide = (hi[0] - lo[0]) > 1.6 * (hi[1] - lo[1])  # a long plot: before above after
    fig, axes = plt.subplots(2 if wide else 1, 1 if wide else 2, figsize=(width, height))
    for ax, cols, title in ((axes[0], rgb.astype(float), "before"),
                            (axes[1], apply_correction(rgb, cal.correction), "after")):
        img = np.full((h, w, 3), 255, np.uint8)
        img[j[order], i[order]] = np.clip(cols[order], 0, 255).astype(np.uint8)
        ax.imshow(img, extent=(lo[0], hi[0], lo[1], hi[1]), interpolation="nearest")
        ax.set_title(title)
        ax.set_aspect("equal")
    fig.suptitle(f"Top-down, {len(xyz):,} points (world frame)", fontsize=11)
    fig.tight_layout()
    return fig


def color_calibration_figures(cal: Any, preview: bool = True) -> List[Any]:
    """The QC figures of a run :class:`~substrata.color_calibration.ColorCalibration`: the summary, the
    preview (optional; stratified PLY only) and one page per card."""
    figs = [plot_color_calibration_summary(cal)]
    if preview:
        f = plot_color_preview(cal)
        if f is not None:
            figs.append(f)
    figs += [plot_color_card(cal, i) for i in range(len(cal.cards))]
    return figs


def save_color_calibration_pdf(cal: Any, filepath: str, preview: bool = True) -> None:
    """Write :func:`color_calibration_figures` to a PDF (non-interactive backend)."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    backend = matplotlib.get_backend()
    matplotlib.use("Agg", force=True)
    try:
        with PdfPages(filepath) as pdf:
            for fig in color_calibration_figures(cal, preview=preview):
                pdf.savefig(fig)
                plt.close(fig)
    finally:
        matplotlib.use(backend, force=True)
