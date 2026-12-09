"""Whole-slope figures: a reef slope as a block diagram (:func:`slope_block`), and a top-down strip of it with
composition and cover profiles alongside (:func:`strip_with_profiles`); a strip down the slope
(:func:`strip_coordinates`) and its unmapped parts filled for display (:func:`fill_strip`)."""

# Third-Party Libraries
import numpy as np


def _slope_frame(xyz: np.ndarray, downslope=None):
    """Unit horizontal downslope direction: from a compass azimuth (degrees), or the steepest descent of the plane
    fitted to the points (:func:`~substrata.measurements.downslope_azimuth`)."""
    from substrata.measurements import downslope_azimuth

    a = np.radians(float(downslope if downslope is not None else downslope_azimuth(xyz)))
    return np.array([np.sin(a), np.cos(a)])


def _regional_surface(a_long, a_cross, z, cell=1.0, window=10.0):
    """Height of the regional surface at slope coordinates (along, across): *z* averaged in *cell* squares of the
    slope frame, empty cells filled from the nearest data across the slope, smoothed over *window*; a function of
    (along, across)."""
    from scipy import ndimage

    i0, j0 = np.floor(a_long.min() / cell), np.floor(a_cross.min() / cell)
    i = (np.floor(a_long / cell) - i0).astype(np.int64)
    j = (np.floor(a_cross / cell) - j0).astype(np.int64)
    shape = (i.max() + 1, j.max() + 1)
    total = np.zeros(shape)
    count = np.zeros(shape)
    np.add.at(total, (i, j), z)
    np.add.at(count, (i, j), 1)
    grid = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    # empty cells from the nearest data across the slope (along-slope distance weighted 100 x), keeping the depth trend
    _, (ri, ci) = ndimage.distance_transform_edt(np.isnan(grid), sampling=(100.0, 1.0), return_indices=True)
    grid = ndimage.uniform_filter(grid[ri, ci], max(1, int(round(window / cell))), mode="nearest")

    def height(along, across):
        ii = np.clip((np.floor(np.asarray(along) / cell) - i0).astype(np.int64), 0, shape[0] - 1)
        jj = np.clip((np.floor(np.asarray(across) / cell) - j0).astype(np.int64), 0, shape[1] - 1)
        return grid[ii, jj]

    return height


def _isobath_lines(img: np.ndarray, z: np.ndarray, step: float) -> np.ndarray:
    """*img* (H, W, 3 uint8) with a thin white line where the depth level (every *step* m of the smoothed *z*,
    NaN = empty) changes between neighbouring pixels, over a slightly darkened halo."""
    from scipy import ndimage

    ok = np.isfinite(z)
    w = ndimage.gaussian_filter(ok.astype(float), 2.0)
    zz = ndimage.gaussian_filter(np.where(ok, z, 0.0), 2.0) / np.maximum(w, 1e-6)
    level = np.floor(-zz / step)
    edge = np.zeros_like(ok)
    for shift in ((0, 1), (1, 0)):
        edge |= (level != np.roll(level, shift, (0, 1))) & ok & np.roll(ok, shift, (0, 1))
    out = img.astype(float)
    out[ndimage.binary_dilation(edge, iterations=2) & ok] *= 0.6
    out[ndimage.binary_dilation(edge, iterations=1) & ok] = 255
    return out.astype(np.uint8)


def slope_block(ax, om, base_z=None, downslope=None, depth_step=20, isobath_step=10, distance_step=50,
                along_bin=2.0, cut="data", fill_holes_m2=None, face="#e9e6df", end_face="#dcd8cf",
                unmapped="#ecebe6", edge="#8d877c", line="#b7b2a8", text="#6b665d", fontsize=5.5,
                distance_label="Along-slope distance (m)", max_samples=500_000, seed=0):
    """Draw a reef slope as a block diagram: the surface of *om* standing on a block cut down to a flat base.

    *om* is an :class:`~substrata.ortho.OrthoMap` of the slope seen obliquely, with ``color_mode="surface"``
    (:meth:`OrthoMap.from_view <substrata.ortho.OrthoMap.from_view>`), so that :attr:`surface_xyz` gives the world
    position (z up, metres) of each pixel. Under the surface's edge nearest the camera a side face drops to
    *base_z*, with a line every *depth_step* m labelled with its depth where it meets the surface; the end of the slope that faces the camera
    (the deep end when looking upslope) is closed by an end face; ticks along the base give the distance down the
    slope from its shallow end every *distance_step* m; thin white isobaths every *isobath_step* m run across the
    surface. Empty pixels are transparent. The axes use the image's pixel coordinates, so
    ``om.project(xyz)`` places any world point (diver plots, a zoom window) on the drawing.

    Args:
        ax: Matplotlib axes.
        om: OrthoMap with ``surface_xyz`` (``color_mode="surface"``).
        base_z: Height of the block's base (m); default 10 m below the deepest surface point.
        downslope: Compass azimuth (degrees) of the downslope direction; default the steepest descent of a plane
            fitted to the surface.
        depth_step: Depth lines on the side face (m); 0 or None for none.
        isobath_step: Isobaths on the surface (m); 0 or None for none.
        distance_step: Distance ticks along the base (m); 0 or None for none.
        along_bin: Along-slope bins (m) that trace the side face.
        cut: ``"data"``: the side face follows the edge of the data; ``"straight"``: a straight cut down the slope
            at the data's nearest extent, its height from the regional surface (the surface averaged in 1 m cells, gaps
            filled across the slope, smoothed over 10 m), with the unmapped strip between the cut and the data drawn in *unmapped* (for
            an irregular plot outline).
        fill_holes_m2: Also fill enclosed gaps in the surface up to this area (m²) from their surroundings
            (``om.fill_gaps``; cosmetic). *om* is changed in place.
        face, end_face, unmapped, edge, line, text: Colours of the side face, end face, unmapped strip,
            outlines, depth lines and labels.
        fontsize: Label size (pt).
        distance_label: Title of the distance ticks ('' for none).
        max_samples: Surface pixels used to trace the edges.
        seed: Seed of that sample.

    Returns:
        dict: ``downslope`` (unit xy vector), ``base_z`` and the edge traced under the side face (``edge_xyz``,
        shallow to deep), in world coordinates; ``extent_y``, the top of the surface and the bottom of the base on
        the axes (pixel rows), e.g. to align other panels with the block.
    """
    from matplotlib.patches import Polygon
    from scipy.ndimage import uniform_filter1d

    if getattr(om, "surface_xyz", None) is None:
        raise ValueError("slope_block needs an OrthoMap with color_mode='surface'")
    if fill_holes_m2:
        om.fill_gaps(max_gap_m2=fill_holes_m2)
    surf = om.surface_xyz
    ok = np.isfinite(surf[..., 0])
    xyz = surf[ok]
    if len(xyz) > max_samples:
        xyz = xyz[np.random.default_rng(seed).choice(len(xyz), max_samples, replace=False)]
    down = _slope_frame(xyz, downslope)
    into = -om.rotation[2][:2]                                   # camera direction, horizontal part
    across = np.array([down[1], -down[0]])
    if across @ into < 0:                                        # across grows away from the camera
        across = -across
    a_long, a_cross, z = xyz[:, :2] @ down, xyz[:, :2] @ across, xyz[:, 2]
    if base_z is None:
        base_z = float(z.min()) - 10.0
    proj = om.project

    # the edge nearest the camera, per along-slope bin, and the surface height there
    b = np.floor(a_long / along_bin).astype(np.int64)
    bins, inv, counts = np.unique(b, return_inverse=True, return_counts=True)
    good = counts >= 30
    near = np.full(len(bins), np.nan)
    zedge = np.full(len(bins), np.nan)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    for k in np.flatnonzero(good):
        idx = order[starts[k]:starts[k] + counts[k]]
        near[k] = np.quantile(a_cross[idx], 0.01)
        zedge[k] = np.median(z[idx][a_cross[idx] <= near[k] + 1.5])
    s = (bins[good] + 0.5) * along_bin
    near = uniform_filter1d(near[good], 5, mode="nearest")
    zedge = uniform_filter1d(zedge[good], 3, mode="nearest")
    regional = None
    if cut == "straight":
        regional = _regional_surface(a_long, a_cross, z)
        data_edge = near.copy()
        near = np.full(len(s), np.quantile(a_cross, 0.005))
        zedge = regional(s, near)
        strip = np.r_[np.c_[np.outer(s, down) + np.outer(near, across), zedge],
                      np.c_[np.outer(s, down) + np.outer(data_edge, across), regional(s, data_edge)][::-1]]
        import matplotlib as mpl

        with mpl.rc_context({"hatch.linewidth": 0.3, "hatch.color": line}):
            ax.add_patch(Polygon(proj(strip), closed=True, fc=unmapped, hatch="////", lw=0, zorder=1.5))
    elif cut != "data":
        raise ValueError(f"cut must be 'data' or 'straight', got {cut!r}")
    exy = np.outer(s, down) + np.outer(near, across)
    top = proj(np.c_[exy, zedge])
    bot = proj(np.c_[exy, np.full(len(s), base_z)])
    ax.add_patch(Polygon(np.r_[top, bot[::-1]], closed=True, fc=face, ec=edge, lw=0.6, zorder=1))

    # the end facing the camera: deep end when looking upslope
    deep_end = down @ into < 0
    k_end = len(s) - 1 if deep_end else 0
    sel = np.abs(a_long - s[k_end]) <= along_bin / 2
    if sel.sum() > 5:
        xs = np.linspace(near[k_end], np.quantile(a_cross[sel], 0.99), 60)
        srt = np.argsort(a_cross[sel])
        zd = uniform_filter1d(np.interp(xs, a_cross[sel][srt], z[sel][srt]), 9, mode="nearest")
        if regional is not None:                                 # unmapped part of the end: regional surface
            gap = xs < data_edge[k_end]
            zd[gap] = regional(np.full(gap.sum(), s[k_end]), xs[gap])
        pxy = np.outer(np.full(len(xs), s[k_end]), down) + np.outer(xs, across)
        t2 = proj(np.c_[pxy, zd])
        b2 = proj(np.c_[pxy, np.full(len(xs), base_z)])
        ax.add_patch(Polygon(np.r_[t2, b2[::-1]], closed=True, fc=end_face, ec=edge, lw=0.6, zorder=1))
    else:
        b2 = bot[:1]

    # depth lines on the side face (where it reaches below that depth), labelled where they meet the surface
    if depth_step:
        for depth in np.arange(depth_step, -base_z, depth_step):
            m = zedge >= -depth
            if m.sum() < 2:
                continue
            p = proj(np.c_[exy[m], np.full(m.sum(), -depth)])
            ax.plot(p[:, 0], p[:, 1], color=line, lw=0.5, zorder=1.2)
            if m[-1]:                                            # never meets the surface: no label
                continue
            q = p[-1]                                            # the deepest along the slope: at the surface
            ax.text(q[0] - 6, q[1], f"{depth:.0f} m", fontsize=fontsize, color=text, ha="right", va="center",
                    zorder=1.3)

    # distance down the slope from the shallow end, along the base: ticks and labels outward from the base line
    if distance_step:
        p0, p1 = bot[0], bot[-1]
        nrm = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]])
        nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
        if nrm[1] < 0:
            nrm = -nrm                                           # below the base on the page
        out_pt = np.array([nrm[0], -nrm[1]])                     # the same direction in points (y up)
        for dist in np.arange(0, s[-1] - s[0] + 1e-6, distance_step):
            k = int(np.argmin(np.abs(s - (s[0] + dist))))
            q = proj([[*exy[k], base_z]])[0]
            ax.annotate("", xy=q, xytext=tuple(out_pt * 3), textcoords="offset points", zorder=1.3,
                        arrowprops=dict(arrowstyle="-", color=edge, lw=0.6, shrinkA=0, shrinkB=0))
            ax.annotate(f"{dist:.0f}", xy=q, xytext=tuple(out_pt * 3 * fontsize / 5.5 + out_pt * 5),
                        textcoords="offset points", fontsize=fontsize, color=text, ha="center", va="center",
                        zorder=1.3)
        if distance_label:
            ang = np.degrees(np.arctan2(-(p1[1] - p0[1]), p1[0] - p0[0]))
            if ang > 90 or ang < -90:
                ang += 180
            ax.annotate(distance_label, xy=(p0 + p1) / 2, xytext=tuple(out_pt * 3.4 * fontsize),
                        textcoords="offset points", fontsize=fontsize + 0.5, color=text, rotation=ang,
                        rotation_mode="anchor", ha="center", va="center", zorder=1.3)

    img = om.image.copy()
    if isobath_step:
        img = _isobath_lines(img, np.where(ok, surf[..., 2], np.nan), isobath_step)
    rgba = np.dstack([img, (ok * 255).astype(np.uint8)])
    ax.imshow(rgba, extent=(0, om.width, om.height, 0), zorder=2, interpolation="lanczos")
    pts = np.r_[top, bot, b2, [[0, 0], [om.width, om.height]]]
    ax.set_xlim(pts[:, 0].min() - 150, pts[:, 0].max() + 10)
    ax.set_ylim(pts[:, 1].max() + 110, pts[:, 1].min() - 10)
    ax.set_aspect("equal")
    ax.axis("off")
    rows = np.flatnonzero(ok.any(axis=1))
    return {"downslope": down, "base_z": base_z, "edge_xyz": np.c_[exy, zedge],
            "extent_y": (float(rows[0]) if len(rows) else 0.0, float(max(bot[:, 1].max(), b2[:, 1].max())))}


def _row_depths(om) -> np.ndarray:
    """Depth (m, positive) of each image row of a top-down *om*: the median of the row's surface, made
    non-decreasing down the image and filled where a row is empty."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # empty rows
        d = -np.nanmedian(om.surface_xyz[..., 2], axis=1)
    rows = np.arange(len(d))
    ok = np.isfinite(d)
    d = np.interp(rows, rows[ok], d[ok])
    return np.maximum.accumulate(d)


def strip_with_profiles(om, seg, profile, colours, groups=None, highlight=None, cover=None, axes=None,
                        markers=None, depth_step=20, cell_m=0.25, min_share=0.25, grey=0.55, cover_max=None,
                        styles=None, fontsize=7):
    """A slope seen from above with its composition and cover alongside, all on one axis: distance down the slope.

    Three panels share the vertical axis (metres from the top of *om*, increasing downwards):

    - the map: *om* in grey, with each *cell_m* square coloured by the *highlight* group that has the most of its
      map cells, if that group holds at least *min_share* of them;
    - composition: the stacked share of every group in *colours* (in that order), by depth;
    - cover: the share (%) of each *cover* group by depth, the first drawn thicker and shaded, with optional
      *markers*; a depth axis on the right.

    Depth is placed on the distance axis through the depth of each image row (the median of its surface, kept
    non-decreasing), so *om* must be a top-down view with the slope running down the image:
    ``OrthoMap.from_view(pcd, azimuth=<upslope azimuth>, elevation=90, color_mode="surface")``
    (:func:`~substrata.measurements.downslope_azimuth` + 180).

    Args:
        om: Top-down OrthoMap with ``surface_xyz`` (``color_mode="surface"``).
        seg: The map (:class:`~substrata.segmentation.Segmentation`), for the coloured cells.
        profile: Cover against depth: a table with ``depth`` (m) and one column per group (share 0-1), e.g.
            :meth:`Segmentation.cover_profile <substrata.segmentation.Segmentation.cover_profile>`.
        colours: ``{group: colour}`` of every group in the composition, in stacking order.
        groups: Optional ``{class: group}`` for the map's classes (as in *profile*); default the classes.
        highlight: Groups coloured on the map (default all in *colours*).
        cover: Groups in the cover panel (default *highlight*).
        axes: Three matplotlib axes (map, composition, cover); default a new figure.
        markers: ``[(depth, cover %)]`` drawn as white stars on the cover panel (e.g. diver plots).
        depth_step: Depth ticks (m) on the right, with faint guides across the panels.
        cell_m, min_share: Map cells and the share that colours them.
        grey: Strength of the grey map (0 white, 1 full contrast).
        cover_max: Upper limit of the cover axis (%); default 1.1 x the largest value.
        styles: ``{group: line style}`` in the cover panel; default solid for the first group, dashed otherwise.
        fontsize: Label size (pt).

    Returns:
        dict: the axes (``map``, ``composition``, ``cover``, ``depth`` for the right-hand axis) and ``to_distance``,
        a function from depth (m) to the shared axis.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    if getattr(om, "surface_xyz", None) is None:
        raise ValueError("strip_with_profiles needs an OrthoMap with color_mode='surface'")
    highlight = list(colours) if highlight is None else list(highlight)
    cover = highlight if cover is None else list(cover)
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(5, 6), sharey=True)
    ax_map, ax_comp, ax_cov = axes
    H, W, res = om.height, om.width, om.resolution
    y_max, half = H * res, W * res / 2
    row_depth = _row_depths(om)
    rows_m = (np.arange(H) + 0.5) * res
    to_distance = lambda depth: np.interp(depth, row_depth, rows_m)                     # noqa: E731

    # map: grey surface, dominant highlighted group per cell
    lum = om.image.astype(float) @ [0.299, 0.587, 0.114]
    lum = 255 - (255 - lum) * grey
    lum[~np.isfinite(om.surface_xyz[..., 0])] = 255
    ax_map.imshow(lum, cmap="gray", vmin=0, vmax=255, extent=(-half, half, y_max, 0), aspect="auto",
                  interpolation="lanczos")
    px = om.project(np.asarray(seg.query_coords, dtype=float))
    labels = np.asarray(seg.query_labels, dtype=object)
    if groups is not None:
        import pandas as pd

        labels = pd.Series(labels).map(groups).to_numpy()
    step = cell_m / res
    nx, ny = int(np.ceil(W / step)), int(np.ceil(H / step))
    inside = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    cell = (px[inside, 1] // step).astype(np.int64) * nx + (px[inside, 0] // step).astype(np.int64)
    total = np.bincount(cell, minlength=nx * ny)
    best = np.zeros(nx * ny)
    rgba = np.zeros((nx * ny, 4))
    for g in highlight:
        k = np.bincount(cell[labels[inside] == g], minlength=nx * ny).astype(float)
        sel = (k > best) & (k >= min_share * np.maximum(total, 1)) & (total > 0)
        rgba[sel] = to_rgba(colours[g], 0.95)
        best = np.where(sel, k, best)
    ax_map.imshow(rgba.reshape(ny, nx, 4), extent=(-half, half, y_max, 0), aspect="auto", interpolation="nearest")
    ax_map.set_xlim(-half, half)
    ax_map.set_ylim(y_max, 0)
    ax_map.set_xlabel("Across slope (m)", fontsize=fontsize)
    ax_map.set_ylabel("Along-slope distance (m)", fontsize=fontsize)

    # composition and cover, by depth, on the distance axis
    prof = profile[(profile["depth"] >= row_depth[0]) & (profile["depth"] <= row_depth[-1])]
    ys = to_distance(prof["depth"].to_numpy())
    left = np.zeros(len(prof))
    for g, col in colours.items():
        v = 100 * prof[g].fillna(0).to_numpy()
        ax_comp.fill_betweenx(ys, left, left + v, color=col, lw=0)
        left += v
    ax_comp.set_xlim(0, 100)
    ax_comp.set_xlabel("Composition (%)", fontsize=fontsize)
    top = 0.0
    for i, g in enumerate(cover[::-1]):
        v = 100 * prof[g].to_numpy()
        first = g == cover[0]
        ls = (styles or {}).get(g, "-" if first else "--")
        ax_cov.plot(v, ys, color=colours[g], lw=1.6 if first else 1.0, ls=ls, zorder=3 - i)
        if first:
            ax_cov.fill_betweenx(ys, 0, v, color=colours[g], alpha=0.12, lw=0)
        top = max(top, np.nanmax(v))
    for depth, value in markers or ():
        ax_cov.plot(value, to_distance(depth), marker="*", ms=6.5, mfc="white", mec="#222", mew=0.7, ls="",
                    zorder=5)
    ax_cov.set_xlim(0, cover_max or 1.1 * top)
    ax_cov.set_xlabel("Cover (%)", fontsize=fontsize)

    # depth axis and guides
    ticks = np.arange(np.ceil(row_depth[0] / depth_step) * depth_step, row_depth[-1], depth_step)
    yt = to_distance(ticks)
    for ax in axes:
        ax.set_ylim(y_max, 0)
        for y in yt:
            ax.axhline(y, color="white" if ax is ax_map else "#e4e4e4", lw=0.4, zorder=4 if ax is ax_map else 0)
    for ax in (ax_comp, ax_cov):
        ax.tick_params(axis="y", length=0, labelleft=False)
    right = ax_cov.twinx()
    right.set_ylim(y_max, 0)
    right.set_yticks(yt)
    right.set_yticklabels([f"{t:.0f}" for t in ticks])
    right.set_ylabel("Depth (m)", fontsize=fontsize)
    return {"map": ax_map, "composition": ax_comp, "cover": ax_cov, "depth": right, "to_distance": to_distance}


def strip_coordinates(xy, centre, downslope):
    """Coordinates in a strip down a slope: ``(along, across)`` in metres from *centre*; *along* increases down the
    slope (compass azimuth *downslope*, degrees), *across* to the left when looking down the slope."""
    a = np.radians(float(downslope))
    down = np.array([np.sin(a), np.cos(a)])
    left = np.array([-down[1], down[0]])
    rel = np.atleast_2d(np.asarray(xy, dtype=float))[:, :2] - np.asarray(centre, dtype=float)
    return rel @ down, rel @ left


def fill_strip(xyz, centre, downslope, width, length, step=0.08, near=0.3, min_area_m2=25.0, checker=2.0,
               shades=(0.80, 0.70)):
    """Points that fill the unmapped parts of a rectangular strip down a slope, so the strip shows as a whole
    surface: the mapped slope where there is data, a light checkerboard on a regional surface elsewhere.

    The regional surface is built on a 1 m grid of the strip: the median height of the points per cell; the
    median profile down the strip (smoothed over 10 m) plus one cross-slope gradient where empty, blended into the
    mapped edges (offset to the nearest mapped cell, decaying over 5 m); then smoothed (Gaussian, 2.5 m). Points are
    placed every *step* m where no point of *xyz* lies within *near* m, in unmapped areas of at least *min_area_m2*
    or reaching the strip's edge (smaller holes inside the data are better filled from their surroundings, e.g.
    ``OrthoMap.fill_gaps``), coloured as a
    checkerboard of *checker* m squares in two greys, with normals from the surface.

    Args:
        xyz: (N, 3) points of the slope (world frame, z up).
        centre: XY centre of the strip.
        downslope: Compass azimuth (degrees) of the strip's long axis, down the slope.
        width, length: Size of the strip (m).
        step, near, min_area_m2: Spacing of the filling points, the gap that counts as unmapped, the smallest
            unmapped area filled.
        checker, shades: Checkerboard square (m) and its two grey levels (0-1).

    Returns:
        tuple: ``(xyz, rgb, normals)`` of the filling points.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=float)
    along, across = strip_coordinates(xyz, centre, downslope)
    inside = (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
    along, across, z = along[inside], across[inside], xyz[inside, 2]
    na, nc = int(np.ceil(length)) + 1, int(np.ceil(width)) + 1
    ia = np.clip(np.round(along + length / 2).astype(int), 0, na - 1)
    ic = np.clip(np.round(across + width / 2).astype(int), 0, nc - 1)
    import pandas as pd

    grid = (pd.DataFrame({"i": ia, "j": ic, "z": z}).groupby(["i", "j"])["z"].median().unstack()
            .reindex(index=range(na), columns=range(nc)).to_numpy())
    mapped = np.isfinite(grid)
    prof = np.array([np.nanmedian(grid[i]) if mapped[i].any() else np.nan for i in range(na)])
    ok = np.isfinite(prof)
    prof = ndimage.gaussian_filter1d(np.interp(np.arange(na), np.flatnonzero(ok), prof[ok]), 10)
    cu = np.arange(nc) - width / 2
    ii, jj = np.nonzero(mapped)
    slope_c = float(np.clip(np.polyfit(cu[jj], grid[ii, jj] - prof[ii], 1)[0], -0.25, 0.25))
    base = prof[:, None] + slope_c * cu[None, :]
    dist, (ni, nj) = ndimage.distance_transform_edt(~mapped, return_indices=True)
    surf = np.where(mapped, grid, base + (grid[ni, nj] - base[ni, nj]) * np.exp(-dist / 5.0))
    surf = ndimage.gaussian_filter(surf, 2.5)

    # candidate points on a regular grid; keep those in large enough unmapped areas
    sa = np.arange(-length / 2, length / 2, step)
    sc = np.arange(-width / 2 + step / 2, width / 2, step)
    A, C = (g.ravel() for g in np.meshgrid(sa, sc, indexing="ij"))
    a_rad = np.radians(float(downslope))
    down = np.array([np.sin(a_rad), np.cos(a_rad)])
    left = np.array([-down[1], down[0]])
    xy = np.asarray(centre, dtype=float) + np.outer(A, down) + np.outer(C, left)
    d, _ = cKDTree(xyz[inside, :2]).query(xy, distance_upper_bound=near, workers=-1)
    empty = ~np.isfinite(d)
    cells = empty.reshape(len(sa), len(sc))
    labels, n = ndimage.label(cells)
    area = ndimage.sum(cells, labels, np.arange(1, n + 1)) * step * step
    edge = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    keep = (area >= min_area_m2) | np.isin(np.arange(1, n + 1), edge)          # large, or open to the strip's edge
    big = np.isin(labels, np.flatnonzero(keep) + 1).ravel()
    A, C, xy = A[big], C[big], xy[big]
    gi, gj = A + length / 2, C + width / 2
    zf = ndimage.map_coordinates(surf, [gi, gj], order=1, mode="nearest")
    ga, gc = np.gradient(surf)
    dza = ndimage.map_coordinates(ga, [gi, gj], order=1, mode="nearest")
    dzc = ndimage.map_coordinates(gc, [gi, gj], order=1, mode="nearest")
    normals = np.c_[-(dza[:, None] * down + dzc[:, None] * left), np.ones(len(zf))]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    chk = ((np.floor((A + length / 2) / checker) + np.floor((C + width / 2) / checker)) % 2).astype(bool)
    rgb = np.repeat(np.where(chk, shades[0], shades[1])[:, None], 3, axis=1)
    return np.c_[xy, zf], rgb, normals
