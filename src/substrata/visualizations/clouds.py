"""Point-cloud figures: interactive plotly and static matplotlib views.

``show`` (plotly 3-D), ``plot`` (matplotlib 3-D), ``plot_2d`` / ``plot_2d_ortho``
(top-down orthographic images via :class:`substrata.ortho.OrthoMap`),
``plot_compare`` (two clouds overlaid), ``plot_views`` and ``save_views_pdf``
(the composite views behind ``PointCloud.save_pdf``), ``plot_multiview`` (several
plots' orthoprojections on one page, at one scale) and ``plot_xy_pca`` (the
eigen-vectors of :func:`substrata.measurements.conduct_xy_pca`). The clouds are
decimated for display with :func:`substrata.pointclouds.get_decimated_pcd`;
nothing is measured here.
"""

# Standard Library
import os

# Third-Party Libraries
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers projection="3d")

# Local Modules
from substrata import pointclouds
from substrata.visualizations._common import _density_pixel_width


def show(geoms, highlight_coords=None, max_output_points=500000):
    """Show PointCloud or SimplePointCloud using plotly for interactive 3D visualization.

    Works in both Jupyter notebooks and VS Code. Optionally highlights specific
    coordinates with red markers.

    Args:
        geoms: PointCloud or SimplePointCloud object to visualize.
        highlight_coords: Optional coordinates to highlight with red markers.
            Can be a single [x, y, z] coordinate or an array of shape (N, 3)
            for multiple coordinates.
        max_output_points: Maximum number of points to display. The point cloud
            will be decimated if it exceeds this limit. Default is at 500,000 points
            based on plotly's performance limits.

    Returns:
        plotly.graph_objects.Figure: The interactive plotly figure.
    """
    import plotly.graph_objects as go

    # Decimate if required (and ensure PointCloud format)
    geoms = pointclouds.get_decimated_pcd(geoms, max_output_points)

    # Check if input is a point cloud
    if isinstance(geoms, pointclouds.SimplePointCloud):
        points = np.asarray(geoms.points)
        colors = getattr(geoms, "colors", None)
        if colors is not None:
            colors = np.asarray(colors)
    elif isinstance(geoms, pointclouds.PointCloud):
        points = np.asarray(geoms.points)
        colors = getattr(geoms, "colors", None)
        if colors is not None:
            colors = np.asarray(geoms.colors)
    elif hasattr(geoms, "o3d_pcd"):
        o3d_pcd = geoms.o3d_pcd
        points = np.asarray(o3d_pcd.points)
        colors = np.asarray(o3d_pcd.colors) if o3d_pcd.has_colors() else None
    else:
        raise ValueError("geoms must be a PointCloud or SimplePointCloud object")

    # Ensure points are in correct format
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Points must be shape (N, 3), got {points.shape}")

    # Prepare colors for plotly (expects RGB strings like 'rgb(255,0,0)')
    if colors is not None:
        # Normalize colors to 0-255 range if needed
        if colors.max() <= 1.0:
            colors_uint8 = (colors * 255).astype(np.uint8)
        else:
            colors_uint8 = colors.astype(np.uint8)
        # Convert to RGB strings
        color_strings = [
            f"rgb({int(c[0])},{int(c[1])},{int(c[2])})" for c in colors_uint8
        ]
    else:
        color_strings = None

    # Create scatter3d trace for point cloud
    trace = go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="markers",
        marker=dict(
            size=2,
            color=color_strings if color_strings else "blue",
            opacity=0.8,
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[trace])

    # Add highlighted coordinates if provided
    if highlight_coords is not None:
        coords = np.asarray(highlight_coords)
        if coords.ndim == 1:
            coords = coords.reshape(1, -1)

        if coords.shape[1] < 3:
            raise ValueError("highlight_coords must contain 3D coordinates [x, y, z]")

        # Add red markers for highlighted coordinates
        fig.add_trace(
            go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                marker=dict(
                    size=10,
                    color="red",
                    symbol="circle",
                ),
                showlegend=False,
            )
        )

    # Calculate ranges for equal aspect ratio (same pixels per meter for all axes)
    x_min, x_max = np.min(points[:, 0]), np.max(points[:, 0])
    y_min, y_max = np.min(points[:, 1]), np.max(points[:, 1])
    z_min, z_max = np.min(points[:, 2]), np.max(points[:, 2])

    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min

    # Use the maximum range to ensure equal scaling
    max_range = max(x_range, y_range, z_range, 1e-9)  # Avoid division by zero

    # Center each axis and use the same range
    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0
    z_center = (z_min + z_max) / 2.0

    half_range = max_range / 2.0

    # Update layout for better viewing with equal aspect ratio
    # Set camera view similar to matplotlib default (x on right, y going back)
    camera_eye = {
        "x": 1.25,
        "y": -1.25,
        "z": 1.25,
    }
    camera_center = {"x": 0, "y": 0, "z": 0}
    camera_up = {"x": 0, "y": 0, "z": 1}

    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="cube",
            xaxis=dict(range=[x_center - half_range, x_center + half_range]),
            yaxis=dict(range=[y_center - half_range, y_center + half_range]),
            zaxis=dict(range=[z_center - half_range, z_center + half_range]),
            camera=dict(eye=camera_eye, center=camera_center, up=camera_up),
        ),
        width=800,
        height=600,
        showlegend=False,
        margin=dict(l=0, r=0, t=0, b=0),
    )

    # Show the figure (works in both Jupyter and VS Code)
    # Try to detect environment and use appropriate renderer
    try:
        from IPython import get_ipython

        in_jupyter = get_ipython() is not None
    except ImportError:
        in_jupyter = False

    if in_jupyter:
        # In Jupyter: try default renderer first, fallback to browser
        try:
            fig.show()
        except (ValueError, ImportError) as e:
            if "nbformat" in str(e):
                # nbformat not installed - use browser renderer
                import warnings

                warnings.warn(
                    "nbformat>=4.2.0 not installed. Using browser renderer. "
                    "Install with: pip install nbformat>=4.2.0 for inline display."
                )
                fig.show(renderer="browser")
            else:
                raise
    else:
        # Command line: use browser renderer
        fig.show(renderer="browser")


def plot(
    pcd,
    point_size=2,
    width=10,
    height=4,
    max_output_points=50000,
    title=None,
    ax=None,
    highlight_coords=None,
):
    """
    Plot a 3D point cloud, with optional decimation for speed.

    Args:
        pcd: The point cloud object (Open3D format or SimplePointCloud).
        point_size (int): Size of the points in the scatter plot.
        width (int): Width of the figure (if creating a new figure).
        height (int): Height of the figure (if creating a new figure).
        max_output_points (int): Maximum number of points to plot.
        title (str | None): Title for the plot.
        ax (matplotlib.axes.Axes | None): Optional 3D axes to draw into.
        highlight_coords (array-like | None): Optional coordinates to highlight
            with red dots. Can be a single [x, y, z] coordinate or an array
            of shape (N, 3) for multiple coordinates.

    Returns:
        matplotlib.figure.Figure | None: New figure if created, otherwise None.
    """
    # Decimate if required (and ensure PointCloud format)
    pcd = pointclouds.get_decimated_pcd(pcd, max_output_points)

    created_fig = False
    if ax is None:
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_subplot(111, projection="3d")
        created_fig = True
    else:
        fig = ax.figure
    ax.set_box_aspect((width, height, height))
    ax.scatter(
        pcd.points[:, 0],
        pcd.points[:, 1],
        pcd.points[:, 2],
        c=pcd.colors,
        s=point_size,
        edgecolor="none",
    )

    # Highlight the specified coordinates with red dots
    if highlight_coords is not None:
        # Convert single coord to array of coords if needed
        coords = np.array(highlight_coords)
        if coords.ndim == 1:
            coords = coords.reshape(1, -1)

        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            c="red",
            s=200,  # Size of the highlight dot
            edgecolor="none",
        )

    # Weighted equal scaling: x : y : z = width : height : height
    mins = pcd.points.min(axis=0)
    maxs = pcd.points.max(axis=0)
    center = (mins + maxs) / 2.0
    ranges = maxs - mins

    weights = np.array([width, height, height], dtype=float)
    k = float(np.max(ranges / weights)) if np.all(weights > 0) else 1.0

    half = 0.5 * k * weights
    ax.set_xlim(center[0] - half[0], center[0] + half[0])
    ax.set_ylim(center[1] - half[1], center[1] + half[1])
    ax.set_zlim(center[2] - half[2], center[2] + half[2])

    # Keep the box aspect consistent with the intended physical ratios
    ax.set_box_aspect((width, height, height))
    if title is not None:
        ax.set_title(title)
    ax.set_rasterized(True)
    return fig if created_fig else None


def plot_2d(
    pcd,
    point_size=2,
    width=10,
    height=5,
    highlight_coords=None,
    title=None,
    max_output_points=50000,
):
    """Render a top-down ortho image of a point cloud as a matplotlib Figure.

    Rendering goes through :class:`substrata.ortho.OrthoMap`, so the whole
    cloud is rasterized once (colours averaged per pixel) instead of
    scatter-plotting every point. Any ``highlight_coords`` are drawn as red
    markers baked into the image. A Figure is returned so callers that embed
    the result in a matplotlib ``PdfPages`` report (e.g. ``Scalebars``) keep
    working unchanged.

    Args:
        pcd: Point cloud object (substrata or Open3D).
        point_size (int): Retained for backward compatibility; highlight
            markers use a fixed pixel radius.
        width (int): Figure width in inches.
        height (int): Figure height in inches.
        highlight_coords (array-like | None): Coordinate(s) to mark in red.
            A single ``[x, y, z]`` or an ``(N, 3)`` array.
        title (str | None): Optional axes title.
        max_output_points (int): Accepted for backward compatibility; ignored
            (OrthoMap rasterizes memory-safely regardless of point count).

    Returns:
        matplotlib.figure.Figure: Figure showing the ortho image.
    """
    from substrata.ortho import OrthoMap

    ortho_map = OrthoMap(pcd)
    img = ortho_map.show(highlights=highlight_coords, point_size=8)

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_subplot(111)
    ax.imshow(np.asarray(img))
    ax.axis("off")
    if title is not None:
        ax.set_title(title)
    ax.set_rasterized(True)
    return fig


def plot_compare(pcd1, pcd2, point_size=1, max_output_points=50000):
    """
    Plots two 3D point clouds with pcd1 in a blue color scale and pcd2 in a red color scale.

    Args:
        pcd1: First point cloud object with points and colors (Open3D format).
        pcd2: Second point cloud object with points and colors (Open3D format).
        point_size (int): Size of the points in the scatter plot.

    Returns:
        matplotlib.figure.Figure: The generated figure.
    """
    # Decimate if required (and ensure PointCloud format)
    pcd1 = pointclouds.get_decimated_pcd(pcd1, max_output_points)
    pcd2 = pointclouds.get_decimated_pcd(pcd2, max_output_points)

    colors1 = np.full((pcd1.points.shape[0], 3), [0.0, 0.0, 1.0])  # Blue scale
    colors2 = np.full((pcd2.points.shape[0], 3), [1.0, 0.0, 0.0])  # Red scale

    # Create figure and axis
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_box_aspect((6, 1, 1))

    # Plot the first point cloud
    ax.scatter(
        pcd1.points[:, 0],
        pcd1.points[:, 1],
        pcd1.points[:, 2],
        c=colors1,
        s=point_size,
        edgecolor="none",
    )

    # Plot the second point cloud
    ax.scatter(
        pcd2.points[:, 0],
        pcd2.points[:, 1],
        pcd2.points[:, 2],
        c=colors2,
        s=point_size,
        edgecolor="none",
    )

    ax.set_rasterized(True)

    return fig


def plot_2d_ortho(
    pcd,
    resolution=None,
    color_attr="colors",
    figsize=None,
    save_path=None,
    ax=None,
    title=None,
    show=True,
):
    """
    Create and display a top-down orthomosaic (splat) of a point cloud.

    Args:
        pcd: Input point cloud (supports PointCloud, SimplePointCloud, or o3d PointCloud-like).
        resolution (float | None): Ground sampling distance in meters per
            pixel. If None, choose a resolution based on point count and
            plot size.
        color_attr (str): Attribute for color ('colors' or 'intensities').
        figsize (tuple): Figure size for matplotlib (width, height) when creating a new figure.
        save_path (str | None): If provided, save the image to this file.
        ax (matplotlib.axes.Axes | None): Optional axes to draw into; if None, creates a new fig.
        title (str | None): Optional title for the plot.
        show (bool): Whether to call plt.show() when creating a new figure.

    Returns:
        tuple[np.ndarray, matplotlib.figure.Figure | None]: (image array, figure if created else None).
    """
    # Extract points
    pts = np.asarray(pcd.points)
    xs = pts[:, 0]
    ys = pts[:, 1]

    # Compute bounds
    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()
    extent_x = max(max_x - min_x, 1e-9)
    extent_y = max(max_y - min_y, 1e-9)

    # Choose resolution heuristically if not provided
    if resolution is None:
        n_pts = max(len(pts), 1)
        # Target total pixels ~ n_pts/10, bounded for practicality
        target_pixels = int(np.clip(n_pts / 10.0, 2e5, 2e6))
        aspect = extent_x / extent_y
        width_px = int(max(256, np.sqrt(target_pixels * max(aspect, 1e-6))))
        height_px = int(max(256, target_pixels / max(width_px, 1)))
        resolution = extent_x / width_px
    else:
        width_px = int(np.ceil(extent_x / resolution))
        height_px = int(np.ceil(extent_y / resolution))

    width = width_px
    height = height_px

    # Prepare splat and count buffers
    splat = np.zeros((height, width, 3), dtype=np.float64)
    counts = np.zeros((height, width), dtype=int)

    # Fetch colors or default to white
    if hasattr(pcd, color_attr):
        colors = pcd.colors
    else:
        colors = np.ones((len(pts), 3), dtype=np.float64)

    # Rasterize
    for pt, col in zip(pcd.points, pcd.colors):
        ix = int((pt[0] - min_x) / resolution)
        iy = int((pt[1] - min_y) / resolution)
        if 0 <= ix < width and 0 <= iy < height:
            splat[iy, ix] += col
            counts[iy, ix] += 1

    # Normalize and set background (no points) to white
    mask = counts > 0
    splat[mask] /= counts[mask][:, None]
    splat[~mask] = 1.0

    # Convert to uint8
    img = (np.clip(splat, 0, 1) * 255).astype(np.uint8)

    # Set figsize to match pixel size (1 inch = dpi pixels)
    if figsize is None:
        dpi = plt.rcParams.get("figure.dpi", 100)
        figsize = (width / dpi, height / dpi)

    created_fig = False
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111)
        created_fig = True
    else:
        fig = ax.figure

    ax.imshow(img, origin="lower")
    ax.axis("off")
    if title is not None:
        ax.set_title(title)

    if save_path is not None and created_fig:
        fig.savefig(save_path, bbox_inches="tight", pad_inches=0)
    if created_fig and show:
        plt.show()
    if created_fig and not show:
        plt.close(fig)

    return img, (fig if created_fig else None)


def plot_xy_pca(points, mean, eig_vecs, eig_vals) -> None:
    """Scatter the points and show the first two eigen-vectors."""
    plt.figure(figsize=(6, 6))
    plt.scatter(points[:, 0], points[:, 1], s=5, alpha=0.4)
    plt.plot(mean[0], mean[1], "ro")
    scale = 2.0 * np.sqrt(eig_vals)
    colors = ["r", "g"]
    for i in range(2):
        dx, dy = scale[i] * eig_vecs[:, i]
        plt.arrow(
            mean[0],
            mean[1],
            dx,
            dy,
            width=0.01,
            color=colors[i],
            length_includes_head=True,
        )
    plt.gca().set_aspect("equal")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("XY PCA")
    plt.show()


# Largest empty patch (pixels) filled in a top-down image: pixels that drew no
# point at a density-matched pixel size, not holes in the cloud
_PINHOLE_PX = 8


def _ortho_axes(ax, pcd, resolution=None, title=None):
    """Top-down orthoprojection of a cloud into an axes, at the cloud's resolution.

    Rasterised with :class:`substrata.ortho.OrthoMap` (looking down the cloud's
    z, x to the right); the pixel size follows the point density
    (:func:`_density_pixel_width`) unless ``resolution`` (cloud units per pixel)
    is given, and the image is embedded in a PDF unresampled. Pinholes (empty
    patches of a few pixels inside the cloud) are filled from around them.

    Returns:
        The :class:`~substrata.ortho.OrthoMap`.
    """
    from substrata.ortho import OrthoMap

    pts = np.asarray(pcd.points)
    if resolution is None:
        width_px = _density_pixel_width(pts)
    else:
        width_px = max(1, int(np.ceil(np.ptp(pts[:, 0]) / float(resolution))))
    om = OrthoMap(pcd, pixel_width=width_px)
    om.fill_small_gaps(max_gap_px=_PINHOLE_PX)
    ax.imshow(om.image, interpolation="none")  # 'none': not resampled in a PDF
    ax.axis("off")
    if title is not None:
        ax.set_title(f"{title}\n{len(pts):,} points, {om.width:,} x {om.height:,} px",
                     fontsize=9)
    return om


def plot_views(
    pcd,
    point_size=2,
    width=8,
    height=12,
    max_output_points=50000,
    title=None,
    ortho_resolution=None,
):
    """
    Create a composite figure with:
      - Row 1 (full width): top-down orthoprojection of all the points given
        (:func:`_ortho_axes`), titled with pcd.filepath
      - Row 2 (full width): 3D plot using plot(), titled "3D view (N points)"
      - Row 3 (two columns): top-down (XY) and front (XZ) views
      - Row 4 (two columns): side (Y–Z) and side (−Y–Z) views
    """
    # Decimate if required (and ensure PointCloud format)
    ortho_pcd = pcd
    pcd = pointclouds.get_decimated_pcd(pcd, max_output_points)
    filepath = getattr(pcd, "filepath", None)

    def set_equal_2d(ax, x, y):
        # Keep the same units on X and Y by enforcing equal aspect and
        # using a square view that encloses the data.
        xmin, xmax = np.min(x), np.max(x)
        ymin, ymax = np.min(y), np.max(y)
        cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
        half = max(xmax - xmin, ymax - ymin) / 2.0
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal", adjustable="box")

    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 1.2, 0.85, 0.85])

    # Row 1: Orthoprojection (full width), from all the points given
    ax_ortho = fig.add_subplot(gs[0, :])
    ortho_title = (
        os.path.basename(filepath) if filepath is not None else "Orthoprojection"
    )
    _ortho_axes(ax_ortho, ortho_pcd, resolution=ortho_resolution, title=ortho_title)

    # Row 2: 3D plot (full width)
    ax_3d = fig.add_subplot(gs[1, :], projection="3d")
    plot_title = f"3D view ({len(pcd.points):,} points)"
    data_mins = pcd.points.min(axis=0)
    data_maxs = pcd.points.max(axis=0)
    data_ranges = np.maximum(data_maxs - data_mins, 1e-9)
    plot(pcd, point_size=point_size, ax=ax_3d, title=plot_title)
    ax_3d.set_box_aspect(tuple(data_ranges))
    try:
        ax_3d.margins(0)
    except Exception:
        pass

    # Row 3: Top-down (XY) and Front (XZ)
    ax_xy = fig.add_subplot(gs[2, 0])
    ax_xz = fig.add_subplot(gs[2, 1])
    ax_xy.scatter(
        pcd.points[:, 0],
        pcd.points[:, 1],
        c=pcd.colors,
        s=point_size,
        edgecolor="none",
    )
    ax_xy.set_title("Top-down (X–Y)", pad=6)
    set_equal_2d(ax_xy, pcd.points[:, 0], pcd.points[:, 1])

    ax_xz.scatter(
        pcd.points[:, 0],
        pcd.points[:, 2],
        c=pcd.colors,
        s=point_size,
        edgecolor="none",
    )
    ax_xz.set_title("Front (X–Z)", pad=6)
    set_equal_2d(ax_xz, pcd.points[:, 0], pcd.points[:, 2])

    # Row 4: Side (Y–Z) and Side (−Y–Z)
    ax_yz = fig.add_subplot(gs[3, 0])
    ax_nyz = fig.add_subplot(gs[3, 1])
    ax_yz.scatter(
        pcd.points[:, 1],
        pcd.points[:, 2],
        c=pcd.colors,
        s=point_size,
        edgecolor="none",
    )
    ax_yz.set_title("Side (Y–Z)", pad=6)
    set_equal_2d(ax_yz, pcd.points[:, 1], pcd.points[:, 2])

    ax_nyz.scatter(
        -pcd.points[:, 1],
        pcd.points[:, 2],
        c=pcd.colors,
        s=point_size,
        edgecolor="none",
    )
    ax_nyz.set_title("Side (−Y–Z)", pad=6)
    set_equal_2d(ax_nyz, -pcd.points[:, 1], pcd.points[:, 2])

    if title is not None:
        fig.suptitle(title, y=0.995)

    # Fine-tune layout to minimize whitespace while avoiding overlaps (A4 margins ≈ 0.5 in)
    margin_in = 0.5
    fig.subplots_adjust(
        left=margin_in / width,
        right=1.0 - (margin_in / width),
        top=1.0 - (margin_in / height),
        bottom=margin_in / height,
        wspace=0.10,
        hspace=0.20,
    )

    # Rasterize scatter-heavy 2D axes
    for ax in (ax_xy, ax_xz, ax_yz, ax_nyz):
        ax.set_rasterized(True)
        ax.margins(x=0.04, y=0.04)
        ax.tick_params(pad=2)

    return fig


def save_views_pdf(
    pcd,
    filepath=None,
    point_size=2,
    width=8,
    height=12,
    max_output_points=50000,
    title=None,
    ortho_resolution=None,
):
    """Save the composite views of a point cloud (:func:`plot_views`) to a PDF.

    Uses a non-interactive backend and closes the figure after saving.
    Default path: ``<cloud base>_views.pdf``.

    Returns:
        str: The filepath written.
    """
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    backend_original = matplotlib.get_backend()
    matplotlib.use("Agg", force=True)
    try:
        if filepath is None:
            base, _ = os.path.splitext(getattr(pcd, "filepath", None) or "pointcloud")
            filepath = f"{base}_views.pdf"
        fig = plot_views(
            pcd, point_size=point_size, width=width, height=height,
            max_output_points=max_output_points, title=title,
            ortho_resolution=ortho_resolution,
        )
        with PdfPages(filepath) as pdf:
            pdf.savefig(fig)
        plt.close(fig)
        return filepath
    finally:
        matplotlib.use(backend_original, force=True)


def _nice_length(x):
    """The largest 1, 2 or 5 x 10^k not above x (a scale-bar length)."""
    if not x > 0:
        return 1.0
    k = 10.0 ** np.floor(np.log10(x))
    return float(max(m for m in (1, 2, 5, 10) if m * k <= x * (1 + 1e-9)) * k)


def _multiview_layout(n, span, page_size, side=False, title_in=0.75, label_in=0.4,
                      margin_in=0.35, gap_in=0.15, side_gap_in=0.12, side_frac=0.3):
    """Grid and page orientation that show ``n`` plots of extent ``span`` largest.

    Every cell holds ``span`` (width, height) at one scale (inches per unit).

    Args:
        n: Number of panels.
        span: (width, height) every top-down cell must show.
        page_size: (width, height) of the page in inches (also tried turned).
        side: Each panel also has a column (``side_frac`` of its width) to the
            right of its top-down view, as tall as it.

    Returns:
        dict: ``page`` (w, h), ``rows``, ``cols``, ``cell`` (top-down ``(w,
        h)``, inches), ``cell_w`` (the whole panel's width), ``side_in`` (the
        column's width, 0 without), ``scale`` (inches per span unit) and the
        margins.
    """
    sx, sy = max(float(span[0]), 1e-9), max(float(span[1]), 1e-9)
    best = None
    for pw, ph in (tuple(page_size), tuple(page_size)[::-1]):
        for cols in range(1, max(n, 1) + 1):
            rows = -(-max(n, 1) // cols)
            cell_w = (pw - 2 * margin_in - (cols - 1) * gap_in) / cols
            side_in = side_frac * cell_w if side else 0.0
            cw = cell_w - (side_in + side_gap_in if side else 0.0)
            ch = (ph - title_in - margin_in - rows * label_in
                  - (rows - 1) * gap_in) / rows
            if cw <= 0 or ch <= 0:
                continue
            scale = min(cw / sx, ch / sy)
            if best is None or scale > best["scale"] * (1 + 1e-6):
                best = {"page": (pw, ph), "rows": rows, "cols": cols,
                        "cell": (cw, ch), "cell_w": cell_w, "side_in": side_in,
                        "scale": scale, "title_in": title_in, "label_in": label_in,
                        "margin_in": margin_in, "gap_in": gap_in,
                        "side_gap_in": side_gap_in}
    return best


def _side_view_matrix(normal):
    """View rotation of a side view along a plot's fall line.

    Rows: image right (the downslope direction of the plane with ``normal``,
    level), image up (+z) and towards the viewer. Without a normal, or for a
    level plane, the view looks along +y with x to the right.
    """
    level = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    if normal is None:
        return level
    n = np.asarray(normal, dtype=float)[:3]
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n  # (an upward normal leans downslope)
    h = np.hypot(n[0], n[1])
    if h < 1e-6:
        return level
    right = np.array([n[0] / h, n[1] / h, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return np.vstack([right, up, np.cross(right, up)])


def _style_panel_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("0.85")


def _scale_bar(ax, half_w, half_h, unit):
    """A scale bar of about a fifth of the axes width, lower right."""
    from matplotlib.font_manager import FontProperties
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    bar = _nice_length(0.2 * 2 * half_w)
    ax.add_artist(AnchoredSizeBar(
        ax.transData, bar, f"{bar:g} {unit}", loc="lower right", frameon=False,
        size_vertical=0.012 * 2 * half_h, pad=0.4, sep=3,
        fontproperties=FontProperties(size=8)))


def _ortho_extent_about(om, centre, f):
    """``imshow`` extent of an OrthoMap with ``centre`` (its projected frame) at 0,
    in units scaled by ``f``."""
    x0, y0 = om.origin
    x1, y1 = x0 + om.width * om.resolution, y0 + om.height * om.resolution
    cx, cy = centre
    return ((x0 - cx) * f, (x1 - cx) * f, (y0 - cy) * f, (y1 - cy) * f)


def _nice_ceil(x):
    """The smallest 1, 2 or 5 x 10^k not below x (a colour-scale limit)."""
    if not x > 0:
        return 1.0
    k = 10.0 ** np.floor(np.log10(x))
    return float(min(m for m in (1, 2, 5, 10) if m * k >= x * (1 - 1e-9)) * k)


def plot_multiview(panels, title=None, page_size=None, dpi=None, slope=False,
                   contrast=None):
    """One page of top-down orthoprojections of several plots, at one scale.

    For ``substrata multiview``: the depth plots of one location side by side.
    Every plot is drawn at the same scale (metres per inch on the page),
    centred in a cell that holds the largest plot, with a scale bar; the grid
    and the page orientation are those that show the plots largest. Each
    orthoprojection is rasterised at ``dpi`` on the page, or coarser where the
    points are sparser (:func:`_density_pixel_width`), and embedded
    unresampled. The title gives the panel's ``photos`` and ``points`` (of the
    project, not of the cloud drawn) when given. A plot whose units are not
    known to be metres is drawn at its own scale, marked "not scaled", and does
    not set the shared scale.

    With ``slope``, a column to the right of each plot shows its slope plane
    (the panel's ``slope_fit``, :func:`substrata.measurements.slope_plane_fit`),
    under a header with the plane's slope and the fit's ``tilt_p90_deg`` and
    ``rms_m``:

    * above, a side view looking level across the plane's fall line, downslope
      to the right, at true proportions (no vertical exaggeration) and one scale
      for all plots: the surface facing the viewer, the plane's trace (dashed
      red) and a level line (dotted grey) through the plot's centroid, labelled
      with the panel's ``centroid_depth_m`` (to check the depth registration);
    * below, the top-down view again, smaller (one scale for all plots), with
      each pixel's top point coloured by its distance to the plane (the fit's
      ``deviation``: red above, blue below; one colour range for the page, in
      the colour bar at the top right), with arrows of the local downslope
      direction (the fit's ``downslope_dir``, about 12 across), where the
      slope turns;
    * the header also gives the fit's ``aspect_p90_deg`` (how far the
      downslope direction turns across the plot).

    A plot without ``slope_fit`` (not oriented: z not known to be up) gets a
    side view along its y axis and no heatmap.

    Args:
        panels: One dict per plot: ``pcd`` (a cloud in a frame with z up, e.g.
            ``ProjectInitializer.overview_pointcloud``; None when it could not
            be read), ``label`` (str), ``metres_per_unit`` (of the cloud's
            frame; None: not known), and optionally ``error`` (shown when
            ``pcd`` is None), ``slope_fit`` (a
            :class:`~substrata.measurements.SlopePlaneFit` of ``pcd``),
            ``centroid_depth_m``, and ``photos`` and ``points`` (the project's
            counts, for the title).
        title: Page title.
        page_size: (width, height) in inches (default
            ``settings.MULTIVIEW_PAGE_SIZE``; turned to landscape when that
            shows the plots larger).
        dpi: Raster resolution on the page (default ``settings.MULTIVIEW_DPI``).
        slope: Add the slope column.
        contrast: Display contrast of each plot's orthoprojection and side view
            (:meth:`substrata.ortho.OrthoMap.apply_contrast`: ``"stretch"``,
            ``"stretch-rgb"``, ``"clahe"``; per plot, its side view with the
            statistics of its top-down view). Default: the points' colours.

    Returns:
        matplotlib.figure.Figure
    """
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    from substrata import settings
    from substrata.ortho import OrthoMap

    page_size = settings.MULTIVIEW_PAGE_SIZE if page_size is None else page_size
    dpi = float(settings.MULTIVIEW_DPI if dpi is None else dpi)
    cmap = "RdBu_r"

    # extents (metres where known), centres, and the side views' extents
    info = []
    for p in panels:
        pcd = p.get("pcd")
        pts = None if pcd is None else np.asarray(pcd.points)
        if pts is not None and len(pts) < 2:
            pts = None
        mpu = p.get("metres_per_unit")
        d = {"pts": pts, "mpu": mpu, "f": mpu or 1.0, "side": None}
        if pts is not None:
            lo, hi = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
            d["ext"] = (hi - lo) * d["f"]
            d["centre"] = 0.5 * (lo + hi)
            if slope:
                fit = p.get("slope_fit")
                view = _side_view_matrix(None if fit is None else fit.plane[:3])
                rot = pts @ view[:2].T
                slo, shi = rot.min(axis=0), rot.max(axis=0)
                d["side"] = {"view": view, "fit": fit, "ext": (shi - slo) * d["f"],
                             "centre": 0.5 * (slo + shi),
                             "centroid": pts.mean(axis=0) @ view[:2].T}
        info.append(d)
    scaled = [d["ext"] for d in info if d["pts"] is not None and d["mpu"]]
    others = [d["ext"] for d in info if d["pts"] is not None]
    span = np.max(scaled or others or [np.ones(2)], axis=0)
    lay = _multiview_layout(len(panels), span, page_size, side=slope)
    pw, ph = lay["page"]
    cw, ch = lay["cell"]
    q = lay["side_in"]
    hb = 0.5 * (ch - lay["side_gap_in"])  # the two boxes of the slope column
    # one scale for all side views and one for all heatmaps (scaled plots)
    side_scale = heat_scale = None
    if slope:
        fits = [d for d in info if d["side"] is not None and d["mpu"]]
        if fits:
            side_scale = min(min(q / max(d["side"]["ext"][0], 1e-9),
                                 hb / max(d["side"]["ext"][1], 1e-9)) for d in fits)
            heat_scale = min(min(q / max(d["ext"][0], 1e-9),
                                 hb / max(d["ext"][1], 1e-9)) for d in fits)
    devs = [np.percentile(np.abs(d["side"]["fit"].deviation), 98) for d in info
            if d["side"] is not None and d["side"]["fit"] is not None
            and len(d["side"]["fit"].deviation)]
    vlim = _nice_ceil(max(devs)) if devs else None

    fig = plt.figure(figsize=(pw, ph))
    if title is not None:
        fig.suptitle(title, y=1 - 0.3 / ph, fontsize=14, fontweight="bold")
    if vlim is not None:  # one colour range for the page's heatmaps
        cb_w, cb_h = min(2.2, 0.3 * pw), 0.08
        cax = fig.add_axes([(pw - lay["margin_in"] - cb_w) / pw, (ph - 0.42) / ph,
                            cb_w / pw, cb_h / ph])
        cb = fig.colorbar(ScalarMappable(Normalize(-vlim, vlim), cmap), cax=cax,
                          orientation="horizontal", ticks=[-vlim, 0, vlim])
        cb.ax.tick_params(labelsize=6, length=2, pad=1)
        cb.set_label("distance to slope plane (m)", fontsize=7, labelpad=1)
        cb.ax.xaxis.set_label_position("top")

    for i, (p, d) in enumerate(zip(panels, info)):
        r, c = divmod(i, lay["cols"])
        left = lay["margin_in"] + c * (lay["cell_w"] + lay["gap_in"])
        top = (ph - lay["title_in"] - lay["label_in"]
               - r * (ch + lay["label_in"] + lay["gap_in"]))
        ax = fig.add_axes([left / pw, (top - ch) / ph, cw / pw, ch / ph])
        _style_panel_axes(ax)
        label = p.get("label", "")
        pts, mpu, f = d["pts"], d["mpu"], d["f"]
        if pts is None:
            ax.set_title(label, fontsize=10)
            ax.text(0.5, 0.5, p.get("error") or "no points", ha="center", va="center",
                    wrap=True, fontsize=8, color="0.4", transform=ax.transAxes)
            continue
        ext = d["ext"]
        own = not (mpu and scaled)
        scale = (min(cw / max(ext[0], 1e-9), ch / max(ext[1], 1e-9)) if own
                 else lay["scale"])
        unit = "m" if mpu else "units"
        # resolution: dpi on the page, coarser where the points are sparser
        width_px = int(np.ceil(np.ptp(pts[:, 0]) * f * scale * dpi))
        width_px = max(16, min(width_px, _density_pixel_width(pts)))
        om = OrthoMap(p["pcd"], pixel_width=width_px)
        om.fill_small_gaps(max_gap_px=_PINHOLE_PX)
        contrast_ref = om.filled_pixels() if contrast not in (None, "none") else None
        om.apply_contrast(contrast, reference=contrast_ref)
        ax.imshow(om.image, interpolation="none",
                  extent=_ortho_extent_about(om, d["centre"], f))
        hw, hh = 0.5 * cw / scale, 0.5 * ch / scale
        ax.set_xlim(-hw, hw)
        ax.set_ylim(-hh, hh)
        ax.set_aspect("equal")
        notes = []
        if p.get("photos") is not None:
            notes.append(f"{p['photos']:,} photos")
        if p.get("points") is not None:
            notes.append(f"{_count_label(p['points'])} points")
        if not mpu:
            notes.append("not scaled")
        ax.set_title(label + (f"  ({', '.join(notes)})" if notes else ""),
                     fontsize=10)
        _scale_bar(ax, hw, hh, unit)
        side = d["side"]
        if side is None:
            continue
        fit = side["fit"]
        sx = left + cw + lay["side_gap_in"]

        # above: side view, true proportions, one scale for all plots
        ax_s = fig.add_axes([sx / pw, (top - hb) / ph, q / pw, hb / ph])
        _style_panel_axes(ax_s)
        s_scale = (side_scale if (mpu and side_scale) else
                   min(q / max(side["ext"][0], 1e-9), hb / max(side["ext"][1], 1e-9)))
        s_px = max(16, int(np.ceil(np.ptp(pts @ side["view"][0]) * f * s_scale * dpi)))
        som = OrthoMap(p["pcd"], view_matrix=side["view"], pixel_width=s_px,
                       color_mode="surface")
        som.apply_contrast(contrast, reference=contrast_ref)  # (the top-down's stretch)
        ax_s.imshow(som.image, interpolation="none",
                    extent=_ortho_extent_about(som, side["centre"], f))
        sw, sh = 0.5 * q / s_scale, 0.5 * hb / s_scale
        ax_s.set_xlim(-sw, sw)
        ax_s.set_ylim(-sh, sh)
        ax_s.set_aspect("equal")
        u, v = (side["centroid"] - side["centre"]) * f
        ax_s.axline((u, v), slope=0.0, color="0.5", lw=0.7, ls=":")
        depth = p.get("centroid_depth_m")
        if depth is not None:
            # (at the right end: downslope, below the level of the centroid)
            ax_s.annotate(f"{depth:.1f} m", xy=(sw, v), xytext=(-2, 1.5),
                          textcoords="offset points", ha="right", va="bottom",
                          fontsize=6, color="0.3")
        if fit is not None:
            ax_s.axline((u, v), slope=-np.tan(np.radians(fit.slope_deg)),
                        color="red", lw=0.9, ls="--")
            deg = "\N{DEGREE SIGN}"
            header = (f"{fit.slope_deg:.0f}{deg} slope   RMS {fit.rms_m:.2f} m\n"
                      f"tilt P90 {fit.tilt_p90_deg:.0f}{deg}   "
                      f"aspect P90 {fit.aspect_p90_deg:.0f}{deg}")
        else:
            header = "not oriented (side along y)"
        ax_s.set_title(header, fontsize=7, linespacing=1.1, pad=3)
        _scale_bar(ax_s, sw, sh, unit)

        # below: distance to the plane, top-down, small
        ax_h = fig.add_axes([sx / pw, (top - ch) / ph, q / pw, hb / ph])
        _style_panel_axes(ax_h)
        if fit is None or not mpu or heat_scale is None:
            ax_h.text(0.5, 0.5, "no slope plane", ha="center", va="center",
                      fontsize=7, color="0.4", transform=ax_h.transAxes)
            continue
        h_px = int(np.ceil(np.ptp(pts[:, 0]) * f * heat_scale * dpi))
        h_px = max(16, min(h_px, _density_pixel_width(pts)))
        hom = OrthoMap(p["pcd"], pixel_width=h_px, values=fit.deviation,
                       color_mode="surface")
        hom.apply_colormap(cmap, -vlim, vlim)
        hom.fill_small_gaps(max_gap_px=_PINHOLE_PX)
        ax_h.imshow(hom.image, interpolation="none",
                    extent=_ortho_extent_about(hom, d["centre"], f))
        hx, hy = 0.5 * q / heat_scale, 0.5 * hb / heat_scale
        ax_h.set_xlim(-hx, hx)
        ax_h.set_ylim(-hy, hy)
        ax_h.set_aspect("equal")
        _downslope_arrows(ax_h, fit, d["centre"], f, bin_m=max(2 * hx / 12, 0.5))
    return fig


def _count_label(n):
    """A count in a few digits: 2.8 B, 450 M, 12 k, 950."""
    for div, suffix in ((1e9, " B"), (1e6, " M"), (1e3, " k")):
        if n >= div:
            v = n / div
            return f"{v:.1f}{suffix}" if v < 10 else f"{v:.0f}{suffix}"
    return f"{int(n)}"


def _downslope_arrows(ax, fit, centre, f, bin_m):
    """Arrows of the local downslope direction over a top-down view.

    The fit's per-cell directions (``downslope_dir``, weighted by
    ``steepness``) are summed over ``bin_m`` squares; one unit arrow per square
    with enough cells, in the summed direction, so the arrows show where the
    plot's slope turns (aspect P90).
    """
    xy = (np.asarray(fit.downslope_xy) - np.asarray(centre)) * f
    if len(xy) == 0:
        return
    vec = np.asarray(fit.downslope_dir) * np.asarray(fit.steepness)[:, None]
    ij = np.floor((xy - xy.min(axis=0)) / bin_m).astype(np.int64)
    key = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    uniq, inv, count = np.unique(key, return_inverse=True, return_counts=True)
    sx = np.bincount(inv, weights=vec[:, 0])
    sy = np.bincount(inv, weights=vec[:, 1])
    cx = np.bincount(inv, weights=xy[:, 0]) / count
    cy = np.bincount(inv, weights=xy[:, 1]) / count
    norm = np.hypot(sx, sy)
    cell_m = getattr(fit, "cell_m", 0.25) * f
    keep = (count >= 0.3 * (bin_m / cell_m) ** 2) & (norm > 0)
    if not keep.any():
        return
    u, v = sx[keep] / norm[keep], sy[keep] / norm[keep]
    ax.quiver(cx[keep], cy[keep], u, v, angles="xy", scale_units="xy",
              scale=1.0 / (0.7 * bin_m), pivot="middle", width=0.006,
              headwidth=4, headlength=4, headaxislength=3.5, color="black",
              alpha=0.75, zorder=3)
