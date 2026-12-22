# Changelog

The version is `substrata.__version__` (`src/substrata/__init__.py`; pyproject.toml reads it). substrata-explore
checks it at start-up.

## 0.2.0.dev2 (unreleased)

### 23 December 2026: `substrata align --save-fit` / `--fit`

- **`substrata align --save-fit JSON`** writes a fit to a file and **`--fit JSON`** uses it again without fitting: look
  at a fit first (substrata-explore's align tab), then store exactly that one (`--as-baseline`, `--as-parent`,
  `--output-yaml`) or write its `--pdf`. The check that refuses a probably wrong fit without `--force` still applies.
  In Python: `RegistrationResult.to_dict` / `from_dict`.

### 16 December 2026: plot overviews from the stratified cloud; `substrata multiview`

- **`substrata views`** reads a uniform subsample of the project's stratified full-resolution PLY (one prefix read,
  `--points`, default 20 M: `settings.OVERVIEW_POINTS`) when there is one; other PLYs are loaded as before
  (stream-decimated to `--points` when given). Cameras, markers and annotations are no longer loaded. On a
  580 M-point Samoa plot: 5 s and 2.6 GB instead of 44 s and 8.2 GB.
- **Orthoprojection** (`plot_views`, also in the views PDF of `substrata orient`): rasterised with `OrthoMap`
  (vectorised; `plot_2d_ortho` looped over the points in Python), its pixel size following the point density
  (about 3 points per pixel, up to 4 M pixels; was at most 2 M), pinholes filled, embedded in the PDF unresampled.
  On the Samoa plot 3,324 x 1,202 px at 1.2 cm per pixel.
- **`substrata multiview TARGET`** (new): one PDF page per location (`sam_sa3`) with the top-down orthoprojections
  of all its depth plots at one shared scale. `TARGET` is a parent folder (searched for project folders) or a
  project-id prefix (`cur`, `cur_sna`). `--points` per plot (default 5 M). The titles give each plot's
  photos (enabled cameras) and points (full PLY). Every plot's numbers (also its length, width and area covered,
  `measurements.footprint_dimensions`, and its centroid depth from the depth regression) are written to
  `<output>.csv`. `--slope` adds each plot's slope
  plane (the plane of `orient --slope` / `intercepts --slope`): a side view across its fall line at true
  proportions (the level line through the centroid labelled with its depth, to check the depth registration), a
  heatmap of the distance to the plane with arrows of the local downslope direction, and its slope, tilt P90,
  aspect P90 and RMS, also in the CSV. Tilt P90, the angle within which 90 % of the plot's surface (smoothed over
  2 m) lies from the plane, and aspect P90, how far the downslope direction (smoothed over 5 m) turns across the
  plot (high for horseshoe or spur-shaped plots), are meant for cut-offs above which an along-slope frame does not
  suit a plot (Samoa `sam_sa3`: tilt 19°, 28°, 30° and aspect 32°, 29°, 41° at 20, 40, 60 m; slopes 15°, 35°, 42°). `--auto-contrast [stretch|stretch-rgb|clahe]` adjusts each plot's
  display contrast from its own pixels.
- **API.** `ProjectInitializer.overview_pointcloud` (whole-plot subsample in the world frame, colour-corrected),
  `StratifiedPly.sample_pointcloud` (a prefix as a `SimplePointCloud`, optionally transformed),
  `initializer.find_projects` / `parse_project_id`, `visualizations.plot_multiview`,
  `measurements.slope_plane_fit` (`SlopePlaneFit`: plane, slope, per-point deviation, RMS, tilt,
  local downslope directions and their spread, aspect),
  `measurements.footprint_dimensions` (`Footprint`: length and width along the principal axes, covered area, azimuth). `OrthoMap(values=)`
  rasterises any per-point scalar with the colours (mean per pixel, or the shown point's with `color_mode="surface"`)
  into `OrthoMap.values`, and `OrthoMap.apply_colormap` shows them as a heatmap. `OrthoMap(contrast=)` /
  `OrthoMap.apply_contrast` (an `imageadjust` method, statistics from the pixels with points; `reference=` another
  map's `filled_pixels()` for the same adjustment). `get_decimated_pcd` accepts a
  `SimplePointCloud` without normals or colours.

### 14 December 2026: scale-bar figures from the full-resolution cloud

- **Reading.** `substrata scalebars` reads its figures from the project's stratified full-resolution PLY, only
  around each target, when there is one; other PLYs are loaded as before (`--points`). On a 580 M-point Samoa plot
  the PDF took 7 s instead of 25 s, with about 12 times the points per target.
- **Figures.** The pixel size follows the point density (about 3 points per pixel) instead of a fixed minimum of
  200 k pixels, which left a decimated neighbourhood as scattered dots. The images are embedded in the PDF
  unresampled (they were rasterised at 100 dpi). The target is a red ring instead of a filled dot that hid it.
- **View size.** Every target is shown within 15 cm (`settings.SCALEBAR_VIEW_RADIUS_M`, `radius_m=`), converted
  to the cloud's units with the scale bars' scale factor. It was 5 × the bar's length in model units, so the zoom
  changed with the bar and with the model's scale (on the Samoa plot 7.5–53 cm; 5 m for a 0.5 m bar in metres).
- **View direction.** The views look down the project's world z, world x to the right (`transform=`, the
  `world_transform` in the CLI); they looked down the PLY's own z, which is oblique or sideways when the model was
  built tilted.
- **API.** `StratifiedPly.subsample_pointcloud_by_radius` (as `PointCloud`'s, full resolution), so a
  `StratifiedPly` can be passed to `Scalebars.save_pdf` / `show`, which also take `transform` and `radius_m`.
  `frames.rotation_part` (the rotation of a similarity transform). `save_scalebars_pdf` saves and closes the
  figures one at a time.

### 11 December 2026: colour calibration from the full-resolution cloud

`substrata colors` / `color_calibration` was rewritten; the old method was not used in any publication or workflow,
so it is replaced, not kept.

- **Reading.** The ColorChecker cards are read from the plot's full-resolution PLY: a stratified PLY box by box, in
  about 10 s per plot, otherwise in one pass over the file. Nothing else is loaded, and `-n` is gone. The old circle
  sampling on the 50 M-point cloud caught about 0–20 points per patch, and on the Samoa focal plots it excluded
  every card. At full resolution a patch holds roughly 200–800 points.
- **Measuring.**
  - The chart face is a fitted plane, and only points within 1.5 mm of it count.
  - Chart coordinates come from an affine fit of the targets in their plane.
  - The patch grid is refined by up to ±3 mm (`--no-refine`).
  - Each patch is a 60 % square: the median, MAD and point count.
  - Saturated patches and patches with too few points are left out.
- **Fitting.** One correction per plot, a robust (Huber IRLS) fit over all cards' patches, replacing the
  median-of-cards outlier rule.
  - `--model`: `srgb_affine` (default), `linear_affine` or `linear_diagonal`.
  - Errors are ΔE00 before, after and leave-one-card-out. On the six focal plots: 14–16 before, 6.2–8.5 after,
    6.6–10.5 leave-one-card-out. `srgb_affine` had the lowest leave-one-card-out error in all six (mean 8.1, against
    8.6 and 9.1).
  - A card that disagrees with the others is flagged, not dropped. `--exclude-card` takes an index or a name and
    replaces `--exclude-index` and `--exclude-name`.
- **QC PDF.** A summary, the plot top-down before and after (`--no-preview`), and per card its face rendered at
  0.5 mm per pixel with the sampling squares and the measured, corrected and reference swatches.
- **YAML.** `color_correction` gains `model`; a missing `model` means `srgb_affine`. The fit is recorded as
  `fit_cards`, `fit_patches`, `fit_de00_before`, `fit_de00` and `fit_de00_card_out`. Loading and `decimate -c`
  apply the correction through `color_calibration.apply_correction`.
- **Removed:** `ColorCalibrations`, the circle-sampling helpers and settings, `correction_residuals` and the old
  figure functions. New figure functions: `plot_color_calibration_summary`, `plot_color_card`, `plot_color_preview`
  and `render_card_face`.

### 3 December 2026: top-surface intercepts; visibility from above

- **`get_z_intercept(s)(..., surface="top")`** (`PointCloud`): the intercept's height is the top surface within the
  search radius, the surface seen from straight above (the `settings.TOP_SURFACE_RANK` = 3rd-highest candidate, so a
  single stray point does not decide it), instead of the candidates' median (`surface="median"`, the default,
  unchanged; under an overhang it can fall on the surface below). `z_range=(low, high)` restricts the candidates
  (not with `always_return`). Shared rule: `geom.surface_z`. `substrata intercepts --surface top` places intercepts
  on the top surface (with `--slope`, heights are along the slope normal).
- **`StratifiedPly.get_z_intercepts(xy, radius, z_ranges, world_transform=, surface="top")`**: the same on a
  stratified PLY at full resolution, each overlapping cluster read once for all positions (world XY and z ranges;
  the PLY in its original frame).
- **`Annotations.get_visibility_from_above(source, radius=0.03, threshold=0.05, max_height=2.0)`** (metres; source
  a `PointCloud` in the annotations' world frame or a `StratifiedPly`): per annotation, `obstruction_height` (how
  far the top surface in its footprint lies above it) and `visible_from_above` (`obstruction_height <= threshold`):
  whether a downward-looking camera, or a top-down map, sees the annotated surface or something above it (e.g. a
  point on the sand under a table coral). Returns a table; the set is not changed.

### 7 December 2026: perspective views and filled slope strips

- **`OrthoMap(..., view_distance=)`** / **`OrthoMap.from_view(..., distance=)`**: perspective instead of a parallel
  view (camera at that distance from the centre of the cloud); `project` follows it.
- **`OrthoMap.close_gaps(width_px)`**: fills narrow notches and slits open to the background (e.g. grazing-angle
  slopes in an oblique view) from the nearest pixel, where `fill_gaps` cannot reach.
- **`visualizations.slopes.strip_coordinates`** and **`fill_strip`**: coordinates in a straight strip down a slope,
  and points that fill its unmapped parts with a light checkerboard on a regional surface (areas of at least
  `min_area_m2` or open to the strip's edge), so the strip renders as one surface; `slope_block` returns the
  block's vertical extent (`extent_y`) to align other panels; `strip_with_profiles(..., styles=)` sets the line
  style per group.

### 4 December 2026: whole-slope figures

- **`visualizations.slope_block(ax, om, ...)`** (new module `visualizations.slopes`): a reef slope as a block
  diagram around an oblique `OrthoMap.from_view(..., color_mode="surface")`: a side face under the edge nearest
  the camera down to a flat base, with depth lines labelled where they meet the surface; the end facing the
  camera closed; distance ticks down the slope along the base; white isobaths on the surface; optional hole
  filling. The axes use the map's pixels, so `om.project` places overlays (plots, windows).
- **`OrthoMap.show_with_profiles(seg, profile, colours, ...)`** (`visualizations.slopes.strip_with_profiles`): a
  top-down strip (grey, the dominant highlighted group per 0.25 m cell in colour), the stacked composition and
  the cover of chosen groups by depth, on one axis of distance down the slope, with a depth axis on the right
  and optional markers (e.g. diver plots). Composition and cover come from a cover-profile table.
- **`measurements.downslope_azimuth(points)`**: compass azimuth of the steepest descent of a fitted plane.
- **`Segmentation.labels_at(xy, max_dist=0.15)`**: the map's class at any XY (nearest query point), e.g. to colour a
  cloud by the map.

### 4 December 2026: OrthoMap surface and oblique views

- **`OrthoMap(..., color_mode="surface")`**: each pixel shows the point nearest the viewer (highest along
  `up_vector`), so an oblique view hides what lies behind the surface (the `mean` and `brightest` modes mix them);
  **`OrthoMap.surface_xyz`** holds the world position of the point in each pixel (NaN where empty), and
  `fill_gaps` fills it with the image.
- **`OrthoMap.from_view(pcd, azimuth, elevation, ...)`**: a parallel view from a compass direction and an angle
  below the horizontal, turned so world up stays up on the image (straight down: the azimuth at the top); built on
  the new **`view_matrix=`** argument (a full world-to-view rotation in place of `up_vector`).
- **`OrthoMap(..., shading=, light=)`**: relief shading from the point normals (light in the view frame).

### 4 December 2026: DEMs, patch cover and structural complexity

- **`measurements.dem(points, cell_m)`**: the top-surface digital elevation model of a point cloud (highest point
  per cell, NaN where empty, grid aligned to the cell size); `smoothed_surface_normals` now builds its surface
  with it (unchanged results). **`Segmentation.dem()`** is the map's counterpart; `surface_grid` is kept as its
  old name.
- **`measurements.vrm_grid(z, cell_m, window=3)`**: vector ruggedness measure per cell (Sappington et al. 2007).
- **`measurements.rugosity_height_fractal(z, cell_m)`**: rugosity R, height range H and fractal dimension D of a
  surface patch about its least-squares plane (Torres-Pulliza et al. 2020).
- **`measurements.patch_complexity(z, cell_m, size_m=2.0)`**: VRM, R, H and D of the square patches tiling a
  height grid, from any DEM.
- **`Segmentation.patch_cover(size_m, groups=)`** and **`Segmentation.query_patch(size_m)`**: cover of each class
  or group per patch (with mean depth and share of cells mapped), and the patch of each query point, with the ids of
  `patch_complexity` on `Segmentation.dem()`. Each cell counts once, by its highest query point.

### 3 December 2026: per-cell tilt and ground slope of a grid map

- **`Segmentation.query_tilt(indices, ply_filepath, radius=0.10, world_transform=)`**: surface tilt at query
  points, the angle from horizontal of the plane fitted to the full-resolution points within `radius`, as a
  DataFrame (`index`, `tilt`, `n_points`; NaN for an unclassified cell). It wraps `to_annotations` ->
  `load_stratified_neighborhoods` -> `measure_all("get_plane_angles")`. The tilt is folded to 0-90 degrees
  (`min(e, 180 - e)`: a plane facing down, e.g. under an overhang, gets its angle from horizontal, not 90-180), and
  is NaN below `min_points` (default 10) points in the sphere.
- **`Segmentation.query_slope(points, indices=None, window_m=8.0)`**: slope of the ground (degrees) at query
  points, from the top surface smoothed over `window_m` (`measurements.smoothed_surface_normals`).
  With `query_tpi`, each per-cell structure measure is now one call.

### 3 December 2026: plane-angle example pages per map cell

- **`visualizations.plane_angle_examples(..., plan=, view_m=, plan_res=, cell_size=, titles=)`**: with a
  `context_ply`, the plan view is an image of the full-resolution top surface (`plan="ortho"`, the new default;
  `OrthoMap`, brightest point per `plan_res` pixel, small gaps filled) instead of dots (`plan="points"`);
  `view_m` sets the view size, `cell_size` outlines the map cell holding each annotation, `titles=False` leaves
  the columns unlabelled. Without colony cells the side view shows the points in their own colours, and the
  legend lists only what is drawn.

### 3 December 2026: views by camera group and by distance

- **`Annotation.get_image_matches(..., camera_group=, sort=)`** and the same for **`select_views`**: `camera_group`
  keeps only that group's cameras (a camera type, a photo group such as `"auv"`, `"enabled"` or `"all"`), its
  disabled cameras included (e.g. the AUV photos aligned into a diver plot), so a point's AUV training view is
  `select_views(cams, occluder=occ, camera_group="auv")[1]`. `sort="distance"` orders views by the distance from
  the camera centre (nearest first, e.g. for the sharpest crops) instead of relevance (the default, unchanged);
  obstructed views still come last, and the occlusion test runs in that order. Every match now has `distance`,
  in world units (metres for a scaled model) whichever frame is projected in (`cameras.world_distance`).
- **Camera groups moved to `substrata.cameras`**: `camera_groups`, `resolve_camera_group` (still importable from
  `grouppredict`), and `cameras_in_group`, the same lookup remembered on the `Cameras`, so asking per annotation
  does not re-assign camera types each time.

### 3 December 2026: train with an external test set; reuse another classifier's features

- **`substrata train --sets A.txt --test-sets B.txt`** (point-feature classifiers): every point of the `--sets` files
  is trained on and every point of the `--test-sets` files is the test set, e.g. train on one site and test on
  another. The collated `training_annotations.csv` then has a `split` column (`settings.TRAIN_SPLIT_COLUMN`:
  `train` / `validation` / `test`) that fixes each point's split instead of the hash of its `split_key`
  (`read_training_points`); without `--test-sets` nothing changes. With a fixed split the calibration statistics
  come from the training points' photos only (the test photos stay unseen), and the test points are written to
  `test_predictions.csv` (id, label, training class, prediction, confidence, photo and pixel, `p_<class>` per
  class) with `test_points_stats.pdf`.
- **`substrata train --feature-cache DIR`**: reuse (read only) the cached point and calibration features of another
  classifier folder for the same points at the same resolution (`cached_features(..., extra_cache_path=)`), instead
  of extracting them again; their ground resolutions (`gsd_cache.json`) are reused the same way, so points whose
  plot has since been rebuilt keep the resolution they were trained at.

### 3 December 2026: cover against depth from a classified map

- **`Segmentation.cover_profile(groups=, order=, window=2.0, step=0.25, block=5.0, n_boot=500, ci=90, min_cells=100,
  seed=0)`**: each class's (or group's) share of the classified cells in sliding depth windows, with confidence
  intervals from a spatial block bootstrap (the map's `block` x `block` m squares resampled, over per-block count
  tables, so millions of cells take seconds). `order` chooses the groups reported; all groups count towards the
  totals. Depth = minus the world z.
- **`Segmentation.depth_quantiles(..., quantiles=(0.1, 0.5, 0.9), band=0.5)`**: the depths above which those
  shares of each group's cover lie; each depth band counts by the group's cover in it, not by its number of cells,
  and cover is interpolated linearly within a band (between band edges). Block-bootstrap intervals as above.

### 3 December 2026: blind evaluation samples and accuracy of a classified map

- **New module `substrata.accuracy`** with **`stratified_sample(cells, zones, shares, n, seed, groups=,
  min_per_stratum=3)`**: a stratified random sample of map cells (depth zone x mapped group; classes without a
  share of their own form `REST`); each group's points are spread over the zones in proportion to the square root
  of their cell counts, at least `min_per_stratum` per stratum; each point keeps its stratum, the stratum's cell
  count and its inclusion probability. `blind_set_and_key` splits it into the set to label (empty labels, nothing of
  the map) and the key.
- **`substrata blind-sample SEG.csv --zones ... --share GROUP=FRACTION ... --seed N`** writes
  `<plot>_blind_eval.csv` (sidecar: `purpose: evaluation_only`, `never_train`) and the key in
  `.annos/blind_keys/` (a subfolder, so it is not listed as a set); a set that already has labels is never
  overwritten.
- **`accuracy.map_accuracy(key, labels, groups=, classes=)`**: the design-based estimators of Stehman (2014) for
  a labelled blind set: overall, user's and producer's accuracy, error-adjusted cover (overall and per depth zone,
  as domain estimates) with 95 % intervals, and the confusion matrix as estimated area proportions; unknown labels
  (UNK) are left out and reported. Building blocks `proportion` and `ratio`. **`substrata accuracy SET.csv
  [--groups CSV] [--classes A,B,...]`** writes `<set>_accuracy.csv`, `_cover.csv` and `_confusion.csv` next to the key.
- **`accuracy.misclassification_rates(key, labels, classes, groups=, band_edges=(80,))`**: P(reference | map) from a
  labelled blind set (stratified ratio estimator), pooled within depth bands; mapped classes without sampled points
  are listed and left uncorrected. **`accuracy.correct_cover(map_cover, depth, key, labels, classes, ...)`**: a map's
  cover profile (e.g. `Segmentation.cover_profile`) corrected with those rates, with intervals from resampling the
  blind points within their strata.

### 1 December 2026: colony patches from a segmentation; plane angles relative to the seabed

- **`Segmentation.to_patch_annotations`**: connected patches of one class (or a group of classes, `groups=`) in a
  top-down grid segmentation (`segment --sampling xy_grid`) as annotations, one per patch at its centroid (mean x, y,
  median z of its cells), with the patch area (cells x cell², projected on the horizontal plane) in
  `measurements["SA_in_cm2"]` for `get_radius_from_2d_surface_area`, and `meta_data["n_cells"]`. Options:
  `min_area_m2`, `connectivity` (8 or 4), `cell_size` (default the sidecar's `segmentation.cell_size`, now kept on
  `Segmentation.cell_size` by `from_annotations`).
- **Seabed reference for plane angles:** `Annotations.get_reference_normals(pcd, window_m=8.0)` sets each annotation's
  `reference_normal`, the normal of the cloud's top surface smoothed over `window_m`
  (`measurements.smoothed_surface_normals`): the slope of the ground, independent of the radius the annotation's own
  points are sampled with. `get_plane_angles(..., reference_normal=)` then also returns
  `measurements.plane_orientation_relative`: `elevation_rel` (angle between plane and reference), `azimuth_rel` (facing
  relative to downslope, -180..180) and `slope`; `measure_all` stores them. Without a reference the 6-tuple is
  unchanged.
- **`visualizations.plane_angle_examples`**: sanity-check page of measured annotations: plan view of the sampled points
  in their own colours with the colony's outline (patches keep their cells in memory, `patch_cells`), side view along
  the dip with the points on the colony vs around it, the fitted plane and the reference; the title gives the colony's
  share of the sampled points.
- **Per-cell TPI of a grid segmentation:** `Segmentation.surface_grid()` (the query points of `segment --sampling
  xy_grid` as a height grid) and `Segmentation.query_tpi(window_m=0.55)`: each cell's topographic position index (Weiss
  2001; `measurements.tpi_grid`: height minus the mean of the other cells in a square window, whatever their class),
  aligned with `query_labels`: per class, how far its surface stands above its surroundings, without colonies.
- **`Segmentation.to_annotations(indices=)`**: annotations for a subset of the query points (e.g. a random sample of
  cells per class, for per-cell full-resolution plane angles).
- **`Annotations.load_stratified_neighborhoods(ply, radius=None, rounds=None)`**: full-resolution neighbourhoods from a
  stratified PLY, reading only the clusters they overlap (each once for all annotations), instead of scanning the whole
  file (`load_undecimated_neighborhoods`); colours and normals kept, world frame as `coords`. `footprint="patch"`
  (with `z_band=`) reads the columns over a patch's own cells instead (a top-down cookie-cutter of the colony outline).

### 27 November 2026: colonies as a layer of annotation sets

- **Colony layer** (`colonylayer.py`): colonies are kept with an annotation set, one per row (keyed by its id), in
  `<stem>.colonies.csv` (status, flags, sizes, vote, anchor, centroid, the row's own position and photo) and
  `<stem>.colonies.npz` (the points), with settings in the sidecar's `colonies:` section. This replaces the separate
  colonies CSV (`type: colonies`, colony columns inside, `<stem>.points.npz`), which was never released.
  - **In place** (targeted annotations, e.g. corals scored one by one or sequenced colonies): `segment_in_place` grows
    each row's colony at its point, writing as it goes; `add_colony_rows` adds colonies found by hand as new rows (the
    set's next id).
  - **Moving points:** `set_status` with `accepted` moves a point to its colony's anchor when the set has
    `move_to_anchor`; rejecting it, or `restore_positions`, puts it back with its photo.
  - **Derived** (sampling sets: intercepts, image points): `derive_colonies` grows a set of colonies of its own, or
    into a set grown in place. `link_points` links the points to the colony they lie on with `match-annotations`'
    columns (`manual_id`, `manual_id_conf = colony`, `matched_to`), keeping links made before.
    `derive_labels` labels colonies from their linked points (a label set by hand is kept).
  - **The set's flags:** `same_colony:<id>` (two rows on one colony), `label_vs_vote`, `points_disagree`, `orphan`;
    `no_colony` for a point that grew none.
  - **Overgrown outlines:** a colony still at the edge of the largest box that mostly covers colonies already found
    is flagged `overgrown`. Derived, it is added `rejected` and gets no links. On sa3_40m (467 colonies derived from
    coral intercepts), 6 of the 7 colonies at the box edge covered 1–8 colonies found before them.
  - **Export:** `layer_table` / `export_wide` give one table for analysis.
- **`substrata colonies`**:
  - new options: `--points` (was `--seeds`), `--in-place` / `--derive` / `--into`, `--labels` (was
    `--seed-labels`), `--move-to-anchor`, `--regrow`, `--link-only`, `--relink`, `--export-wide`;
  - the default follows the sidecar type (intercepts and image points: derived);
  - running it again does only what is new, and reviewed colonies are never grown again (`--overwrite` is gone).
- `settings.COLONY_ON_COLONY_M` (1 cm): a point this close to a colony's points lies on it.

### 26 November 2026: coral colonies

- **`substrata colonies`** (`colonies.py`): coral colonies in 3-D from seed points (e.g. the coral intercepts). Each
  colony is outlined by SAM2 in the main cameras' photos and decided on the stratified cloud by agreement between the
  photos; a point classifier labels it (a vote over 40 points: label, its share, the share of coral). One row per
  colony at its anchor (`<id>.annos/<id>_colonies.csv`, labels left for review) with its sizes (planar and top-down
  area, maximum diameter, height), its agreement between photos and review flags (`views_disagree`, `not_coral`,
  `mixed_label`, `truncated`). Seeds on a colony already found join it. (Kept since 27 November as a colony layer.)
  Settings: `settings.COLONY_*`. On 29 test colonies of sa3_40m (seeds: coral intercepts and close-up targets) the
  label matched the seed's in 27; of the other two, one was not coral (coral share 0.17) and one was split between two
  coral classes (label share 0.47); every outline judged wrong by eye had an agreement below 0.8.
- **Interactive speed** (`ColonySegmenter`): photos read at SAM2's input size (~1024 px); SAM2 encodings and decoded
  photos kept between colonies; the line of sight tested only for the seed when choosing photos; the cloud read in a
  1 m box, enlarged to 2 m only while the colony reaches its edge; a colony grown again with corrections
  (`session=`) reruns only the second round. On sa3_40m: a new colony ~1–3 s (was ~10 s), a correction ~0.5 s.
- **Colonies ready before they are asked for**: `ColonySegmenter.prepare(seed, stop=)` reads the cloud and the first
  photos around a seed, encodes them and grows the colony, leaving the session of the colony under correction alone;
  `segment()` at that seed then returns it at once. `stop()` ends it between photos. `segment(..., classify="later")`
  keeps the classifier's inputs in `pending_vote` for `vote()` later (`colonylayer.set_vote()` writes it, with its
  `not_coral` / `mixed_label` flags).
- **Planar area** is measured on the plane of the colony and the surface within 10 cm of it
  (`settings.COLONY_PLANE_RING_M`), so a colony's size does not depend on how much cloud was read around it.
- **Project YAML `main_camera_groups`**: the camera groups of the plot's main survey photos (e.g.
  `[photos_PGRAM01, photos_PGRAM02]`), used by `substrata colonies` when not given `--camera-groups`.

### 24–25 November 2026: package review

A review of the whole package (calculations checked on synthetic data with known answers; every fix below has a test
that failed before it, mostly in `tests/test_review_*.py`).

**Calculations fixed**
- **Gap fraction** (`calc_gap_fraction`): the "fill" gap fraction flooded the canopy as sky when a seed fell on a covered
  pixel (an opaque 0–45° canopy gave 0.25 instead of 0.75), and with `color_output=True` (the default) benthic points of
  a colour close to the grey sky counted as sky. Both fractions now come from a binary raster (`hemispherical_cover`,
  `gap_fractions`), independent of the display options. The docstring now says what is measured (sky / disk area in an
  equidistant projection; it depends on point density).
- **Neighbourhood of an annotation** (`Annotation.reduce_point_cloud_to_radius`): filtered the world-frame cloud around
  the original-frame coordinates, so with a world transform it kept no points.
- **TPI / TRI**: return NaN (with a warning) when less than 75 % of the annulus holds points
  (`annulus_coverage`, `settings.TPI_MIN_ANNULUS_COVERAGE`; `min_annulus_coverage=None` turns it off). A one-sided
  annulus near the edge of the cloud gave a slope-biased TPI (0.084 m on a smooth plane). `OrthoGrid` per-cell TPI: the
  annulus now runs from half the cell side to half the window side (it was empty); it needs `neighborhood_scale >= 2`.
  On real colonies (10 close-up targets of sa3_40m, cylinder neighbourhoods as documented) TPI/TRI, Ra/Rq, plane
  angles and dispersion are unchanged by the review (≤ 1e-4); all 166 close-up targets of sa3_40m and sa4_20m have
  ≥ 83 % annulus coverage. A spherical neighbourhood on a steep slope now gives NaN (the sphere clips the annulus).
- **Plane fits without normals** (roughness, plane angles, RANSAC): crashed, or gave an arbitrary sign (153° instead of
  27°); the normal now faces +Z. `conduct_PCA` uses `eigh` (complex results on near-degenerate clouds).
- **Depth regression**: positive depths gave an up vector pointing down (the flip meant to catch this never ran); they are
  now negated with a warning (`normalize_depth_sign`).
- **Vector dispersion** accepts open3d clouds; its figure shows the directional deviation (0–180°) like the metric.
- **`geom`**: `Transform @ Transform` composed in the reverse order; `Vector.dot` included w; two constructors changed
  their inputs.
- **Point clouds**: colours of 16-bit or float PLYs were wrong in capped/streamed loads and neighbourhood extraction;
  `subsample_pointcloud_by_radius` dropped the true nearest neighbour; normals were scaled by scaled transforms
  (now inverse-transpose, renormalised); `stream_extract_neighborhoods_ply` used the wrong radius in cylinder mode;
  `get_intercept` could miss points and return a hit up to one step behind the surface (now an exact capsule search);
  `get_z_intercept` hung on an empty cloud.
- **Reproducibility**: `decimate` (and `metashape-export`'s decimation) is seeded (`--seed`, default 0, recorded in
  the header) and keeps exactly the requested number of points; the figures' decimation is seeded too. New `dec*` files
  differ from existing ones, so results computed on them (orientation, intercepts) can shift slightly.
- **Orthos**: a narrow, tall plot was cut off (pixel size from x only); markers were half a pixel off.
- **Training**: the train / validation / test split was drawn per point, so points of one photo fell in several splits
  and the reported metrics were optimistic. It is now per photo (`train --split-by photo|plot|point`; `point` = the old
  behaviour), recorded in the summary and the model. The probe's C is cross-validated grouped by photo.
- **Resampling scales**: `calibrate`, `train --validate/--test`, `curate` scores and `segment`'s dense views now resample
  photos of other cameras exactly as `predict` does (they used another scale). Recalibrate calibrated models used on
  wider cameras. Ground resolution falls back to `scale_factor` when there is no world transform.
- **`colors`**: the cloud and markers are in the same (world) frame with metre radii (`-n` and `--markers` mixed
  frames); outlier cards are dropped from the per-patch medians (the old rule almost never fired); the fit RMSE is
  stored.
- `curate` reviews the train split only (`--all-splits`), so the test set is not edited using the model's errors.
- `firefish --target-depth` accepts 20 or -20 (the documented example crashed); `masks` reuses masks only from the same
  classifier file; same-named photos no longer share feature caches or crops (`stale_crops` deleted valid crops of
  same-named photos in other folders).

**Data safety**
- **Annotation CSVs** keep every column, row, quoted cell and BOM through load and save: a comma in a label or path broke
  reloading, a BOM header did not load, and `save()` dropped columns it did not know (e.g. `include_cam_in_training`).
  Duplicate ids warn and are kept. Concurrent edits are locked (`fileio.path_lock`).
- One atomic writer (`substrata.fileio`) that keeps the file's permissions (the old ones left 0600 files), now used for
  annotation CSVs, meta.json / cams.xml, crops, camsync / curate / train / masks outputs, the stratified index and PLY
  outputs; `save_config_to_yaml` patches the project YAML in place (comments, unknown keys, relative paths and the
  colour fit's quality keys kept).
- `segment`'s recoloured PLY keeps 16-bit colours.

**Changed**
- Pixels: a point is in view for 0 ≤ u < width; photos are read in their stored grid (EXIF orientation ignored, as the
  projection does); matched keypoints are mapped to full-size pixels with the half-pixel offset (camsync / video poses
  shift by about half a reduced pixel). EXIF `DateTimeOriginal` is read from the Exif IFD, with sub-seconds.
- CLI options are spelled with hyphens (`--output-pdf`, `--min-conf`, `--use-chunk-transform`, …); the underscore
  spellings still work.
- `Camera.get_image_matches` returns `[]` instead of None; camera subsets no longer re-parent the original's cameras;
  nested loops over `Cameras` / `Annotations` work.
- One definition of the world transform's scale (`frames.uniform_scale`, `frames.metres_per_unit`), set on the
  project's cameras, markers and annotations (`ProjectInitializer.propagate_metres_per_unit`); the occlusion test's
  minimum margin is in metres.
- New helpers: `StratifiedPly.prefix_for_budget`, `OrthoMap(display_rotation=, units=)`.
- FireFish's offset search starts from the earliest camera and record times (it used the first in file order).
- View ranking (`cameras._relevance`): the squared distance to the camera over `fx * fy` (the area a pixel covers
  there) times the centre penalty. It added the depth (a length) to the squared distance, so the ranking depended on
  the chunk's units. On sa3_40m, 97 % of 400 points keep their best view (99.5 % within their camera type). Training
  views already stored in annotation CSVs are kept; views chosen anew (crops, predict, substrata-explore) can differ.
- **TPI / TRI are weighted by area** (`calc_tpi_and_tri(raster_cell_size=0.01)`, `settings.TPI_RASTER_CELL_SIZE`): the
  annulus points of each 1 cm XY cell are replaced by their mean, so densely photographed parts no longer weigh more.
  On 83 close-up targets of sa3_40m the points per cell varied 5x within an annulus; TPI_abs changed by 0.02 m
  (median, on values of about 0.19 m; up to 0.32 m), and 5 mm, 1 cm and 2 cm cells agreed within 2 mm.
  `raster_cell_size=None` gives the earlier per-point values. A warning is logged when fewer than half of the cells
  hold points (cells finer than the cloud).

**Measurements separate from figures**
- Every QC figure shows exactly the reported value: figures take the measurement's result (`elev_deg=`, `plane=`,
  `errors=`, `residuals=`, `result=`) and otherwise call the measurement function, never a copy of it. Roughness and
  dispersion figures no longer refit on a decimated cloud; depth-regression, camera-residual, benthic-fraction and
  colour-summary numbers come from the measurement.
- Metric functions only compute; their display images are built by figure functions in `visualizations`
  (`tpi_figure`, `benthic_fraction_figure`, `render_gap_fraction`). Signatures and return values unchanged.
- New pure helpers: `distances_to_plane`, `plane_orientation`, `annulus_plane`, `tpi_point_values`,
  `vector_dispersion_from_normals`, `normal_deviation_deg`, `regression_errors`, `pcd_correspondence` (the align QC
  statistics, previously computed only inside a plotting function), `camera_residuals`, `benthic_fraction_from_results`,
  `color_calibration.correction_residuals`, `OrthoGrid.label_counts`.
- Figure and report code that lived in compute modules (depth residuals, scalebars, colour cards, camsync and
  training reports, align QC, curation sheets) is in `visualizations`; the old methods delegate to it.
- `substrata.imagecrops`: the crop arithmetic used by training and prediction (it lived in `visualizations`).
- `substrata.visualizations` is a package of themed submodules (`clouds`, `colorcards`, `photos`, `depth`,
  `terrain`, `gapfraction`, `benthic`, `sampling`, `reports`, `runreports`, `alignment`) behind the same front
  module; `from substrata import visualizations` and every `visualizations.<name>` work as before. Each submodule
  names the measurement functions its numbers come from.
- Compute modules import figure libraries only when drawing: `import substrata.measurements` takes 0.07 s instead of
  1.2 s (substrata-explore imports it).
- Fixed: `intercepts --slope` drew `slope_pca.png` from a refit on the already aligned cloud (about 0°), not the stored
  `slope_elevation_deg`; the classifier stats PDF crashed with NumPy ≥ 2.3.

**Consistent names** (old names stay as deprecated aliases; old keywords still work and raise a `DeprecationWarning`
once, `substrata.compat.renamed_kwargs`)
- One name per concept: `output_path` / `output_dir` for what a function writes, `progress` for progress bars, unit
  suffixes `_m`, `_mm`, `_px`, `_deg`, `_s` (e.g. `point_size_m`, `offset_s`), `transform` for a 4×4 argument.
- Lower case: `conduct_pca`, `conduct_xy_pca`, `get_best_fit_plane_pca`, `get_radius_from_2d_surface_area`,
  `principal_axis_xy`, `calc_scale_factor`, `get_time_diff_s`.
- `Cameras` / `Annotations`: `.apply_transform` / `.reverse_transform` (were `transform_coords` /
  `get_original_coords`; single cameras and annotations keep `transform_coords`).
- Helpers used across modules (or by substrata-explore) have public names (e.g. `photo_folder_name`,
  `lens_distortion`, `pixels_to_normalized`, `PLY_TYPES`); the underscore names remain.

**Removed** (unused: checked in substrata, substrata-explore, the tests, docs and notebooks)
- About 5,000 lines (the package is 600 lines smaller despite the new helpers; the tests grew from 13,400 to 17,300
  lines): the SIFT / heat-map experiments in `segmentation`, 16 unused figure functions, 30 functions in `measurements` (old grid,
  transect and intercept code, `measurements.slerp` (duplicate of `geom.slerp`), `get_fractal_dimension`, …), the
  `Video` / `Frame` classes and other unused `Camera(s)` / `Annotations` methods, unused `geom` constructors and
  `PointCloud` helpers. `measurements` has an `__all__`.

### 24 November 2026

- **`substrata images --layout pages`** (`annotationpages.py`): one A4 page per annotation - the best overview photo
  zoomed on the point (most relevant unobstructed view of the main camera type, as `crops` chooses it; `--zoom`,
  at least 0.5 m or 2.5x the close-up's frame), the close-up's full frame (box = the crop below) and the close-up at
  100% (1 photo pixel = 1 dot at 300 dpi); point marked, scale bars from camera distance, header with plot,
  annotation, label, depth and `--info` columns. `--layout auto` (default) makes pages when the stored views are
  close-ups (a `cams2annos` camera-targets set, or stored photos of a non-main camera type), else the grid as
  before; `--closeup GROUP` names the close-up cameras for any set (points without one get overview-only pages).
  A stored close-up is shown also when its camera is disabled (a pose camsync estimated), with a note to check it.
  The overview prefers views with the point clear of the photo edge (`settings.PAGES_CLEAR_OF_EDGE_PX`).
  `--labels` / `--ids` select annotations in both layouts; `--occlusion` / `--camera-type` as for `crops`.
- **Display contrast** (`imageadjust.py`, `substrata images --contrast`): `auto_contrast(img, method,
  reference=)` with `stretch` (default: one luminance stretch, colours kept), `stretch-rgb`, `clahe`, `none`;
  statistics from a reference image so crops of one photo match its full frame; new methods via
  `@register_contrast_method`.

### 20 November 2026

- **`substrata track-video` camera poses** (`videopose.py`; `--no-poses` to leave out): each stop's camera position
  and orientation (`cam_x .. cam_qw`, `pose_px` in `stops.csv`) and per camera setting a lens calibration
  (`videotrack.json`: `lenses`), from the stop frames' matches with the survey photos (3D from the photos' depth
  maps): one lens (fisheye + SuperView stretch) fitted with all poses, then each frame's pose. SAV03: 3 px
  reprojection error, the two frames of a stop 4 cm / 1.3 deg apart.
- **`substrata track-video`**: a camera's videos over a plot are one *sequence* (its stops numbered in order over
  the videos, `seq_stop`); stops with no frame placed get an estimated position (`placed` = `estimated`,
  interpolated in time between the sequence's placed frames); each stop's heading and footprint (`heading_deg`,
  `width_m`; cached tracks get them on the next run); maps draw each sequence as a smooth line through its numbered
  stops. The stops set of a plot is now added to (new stops, updated stop columns, backed up) instead of left alone;
  points are never moved, relabelled or re-added once removed. Fix: a stop placed on one plot only by frames kept
  while still could lose to its unplaced copy on another plot.
- **`track-video` stops sets mark estimated positions with `is_extrapolated`** (True / False), as intercepts and
  camera targets do (was a `placed` column, removed from existing sets when run again).
- **`track-video` `diver` column** (`stops.csv`, the stops sets): the diver each camera filmed, from `labels.json` in
  `--out` (named in substrata-explore's video player).

### 19 November 2026

- **`substrata track-video`** (`videotrack.py`): videos filmed over plots (a GRAV camera filming coral sampling)
  placed on them: GoPro keyframes (one a second), camera motion and stops (still >= 10 s), which plots each video is
  on (12 probe frames), LoFTR matches with the plots' survey photos (turned north-up; a seed grid, then tracking
  round the last position), the frame centre followed to the cloud. Outputs: `stops.csv`, `track.csv`,
  `videos.csv`, a map per plot, `README.txt`, `videotrack.json` (substrata-explore `--videos`), H.264 proxies
  (`--proxy`) and the stops as each plot's point set `<id>.annos/<id>_video_stops.csv` (never overwritten).

### 18 November 2026

- **`substrata camsync --match-images`** (`imagesync.py`): close-ups posed from image matches with the GoPro frames
  instead of copying the pose of the frame at the same EXIF time. Steps:
  - the time offset from the images: SIFT on every close-up / frame pair (whole frame at 1600 px), each close-up
    voting with its scores / its best; the highest peaks are confirmed with LoFTR on up to 12 close-ups
    (`--time-offset` skips the search, `--offset-window` narrows it);
  - each close-up matched with kornia's LoFTR (or DISK + LightGlue, `--matcher`) to the frames within `--frames` s
    (round where close-ups usually lie in a frame, then the whole frame, turned as step 1 found them: sa4's GoPro
    was upside down; then frames up to `--wide-frames` s off), then PnP on the frames' rays to the cloud;
  - checks (inliers, error, range, the second matcher's aim across the view; `--no-check`);
  - close-ups with no aligned frame near their time are reported as `no frames`, with the unaligned frames;
  - `<id>_camsync_images.pdf`; after a confirmation, the poses in the meta JSON (backed up first; cameras without a
    good pose get a null pose, disabled) and `<id>_camsync_poses.json`.

  Dry runs (19 November): sa3_40m offset -81 s, 82 of 83 close-ups posed (they had been synced at -121 s by hand;
  those poses were 1-5 m off); sa4_40m -3 s, 82 of 90; sa4_60m -2 s, 26 of 46 (13 without an aligned frame near
  their time: Metashape aligned 331 of its 478 frames). Camera to reef about 0.30 m. kornia is an optional
  dependency (the `match` extra).
- **`camsync --match-images --pose-frames`** (`framepose.py`, `frameretrieval.py`): the GoPro frames Metashape left
  unaligned at the close-ups' times are posed in substrata (LoFTR with the survey photos and aligned frames, pixels
  followed to the cloud, PnP pooled over photos that agree; gaps chained from their edges 1 s at a time, only on
  frames that photos with their own pose agree on; a frame with no posed frame within 10 s placed by DINOv2
  retrieval of the survey photos). Only used in the run, not saved. `--frame-photos` picks the sensors matched with
  (default: those showing the reef in at least 60% of the best sensor's detail, so not an AUV's photos from 3 m);
  `--frame-calibration OTHER.cams.xml` borrows the frames' lens where none was calibrated, and
  `--frame-calibration-orientation auto` (default) tells from the frames whether it was mounted turned 180 deg
  there. sa3_40m hold-out: frames 2-3 mm from Metashape's poses (median). sa4_60m dry run: 101 of 129
  unaligned frames posed, close-ups 45 of 46 posed (26 without; offset -3 s with all frames voting); the 26 posed
  either way aim within 1.3 mm (median, 2.4 cm max). sa3_60m, where Metashape aligned none of its 701 frames
  (lens from sa3_40m): offset -82 s (sa3_40m, same day: -81), 390 of 452 frames posed (11 placed by retrieval, the
  rest chained), close-ups 74 of 83 posed (66 confirmed by the second matcher), ~67 min. Orientation, all frames
  treated as unaligned, another plot's lens: turned chosen on sa4_60m, sa4_40m and sa3_40m (17 of 17 frames fit
  turned better); a lens the same way up kept as given (sa4_60m with sa4_40m's: 2 of 5, not clear).
- **Close-ups without a good match still get a pose, marked** (`camsync --match-images`; `--no-estimate`: none):
  `estimated` (no match: the frame's pose at its time + offset and the rig, the close-up's median pose relative to
  its frame over the posed close-ups; sa3_40m / sa4_40m leave-one-out: aims 4-6 cm from its matched aim, median,
  against 21-23 cm for the frame's pose copied) or `unverified` (the matchers disagree; LoFTR's pose kept). Saved
  disabled, with `pose_status` in the meta JSON (`matched` for the posed), read back on load; `cams2annos` marks
  the points of estimated poses `is_extrapolated` (as `intercepts` does); `metashape-import-poses` sets them disabled (`--posed-only`: not at all). The check PDF
  also shows posed close-ups at an unusual range.
- **`Cameras.save`**: a camera whose pose changes or is cleared loses its `center_crs` (the CRS centre exported
  from Metashape, which belonged to the old pose).
- **`substrata metashape-import-poses`** (`metashape_scripts/import_camera_poses.py`): the poses file into the .psx
  (cameras by key, label checked). The GoPro frames' transforms in the three plots' .psx equal those in cams.xml, so
  the poses land in the same frame.
- A sensor without a calibration in cams.xml gets its nominal lens (`focal_length` / `pixel_width`, no distortion;
  `Sensor.calibration_class` "nominal") instead of none. Its cameras still see nothing until they have a pose.
- `Cameras.save` writes a null pose for a camera whose pose was taken away (`imagesync.clear_pose`).
- Removed `segmentation.estimate_macro_camera_pose_from_gopro` (and its helper `_perform_detailed_sift_matching`):
  never called, and it did not work. It returned OpenCV's world-to-camera translation as the camera's position, and
  reported success whatever the result. Its outlier threshold (2 px at the macro photo's full resolution, for
  features found at 800 px) let almost no correct match through. On five sa3_40m close-ups every pose was wrong
  (reprojection errors of 570-73,000 px).
- **`substrata cams2annos`** (alias `cams-to-annos`) and **`PointCloud.camera_targets(cams)`**: the points a camera
  group's photos aim at (default the close-ups in `<id>.closeup/`): where the ray through each photo's centre (or
  `--pixel`) first meets the cloud, refined to the surface point nearest the ray, as an annotation set
  `<id>.annos/<id>_<group>[_<tag>]_targets.csv` with each photo as its point's view (`image_match`; `cam_filepath`,
  `cam_x`, `cam_y`). A ray through a gap is tried 3x wider (3 mm up to 3 cm). Sidecar `type: camera_targets`,
  `purpose: training_only`. sa3_40m: 78 of its 83 close-ups (10 s once the cloud is loaded).

### 17 November 2026

- **Unmarked image sets**: `imagesets.is_image_set(folder)`; a folder with `<id>.photos/` (or `<id>.annos/` with a
  `*_points.csv`) and neither `<id>.yaml` nor `<id>.ply` is an image set with the defaults (no camera, gsd_mm or
  classes), and `read_image_set` reads it (`yaml` None) instead of raising. substrata-explore lists these.

### 16 November 2026 (afternoon)

- **`substrata predict --camera-group GROUP`** (`grouppredict.py`) predicts a set's points from one camera group's
  photos only, including cameras disabled in the project (e.g. AUV photos aligned into a diver plot). A group is a
  camera type, a camera system (a resolution), a photo folder / file-prefix group, `enabled` or `all`.
  - `--view-mode segment` (default) chooses and combines views exactly as `substrata segment` does; `predict` does
    as `substrata predict` does.
  - Results go to `<set folder>/predictions/<set>__<group>__<mode>.csv` (+ `.json` with the run's settings and
    counts), with each point's views available and used. The set's CSV is not touched.
- `segmentation.classify_query_points`: segment's matching and classification of query points, now shared with
  the above (segment's results are unchanged). `_match_points_to_cameras_multi` can include disabled cameras and
  count each point's cameras in view; `_classify_dense_views` also returns the fused probabilities.
- `Annotations.predict` / `_collect_image_matches`: `enabled_cameras_only` (default True, as before).
- Version 0.2.0.dev2 (substrata-explore's camera choice for predictions needs it).
- **Cameras that cannot project are skipped** instead of stopping `crops`, `predict` and `segment`: an enabled
  camera whose sensor has no calibration in cams.xml (`sensor` None) or that was loaded with a placeholder pose
  (null in meta.json) sees nothing (`cameras.can_project`). `pixel_hits` leaves them out of its stack (it fell back
  to one camera at a time and failed in the lens model: sa3_60m's 83 close-ups and 701 video frames);
  `get_pixel_coords` returns None, `project_points` NaN / not in view. A placeholder pose with a sensor
  would have projected from the origin.

## 0.2.0.dev1

### 16 November 2026

- **Lens model: Metashape's frame camera model exactly.** P1 now goes with x and P2 with y (they were the other way
  round: OpenCV's order), and K4, P3, P4 and the skew B2 are read from cams.xml and used. Every projection
  (`get_pixel_coords`, `project_points`, `pixel_hits`) and its inverse (`pixel_to_ray`, now Newton's method,
  exact to ~1e-12 px) follow it; the macro-camera PnP (`segmentation`) undoes the distortion itself instead of
  passing OpenCV coefficients in OpenCV's order. Checked against Metashape 2.2's own `Calibration.project` for every
  Samoa sensor (to 4e-12 px; `tests/test_lens_metashape.py`, with the reference values in `tests/data/`) and on real
  photos (the tie points of sa3_20m: residuals now equal Metashape's, e.g. 100 → 25 px RMS on PGRAM02, 5.5 → 1.4 px
  on the AUV camera). Pixels move by a few px on most sensors, up to ~20–100 px near the edges, 546 px on sa3_20m's
  PGRAM02.
- **In view only before the lens folds back**: the in-view bound is the radius where the radial distortion's
  derivative turns 0 (`Sensor.r2_max`), else 1.005 × the longer image side (was the width: the top and bottom of
  portrait video frames were out of view). Beyond the fold, points far outside the field landed in the image: on
  sa3_20m's PGRAM02, 879 of its 1,695 training views were points ~50° off the axis.
- **`substrata reproject-views`** (`lensfix.py`): moves the training views stored in a plot's annotation CSVs to the
  corrected pixels, clears those the corrected model does not see the point in (listed to look at again), backs up
  first; `--dry-run`. See the command-line docs.
- Version 0.2.0.dev1 (substrata-explore requires it: its views and crops are the corrected model's).

## 0.2.0.dev0

### 13–14 November 2026

- **One projection core** in `cameras.py`: `get_pixel_coords`, `project_points` and `pixel_hits` share the same
  distortion and relevance code (identical results, tested against the previous implementations in
  `tests/test_projection_equivalence.py`). The cameras' arrays are stacked once per `Cameras` (cached, rebuilt when
  cameras or transforms change); world-frame `pixel_hits` is ~35x faster (15 ms → 0.4 ms for 3,000 cameras).
- (Found then, fixed in 0.2.0.dev1: the lens model's P1 / P2 order, K4 and B2.)
- **`substrata train` with a kept label map** (`--label-map … --keep-map`) no longer stops with "No bolded training
  labels were derived" when the classes file is flat (every class at the root, as in a simple classes.csv): the
  map sets the training classes.
- **`fit_point_probe`**: the regularisation search by hand (stratified folds, macro-F1), as `LogisticRegressionCV`
  did; scikit-learn 1.9 raised for two-class problems.
- Tests: the point-cloud tests remove their stub modules after loading; the curation tests skip without torch.

### 12–13 November 2026

- Refactoring for substrata-explore, several bug fixes, the slope orient function (see the git history).
