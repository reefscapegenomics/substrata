import os

# measure_all parallelism. Capped (rather than -1 = all cores) because the
# measurements are memory-heavy: gap fraction shares the full point cloud across
# threads, and the plotly/Kaleido QC images (when enabled) each spawn a headless
# browser subprocess. Running one per core exhausts RAM on many-core machines.
DEFAULT_MEASURE_N_JOBS = 4

DEFAULT_INLIER_RANGE = 0.01
DEFAULT_TPI_RADIUS_INNER = 0.1  # metres; excludes focal object from neighbourhood
DEFAULT_TPI_RADIUS_OUTER = 0.5  # metres; outer limit of annulus neighbourhood
# TPI/TRI: smallest fraction of the annulus area (equal-area polar cells, see
# measurements.annulus_coverage) that must hold points for a valid result. Below
# it the annulus is one-sided (e.g. near the edge of the cloud) and the
# neighbourhood mean is biased by the slope, so NaN is returned.
TPI_MIN_ANNULUS_COVERAGE = 0.75
# TPI/TRI: XY cell size (metres) for area weighting: the annulus points of each cell
# are replaced by their mean before any statistic, so densely photographed parts do
# not weigh more. None weights every point equally (the default before 0.2.0).
TPI_RASTER_CELL_SIZE = 0.01

# calc_benthic_fraction: annulus neighbourhood + grid sampling of the surface.
DEFAULT_BENTHIC_RADIUS_INNER = 0.1  # metres; excludes the focal object
DEFAULT_BENTHIC_RADIUS_OUTER = 0.5  # metres; outer limit of the sampled annulus
DEFAULT_BENTHIC_SAMPLE_SPACING = 0.05  # metres; XY grid spacing of sample points
DEFAULT_BENTHIC_INTERCEPT_RADIUS = 0.02  # metres; XY search radius for z-intercept
# Height-weighted "interaction cover": colony base level + below-base weight falloff.
DEFAULT_BENTHIC_BASE_PERCENTILE = 10  # percentile of inner-radius z = colony base level
DEFAULT_BENTHIC_BASE_FALLOFF = 0.20  # m; depth below base where height weight reaches 0

# --- OrthoGrid (gridded per-cell rasters: DEM / density / labels) --------------
DEFAULT_ORTHO_CELL_SIZE = 0.1  # metres; default OrthoGrid cell side length
DEFAULT_SEG_CELL_SIZE = 0.05  # metres; default point-cloud segmentation query spacing

# --- Animation (animated matplotlib figures) ----------------------------------
DEFAULT_ANIM_FPS = 15          # frames per second for exported GIF/MP4
DEFAULT_ANIM_DURATION = 5.0    # seconds; default fill length of an animation
DEFAULT_ANIM_SECONDS_PER_CATEGORY = 1.0  # sweep="categories" default per class

ANN_DEFAULT_COL_ORDER = {
    "id": 0,
    "orig_x": 1,
    "orig_y": 2,
    "orig_z": 3,
    "label": 4,
}

FIREFISH_DEFAULT_COLS = [
    "date",
    "time",
    "unixtime",
    "depth",
    "altitude",
    "altitude_conf",
]
CAM_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"

ANN_ID_POST_FIXES = ["_left", "_right"]

LEN_ORIENT_LINE = 10

RANSAC_N = 3
RANSAC_ITERATIONS = 1000

MAX_DIST_FROM_ORIGIN_FOR_INTERCEPT_SEARCH = 5
MAX_SEARCH_RADIUS_FOR_INTERCEPT_SEARCH = 0.1

DEFAULT_INTERCEPT_SEARCH_RADIUS = 0.005
# get_z_intercept(surface="top"): the top surface is the TOP_SURFACE_RANK-th highest candidate point, so a single
# stray point above the surface does not decide it (as Occluder.first_hit takes the 3rd point along a ray)
TOP_SURFACE_RANK = 3
# Annotations.get_visibility_from_above: footprint radius, the height above a point at which a surface obstructs
# it, and how far above the point to look (metres)
VISIBILITY_RADIUS_M = 0.03
VISIBILITY_THRESHOLD_M = 0.05
VISIBILITY_MAX_HEIGHT_M = 2.0
# substrata cams2annos (PointCloud.camera_targets): the ray through a photo's centre meets the cloud where a cloud
# point is this close to it (metres; then 3x, up to the max, for a ray through a gap)
CAMERA_TARGET_SEARCH_RADIUS = 0.003
CAMERA_TARGET_MAX_SEARCH_RADIUS = 0.03
DEFAULT_REPROJECTION_THRESHOLD_UNCERTAIN = 0.01
DEFAULT_REPROJECTION_THRESHOLD_DISCARD = 0.5
# segment / predict view choice: only query points within this distance (world units, metres) of a camera are
# projected into it (a spatial pre-filter; views farther away never win on relevance). None = project all points.
SEGMENT_MAX_VIEW_DISTANCE = 12.0
# segment / predict occlusion test of the kept views: "zbuffer" (coarse depth buffer per camera, numpy; fast) or
# "raymarch" (pcd.get_intercept per view: ~30 ms each, days for millions of views)
SEGMENT_OCCLUSION_METHOD = "zbuffer"
SEGMENT_ZBUFFER_CELL_PX = 24        # depth-buffer cell (photo px)
SEGMENT_ZBUFFER_POINTS = 20_000_000  # cloud subsample rendered into the depth buffers

DEFAULT_DEPTH_ACCURACY_THRESHOLD = 0.3
FIREFISH_DEPTH_ALTITUDE_OUTLIER_THRESHOLD = 4.0
FIREFISH_MIN_NUM_CAM_MATCHES = 100
# Camera-derived altitude (camdist) matched to the FireFish Ping2 echosounder:
# beam half-angle from the 25 deg (-3 dB) full beamwidth, a low percentile of the
# in-beam distances as a first-return proxy, and the sonar position relative to
# the camera centre in the camera frame (x: image right, y: image down, z: view
# direction; metres). The offset is rig-specific, so it defaults to zero.
FIREFISH_BEAM_HALF_ANGLE = 12.5
FIREFISH_DISTANCE_PERCENTILE = 5
FIREFISH_SONAR_OFFSET_M = (0.0, 0.0, 0.0)
# FireFish depth sensor position relative to the camera centre (camera frame,
# metres); depths are regressed against sensor positions (lever-arm correction).
FIREFISH_DEPTH_SENSOR_OFFSET_M = (0.0, 0.0, 0.0)

# --- Classifier training (substrata train) ------------------------------------
TRAIN_DEFAULT_PATTERN = "*_slope_intercepts.csv"
TRAIN_CLASSES_FILE = "classes.csv"
TRAIN_IMAGE_SIZE = 224  # pixels; classifier input resolution (fastai item resize)
# Default crop equals the classifier input, so crops are cut at the exact size
# the model consumes (no down-scaling of a larger region).
TRAIN_CROP_SIZE = TRAIN_IMAGE_SIZE  # pixels; square crop centred on (cam_x, cam_y)
TRAIN_CROP_JPEG_QUALITY = 95
TRAIN_CROP_JOBS = -1  # parallel workers for crop generation (-1 = all cores)
TRAIN_DELETE_PREVIEW = 5  # example paths shown before deleting redundant crops
# Tree entries with at least this many occurrences are shown; --min-count only
# controls which shown entries are bolded (i.e. used as training labels).
TRAIN_MIN_VISIBLE_COUNT = 1
TRAIN_SPLIT = (80, 10, 10)  # train / validation / test percentages
# `train --split-by`: what shares a split (the collated CSV's split_key). "photo":
# all points of a photo (neighbouring points of one photo look alike, so a
# per-point split puts near-copies in train and validation and inflates the
# metrics); "plot": all points of an annotation file's plot; "point": each
# point on its own (the behaviour before 2026-11, to reproduce older runs).
TRAIN_SPLIT_BY = "photo"
TRAIN_SPLIT_BY_CHOICES = ("photo", "plot", "point")
# Random seed of the fastai crop classifier's training (recorded in the summary)
TRAIN_SEED = 0
TRAIN_CROP_DIRS = ("training_crops", "validation_crops", "test_crops")
# `train --arch`: a DINOv2 / DINOv3 backbone (point-feature classifier, the
# default; a short-hand of POINT_ARCH_ALIASES or a torch.hub name) or a
# torchvision architecture (fastai crop classifier, e.g. resnet34).
TRAIN_DEFAULT_ARCH = "dinov2_vitb14_reg"
TRAIN_DEFAULT_CROP_ARCH = "resnet34"  # default of the fastai crop classifier
TRAIN_DEFAULT_EPOCHS = 10
TRAIN_DEFAULT_MODEL_FILE = "crop_classifier.pkl"  # fastai crop classifier

# --- Point-feature classifier (DINOv2 features read at the annotated pixel) ---
POINT_DEFAULT_MODEL_FILE = "point_classifier.pt"
POINT_ARCH_PREFIX = "dinov"  # --arch values starting with this use point features
# `train --arch` short-hands -> backbone (torch.hub entry point)
POINT_ARCH_ALIASES = {
    "dinov2": "dinov2_vitb14_reg", "dinov2-s": "dinov2_vits14_reg",
    "dinov2-b": "dinov2_vitb14_reg", "dinov2-l": "dinov2_vitl14_reg",
    "dinov2-g": "dinov2_vitg14_reg",
    "dinov3": "dinov3_vitb16", "dinov3-s": "dinov3_vits16",
    "dinov3-b": "dinov3_vitb16", "dinov3-l": "dinov3_vitl16",
    "dinov3-h": "dinov3_vith16plus",
}
POINT_HUB_REPO = "facebookresearch/dinov2"  # torch.hub repo (or a local clone)
# DINOv3: the backbone code comes from this GitHub repo (or a local clone; only
# its backbone module is imported, which needs nothing beyond torch). Its
# weights are gated: after accepting the licence (POINT_DINOV3_ACCESS_URL) put
# the downloaded dinov3_<arch>_pretrain_lvd1689m-*.pth in torch.hub's
# checkpoints folder, or point the environment variable below at the file, its
# folder or the download link.
POINT_HUB_REPO_DINOV3 = "facebookresearch/dinov3"
POINT_DINOV3_WEIGHTS_ENV = "SUBSTRATA_DINOV3_WEIGHTS"
POINT_DINOV3_ACCESS_URL = (
    "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/")
# model-input context window per point (a multiple of the patch size: 14 for
# DINOv2, 16 for DINOv3; 448 is both)
POINT_WINDOW_PX = 448
# Without a ground resolution, the window covers this fraction of the median
# training image width (448 px windows: ~0.25 on 9568 px diver photos, ~1 on
# 2816 px AUV frames - the best scales in the samoa tests).
POINT_CONTEXT_FRACTION = 1 / 6
POINT_BATCH_SIZE = 64  # windows per backbone forward pass
POINT_IMAGE_PREFETCH = 32  # photos decoded ahead of the GPU (bounds memory)
POINT_PROBE_CS = (1e-4, 1e-3, 1e-2, 0.1, 1.0)  # logistic-regression C grid
POINT_PROBE_CV = 5  # cross-validation folds for choosing C
POINT_CALIB_IMAGES = 500  # photos sampled for feature (calibration) statistics
POINT_CALIB_PER_IMAGE = 4  # random patches per sampled photo
POINT_CALIB_MARGIN = 0.1  # random patches avoid this fraction of each image edge
POINT_FEATURES_DIR = "point_features"  # feature caches, under train --output
# Photos without a ground resolution whose width differs from the training
# photos' median width by more than this share (another camera) are resampled so
# the window covers the same share of their width; within it (the training
# camera) the classifier's fixed scale is used, as in training.
POINT_WIDTH_TOLERANCE = 0.25
# A projected annotation must land within this many px of its cam_x/cam_y for
# the camera distance (ground resolution) to be trusted.
POINT_GSD_PIXEL_TOL = 5.0
# mm/px mode needs a ground resolution for at least this fraction of points
POINT_GSD_MIN_FRACTION = 0.9
# Optionally place each training point at a fixed pseudo-random offset from its
# window centre (at least POINT_TRAIN_OFFSET_MARGIN_PX from the edge), as cells
# of the dense maps sit anywhere in their tiles. Off: in 5-fold CV over 2362
# samoa diver points (14 classes) it gave dense maps +1.5 accuracy but equal
# macro-F1, and cost per-point classification 3 macro-F1 (centred+offset
# augmentation was worse still).
POINT_TRAIN_OFFSETS = False
POINT_TRAIN_OFFSET_MARGIN_PX = 28
# Dense per-photo maps: tiles of POINT_WINDOW_PX overlap by this much (model px,
# rounded down to whole feature cells) and are blended with centre-peaked weights
POINT_DENSE_OVERLAP_PX = 112
POINT_DENSE_TILE_BATCH = 16  # tiles per backbone pass
# `segment` with a point classifier: views (best cameras) fused per query point
SEG_POINT_VIEWS = 3
MASKS_DEFAULT_DIR = "masks"  # `substrata masks` output folder (under the CWD)
MASKS_INDEX_FILE = "masks.json"  # classes, colours and cell size per photo
MASKS_COVER_FILE = "masks_cover.csv"  # per-photo class fractions
# --- Curation (`substrata curate`, run in the classifier folder) ---
# Decisions (accept / relabel / exclude) on training points, one JSON object per
# line, latest per point wins; keyed by photo file name + rounded pixel, so they
# survive regenerated training sets, renumbered ids and moved photo folders.
CURATION_FILE = "curation.jsonl"
CURATION_DIR = "curate"  # scores, tiles and pools (under the classifier folder)
CURATION_POINTS_FILE = "points.csv"  # per-point scores of the training points
CURATION_META_FILE = "meta.json"
# Thumbnails of the model input windows, in one SQLite file (one file per
# thumbnail wastes space on large-cluster file systems, e.g. exFAT: 256 KB each)
CURATION_TILES_FILE = "tiles.sqlite"
CURATION_POOLS_DIR = "pools"  # unlabelled points sampled from photos (--mine)
CURATION_TILE_PX = 224  # thumbnail size (the window is downscaled to it)
CURATION_TILE_QUALITY = 85  # JPEG quality of the thumbnails
CURATION_ACTIONS = ("accept", "relabel", "exclude", "clear")
# Reasons offered for excluding a point (any text is accepted)
CURATION_EXCLUDE_REASONS = ("mixed", "misplaced", "unclear", "photo", "other")
CURATION_CV_FOLDS = 5  # cross-validated probabilities (grouped by photo)
# Splits whose points `substrata curate` scores and lists for review (None: all).
# Only the train split by default: relabelling held-out points where the model
# disagrees would tune the validation / test labels towards the model.
CURATION_SPLITS = ("train",)
# Neighbourhood ring: positions this far from the point (model px; 2 feature
# cells at the default 448 px window) in CURATION_RING_N directions
CURATION_RING_RADIUS_PX = 28
CURATION_RING_N = 8
CURATION_KNN = 10  # neighbours for label consistency and novelty
# A point "looks clean" (summary only, never auto-accepted) when both hold
CURATION_CLEAN_P = 0.8  # cross-validated probability of its own class
CURATION_CLEAN_RING = 0.8  # mean probability of its class around it
# Summary counts only (the queues are sorted, not cut): suspect labels and
# mixed neighbourhoods (about the lowest quartiles in the samoa tests)
CURATION_SUSPECT_P = 0.2
CURATION_MIXED_RING = 0.25
# --mine: unlabelled points sampled from photos and clustered
CURATION_MINE_IMAGES = 2000  # photos sampled
CURATION_MINE_PER_IMAGE = 12  # points per photo (jittered grid)
CURATION_MINE_CLUSTERS = 60
CURATION_MINE_PCA = 64  # dimensions before k-means
TRAIN_ANNOTATIONS_FILE = "training_annotations.csv"
# Editable label->training-class map (selection + hierarchical collapse). Seeded
# from the label tree, hand-tunable, and read by both training and evaluation.
TRAIN_LABEL_MAP_FILE = "training_label_map.csv"
# the annotation CSVs a training run read (label edits from substrata-curate)
TRAIN_SOURCES_FILE = "training_sources.json"
TRAIN_SUMMARY_FILE = "training_summary.pdf"  # per-run settings + per-class counts
TRAIN_SUMMARY_CLASSES_PER_PAGE = 40  # category bars per training-summary PDF page
TRAIN_CM_ANNOTATE_MAX = 25  # max classes for per-cell count labels on the matrix
TRAIN_EXAMPLES_PER_CLASS = 10  # example crops shown per category in the PDF
TRAIN_EXAMPLE_ROWS_PER_PAGE = 8  # category rows per example-images PDF page
# `train --pdf`: contact sheet of the training crops per training class
TRAIN_CROPS_PDF_FILE = "training_crops.pdf"
# Records the crop size of the crop folders, as crop filenames do not include it
TRAIN_CROPS_INFO_FILE = "training_crops.json"
# Attribute of an exported classifier (fastai learner) holding its training crop size
CLASSIFIER_CROP_SIZE_ATTR = "substrata_crop_size"
TRAIN_PDF_COLS = 11  # crops per row (A4 portrait)
TRAIN_PDF_ROWS = 15  # rows per page
TRAIN_PDF_MAX_PER_CLASS = TRAIN_PDF_COLS * TRAIN_PDF_ROWS  # one page per class
TRAIN_PDF_THUMB_PX = 128  # crops are downscaled to this size in the PDF

# Label-tree (CATAMI hierarchy) rendering and consolidated-CSV layout.
TRAIN_LABEL_COLUMN = "label"
# Per annotation row: whether its image match (cam_filepath / cam_x / cam_y) is
# used for training. A missing column or empty cell counts as True; only
# false / 0 / no excludes the row.
TRAIN_INCLUDE_COLUMN = "include_cam_in_training"
TRAIN_LEVEL_COLUMNS = [f"CATAMI_LEVEL_{i}" for i in range(1, 8)]
TRAIN_CROP_IMAGE_EXTS = (".jpg", ".jpeg", ".png")
TRAIN_ANN_COLUMNS = [
    "id",
    "orig_x",
    "orig_y",
    "orig_z",
    "label",
    "label_conf",
    "world_x",
    "world_y",
    "world_z",
    "cam_filepath",
    "cam_x",
    "cam_y",
    "depth",
    "split_key",  # optional: rows sharing a key share a split (see plan_crops)
    "cam_gsd_mm",  # optional: ground resolution of the photo at the point (mm/px)
    "domain",  # optional: camera system of points mined from other photos (curate)
]
# optional column of a training annotations CSV: "train" / "validation" / "test" fixes a point's split (instead of
# the hash of its split_key); written for `substrata train --test-sets` (every --sets point "train", every
# --test-sets point "test")
TRAIN_SPLIT_COLUMN = "split"

# CoralNet point exports (`substrata train --coralnet`)
CORALNET_DEFAULT_PATTERN = "*.csv"
CORALNET_LABEL_COLUMNS = ("Label code", "Label")  # newer / older exports
CORALNET_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
CORALNET_POINTS_DIR = "coralnet_points"  # converted CSVs, under --output

# ANSI styling for bolded (training-label) entries in terminal tree output.
TRAIN_BOLD = "\033[1m"
TRAIN_RESET = "\033[0m"

# --- Annotation crops, thumbnails and predictions (substrata crops/predict) ---
CROP_SIZE_DEFAULT = (800, 800)  # pixels (w, h); centred on the image match
# Prediction input: a centre crop of the stored crop when it is large enough,
# otherwise cut from the source photo. Matches the training crop size.
PREDICTION_CROP_SIZE_DEFAULT = (TRAIN_CROP_SIZE, TRAIN_CROP_SIZE)
CROP_JPEG_QUALITY = TRAIN_CROP_JPEG_QUALITY  # avoid extra loss vs training crops
# Annotation sets of a project: <id>.annos/ holds the point CSVs with their
# sidecars (<csv>.yaml), crops (<csv stem>.cropped/) and edit backups (backup/)
ANNOS_DIR_SUFFIX = ".annos"
CROPS_DIR_SUFFIX = ".cropped"  # default crops dir: <annotations csv stem>.cropped
# Per-annotation-set metadata: <annotations csv filename>.yaml (e.g. x_ann.csv.yaml),
# keeping the .csv so it never clashes with the project's <id>.yaml
ANNOTATION_SIDECAR_SUFFIX = ".yaml"
THUMBNAIL_MAX_SIZE = (1024, 768)  # pixels; bounding box, aspect ratio is kept
THUMBNAILS_DIR_SUFFIX = ".thumbnails"  # default thumbnails dir: <id>.thumbnails
# --- Display contrast (imageadjust.auto_contrast) ------------------------------
CONTRAST_METHOD_DEFAULT = "stretch"  # none / stretch / stretch-rgb / clahe (or a registered method)
CONTRAST_CUTOFF_PERCENT = 0.5  # stretches: percent of darkest / brightest clipped
CONTRAST_STATS_MAX_PX = 1_000_000  # reference subsampled to this many pixels for the statistics
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = 8
# --- Annotation pages (substrata images --layout pages; annotationpages.py) --
PAGES_DPI = 300  # page raster; the bottom panel shows its photo at 100% (1 px = 1 dot)
PAGES_SIZE_MM = (297.0, 210.0)  # A4 landscape
PAGES_ZOOM_M = 0.5  # overview zoom width (m) at least; else ZOOM_CLOSEUP x the closeup's frame width
PAGES_ZOOM_CLOSEUP = 2.5
PAGES_ZOOM_FRACTION = 0.25  # overview zoom without a metric scale: this share of the photo width
PAGES_JPEG_QUALITY = 85
PAGES_CLEAR_OF_EDGE_PX = (1500, 1000)  # overview: prefer views with this crop around the point inside the photo
PAGES_CLOSEUP_GROUP = "closeup"  # the camera group cams2annos targets by default
# Default label set: next to the annotations CSV, in <id>.annos/, else the
# project folder (legacy); see ProjectInitializer.default_classes_path
CLASSES_FILE = "classes.csv"
# Views per annotation. Cropped (substrata crops): the best views of the main camera type only (the training
# view first); review tools show more (VIEWS_*) and cut the others from the photo on the fly. Predicted
# (substrata predict): the best views of any camera, combined into one prediction.
MAX_PHOTOS_TO_CROP_DEFAULT = 5
CROPS_PER_OTHER_TYPE = 0
VIEWS_MAX_DEFAULT = 10
MAX_PHOTOS_TO_PREDICT_DEFAULT = 10
# View selection (crops, training views). Occlusion is tested on the plot's
# stratified PLY subsample (substrata.stratified.Occluder): a view is blocked when at
# least OCCLUSION_BLOCKED_MIN subsample points lie on its line of sight. Only
# the OCCLUSION_CHECK_VIEWS most relevant views of a point are tested.
# 3: a single surface crossing the line of sight leaves ~4-5 subsample points;
# real obstructions far more (median 20 in a judged sample)
OCCLUSION_BLOCKED_MIN = 3
OCCLUSION_CHECK_VIEWS = 40
# Camera types: sensors with the same resolution (either orientation) and a
# focal length within this fraction count as one type (e.g. two identical
# cameras, or one AUV camera across missions). Views are chosen from the
# set's main camera type; other types add at most VIEWS_PER_OTHER_TYPE views
# (shown; cropped: CROPS_PER_OTHER_TYPE).
CAMERA_TYPE_FOCAL_TOL = 0.03
VIEWS_PER_OTHER_TYPE = 3
MAIN_CAMERA_TYPE_SAMPLE = 200  # points used to find a set's main camera type
# How per-crop predictions combine into one prediction per annotation:
# "weighted" (relevance-weighted mean of class probabilities) or "first".
PREDICTION_AGGREGATION = "weighted"
IMAGE_POINTS_DEFAULT = 25  # points per image for image-only predict
CROP_METADATA_VERSION = 1  # version of the JSON stored in a crop's EXIF

# Scale-bar QC figures (`substrata scalebars`): metres of cloud shown around each
# target (the same for every bar, so all pages share one zoom)
SCALEBAR_VIEW_RADIUS_M = 0.15

# Whole-plot overviews (`substrata views`, `ProjectInitializer.overview_pointcloud`):
# points read from a stratified PLY (a prefix: the largest complete round that fits)
OVERVIEW_POINTS = 20_000_000
# `substrata multiview`: points read per plot, the page (inches, A4; turned to
# landscape when the plots fit larger) and the resolution the orthoprojections are
# rasterised at (pixels per inch on the page; coarser when the points are sparser)
MULTIVIEW_POINTS = 5_000_000
MULTIVIEW_PAGE_SIZE = (8.27, 11.69)
MULTIVIEW_DPI = 300
# Slope-plane fit (`measurements.slope_plane_fit`, `substrata multiview --slope`):
# the plot's top surface is smoothed over this window (m; relief smaller than it,
# corals and boulders, is left out) on an elevation model of this cell (m) before
# its tilt relative to the slope plane is measured
SLOPE_FIT_WINDOW_M = 2.0
SLOPE_FIT_CELL_M = 0.25
# ... and over this window (m) for the variation of its downslope direction (aspect
# P90): wider, so that on gentle slopes metre-scale relief does not dominate it
SLOPE_ASPECT_WINDOW_M = 5.0
# Plot area (`measurements.footprint_dimensions`, `substrata multiview`): the cell (m)
# whose occupied count gives the area
FOOTPRINT_CELL_M = 0.25

RGL_SCALEBARS = [
    ["target 3", "target 4", 0.500],
    ["target 5", "target 6", 0.500],  # w/ yellow ruler
    ["target 7", "target 8", 0.499],  # w/ color scale
    ["target 31", "target 33", 0.20],  # top-left
    ["target 32", "target 34", 0.20],
    ["target 31", "target 32", 0.07],
    ["target 33", "target 34", 0.07],
    ["target 35", "target 37", 0.20],  # bot-left
    ["target 36", "target 38", 0.20],
    ["target 35", "target 36", 0.07],
    ["target 37", "target 38", 0.07],
    ["target 39", "target 41", 0.20],  # top-right
    ["target 40", "target 42", 0.20],
    ["target 39", "target 40", 0.07],
    ["target 41", "target 42", 0.07],
    ["target 43", "target 45", 0.20],  # bot-right
    ["target 44", "target 46", 0.20],
    ["target 43", "target 44", 0.07],
    ["target 45", "target 46", 0.07],
]

# `substrata align` / registration.py (surface registration of repeat surveys):
# points read per cloud, spacing of the final fit (m), and the distance within which
# a point counts as matching (m)
ALIGN_POINTS = 2_000_000
ALIGN_VOXEL_M = 0.03
ALIGN_MATCH_M = 0.05
# relief maps: height minus its mean over this Gaussian sigma (m), clipped (m)
ALIGN_RELIEF_SIGMA_M = 0.6
ALIGN_RELIEF_CLIP_M = 0.4
# scales searched, relative to the scale bars; smallest share of the smaller plot that
# must overlap
ALIGN_SCALE_RANGE = (0.25, 4.2)
ALIGN_MIN_OVERLAP = 0.15
# a fit scoring less is not stored without --force. On 245 pairs of Curacao timepoints
# the one wrong fit scored 0, the right ones 0.48 or more
ALIGN_MIN_SCORE = 0.45
ALIGN_MIN_REFINED_MATCH = 0.3
# a best placement less distinct than this is reported
ALIGN_DISTINCT = 1.5
# patches in which left-over shifts are measured (m), and the length taken for a target
# without any scale (m)
ALIGN_PATCH_M = 2.5
ALIGN_ASSUMED_LENGTH_M = 25.0

# PLY header comment marking a cloud whose RGB already has the project's YAML
# color_correction baked in (decimate -c), so loading must not apply it again
PLY_COLOR_CORRECTED_COMMENT = "substrata color_correction applied"

# --- ColorChecker Classic (24 patches) ----------------------------------------
# Reference sRGB (D65, 8-bit) from published ColorChecker tables; see e.g.
# https://www.babelcolor.com/colorchecker-2.htm (BabelColor / X-Rite references).
# Patch (u, v) are normalized chart coordinates: u along top edge (6 columns),
# v down the left edge (4 rows), both in [0, 1].
#
# Rows are top-to-bottom; columns left-to-right (X-Rite layout).
COLORCHECKER_CLASSIC_PATCHES = [
    # row 0
    ("dark skin", 1 / 12, 1 / 8, 115, 82, 68),
    ("light skin", 3 / 12, 1 / 8, 194, 150, 130),
    ("blue sky", 5 / 12, 1 / 8, 98, 122, 157),
    ("foliage", 7 / 12, 1 / 8, 87, 108, 67),
    ("blue flower", 9 / 12, 1 / 8, 133, 128, 177),
    ("bluish green", 11 / 12, 1 / 8, 103, 189, 170),
    # row 1
    ("orange", 1 / 12, 3 / 8, 214, 126, 44),
    ("purplish blue", 3 / 12, 3 / 8, 80, 91, 166),
    ("moderate red", 5 / 12, 3 / 8, 193, 90, 99),
    ("purple", 7 / 12, 3 / 8, 94, 60, 108),
    ("yellow green", 9 / 12, 3 / 8, 157, 188, 64),
    ("orange yellow", 11 / 12, 3 / 8, 224, 163, 46),
    # row 2
    ("blue", 1 / 12, 5 / 8, 56, 61, 150),
    ("green", 3 / 12, 5 / 8, 70, 148, 73),
    ("red", 5 / 12, 5 / 8, 175, 54, 60),
    ("yellow", 7 / 12, 5 / 8, 231, 199, 31),
    ("magenta", 9 / 12, 5 / 8, 187, 86, 149),
    ("cyan", 11 / 12, 5 / 8, 8, 133, 161),
    # row 3
    ("white", 1 / 12, 7 / 8, 243, 243, 242),
    ("neutral 8", 3 / 12, 7 / 8, 200, 200, 200),
    ("neutral 6.5", 5 / 12, 7 / 8, 160, 160, 160),
    ("neutral 5", 7 / 12, 7 / 8, 122, 122, 121),
    ("neutral 3.5", 9 / 12, 7 / 8, 85, 85, 85),
    ("black", 11 / 12, 7 / 8, 52, 52, 52),
]

# Marker-quad bounds in patch-grid UV space.
#
# Patch UV [0,1]×[0,1] maps to the printed 6×4 colour-patch grid, which is
# SMALLER than the full card (there is a border/frame around the patches).
# These four values locate the TL and BR survey targets in that same UV space.
# Values outside [0,1] mean the target sits outside the printed patches.
#
# All distances below are in mm; fine-tune from the plane-view plot.
#   Full card:          130 × 75 mm
#   Printed patch grid: ~102 × ~50 mm
#   Marker quad span:   200 (u) × 70 (v) mm  (from scalebar pairs)
#   TL target → left patch edge:  ~49 mm
#   TL target → top patch edge:   ~15 mm
_PATCH_GRID_W = 90
_PATCH_GRID_H = 60
_TL_TO_PATCHES_LEFT = 52
_TL_TO_PATCHES_TOP = 5
_MARKER_SPAN_U = 200
_MARKER_SPAN_V = 70

COLORCHECKER_MARKER_U_MIN = -_TL_TO_PATCHES_LEFT / _PATCH_GRID_W
COLORCHECKER_MARKER_V_MIN = -_TL_TO_PATCHES_TOP / _PATCH_GRID_H
COLORCHECKER_MARKER_U_MAX = (_MARKER_SPAN_U - _TL_TO_PATCHES_LEFT) / _PATCH_GRID_W
COLORCHECKER_MARKER_V_MAX = (_MARKER_SPAN_V - _TL_TO_PATCHES_TOP) / _PATCH_GRID_H

# substrata colors (color_calibration): the cards are read from the full-resolution PLY in a box around their
# targets (plus this margin, metres); only points within FACE_TOL_M of the fitted chart face count; each patch
# is measured in the inner square of its cell (PATCH_FRACTION of the cell pitch); the patch grid is shifted by
# up to REFINE_M (in REFINE_STEP_M steps) to where the patches are most uniform
COLOR_CALIBRATION_BOX_MARGIN_M = 0.03
COLOR_CALIBRATION_FACE_TOL_M = 0.0015
COLOR_CALIBRATION_PATCH_FRACTION = 0.6
COLOR_CALIBRATION_REFINE_M = 0.003
COLOR_CALIBRATION_REFINE_STEP_M = 0.0005
# the refinement scores a larger square (this fraction of the pitch), which reaches the patch edges unless it
# is centred, so the most uniform position is the centred one
COLOR_CALIBRATION_REFINE_FRACTION = 0.9
# a patch needs this many face points in its square, and is left out as saturated when more than
# SATURATED_FRACTION of its points have a channel at SATURATED (8-bit) or above
COLOR_CALIBRATION_MIN_POINTS = 50
COLOR_CALIBRATION_SATURATED = 250
COLOR_CALIBRATION_SATURATED_FRACTION = 0.1
# the correction model (color_calibration.MODELS) and the Huber constant of its robust fit (in robust SDs)
COLOR_CALIBRATION_MODEL = "srgb_affine"
# a card whose leave-one-card-out ΔE00 is more than this times the median of the other cards' is flagged
COLOR_CALIBRATION_INCONSISTENT_FACTOR = 2.0
COLOR_CALIBRATION_HUBER_K = 1.345
# QC PDF: face-on card renders (metres per pixel) and the before/after plot preview (points of the
# stratified PLY's prefix)
COLOR_CALIBRATION_RENDER_PX_M = 0.0005
COLOR_CALIBRATION_PREVIEW_POINTS = 4_000_000

# Per card: [tl, bl, tr, br, name]  (name is optional).
RGL_COLOR_CALIBRATIONS = [
    ["target 34", "target 33", "target 32", "target 31", "top-left"],
    ["target 38", "target 37", "target 36", "target 35", "bottom-left"],
    ["target 42", "target 41", "target 40", "target 39", "top-right"],
    ["target 43", "target 44", "target 45", "target 46", "bottom-right"],
]

# path-repair: recursive image search for repairing camera image paths.
PATHREPAIR_IMAGE_EXTS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".dng",
    ".cr2",
    ".cr3",
    ".nef",
    ".arw",
    ".raf",
    ".orf",
)
# Directory names never descended into when indexing images (in addition to any
# dot-prefixed directory). Crop folders are excluded because `substrata train`
# writes crops whose basenames shadow the source photos.
PATHREPAIR_SKIP_DIR_NAMES = ("__pycache__", "node_modules") + TRAIN_CROP_DIRS
PATHREPAIR_MAX_REPORT_ROWS = 10  # example rows printed per old-dir -> new-dir mapping

# Camsync sanity PDF: pose/target image pairs rendered (--pdf-pairs), and how
# many pair rows fit on one PDF page
CAMSYNC_PDF_PAIRS = 9
CAMSYNC_PDF_PAIRS_PER_PAGE = 5

# Gap fraction: colour of the connected sky region in the projection image
# (display only). RdBu_r at -0.2 on a +-0.3 scale, i.e. the blue side of the
# TPI plot's colour map.
GAP_FRACTION_FILL_COLOR = (55, 131, 187)

# --- SAM2 (Segment Anything 2) ------------------------------------------------
SAM2_CHECKPOINT = os.path.expanduser(
    "~/Github/sam2/checkpoints/sam2.1_hiera_large.pt"
)
SAM2_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
# Images are downscaled to this max dimension before SAM2 embedding (SAM2
# resizes to 1024 px internally anyway, so this only saves decode/upsample time).
SAM2_MAX_IMAGE_DIM = 2048

# --- Colonies (substrata colonies; colonies.py) --------------------------------
# A colony is the cloud points inside SAM2's mask in most of the photos that see
# them. Distances in metres.
COLONY_PATCH_HALF_M = 0.5  # cloud read around a seed (a 1 m box) ...
COLONY_MAX_PATCH_HALF_M = 1.0  # ... grown up to a 2 m box while the colony reaches its edge
COLONY_POINT_SPACING_MM = 1.5  # stratified detail read (coarsest round this dense)
COLONY_INITIAL_VIEWS = 6  # most relevant photos where the seed is visible
COLONY_MAX_VIEWS = 10  # views added until each colony part is seen by MIN_SEEN
COLONY_MIN_SEEN = 3
COLONY_MIN_VIEW_ANGLE_DEG = 8.0  # initial views differ this much in direction
COLONY_VIEW_GAIN = 0.05  # a view is added if it sees this share of the under-seen
COLONY_VISIBILITY_TOL_M = 0.01  # z-buffer depth tolerance
COLONY_LINK_M = 0.01  # colony points closer than this are one piece
COLONY_SEED_ON_COLONY_M = 0.03  # the seed's piece must come this close to the seed
COLONY_PROMPT_POINTS = 6  # SAM2 prompt points per photo in the second round
COLONY_PREFER_LARGER = 0.05  # a larger mask wins within this agreement of the best
COLONY_IMAGE_MAX_PX = 1024  # photos read at about SAM2's own input size (it works at 1024)
COLONY_ENCODING_CACHE = 24  # SAM2 image encodings kept (GPU, ~16 MB each)
COLONY_CLASSIFY_POINTS = 40  # points classified per colony (point classifier)
COLONY_CLASSIFY_VIEWS = 2  # nearest views each classified point is read from
COLONY_CORAL_CLASSES = ("CORAL*", "CS*")  # classifier classes counted as coral
COLONY_ABSORB_M = 0.005  # a seed this close to a found colony joins it
COLONY_ON_COLONY_M = 0.01  # a point (e.g. an intercept) this close to a colony's points lies on it
# review flags: below these, a colony is flagged for review
COLONY_MIN_AGREEMENT = 0.8  # mean view agreement (leave-one-view-out IoU)
COLONY_MIN_CORAL_SHARE = 0.7
COLONY_MIN_LABEL_SHARE = 0.6
COLONY_AREA_CELL_M = 0.005  # raster cell of the planar / top-down areas
COLONY_PLANE_RING_M = 0.1  # planar area: the plane of the colony and the surface this close to it

# --- match-annotations (random points -> manual colony annotations) -----------
MATCH_LABEL_PREFIX = "CS"  # random-point label prefix(es) considered for matching
MATCH_MAX_DISTANCE = 1.0  # metres; max 3-D distance of a candidate manual annotation
MATCH_MAX_CANDIDATES = 5  # nearest manual annotations tested per random point
MATCH_FALLBACK_DISTANCE = 0.05  # metres; nearest-only match when no mask agrees
MATCH_MASK_TOLERANCE_PX = 10  # full-res px; point counts as inside a mask within this
MATCH_MAX_MASK_FRACTION = 0.5  # masks covering more of the image are ignored
# Columns appended to the matched CSV; a row with a non-empty manual_id or
# manual_id_conf counts as matched (skipped on a re-run unless --redo-all). Only
# the link is stored; the manual set it points to is the sidecar's `matched_to`.
MATCH_CSV_COLUMNS = ("manual_id", "manual_id_conf")
# Columns of older matched CSVs: copies of the manual annotation (dropped on save)
# and the former name of manual_id_conf (migrated on save)
MATCH_LEGACY_COLUMNS = ("manual_label", "manual_label_conf", "match_conf")
MATCH_REVIEW_CROP_PX = 600  # px; size of each image panel in the review PDF
MATCH_REVIEW_MIN_CROP_PX = 1000  # full-res px; minimum crop side (context)
