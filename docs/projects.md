# Projects & project files

A **project** is the unit substrata operates on: a single directory that holds
one reconstruction — its point cloud, camera poses, scalebar markers, and
annotations — together with the scale and orientation needed to turn it into a
measurable, real-world model. The {class}`~substrata.initializer.ProjectInitializer`
class is the factory that ties these pieces together, and both the command-line
tools and the tutorial notebooks start from it.

This page covers how a project is laid out on disk and the three ways to set one
up:

1. **Initialize it from Metashape** with `substrata metashape-export` — the
   quickest start: point at a Metashape `.psx` and get a complete project folder
   (point cloud, cameras, markers, and a starter YAML) in one command.
2. **Build it in Python, then save a YAML** — load the point cloud, cameras, and
   annotations, compute scale and orientation, and write out a project file you
   can reuse.
3. **Write the YAML by hand** — point at files you already have and describe the
   project declaratively. This section documents the minimum keys, the defaults,
   and the full schema.

Whichever route you take, the end result is the same: a `<project>.yaml` file
that lets you reload the whole project, fully scaled and oriented, with a single
call.

## What a project looks like on disk

A project lives in its own directory. By convention the directory is named
`site_location_depth_date` (e.g. `cur_sna_20m_20200303`), and that name is the
project **id**. A typical layout:

```text
cur_sna_20m_20200303/
├── cur_sna_20m_20200303.yaml          # project file (optional but recommended)
├── cur_sna_20m_20200303.ply           # dense point cloud
├── cur_sna_20m_20200303.strat.npz     # stratify index of the .ply (optional)
├── cur_sna_20m_20200303_dec50M.ply    # decimated copy (50M points)
├── cur_sna_20m_20200303.cams.xml      # Metashape camera poses
├── cur_sna_20m_20200303.meta.json     # camera metadata (paths/centers/transforms)
├── cur_sna_20m_20200303_markers.csv   # scalebar target coordinates
├── cur_sna_20m_20200303.photos/       # survey photos
├── cur_sna_20m_20200303.auv/          # more photo folders (one per group)
├── cur_sna_20m_20200303.closeup/
├── cur_sna_20m_20200303.thumbnails/   # downscaled photos, from `substrata thumbnails`
│   ├── cur_sna_20m_20200303.photos/IMG_0001.jpg
│   └── cur_sna_20m_20200303.auv/G0012345.jpg
├── cur_sna_20m_20200303_views.pdf     # QC reports etc. (<id>_<name>), from the CLI
└── cur_sna_20m_20200303.annos/        # annotation sets
    ├── classes.csv                                     # label codes (optional)
    ├── cur_sna_20m_20200303_ann.csv                    # manual annotations
    ├── cur_sna_20m_20200303_ann.csv.yaml               # their sidecar (optional)
    ├── cur_sna_20m_20200303_ann.cropped/               # their crops
    ├── cur_sna_20m_20200303_slope_intercepts.csv       # from `substrata intercepts`
    ├── cur_sna_20m_20200303_slope_intercepts.csv.yaml  # their sidecar (grid settings)
    ├── cur_sna_20m_20200303_slope_intercepts.cropped/  # their crops
    │   └── cur_sna_20m_20200303_17/                    # one folder per point id
    │       ├── cur_sna_20m_20200303.photos/IMG_0001.jpg
    │       ├── cur_sna_20m_20200303.photos/IMG_0002.jpg
    │       └── cur_sna_20m_20200303.closeup/DSC_0420.jpg
    └── backup/                                         # backups of in-place edits
```

The **point cloud** is `<id>.ply`. `substrata decimate` writes the `_dec50M.ply`
copy, which is what a project opened without a YAML loads when it exists. A PLY
reordered by `substrata stratify` stays `<id>.ply` and gains the small
`<id>.strat.npz` index; its first N points are already a uniform subsample, so it
needs no separate decimated copy (format: {doc}`stratified_ply`).

**Photos** sit in one or more folders named `<id>.<group>` (`.photos`, `.auv`,
`.closeup`, `.videoframes`, …). The cameras find them through the paths in
`<id>.meta.json`, so the folder names are only a convention. If those paths go
stale after a move, use `substrata path-repair`. Thumbnails mirror the same
folders: `<id>.thumbnails/<photo folder>/<filename>`.

**Annotation sets** live in `<id>.annos/`. This includes manual annotations, point
intercepts and matched points, and all of them are handled alike. Each is a point CSV
(an `id` column plus `x`/`orig_x`, `y`/`orig_y`, `z`/`orig_z`). Next to it sit its
optional sidecar (`<csv>.yaml`, with the set's `classes`, `cropped_path`,
`last_highest_id` and so on; see `substrata.sidecars`), its crops
(`<csv stem>.cropped/`) and the backups of in-place edits (`backup/`). `substrata
intercepts` always writes the sidecar of its CSV, recording the grid it was drawn
from. Point the CSV-based commands (`crops`, `predict`, …) at a set other than the
default with `--annotations`; they then use that set's own sidecar and crops folder.
Tools that list a project's annotation sets look only in this folder
(`ProjectInitializer.annotation_csvs()`). There is no default set: a project's
default annotations file is whatever the YAML's `annotations:` key names, e.g.
`annotations: cur_sna_20m_20200303.annos/cur_sna_20m_20200303_ann.csv`.

**Crops** (`substrata crops`) are stored per point and per photo:
`<crops>/<point id>/<photo folder>/<photo stem>_<x>_<y>.jpg`. A point seen in several
photos gets several crops (see `substrata crops` for which). Each one is named after the
photo it was cut from and the point's pixel in it (so a crop of a point that has since
moved no longer matches its view), and sits under the name of that photo's folder
(`<id>.photos`, `<id>.auv`, `<id>.closeup`, …). This way, two photo groups whose
cameras both produce an `IMG_0001.jpg` never overwrite each other's crops. Thumbnails
mirror the photo folders the same way. A crop's EXIF records, for example, whether the point
may be hidden in that photo, plus any prediction (see `read_crop_metadata`). Crops with the older names,
`<photo folder>/<photo filename>` or `<crops>/<point id>/<photo filename>`, are still
found and are not cropped again. The
crops folder defaults to `<csv stem>.cropped/` next to the CSV; to keep crops
elsewhere (for example a folder shared with reefview), set `cropped_path` in the
set's sidecar.

The **label set** (`classes.csv`) belongs to the annotation sets too, so by default
it sits with them. When neither the sidecar nor the YAML names one, the first
`classes.csv` found next to the annotations CSV, in `<id>.annos/`, or in the project
folder (legacy) is used. A label set shared across plots stays wherever it is, named
by the sidecar's `classes` key. A trained classifier has no default location: name
it in the sidecar (`classifier`), so it is always clear which model labelled a set.

Files the CLI writes for a project go in the project folder as `<id>_<name>`, e.g.
`<id>_scalebars.pdf`, `<id>_views.pdf`, `<id>_depth_residuals.pdf`,
`<id>_colorcal.pdf`, `<id>_camsync.pdf`, `<id>_cams.mp4` and `<id>_seg[_<tag>]_dec.ply`
(the segmentation itself is the annotation set `<id>.annos/<id>_seg[_<tag>]_points.csv`). Most of
these commands accept an output option to write somewhere else. The project YAML
also records links to other plots, but these are ids (`parent_id`, `baseline_id`),
not files. substrata looks for a folder with that id among the project's ancestor
folders and one level below each of them, so siblings are found too.

When you open a project by directory, `ProjectInitializer` first looks for a
`<dirname>.yaml` file inside it. If that file exists, it is used. If not, the
initializer falls back to **default naming conventions** (the filenames above)
and only registers the files it actually finds.

## Avenue 1 — initialize from Metashape with `substrata metashape-export`

The quickest way to start. `substrata metashape-export` initializes a complete
project folder directly from a Metashape `.psx` — the point cloud
(`<id>.ply`), camera calibration/poses (`<id>.cams.xml`, `<id>.meta.json`),
markers (`<id>_markers.csv`), and a starter project file (`<id>.yaml`) — all in
raw chunk-local coordinates. Scale and orientation are left for `substrata
orient` (or the Python workflow below) to compute afterward.

```bash
# In the project folder, next to cur_sna_20m_20200303.psx; then compute scale + orientation
cd cur_sna_20m_20200303
substrata metashape-export
substrata orient

# Or from anywhere: an explicit .psx, and the folder to write into
substrata metashape-export --psx /data/raw/cur_sna_20m_20200303.psx -o /data/projects/cur_sna_20m_20200303
```

The files are written into the current folder (or `-o DIR`), never into a new
subfolder; the project id is the folder name, or the `.psx` name with `--psx`. See
{doc}`command_line_usage` for the full set of options (choosing a chunk, output
directory, and locating the Metashape executable), and
{doc}`tutorials/plot_workflow` for the steps that follow.

### Exporting the files manually

If you can't run `metashape-export`, you can export the PLY using the Metashape GUI (ensure that it is being exported in local coordinates) and the camera metadata using the following short script:
```
# Export <project>.cams.xml + .meta.json for the active chunk (local coords).
# GUI: Tools > Run Script. Headless: metashape.sh -platform offscreen -r this.py <project.psx>
import json, Metashape

chunk = Metashape.app.document.chunk
base = Metashape.app.document.path.rsplit(".psx", 1)[0]
chunk.exportCameras(base + ".cams.xml")
json.dump({"cameras": {str(c.key): {
    "path": c.photo.path,
    "center": list(c.center) if c.center else None,
    "transform": [list(c.transform.row(n)) for n in range(4)] if c.transform else None,
} for c in chunk.cameras}}, open(base + ".meta.json", "w"), indent=2)
```


## Avenue 2 — build the project in Python, then save the YAML

Use this when you have raw reconstruction outputs and still need to compute scale
and orientation. You load everything, let substrata derive the scale factor (from
scalebar markers) and the up vector / depth offset (from camera depths), and then
persist the result so you never have to recompute it.

```python
from substrata import *

# Point at the project directory. With no <dirname>.yaml present, the
# initializer registers files by the default naming conventions above.
proj = ProjectInitializer(
    path="/data/cur_sna_20m_20200303",
    max_points=50_000_000,   # optional cap on points loaded from the PLY
)

# Instantiate PointCloud, Cameras, markers and Annotations from the registered
# files. Pass apply_transform=False so nothing is transformed before we have
# computed the orientation.
proj.initialize(apply_transform=False)

# Compute scale (from scalebar markers) and orientation (up vector + depth
# offset, regressed from camera depths), then apply the combined transform to
# the point cloud, cameras, markers and annotations. plot=True shows the
# regression fit as a quick QC check.
proj.scale_and_orient(plot=True)

# Persist everything to a project file. The baked-in world_transform plus the
# scale_factor / up_vector / depth_offset are all written out.
proj.save_config_to_yaml(
    "/data/cur_sna_20m_20200303/cur_sna_20m_20200303.yaml"
)
```

A few things worth knowing:

- **`scale_and_orient()` needs markers and cameras.** Scale is computed from
  scalebar targets in the markers file (using the built-in RGL scalebar target
  definitions in {mod}`substrata.settings`), and the up vector is regressed from
  per-camera measured depths (`depth_sensor_m`, the cameras' reference z in
  Metashape). If your scalebars don't follow
  the RGL target layout, compute scale manually instead — see the
  {doc}`notebooks/scaling_and_orientation` tutorial — and set
  `proj.scale_factor` / `proj.world_transform` yourself before saving.
- **You can determine the up vector from annotation depths instead of cameras**
  by passing `depth_markers=` to `scale_and_orient()`.
- **Pass an explicit path to `save_config_to_yaml()`** when the project has no
  YAML yet. Otherwise it defaults to the YAML the project was loaded from.
- **The YAML is patched, not rebuilt.** Only keys whose value changed are
  rewritten; comments, key order, keys substrata does not know and relative paths
  are kept. The file is written atomically.
- **What gets saved is the cumulative `world_transform`.** On reload, only the
  4×4 `world_transform` is re-applied; the `scale_factor`, `up_vector`,
  `depth_offset`, and `depth_per_unit` are stored as read-only metadata.

Once the YAML exists, reloading the fully scaled, oriented project is a
two-liner (see Avenue 3 below).

## Avenue 3 — write the YAML by hand

Use this when the files already exist (and, if needed, scale/orientation are
already known) and you just want to describe the project declaratively. The
project file is plain YAML.

### Minimum project file

The only thing substrata strictly needs to do useful work is a point cloud.
Relative filenames are resolved against `path`, or against the YAML's own folder
when there is no `path`, so the smallest practical file, saved in the project
folder, is:

```yaml
ply: "cur_sna_20m_20200303_dec50M.ply"
```

With this, `proj.initialize()` loads the point cloud and nothing else. Add the
key for each component you want loaded — cameras need **both** `cams_xml` and
`cams_meta_json`; markers and annotations each need their own key.

> **Tip:** filenames may be either relative or absolute. Relative ones are
> resolved against `path` (itself relative to the YAML's folder if it is
> relative). When `path` is missing, or names a folder that does not exist (the
> project was moved), the YAML's own folder is used instead, with a warning in
> the second case.

### Reload a fully configured project

A complete project file lets you reload everything — scaled and oriented — in
two lines. Because the file is named `<dirname>.yaml` and lives inside the
project directory, you can open it either by its path or by the directory:

```python
from substrata import *

# By explicit YAML path:
proj = ProjectInitializer(yaml="/data/cur_sna_20m_20200303/cur_sna_20m_20200303.yaml")

# ...or by directory (auto-detects <dirname>.yaml inside it):
proj = ProjectInitializer(path="/data/cur_sna_20m_20200303")

# Loads PointCloud / Cameras / markers / Annotations and applies the stored
# world_transform (and colour correction, if present) automatically.
proj.initialize()
```

### Full schema reference

Every key is optional except as noted under "Minimum" above. Keys you omit leave
the corresponding object unloaded (or fall back to the default shown).

| Key | Type | Purpose / default |
| --- | --- | --- |
| `path` | str | Base directory; relative filenames are resolved against it. Default, and fallback when it does not exist: the YAML's folder. |
| `id` | str | Project id (used to name outputs). Defaults to the directory name when opened by `path`. |
| `ply` | str | Point-cloud PLY file. Legacy alias: `pcd`. |
| `cams_xml` | str | Metashape camera poses (`chunk.exportCameras(...)`). Loaded only together with `cams_meta_json`. |
| `cams_meta_json` | str | Camera metadata (paths / centers / transforms) from the Metashape API. |
| `markers` | str | Scalebar target coordinates CSV. |
| `annotations` | str | The default annotation set (a point CSV, normally in `<id>.annos/`). Not set by a folder convention. |
| `annotations_last_highest_id` | int | Highest annotation id issued so far (for assigning new ids). |
| `classes` | str | Class-definition CSV. Default: `classes.csv` next to the annotations CSV, in `<id>.annos/`, or in the project folder. |
| `classifier` | str | Trained classifier: a point classifier (`.pt`) or a crop classifier (`.pkl`). |
| `photos_path` | str | Directory of source photos. |
| `cropped_path` | str | Directory of cropped image chips. |
| `crop_size` | int | Crop size in pixels. |
| `thumbnails_path` | str | Directory of thumbnails. |
| `scale_factor` | float | Real-world scale factor (read-only metadata). |
| `up_vector` | `[x, y, z]` | Up direction in cloud coordinates (read-only metadata). |
| `depth_offset` | float | Offset aligning the z-axis with depth (read-only metadata). |
| `depth_per_unit` | float | Vertical scale (depth units per model unit; read-only metadata). |
| `world_transform` | 4×4 list | Cumulative transform applied on `initialize()`. Defaults to the identity matrix. |
| `parent_id`, `parent_transform` | str, 4×4 list | Optional larger plot this one sits in, and this plot's orig → parent orig transform. `world_transform` stays its own. |
| `baseline_id`, `baseline_transform` | str, 4×4 list | Optional baseline timepoint whose frame this plot inherits, and this plot's orig → baseline orig transform. `world_transform` (and the scale/depth keys) are then a cached baseline `world_transform @ baseline_transform`; see `substrata baseline`. |
| `color_correction` | mapping | `model` (`srgb_affine`, `linear_affine` or `linear_diagonal`; default `srgb_affine`), a 3×3 `matrix` and a length-3 `offset`, applied to point-cloud colours on load (`color_calibration.apply_correction`); `substrata colors` also records the fit (`fit_cards`, `fit_patches`, `fit_de00_before`, `fit_de00`, `fit_de00_card_out`: mean ΔE00). |
| `firefish_water_level`, `firefish_depth_sensor_offset` | float, `[x, y, z]` | Firefish depth-sensor settings (kept as a record only). |

A folder of photos without a 3-D model (an *image set*) has a YAML with
`type: images` instead; see `substrata sample-points` in {doc}`command_line_usage`.

The per-set keys `annotations_last_highest_id`, `classes`, `classifier`,
`cropped_path` and `crop_size` are legacy keys here. They now belong in the sidecar
of the annotation set (`<csv>.yaml`, where the id key is `last_highest_id`), which
overrides them.

Defaults when opening by `path` with **no** YAML present (filenames are derived
from the directory `id`; only files that exist are registered):

| Component | Default filename |
| --- | --- |
| `ply` | `<id>_dec50M.ply`, else `<id>.ply` |
| `cams_xml` | `<id>.cams.xml` |
| `cams_meta_json` | `<id>.meta.json` |
| `markers` | `<id>_markers.csv` |
| `photos_path` | `<id>.photos/` |
| `thumbnails_path` | `<id>.thumbnails/` |
| `classes` | `<id>.annos/classes.csv`, else `classes.csv` |

### A complete example

```yaml
path: "/data/cur_sna_20m_20200303/"
id: "cur_sna_20m_20200303"
ply: "cur_sna_20m_20200303_dec50M.ply"
cams_xml: "cur_sna_20m_20200303.cams.xml"
cams_meta_json: "cur_sna_20m_20200303.meta.json"
markers: "cur_sna_20m_20200303_markers.csv"
annotations: "cur_sna_20m_20200303.annos/cur_sna_20m_20200303_ann.csv"
annotations_last_highest_id: 620
scale_factor: 1.0
up_vector: [0.0, 0.0, 1.0]
depth_offset: 0.0
depth_per_unit: 1.0
world_transform:
- [-3.75205861e-04, -2.11005752e-01, 3.98466962e-02, 1.62435295e+01]
- [1.75381757e-01, -2.32932058e-02, -1.21696317e-01, 4.42951957e+00]
- [1.23904908e-01, 3.23315100e-02, 1.72376260e-01, 0.00000000e+00]
- [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
```

## Moving a project between machines

A YAML with relative file names (as `save_config_to_yaml` writes them for files
inside `path`) loads after a move as it is: when `path` no longer exists, the
YAML's own folder is used. Absolute paths, and the photo paths in
`<id>.meta.json`, do not follow; `substrata path-repair` checks and repairs all of
them (see {doc}`command_line_usage`). In Python, to rebase every registered path
onto a new base directory, pass `local=True` (rebases onto the current working
directory) or call `proj.reset_paths_to_local("/new/base/dir")` and re-save. Files inside the old
`path` keep their place relative to it (e.g. `<id>.annos/x.csv`). A file outside it,
such as a shared `../classes.csv`, keeps its relative place when it exists there
under the new base; otherwise it is looked for in the new base by name:

```python
proj = ProjectInitializer(yaml="cur_sna_20m_20200303.yaml", local=True)
```

## Next steps

- {doc}`tutorials/plot_workflow` — from a Metashape project to a scaled,
  oriented plot, from the command line.
- {doc}`notebooks/scaling_and_orientation` — compute scale and orientation step
  by step, including custom (non-RGL) scalebar layouts.
- {doc}`notebooks/transferring_annotations` — move annotations between
  overlapping reconstructions.
- {doc}`command_line_usage` — drive the same workflows from the terminal.
