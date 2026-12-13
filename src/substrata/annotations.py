# Standard Library

import csv
import io
import os
import re
from collections import Counter
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from substrata import cameras, pointclouds

# Third-Party Libraries
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib

# Local Modules
from substrata import (
    settings,
    measurements,
    cameras,
    geom,
    pointclouds,
    sidecars,
)
from substrata.compat import renamed_kwargs as _renamed_kwargs
from substrata.fileio import atomic_write as _atomic_write
from substrata.fileio import path_lock as _path_lock
from substrata.frames import metres_per_unit as _metres_per_unit
from substrata.frames import uniform_scale as _uniform_scale
from substrata.logging import logger


class Annotations:
    """
    Container class that holds a collection of Annotation objects
    """

    # Field configuration: (field_name, [possible_column_names], mandatory)
    _FIELD_CONFIG = [
        ("id", ["id"], True),
        ("orig_x", ["x", "orig_x"], True),
        ("orig_y", ["y", "orig_y"], True),
        ("orig_z", ["z", "orig_z"], True),
        ("label", ["label"], True),
        ("label_conf", ["label_conf"], False),
        ("world_x", ["world_x"], False),
        ("world_y", ["world_y"], False),
        ("world_z", ["world_z"], False),
        ("cam_filepath", ["cam_filepath"], False),
        ("cam_x", ["cam_x"], False),
        ("cam_y", ["cam_y"], False),
        ("depth_sensor_m", ["depth"], False),
        ("pred_label", ["pred_label"], False),
        ("pred_conf", ["pred_conf"], False),
        ("pred_n", ["pred_n"], False),
        ("pred_model", ["pred_model"], False),
        ("pred_agree", ["pred_agree"], False),
        ("pred_top", ["pred_top"], False),
    ]
    # private attributes _empty_like carries over to a subset
    _SUBSET_PRIVATE = ("_crops_root", "_other_col_names")
    # CSV header save() writes for a field of _FIELD_CONFIG, where not the field name
    _SAVE_NAMES = {"depth_sensor_m": "depth"}

    def __init__(
        self,
        filepath: Optional[str] = None,
        coords: Optional[
            Union[Dict[str, np.ndarray], List[np.ndarray], np.ndarray]
        ] = None,
        header: bool = True,
        orig_coords_only: bool = False,
        ignore_header: bool = False,
    ) -> None:
        self.data = {}
        self.measurements = {}
        # rows of the loaded CSV that repeat an id (kept for save)
        self.duplicate_rows: List[Dict[str, str]] = []
        self.world_transform = np.eye(4)
        self.filepath: Optional[str] = None  # CSV the annotations were loaded from
        self._crops_root: Optional[str] = None
        # Optional <csv>.yaml metadata of the annotation set (see sidecars.py)
        self.sidecar: Dict[str, Any] = {}

        if filepath is not None:
            self.get_annotations_from_file(
                filepath, header=header, orig_coords_only=orig_coords_only,
                ignore_header=ignore_header,
            )
        elif coords is not None:
            self.get_annotations_from_coords(coords)

    def __getitem__(self, key: str) -> "Annotation":
        return self.data[key]

    def __setitem__(self, key: str, value: "Annotation") -> None:
        self.data[key] = value

    def __delitem__(self, key: str) -> None:
        del self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def __iter__(self) -> Iterator["Annotation"]:
        """Iterate over the annotations (a fresh iterator each time, so loops can nest)."""
        return iter(self.data.values())

    def __len__(self) -> int:
        return len(self.data)

    def items(self) -> Any:
        """Return a view of the ``(id, Annotation)`` pairs held."""
        return self.data.items()

    @property
    def coords(self) -> List[np.ndarray]:
        """List of each annotation's coordinates, in insertion order."""
        return [annotation.coords for annotation in self.data.values()]

    @property
    def crops_root(self) -> Optional[str]:
        """Directory holding the crops for these annotations.

        An explicitly set value (the sidecar's ``cropped_path``, or the project
        YAML's ``cropped_path`` set by ``ProjectInitializer``) takes precedence.
        Otherwise the crops sit next to the annotations CSV, in
        ``<csv stem>.cropped`` - so crops belong to the annotation set, not to
        the model, and annotation sets never mix.

        Returns:
            The crops directory, or None if neither is known.
        """
        explicit = getattr(self, "_crops_root", None)
        if explicit:
            return explicit
        filepath = getattr(self, "filepath", None)
        if not filepath:
            return None
        csv_path = os.path.abspath(filepath)
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        return os.path.join(
            os.path.dirname(csv_path), stem + settings.CROPS_DIR_SUFFIX
        )

    @crops_root.setter
    def crops_root(self, value: Optional[str]) -> None:
        self._crops_root = value

    @property
    def image_matches(self) -> Dict[str, Any]:
        """Map annotation id to its selected image match, skipping unset ones."""
        return {
            annotation.id: annotation.image_match
            for annotation in self.data.values()
            if annotation.image_match is not None
        }

    @property
    def world_transform_is_identity(self) -> bool:
        """Check if the world_transform is the identity matrix."""
        return np.allclose(self.world_transform, np.eye(4))

    def show(
        self,
        pcd: Any,
        color=False,
        label_colors: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Any:
        """Show annotation positions over a point-cloud ortho map.

        Args:
            pcd: Point cloud to draw as background.
            color: Draw the background in true colour when True; otherwise
                (default) desaturate it to grey.
            label_colors: Optional explicit ``{label: (r, g, b)}`` map
                (0-255 RGB), overriding the automatic ``tab20`` per-label
                colours.
            width: Optional display width in pixels (aspect preserved).
            height: Optional display height in pixels (aspect preserved).

        Returns:
            PIL.Image.Image: Top-down ortho map with annotation markers
            coloured by label.
        """
        from substrata.ortho import OrthoMap

        return OrthoMap(pcd).show(
            highlights=self,
            color_by="label",
            grayscale=not color,
            label_colors=label_colors,
            width=width,
            height=height,
        )

    def show_position(
        self,
        pcd: Any,
        color=False,
        label_colors: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Any:
        """Alias of :meth:`show` — annotation positions over an ortho map.

        Args:
            pcd: Point cloud to draw as background.
            color: See :meth:`show`.
            label_colors: See :meth:`show`.
            width: See :meth:`show`.
            height: See :meth:`show`.

        Returns:
            PIL.Image.Image: The rendered ortho map.
        """
        return self.show(
            pcd, color=color, label_colors=label_colors, width=width, height=height
        )

    def append(self, annotation: "Annotation") -> None:
        """Add an annotation to the collection, keyed by its id.

        Args:
            annotation: The annotation to add. Its ``parent`` is set to this
                collection.

        Raises:
            ValueError: If an annotation with the same id already exists.
        """
        if annotation.id in self.data:
            raise ValueError(f"Annotation with id {annotation.id} already exists.")
        else:
            self.data[annotation.id] = annotation
            self.data[annotation.id].parent = self
            # TO DO: any other changes (eg transforms) to be implemented on append?

    def get_annotations_from_file(
        self,
        annotations_filepath: str,
        header: bool = True,
        orig_coords_only: bool = False,
        ignore_header: bool = False,
    ) -> None:
        """Read in annotations from a CSV file and store them in ``data``.

        The file is parsed with the ``csv`` module (quoted cells may hold
        commas; a UTF-8 byte-order mark is ignored). Columns the class does not
        model are kept per annotation in ``other_cols`` (``{header: value}``, in
        file order) and written back by :meth:`save`.

        Rows whose id is an annotation's id plus a postfix of
        ``settings.ANN_ID_POST_FIXES`` (``_left`` / ``_right``, at the end of the
        id) are stored as that annotation's ``extra_coords`` wherever they sit in
        the file. A row repeating an id already read is kept aside in
        ``duplicate_rows`` (written back by :meth:`save`), with a warning; it does
        not change the annotation.

        Args:
            annotations_filepath: Path to the file.
            header: Whether the file has a header row.
            orig_coords_only: Whether to only use original coordinates.
            ignore_header: If True, skip the first line and ignore the header argument.
        """
        rows = _read_csv_table(annotations_filepath)
        self.filepath = annotations_filepath
        self.sidecar = sidecars.read_annotation_sidecar(annotations_filepath)
        if self.sidecar.get("cropped_path"):
            self._crops_root = self.sidecar["cropped_path"]

        # If ignore_header is True, skip first line and treat as no header
        if ignore_header:
            rows = rows[1:]
            header = False
        if header and rows:
            self.col_order = self.__determine_col_order(rows[0])
            names = [c.strip() for c in rows[0]]
            first = 1
        else:
            self.col_order = dict(settings.ANN_DEFAULT_COL_ORDER)
            names = []
            first = 0
        self._other_col_names = self.__other_column_names(names, rows[first:])

        records = []  # (line_no, cells, id)
        for line_no, cols in enumerate(rows):
            if line_no < first or not any(c.strip() for c in cols):
                continue
            idx = self.col_order.get("id")
            records.append((line_no, cols, cols[idx] if idx < len(cols) else ""))
        plain_ids = {i for _, _, i in records if _strip_id_postfix(i) == i}

        self.duplicate_rows = []
        postfixed = []
        for line_no, cols, id in records:
            base = _strip_id_postfix(id)
            if base != id and base in plain_ids:
                postfixed.append((line_no, cols, base))
            elif id in self.data:
                self.__keep_duplicate(id, line_no, cols)
            else:
                self.__add_from_row(id, line_no, cols, orig_coords_only)
        # Postfixed rows (e.g. ``sb1_left``) of an annotation in the file, in any order
        for line_no, cols, base in postfixed:
            ann = self.data[base]
            row = self.__row_dict(cols)
            if row["id"] in ann.extra_coords:
                self.__keep_duplicate(row["id"], line_no, cols)
            else:
                ann.add_extra_coords(cols)
                ann.extra_rows[row["id"]] = row

    def __add_from_row(
        self, id: str, line_no: int, cols: List[str], orig_coords_only: bool
    ) -> None:
        """Create the annotation of one CSV row."""
        (
            _id,
            orig_x,
            orig_y,
            orig_z,
            label,
            label_conf,
            world_x,
            world_y,
            world_z,
            cam_filepath,
            cam_x,
            cam_y,
            other_cols,
            depth_sensor_m,
        ) = self.__get_annotation_fields(cols)
        ann = Annotation([orig_x, orig_y, orig_z], id=id, parent=self)
        self.data[id] = ann
        ann.line_no = line_no
        ann.label = ann.classification = label
        ann.label_conf = label_conf
        if world_x not in (None, "") and orig_coords_only is False:
            ann.coords = np.asarray([world_x, world_y, world_z], dtype=float)
        # Load optional camera fields if present
        ann.cam_filepath = cam_filepath if cam_filepath not in [None, ""] else None
        ann.cam_x = float(cam_x) if cam_x not in [None, ""] else None
        ann.cam_y = float(cam_y) if cam_y not in [None, ""] else None
        ann.depth_sensor_m = (
            float(depth_sensor_m) if depth_sensor_m not in [None, ""] else None
        )
        ann.other_cols = other_cols
        self.__set_prediction_fields(ann, cols)

    def __keep_duplicate(self, id: str, line_no: int, cols: List[str]) -> None:
        """Keep a row whose id was already read (written back by :meth:`save`)."""
        logger.warning(
            f"{os.path.basename(str(self.filepath))}: id {id!r} repeated on line "
            f"{line_no + 1}; the row is kept as is but not loaded as an annotation"
        )
        self.duplicate_rows.append(self.__row_dict(cols))

    def get_annotations_from_coords(
        self,
        annotations_coords: Union[Dict[str, np.ndarray], List[np.ndarray], np.ndarray],
    ) -> None:
        """Use a dict or list of coordinates to fill the annotations class.

        Args:
            annotations_coords: Coordinate data as dict, list, or np.ndarray.
        """
        if isinstance(annotations_coords, dict):
            for i, (key, coords) in enumerate(annotations_coords.items()):
                if coords is not None:
                    self.data[key] = Annotation(coords, id=key, parent=self)
        elif isinstance(annotations_coords, (list, np.ndarray)):
            for i, coords in enumerate(annotations_coords):
                if coords is not None:
                    self.data[i] = Annotation(coords, id=i, parent=self)

    def get_new_id(
        self,
        last_highest_id: Optional[int] = None,
        default_prefix: Optional[str] = None,
    ) -> str:
        """Return an identifier based on the next available integer.

        Args:
            last_highest_id: Optional last highest ID to check against.
            default_prefix: Optional prefix to use if no existing IDs found.

        Returns:
            New annotation ID string.
        """
        # Find the highest integer used in existing IDs
        highest_int = 0
        prefix = None
        num_digits = 0

        for ann_id in self.data.keys():
            # Find the last sequence of digits in the ID
            match = re.search(r"(\d+)$", ann_id)
            if match:
                num_str = match.group(1)
                curr_num = int(num_str)

                # Get prefix by removing the number from the end
                curr_prefix = ann_id[: -len(num_str)]

                # Update highest integer if needed
                if curr_num > highest_int:
                    highest_int = curr_num
                    prefix = curr_prefix
                    num_digits = len(
                        num_str
                    )  # Store the number of digits from the highest ID

        # If no IDs found, use default prefix
        if prefix is None:
            if default_prefix is not None:
                prefix = default_prefix
            else:
                prefix = "ann_"
            highest_int = 0
            num_digits = 4  # Default to 4 digits if no existing IDs

        # Check against last_highest_id if provided
        if last_highest_id is not None:
            highest_int = max(highest_int, last_highest_id)

        # Generate new ID with same prefix and next integer
        new_num = highest_int + 1
        new_id = f"{prefix}{new_num:0{num_digits}d}"

        return new_id

    def get_bounding_box(self) -> List[np.ndarray]:
        """Return the min and max values of x, y, z for all points in annotations.

        Returns:
            List containing [min_coords, max_coords] for x, y, z.
        """
        xyz_min = np.min(self.coords, axis=0)
        xyz_max = np.max(self.coords, axis=0)
        return [xyz_min, xyz_max]

    def get_eucl_distance_matrix(self) -> pd.DataFrame:
        """Calculates pairwise Euclidean distances and returns a DataFrame.

        Returns:
            Distance matrix with annotation keys as rows and columns.
        """
        keys = list(self.data.keys())
        coords = np.array([annotation.coords for annotation in self.data.values()])
        distmat = np.sqrt(
            np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :]) ** 2, axis=-1)
        )
        return pd.DataFrame(distmat, index=keys, columns=keys)

    def match_annotations(
        self,
        manual: "Annotations",
        cams: Any,
        sam_predictor: Optional[Any] = None,
        label_prefix: Union[str, List[str]] = settings.MATCH_LABEL_PREFIX,
        max_dist: float = settings.MATCH_MAX_DISTANCE,
        max_candidates: int = settings.MATCH_MAX_CANDIDATES,
        fallback_dist: float = settings.MATCH_FALLBACK_DISTANCE,
        max_mask_fraction: float = settings.MATCH_MAX_MASK_FRACTION,
        tolerance_px: float = settings.MATCH_MASK_TOLERANCE_PX,
        skip_ids: Optional[Iterable[Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Match these (random point) annotations to manual colony annotations.

        Each random point whose label starts with ``label_prefix`` is linked to
        at most one manual annotation of the same object (a manual annotation
        can collect several random points, e.g. on a large colony):

        1. Candidates are the ``max_candidates`` nearest manual annotations
           within ``max_dist`` (3-D distance of ``coords``, i.e. world metres
           once the world transform is applied).
        2. ``fwd``: SAM2 segments each candidate in its reference image (the
           ``cam_filepath``/``cam_x``/``cam_y`` it was annotated on, else its
           most relevant camera) and tests if the random point falls inside.
           If the random point is outside that photo, the most relevant camera
           seeing both points is used instead.
        3. ``rev``: SAM2 segments the random point in its own reference image
           and tests which candidates fall inside (same camera fallback).
        4. Both tests use SAM2's top-scoring mask and, as a fallback, its
           2nd-ranked mask (e.g. a whole colony when the top mask is one plate,
           or vice versa). The 3rd mask is not used (it often covers the reef).

        ``manual_id_conf`` (per random point):

        - ``"high"``: exactly one candidate agrees both ways with top masks.
        - ``"medium"``: exactly one candidate agrees both ways when one
          direction uses a 2nd mask (a 2nd mask never counts on its own), or
          agrees one way with top masks: the random point is inside the
          candidate's mask, or the candidate is inside the random point's mask
          while ``fwd`` could not be tested. A candidate inside the random
          point's mask whose own mask excludes the random point is ignored: it
          is typically hidden behind the colony in the random point's view.
        - ``"low"``: several candidates agree (nearest wins), or nothing agrees
          but the nearest candidate is within ``fallback_dist``.
        - ``""``: unmatched.

        Everything except ``"high"`` (and unmatched points with candidates) is
        ``flagged`` for review
        (:func:`substrata.visualizations.save_annotation_matches_to_pdf`).

        Args:
            manual: Manual (colony) annotations, in the same coordinate frame.
            cams: ``Cameras`` object (poses in the original model frame).
            sam_predictor: SAM2 predictor (built with default settings if None).
            label_prefix: Label prefix, or list of prefixes, of random points
                to match (e.g. ``"CS"`` for hard corals).
            max_dist: Maximum 3-D distance of a candidate manual annotation.
            max_candidates: Maximum number of candidates tested per point.
            fallback_dist: Nearest-candidate distance accepted (as ``"low"``)
                when no mask agrees.
            max_mask_fraction: Masks covering a larger image fraction are
                ignored (SAM2 occasionally segments the whole reef).
            tolerance_px: Full-resolution pixel tolerance of the in-mask test.
            skip_ids: Ids of random points to leave out (e.g. already matched in
                a previous run, see :func:`get_matched_annotation_ids`). Their
                records are not ``considered`` and have ``skipped`` set.

        Returns:
            One match record (dict) per annotation in ``self``, in order. Keys:
            ``id``, ``label``, ``considered``, ``skipped``, ``manual_id``,
            ``manual_label``, ``manual_label_conf``, ``manual_id_conf``,
            ``flagged``, ``orig_coords``,
            ``candidates`` (list of dicts with ``id``, ``label``,
            ``label_conf``, ``dist``, ``orig_coords``, ``fwd``/``rev``: tuple
            of in-mask results per mask rank or None if not tested), ``view``
            (random point's reference view), ``manual_views`` (view used per
            candidate id) and ``overview`` (camera seeing the random point and
            the most candidates). A view is a dict with ``cam``, ``x``, ``y``,
            ``contours`` (per mask rank, list of ``(N, 2)`` full-res pixel
            arrays), ``area_cm2`` (per mask rank) and ``mask_scores``. The
            ``manual_*`` and ``manual_id_conf`` values are also stored in each
            annotation's ``meta_data``. Only ``manual_id`` and
            ``manual_id_conf`` are saved (see :func:`save_annotation_matches_csv`);
            the manual label is looked up when needed
            (:func:`join_manual_annotations`).
        """
        from substrata import segmentation

        prefixes = [label_prefix] if isinstance(label_prefix, str) else label_prefix
        prefixes = tuple(p for p in prefixes if p)
        rand_anns = list(self.data.values())
        man_anns = list(manual.data.values())
        skip = {str(k) for k in skip_ids or ()}
        skipped = {i for i, a in enumerate(rand_anns) if str(a.id) in skip}
        considered = [
            i
            for i, a in enumerate(rand_anns)
            if i not in skipped
            and (not prefixes or str(a.label or "").startswith(prefixes))
        ]
        logger.info(
            f"Matching {len(considered)}/{len(rand_anns)} random points "
            f"(label prefix {', '.join(prefixes) or 'any'}; {len(skipped)} "
            f"skipped) to {len(man_anns)} manual annotations"
        )
        world_scale = _uniform_scale(self.world_transform)
        cam_list = [c for c in cams if getattr(c, "sensor", None) is not None]

        # 1. Candidates by 3-D proximity
        candidates: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if considered and man_anns:
            cand_idx, cand_dist = _find_match_candidates(
                np.array([rand_anns[i].coords for i in considered], dtype=float),
                np.array([a.coords for a in man_anns], dtype=float),
                max_dist,
                max_candidates,
            )
            for i, idx, dist in zip(considered, cand_idx, cand_dist):
                if len(idx):
                    candidates[i] = (idx, dist)

        # 2./3. SAM2 masks: one job = one prompt ("man"/"rand", index) in one
        # camera, testing a list of (direction, (i, j), point) in its masks.
        def orig(kind, k):
            return (man_anns if kind == "man" else rand_anns)[k].orig_coords

        man_keys = sorted({int(j) for idx, _ in candidates.values() for j in idx})
        man_views = dict(
            zip(man_keys, _resolve_reference_views([man_anns[j] for j in man_keys],
                                                   cams))
        )
        rand_views = dict(
            zip(candidates, _resolve_reference_views(
                [rand_anns[i] for i in candidates], cams))
        )
        jobs: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
        for i, (idx, _) in candidates.items():
            for j in idx:
                j = int(j)
                for kind, k, view, direction, pt in (
                    ("man", j, man_views.get(j), "fwd", rand_anns[i].orig_coords),
                    ("rand", i, rand_views.get(i), "rev", man_anns[j].orig_coords),
                ):
                    if view is None:
                        continue
                    job = jobs.setdefault(
                        (kind, k, view["cam"]), {"view": view, "tests": []}
                    )
                    job["tests"].append((direction, (i, j), pt))

        results: Dict[Tuple[str, Tuple[int, int]], Optional[tuple]] = {}
        used_views: Dict[Tuple[str, Tuple[int, int]], Dict[str, Any]] = {}
        if jobs and sam_predictor is None:
            sam_predictor = segmentation.get_sam2_predictor()

        def run_jobs(jobs, desc):
            """Run SAM2 per camera; returns tests whose point was out of view."""
            by_cam: Dict[Any, List[Tuple[str, int, Any]]] = {}
            for key in jobs:
                by_cam.setdefault(key[2], []).append(key)
            out_of_view = []
            for cam, keys in tqdm(by_cam.items(), desc=desc, unit="img"):
                views = [jobs[key]["view"] for key in keys]
                try:
                    all_masks = segmentation.get_sam2_masks_multi(
                        cam.filepath, [(v["x"], v["y"]) for v in views],
                        sam_predictor,
                    )
                except (OSError, ValueError) as e:
                    logger.warning(f"SAM2 failed on {cam.filepath}: {e}")
                    all_masks = [[] for _ in views]
                for key, view, masks in zip(keys, views, all_masks):
                    masks = _select_masks(masks, max_mask_fraction)
                    view.update(
                        _describe_masks(masks, cam, orig(key[0], key[1]),
                                        world_scale)
                    )
                    tests = jobs[key]["tests"]
                    inside = _points_in_masks(
                        cam, [t[2] for t in tests], masks, tolerance_px
                    )
                    for (direction, pair, pt), val in zip(tests, inside):
                        if val is None:
                            out_of_view.append((key[0], key[1], direction, pair))
                            continue
                        results[(direction, pair)] = val
                        used_views[(direction, pair)] = view
            return out_of_view

        out_of_view = run_jobs(jobs, "SAM2 masks")

        # Points outside the reference photo: retry in the most relevant camera
        # that sees both points.
        alt_jobs: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
        for kind, k, direction, pair in out_of_view:
            other = pair[0] if kind == "man" else pair[1]
            other_kind = "rand" if kind == "man" else "man"
            pts = np.array([orig(kind, k), orig(other_kind, other)], dtype=float)
            best = _best_camera_for_points(cam_list, pts, min_visible=2)
            if best is None:
                continue
            cam, x, y, _ = best
            job = alt_jobs.setdefault(
                (kind, k, cam), {"view": {"cam": cam, "x": x[0], "y": y[0]},
                                 "tests": []}
            )
            job["tests"].append((direction, pair, pts[1]))
        if alt_jobs:
            run_jobs(alt_jobs, "SAM2 masks (alt. views)")

        # 4. Decide per random point and build records
        records = []
        for i, ann in enumerate(rand_anns):
            record: Dict[str, Any] = {
                "id": ann.id,
                "label": ann.label,
                "orig_coords": np.asarray(ann.orig_coords, dtype=float),
                "considered": i in considered,
                "skipped": i in skipped,
                "manual_id": "",
                "manual_label": "",
                "manual_label_conf": "",
                "manual_id_conf": "",
                "flagged": False,
                "candidates": [],
                "view": rand_views.get(i),
                "manual_views": {},
                "overview": None,
            }
            if i in candidates:
                idx, dist = candidates[i]
                fwd = [results.get(("fwd", (i, int(j)))) for j in idx]
                rev = [results.get(("rev", (i, int(j)))) for j in idx]
                choice, conf = _decide_match(dist, fwd, rev, fallback_dist)
                for j, d, fj, rj in zip(idx, dist, fwd, rev):
                    m = man_anns[j]
                    record["candidates"].append(
                        {
                            "id": m.id,
                            "label": m.label,
                            "label_conf": m.label_conf or "",
                            "dist": float(d),
                            "fwd": fj,
                            "rev": rj,
                            "orig_coords": np.asarray(m.orig_coords, dtype=float),
                        }
                    )
                    record["manual_views"][m.id] = used_views.get(
                        ("fwd", (i, int(j))), man_views.get(int(j))
                    )
                if choice is not None:
                    m = man_anns[idx[choice]]
                    record.update(
                        manual_id=m.id,
                        manual_label=m.label,
                        manual_label_conf=m.label_conf or "",
                        manual_id_conf=conf,
                    )
                record["flagged"] = conf != "high"
                pts = [ann.orig_coords] + [man_anns[j].orig_coords for j in idx]
                record["overview"] = _best_camera_for_points(
                    cam_list, np.array(pts, dtype=float), prefix=True
                )
            if not record["skipped"]:
                for key in settings.MATCH_CSV_COLUMNS:
                    ann.meta_data[key] = record[key]
            records.append(record)

        counts: Dict[str, int] = {}
        for rec in records:
            if rec["considered"]:
                key = rec["manual_id_conf"] or "unmatched"
                counts[key] = counts.get(key, 0) + 1
        n_flagged = sum(rec["flagged"] for rec in records)
        logger.info(f"Match confidence: {counts}; flagged for review: {n_flagged}")
        return records

    def get_first_image_matches(
        self, cams: List[Any], pcd: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Get the first image match for each annotation.

        Args:
            cams: List of camera objects.
            pcd: Optional point cloud for filtering.

        Returns:
            Dictionary mapping annotation IDs to image matches.
        """
        image_matches = {}
        for ann in tqdm(self.data.values(), desc="Getting first image matches"):
            try:
                match = ann.get_first_image_match(cams, pcd)
                if match:
                    image_matches[ann.id] = match
                    # ann.image_matches.append(match) TODO: INCORRECT
            except Exception as e:
                print(
                    f"Warning: Failed to get image match for annotation {ann.id}: {e}"
                )
                continue
        return image_matches

    def classify_image_matches(
        self,
        classifier: Any,
        crop_size: Optional[Union[int, Tuple[int, int]]] = None,
        print_summary: bool = False,
        batch_size: int = 64,
        n_jobs: int = -1,
        gsd_mm: Optional[float] = None,
        domain: Optional[str] = None,
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """Classify all image matches for annotations that have them.

        Runs a single batched inference pass over all matched crops
        (:func:`classification.classify_image_matches_batch`) rather than a
        per-image ``predict``, which is markedly faster (especially on GPU).
        Crop loading is parallelised over ``n_jobs`` threads.

        Args:
            classifier: Loaded FastAI learner or path to a .pkl learner.
            crop_size: Optional int (square) or (width, height) tuple for the crop.
            print_summary: Whether to print classification category counts.
            batch_size: Inference batch size.
            n_jobs: Threads for parallel crop loading (-1 = all cores).
            gsd_mm: Point classifiers: ground resolution (mm/px) of photos
                without camera geometry.
            domain: Point classifiers: camera domain whose statistics
                standardise the features (a ``substrata curate`` pool's).

        Returns:
            Mapping of annotation IDs to classification results.
        """
        from substrata import classification

        matched = [
            (ann.id, ann.image_match)
            for ann in self.data.values()
            if ann.image_match is not None
        ]
        batch = classification.classify_image_matches_batch(
            [im for _id, im in matched], classifier, crop_size,
            batch_size=batch_size, n_jobs=n_jobs, gsd_mm=gsd_mm, domain=domain,
        )
        results: Dict[str, Optional[Dict[str, Any]]] = {
            ann.id: None for ann in self.data.values()
        }
        for (ann_id, _im), res in zip(matched, batch):
            results[ann_id] = res

        # Print summary if requested
        if print_summary:
            self._print_classification_summary(results)

        return results

    def _ordered(
        self, ids: Optional[Iterable[str]] = None,
        priority_ids: Optional[Iterable[str]] = None,
    ) -> List["Annotation"]:
        """Annotations (all, or ``ids``), with ``priority_ids`` moved to the front."""
        anns = (
            [self.data[i] for i in ids if i in self.data]
            if ids is not None else list(self.data.values())
        )
        if not priority_ids:
            return anns
        priority = [i for i in priority_ids if i in self.data]
        priority_set = set(priority)
        selected = {ann.id for ann in anns}
        first = [self.data[i] for i in priority if i in selected]
        return first + [ann for ann in anns if ann.id not in priority_set]

    def main_camera_type(
        self, cams: Any, sample: int = settings.MAIN_CAMERA_TYPE_SAMPLE,
    ) -> Optional[str]:
        """The camera type that sees most of these annotations best
        (:func:`main_camera_type`)."""
        return main_camera_type(list(self.data.values()), cams, sample)

    def _collect_image_matches(
        self, anns: List["Annotation"], cams: Any, max_cams: Optional[int],
        pcd: Optional[Any], occluder: Optional[Any] = None,
        main_type: Optional[str] = None,
        per_other_type: int = settings.VIEWS_PER_OTHER_TYPE,
        clear_of_edge: Optional[Any] = None,
        progress: bool = True,
        enabled_cameras_only: bool = True,
    ) -> List[Tuple["Annotation", List[Any]]]:
        """The views of each annotation (:meth:`Annotation.select_views`, which
        also sets its ``training_view``), sequentially. With ``clear_of_edge``
        (a crop size), views whose crop would run past the photo edge are
        skipped in favour of the next ones (crops of those are refused)."""
        groups = []
        for ann in (tqdm(anns, desc="Finding image matches") if progress else anns):
            try:
                views, _training = ann.select_views(
                    cams, occluder=occluder, pcd=pcd, main_type=main_type,
                    max_views=max_cams, per_other_type=per_other_type,
                    clear_of_edge=clear_of_edge,
                    enabled_cameras_only=enabled_cameras_only,
                )
                groups.append((ann, views))
            except Exception as e:  # noqa: BLE001 - skip, keep going
                logger.warning("Image matching failed for %s: %s", ann.id, e)
        return groups

    def save_crops(
        self,
        cams: Any,
        root: Optional[str] = None,
        crop_size: Union[int, Tuple[int, int]] = settings.CROP_SIZE_DEFAULT,
        max_cams: Optional[int] = settings.MAX_PHOTOS_TO_CROP_DEFAULT,
        pcd: Optional[Any] = None,
        ids: Optional[Iterable[str]] = None,
        priority_ids: Optional[Iterable[str]] = None,
        overwrite: bool = False,
        n_jobs: int = -1,
        occluder: Optional[Any] = None,
        main_type: Optional[str] = None,
        prune: bool = False,
        per_other_type: int = settings.CROPS_PER_OTHER_TYPE,
        on_progress: Optional[Callable[[int], None]] = None,
        chunk: int = 100,
    ) -> Dict[str, int]:
        """Save crops for many annotations (see :meth:`Annotation.save_crops`).

        Views are chosen per annotation and the crops written by a pool of
        threads, each photo decoded once for all of its crops (decoding releases
        the GIL), chunk by chunk so that both run at the same time.

        Args:
            cams: Cameras to match against.
            root: Crops directory; defaults to :attr:`crops_root`.
            crop_size: Crop size ``(w, h)`` or int.
            max_cams: Maximum image matches cropped per annotation (None = all).
            pcd: Optional point cloud, used to drop occluded matches.
            ids: Only these annotation ids (default: all).
            priority_ids: Annotation ids to process first (e.g. those in view).
            overwrite: Replace existing crops.
            n_jobs: Threads for writing crops (-1 = all cores, 1 = sequential).
            occluder: Stratified-subsample occlusion test; with it (or with
                ``main_type``) the views are chosen by
                :meth:`Annotation.select_views`, which also sets each
                annotation's ``training_view``.
            main_type: The main camera type (:meth:`main_camera_type`).
            prune: First delete each annotation's stale crops
                (:meth:`Annotation.stale_crops`); counted as ``stale``.
            per_other_type: Views cropped of each other camera type (with
                ``main_type``; default none: review tools cut them on the fly).
            on_progress: Called with the number of annotations done so far.
            chunk: Annotations per chunk (views chosen while the previous
                chunk's crops are written).

        Returns:
            Number of crops per status (``generated``, ``skipped``, ``rejected``,
            ``failed``; ``stale`` with ``prune``).
        """
        root = root if root is not None else self.crops_root
        if root is None:
            raise ValueError("No crops directory: pass root= or set crops_root.")
        from concurrent.futures import ThreadPoolExecutor

        anns = self._ordered(ids, priority_ids)
        workers = n_jobs if n_jobs and n_jobs > 0 else min(16, os.cpu_count() or 4)
        statuses: List[str] = []
        n_stale = done = 0
        bar = tqdm(total=len(anns), desc="Cropping (points)")
        # In chunks: the views of the next chunk are chosen (sequential, Python)
        # while the crops of the previous one are written by the threads (photo
        # decoding and JPEG encoding run outside the GIL); each photo of a chunk
        # is decoded once for all of its crops.
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pending: List[Tuple[int, List[Any]]] = []
            for start in range(0, len(anns), chunk):
                part = anns[start:start + chunk]
                groups = self._collect_image_matches(
                    part, cams, max_cams, pcd, occluder=occluder, main_type=main_type,
                    per_other_type=per_other_type, clear_of_edge=crop_size,
                    progress=False,
                )
                if prune:
                    for ann, _ims in groups:
                        for path in ann.stale_crops(cams, root):
                            os.remove(path)
                            n_stale += 1
                by_photo: Dict[str, List[Any]] = {}
                for _ann, ims in groups:
                    for im in ims:
                        by_photo.setdefault(im.cam.filepath, []).append(im)
                futures = [ex.submit(cameras.save_photo_crops, ims, root, crop_size, overwrite)
                           for ims in by_photo.values()]
                pending.append((len(part), futures))
                while len(pending) > 1:  # one chunk ahead
                    n, fs = pending.pop(0)
                    for f in fs:
                        statuses.extend(f.result())
                    done += n
                    bar.update(n)
                    if on_progress:
                        on_progress(done)
            for n, fs in pending:
                for f in fs:
                    statuses.extend(f.result())
                done += n
                bar.update(n)
                if on_progress:
                    on_progress(done)
        bar.close()
        counts = cameras.count_crop_statuses(statuses)
        if prune:
            counts["stale"] = n_stale
        return counts

    def predict(
        self,
        cams: Any,
        classifier: Any,
        crop_size: Union[int, Tuple[int, int]] = settings.PREDICTION_CROP_SIZE_DEFAULT,
        max_cams: Optional[int] = settings.MAX_PHOTOS_TO_PREDICT_DEFAULT,
        pcd: Optional[Any] = None,
        root: Optional[str] = None,
        ids: Optional[Iterable[str]] = None,
        write_crops: bool = True,
        method: str = settings.PREDICTION_AGGREGATION,
        batch_size: int = 64,
        n_jobs: int = -1,
        model: Optional[str] = None,
        occluder: Optional[Any] = None,
        main_type: Optional[str] = None,
        clear_of_edge: Optional[Any] = None,
        per_other_type: int = settings.VIEWS_PER_OTHER_TYPE,
        enabled_cameras_only: bool = True,
        progress: bool = True,
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """Predict labels for many annotations (see :meth:`Annotation.predict`).

        All crops of all annotations go through the classifier in one batched
        pass, which keeps the GPU busy. Each annotation's ``pred_label``,
        ``pred_conf`` and ``pred_n`` are set; the CSV is not saved.

        Args:
            cams: Cameras to match against.
            classifier: Loaded fastai learner or path to a ``.pkl``.
            crop_size: Classifier input crop size ``(w, h)`` or int.
            max_cams: Maximum image matches used per annotation (None = all).
            pcd: Optional point cloud, used to drop occluded matches.
            root: Crops directory; defaults to :attr:`crops_root`. Stored crops
                are used as classifier input where large enough.
            ids: Only these annotation ids (default: all).
            write_crops: Also store each crop's own prediction in its EXIF.
            method: Aggregation method (see
                :func:`classification.aggregate_predictions`).
            batch_size: Inference batch size.
            n_jobs: Threads for loading crops (-1 = all cores).
            model: The classifier's fingerprint
                (:func:`classification.classifier_fingerprint`), stored as
                ``pred_model`` with each prediction; default: of ``classifier``
                when it is a path.
            occluder, main_type, clear_of_edge, per_other_type: as for
                :meth:`save_crops` / :meth:`Annotation.select_views` (the views
                predicted are those that would be cropped; per_other_type=0:
                the main camera type's only).
            enabled_cameras_only: False: also disabled cameras (a camera group
                chosen for prediction, :mod:`substrata.grouppredict`).
            progress: Show a progress bar while choosing views.

        Returns:
            Mapping of annotation id to its consensus prediction
            (``{"label", "confidence", "n"}``) or None.
        """
        from substrata import classification

        if model is None and isinstance(classifier, str):
            model = classification.classifier_fingerprint(classifier)
        root = root if root is not None else self.crops_root
        groups = self._collect_image_matches(
            self._ordered(ids), cams, max_cams, pcd, occluder=occluder,
            main_type=main_type, clear_of_edge=clear_of_edge,
            per_other_type=per_other_type, progress=progress,
            enabled_cameras_only=enabled_cameras_only,
        )
        matches = [im for _ann, ims in groups for im in ims]
        results = classification.classify_image_matches_batch(
            matches, classifier, crop_size,
            batch_size=batch_size, n_jobs=n_jobs, crops_root=root,
        )
        consensus = {}
        start = 0
        for ann, ims in groups:
            end = start + len(ims)
            consensus[ann.id] = ann._apply_predictions(
                ims, results[start:end], root, write_crops, method, model
            )
            start = end
        return consensus

    def _print_classification_summary(
        self, results: Dict[str, Optional[Dict[str, Any]]]
    ) -> None:
        """Print a summary of classification results.

        Args:
            results: Classification results from classify_image_matches.
        """
        # Count classifications
        label_counts = {}
        total_annotations = len(results)
        successful_classifications = 0

        for ann_id, result in results.items():
            if result is not None and isinstance(result, dict):
                label = result.get("label", "Unknown")
                label_counts[label] = label_counts.get(label, 0) + 1
                successful_classifications += 1

        # Print summary
        print(f"\nClassification Summary:")
        print(f"Total annotations: {total_annotations}")
        print(f"Successfully classified: {successful_classifications}")
        print(
            f"Failed classifications: {total_annotations - successful_classifications}"
        )

        if label_counts:
            print(f"\nClassification categories:")
            for label, count in sorted(label_counts.items()):
                percentage = (count / successful_classifications) * 100
                print(f"  {label}: {count} ({percentage:.1f}%)")
        print()

    def get_up_vector_from_annotation_depths(
        self,
        plot: bool = False,
    ) -> Tuple[
        np.ndarray,
        float,
        float,
        float,
        float,
        float,
        float,
        int,
    ]:
        """Compute the up vector using least-squares regression on annotation depths.

        Fits a linear regression between the annotation 3D points and their sensor
        depths to find the dominant depth direction. Also stores predicted depths
        and errors.

        Args:
            plot (bool): If True, create a visualization of the regression fit.

        Returns:
            Tuple containing:
                - up_vector (np.ndarray): The coefficient vector representing the
                  up vector.
                - depth_offset (float): Depth offset from regression.
                - depth_per_unit (float): Depth per unit from regression.
                - mse (float): Mean squared error.
                - rmse (float): Root mean squared error.
                - mae (float): Mean absolute error.
                - r2 (float): R² value.
                - num_matches (int): Number of annotations used.
        """
        # Get annotations with depth_sensor_m and coords
        # (no filtering by accuracy threshold)
        anns_with_depth = [
            ann
            for ann in self.data.values()
            if (
                hasattr(ann, "depth_sensor_m")
                and hasattr(ann, "coords")
                and ann.depth_sensor_m is not None
                and ann.coords is not None
            )
        ]
        print(
            f"Found {len(anns_with_depth)} matching "
            f"annotations/depths for regression"
        )

        # Conduct regression on the annotations
        points = np.array([ann.coords for ann in anns_with_depth])
        depths = np.array([ann.depth_sensor_m for ann in anns_with_depth])

        res = measurements.fit_depth_regression(points, depths)

        # Plot the regression fit if requested
        if plot:
            from substrata import visualizations

            visualizations.plot_depth_regression(
                res.depths, res.depths_pred, errors=res
            )

        # Print summary statistics
        print(
            f"  Up vector: [{res.up_vector[0]}, {res.up_vector[1]}, {res.up_vector[2]}]"
        )
        print(f"  Depth offset: {res.depth_offset:.4f} m")
        print(f"  Depth per unit: {res.depth_per_unit:.4f} m")
        print(f"  Mean squared error: {res.mse:.4f} m²")
        print(f"  Root mean squared error: {res.rmse:.4f} m")
        print(f"  Mean absolute error: {res.mae:.4f} m")
        print(f"  R²: {res.r2:.4f}")
        print(f"  Number of matches: {len(anns_with_depth)}")

        # Return the up vector and error metrics, plus number of matches
        return (
            res.up_vector,
            res.depth_offset,
            res.depth_per_unit,
            res.mse,
            res.rmse,
            res.mae,
            res.r2,
            len(anns_with_depth),
        )

    @property
    def depth_residuals(self):
        """Access depth residual analysis methods."""
        from substrata.measurements import DepthResidualAnalyzer

        return DepthResidualAnalyzer(self)

    def get_depths_and_estimated_depths(self):
        """Get sensor depths and predicted depths for annotations.

        Returns:
            tuple: (depths, est_depths, filtered_annotations)
        """
        return self.depth_residuals.get_depths_and_estimated_depths()

    def get_depths_and_z_coords(self):
        """Get sensor depths and z-coordinates for annotations.

        Returns:
            tuple: (depths, z_coords, filtered_annotations)
        """
        return self.depth_residuals.get_depths_and_z_coords()

    def show_depth_vs_est_depth_residuals(self, width=15, height=5):
        """Show residuals between predicted and recorded depths.

        Args:
            width (float): Figure width in inches (default: 15)
            height (float): Figure height in inches (default: 5)

        Returns:
            tuple: (fig1, fig2) matplotlib figure objects
        """
        return self.depth_residuals.show_depth_vs_est_depth_residuals(
            width=width, height=height
        )

    def show_z_vs_depth_residuals(self, width=15, height=5):
        """Show residuals between z-coordinates and recorded depths.

        Args:
            width (float): Figure width in inches (default: 15)
            height (float): Figure height in inches (default: 5)

        Returns:
            tuple: (fig1, fig2) matplotlib figure objects
        """
        return self.depth_residuals.show_z_vs_depth_residuals(
            width=width, height=height
        )

    def save_depth_residuals_pdf(self, filepath=None, width=15, height=5):
        """Save depth residuals visualization as a PDF.

        Args:
            filepath (str, optional): Path to save the PDF file.
            width (float): Figure width in inches (default: 15)
            height (float): Figure height in inches (default: 5)

        Returns:
            str: The filepath where the PDF was saved.
        """
        return self.depth_residuals.save_depth_residuals_pdf(
            filepath=filepath, width=width, height=height
        )

    def apply_transform(self, transform: Union[np.ndarray, Any]) -> None:
        """Apply a 4x4 transform to all annotation coordinates.

        ``world_transform`` becomes ``transform @ world_transform``.

        Args:
            transform: A 4x4 transformation matrix or a Transform instance.
        """
        # Accept either a 4x4 matrix or a Transform instance
        if hasattr(transform, "matrix"):
            matrix = np.array(transform.matrix)
        else:
            matrix = np.array(transform)
        for ann_id in self.data:
            self.data[ann_id].transform_coords(transform)
        self.world_transform = np.dot(matrix, self.world_transform)

    transform_coords = apply_transform  # deprecated alias (renamed 2026-11-25)

    @_renamed_kwargs(transform_matrix="transform")
    def reverse_transform(self, transform: np.ndarray) -> None:
        """Set ``orig_coords`` from ``coords`` and the transform between them.

        For annotations whose ``coords`` are in a frame ``transform``
        maps the original (model) frame to: ``orig_coords = inv(T) @ coords``,
        and ``world_transform`` becomes ``T`` (``coords = T @ orig_coords``
        then holds, whatever ``world_transform`` was before).

        Args:
            transform: The 4x4 transform from the original frame to the
                frame of ``coords``.
        """
        T = np.asarray(transform, dtype=float)
        for ann_id in self.data:
            self.data[ann_id].reverse_transform_coords(T)
        self.world_transform = T.copy()

    get_original_coords = reverse_transform  # deprecated alias (renamed 2026-11-25)

    def subset(self, length: int) -> "Annotations":
        """Return a subset of annotations.

        Args:
            length: Number of annotations to include.

        Returns:
            New container with the selected annotations.
        """
        annotations_subset = self._empty_like()
        for ann_id in list(self.data.keys())[:length]:
            annotations_subset.data[ann_id] = self.data[ann_id]
        return annotations_subset

    def subset_by_prefix(self, prefix: str) -> "Annotations":
        """Return a subset of annotations with IDs starting with a prefix.

        Args:
            prefix: Prefix to filter annotation IDs.

        Returns:
            New container with matching annotations.
        """
        annotations_subset = self._empty_like()
        for ann in self.data.values():
            if ann.id.startswith(prefix):
                annotations_subset.data[ann.id] = ann
        return annotations_subset

    def subset_by_label(
        self, label_string_or_list: Union[str, List[str]]
    ) -> "Annotations":
        """Return a subset of annotations with the given label or labels.

        Args:
            label_string_or_list: Label value(s) to filter annotations.

        Returns:
            New container with annotations that match the label(s).
        """
        if isinstance(label_string_or_list, str):
            label_set = {label_string_or_list}
        else:
            label_set = set(label_string_or_list)
        annotations_subset = self._empty_like()
        for ann in self.data.values():
            if ann.label in label_set:
                annotations_subset.data[ann.id] = ann
        return annotations_subset

    def subset_by_depth_range(
        self, min_depth: float, max_depth: float
    ) -> "Annotations":
        """Return annotations whose ``depth_in_m`` lies within a depth range.

        Depth comes from the depth regression (``up_vector``/``depth_offset``),
        not from ``z``. It is compared as a magnitude, so the range is in positive
        metres whether the project stores depth as positive or as negative height
        (e.g. after ``orient --use-chunk-transform``). Both bounds are inclusive
        and may be given in either order.

        If the regression is not set, ``z`` of the transformed coordinates is
        used instead (again as a magnitude), with a warning. This fallback needs
        transformed coordinates: annotations whose ``coords`` are still their
        ``orig_coords`` are left out, because their ``z`` is in the arbitrary
        model frame.

        Args:
            min_depth: Shallow bound in metres (e.g. ``8``).
            max_depth: Deep bound in metres (e.g. ``12``).

        Returns:
            New container (keeping this one's metadata) with the annotations in
            range. Annotations without coordinates are left out.

        Raises:
            ValueError: If the regression is not set and no annotation has
                transformed coordinates.
        """
        low, high = sorted((abs(min_depth), abs(max_depth)))
        annotations_subset = self._empty_like()
        if (
            getattr(self, "up_vector", None) is not None
            and getattr(self, "depth_offset", None) is not None
        ):
            for ann in self.data.values():
                if ann.orig_coords is None:
                    continue
                if low <= abs(ann.depth_in_m) <= high:
                    annotations_subset.data[ann.id] = ann
            return annotations_subset

        transformed = [
            ann
            for ann in self.data.values()
            if ann.coords is not None
            and ann.orig_coords is not None
            and not np.allclose(ann.coords, ann.orig_coords)
        ]
        if not transformed:
            raise ValueError(
                "Annotations 'up_vector' and/or 'depth_offset' not set and no "
                "transformed coordinates available; cannot filter by depth"
            )
        logger.warning(
            "Annotations 'up_vector' and/or 'depth_offset' not set; "
            "filtering on z of the transformed coords instead of depth_in_m"
        )
        if len(transformed) < len(self.data):
            logger.warning(
                f"{len(self.data) - len(transformed)} annotation(s) without "
                "transformed coordinates left out"
            )
        for ann in transformed:
            if low <= abs(ann.coords[2]) <= high:
                annotations_subset.data[ann.id] = ann
        return annotations_subset

    def _empty_like(self) -> "Annotations":
        """An empty container with this one's metadata (``world_transform``,
        ``filepath``, ``crops_root``, ``up_vector``, ``col_order``, sidecar, ...).

        Arrays, dicts and lists are copied (one level), so changing the subset's
        metadata leaves this container as it is; ``data``, ``measurements`` and
        ``duplicate_rows`` start empty, private caches are not carried over.
        """
        subset = Annotations()
        skip = {"data", "measurements", "duplicate_rows", "_iter"}
        for attr, val in self.__dict__.items():
            if attr in skip or (attr.startswith("_") and attr not in self._SUBSET_PRIVATE):
                continue
            if isinstance(val, np.ndarray):
                val = val.copy()
            elif isinstance(val, (dict, list)):
                val = type(val)(val)
            try:
                setattr(subset, attr, val)
            except Exception:  # noqa: BLE001 - e.g. a read-only property
                pass
        return subset

    def get_radius_from_2d_surface_area(self) -> None:
        """Set each annotation's ``radius`` from its 2D surface area measurement.

        Calls ``Annotation.get_radius_from_2d_surface_area()`` for every annotation
        that has ``SA_in_cm2`` set.  Annotations without it are skipped with a
        warning.  After this call, each annotation's ``self.radius`` is populated and
        can be used by ``get_point_cloud_by_radius`` and
        ``reduce_point_cloud_to_radius`` without passing an explicit radius.
        """
        missing_sa = []
        for ann_id, ann in self.data.items():
            if not ann.measurements.get("SA_in_cm2"):
                missing_sa.append(ann_id)
                continue
            ann.get_radius_from_2d_surface_area()
        if missing_sa:
            logger.warning(
                "SA_in_cm2 not set for the following annotations (skipped): %s",
                ", ".join(str(ann_id) for ann_id in missing_sa),
            )

    get_radius_from_2D_surface_area = get_radius_from_2d_surface_area  # deprecated alias (renamed 2026-11-25)

    def get_visibility_from_above(
        self,
        source: Any,
        radius: float = settings.VISIBILITY_RADIUS_M,
        threshold: float = settings.VISIBILITY_THRESHOLD_M,
        max_height: float = settings.VISIBILITY_MAX_HEIGHT_M,
        progress: bool = True,
    ) -> pd.DataFrame:
        """Whether each annotation is the surface seen from straight above, or lies under something.

        For each annotation, the top surface within ``radius`` of it in world XY (its footprint) is found with
        ``get_z_intercepts(..., surface="top")``: the surface a downward-looking camera, or a top-down map
        (``substrata segment --sampling xy_grid``), sees there. Only surfaces from ``threshold`` below the
        annotation to ``max_height`` above it count. The annotation is visible from above when that top
        surface lies at most ``threshold`` above it. For example, a point labelled on the sand under a table
        coral is not: the table top is the surface above it. Heights are along the world vertical. The
        annotations are not changed.

        Args:
            source: The plot's cloud: a :class:`~substrata.pointclouds.PointCloud` in the same world frame as
                the annotations (not an along-slope transform; checked as in :meth:`Annotation.get_image_matches`),
                or a :class:`~substrata.stratified.StratifiedPly` of the plot's PLY (full resolution, read
                cluster by cluster; uses the annotations' ``world_transform``).
            radius: Footprint radius (metres).
            threshold: Height (metres) above the annotation from which a surface obstructs it.
            max_height: How far above the annotation to look (metres).
            progress: Show a progress bar.

        Returns:
            One row per annotation with 3-D coordinates: ``id``; ``obstruction_height``, how far (metres) the
            top surface in the footprint lies above the annotation (0 when it lies at or below it);
            ``visible_from_above``, True when ``obstruction_height <= threshold``. Both are missing (NaN / NA)
            when no cloud point lies in the footprint within that height range.
        """
        from substrata.stratified import StratifiedPly

        W = getattr(self, "world_transform", None)
        identity = W is None or np.allclose(np.asarray(W, float), np.eye(4))
        # metres per world unit: an oriented project's world frame is in metres; otherwise the coords are in
        # model units of metres_per_unit (scale_factor)
        if identity:
            m_per_unit = _metres_per_unit(None, getattr(self, "scale_factor", None)) or 1.0
        else:
            m_per_unit = 1.0
        anns = [a for a in self.data.values() if a.coords is not None and np.all(np.isfinite(a.coords))]
        rows = pd.DataFrame({"id": [a.id for a in anns]})
        if not anns:
            return rows.assign(obstruction_height=pd.Series(dtype=float),
                               visible_from_above=pd.Series(dtype="boolean"))
        xyz = np.array([np.asarray(a.coords, float) for a in anns])
        z_ranges = np.c_[xyz[:, 2] - threshold / m_per_unit, xyz[:, 2] + max_height / m_per_unit]
        r = radius / m_per_unit
        if isinstance(source, StratifiedPly):
            top = source.get_z_intercepts(xyz[:, :2], r, z_ranges, world_transform=None if identity else W,
                                          surface="top", progress=progress)
        else:
            src_W = getattr(source, "world_transform", None)
            if src_W is not None and W is not None and not np.allclose(np.asarray(src_W, float), np.asarray(W, float)):
                raise ValueError("The cloud's world_transform does not match the annotations' (an along-slope "
                                 "transform, or another plot?)")
            top = source.get_z_intercepts(xyz[:, :2], r, surface="top", z_ranges=z_ranges, progress=progress)
        top_z = np.full(len(anns), np.nan)
        for a in top.data.values():
            top_z[int(a.id)] = float(a.coords[2])
        height = np.maximum(top_z - xyz[:, 2], 0.0) * m_per_unit  # NaN stays NaN
        rows["obstruction_height"] = height
        rows["visible_from_above"] = pd.array(
            [pd.NA if np.isnan(h) else bool(h <= threshold) for h in height], dtype="boolean")
        return rows

    def get_reference_normals(
        self, source_pcd: Any, window_m: float = 8.0, cell_m: float = 0.25
    ) -> None:
        """Set each annotation's ``reference_normal``: the seabed slope around it.

        The normal of the top surface of ``source_pcd`` smoothed over ``window_m``
        (:func:`~substrata.measurements.smoothed_surface_normals`), at the
        annotation's ``coords``. With a window well above the size of what is
        measured (colonies, boulders), it is the slope of the ground, independent
        of the radius the annotations' own point clouds are sampled with.
        :func:`~substrata.measurements.get_plane_angles` (``measure_all``) then
        also reports ``elevation_rel``, ``azimuth_rel`` and ``slope``.

        ``source_pcd`` and ``coords`` must be in the same metric, z-up frame (the
        world frame after ``orient``), as for :meth:`get_point_cloud_by_radius`.
        Annotations outside the cloud's extent keep ``reference_normal`` None.

        Args:
            source_pcd: Point cloud (anything with ``points``).
            window_m: Smoothing window (m): the scale of "the slope".
            cell_m: Elevation-model cell (m).
        """
        from substrata import measurements

        anns = list(self.data.values())
        if not anns:
            return
        xy = np.array([np.asarray(a.coords, dtype=float)[:2] for a in anns])
        normals = measurements.smoothed_surface_normals(
            source_pcd, xy, window_m=window_m, cell_m=cell_m
        )
        for ann, n in zip(anns, normals):
            ann.reference_normal = None if np.isnan(n).any() else n

    def get_min_radius(self) -> float:
        """Return the minimum ``radius`` across all annotations that have one set.

        Returns:
            Minimum radius in metres.

        Raises:
            ValueError: If no annotation has a radius set.
        """
        radii = [
            r
            for ann in self.data.values()
            if (r := getattr(ann, "radius", None)) is not None
        ]
        if not radii:
            raise ValueError("No annotation has a radius set")
        return float(min(radii))

    def get_max_radius(self) -> float:
        """Return the maximum ``radius`` across all annotations that have one set.

        Returns:
            Maximum radius in metres.

        Raises:
            ValueError: If no annotation has a radius set.
        """
        radii = [
            r
            for ann in self.data.values()
            if (r := getattr(ann, "radius", None)) is not None
        ]
        if not radii:
            raise ValueError("No annotation has a radius set")
        return float(max(radii))

    def get_point_cloud_by_radius(
        self,
        source_pcd: Any,
        radius: Optional[float] = None,
        cylinder: bool = False,
        radius_buffer: Optional[float] = None,
    ) -> None:
        """Get a point cloud around each annotation within a radius.

        Args:
            source_pcd: Source point cloud.
            radius: Search radius in metres.  If ``None``, each annotation's
                ``self.radius`` is used.  Call ``get_radius_from_2d_surface_area()``
                beforehand to set per-annotation radii automatically.
            cylinder: If True, a vertical cylinder (XY distance only, Z
                unconstrained); False (default), a 3D sphere. TPI/TRI need the
                cylinder (a sphere clips the annulus on a slope; use a radius >=
                ``radius_outer``). Roughness, plane angles and vector dispersion
                need the sphere: on a steep slope an unbounded cylinder takes in a
                long strip of surface and whatever lies above or below it (Ra about
                3x, plane elevation +38 deg on sa3_40m close-up targets at 0.15 m).
            radius_buffer: Additional metres added to each annotation's effective
                radius.  ``self.radius`` on each annotation is unaffected.
        """
        for ann in tqdm(
            self.data.values(), desc="Subsampling pointcloud for each annotation"
        ):
            ann.get_point_cloud_by_radius(
                source_pcd,
                radius=radius,
                cylinder=cylinder,
                radius_buffer=radius_buffer,
            )

    @_renamed_kwargs(show_progress="progress")
    def load_undecimated_neighborhoods(
        self,
        ply_filepath: str,
        radius: Optional[float] = None,
        scale_factor: float = 1.0,
        progress: bool = True,
        cylinder: bool = False,
    ) -> None:
        """Load undecimated point cloud neighborhoods from a PLY file for all annotations.

        Streams through the PLY file once and extracts neighborhoods around each
        annotation coordinate. This is memory-efficient as it only loads points
        within the specified radius for each annotation, avoiding loading the
        entire point cloud into memory.

        The neighborhoods are stored in each annotation's `simple_pcd` attribute.
        Each neighborhood is a separate SimplePointCloud object, so there are no
        memory duplicates between annotations.

        Args:
            ply_filepath: Path to the undecimated PLY file.
            radius: Real-world search radius in metres.  If ``None``, each
                annotation's ``self.radius`` is used.  Call
                ``get_radius_from_2d_surface_area()`` beforehand to populate
                per-annotation radii automatically.
            scale_factor: Scale factor that converts model-space units to real-world
                metres (real_distance = model_distance * scale_factor). The radius
                is divided by this value before searching so that the result
                corresponds to the requested real-world radius. Defaults to 1.0
                (no scaling).
            progress: Whether to show progress bar during extraction.
            cylinder: If True, use a vertical cylinder search (distance
                across the world vertical only): for TPI/TRI. False (default), a
                sphere: for roughness, plane angles and vector dispersion. The cylinder's radius is the
                same PLY-unit radius (``radius / scale_factor``) as the sphere's;
                the Annotations ``world_transform`` only sets its axis (the world
                vertical, in the PLY frame), so it does not rescale the radius.
                Returned neighborhoods are in original PLY space and are then
                transformed to world space as normal.

        Raises:
            ValueError: If ``radius`` is ``None`` and any annotation's
                ``self.radius`` is not set.
        """
        from substrata import pointclouds

        if len(self.data) == 0:
            logger.warning("No annotations to process")
            return

        # Collect coordinates and per-annotation radii in consistent order
        ann_ids = sorted(self.data.keys())
        target_coords = [self.data[ann_id].orig_coords for ann_id in ann_ids]

        # Build a per-annotation radius list (always passed as list internally)
        if radius is not None:
            radii = [radius / scale_factor] * len(ann_ids)
        else:
            radii = []
            for ann_id in ann_ids:
                r = getattr(self.data[ann_id], "radius", None)
                if r is None:
                    raise ValueError(
                        f"Annotation {ann_id}: no radius provided and "
                        "self.radius is not set"
                    )
                radii.append(r / scale_factor)

        # Extract neighborhoods in a single pass
        neighborhoods = pointclouds.stream_extract_neighborhoods_ply(
            ply_filepath,
            target_coords,
            radii,
            progress=progress,
            world_transform=self.world_transform,
            cylinder=cylinder,
        )

        # Assign results back to annotations and apply world transform so that
        # simple_pcd.points are in the same space as ann.coords (not orig_coords)
        apply_transform = not self.world_transform_is_identity
        for ann_id, neighborhood in zip(ann_ids, neighborhoods):
            if apply_transform:
                neighborhood.transform(self.world_transform)
            self.data[ann_id].simple_pcd = neighborhood

        logger.info(
            f"Loaded undecimated neighborhoods for {len(neighborhoods)} annotations"
        )

    def load_stratified_neighborhoods(
        self,
        ply_filepath: str,
        radius: Optional[float] = None,
        rounds: Optional[int] = None,
        cylinder: bool = False,
        progress: bool = True,
        footprint: str = "radius",
        z_band: Optional[float] = None,
        cell_size: Optional[float] = None,
        cell_window: int = 1,
    ) -> None:
        """Full-resolution neighbourhoods from a stratified PLY (``substrata stratify``).

        As :meth:`load_undecimated_neighborhoods` (``simple_pcd`` = the points
        within ``radius`` of each annotation, with colours and normals, in the
        frame of ``coords``), but reading only the clusters of the stratified PLY
        that the neighbourhoods overlap (``StratifiedPly.clusters_in_box``), each
        cluster once for all the annotations it serves, instead of scanning the
        whole file. ``rounds`` reads a uniform subsample (fewer rounds: sparser;
        default all: full resolution).

        Args:
            ply_filepath: The stratified PLY (with its ``.strat.npz`` index).
            radius: Radius in metres (the frame of ``coords``); ``None``: each
                annotation's ``radius`` (e.g. from
                :meth:`get_radius_from_2d_surface_area`).
            rounds: Detail level (``None``: all rounds).
            cylinder: A vertical cylinder (XY distance in the frame of
                ``coords``) instead of a sphere.
            progress: Show a progress bar over the clusters read.
            footprint: ``"radius"`` (a sphere or cylinder of ``radius``) or
                ``"patch"``: a top-down cookie-cutter of the annotation's own
                cells (``patch_cells``, from :meth:`~substrata.segmentation.
                Segmentation.to_patch_annotations`): the points whose XY falls in
                one of its ``patch_cell_size`` cells, so the colony's outline
                instead of a circle of its area. ``radius`` is then not needed;
                annotations without cells keep the radius footprint. Sets
                ``meta_data["footprint"]``.
            z_band: With ``"patch"`` / ``"cell"``: keep only points within
                ``z_band`` (m) of their cell's top surface (the cell's z), e.g. to
                leave out the ground under a table's canopy. ``None``: the whole
                column (bounded at 1 m for the read).
            cell_size: With ``footprint="cell"``: the grid cell (m). ``"cell"``
                cuts out the column of the annotation's own grid cell
                (``floor(xy / cell_size)``, e.g. a cell of a top-down grid
                segmentation, :meth:`~substrata.segmentation.Segmentation.
                to_annotations`), its top at the annotation's z.
            cell_window: With ``footprint="cell"``: the column of a square of
                ``cell_window`` x ``cell_window`` cells centred on the annotation's
                cell (odd; 1 = the cell alone, 3 = it and its 8 neighbours).

        Raises:
            ValueError: If ``radius`` is None and an annotation has no radius.
        """
        from substrata import pointclouds, stratified

        anns = [self.data[k] for k in sorted(self.data)]
        if not anns:
            return
        T = np.asarray(self.world_transform if self.world_transform is not None else np.eye(4), float)
        scale = float(abs(np.linalg.det(T[:3, :3])) ** (1.0 / 3.0)) or 1.0
        up = T[2, :3] / np.linalg.norm(T[2, :3])          # world vertical in the PLY frame (for the cylinder)
        if footprint not in ("radius", "patch", "cell"):
            raise ValueError("footprint must be 'radius', 'patch' or 'cell'")
        if footprint == "cell":
            if not cell_size:
                raise ValueError("footprint='cell' needs cell_size")
            if cell_window < 1 or cell_window % 2 == 0:
                raise ValueError("cell_window must be odd and >= 1")
            h = cell_window // 2
            off = np.array([(dx, dy) for dx in range(-h, h + 1) for dy in range(-h, h + 1)], float)
            for a in anns:
                c = np.asarray(a.coords, float)
                ctr = (np.floor(c[:2] / cell_size) + off + 0.5) * cell_size
                a.patch_cells = np.c_[ctr, np.full(len(ctr), c[2])].astype(np.float32)
                a.patch_cell_size = float(cell_size)
        radii, use_patch, boxes = [], [], []
        Ti = np.linalg.inv(T)
        for a in anns:
            cells = getattr(a, "patch_cells", None) if footprint in ("patch", "cell") else None
            if cells is not None and len(cells):
                cs = float(getattr(a, "patch_cell_size", 0.05))
                r = float(np.max(np.linalg.norm(np.asarray(cells, float)[:, :2] - np.asarray(a.coords, float)[:2], axis=1))) + cs
                use_patch.append(True)
                # the patch's columns, bounded: the cells' extent +- a cell in XY, +- z_band (else 1 m) in z (world),
                # as a box in the PLY frame (its 8 corners)
                cw = np.asarray(cells, float); pad = np.array([cs, cs, z_band if z_band is not None else 1.0])
                lo_w, hi_w = cw.min(0) - pad, cw.max(0) + pad
                corners = np.array([[x, y, z, 1.0] for x in (lo_w[0], hi_w[0]) for y in (lo_w[1], hi_w[1])
                                    for z in (lo_w[2], hi_w[2])]) @ Ti.T
                boxes.append((corners[:, :3].min(0), corners[:, :3].max(0)))
            else:
                r = radius if radius is not None else a.radius
                if r is None:
                    raise ValueError(f"Annotation {a.id}: no radius provided and self.radius is not set")
                use_patch.append(False)
                boxes.append(None)
            radii.append(float(r) / scale)
        sp = stratified.StratifiedPly(ply_filepath)
        centres = np.array([np.asarray(a.orig_coords, float) for a in anns])
        by_cluster: Dict[int, List[int]] = {}
        for i, (c, r) in enumerate(zip(centres, radii)):
            if boxes[i] is not None:
                lo_b, hi_b = boxes[i]
            else:
                ext = np.full(3, r) if not cylinder else np.full(3, r) + np.abs(up) * 1e6
                lo_b, hi_b = c - ext, c + ext
            for cl in sp.clusters_in_box(lo_b, hi_b):
                by_cluster.setdefault(int(cl), []).append(i)
        names = sp.dtype.names or ()
        has_rgb = all(k in names for k in ("red", "green", "blue"))
        has_nrm = all(k in names for k in ("nx", "ny", "nz"))
        parts: List[List[np.ndarray]] = [[] for _ in anns]
        for cl in tqdm(sorted(by_cluster), desc="Reading stratified clusters", disable=not progress):
            rec = sp.read_cluster(cl, rounds)
            xyz = stratified.ply_xyz(rec).astype(float)
            for i in by_cluster[cl]:
                if boxes[i] is not None:   # patch: the bounded box of its columns (the cells are cut out below)
                    sel = np.all((xyz >= boxes[i][0]) & (xyz <= boxes[i][1]), axis=1)
                    if sel.any():
                        parts[i].append(rec[sel])
                    continue
                d = xyz - centres[i]
                if cylinder:
                    d = d - np.outer(d @ up, up)
                sel = np.einsum("ij,ij->i", d, d) <= radii[i] ** 2
                if sel.any():
                    parts[i].append(rec[sel])
        for a, ps, patch in zip(anns, parts, use_patch):
            rec = np.concatenate(ps) if ps else np.empty(0, sp.dtype)
            pc = pointclouds.SimplePointCloud(
                stratified.ply_xyz(rec).astype(float),
                stratified.ply_rgb(rec) / 255.0 if has_rgb else None,
                np.column_stack([rec["nx"], rec["ny"], rec["nz"]]).astype(float) if has_nrm else None,
            )
            if not self.world_transform_is_identity:
                pc.transform(T)
            if patch:   # cookie-cutter: the points over the patch's own cells (and near their top surface)
                cells = np.asarray(a.patch_cells, float); cs = float(getattr(a, "patch_cell_size", 0.05))
                ck = np.floor(cells[:, 0] / cs).astype(np.int64) * 10_000_019 + np.floor(cells[:, 1] / cs).astype(np.int64)
                order = np.argsort(ck); ck, ctop = ck[order], cells[order, 2]
                pk = (np.floor(pc.points[:, 0] / cs).astype(np.int64) * 10_000_019
                      + np.floor(pc.points[:, 1] / cs).astype(np.int64))
                pos = np.clip(np.searchsorted(ck, pk), 0, len(ck) - 1)
                keep = ck[pos] == pk
                if z_band is not None:
                    keep &= np.abs(pc.points[:, 2] - ctop[pos]) <= z_band
                for attr in ("points", "colors", "normals"):
                    if getattr(pc, attr, None) is not None:
                        setattr(pc, attr, np.asarray(getattr(pc, attr))[keep])
                a.meta_data["footprint"] = "patch"
            a.simple_pcd = pc

    def load_measurements_from_csv(
        self,
        filepath: str,
        id_column: str = "id",
        measurement_columns: Optional[List[str]] = None,
    ) -> None:
        """Load measurements from a CSV file into each matching annotation.

        Matches rows by annotation ID and stores numeric column values in
        ann.measurements. Non-numeric columns (other than the ID column) are
        skipped automatically unless explicitly listed in measurement_columns.

        Args:
            filepath: Path to the CSV file.
            id_column: Column name containing annotation IDs. Defaults to the
                standard annotations ID column ("id").
            measurement_columns: Explicit list of columns to import. If None,
                all numeric columns except id_column are imported.
        """
        unmatched = []
        matched = set()
        with io.StringIO(_read_csv_text(filepath), newline="") as f:
            reader = csv.DictReader(f)
            if id_column not in reader.fieldnames:
                raise ValueError(
                    f"ID column '{id_column}' not found in CSV. "
                    f"Available columns: {list(reader.fieldnames)}"
                )

            if measurement_columns is not None:
                cols = [c for c in measurement_columns if c != id_column]
            else:
                # Auto-detect: keep only columns whose first non-empty value
                # can be parsed as float (determined per-row below)
                cols = None

            for row in reader:
                ann_id = row[id_column].strip()
                if ann_id not in self.data:
                    unmatched.append(ann_id)
                    continue

                if cols is None:
                    # First pass: build list from this row's parseable columns
                    cols = []
                    for col, val in row.items():
                        if col == id_column:
                            continue
                        try:
                            float(val)
                            cols.append(col)
                        except (ValueError, TypeError):
                            pass

                for col in cols:
                    try:
                        self.data[ann_id].measurements[col] = float(row[col])
                    except (ValueError, KeyError):
                        pass

                matched.add(ann_id)

        log = logger.warning if not matched else logger.info
        log(
            "Loaded measurements for %d/%d annotations from %s",
            len(matched),
            len(self.data),
            filepath,
        )
        if unmatched:
            logger.warning(
                "The following CSV IDs had no matching annotation (skipped): %s",
                ", ".join(unmatched),
            )

    def reduce_point_cloud_to_radius(self) -> None:
        """Filter each annotation's simple_pcd to retain only points within its radius.

        Delegates to ``Annotation.reduce_point_cloud_to_radius()`` for each
        annotation.  Annotations whose ``self.radius`` is not set are skipped with a
        warning.  Call ``get_radius_from_2d_surface_area()`` beforehand to populate
        radii automatically from surface-area measurements.
        """
        missing_radius = []
        for ann_id, ann in self.data.items():
            if getattr(ann, "radius", None) is None:
                missing_radius.append(ann_id)
                continue
            ann.reduce_point_cloud_to_radius()
        if missing_radius:
            logger.warning(
                "radius not set for the following annotations (skipped): %s",
                ", ".join(str(ann_id) for ann_id in missing_radius),
            )

    def measure_all(
        self,
        measurement_func: Union[Callable, str],
        *args: Any,
        generate_images: bool = False,
        n_jobs: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Conduct measurements for all annotations.

        Args:
            measurement_func: Function to measure an annotation, or its name
                as a string (resolved from :mod:`substrata.measurements`).
            *args: Additional positional arguments forwarded to the measurement.
            generate_images: If True, also produce and retain the per-annotation
                QC images (``*_image`` measurement keys) so they can later be
                rendered with :func:`~substrata.visualizations.save_measurement_visualizations_to_pdf`.
                Defaults to False: the QC images (plotly/Kaleido renders for
                roughness, dispersion and plane angles in particular) are the
                dominant memory cost and each spawns a headless browser, so batch
                runs compute the scalar metrics only. Re-run with
                ``generate_images=True`` (optionally on a subset) when you want
                the images for visual QC. Note the QC renders use plotly/Kaleido
                (a headless browser); generating them for many annotations at
                once is slow and heavy, so prefer a subset and/or ``n_jobs=1``.
            n_jobs: Number of parallel (thread) workers. Defaults to
                ``settings.DEFAULT_MEASURE_N_JOBS`` (a small cap rather than all
                cores) because the measurements are memory-heavy; pass ``-1`` to
                use every core, or ``1`` to run serially.
            **kwargs: Additional keyword arguments forwarded to the measurement.
        """
        if isinstance(measurement_func, str):
            measurement_func = getattr(measurements, measurement_func)
        # Thread the image toggle to each annotation's measure() (which pops it).
        kwargs["generate_image"] = generate_images
        if n_jobs is None:
            n_jobs = settings.DEFAULT_MEASURE_N_JOBS
        if measurement_func.__name__ in [
            "get_mask_surface_area", "calc_tpi_and_tri", "calc_benthic_fraction",
        ]:
            # Do not parallelize (cannot pickle the fastai learner / SAM model)
            results = {}
            for ann in tqdm(
                self.data.values(),
                desc="Conducting {} measurement for all annotations...".format(
                    measurement_func
                ),
            ):
                ann_id, output = ann.measure(measurement_func, *args, **kwargs)
                results[ann_id] = output
        else:
            # Use the threading backend (not loky processes) for all parallel
            # measurements. Process workers pickle a full private copy of every
            # argument and of each annotation object into every worker — for gap
            # fraction that means the whole point cloud, and for all measurements
            # it means each annotation's accumulated state (retained QC images,
            # image matches). That pickling pressure is what exhausts RAM and
            # makes loky workers die with "a worker stopped ... memory leak".
            # Threads share those objects by reference (one copy total), and the
            # heavy work is GIL-releasing NumPy / cv2 / open3d, so it still runs
            # concurrently.
            with tqdm_joblib(
                tqdm(
                    desc="Conducting {} measurement for all annotations...".format(
                        measurement_func
                    ),
                    total=len(self.data),
                )
            ):
                results_list = Parallel(n_jobs=n_jobs, prefer="threads")(
                    delayed(ann.measure)(measurement_func, *args, **kwargs)
                    for ann in self.data.values()
                )
            results = dict(results_list)

        for id, output in results.items():
            if measurement_func.__name__ == "calc_gap_fraction":
                self.data[id].measurements["gapF_raw"] = output[0]
                self.data[id].measurements["gapF_fill"] = output[1]
                self.data[id].measurements["gapF_image"] = output[2]
            elif measurement_func.__name__ == "get_rgb_stats":
                self.data[id].measurements["median_red"] = output[0]
                self.data[id].measurements["median_green"] = output[1]
                self.data[id].measurements["median_blue"] = output[2]
                self.data[id].measurements["luminance"] = output[3]
            elif measurement_func.__name__ == "get_dev_rugosity":
                self.data[id].measurements["dev_rug"] = output[0]
            elif measurement_func.__name__ == "calc_roughness":
                self.data[id].measurements["Ra"] = output[0]
                self.data[id].measurements["Rq"] = output[1]
                self.data[id].measurements["roughness_image"] = output[2]
            elif measurement_func.__name__ == "get_vector_dispersion":
                self.data[id].measurements["vector_disp"] = output[0]
                self.data[id].measurements["vector_dispersion_image"] = output[1]
            elif measurement_func.__name__ == "get_mask_surface_area":
                self.data[id].measurements["SA_in_cm2"] = output[0]
            elif measurement_func.__name__ == "get_plane_angles":
                self.data[id].measurements["theta"] = output[0]
                self.data[id].measurements["psi"] = output[1]
                self.data[id].measurements["elevation"] = output[2]
                self.data[id].measurements["plane_coeffs"] = output[3]
                self.data[id].measurements["azimuth"] = output[4]
                self.data[id].measurements["elevation_image"] = output[5]
                if len(output) > 6:   # relative to the annotation's reference_normal
                    self.data[id].measurements.update(output[6])
            elif measurement_func.__name__ == "calc_tpi_and_tri":
                self.data[id].measurements["tpi_abs"] = output[0]
                self.data[id].measurements["std_annulus_z"] = output[1]
                self.data[id].measurements["tpi_plane"] = output[2]
                self.data[id].measurements["std_annulus_plane"] = output[3]
                self.data[id].measurements["tri_abs"] = output[4]
                self.data[id].measurements["tri_plane"] = output[5]
                self.data[id].measurements["tpi_image"] = output[6]
            elif measurement_func.__name__ == "calc_benthic_fraction" and output:
                result = output[0]
                self.data[id].measurements["benthic_fraction"] = result["fraction"]
                self.data[id].measurements["benthic_target_class"] = (
                    result["target_class"]
                )
                self.data[id].measurements["benthic_fraction_interacting"] = (
                    result["fraction_interacting"]
                )
                self.data[id].measurements["benthic_fraction_image"] = result["image"]

    def save(self, filepath: str, orig_coords_only: bool = False) -> None:
        """Save the annotations to a CSV file (written atomically).

        Columns: the modelled ones (id, coordinates, label, camera view, depth,
        predictions), then every other column read from the file
        (``other_cols``, in file order), then ``meta_data`` and scalar
        ``measurements`` (sorted). A ``meta_data`` or measurement value replaces
        an ``other_cols`` value of the same name. Rows of ``extra_coords``
        (``<id>_left`` / ``<id>_right``) follow their annotation and repeated-id
        rows (``duplicate_rows``) come last, so a load-save round trip keeps
        every row and cell.

        Args:
            filepath: Output file path.
            orig_coords_only: If True, only output orig_coords and not world coords.
        """
        anns = list(self.data.values())
        # Header - core columns
        col_headers = ["id", "orig_x", "orig_y", "orig_z", "label", "label_conf"]
        if not orig_coords_only:
            col_headers.extend(["world_x", "world_y", "world_z"])
        col_headers.extend(["cam_filepath", "cam_x", "cam_y", "depth"])
        # Consensus-prediction columns, only once predictions exist (or were loaded)
        loaded_preds = (getattr(self, "col_order", None) or {}).get("pred_label")
        with_preds = loaded_preds is not None or any(
            getattr(ann, "pred_label", None) is not None for ann in anns
        )
        if with_preds:
            col_headers.extend(list(PREDICTION_COLUMNS))
        # Header - specific to InterceptAnnotation instances
        if anns and isinstance(anns[0], InterceptAnnotation):
            col_headers.extend(
                ["search_radius", "is_extrapolated", "estimated_intercept_world_coords"]
            )
        core = set(col_headers)
        # Header - columns read from the file and not modelled, in file order
        other_headers: Dict[str, None] = {}
        for ann in anns:
            other_headers.update(dict.fromkeys(_other_cols_dict(ann)))
        for row in getattr(self, "duplicate_rows", None) or []:
            other_headers.update(dict.fromkeys(row))
        for ann in anns:
            for row in (getattr(ann, "extra_rows", None) or {}).values():
                other_headers.update(dict.fromkeys(row))
        world = {"world_x", "world_y", "world_z"}
        col_headers.extend(
            h for h in other_headers if h not in core and not (h in world)
        )
        # Header - metadata and measurements (measurement images left out)
        meta_headers = set()
        measure_headers = set()
        for ann in anns:
            meta_headers.update(ann.meta_data.keys())
            measure_headers.update(k for k in ann.measurements if "_image" not in k)
        listed = set(col_headers)
        col_headers.extend(sorted(h for h in meta_headers if h not in listed))
        listed = set(col_headers)
        col_headers.extend(sorted(h for h in measure_headers if h not in listed))

        def blank(value: Any) -> Any:
            return "" if value is None else value

        output_rows = [col_headers]
        for ann in anns:
            row: Dict[str, Any] = dict(_other_cols_dict(ann))
            row.update(
                id=ann.id, label=blank(getattr(ann, "label", None)),
                label_conf=blank(getattr(ann, "label_conf", None)),
            )
            row.update(zip(("orig_x", "orig_y", "orig_z"), ann.orig_coords))
            if not orig_coords_only:
                row.update(zip(("world_x", "world_y", "world_z"), ann.coords))
            # Camera columns (from image_match if available; otherwise any loaded values)
            match = getattr(ann, "image_match", None)
            if match is not None and getattr(match, "cam", None) is not None:
                cam_view = (getattr(match.cam, "filepath", None),
                            getattr(match, "x", None), getattr(match, "y", None))
            else:
                cam_view = (getattr(ann, "cam_filepath", None),
                            getattr(ann, "cam_x", None), getattr(ann, "cam_y", None))
            row.update(zip(("cam_filepath", "cam_x", "cam_y"), map(blank, cam_view)))
            row["depth"] = blank(getattr(ann, "depth_sensor_m", None))
            if with_preds:
                for name in PREDICTION_COLUMNS:
                    row[name] = blank(getattr(ann, name, None))
            if isinstance(ann, InterceptAnnotation):
                row["search_radius"] = ann.search_radius
                row["is_extrapolated"] = ann.is_extrapolated
                row["estimated_intercept_world_coords"] = ann.estimated_intercept_coords
            row.update(ann.meta_data)
            row.update(
                (k, v) for k, v in ann.measurements.items() if "_image" not in k
            )
            output_rows.append([blank(row.get(h)) for h in col_headers])
            # Rows of the annotation's extra coordinates (e.g. ``<id>_left``)
            extra_rows = getattr(ann, "extra_rows", None) or {}
            for full_id, coords in ann.extra_coords.items():
                extra = dict(extra_rows.get(full_id, {}))
                extra["id"] = full_id
                orig = ann.orig_extra_coords.get(full_id, coords)
                extra.update(zip(("orig_x", "orig_y", "orig_z"), orig))
                if not orig_coords_only:
                    extra.update(zip(("world_x", "world_y", "world_z"), coords))
                output_rows.append([blank(extra.get(h)) for h in col_headers])
        for dup in getattr(self, "duplicate_rows", None) or []:
            output_rows.append([blank(dup.get(h)) for h in col_headers])

        with _path_lock(filepath):
            write_csv_rows(filepath, output_rows)
        # Remember the file for in-memory annotations; a later save elsewhere
        # (e.g. a backup) must not move the crops_root of loaded annotations.
        if getattr(self, "filepath", None) is None:
            self.filepath = filepath

    def __determine_col_order(self, cols: List[str]) -> Dict[str, Optional[int]]:
        """Determine the column of each field from the header row.

        Args:
            cols: The header cells.

        Returns:
            Dictionary mapping field names to column indices (None if absent).

        Raises:
            ValueError: If a mandatory column is missing.
        """
        columns = [col.strip().strip('"').strip() for col in cols]

        def get_col_index(names: List[str], mandatory: bool = True) -> Optional[int]:
            for name in names:
                if name in columns:
                    return columns.index(name)
            if mandatory:
                raise ValueError(
                    "Compulsory header columns missing in annotations file: "
                    "{0} not in {1}".format(", ".join(names), ", ".join(columns))
                )
            return None

        return {
            field_name: get_col_index(possible_names, mandatory=mandatory)
            for field_name, possible_names, mandatory in self._FIELD_CONFIG
        }

    def __other_column_names(
        self, names: List[str], data_rows: List[List[str]]
    ) -> Dict[int, str]:
        """The header of each column the class does not model, by column index.

        Names are made unique (``notes``, ``notes_2``; never one of the columns
        :meth:`save` writes itself); a column without a header is ``col_<i>``.
        """
        primary = {i for i in self.col_order.values() if i is not None}
        width = max([len(names)] + [len(r) for r in data_rows])
        used = {self._SAVE_NAMES.get(f, f) for f, _, _ in self._FIELD_CONFIG}
        out: Dict[int, str] = {}
        for i in range(width):
            if i in primary:
                continue
            name = names[i].strip() if i < len(names) and names[i].strip() else f"col_{i}"
            key, n = name, 2
            while key in used:
                key, n = f"{name}_{n}", n + 1
            used.add(key)
            out[i] = key
        return out

    def __row_dict(self, cols: List[str]) -> Dict[str, str]:
        """One CSV row as ``{header written by save: cell}``."""
        row = {}
        for field, _, _ in self._FIELD_CONFIG:
            idx = self.col_order.get(field)
            if idx is not None and idx < len(cols):
                row[self._SAVE_NAMES.get(field, field)] = cols[idx]
        row.update(self.__other_cells(cols))
        return row

    def __other_cells(self, cols: List[str]) -> Dict[str, str]:
        """The cells of the columns the class does not model, ``{header: cell}``."""
        names = getattr(self, "_other_col_names", None) or {}
        return {names[i]: v for i, v in enumerate(cols) if i in names}

    def __get_annotation_fields(self, cols: List[str]) -> Tuple[
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Dict[str, str],
        Optional[str],
    ]:
        """Get annotation values.

        Args:
            cols: List of column values.

        Returns:
            Tuple containing id, orig_x, orig_y, orig_z, label, label_conf,
            world_x, world_y, world_z, cam_filepath, cam_x, cam_y, the other
            columns (``{header: value}``) and depth.
        """

        def get_value(key: str) -> Optional[str]:
            idx = self.col_order.get(key)
            return cols[idx] if idx is not None and idx < len(cols) else None

        field_values = {
            field_name: get_value(field_name) for field_name, _, _ in self._FIELD_CONFIG
        }
        return (
            field_values["id"],
            field_values["orig_x"],
            field_values["orig_y"],
            field_values["orig_z"],
            field_values["label"],
            field_values["label_conf"],
            field_values["world_x"],
            field_values["world_y"],
            field_values["world_z"],
            field_values["cam_filepath"],
            field_values["cam_x"],
            field_values["cam_y"],
            self.__other_cells(cols),
            field_values["depth_sensor_m"],
        )

    def __set_prediction_fields(self, ann: "Annotation", cols: List[str]) -> None:
        """Load the optional consensus-prediction columns into ``ann``."""

        def get_value(key: str) -> Optional[str]:
            idx = self.col_order.get(key)
            value = cols[idx] if idx is not None and idx < len(cols) else None
            return value if value not in (None, "") else None

        ann.pred_label = get_value("pred_label")
        pred_conf = get_value("pred_conf")
        ann.pred_conf = float(pred_conf) if pred_conf is not None else None
        pred_n = get_value("pred_n")
        ann.pred_n = int(float(pred_n)) if pred_n is not None else None
        ann.pred_model = get_value("pred_model")
        pred_agree = get_value("pred_agree")
        ann.pred_agree = float(pred_agree) if pred_agree is not None else None
        ann.pred_top = get_value("pred_top")


class Annotation:
    """Class that holds information about an annotation."""

    def __init__(
        self,
        coords: Union[List[float], np.ndarray],
        id: Optional[str] = None,
        parent: Optional["Annotations"] = None,
    ) -> None:
        self.coords = self.orig_coords = np.asarray(coords, dtype=float)
        self.id = id
        self.parent = parent
        self.image_match = None  # selected image match for measurements
        self.image_matches = []
        self.classification = None
        self.radius: Optional[float] = None
        # normal of a reference surface (e.g. the seabed) at the annotation, for
        # get_plane_angles' relative angles (set by Annotations.get_reference_normals)
        self.reference_normal: Optional[np.ndarray] = None
        self.simple_pcd = None
        self.label: Optional[str] = None
        self.label_conf: Optional[str] = None
        self.meta_data = {}
        self.measurements = {}
        # CSV columns the class does not model, {header: cell} (written back by save)
        self.other_cols: Dict[str, str] = {}
        self.extra_coords = {}
        self.orig_extra_coords = {}
        # the CSV cells of each extra_coords row, {full id: {header: cell}}
        self.extra_rows: Dict[str, Dict[str, str]] = {}
        # Optional camera fields loaded/saved from CSV
        self.cam_filepath: Optional[str] = None
        self.cam_x: Optional[float] = None
        self.cam_y: Optional[float] = None
        self.depth_sensor_m: Optional[float] = None
        # Consensus prediction across this annotation's crops (see predict)
        self.pred_label: Optional[str] = None
        self.pred_conf: Optional[float] = None
        self.pred_n: Optional[int] = None
        # which classifier made it (classification.classifier_fingerprint)
        self.pred_model: Optional[str] = None
        # the share of the views used whose own prediction is the consensus (low:
        # the views see different things, e.g. something in front of the point)
        self.pred_agree: Optional[float] = None
        # the consensus' most likely classes, "CST:0.620;CSE:0.200;..." (format_pred_top)
        self.pred_top: Optional[str] = None

    @property
    def depth_in_m(self) -> float:
        """Depth in meters from the 3D regression (orig frame).

        Uses the regression model stored on the parent:
            depth ≈ depth_offset + up_vector · orig_coords

        Returns:
            float: Depth value in meters, or None if inputs are missing.
        """
        if self.orig_coords is None:
            print(f"No coordinates found for annotation {self.id}")
            return None

        if (
            not hasattr(self.parent, "up_vector")
            or self.parent.up_vector is None
            or not hasattr(self.parent, "depth_offset")
            or self.parent.depth_offset is None
        ):
            print("Annotations 'up_vector' and/or depth_offset not set")
            return None

        return depth_in_m(
            self.orig_coords, self.parent.up_vector, self.parent.depth_offset
        )

    def show(self) -> None:
        """Show the annotation."""
        if self.simple_pcd is None:
            self.get_point_cloud_by_radius(self.parent.pcd, 0.2)
        from substrata import visualizations  # lazy: figures only

        visualizations.show(self.simple_pcd, highlight_coords=self.coords)

    def show_position(self, pcd: Any, color=False, zoom=None) -> Any:
        """Show this annotation's position over a point-cloud ortho map.

        Args:
            pcd: Point cloud to draw as background.
            color: Draw the background in true colour when True; otherwise
                (default) desaturate it to grey.
            zoom: Optional side length in metres of a square window centred
                on the annotation (e.g. ``zoom=1`` shows a 1x1 m area).

        Returns:
            PIL.Image.Image: Ortho map with the annotation marked in red.
        """
        from substrata.ortho import OrthoMap

        return OrthoMap(pcd).show(
            highlights=self,
            grayscale=not color,
            crop=(self.coords, zoom) if zoom else None,
        )

    def show_measurement_image(self, key: str, width: float = 12) -> None:
        """Display a stored measurement image (e.g. ``tpi_image``).

        See :func:`substrata.visualizations.show_measurement_image`.
        """
        from substrata import visualizations  # lazy: figures only

        visualizations.show_measurement_image(self, key, width=width)

    def show_measurement_images(self, width: float = 12) -> None:
        """Display all stored measurement images (keys ending in ``_image``).

        See :func:`substrata.visualizations.show_measurement_images`.
        """
        from substrata import visualizations  # lazy: figures only

        visualizations.show_measurement_images(self, width=width)

    def add_extra_coords(self, line: Union[str, List[str]]) -> None:
        """Add extra coordinates to the annotation.

        Args:
            line: The CSV row of the extra coordinates: its cells, or the line
                (parsed with the ``csv`` module).
        """
        cols = next(csv.reader([line])) if isinstance(line, str) else list(line)
        full_id = cols[self.parent.col_order["id"]]
        self.extra_coords[full_id] = np.array(
            [
                cols[self.parent.col_order["orig_x"]],
                cols[self.parent.col_order["orig_y"]],
                cols[self.parent.col_order["orig_z"]],
            ],
            dtype=float,
        )
        self.orig_extra_coords[full_id] = self.extra_coords[full_id]

    def get_radius_from_2d_surface_area(self) -> float:
        """Calculate the radius in meters using the 2D surface area in cm².

        Sets ``self.radius`` as a side effect so the value is available for
        downstream methods such as ``get_point_cloud_by_radius`` and
        ``reduce_point_cloud_to_radius``.

        Returns:
            Radius in meters.
        """
        radius_cm = np.sqrt(self.measurements["SA_in_cm2"] / np.pi)
        self.radius = radius_cm / 100
        return self.radius

    get_radius_from_2D_surface_area = get_radius_from_2d_surface_area  # deprecated alias (renamed 2026-11-25)

    def get_point_cloud_by_radius(
        self,
        source_pcd: Any,
        radius: Optional[float] = None,
        cylinder: bool = False,
        radius_buffer: Optional[float] = None,
    ) -> None:
        """Get a point cloud for annotation by sampling a point cloud within a radius.

        Args:
            source_pcd: Source point cloud.
            radius: Search radius in metres.  If ``None``, ``self.radius`` is used.
                Call ``get_radius_from_2d_surface_area()`` beforehand to set it
                automatically from the surface-area measurement.
            cylinder: If True, a vertical cylinder (XY distance only, Z
                unconstrained): for TPI/TRI. False (default), a 3D sphere: for
                roughness, plane angles and vector dispersion.
            radius_buffer: Additional metres added to the effective radius before
                sampling.  Useful when a larger neighbourhood is needed for
                downstream analysis (e.g. TPI annulus); ``self.radius`` is
                unaffected.

        Raises:
            ValueError: If ``radius`` is ``None`` and ``self.radius`` is not set.
        """
        if radius is None:
            if self.radius is None:
                raise ValueError(
                    f"Annotation {self.id}: no radius provided and self.radius is not set"
                )
            radius = self.radius
        effective_radius = radius + (radius_buffer or 0.0)
        self.simple_pcd = source_pcd.subsample_pointcloud_by_radius(
            self.coords, effective_radius, cylinder=cylinder
        )

    def reduce_point_cloud_to_radius(self) -> None:
        """Filter simple_pcd to retain only points within ``self.radius``.

        Applies a 3D sphere filter centred on ``self.coords`` (the frame of the
        cloud :meth:`get_point_cloud_by_radius` sampled ``simple_pcd`` from). Call
        ``get_radius_from_2d_surface_area()`` beforehand to set ``self.radius``
        automatically, or assign it directly.

        Raises:
            ValueError: If ``self.radius`` is not set.
        """
        if self.radius is None:
            raise ValueError(f"Annotation {self.id}: self.radius is not set")
        if self.simple_pcd is None:
            return
        centre = np.asarray(self.coords, dtype=float)
        distances_sq = np.sum((self.simple_pcd.points - centre) ** 2, axis=1)
        mask = distances_sq <= self.radius**2
        self.simple_pcd.points = self.simple_pcd.points[mask]
        if hasattr(self.simple_pcd, "colors") and self.simple_pcd.colors is not None:
            self.simple_pcd.colors = self.simple_pcd.colors[mask]
        if hasattr(self.simple_pcd, "normals") and self.simple_pcd.normals is not None:
            self.simple_pcd.normals = self.simple_pcd.normals[mask]
        if hasattr(self.simple_pcd, "labels") and self.simple_pcd.labels is not None:
            self.simple_pcd.labels = self.simple_pcd.labels[mask]

    def transform_coords(self, transform: np.ndarray) -> None:
        """Apply a transformation to the annotation coordinates.

        Args:
            transform: Transformation matrix.
        """
        self.coords = geom.transform_coords(self.coords, transform)
        for full_id in self.extra_coords:
            self.extra_coords[full_id] = geom.transform_coords(
                self.extra_coords[full_id], transform
            )

    def reverse_transform_coords(self, transform: np.ndarray) -> None:
        """Revert the transformation of annotation coordinates.

        Args:
            transform: Transformation matrix.
        """
        inverse_transform = np.linalg.inv(transform)
        self.orig_coords = geom.transform_coords(self.coords, inverse_transform)

    def get_image_matches(
        self,
        cams: List[Any],
        max_cams: Optional[int] = None,
        pcd: Optional[Any] = None,
        use_orig_coords: bool = True,
        intercept_radius: float = settings.DEFAULT_INTERCEPT_SEARCH_RADIUS,
        reprojection_threshold_uncertain: float = settings.DEFAULT_REPROJECTION_THRESHOLD_UNCERTAIN,
        reprojection_threshold_discard: float = settings.DEFAULT_REPROJECTION_THRESHOLD_DISCARD,
        enabled_cameras_only: bool = True,
        debug: bool = False,
        occluder: Optional[Any] = None,
        blocked_min: int = settings.OCCLUSION_BLOCKED_MIN,
        occlusion_check: int = settings.OCCLUSION_CHECK_VIEWS,
        camera_group: Optional[str] = None,
        sort: str = "relevance",
    ) -> List[Any]:
        """Get all cameras where the annotation is in view.

        Order (``sort``): ``"relevance"`` (default; :func:`cameras._relevance`, a cost: near, facing the camera
        and near the image centre first) or ``"distance"`` (nearest camera centre first, e.g. for the sharpest
        crops). Either way, with an occlusion test the obstructed matches come last. Each match gets
        ``distance``, from the camera centre to the point in world units (metres for a scaled model), whichever
        frame ``use_orig_coords`` projects in.

        ``camera_group``: only the cameras of that group (:func:`cameras.resolve_camera_group`: a camera type, a
        photo group such as ``"auv"``, ``"enabled"`` or ``"all"``). A named group includes its disabled cameras
        (e.g. the AUV photos aligned into a diver plot, which its cams.xml disables), so
        ``enabled_cameras_only`` applies only without a group.

        Occlusion: with ``pcd``, the reprojection test drops or flags matches
        (unchanged). With ``occluder`` (a :class:`substrata.stratified.Occluder`)
        instead, nothing is dropped: the ``occlusion_check`` most relevant
        matches are tested on the stratified subsample (``m.blockers``, the
        points on the line of sight) and flagged ``potentially_obstructed`` from
        ``blocked_min`` on; untested ones keep ``blockers`` None.

        Args:
            cams: List of camera objects.
            max_cams: Maximum number of matches to return.
            pcd: Optional point cloud for filtering.
            use_orig_coords: Whether to use original coordinates.
            intercept_radius: Search radius for intercepts.
            reprojection_threshold_uncertain: Threshold for uncertain matches.
            reprojection_threshold_discard: Threshold for discarding matches.
            enabled_cameras_only: Whether to only use enabled cameras.
            debug: Whether to print debug information.
            occluder: Optional stratified-subsample occlusion test (see above);
                ignored when ``pcd`` is given.
            blocked_min: Subsample points on the line of sight that flag a match.
            occlusion_check: How many of the most relevant matches are tested
                (the nearest, with ``sort="distance"``).
            camera_group: Only this camera group's cameras (see above).
            sort: ``"relevance"`` or ``"distance"`` (see above).

        Returns:
            List of image match objects.
        """
        if sort not in ("relevance", "distance"):
            raise ValueError(f"sort must be 'relevance' or 'distance', not {sort!r}")
        if camera_group is not None:
            cams = cameras.cameras_in_group(cams, camera_group)[2]
            enabled_cameras_only = False
        order = (lambda m: m.relevance) if sort == "relevance" else (lambda m: m.distance)
        # If pcd is given, check that the annotations transform matches the pcd transform
        if pcd is not None and self.parent is not None:
            if not np.allclose(self.parent.world_transform, pcd.world_transform):
                raise ValueError(
                    "The annotations transform does not match the pcd transform"
                )
        # The cameras that see the point (all at once: cameras.pixel_hits)
        image_matches = []
        coords = self.orig_coords if use_orig_coords else self.coords
        for cam, x, y, depth, relevance in cameras.pixel_hits(
            cams, coords, use_orig_coords=use_orig_coords, enabled_only=enabled_cameras_only
        ):
            if debug:
                print(
                    f"Cam {cam.cam_id} has pixel match at: {x}, {y}, {depth}, {relevance}"
                )

            image_match = cameras.ImageMatch(
                cam, x, y, depth, relevance, annotation=self
            )
            image_match.distance = cameras.world_distance(cam, coords, use_orig_coords)
            # Classify according to reprojection error if pcd is provided
            if pcd is not None:
                keep = cameras.keep_by_reprojection(
                    image_match, pcd, intercept_radius,
                    reprojection_threshold_uncertain, reprojection_threshold_discard,
                )
                if debug:
                    print(f"Reprojection error: {image_match.reprojection_error}")
                if not keep:
                    continue  # no intercept found, or the error exceeds the threshold
            image_matches.append(image_match)

        if pcd is None and occluder is not None and image_matches:
            self._flag_occluded(image_matches, occluder, blocked_min, occlusion_check, order=order)

        # If ImageMatches found, sort (by relevance or distance) and obstruction
        if len(image_matches) > 0:
            if pcd is None and occluder is not None:
                image_matches = sorted(
                    image_matches,
                    key=lambda x: (x.potentially_obstructed is True, order(x)),
                )
            elif pcd is not None:
                image_matches = sorted(
                    image_matches, key=lambda x: (x.potentially_obstructed, order(x))
                )
            else:
                image_matches = sorted(image_matches, key=order)

            # Return no more than max_cams
            if max_cams and len(image_matches) > max_cams:
                self.image_matches = image_matches[:max_cams]
                self.image_match = image_matches[0]
                return image_matches[:max_cams]
            else:
                self.image_matches = image_matches
                self.image_match = image_matches[0]
                return image_matches

        self.image_matches = []
        self.image_match = None
        return []

    def _parent_metres_per_unit(self) -> Optional[float]:
        """Metres per original model unit, from the parent :class:`Annotations`:
        its ``metres_per_unit`` (set by the initializer), else
        :func:`substrata.frames.metres_per_unit` of its ``world_transform`` (and
        ``scale_factor``, if any). None without a parent."""
        parent = self.parent
        if parent is None:
            return None
        mpu = getattr(parent, "metres_per_unit", None)
        if mpu:
            return float(mpu)
        return _metres_per_unit(getattr(parent, "world_transform", None),
                                getattr(parent, "scale_factor", None))

    def _flag_occluded(
        self, image_matches: List[Any], occluder: Any, blocked_min: int,
        occlusion_check: int, wants: Optional[Callable[[Any], bool]] = None,
        order: Optional[Callable[[Any], float]] = None,
    ) -> None:
        """Set ``blockers`` / ``potentially_obstructed`` on the first matches in
        ``order`` (default the most relevant), tested on the stratified subsample
        (original frame). With ``wants``, a match is only tested while
        ``wants(m)`` is true (asked in that order, after the earlier ones were
        tested); the others keep ``blockers`` None."""
        order = order or (lambda x: x.relevance)
        p = np.asarray(self.orig_coords, float)
        normal = occluder.normal_at(p) if image_matches else None
        margin = occluder.line_of_sight_margin(scale_factor=self._parent_metres_per_unit())
        for k, m in enumerate(sorted(image_matches, key=order)):
            if k >= occlusion_check or (wants is not None and not wants(m)):
                m.blockers, m.potentially_obstructed = None, None
                continue
            T = np.asarray(m.cam.orig_camera_transform, float).reshape(4, 4)
            m.blockers = occluder.blockers(T[:3, 3], p, margin, normal)
            m.potentially_obstructed = m.blockers >= blocked_min

    def get_first_image_match(
        self,
        cams: List[Any],
        pcd: Optional[Any] = None,
        use_orig_coords: bool = True,
        intercept_radius: float = settings.DEFAULT_INTERCEPT_SEARCH_RADIUS,
        reprojection_threshold_uncertain: float = settings.DEFAULT_REPROJECTION_THRESHOLD_UNCERTAIN,
        reprojection_threshold_discard: float = settings.DEFAULT_REPROJECTION_THRESHOLD_DISCARD,
    ) -> Optional[Any]:
        """Get the most relevant image match.

        Args:
            cams: List of camera objects.
            pcd: Optional point cloud for occlusion filtering.
            use_orig_coords: Whether to use original coordinates.
            intercept_radius: Search radius for intercepts.
            reprojection_threshold_uncertain: Threshold for uncertain matches.
            reprojection_threshold_discard: Threshold for discarding matches.

        Returns:
            Top image match if available, None otherwise.
        """
        image_matches = self.get_image_matches(
            cams,
            1,
            pcd=pcd,
            use_orig_coords=use_orig_coords,
            intercept_radius=intercept_radius,
            reprojection_threshold_uncertain=reprojection_threshold_uncertain,
            reprojection_threshold_discard=reprojection_threshold_discard,
        )
        if image_matches:
            return image_matches[0]
        else:
            return None

    def select_views(
        self,
        cams: Any,
        occluder: Optional[Any] = None,
        pcd: Optional[Any] = None,
        main_type: Optional[str] = None,
        max_views: Optional[int] = settings.VIEWS_MAX_DEFAULT,
        per_other_type: int = settings.VIEWS_PER_OTHER_TYPE,
        enabled_cameras_only: bool = True,
        clear_of_edge: Optional[Any] = None,
        camera_group: Optional[str] = None,
        sort: str = "relevance",
    ) -> Tuple[List[Any], Optional[Any]]:
        """The views to crop for this annotation, and its training view.

        Views of the main camera type come first (unobstructed ones by
        relevance, then obstructed ones), up to ``max_views``; then at most
        ``per_other_type`` of each other camera type (for review, e.g. macro
        close-ups). The training view is the most relevant unobstructed view of
        the main type; None when every tested one is obstructed (the point needs
        a look). Without an occlusion test (no ``occluder`` / ``pcd``) it is the
        most relevant view of the main type.

        Args:
            cams: Cameras, with ``camera_type`` set
                (:func:`substrata.cameras.assign_camera_types`); without it
                every camera counts as one type.
            occluder: Stratified-subsample occlusion test (default method).
            pcd: Point cloud for the legacy reprojection test instead.
            main_type: The main camera type (:meth:`Annotations.main_camera_type`).
            max_views: Views of the main type to keep (None = all).
            per_other_type: Views kept of each other camera type.
            enabled_cameras_only: As for :meth:`get_image_matches`.
            clear_of_edge: A crop size ``(w, h)``: views of the main type whose
                crop would run past the photo edge are left out (also as the
                training view), e.g. for stored crops.
            camera_group: Only this camera group's cameras, its disabled ones
                included (as :meth:`get_image_matches`); e.g. ``"auv"`` for the
                AUV views of a diver plot's points.
            sort: ``"relevance"`` (default) or ``"distance"``: the order views
                are kept and tested in, as :meth:`get_image_matches` (with
                ``"distance"`` the training view is the nearest unobstructed one).

        With an ``occluder``, views are tested in relevance order only until
        enough unobstructed ones are found (``max_views`` of the main type,
        ``per_other_type`` of each other type); the others keep ``blockers``
        None (untested), and count as unobstructed after the tested ones.

        Returns:
            Tuple ``(views, training_view)``; also stored as
            ``self.training_view``.
        """
        ctype = lambda m: getattr(m.cam, "camera_type", None)  # noqa: E731
        is_main = lambda m: main_type is None or ctype(m) == main_type  # noqa: E731
        fits = lambda m: (  # noqa: E731
            clear_of_edge is None or m.is_clear_from_image_edge(clear_of_edge))
        order = (lambda m: m.relevance) if sort == "relevance" else (lambda m: m.distance)
        if occluder is not None and pcd is None:
            ms = self.get_image_matches(
                cams, enabled_cameras_only=enabled_cameras_only,
                camera_group=camera_group, sort=sort) or []
            clear: Dict[Any, int] = {}
            last: List[Any] = []

            def wants(m):  # still short of unobstructed views of m's kind?
                if last and last[0].potentially_obstructed is False:
                    g = last[0]
                    key = ("main" if fits(g) else "edge") if is_main(g) else ctype(g)
                    clear[key] = clear.get(key, 0) + 1
                last.clear()
                if is_main(m):
                    if not fits(m):  # (no crop: only a fallback training view, while none is found)
                        if clear.get("main", 0) or clear.get("edge", 0):
                            return False
                    elif max_views is not None and clear.get("main", 0) >= max_views:
                        return False
                elif main_type is None or clear.get(ctype(m), 0) >= per_other_type:
                    return False
                last.append(m)
                return True

            self._flag_occluded(ms, occluder, settings.OCCLUSION_BLOCKED_MIN,
                                settings.OCCLUSION_CHECK_VIEWS, wants, order=order)
            ms.sort(key=lambda x: (x.potentially_obstructed is True, order(x)))
        else:
            # get_image_matches orders them: unobstructed by relevance (or distance), then
            # obstructed; filtering by type keeps that order
            ms = self.get_image_matches(cams, pcd=pcd, occluder=occluder,
                                        enabled_cameras_only=enabled_cameras_only,
                                        camera_group=camera_group, sort=sort) or []
        main = [m for m in ms if is_main(m) and fits(m)]
        views = main[:max_views]
        # untested (no occluder / pcd): no flag, so the most relevant view. A view
        # whose crop would run past the photo edge is the training view only when
        # no other is unobstructed (it gets no stored crop)
        edge = [m for m in ms if is_main(m) and not fits(m)]
        ok = lambda m: getattr(m, "potentially_obstructed", None) is not True  # noqa: E731
        training = main[0] if main and ok(main[0]) else next((m for m in edge if ok(m)), None)
        if main_type is not None:
            kept: Dict[Any, int] = {}
            for m in ms:
                t = ctype(m)
                if t != main_type and kept.get(t, 0) < per_other_type:
                    kept[t] = kept.get(t, 0) + 1
                    views.append(m)
        self.training_view = training
        return views, training

    def _matches_for_crops(
        self, cams: Any, max_cams: Optional[int], pcd: Optional[Any],
        image_matches: Optional[List[Any]] = None,
    ) -> List[Any]:
        """``image_matches`` if given, else the views of :meth:`select_views`
        (all cameras alike)."""
        if image_matches is not None:
            return list(image_matches)
        return self.select_views(cams, pcd=pcd, max_views=max_cams)[0]

    def _resolve_crops_root(self, root: Optional[str]) -> Optional[str]:
        """``root`` or the parent's crops root (None if neither is known)."""
        if root is not None:
            return root
        return getattr(self.parent, "crops_root", None)

    def crops_dir(self, root: Optional[str] = None) -> Optional[str]:
        """Directory holding this annotation's crops: ``<crops root>/<id>``."""
        root = self._resolve_crops_root(root)
        return os.path.join(root, str(self.id)) if root is not None else None

    def stale_crops(self, cams: Any, root: Optional[str] = None, tol: float = 2.0) -> List[str]:
        """This annotation's stored crops that no longer show it.

        A crop named ``<photo stem>_<x>_<y>.jpg`` (:func:`cameras.view_crop_name`)
        is stale when the point, projected into that photo's camera now, is out
        of view or more than ``tol`` px from ``(x, y)`` (the point moved, or the
        plot was aligned anew). Crops of photos not among ``cams`` and older
        crops without the pixel in their name are left alone.

        Args:
            cams: Cameras.
            root: Crops directory (default: the parent's crops root).
            tol: Pixel tolerance.

        Returns:
            The stale crops' paths.
        """
        d = self.crops_dir(root)
        if d is None or not os.path.isdir(d):
            return []
        # Crops sit in <crops dir>/<photo folder>/ (or, without a folder, in the
        # crops dir itself): same-named photos of different folders do not mix
        by_photo = {}
        for cam in (cams.data.values() if hasattr(cams, "data") else cams):
            fp = getattr(cam, "filepath", None) or ""
            stem = os.path.splitext(re.split(r"[\\/]", fp)[-1])[0]
            by_photo.setdefault((cameras.photo_folder_name(fp), stem), cam)
        out = []
        for folder, _dirs, files in os.walk(d):
            rel = os.path.relpath(folder, d)
            sub = None if rel == os.curdir else rel
            for f in files:
                m = re.match(r"^(.*)_(-?\d+)_(-?\d+)\.jpg$", f)
                cam = by_photo.get((sub, m.group(1))) if m else None
                if cam is None:
                    continue
                x, y, *_ = cam.get_pixel_coords(self.orig_coords, use_orig_coords=True)
                if x is None or abs(x - int(m.group(2))) > tol or abs(y - int(m.group(3))) > tol:
                    out.append(os.path.join(folder, f))
        return out

    def save_crops(
        self,
        cams: Any,
        root: Optional[str] = None,
        crop_size: Union[int, Tuple[int, int]] = settings.CROP_SIZE_DEFAULT,
        max_cams: Optional[int] = settings.MAX_PHOTOS_TO_CROP_DEFAULT,
        pcd: Optional[Any] = None,
        image_matches: Optional[List[Any]] = None,
        overwrite: bool = False,
    ) -> Dict[str, int]:
        """Save a crop for each of this annotation's image matches.

        Runs sequentially; use :meth:`Annotations.save_crops` for many
        annotations.

        Args:
            cams: Cameras to match against.
            root: Crops directory; defaults to the parent's ``crops_root``.
            crop_size: Crop size ``(w, h)`` or int.
            max_cams: Maximum image matches to crop (None = all).
            pcd: Optional point cloud, used to drop occluded matches.
            image_matches: Matches already computed by the caller, to avoid
                recomputing them (they must be current, e.g. after a move).
            overwrite: Replace existing crops.

        Returns:
            Number of crops per status (``generated``, ``skipped``, ``rejected``,
            ``failed``).
        """
        root = self._resolve_crops_root(root)
        if root is None:
            raise ValueError("No crops directory: pass root= or set crops_root.")
        matches = self._matches_for_crops(cams, max_cams, pcd, image_matches)
        return cameras.count_crop_statuses(
            im.save_crop(root, crop_size, overwrite) for im in matches
        )

    def remove_crops(self, root: Optional[str] = None) -> None:
        """Delete this annotation's crops (e.g. after it moved)."""
        import shutil

        crops_dir = self.crops_dir(root)
        if crops_dir is not None and os.path.isdir(crops_dir):
            shutil.rmtree(crops_dir)

    def predict(
        self,
        cams: Any,
        classifier: Any,
        crop_size: Union[int, Tuple[int, int]] = settings.PREDICTION_CROP_SIZE_DEFAULT,
        max_cams: Optional[int] = settings.MAX_PHOTOS_TO_PREDICT_DEFAULT,
        pcd: Optional[Any] = None,
        image_matches: Optional[List[Any]] = None,
        root: Optional[str] = None,
        write_crops: bool = True,
        method: str = settings.PREDICTION_AGGREGATION,
        batch_size: int = 64,
        n_jobs: int = -1,
        model: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Predict this annotation's label from all of its image matches.

        Each match is classified (from the centre of its stored crop where that
        is large enough, otherwise from the source photo), and the per-crop
        predictions are combined with
        :func:`classification.aggregate_predictions`. Sets ``pred_label``,
        ``pred_conf`` and ``pred_n``; does not save the CSV.

        Args:
            cams: Cameras to match against.
            classifier: Loaded fastai learner or path to a ``.pkl``.
            crop_size: Classifier input crop size ``(w, h)`` or int.
            max_cams: Maximum image matches to use (None = all).
            pcd: Optional point cloud, used to drop occluded matches.
            image_matches: Matches already computed by the caller.
            root: Crops directory; defaults to the parent's ``crops_root``.
            write_crops: Also store each crop's own prediction in its EXIF.
            method: ``"weighted"`` or ``"first"``.
            batch_size: Inference batch size.
            n_jobs: Threads for loading crops (-1 = all cores).
            model: The classifier's fingerprint, stored as ``pred_model``
                (default: of ``classifier`` when it is a path).

        Returns:
            The consensus ``{"label", "confidence", "n"}``, or None.
        """
        from substrata import classification

        root = self._resolve_crops_root(root)
        matches = self._matches_for_crops(cams, max_cams, pcd, image_matches)
        results = classification.classify_image_matches_batch(
            matches, classifier, crop_size,
            batch_size=batch_size, n_jobs=n_jobs, crops_root=root,
        )
        if model is None and isinstance(classifier, str):
            model = classification.classifier_fingerprint(classifier)
        return self._apply_predictions(
            matches, results, root, write_crops, method, model)

    def _apply_predictions(
        self,
        image_matches: List[Any],
        results: List[Optional[Dict[str, Any]]],
        root: Optional[str],
        write_crops: bool,
        method: str,
        model: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Store the consensus on this annotation and per-crop results in EXIF,
        each with ``model`` (the classifier's fingerprint) as ``pred_model``."""
        from substrata import classification

        consensus = classification.aggregate_predictions(
            image_matches, results, method
        )
        self.pred_label = consensus["label"] if consensus else None
        self.pred_conf = consensus["confidence"] if consensus else None
        self.pred_n = consensus["n"] if consensus else None
        self.pred_model = model if consensus else None
        done = [r for r in results if r]
        self.pred_agree = (
            round(sum(r["label"] == consensus["label"] for r in done) / len(done), 2)
            if consensus and done else None)
        self.pred_top = format_pred_top(consensus.get("probs")) if consensus else None
        if write_crops and root is not None:
            for im, res in zip(image_matches, results):
                path = im.find_crop(root) if res else None
                if path:
                    cameras.update_crop_metadata(path, {
                        "pred_label": res["label"],
                        "pred_conf": float(res.get("confidence") or 0.0),
                        "pred_model": model or "",
                    })
        return consensus

    def measure(
        self, measurement_func: Callable, *args: Any, **kwargs: Any
    ) -> Tuple[Optional[str], Optional[Any]]:
        """Execute a measurement function for this annotation.

        Args:
            measurement_func: Measurement function.
            *args: Additional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple containing (annotation id, result).
        """
        # `generate_image` controls whether QC images are produced/retained.
        # Batch runs (measure_all) default it to False to stay fast and memory
        # -safe; single measurements keep the historical default of True.
        generate_image = kwargs.pop("generate_image", True)
        if measurement_func.__name__ == "calc_gap_fraction":
            gapF_raw, gapF_fill, gapF_image = measurement_func(self, *args, **kwargs)
            # The image is a cheap byproduct of the computation (needed for the
            # flood-fill), but only retain it when images are requested.
            if not generate_image:
                gapF_image = None
            self.measurements["gapF_raw"] = gapF_raw
            self.measurements["gapF_fill"] = gapF_fill
            self.measurements["gapF_image"] = gapF_image
            return self.id, [gapF_raw, gapF_fill, gapF_image]
        elif measurement_func.__name__ == "get_rgb_stats":
            r, g, b, lum = measurement_func(self.simple_pcd)
            self.measurements["median_red"] = r
            self.measurements["median_green"] = g
            self.measurements["median_blue"] = b
            self.measurements["luminance"] = lum
            return self.id, [r, g, b, lum]
        elif measurement_func.__name__ == "get_dev_rugosity":
            dev_rug = measurement_func(self.simple_pcd)
            self.measurements["dev_rug"] = dev_rug
            return self.id, [dev_rug]
        elif measurement_func.__name__ == "calc_roughness":
            ra, rq, roughness_image = measurement_func(
                self.simple_pcd, generate_image=generate_image
            )
            self.measurements["Ra"] = ra
            self.measurements["Rq"] = rq
            self.measurements["roughness_image"] = roughness_image
            return self.id, [ra, rq, roughness_image]
        elif measurement_func.__name__ == "get_vector_dispersion":
            vector_disp, vector_dispersion_image = measurement_func(
                self.simple_pcd, generate_image=generate_image
            )
            self.measurements["vector_disp"] = vector_disp
            self.measurements["vector_dispersion_image"] = vector_dispersion_image
            return self.id, [vector_disp, vector_dispersion_image]
        elif measurement_func.__name__ == "get_mask_surface_area":
            SA_in_cm2 = measurement_func(self, *args)
            self.measurements["SA_in_cm2"] = SA_in_cm2
            return self.id, [SA_in_cm2]
        elif measurement_func.__name__ == "get_plane_angles":
            ref = kwargs.get("reference_normal", self.reference_normal)
            out = measurement_func(self.simple_pcd, generate_image=generate_image,
                                   **({"reference_normal": ref} if ref is not None else {}))
            theta, psi, elevation, plane_coeffs, azimuth, elevation_image = out[:6]
            self.measurements["theta"] = theta
            self.measurements["psi"] = psi
            self.measurements["elevation"] = elevation
            self.measurements["plane_coeffs"] = plane_coeffs
            self.measurements["azimuth"] = azimuth
            self.measurements["elevation_image"] = elevation_image
            if len(out) > 6:   # relative to the reference normal: elevation_rel, azimuth_rel, slope
                self.measurements.update(out[6])
            return self.id, list(out)
        elif measurement_func.__name__ == "calc_tpi_and_tri":
            if "radius_inner" not in kwargs and getattr(self, "radius", None) is not None:
                kwargs = {**kwargs, "radius_inner": self.radius}
            if "center" not in kwargs:
                kwargs = {**kwargs, "center": self.coords}
            tpi_abs, std_annulus_z, tpi_plane, std_annulus_plane, tri_abs, tri_plane, tpi_image = (
                measurement_func(
                    self.simple_pcd, *args, generate_image=generate_image, **kwargs
                )
            )
            self.measurements["tpi_abs"] = tpi_abs
            self.measurements["std_annulus_z"] = std_annulus_z
            self.measurements["tpi_plane"] = tpi_plane
            self.measurements["std_annulus_plane"] = std_annulus_plane
            self.measurements["tri_abs"] = tri_abs
            self.measurements["tri_plane"] = tri_plane
            self.measurements["tpi_image"] = tpi_image
            return self.id, [
                tpi_abs,
                std_annulus_z,
                tpi_plane,
                std_annulus_plane,
                tri_abs,
                tri_plane,
                tpi_image,
            ]
        elif measurement_func.__name__ == "calc_benthic_fraction":
            # Unlike the simple_pcd-based measurements, this needs the full
            # project pcd + cams + classifier (passed via *args); only the focal
            # point (and optional inner radius) come from the annotation.
            has_radius = getattr(self, "radius", None) is not None
            if "radius_inner" not in kwargs and has_radius:
                kwargs = {**kwargs, "radius_inner": self.radius}
            if "center" not in kwargs:
                kwargs = {**kwargs, "center": self.coords}
            # Pass the annotation so its existing image_match (if any) is reused
            # for the colony inset instead of recomputing an intercept/match.
            if "focal_annotation" not in kwargs:
                kwargs = {**kwargs, "focal_annotation": self}
            result = measurement_func(*args, generate_image=generate_image, **kwargs)
            self.measurements["benthic_fraction"] = result["fraction"]
            self.measurements["benthic_target_class"] = result["target_class"]
            self.measurements["benthic_fraction_interacting"] = (
                result["fraction_interacting"]
            )
            self.measurements["benthic_fraction_image"] = result["image"]
            return self.id, [result]
        else:
            logger.error("Measurement not recognized!")
        return self.id, None

    def get_crosshair_points(
        self, plane_normal: np.ndarray, offset_m: float = 0.01
    ) -> "Annotations":
        """Compute four offset 3D points in a plane defined by the normal.

        Args:
            plane_normal: Normal vector for the plane.
            offset_m: Offset in meters.

        Returns:
            New annotation container with four offset points.
        """
        n = plane_normal / np.linalg.norm(plane_normal)
        if abs(n[0]) < 0.9:
            a = np.array([1, 0, 0], dtype=float)
        else:
            a = np.array([0, 1, 0], dtype=float)
        u = a - np.dot(a, n) * n
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        v = v / np.linalg.norm(v)
        return Annotations(
            coords=[
                self.coords + offset_m * u,
                self.coords - offset_m * u,
                self.coords + offset_m * v,
                self.coords - offset_m * v,
            ]
        )

    def set_image_mask_id(self, mask_id: int) -> None:
        """Set the image mask by ID.

        Args:
            mask_id: Index of the mask to use.
        """
        self.image_match.mask = self.image_match.masks[mask_id]


class InterceptAnnotation(Annotation):
    """Annotation for a ray-surface intercept point.

    Represents a point where a search ray meets (or is projected onto) the
    surface, extending :class:`Annotation` with the search radius used and
    with metadata describing how the intercept was resolved.

    Attributes:
        search_radius: Radius used when searching for the intercept.
        is_extrapolated: True if the intercept was extrapolated rather than
            found directly on the surface.
        estimated_intercept_coords: Estimated intercept coordinates when the
            point was extrapolated, otherwise None.
        simple_pcd: SimplePointCloud of the neighboring coordinates, set only
            when ``neighboring_coords`` is provided.
    """

    def __init__(
        self,
        coords: Union[List[float], np.ndarray],
        search_radius: float,
        is_extrapolated: bool = False,
        estimated_intercept_coords: Optional[np.ndarray] = None,
        parent: Optional["Annotations"] = None,
        id: Optional[str] = None,
        neighboring_coords: Optional[np.ndarray] = None,
    ) -> None:
        # Use intercept_point.coords as the main coordinates.
        super().__init__(coords, id=id, parent=parent)

        self.search_radius = search_radius
        self.is_extrapolated = is_extrapolated
        self.estimated_intercept_coords = estimated_intercept_coords
        if neighboring_coords is not None:
            self.simple_pcd = pointclouds.SimplePointCloud(neighboring_coords)


class Scalebars:
    """
    Container class that holds a collection of Scalebar objects
    """

    def __init__(
        self,
        scalebar_data: List[Tuple[str, str, float]],
        target_data: Optional[Dict] = None,
    ) -> None:
        self.data = [
            Scalebar(pred_scalebar[0], pred_scalebar[1], pred_scalebar[2])
            for pred_scalebar in scalebar_data
        ]
        # Initialize summary attributes
        self.scalebars = None
        self.scalefactor = None
        self.var = None
        self.sterr = None

        if target_data is not None:
            # If target_data is an Annotations instance, convert to dict of coords
            if hasattr(target_data, "data") and isinstance(target_data.data, dict):
                # Assume keys are labels, values are Annotation objects
                target_data_dict = {
                    (getattr(ann, "label", None) or key): [ann.coords]
                    for key, ann in target_data.data.items()
                }
                self.store_target_coords(target_data_dict)
            else:
                self.store_target_coords(target_data)

    def __str__(self) -> str:
        """
        Returns a summary of the scalebars and their calculated metrics.
        """
        lines = ["Scalebars("]

        # Basic information
        lines.append(f"  num_scalebars={len(self.data)},")

        # Show individual scalebar details
        for i, scalebar in enumerate(self.data):
            target1_set = scalebar.target1_coords is not None
            target2_set = scalebar.target2_coords is not None
            scalebar_summary = (
                f"  scalebar_{i+1}='{scalebar.target1_label}'"
                f"-'{scalebar.target2_label}' ({scalebar.length}m)"
            )
            if target1_set and target2_set:
                # Calculate scaled distance using raw_dist and overall scalefactor
                if hasattr(scalebar, "raw_dist") and self.scalefactor is not None:
                    scaled_distance = scalebar.raw_dist * self.scalefactor
                    residual = scaled_distance - scalebar.length
                    scalebar_summary += (
                        f" [dist={scaled_distance:.4f}, residual={residual:+.4f}]"
                    )
                else:
                    scalebar_summary += f" [coords_set]"
            elif target1_set or target2_set:
                scalebar_summary += f" [partial_coords]"
            else:
                scalebar_summary += f" [no_coords]"
            lines.append(scalebar_summary + ",")

        # Summary statistics (if calculated)
        if self.scalefactor is not None:
            lines.append(f"  calculated_scalefactor={self.scalefactor:.6f},")
        if self.var is not None:
            lines.append(f"  variance={self.var:.10f},")
        if self.sterr is not None:
            lines.append(f"  std_error={self.sterr:.10f},")
        if self.scalebars is not None:
            lines.append(f"  valid_scalebars={self.scalebars}")

        # Remove trailing comma from last line if present
        if len(lines) > 1 and lines[-1].endswith(","):
            lines[-1] = lines[-1][:-1]

        lines.append(")")
        return "\n".join(lines)

    def store_target_coords(self, target_data: Dict) -> None:
        """Assign target coordinates to matching scalebars and rescale.

        For each label in ``target_data``, the coordinates are stored on any
        scalebar whose ``target1_label`` or ``target2_label`` matches, then
        :meth:`calc_scale_factor` is called to refresh the summary statistics.

        Args:
            target_data: Mapping of target label to a sequence whose first
                element is the target's ``(x, y, z)`` coordinates.
        """
        for target_label, target_coords in target_data.items():
            for scalebar in self.data:
                if target_label == scalebar.target1_label:
                    scalebar.target1_coords = np.asarray(target_coords[0], dtype=float)
                elif target_label == scalebar.target2_label:
                    scalebar.target2_coords = np.asarray(target_coords[0], dtype=float)
        self.calc_scalefactor()

    def calc_scale_factor(self, max_var: float = 0.005) -> Optional[float]:
        """Compute the mean scale factor across all resolved scalebars.

        Averages the per-scalebar scale factors and stores the count, variance
        and standard error on the instance. A warning is printed when the
        variance exceeds ``max_var``.

        Args:
            max_var: Variance threshold above which a warning is printed.

        Returns:
            Optional[float]: The mean scale factor, or None if no scalebar has
            both target coordinates set.
        """
        scalefactors = []
        for scalebar in self.data:
            scalefactor = scalebar.calc_scale_factor()
            if scalefactor:
                scalefactors.append(scalefactor)

        # Calculate the mean/var/sterr
        if len(scalefactors) > 0:
            self.scalebars = len(scalefactors)
            self.scalefactor = sum(scalefactors) / self.scalebars
            self.var = (
                sum((x - self.scalefactor) ** 2 for x in scalefactors) / self.scalebars
            )
            self.sterr = np.sqrt(self.var) / np.sqrt(self.scalebars)
            # logger.info(
            #     f"Scale factor: {self.scalefactor}, Sterr: {self.sterr}, Var: {self.var}, {self.scalebars} scalebars"
            # )
            if self.var > max_var:
                print(f"WARNING: Scale factor variance is too high: {self.var}")
            return self.scalefactor
        else:
            return None

    calc_scalefactor = calc_scale_factor  # deprecated alias (renamed 2026-11-25)

    def _generate_scalebar_figs(self, pcd: Any, **kwargs: Any) -> List[Any]:
        """Figures of each scale bar's targets.

        See :func:`substrata.visualizations.scalebar_figures`.
        """
        from substrata import visualizations  # lazy: figures only

        return visualizations.scalebar_figures(self, pcd, **kwargs)

    def show(
        self, pcd: Any, transform: Optional[np.ndarray] = None,
        radius_m: Optional[float] = None,
    ) -> List[Any]:
        """Print the scale-bar summary and show the target figures.

        See :func:`substrata.visualizations.show_scalebars`.

        Args:
            pcd: The cloud the targets are in (``PointCloud`` or ``StratifiedPly``).
            transform: 4x4 from the cloud's frame to the world frame, for views
                looking down the world's z (default: down the cloud's z).
            radius_m: Metres shown around each target (default
                ``settings.SCALEBAR_VIEW_RADIUS_M``).

        Returns:
            List of matplotlib figure objects.
        """
        from substrata import visualizations  # lazy: figures only

        return visualizations.show_scalebars(self, pcd, transform, radius_m)

    def save_pdf(
        self, pcd: Any, filepath: Optional[str] = None,
        transform: Optional[np.ndarray] = None, radius_m: Optional[float] = None,
    ) -> None:
        """Save the scalebar summary and figures as a PDF (does not display figures).

        See :func:`substrata.visualizations.save_scalebars_pdf`, and :meth:`show`
        for ``transform`` and ``radius_m``.
        """
        from substrata import visualizations  # lazy: figures only

        visualizations.save_scalebars_pdf(self, pcd, filepath, transform, radius_m)


class Scalebar(object):
    """Scalebar class for storing scale bar information."""

    def __init__(self, target1_label: str, target2_label: str, length: float) -> None:
        self.target1_label = target1_label
        self.target2_label = target2_label
        self.length = length
        self.target1_coords = None
        self.target2_coords = None

    def calc_scale_factor(self) -> Optional[float]:
        """Compute this scalebar's scale factor from its two target coords.

        Measures the raw Euclidean distance between the two targets (stored on
        ``raw_dist``) and divides the known ``length`` by it (stored on
        ``scalefactor``).

        Returns:
            Optional[float]: The scale factor, or None if either target's
            coordinates are unset.
        """
        if self.target1_coords is not None and self.target2_coords is not None:
            x1 = float(self.target1_coords[0])
            y1 = float(self.target1_coords[1])
            z1 = float(self.target1_coords[2])
            x2 = float(self.target2_coords[0])
            y2 = float(self.target2_coords[1])
            z2 = float(self.target2_coords[2])
            self.raw_dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
            self.scalefactor = self.length / self.raw_dist
            # logger.info(
            #     f"Scalebar: {self.target1_label} - {self.target2_label}: {dist} m"
            #     f" ({self.length} m)"
            #     f"scalefactor: {self.scalefactor}"
            # )
            return self.scalefactor
        else:
            return None

    calc_scalefactor = calc_scale_factor  # deprecated alias (renamed 2026-11-25)


# --- Matching random points to manual annotations ----------------------------
# Helpers for :meth:`Annotations.match_annotations`. The candidate search and the
# decision rule are pure numpy so they can be unit-tested without SAM2.


def _find_match_candidates(
    query_xyz: np.ndarray,
    target_xyz: np.ndarray,
    max_dist: float,
    max_candidates: int,
    chunk_size: int = 1024,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Find the nearest targets within ``max_dist`` of each query point.

    Args:
        query_xyz: ``(N, 3)`` query coordinates.
        target_xyz: ``(M, 3)`` target coordinates.
        max_dist: Maximum distance of a candidate.
        max_candidates: Maximum number of candidates per query.
        chunk_size: Queries per distance-matrix chunk (bounds memory).

    Returns:
        ``(indices, distances)``: per query, arrays of target indices and
        distances sorted by increasing distance (empty if none within range).
    """
    query_xyz = np.atleast_2d(np.asarray(query_xyz, dtype=float))
    target_xyz = np.atleast_2d(np.asarray(target_xyz, dtype=float))
    indices, distances = [], []
    for start in range(0, len(query_xyz), chunk_size):
        chunk = query_xyz[start : start + chunk_size]
        dist = np.linalg.norm(chunk[:, None, :] - target_xyz[None, :, :], axis=2)
        order = np.argsort(dist, axis=1, kind="stable")[:, :max_candidates]
        for row, idx in zip(dist, order):
            keep = idx[row[idx] <= max_dist]
            indices.append(keep)
            distances.append(row[keep])
    return indices, distances


def _mask_vote(result: Optional[tuple], rank: int) -> Optional[bool]:
    """In-mask result for one mask rank (None = not tested / no such mask)."""
    if result is None or len(result) <= rank:
        return None
    return bool(result[rank])


def _decide_match(
    dists: Any,
    fwd: List[Optional[tuple]],
    rev: List[Optional[tuple]],
    fallback_dist: float,
) -> Tuple[Optional[int], str]:
    """Choose a candidate from mask-containment votes (see ``match_annotations``).

    Args:
        dists: Candidate distances, sorted ascending.
        fwd: Per candidate: random point inside the candidate's masks, as a
            tuple of booleans per mask rank (top, 2nd), or None if not tested
            (no view / out of view).
        rev: Per candidate: candidate inside the random point's masks (same
            format).
        fallback_dist: Nearest-candidate distance accepted when no mask agrees.

    Returns:
        ``(index, confidence)``; ``(None, "")`` when unmatched.
    """
    if len(dists) == 0:
        return None, ""
    strong, mixed, one_way = [], [], []
    for i, (f, r) in enumerate(zip(fwd, rev)):
        f0, f1 = _mask_vote(f, 0), _mask_vote(f, 1)
        r0, r1 = _mask_vote(r, 0), _mask_vote(r, 1)
        if f0 and r0:
            strong.append(i)
        # A 2nd mask (e.g. the whole colony when the top mask is one plate)
        # only counts together with a top-mask agreement in the other
        # direction: 2nd masks on both sides often span several colonies.
        if (f0 and r1) or (f1 and r0):
            mixed.append(i)
        # rev-only counts only when fwd could not be tested: if the candidate's
        # own mask excludes the random point, the candidate is typically hidden
        # behind the colony in the random point's view.
        if f0 or (r0 and f0 is None):
            one_way.append(i)
    for tier, conf in ((strong, "high"), (mixed, "medium"), (one_way, "medium")):
        if len(tier) == 1:
            return tier[0], conf
        if len(tier) > 1:
            return tier[0], "low"
    if dists[0] <= fallback_dist:
        return 0, "low"
    return None, ""


def _resolve_reference_views(
    anns: List["Annotation"], cams: Any
) -> List[Optional[Dict[str, Any]]]:
    """Reference image (camera + pixel) of each annotation.

    Uses the image the annotation was made on (``cam_filepath``, ``cam_x``,
    ``cam_y``) when that camera exists, otherwise the most relevant camera the
    point projects into.

    Returns:
        Per annotation a dict with ``cam``, ``x``, ``y`` (or None if not in view).
    """
    from substrata import segmentation

    views: List[Optional[Dict[str, Any]]] = [None] * len(anns)
    missing = []
    for k, ann in enumerate(anns):
        cam = None
        if ann.cam_filepath and ann.cam_x is not None and ann.cam_y is not None:
            cam = cams.get_camera_by_filepath(ann.cam_filepath)
            if cam is None:
                cam = cams.get_camera_by_filename(os.path.basename(ann.cam_filepath))
        if cam is not None and getattr(cam, "sensor", None) is not None:
            views[k] = {"cam": cam, "x": float(ann.cam_x), "y": float(ann.cam_y)}
        else:
            missing.append(k)
    if missing:
        best_cam, best_x, best_y, _, cam_list = segmentation.match_points_to_cameras(
            np.array([anns[k].orig_coords for k in missing], dtype=float),
            cams,
            occlusion=False,
            verbose=False,
        )
        for k, ci, x, y in zip(missing, best_cam, best_x, best_y):
            if ci >= 0:
                views[k] = {"cam": cam_list[ci], "x": float(x), "y": float(y)}
    return views


def _best_camera_for_points(
    cam_list: List[Any],
    orig_pts: np.ndarray,
    min_visible: Optional[int] = None,
    prefix: bool = False,
) -> Optional[Tuple[Any, np.ndarray, np.ndarray, np.ndarray]]:
    """Most relevant camera seeing the first point and as many others as possible.

    Args:
        cam_list: Cameras to consider.
        orig_pts: ``(N, 3)`` points in the original frame; the first one must
            be visible.
        min_visible: Minimum number of visible points (including the first).
        prefix: Count only the leading run of visible points after the first
            (e.g. candidates sorted by distance: all 5, else the nearest 4, ...).

    Returns:
        ``(cam, x, y, visible)`` (arrays over all points) or None.
    """
    best, best_key = None, None
    for cam in cam_list:
        x, y, depth, rel, in_view = cam.project_points(orig_pts, use_orig_coords=True)
        visible = np.asarray(in_view) & (np.asarray(depth) > 0)
        if not visible[0]:
            continue
        if prefix:
            n = 1 + int(np.argmin(np.append(visible[1:], False)))
        else:
            n = int(visible.sum())
        if min_visible is not None and n < min_visible:
            continue
        key = (-n, float(np.max(np.asarray(rel)[visible][:n])))
        if best_key is None or key < best_key:
            best, best_key = (cam, x, y, visible), key
    return best


def _select_masks(masks: List[Any], max_fraction: float, n: int = 2) -> List[Any]:
    """Top ``n`` SAM2 masks by score, skipping masks covering too much image."""
    valid = [m for m in masks if m.area_in_px / float(m.vals.size) <= max_fraction]
    return valid[:n]


def _describe_masks(
    masks: List[Any], cam: Any, prompt_orig: Any, world_scale: float
) -> Dict[str, Any]:
    """Contours (full-res pixels), scores and approximate areas of SAM2 masks.

    The area is the mask's pixel count times the pixel footprint at the prompt
    point's depth (``depth / fx``, converted to world metres with
    ``world_scale``), i.e. the area projected onto the image plane.
    """
    import cv2

    _, _, depth, _, _ = cam.project_points(
        np.asarray(prompt_orig, dtype=float), use_orig_coords=True
    )
    px_m = abs(float(depth)) * world_scale / float(cam.sensor.fx)
    contours, areas = [], []
    for mask in masks:
        found, _ = cv2.findContours(
            mask.vals.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours.append(
            [cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) * mask.scale for c in found]
        )
        areas.append(mask.area_in_px * (mask.scale * px_m) ** 2 * 1e4)
    return {
        "contours": contours,
        "area_cm2": areas,
        "mask_scores": [float(m.score) for m in masks],
    }


def _points_in_masks(
    cam: Any, orig_coords: List[Any], masks: List[Any], tolerance_px: float
) -> List[Optional[tuple]]:
    """Whether 3-D points (original frame) project inside each mask of ``cam``.

    Returns per point None when out of view (or behind the camera), otherwise
    a tuple with one boolean per mask (empty when there are no masks).
    """
    if not len(orig_coords):
        return []
    x, y, depth, _, in_view = cam.project_points(
        np.array(orig_coords, dtype=float).reshape(-1, 3), use_orig_coords=True
    )
    result: List[Optional[tuple]] = []
    for xi, yi, di, vi in zip(x, y, depth, in_view):
        if not vi or di <= 0:
            result.append(None)
            continue
        inside = []
        for mask in masks:
            h, w = mask.vals.shape
            tol = max(1, int(round(tolerance_px / mask.scale)))
            mx, my = int(xi / mask.scale), int(yi / mask.scale)
            window = mask.vals[
                max(0, my - tol) : min(h, my + tol + 1),
                max(0, mx - tol) : min(w, mx + tol + 1),
            ]
            inside.append(bool(window.any()))
        result.append(tuple(inside))
    return result


@_renamed_kwargs(output_filepath="output_path")
def save_annotation_matches_csv(
    src_filepath: str, records: List[Dict[str, Any]], output_path: str
) -> None:
    """Copy an annotation CSV, appending the match columns.

    Appended columns: ``manual_id`` (id in the manual set, which is named by
    the output's sidecar ``matched_to``) and ``manual_id_conf``. All original
    columns and rows are kept verbatim; rows are matched to records by their
    ``id`` column. When re-running on a matched file, the match columns are
    overwritten only for ``considered`` records; other rows (skipped, outside
    the label prefix, or without a record) keep their values, so the output can
    again be used as input.

    Columns of older matched CSVs are migrated: the copies ``manual_label`` and
    ``manual_label_conf`` are dropped (look them up with
    :func:`join_manual_annotations`) and ``match_conf`` becomes
    ``manual_id_conf``.

    Args:
        src_filepath: The (random point) annotation CSV that was matched.
        records: Output of :meth:`Annotations.match_annotations`.
        output_path: Where to write the matched CSV.
    """
    new_cols = list(settings.MATCH_CSV_COLUMNS)
    by_id = {
        str(rec["id"]): rec for rec in records if rec.get("considered", True)
    }
    try:
        rows, newline, _low = read_csv_rows(src_filepath)
    except ValueError:
        raise ValueError(f"Empty annotation file: {src_filepath}") from None
    header = [c.strip().strip('"') for c in rows[0]]
    if "id" not in header:
        raise ValueError(f"No 'id' column in {src_filepath}")
    id_col = header.index("id")
    # Legacy match_conf is read as manual_id_conf; legacy copies are dropped
    names = [
        "manual_id_conf" if c == "match_conf" and "manual_id_conf" not in header
        else c
        for c in header
    ]
    keep = [i for i, c in enumerate(names) if c not in settings.MATCH_LEGACY_COLUMNS]
    out_header = [rows[0][i] if names[i] == header[i] else names[i] for i in keep]
    out_names = [names[i] for i in keep]
    out_header += [c for c in new_cols if c not in out_names]
    out_names += [c for c in new_cols if c not in out_names]
    cols = [out_names.index(c) for c in new_cols]
    out_rows = [out_header]
    for row in rows[1:]:
        if not row:
            continue
        rec = by_id.get(row[id_col].strip())
        row = list(row) + [""] * (len(rows[0]) - len(row))
        row = [row[i] for i in keep] + [""] * (len(out_names) - len(keep))
        if rec is not None:
            for col, i in zip(new_cols, cols):
                row[i] = rec.get(col, "")
        out_rows.append(row)
    with _path_lock(output_path):
        write_csv_rows(output_path, out_rows, newline)


def get_matched_annotation_ids(filepath: str) -> Set[str]:
    """Ids of rows in a matched annotation CSV that already have a match.

    A row counts as matched when its ``manual_id`` or ``manual_id_conf`` (or
    the legacy ``match_conf``) is non-empty, whatever the value (e.g.
    ``"manual"`` for a match added by hand, or a marker for a point reviewed
    as having no match).

    Args:
        filepath: Annotation CSV, typically written by
            :func:`save_annotation_matches_csv`.

    Returns:
        Set of ids (stripped strings); empty if the file has no match columns.
    """
    rows = _read_csv_table(filepath)
    if not rows:
        return set()
    header = [c.strip().strip('"') for c in rows[0]]
    if "id" not in header:
        return set()
    id_col = header.index("id")
    cols = [
        header.index(c)
        for c in ("manual_id", "manual_id_conf", "match_conf")
        if c in header
    ]
    return {
        row[id_col].strip()
        for row in rows[1:]
        if len(row) > id_col
        and any(i < len(row) and row[i].strip() for i in cols)
    }


def join_manual_annotations(
    matched_filepath: str, manual_filepath: Optional[str] = None
) -> List[Dict[str, str]]:
    """Look up the current manual annotation of each matched random point.

    The matched CSV stores only the link (``manual_id``, ``manual_id_conf``);
    labels are read from the manual set at call time, so corrections there
    are always reflected.

    Args:
        matched_filepath: Matched (random point) annotation CSV.
        manual_filepath: The manual annotation CSV; default: the matched CSV's
            sidecar ``matched_to``.

    Returns:
        One dict per row, in file order: ``id``, ``manual_id``,
        ``manual_id_conf``, ``manual_label``, ``manual_label_conf`` and
        ``status``: ``"ok"``, ``"no match"`` (empty ``manual_id``) or
        ``"missing"`` (the id is not in the manual set, e.g. deleted; ids are
        never reused, so it cannot point at another annotation instead).
    """
    if manual_filepath is None:
        manual_filepath = sidecars.read_annotation_sidecar(matched_filepath).get(
            "matched_to"
        )
    if not manual_filepath:
        raise ValueError(
            f"{matched_filepath}: no manual annotations file given and no "
            "'matched_to' in its sidecar"
        )
    manual: Dict[str, Tuple[str, str]] = {}
    m_rows, _, m_head = read_csv_rows(manual_filepath)
    if "id" not in m_head:
        raise ValueError(f"No 'id' column in {manual_filepath}")
    mi = m_head.index("id")
    li = m_head.index("label") if "label" in m_head else None
    ci = m_head.index("label_conf") if "label_conf" in m_head else None

    def _cell(row, i):
        return row[i].strip() if i is not None and i < len(row) else ""

    for row in m_rows[1:]:
        if len(row) > mi:
            manual[row[mi].strip()] = (_cell(row, li), _cell(row, ci))

    rows, _, head = read_csv_rows(matched_filepath)
    if "id" not in head:
        raise ValueError(f"No 'id' column in {matched_filepath}")
    idx = {c: head.index(c) if c in head else None for c in head}
    conf_i = idx.get("manual_id_conf", idx.get("match_conf"))
    out = []
    for row in rows[1:]:
        if not row:
            continue
        mid = _cell(row, idx.get("manual_id"))
        label, conf = manual.get(mid, ("", ""))
        status = "no match" if not mid else ("ok" if mid in manual else "missing")
        out.append(
            dict(
                id=_cell(row, idx["id"]),
                manual_id=mid,
                manual_id_conf=_cell(row, conf_i),
                manual_label=label,
                manual_label_conf=conf,
                status=status,
            )
        )
    return out


@_renamed_kwargs(output_filepath="output_path")
def save_joined_manual_annotations(
    matched_filepath: str,
    output_path: str,
    manual_filepath: Optional[str] = None,
) -> Dict[str, int]:
    """Write the matched CSV with the current manual labels joined in.

    A self-contained snapshot for analysis or sharing: the matched CSV's
    columns plus ``manual_label``, ``manual_label_conf`` and ``manual_status``
    from :func:`join_manual_annotations`. Regenerate it after editing either
    set; it is not read back by ``match-annotations``.

    Args:
        matched_filepath: Matched (random point) annotation CSV.
        output_path: Where to write the joined CSV.
        manual_filepath: See :func:`join_manual_annotations`.

    Returns:
        Row counts per ``status``.
    """
    joined = {
        j["id"]: j for j in join_manual_annotations(matched_filepath, manual_filepath)
    }
    rows, newline, head = read_csv_rows(matched_filepath)
    id_col = head.index("id")
    extra = ["manual_label", "manual_label_conf", "manual_status"]
    keep = [i for i, c in enumerate(head) if c not in extra]
    counts: Dict[str, int] = {}
    out_rows = [[rows[0][i] for i in keep] + extra]
    for row in rows[1:]:
        if not row:
            continue
        row = list(row) + [""] * (len(head) - len(row))
        j = joined.get(row[id_col].strip(), {})
        status = j.get("status", "")
        counts[status] = counts.get(status, 0) + 1
        out_rows.append(
            [row[i] for i in keep]
            + [j.get("manual_label", ""), j.get("manual_label_conf", ""), status]
        )
    with _path_lock(output_path):
        write_csv_rows(output_path, out_rows, newline)
    return counts


# ---------------------------------------------------------------------------
# Reading and writing annotation CSVs. Every parser reads through
# _read_csv_table (csv module: quoted cells, commas inside cells; a UTF-8 BOM is
# dropped) and every rewrite goes through write_csv_rows (atomic, the file's
# mode, BOM and line ending kept). In-place edits (one row at a time, e.g. from
# a viewer) hold the file's lock (fileio.path_lock) from read to write.
# ---------------------------------------------------------------------------

def _other_cols_dict(ann: Any) -> Dict[str, Any]:
    """An annotation's ``other_cols`` as ``{header: cell}`` (empty for older
    objects that kept them as a bare list, whose headers are unknown)."""
    other = getattr(ann, "other_cols", None)
    return other if isinstance(other, dict) else {}


_UTF8_BOM = b"\xef\xbb\xbf"
_ID_POSTFIX_RE = re.compile(
    "(" + "|".join(re.escape(p) for p in settings.ANN_ID_POST_FIXES) + ")$"
)


def _strip_id_postfix(ann_id: str) -> str:
    """An id without a trailing ``settings.ANN_ID_POST_FIXES`` postfix
    (``sb1_left`` -> ``sb1``; ``a_left_b`` stays as it is)."""
    return _ID_POSTFIX_RE.sub("", ann_id)


def _read_csv_text(path: str) -> str:
    """A CSV file's text (UTF-8, BOM dropped; line endings kept)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return fh.read()


def _read_csv_table(path: str) -> List[List[str]]:
    """A CSV file as rows of cells (header first, if any)."""
    return list(csv.reader(io.StringIO(_read_csv_text(path), newline="")))


def read_csv_rows(path: str) -> Tuple[List[List[str]], str, List[str]]:
    """Read a CSV as rows of strings.

    Args:
        path: CSV file path.

    Returns:
        The rows (header first), the file's line ending and the lower-cased,
        stripped header names.
    """
    text = _read_csv_text(path)
    rows = list(csv.reader(io.StringIO(text, newline="")))
    eol = "\r\n" if "\r\n" in text[:4096] else "\n"
    if not rows:
        raise ValueError(f"Empty CSV file: {path}")
    return rows, eol, [h.strip().lower() for h in rows[0]]


_read_csv_rows = read_csv_rows  # deprecated alias (renamed 2026-11-25)


def _has_bom(path: str) -> bool:
    """Whether an existing file starts with a UTF-8 byte-order mark."""
    try:
        with open(path, "rb") as fh:
            return fh.read(3) == _UTF8_BOM
    except OSError:
        return False


def write_csv_rows(path: str, rows: List[List[Any]], eol: str = "\r\n") -> None:
    """Write rows to ``path`` atomically (:func:`substrata.fileio.atomic_write`).

    A byte-order mark of the file being replaced is kept (e.g. one saved by
    Excel), so is its permission mode.
    """
    encoding = "utf-8-sig" if _has_bom(path) else "utf-8"
    with _atomic_write(path, "w", newline="", encoding=encoding) as fh:
        csv.writer(fh, lineterminator=eol).writerows(rows)


_write_csv_rows = write_csv_rows  # deprecated alias (renamed 2026-11-25)


def annotation_csv_columns(path: str) -> List[str]:
    """Return the lower-cased column names of an annotation CSV.

    Args:
        path: CSV file path.
    """
    return read_csv_rows(path)[2]


def update_annotation_csv_row(path: str, ann_id: str, values: Dict[str, Any]) -> None:
    """Set columns of one annotation's row, leaving the rest of the file as is.

    Columns are matched by lower-case name; missing ones are added (blank for
    the other rows). None writes an empty cell. Line endings are kept.

    Args:
        path: Annotation CSV (with an ``id`` column).
        ann_id: The row to change.
        values: Column name -> new value.

    Raises:
        KeyError: If no row has this id.
    """
    update_annotation_csv_rows(path, {ann_id: values})


def update_annotation_csv_rows(path: str, updates: Dict[str, Dict[str, Any]]) -> None:
    """Set columns of several annotations' rows in one read and one write (as
    update_annotation_csv_row, e.g. a class given to 200 selected points).

    Args:
        path: Annotation CSV (with an ``id`` column).
        updates: Annotation id -> {column name -> new value}.

    Raises:
        KeyError: If an id has no row (nothing is written then).
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        head = rows[0]
        for c in dict.fromkeys(c for values in updates.values() for c in values):  # (new columns in the order given)
            if c.lower() not in low:
                head.append(c)
                low.append(c.lower())
                for r in rows[1:]:
                    if r:
                        r.extend([""] * (len(head) - len(r)))
        idc = low.index("id")
        hit = set()
        for r in rows[1:]:
            values = updates.get(r[idc].strip()) if len(r) > idc else None
            if values is not None:
                r.extend([""] * (len(head) - len(r)))
                for c, v in values.items():
                    r[low.index(c.lower())] = "" if v is None else str(v)
                hit.add(r[idc].strip())
        missing = [i for i in updates if i not in hit]
        if missing:
            raise KeyError(missing[0] if len(missing) == 1 else missing)
        write_csv_rows(path, rows, eol)


def main_camera_type(
    anns: List["Annotation"], cams: Any,
    sample: int = settings.MAIN_CAMERA_TYPE_SAMPLE,
) -> Optional[str]:
    """The camera type that sees most of these points best.

    For an even sample of the annotations (or any points, e.g.
    ``Annotation(orig_xyz)`` from a plot's cloud), the camera type of each one's
    most relevant view (no occlusion test); the most frequent wins. Sets
    ``camera_type`` on the cameras first if needed
    (:func:`substrata.cameras.assign_camera_types`).

    Args:
        anns: The annotations / points.
        cams: Cameras.
        sample: Points sampled.

    Returns:
        The type name, or None if no point is in view.
    """
    cam_list = list(cams.data.values()) if hasattr(cams, "data") else list(cams)
    if cam_list and not hasattr(cam_list[0], "camera_type"):
        cameras.assign_camera_types(cam_list)
    if not anns:
        return None
    types = {getattr(c, "camera_type", None) for c in cam_list} - {None}
    if len(types) == 1:  # (one camera type: nothing to vote on; matching every point to every camera is slow,
        return types.pop()  # e.g. an AUV's 63k photos, ~80 s)
    step = max(1, len(anns) // max(1, sample))
    votes: Counter = Counter()
    for ann in anns[::step][:sample]:
        ms = ann.get_image_matches(cam_list)
        if ms:
            votes[getattr(ms[0].cam, "camera_type", None)] += 1
    votes.pop(None, None)
    return votes.most_common(1)[0][0] if votes else None


def _add_columns(rows: List[List[str]], low: List[str], columns: Iterable[str]) -> bool:
    """Add the missing ``columns`` to CSV rows (header first, ``low`` its
    lower-case names, updated): blank cells, but ``True`` in every row for
    ``settings.TRAIN_INCLUDE_COLUMN`` (a missing column means all included).
    Returns whether any was added."""
    added = False
    for c in columns:
        if c in low:
            continue
        rows[0].append(c)
        low.append(c)
        for r in rows[1:]:
            if r:
                r.extend([""] * (len(rows[0]) - len(r)))
                if c == settings.TRAIN_INCLUDE_COLUMN:
                    r[-1] = "True"
        added = True
    return added


def set_included_in_training(path: str, ids: Iterable[str], value: bool) -> int:
    """Set ``settings.TRAIN_INCLUDE_COLUMN`` of these annotations' rows.

    A CSV without the column gets it, ``True`` for every row; the file is
    rewritten once (cells and line ending kept).

    Args:
        path: Annotation CSV (with an ``id`` column).
        ids: Annotation ids.
        value: Include (True) or leave out (False).

    Returns:
        The number of rows set.

    Raises:
        KeyError: If an id has no row.
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        _add_columns(rows, low, (settings.TRAIN_INCLUDE_COLUMN,))
        idc, ic = low.index("id"), low.index(settings.TRAIN_INCLUDE_COLUMN)
        want, n = set(ids), 0
        seen = set()
        for r in rows[1:]:
            if r and len(r) > idc and r[idc].strip() in want:
                r.extend([""] * (len(rows[0]) - len(r)))
                r[ic] = "True" if value else "False"
                seen.add(r[idc].strip())
                n += 1
        missing = want - seen
        if missing:
            raise KeyError(sorted(missing)[0])
        write_csv_rows(path, rows, eol)
        return n


def training_views(anns: Iterable["Annotation"]) -> Tuple[Dict[str, Tuple[str, float, float]], List[str]]:
    """The training views :meth:`Annotation.select_views` chose for these
    annotations, for :func:`set_training_views`, and the ids of those without
    one (every tested view of the main type obstructed: they need a look).
    Annotations not run through ``select_views`` are left out of both."""
    views, review = {}, []
    for a in anns:
        if not hasattr(a, "training_view"):
            continue
        tv = a.training_view
        if tv is None:
            review.append(a.id)
        else:
            views[a.id] = (tv.cam.filepath, tv.x, tv.y)
    return views, review


PREDICTION_COLUMNS = ("pred_label", "pred_conf", "pred_n", "pred_model", "pred_agree", "pred_top")
PRED_TOP_N = 5  # classes kept in pred_top


def format_pred_top(probs: Optional[Dict[str, float]], n: int = PRED_TOP_N) -> Optional[str]:
    """The ``n`` most likely classes of a consensus, ``"CST:0.620;CSE:0.200"``
    (``pred_top``): what a class not among them has is at most the last one's
    probability. Lets a label be checked against the prediction later (how likely
    the classifier finds the point's own label) without storing every class."""
    if not probs:
        return None
    top = sorted(probs.items(), key=lambda t: -t[1])[:n]
    return ";".join(f"{c}:{float(v):.3f}" for c, v in top)


def parse_pred_top(text: Optional[str]) -> Dict[str, float]:
    """``pred_top`` back to ``{class: probability}`` (empty if none)."""
    out: Dict[str, float] = {}
    for part in (text or "").split(";"):
        c, _, v = part.rpartition(":")
        if c:
            try:
                out[c] = float(v)
            except ValueError:
                pass
    return out


def set_predictions(
    path: str, preds: Dict[str, Optional[Tuple[Any, ...]]],
) -> int:
    """Write consensus predictions into an annotation CSV, leaving every other
    cell (and column) as it is.

    Sets ``pred_label`` / ``pred_conf`` / ``pred_n`` / ``pred_model`` /
    ``pred_agree`` / ``pred_top`` of the given ids (None: emptied, e.g. a point
    without any view); the columns are added when missing. The file is rewritten once
    (line ending kept).

    Args:
        path: Annotation CSV (with an ``id`` column).
        preds: Annotation id -> (label, confidence, crops used, classifier
            fingerprint[, share of the crops agreeing[, pred_top]]) or None.

    Returns:
        The number of rows written.
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        _add_columns(rows, low, PREDICTION_COLUMNS)
        idc = low.index("id")
        ci = [low.index(c) for c in PREDICTION_COLUMNS]
        n = 0
        for r in rows[1:]:
            if not r or len(r) <= idc or r[idc].strip() not in preds:
                continue
            r.extend([""] * (len(rows[0]) - len(r)))
            p = preds[r[idc].strip()]
            agree = p[4] if p is not None and len(p) > 4 else None
            top = p[5] if p is not None and len(p) > 5 else None
            vals = [""] * len(PREDICTION_COLUMNS) if p is None else [
                p[0], f"{float(p[1]):.4f}", str(int(p[2])), p[3] or "",
                "" if agree is None else f"{float(agree):.2f}", top or ""]
            for i, v in zip(ci, vals):
                r[i] = v
            n += 1
        write_csv_rows(path, rows, eol)
        return n


def set_training_views(
    path: str, views: Dict[str, Tuple[str, float, float]], overwrite: bool = False,
) -> int:
    """Write annotations' training views (image match) into their CSV rows.

    Sets ``cam_filepath`` / ``cam_x`` / ``cam_y`` of the given ids, only where
    ``cam_filepath`` is empty unless ``overwrite`` (an existing view, e.g. the
    photo a manual annotation was made on, is kept), and marks those rows
    included in training. A CSV without ``settings.TRAIN_INCLUDE_COLUMN`` gets it,
    True for every row. The file is rewritten once (cells and line ending kept)
    and only if something changed.

    Args:
        path: Annotation CSV (with an ``id`` column).
        views: Annotation id -> (camera filepath, x, y).
        overwrite: Replace views that are already set.

    Returns:
        The number of rows whose view was written.
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        head = rows[0]
        inc = settings.TRAIN_INCLUDE_COLUMN
        changed = _add_columns(rows, low, ("cam_filepath", "cam_x", "cam_y", inc))
        ci = {c: low.index(c) for c in ("id", "cam_filepath", "cam_x", "cam_y", inc)}
        n = 0
        for r in rows[1:]:
            if not r or len(r) <= ci["id"]:
                continue
            v = views.get(r[ci["id"]].strip())
            if v is None:
                continue
            r.extend([""] * (len(head) - len(r)))
            if r[ci["cam_filepath"]].strip() and not overwrite:
                continue
            fp, x, y = v
            r[ci["cam_filepath"]] = str(fp)
            r[ci["cam_x"]] = f"{float(x):.2f}"
            r[ci["cam_y"]] = f"{float(y):.2f}"
            r[ci[inc]] = "True"
            n += 1
        if n or changed:
            write_csv_rows(path, rows, eol)
        return n


def append_annotation_csv_row(path: str, values: Dict[str, Any]) -> None:
    """Add a row to an annotation CSV.

    Args:
        path: Annotation CSV.
        values: Column name (lower case) -> value; columns the file does not
            have are left out, columns not given are left blank.
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        given = {str(k).strip().lower(): v for k, v in values.items()}
        rows.append(["" if given.get(c) is None else str(given[c]) for c in low])
        write_csv_rows(path, rows, eol)


def delete_annotation_csv_row(path: str, ann_id: str) -> None:
    """Remove an annotation's row(s) from a CSV.

    Args:
        path: Annotation CSV (with an ``id`` column).
        ann_id: The row to remove.

    Raises:
        KeyError: If no row has this id.
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        idc = low.index("id")
        keep = [rows[0]] + [
            r for r in rows[1:] if not (len(r) > idc and r[idc].strip() == ann_id)
        ]
        if len(keep) == len(rows):
            raise KeyError(ann_id)
        write_csv_rows(path, keep, eol)


def replace_annotation_csv_values(
    path: str, column: str, mapping: Dict[str, str]
) -> int:
    """Replace the cells of one column whose value is a key of `mapping`.

    Only those cells change; other cells, the column order and the line ending
    are kept (e.g. for ``path-repair`` of ``cam_filepath``).

    Args:
        path: Annotation CSV.
        column: Column name (case-insensitive).
        mapping: Old cell value to new cell value.

    Returns:
        The number of cells changed (the file is only rewritten if > 0).
    """
    with _path_lock(path):
        rows, eol, low = read_csv_rows(path)
        if column.lower() not in low:
            return 0
        i = low.index(column.lower())
        n = 0
        for r in rows[1:]:
            if len(r) > i and r[i] in mapping and mapping[r[i]] != r[i]:
                r[i] = mapping[r[i]]
                n += 1
        if n:
            write_csv_rows(path, rows, eol)
        return n


def backup_annotation_csv(path: str) -> str:
    """Copy an annotation CSV to ``<folder>/backup/<name>_<YYYYmmdd_HHMMSS>.bak``
    (``..._2.bak`` etc. for further backups within the same second).

    Args:
        path: Annotation CSV.

    Returns:
        The backup's path.
    """
    from datetime import datetime

    d = os.path.join(os.path.dirname(os.path.abspath(path)), "backup")
    os.makedirs(d, exist_ok=True)
    stem = f"{os.path.basename(path)}_{datetime.now():%Y%m%d_%H%M%S}"
    with open(path, "rb") as src:
        data = src.read()
    n = 1
    while True:  # (a second backup within the same second gets _2, _3, ...: none is overwritten)
        out = os.path.join(d, f"{stem}.bak" if n == 1 else f"{stem}_{n}.bak")
        try:
            with open(out, "xb") as dst:
                dst.write(data)
            return out
        except FileExistsError:
            n += 1


def depth_in_m(
    orig_coords: Union[List[float], np.ndarray],
    up_vector: Union[List[float], np.ndarray, Any],
    depth_offset: float,
) -> Union[float, np.ndarray]:
    """Depth in metres from the project's depth regression (orig frame).

    depth ≈ depth_offset + up_vector · orig_coords

    Args:
        orig_coords: One point (3,) or several (N, 3) in orig coordinates.
        up_vector: The regression's up vector (array or ``geom.Vector``).
        depth_offset: The regression's offset.

    Returns:
        A float for one point, else an (N,) array.
    """
    up = np.asarray(getattr(up_vector, "xyz", up_vector), dtype=float).ravel()[:3]
    d = float(depth_offset) + np.asarray(orig_coords, dtype=float) @ up
    return float(d) if np.ndim(d) == 0 else d
