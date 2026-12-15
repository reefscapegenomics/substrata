# Standard Library
import os
import re as _re

# Third-Party Libraries
import yaml
import numpy as np

# Local Modules
from substrata import geom, settings, annotations, sidecars
from substrata.fileio import atomic_write_text as _atomic_write_text
from substrata.frames import metres_per_unit as _metres_per_unit
from substrata.frames import uniform_scale as _uniform_scale
from substrata.logging import logger
import substrata.annotations as annotations


class ProjectInitializer:
    """
    Factory class that spawns a PointCloud, Cameras, and Annotations instance.

    """

    def __init__(self, yaml=None, path=None, local=False, max_points=None):
        # Check that either yaml (path or filepath) or project_path is provided
        if yaml is None and path is None:
            raise ValueError("Either yaml or path must be provided.")
        elif yaml is not None and path is not None:
            raise ValueError("Either yaml or path must be provided, not both.")

        # Runtime-only option (not stored in YAML): cap on points loaded from PLY
        self.max_points = max_points

        # Initialize all attributes to None
        self.path = None
        self.yaml_path = None
        self.id = None
        self.ply_filepath = None
        self.ply_dec_path = None
        self.ply_full_path = None
        self.cams_xml_filepath = None
        self.cams_meta_json_filepath = None
        self.markers_filepath = None
        self.annotations_filepath = None
        self.annotations_last_highest_id = None
        self.photos_path = None
        self.cropped_path = None
        self.crop_size = None
        self.thumbnail_path = None
        self.classes_filepath = None
        # Whether classes_filepath came from a classes.csv convention rather
        # than a YAML/sidecar key (see default_classes_path); not saved
        self.classes_from_convention = False
        self.classifier_filepath = None
        # Sidecar YAML of the annotations CSV (see apply_annotation_sidecar)
        self.annotation_sidecar = {}
        self.world_transform = np.eye(4)
        # Optional link to a larger parent plot (orig -> parent orig, see
        # init_with_yaml); world_transform stays the local, canonical frame
        self.parent_id = None
        self.parent_transform = None
        # Optional link to a baseline timepoint (orig -> baseline orig) whose
        # frame this plot inherits; world_transform is then a cached
        # baseline.world_transform @ baseline_transform (see init_with_yaml)
        self.baseline_id = None
        self.baseline_transform = None
        self.scale_factor = None
        self.up_vector = None
        self.depth_offset = None
        self.depth_per_unit = None
        self.color_correction = None
        # FireFish depth sensor offset used for the orientation (record only)
        self.firefish_depth_sensor_offset = None
        # Water level (tide) applied to FireFish depths (record only)
        self.firefish_water_level = None
        # Camera groups of the plot's main survey photos (e.g. [photos_PGRAM01,
        # photos_PGRAM02]; Camera.group names or fnmatch patterns), used by
        # `substrata colonies`; None: decided per command
        self.main_camera_groups = None

        self.pcd = None
        self.cams = None
        self.markers = None
        self.annotations = None
        self.scalebars = None
        self.depth_markers = None

        # If YAML file or path to YAML file is provided, use it to initialize the project
        if yaml is not None:
            # YAML file is provided directly
            print(f"Loading project from YAML file: {yaml}")
            self.init_with_yaml(yaml)
        # If path is provided - assess whether a YAML file exists in the same directory
        # otherwise use default naming conventions
        elif path is not None:
            current_folder_name = os.path.basename(os.path.abspath(path))
            yaml_path = os.path.join(path, f"{current_folder_name}.yaml")
            if os.path.isfile(yaml_path):
                print(f"Loading project from YAML file: {yaml_path}")
                self.init_with_yaml(yaml_path)
            else:
                print(
                    f"Loading project using default naming conventions from path: {path}"
                )
                self.init_with_path(path)

        # Reset paths to local if requested
        if local:
            print(f"Resetting paths to local folder!")
            self.reset_paths_to_local()

        # Per-annotation-set settings from the annotations CSV's sidecar
        self.apply_annotation_sidecar()

    def __str__(self) -> str:
        """
        Returns a summary of all attributes set on the ProjectInitializer instance.

        Returns:
            str: A formatted string summary of non-None attributes.
        """
        attrs = []
        for attr, value in self.__dict__.items():
            if value is not None:
                val_str = f"{value}"
                attrs.append(f"  {attr}={val_str},")
        if attrs:
            attrs[-1] = attrs[-1].rstrip(",")
        lines = ["ProjectInitializer("] + attrs + [")"]
        return "\n".join(lines)

    def init_with_yaml(self, filepath):
        """
        Establish configuration by reading the YAML file

        Example YAML file:
        path: "/Users/pbongaerts/examples/ton_tof/ton_tof_60m/ton_tof_60m_20241008/"
        id: "ton_tof_60m_20241008"
        ply: "ton_tof_60m_20241008_dec50M.ply"
        cams_xml: "ton_tof_60m_20241008.cams.xml"
        cams_meta_json: "ton_tof_60m_20241008.meta.json"
        annotations: "ton_tof_60m_20241008.annos/ton_tof_60m_20241008_DA_PH_ann.csv"
        annotations_last_highest_id: 620
        photos_path: "ton_tof_60m_20241008.photos/"
        cropped_path: "cropped/"
        thumbnails_path: "thumbnails/"
        classes: "classes.csv"
        scale_factor: 1.0
        world_transform:
        - [-3.75205861e-04, -2.11005752e-01, 3.98466962e-02, 1.62435295e+01]
        - [1.75381757e-01, -2.32932058e-02, -1.21696317e-01, 4.42951957e+00]
        - [1.23904908e-01, 3.23315100e-02, 1.72376260e-01, 0.00000000e+00]
        - [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
        firefish_depth_sensor_offset: [0.0, 0.0, -0.152]  # optional, record only
        firefish_water_level: -0.32  # optional, record only
        parent_id: "ton_tof_auv"  # optional, larger plot this one sits in
        parent_transform:  # optional, 4x4: this plot's ORIG -> parent's ORIG
        - [...]
        baseline_id: "ton_tof_60m_20221012"  # optional, timepoint whose frame is used
        baseline_transform:  # optional, 4x4: this plot's ORIG -> baseline's ORIG
        - [...]
        main_camera_groups: [photos_PGRAM01, photos_PGRAM02]  # optional

        ``parent_transform`` links the raw (orig) frames of the two models,
        including any scale difference, so points move between them exactly
        (e.g. to reproject annotations into the parent's cameras). It does not
        depend on either ``world_transform``; this plot's own
        ``world_transform`` (local scale and orientation) stays the frame used
        for measurements. See :meth:`to_parent_world_transform`.

        ``baseline_transform`` links this plot to an earlier timepoint of the
        same plot whose (partly arbitrary) orientation and scale it inherits.
        The link is authoritative: ``world_transform`` is then a cache of
        ``baseline.world_transform @ baseline_transform``, kept so the YAML
        stands alone. When the baseline is re-oriented the cache goes stale
        (see :meth:`world_transform_is_stale`; ``substrata baseline --update``
        refreshes it).

        ``main_camera_groups`` names the camera groups (``Camera.group``, or fnmatch
        patterns) of the plot's main survey photos, e.g. both bodies of a stereo
        rig; commands that work on those photos only (``substrata colonies``) use
        them when given no ``--camera-groups``.

        ``path`` is the folder relative file names are taken from. Without it,
        or when it does not exist (the project was moved), the YAML's own
        folder is used; a relative ``path`` is taken from the YAML's folder.

        ``annotations`` names the project's default annotation set. Settings of
        an annotation set (``classes``, ``cropped_path``, ``crop_size``,
        ``classifier``, ``annotations_last_highest_id``) preferably live in that
        CSV's sidecar (``<annotations csv>.yaml``, see :mod:`substrata.sidecars`),
        which overrides these legacy project keys.
        """
        with open(filepath, "r") as f:
            yaml_config = yaml.safe_load(f) or {}
        self.yaml_path = filepath
        self.path = _project_folder(yaml_config.get("path"), filepath)
        self.id = yaml_config.get("id")

        # Support both new "ply" key and legacy "pcd" key for backwards compatibility
        ply_file = yaml_config.get("ply") or yaml_config.get("pcd")

        # Filepaths
        self.ply_filepath = self.__add_path_if_needed(ply_file)
        self.__set_derived_ply_paths()
        self.cams_meta_json_filepath = self.__add_path_if_needed(
            yaml_config.get("cams_meta_json")
        )
        self.cams_xml_filepath = self.__add_path_if_needed(yaml_config.get("cams_xml"))
        self.markers_filepath = self.__add_path_if_needed(yaml_config.get("markers"))
        self.annotations_filepath = self.__add_path_if_needed(
            yaml_config.get("annotations")
        )
        self.classes_filepath = self.__add_path_if_needed(yaml_config.get("classes"))
        self.classifier_filepath = self.__add_path_if_needed(
            yaml_config.get("classifier")
        )
        self.photos_path = self.__add_path_if_needed(yaml_config.get("photos_path"))
        self.cropped_path = self.__add_path_if_needed(yaml_config.get("cropped_path"))
        crop_size = yaml_config.get("crop_size")
        self.crop_size = int(crop_size) if crop_size is not None else None
        self.thumbnail_path = self.__add_path_if_needed(
            yaml_config.get("thumbnails_path")
        )

        # Annotations last highest ID
        self.annotations_last_highest_id = yaml_config.get(
            "annotations_last_highest_id"
        )

        # Optional orientation-related fields

        def _parse_optional_float(value) -> float | None:
            """Parse an optional value to float or return None."""
            return float(value) if value is not None else None

        # Scale factor, orientation-related fields and world transform
        self.scale_factor = _parse_optional_float(yaml_config.get("scale_factor"))

        up_vector = yaml_config.get("up_vector")
        if up_vector is not None:
            self.up_vector = geom.Vector(up_vector)

        self.depth_offset = _parse_optional_float(yaml_config.get("depth_offset"))
        self.depth_per_unit = _parse_optional_float(yaml_config.get("depth_per_unit"))

        world_transform = yaml_config.get("world_transform")
        if world_transform is not None:
            self.world_transform = np.array(world_transform, dtype=float)

        # Links to other plots (orig -> their orig, see the docstring)
        self.parent_id = yaml_config.get("parent_id")
        self.parent_transform = _parse_link_transform(
            yaml_config.get("parent_transform"), "parent_transform"
        )
        self.baseline_id = yaml_config.get("baseline_id")
        self.baseline_transform = _parse_link_transform(
            yaml_config.get("baseline_transform"), "baseline_transform"
        )

        self.firefish_water_level = _parse_optional_float(
            yaml_config.get("firefish_water_level")
        )
        groups = yaml_config.get("main_camera_groups")
        if groups is not None:
            groups = [groups] if isinstance(groups, str) else groups
            self.main_camera_groups = [str(g) for g in groups]
        ff_offset = yaml_config.get("firefish_depth_sensor_offset")
        if ff_offset is not None:
            self.firefish_depth_sensor_offset = [float(v) for v in ff_offset]

        cc = yaml_config.get("color_correction")
        if cc is not None:
            from substrata.color_calibration import validate_correction

            self.color_correction = validate_correction(cc)

    @property
    def pcd_filepath(self) -> str:
        """Backwards compatibility property for ply_filepath."""
        return self.ply_filepath

    @pcd_filepath.setter
    def pcd_filepath(self, value: str) -> None:
        """Backwards compatibility setter for ply_filepath."""
        self.ply_filepath = value

    @property
    def ply_stratified(self) -> bool:
        """Whether the full-resolution PLY is stratified.

        True when :attr:`ply_full_path` has a matching ``<id>.strat.npz`` next to
        it (see ``substrata.stratified``; build it with ``substrata stratify``).
        """
        from substrata.stratified import is_stratified

        return is_stratified(self.ply_full_path)

    def overview_pointcloud(
        self,
        max_points: int | None = None,
        ply_path: str | None = None,
        world: bool = True,
        color_correction: bool = True,
    ):
        """A uniform subsample of the whole plot, e.g. for its orthoprojection.

        Read from the stratified full-resolution PLY when there is one: a prefix
        of at most ``max_points`` (default ``settings.OVERVIEW_POINTS``), which is
        one contiguous read. Otherwise the project's PLY (``ply_filepath``) is
        loaded, stream-decimated to ``max_points`` when given. Cameras, markers
        and annotations are not loaded.

        Args:
            max_points: Point budget.
            ply_path: A PLY in place of the project's (stratified or not).
            world: Move the cloud into the world frame (``world_transform``).
            color_correction: Apply the YAML ``color_correction`` (unless the
                PLY's colours already carry it).

        Returns:
            A ``SimplePointCloud`` (stratified PLY) or ``PointCloud``, with
            ``filepath`` set to the PLY read.

        Raises:
            ValueError: If there is no PLY.
        """
        from substrata import pointclouds
        from substrata.stratified import StratifiedPly, is_stratified

        if ply_path is None:
            ply_path = self.ply_full_path if self.ply_stratified else self.ply_filepath
        if not ply_path:
            raise ValueError(f"{self.id}: no point cloud (PLY) found")
        transform = np.asarray(self.world_transform, dtype=float) if world else None
        if is_stratified(ply_path):
            budget = settings.OVERVIEW_POINTS if max_points is None else max_points
            pcd = StratifiedPly(ply_path).sample_pointcloud(budget, transform=transform)
        else:
            pcd = pointclouds.PointCloud(ply_path, max_points=max_points)
            if transform is not None:
                pcd.apply_transform(transform)
        if (color_correction and self.color_correction is not None
                and not pointclouds.ply_is_color_corrected(ply_path)):
            if isinstance(pcd, pointclouds.PointCloud):
                pcd.apply_color_correction(self.color_correction)
            else:
                from substrata.color_calibration import apply_correction

                c = pcd.colors
                for s in range(0, len(c), 5_000_000):  # (no full-size temporaries)
                    c[s:s + 5_000_000] = apply_correction(
                        c[s:s + 5_000_000] * 255.0, self.color_correction) / 255.0
        return pcd

    @property
    def thumbnails_root(self) -> str | None:
        """Thumbnails directory: ``thumbnails_path`` or ``<path>/<id>.thumbnails``.

        Thumbnails belong to the model (unlike crops, which belong to an
        annotations file), so the default sits in the model folder.
        """
        if self.thumbnail_path:
            return self.thumbnail_path
        if self.path is None or self.id is None:
            return None
        return os.path.join(self.path, f"{self.id}{settings.THUMBNAILS_DIR_SUFFIX}")

    @property
    def annos_root(self) -> str | None:
        """Annotation sets directory: ``<path>/<id>.annos`` (may not exist yet).

        Holds the project's point CSVs with their sidecars (``<csv>.yaml``),
        crops (``<csv stem>.cropped/``) and edit backups (``backup/``).
        """
        if self.path is None or self.id is None:
            return None
        return os.path.join(self.path, f"{self.id}{settings.ANNOS_DIR_SUFFIX}")

    def annotation_csvs(self) -> list[str]:
        """The point CSVs (annotation sets) in :attr:`annos_root`, sorted."""
        from substrata.pathrepair import find_annotation_csvs

        if self.path is None:
            return []
        return find_annotation_csvs(self.path, self.id)

    @property
    def world_transform_is_identity(self) -> bool:
        """Check if the world_transform is the identity matrix."""
        return np.allclose(self.world_transform, np.eye(4))

    def to_parent_world_transform(self, parent: "ProjectInitializer") -> np.ndarray:
        """Transform from this plot's world frame to the parent's world frame.

        ``parent.world_transform @ parent_transform @ inv(world_transform)``,
        e.g. to overlay this plot in the parent's (oriented) view. Its uniform
        scale (see :meth:`parent_scale_ratio`) is 1 when both plots agree on
        scale.

        Args:
            parent: The parent project (see :meth:`find_parent_project`).

        Returns:
            The 4x4 transform.
        """
        if self.parent_transform is None:
            raise ValueError(f"{self.id}: no parent_transform set")
        return (
            np.asarray(parent.world_transform, dtype=float)
            @ np.asarray(self.parent_transform, dtype=float)
            @ np.linalg.inv(np.asarray(self.world_transform, dtype=float))
        )

    def parent_scale_ratio(self, parent: "ProjectInitializer") -> float:
        """Scale of parent metres per local metre (QC of both scale factors)."""
        return _uniform_scale(self.to_parent_world_transform(parent))

    def world_transform_from_baseline(
        self, baseline: "ProjectInitializer"
    ) -> np.ndarray:
        """This plot's world_transform in the baseline timepoint's frame.

        ``baseline.world_transform @ baseline_transform``: what
        ``world_transform`` should be after the baseline was (re)oriented.

        Args:
            baseline: The baseline project (see :meth:`find_baseline_project`).

        Returns:
            The 4x4 transform.
        """
        if self.baseline_transform is None:
            raise ValueError(f"{self.id}: no baseline_transform set")
        return np.asarray(baseline.world_transform, dtype=float) @ np.asarray(
            self.baseline_transform, dtype=float
        )

    def baseline_world_transform_used(self) -> np.ndarray:
        """The baseline world_transform that the cached world_transform used.

        ``world_transform @ inv(baseline_transform)``; equal to the baseline's
        current ``world_transform`` unless the baseline was re-oriented since.
        """
        if self.baseline_transform is None:
            raise ValueError(f"{self.id}: no baseline_transform set")
        return np.asarray(self.world_transform, dtype=float) @ np.linalg.inv(
            np.asarray(self.baseline_transform, dtype=float)
        )

    def world_transform_is_stale(
        self, baseline: "ProjectInitializer", atol: float = 1e-9
    ) -> bool:
        """Whether world_transform no longer follows the baseline's frame."""
        return not np.allclose(
            self.world_transform, self.world_transform_from_baseline(baseline),
            atol=atol,
        )

    def baseline_world_keys(self, baseline: "ProjectInitializer") -> dict:
        """The YAML keys derived from the baseline's frame, for this plot.

        ``world_transform`` (see :meth:`world_transform_from_baseline`) plus
        the baseline's ``scale_factor`` and depth model (``up_vector``,
        ``depth_offset``, ``depth_per_unit``, all in orig units) carried over
        through ``baseline_transform``. Keys the baseline lacks are omitted.

        Args:
            baseline: The baseline project.

        Returns:
            Mapping of YAML key to value, e.g. for :func:`set_project_yaml_keys`.
        """
        T = np.asarray(self.baseline_transform, dtype=float)
        s = _uniform_scale(T)
        keys = {"world_transform": self.world_transform_from_baseline(baseline)}
        if baseline.scale_factor is not None:
            keys["scale_factor"] = float(baseline.scale_factor) * s
        if baseline.up_vector is not None:
            # depth = up . orig_b + offset, with orig_b = T @ orig
            up_b = np.asarray(getattr(baseline.up_vector, "xyz", baseline.up_vector))
            keys["up_vector"] = [float(v) for v in up_b @ T[:3, :3]]
            if baseline.depth_offset is not None:
                keys["depth_offset"] = float(up_b @ T[:3, 3] + baseline.depth_offset)
        if baseline.depth_per_unit is not None:
            keys["depth_per_unit"] = float(baseline.depth_per_unit) * s
        return keys

    def find_project(self, project_id: str, search_dirs=None) -> str | None:
        """Locate the directory of another project (e.g. a parent or baseline).

        Looks for a ``<project_id>`` folder in each of ``search_dirs`` and then
        in each ancestor of this project's path, both directly and one level
        down (e.g. ``<site>/<project_id>``).

        Args:
            project_id: Id (folder name) of the project to find.
            search_dirs: Optional extra directories to search first.

        Returns:
            The project directory, or None if not found.
        """
        if not project_id:
            return None
        dirs = [os.path.abspath(d) for d in (search_dirs or [])]
        if self.path:
            d = os.path.abspath(self.path)
            while True:
                parent_dir = os.path.dirname(d)
                if parent_dir == d:
                    break
                d = parent_dir
                dirs.append(d)
        for d in dirs:
            if os.path.basename(d) == project_id:
                return d
            hit = os.path.join(d, project_id)
            if os.path.isdir(hit):
                return hit
            try:
                subdirs = sorted(os.scandir(d), key=lambda e: e.name)
            except OSError:
                continue
            for entry in subdirs:
                hit = os.path.join(entry.path, project_id)
                if entry.is_dir() and os.path.isdir(hit):
                    return hit
        return None

    def find_parent_project(self, search_dirs=None) -> str | None:
        """Locate the directory of the project named ``parent_id``.

        See :meth:`find_project`.
        """
        return self.find_project(self.parent_id, search_dirs)

    def find_baseline_project(self, search_dirs=None) -> str | None:
        """Locate the directory of the project named ``baseline_id``.

        See :meth:`find_project`.
        """
        return self.find_project(self.baseline_id, search_dirs)

    def effective_parent_link(
        self, search_dirs=None
    ) -> tuple[str | None, np.ndarray | None]:
        """The larger plot this one sits in, and this plot's orig -> its orig.

        The plot's own ``parent_id``/``parent_transform`` when set. A later
        timepoint without them sits where its baseline sits:
        ``baseline parent_transform @ baseline_transform``, following baseline
        chains (tp3 -> tp2 -> tp1) up to the first timepoint with a parent.

        Args:
            search_dirs: Extra directories to look for baselines in (see
                :meth:`find_project`).

        Returns:
            ``(parent_id, transform)``. The transform is None when that
            parent_id has no parent_transform; both are None when there is no
            parent link (a baseline not found, or a cycle of baseline links).
        """
        init, T, seen = self, np.eye(4), set()
        while not init.parent_id:
            if not init.baseline_id or init.baseline_transform is None:
                return None, None
            if init.id in seen:
                return None, None
            seen.add(init.id)
            path = init.find_baseline_project(search_dirs)
            if not path:
                return None, None
            # this plot's orig -> the baseline's orig
            T = np.asarray(init.baseline_transform, dtype=float) @ T
            init = ProjectInitializer(path=path)
        if init.parent_transform is None:
            return init.parent_id, None
        return init.parent_id, np.asarray(init.parent_transform, dtype=float) @ T

    # The project YAML keys that hold file paths (relative ones are taken from ``path``)
    _YAML_PATH_KEYS = (
        "ply", "cams_xml", "cams_meta_json", "markers", "annotations", "classifier",
        "photos_path", "cropped_path", "thumbnails_path", "classes",
    )

    def save_config_to_yaml(self, filepath: str | None = None) -> None:
        """Save the current configuration to a YAML file.

        The file is patched, not rebuilt: only keys whose value changed are
        rewritten (:func:`set_project_yaml_keys`); comments, key order, keys
        the initializer does not model and paths written relative to ``path``
        are kept, and keys the initializer has no value for are left as they
        are. Saving to another file starts from this project's YAML (if any).
        Paths inside ``path`` are written relative to it. Settings an
        annotation set's sidecar gives (classifier, cropped_path, crop_size,
        classes) stay in the sidecar and are removed from the project YAML; a
        ``last_highest_id`` of the sidecar is not copied into
        ``annotations_last_highest_id``. Written atomically.

        Args:
            filepath (str, optional): Path where the YAML file should be saved
                (default: the YAML the project was loaded from).
        """
        config = {}
        # Annotation-set keys set by the sidecar stay in the sidecar
        sidecar_keys = set(self.annotation_sidecar or {})
        if self.path is not None:
            config["path"] = self.path
        if self.id is not None:
            config["id"] = self.id
        if self.ply_filepath is not None:
            config["ply"] = self.ply_filepath
        if self.cams_xml_filepath is not None:
            config["cams_xml"] = self.cams_xml_filepath
        if self.cams_meta_json_filepath is not None:
            config["cams_meta_json"] = self.cams_meta_json_filepath
        if self.markers_filepath is not None:
            config["markers"] = self.markers_filepath
        if self.annotations_filepath is not None:
            config["annotations"] = self.annotations_filepath
        if (
            self.annotations_last_highest_id is not None
            and "last_highest_id" not in sidecar_keys
        ):
            config["annotations_last_highest_id"] = int(
                self.annotations_last_highest_id
            )
        if self.classifier_filepath is not None and "classifier" not in sidecar_keys:
            config["classifier"] = self.classifier_filepath
        if self.photos_path is not None:
            config["photos_path"] = self.photos_path
        if self.cropped_path is not None and "cropped_path" not in sidecar_keys:
            config["cropped_path"] = self.cropped_path
        if self.crop_size is not None and "crop_size" not in sidecar_keys:
            config["crop_size"] = int(self.crop_size)
        if self.thumbnail_path is not None:
            config["thumbnails_path"] = self.thumbnail_path
        if (
            self.classes_filepath is not None
            and "classes" not in sidecar_keys
            and not self.classes_from_convention
        ):
            config["classes"] = self.classes_filepath
        if self.scale_factor is not None:
            config["scale_factor"] = float(self.scale_factor)
        if self.world_transform is not None:
            # Save as bracketed nested arrays ([[..., ...], [..., ...], ...]) in YAML
            config["world_transform"] = _as_flow_sequence(self.world_transform)
        if self.parent_id is not None:
            config["parent_id"] = self.parent_id
        if self.parent_transform is not None:
            config["parent_transform"] = _as_flow_sequence(self.parent_transform)
        if self.baseline_id is not None:
            config["baseline_id"] = self.baseline_id
        if self.baseline_transform is not None:
            config["baseline_transform"] = _as_flow_sequence(self.baseline_transform)
        # Optional orientation-related fields
        if self.up_vector is not None:
            up_val = getattr(self.up_vector, "xyz", self.up_vector)
            if hasattr(up_val, "tolist"):
                up_list = up_val.tolist()
            else:
                up_list = list(up_val)
            # Save vector in bracketed flow style: [x, y, z]
            config["up_vector"] = _as_flow_sequence([float(v) for v in up_list])
        if self.depth_offset is not None:
            config["depth_offset"] = float(self.depth_offset)
        if self.depth_per_unit is not None:
            config["depth_per_unit"] = float(self.depth_per_unit)
        if self.firefish_water_level is not None:
            config["firefish_water_level"] = float(self.firefish_water_level)
        if self.firefish_depth_sensor_offset is not None:
            config["firefish_depth_sensor_offset"] = _as_flow_sequence(
                [float(v) for v in self.firefish_depth_sensor_offset]
            )
        if self.main_camera_groups is not None:
            config["main_camera_groups"] = _as_flow_sequence(
                [str(g) for g in self.main_camera_groups]
            )
        if self.color_correction is not None:
            config["color_correction"] = {
                "model": str(self.color_correction.get("model") or "srgb_affine"),
                "matrix": _as_flow_sequence(self.color_correction["matrix"]),
                "offset": _as_flow_sequence(self.color_correction["offset"]),
            }


        if filepath is None:
            filepath = self.yaml_path
        source = filepath if os.path.isfile(filepath) else self.yaml_path
        text = ""
        if source and os.path.isfile(source):
            with open(source) as f:
                text = f.read()
        old = (yaml.safe_load(text) if text.strip() else None) or {}
        base = self.path  # (relative file names are read from here: init_with_yaml)

        def resolve(value):
            if not isinstance(value, str) or not base or os.path.isabs(value):
                return value
            return os.path.normpath(os.path.join(str(base), value))

        changed = {}
        for key, value in config.items():
            if key == "path":
                # (kept as it is, or left out, when it gives this folder anyway: a YAML without path:
                # stays movable)
                if base and os.path.normpath(_project_folder(old.get("path"), filepath, warn=False)) == \
                        os.path.normpath(str(base)):
                    continue
            elif key in self._YAML_PATH_KEYS:
                if key in old and resolve(old[key]) == os.path.normpath(str(value)):
                    continue  # (the same file, maybe written relative: kept as it is)
                value = _relative_to(value, base)
            elif key in old and _same_yaml_value(old[key], value):
                continue
            elif key == "color_correction" and isinstance(old.get(key), dict) and all(
                _same_yaml_value({"model": "srgb_affine", **old[key]}.get(k), v) for k, v in value.items()
            ):  # (a missing model is the default srgb_affine)
                continue  # (the same fit: its fit_* quality keys, from `colors`, are kept)
            changed[key] = value
        # Annotation-set settings the sidecar gives move out of the project YAML (the
        # sidecar's value is the one used; annotations_last_highest_id is left as it is)
        for key in ("classes", "cropped_path", "crop_size", "classifier"):
            if key in sidecar_keys and key in old:
                changed[key] = None
        _atomic_write_text(filepath, _set_yaml_keys_text(text, changed), newline="")

    def apply_annotation_sidecar(self) -> None:
        """Take annotation-set settings from the annotations CSV's sidecar YAML.

        The sidecar (``<annotations csv>.yaml``, see :mod:`substrata.sidecars`)
        sets ``classes``, ``cropped_path``, ``crop_size`` and ``classifier`` per
        annotation set, overriding the (legacy) project YAML keys and the folder
        conventions. ``last_highest_id`` only ever raises
        ``annotations_last_highest_id``, so deleted ids are never reused. When
        neither names a classes file, :meth:`default_classes_path` is used.
        Called on construction; call again after changing
        ``annotations_filepath``.
        """
        self.__read_annotation_sidecar()
        if self.classes_filepath is None or self.classes_from_convention:
            self.classes_filepath = self.default_classes_path()
            self.classes_from_convention = self.classes_filepath is not None

    def use_annotations_file(self, filepath: str) -> None:
        """Switch to another annotation set and apply its sidecar.

        Every set is handled alike (manual annotations, intercepts, matched
        points). Its crops folder and id high-water mark belong to the CSV, so
        those of the previous set are dropped (the crops default to
        ``<csv stem>.cropped``); ``classes``, ``crop_size`` and ``classifier``
        carry over unless the new sidecar sets them. Call before
        :meth:`initialize`.

        Args:
            filepath: The annotations CSV.
        """
        self.annotations_filepath = filepath
        self.cropped_path = None
        self.annotations_last_highest_id = None
        self.annotation_sidecar = {}
        self.apply_annotation_sidecar()

    def default_classes_path(self) -> str | None:
        """The conventional classes file, if one exists.

        The first ``classes.csv`` found next to the annotations CSV, in
        ``<id>.annos/``, or in the project folder (legacy). The label set
        belongs to the annotation sets, so it sits with them by default; a
        shared label set elsewhere is named by the sidecar ``classes`` key.
        """
        dirs = []
        if self.annotations_filepath:
            dirs.append(os.path.dirname(os.path.abspath(self.annotations_filepath)))
        if self.annos_root:
            dirs.append(self.annos_root)
        if self.path:
            dirs.append(self.path)
        for d in dirs:
            candidate = os.path.join(d, settings.CLASSES_FILE)
            if os.path.isfile(candidate):
                return candidate
        return None

    def __read_annotation_sidecar(self) -> None:
        """Apply the sidecar keys (see :meth:`apply_annotation_sidecar`)."""
        if not self.annotations_filepath:
            return
        sidecar = sidecars.read_annotation_sidecar(self.annotations_filepath)
        self.annotation_sidecar = sidecar
        if not sidecar:
            return
        print(
            "Loading annotation settings from "
            f"{sidecars.annotation_sidecar_path(self.annotations_filepath)}"
        )
        if sidecar.get("classes"):
            self.classes_filepath = sidecar["classes"]
            self.classes_from_convention = False
        if sidecar.get("cropped_path"):
            self.cropped_path = sidecar["cropped_path"]
        if sidecar.get("crop_size") is not None:
            self.crop_size = int(sidecar["crop_size"])
        if sidecar.get("classifier"):
            self.classifier_filepath = sidecar["classifier"]
        last_id = sidecar.get("last_highest_id")
        if last_id is not None:
            self.annotations_last_highest_id = max(
                int(last_id), int(self.annotations_last_highest_id or 0)
            )
        world_transform = sidecar.get("world_transform")
        if world_transform is not None and not np.allclose(
            np.array(world_transform, dtype=float), self.world_transform
        ):
            print(
                "Warning: the annotations sidecar world_transform differs from "
                "the project's; the annotations may come from another orientation."
            )

    def init_with_path(self, filepath):
        """
        Establish configuration by searching for files with default naming conventions
        in the given folder. The default naming conventions are as below, variables are
        only declared if files/paths are found in the folder.
        - ply: <id>_dec50M.ply or <id>.ply
        - cams_xml: <id>.cams.xml
        - cams_meta_json: <id>.meta.json
        - markers: <id>_markers.csv
        - photos_path: <id>.photos/
        - thumbnails_path: <id>.thumbnails/

        ``classes`` follows :meth:`default_classes_path` (``<id>.annos/``, then
        this folder), as for a YAML without a ``classes`` key.

        Annotation sets live in ``<id>.annos/`` (see :attr:`annos_root` and
        :meth:`annotation_csvs`). There is no default set: ``annotations_filepath``
        is only set by a YAML ``annotations:`` key (or explicitly). Crops belong
        to a set (``<csv stem>.cropped/``), so a legacy ``<id>.cropped/`` folder
        is not picked up; name it in ``cropped_path`` to use it.
        """
        self.path = filepath
        self.id = os.path.basename(os.path.normpath(filepath))

        # Follow specific naming conventions from docstring
        # PLY: <id>_dec50M.ply or <id>.ply
        ply_dec_path = os.path.join(filepath, f"{self.id}_dec50M.ply")
        self.ply_dec_path = ply_dec_path if os.path.exists(ply_dec_path) else None

        ply_full_path = os.path.join(filepath, f"{self.id}.ply")
        self.ply_full_path = ply_full_path if os.path.exists(ply_full_path) else None

        if self.ply_dec_path:
            self.ply_filepath = self.ply_dec_path
        elif self.ply_full_path:
            self.ply_filepath = self.ply_full_path
        else:
            self.ply_filepath = None

        # Cameras XML: <id>.cams.xml
        cams_xml_path = os.path.join(filepath, f"{self.id}.cams.xml")
        self.cams_xml_filepath = (
            cams_xml_path if os.path.exists(cams_xml_path) else None
        )

        # Cameras metadata: <id>.meta.json
        cams_meta_path = os.path.join(filepath, f"{self.id}.meta.json")
        self.cams_meta_json_filepath = (
            cams_meta_path if os.path.exists(cams_meta_path) else None
        )

        # Markers: <id>_markers.csv
        markers_path = os.path.join(filepath, f"{self.id}_markers.csv")
        self.markers_filepath = markers_path if os.path.exists(markers_path) else None

        # Photos path: <id>.photos/
        photos_dir = os.path.join(filepath, f"{self.id}.photos")
        self.photos_path = (
            photos_dir
            if os.path.exists(photos_dir) and os.path.isdir(photos_dir)
            else None
        )

        # Thumbnails path: <id>.thumbnails/
        thumbnails_dir = os.path.join(filepath, f"{self.id}.thumbnails")
        self.thumbnail_path = (
            thumbnails_dir
            if os.path.exists(thumbnails_dir) and os.path.isdir(thumbnails_dir)
            else None
        )

    def initialize(self, apply_transform=True, apply_color_correction=True):
        """
        Instantiate the PointCloud, Cameras, Markers and Annotations objects

        Note that scale and orientation-related fields are read only, and only
        the world_transform is applied to loaded objects (if apply_transform is True).

        Args:
            apply_transform (bool): If True, apply world_transform to loaded objects.
            apply_color_correction (bool): If True and a colour correction is
                stored in the YAML config, apply it to the point cloud after
                loading.
        """
        from substrata import (
            cameras,
            pointclouds,
        )

        if self.ply_filepath:
            print(f"Loading pointcloud from {self.ply_filepath}")
            if self.max_points is None:
                self.pcd = pointclouds.PointCloud(self.ply_filepath)
            else:
                self.pcd = pointclouds.PointCloud(
                    self.ply_filepath, max_points=self.max_points
                )

        if self.cams_meta_json_filepath and self.cams_xml_filepath:
            print(
                f"Loading cameras from {self.cams_meta_json_filepath} and {self.cams_xml_filepath}"
            )
            self.cams = cameras.Cameras(
                self.cams_meta_json_filepath, self.cams_xml_filepath
            )

        if self.markers_filepath is not None and os.path.exists(self.markers_filepath):
            print(f"Loading markers from {self.markers_filepath}")
            self.markers = annotations.Annotations(
                self.markers_filepath, orig_coords_only=True
            )
        elif self.markers_filepath is not None and not os.path.exists(
            self.markers_filepath
        ):
            print(f"No markers file found at {self.markers_filepath}")

        if self.annotations_filepath is not None and os.path.exists(
            self.annotations_filepath
        ):
            print(f"Loading annotations from {self.annotations_filepath}")
            self.annotations = annotations.Annotations(
                self.annotations_filepath, orig_coords_only=True
            )
            # An explicit cropped_path wins over the <csv stem>.cropped default
            if self.cropped_path:
                self.annotations.crops_root = self.cropped_path
        elif self.annotations_filepath is not None and not os.path.exists(
            self.annotations_filepath
        ):
            print(f"No annotations file found at {self.annotations_filepath}")

        if apply_transform:
            print(
                f"Applying world_transform to loaded objects:\n{self.world_transform}"
            )
            self.apply_world_transform()

        self.propagate_depth_model()
        self.propagate_metres_per_unit()

        if (
            apply_color_correction
            and self.color_correction is not None
            and self.pcd is not None
        ):
            if self.ply_filepath and pointclouds.ply_is_color_corrected(
                self.ply_filepath
            ):
                # e.g. written by `substrata decimate -c`: already corrected
                print(
                    "Colour correction already applied to "
                    f"{os.path.basename(self.ply_filepath)}; not applying it again"
                )
            else:
                print("Applying colour correction from YAML config")
                self.pcd.apply_color_correction(self.color_correction)

    def propagate_depth_model(self):
        """Pass the depth regression on to the loaded objects.

        Sets ``up_vector``, ``depth_offset`` and ``depth_per_unit`` (on the
        point cloud: ``depth_scale_factor``) on the point cloud, cameras,
        markers and annotations, so ``depth_in_m`` works on them and on objects
        derived from them (e.g. ``pcd.get_z_intercepts``). Fields that are not
        set on the initializer are left untouched on the objects.
        """
        if self.up_vector is None and self.depth_offset is None:
            return
        up_vector = self.up_vector
        if up_vector is not None:
            up_vector = np.asarray(getattr(up_vector, "xyz", up_vector), dtype=float)
        values = {
            "up_vector": up_vector,
            "depth_offset": self.depth_offset,
            "depth_per_unit": self.depth_per_unit,
        }
        for attr_name in ("pcd", "cams", "markers", "annotations"):
            obj = getattr(self, attr_name, None)
            if obj is None:
                continue
            for key, value in values.items():
                if value is None:
                    continue
                if attr_name == "pcd" and key == "depth_per_unit":
                    key = "depth_scale_factor"
                setattr(obj, key, value)

    def propagate_metres_per_unit(self) -> None:
        """Set ``metres_per_unit`` on the loaded cameras, markers and annotations.

        The project's metres per original model unit
        (:func:`substrata.frames.metres_per_unit` of ``world_transform`` and
        ``scale_factor``): what ground resolutions (``pointfeatures``) and the
        occlusion test's line-of-sight margin read, which the objects cannot
        tell by themselves for a project that has a ``scale_factor`` but no
        ``world_transform``. Called by :meth:`initialize` and the orient methods.
        """
        mpu = _metres_per_unit(self.world_transform, self.scale_factor)
        for attr_name in ("cams", "markers", "annotations"):
            obj = getattr(self, attr_name, None)
            if obj is not None:
                obj.metres_per_unit = mpu

    def apply_world_transform(self, skip_pcd=False):
        """
        Apply world_transform to loaded objects.

        """
        transform_targets = [
            ("pcd", "Pointcloud", "apply_transform") if not skip_pcd else None,
            ("cams", "Cameras", "apply_transform"),
            ("markers", "Markers", "apply_transform"),
            ("annotations", "Annotations", "apply_transform"),
        ]

        # Apply world_transform to all loaded objects and warn if they already have a
        # world_transform
        for attr_name, label, method in [t for t in transform_targets if t is not None]:
            obj = getattr(self, attr_name, None)
            if obj is not None:
                if not getattr(obj, "world_transform_is_identity", True):
                    print(
                        f"Warning: {label} already has a world_transform, "
                        f"this will add to it: {obj.world_transform}"
                    )
                getattr(obj, method)(self.world_transform)

    def calc_scale_factor(self):
        """
        Compute project scale factor. Does not apply any transforms.
        """
        self.scalebars = annotations.Scalebars(settings.RGL_SCALEBARS, self.markers)
        self.scale_factor = self.scalebars.calc_scale_factor()
        return self.scale_factor

    def scale_and_orient(self, plot=True, recalculate=True, depth_markers=None):
        """Calculate scale and orientation transforms and apply them.

        Calculates scale and orientation transforms and applies them using the
        Pointcloud.apply_orientation_transforms() method.

        Note that depth_offset is based on depth_per_unit (vertical scaling factor),
        and so z-values are only very rough approximations of depth.

        Args:
            plot (bool): If True, create visualizations of the regression fit.
            recalculate (bool): If True, recalculate the up vector and scale factor.
            depth_markers (Annotations, optional): Annotations instance with depth data.
                If provided, uses annotation depths instead of camera depths to determine up vector.
        """
        # Ensure at least the poincloud is initialized
        if self.pcd is None:
            raise ValueError("Pointcloud is not initialized")

        if recalculate:
            # Determine up vector, depth offset and depth per unit
            if depth_markers is not None:
                # Use annotation depths to determine up vector
                self.up_vector, self.depth_offset, self.depth_per_unit, *_ = (
                    depth_markers.get_up_vector_from_annotation_depths(plot=plot)
                )
            else:
                # Use camera depths to determine up vector (default behavior)
                self.up_vector, self.depth_offset, self.depth_per_unit, *_ = (
                    self.cams.get_up_vector_from_camera_depths(plot=plot)
                )
            # Determine scale factor
            self.calc_scale_factor()

        # Apply scale and orientation transforms to pointcloud
        if not self.pcd.world_transform_is_identity:
            print(
                f"Warning: Pointcloud already has a world_transform , this will add to it: {self.pcd.world_transform}"
            )
        self.pcd.apply_orientation_transforms(
            self.scale_factor, self.up_vector, self.depth_offset, self.depth_per_unit
        )

        # Propagate pointcloud world_transform to cameras/markers/annotations
        self.world_transform = self.pcd.world_transform
        self.apply_world_transform(skip_pcd=True)

        # Set depth attributes on pcd, cameras, markers and annotations
        self.propagate_depth_model()
        self.propagate_metres_per_unit()
        # Set depth_markers attributes if depth_markers were used
        if depth_markers is not None:
            depth_markers.up_vector = self.up_vector
            depth_markers.depth_offset = self.depth_offset
            depth_markers.depth_per_unit = self.depth_per_unit
            depth_markers.apply_transform(self.world_transform)

        return self.up_vector, self.depth_offset, self.depth_per_unit

    def orient_from_chunk_transform(self, north_up=False, shift_to_positive_xy=True):
        """Orient and scale the project using the Metashape chunk transform.

        Alternative to scale_and_orient(): instead of fitting an up vector to
        depths and a scale to scalebars, use the ``chunk_transform`` stored in
        the cameras meta JSON. For georeferenced chunks this maps to geocentric
        (ECEF) metres, so it is composed with an ECEF -> East-North-Up rotation
        (see geom.chunk_transform_to_enu): +X east, +Y north, +Z ellipsoidal
        height. For chunks in a local CRS the transform is applied as-is.

        Unless ``north_up`` is set, the cloud is then rotated about Z only so
        +Y points upslope (shallow end at the top of top-down views, whichever
        way the plot is elongated), with the plot's footprint axes squared to
        X/Y (see geom.Transform.align_y_upslope). Scale and Z (true depth) are
        unaffected.

        The scale factor is the uniform scale contained in the transform. The
        depth fields (up_vector, depth_offset, depth_per_unit) are set to the
        exact linear model implied by the transform (z = up_vector . orig +
        depth_offset), so camera depth residuals can be checked as usual.

        Args:
            north_up (bool): If True, keep the georeferenced orientation (+X
                east, +Y north) instead of aligning +Y upslope.
            shift_to_positive_xy (bool): If True, translate the cloud so its
                minimum X/Y are non-negative (Z is left untouched).

        Returns:
            np.ndarray: The resulting 4x4 world_transform.
        """
        import json

        if self.pcd is None:
            raise ValueError("Pointcloud is not initialized")
        if not self.cams_meta_json_filepath or not os.path.isfile(
            self.cams_meta_json_filepath
        ):
            raise ValueError(
                "No cameras meta JSON found (needed for chunk_transform): "
                f"{self.cams_meta_json_filepath}"
            )
        with open(self.cams_meta_json_filepath, "r") as f:
            chunk_transform = json.load(f).get("chunk_transform")
        if chunk_transform is None:
            raise ValueError(
                f"No chunk_transform in {self.cams_meta_json_filepath} "
                "(was the Metashape chunk georeferenced?)"
            )
        chunk_transform = np.asarray(chunk_transform, dtype=float)

        if not self.pcd.world_transform_is_identity:
            print(
                "Warning: Pointcloud already has a world_transform, this will add "
                f"to it: {self.pcd.world_transform}"
            )

        # Reference point (cloud centre) defines the local ENU origin
        pts = self.pcd.points
        ref_point = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
        ref_mapped = geom.transform_coords(ref_point, chunk_transform)
        is_geocentric = 6.0e6 < np.linalg.norm(ref_mapped) < 6.6e6
        if is_geocentric:
            transform, scale, (lat, lon) = geom.chunk_transform_to_enu(
                chunk_transform, ref_point
            )
            print(
                "chunk_transform maps to geocentric (ECEF) coordinates; using "
                f"local ENU frame with origin lat={lat:.7f}, lon={lon:.7f}, h=0"
            )
        else:
            transform = chunk_transform
            scale = _uniform_scale(chunk_transform)
            print("chunk_transform is not geocentric; applying it as-is")
        print(f"  Scale factor (from chunk_transform): {scale:.6f}")

        self.pcd.apply_transform(transform)
        if not north_up:
            # Z-rotation only: +Y upslope, footprint squared to X/Y
            self.pcd.apply_transform(geom.Transform.align_y_upslope(self.pcd).mat)
        if shift_to_positive_xy:
            self.pcd.apply_transform(geom.Transform.shift_to_positive_xy(self.pcd).mat)
        self.pcd.scale_factor = scale

        # Store results and propagate to cameras/markers/annotations
        self.world_transform = self.pcd.world_transform
        self.scale_factor = scale
        self.up_vector = np.array(self.world_transform[2, :3])
        self.depth_offset = float(self.world_transform[2, 3])
        self.depth_per_unit = float(np.linalg.norm(self.up_vector))
        self.apply_world_transform(skip_pcd=True)
        self.propagate_depth_model()
        self.propagate_metres_per_unit()

        return self.world_transform

    def __set_derived_ply_paths(self):
        """Populate ``ply_dec_path`` and ``ply_full_path`` from the conventions.

        ``init_with_path`` sets these while probing the folder, but the YAML
        branch previously left them ``None``. Several subcommands (``decimate``,
        ``ply-repair``, ``head``, ``scalebars``, ``segment --full-ply``) resolve
        their input through :attr:`ply_full_path`, so in any project carrying a
        YAML they failed with "No input PLY found" despite a valid ``ply:`` key.

        Both the decimated and full-resolution conventional names are checked
        against the project directory; whichever exists is recorded. The value
        of :attr:`ply_filepath` itself is left untouched.
        """
        if not self.path or not self.id:
            return
        dec_path = os.path.join(self.path, f"{self.id}_dec50M.ply")
        full_path = os.path.join(self.path, f"{self.id}.ply")
        if self.ply_dec_path is None and os.path.exists(dec_path):
            self.ply_dec_path = dec_path
        if self.ply_full_path is None and os.path.exists(full_path):
            self.ply_full_path = full_path
        # A ply: key pointing somewhere non-conventional still counts as the
        # full-resolution cloud unless it is the decimated file.
        if (
            self.ply_full_path is None
            and self.ply_filepath
            and self.ply_filepath != self.ply_dec_path
            and os.path.exists(self.ply_filepath)
        ):
            self.ply_full_path = self.ply_filepath

    def __add_path_if_needed(self, filename):
        # If filename is an absolute path or contains directories, use it as is.
        if filename is None:
            return None
        elif os.path.isabs(filename):
            return filename
        else:
            return os.path.join(self.path.rstrip("/"), filename)

    def reset_paths_to_local(self, path: str | None = None) -> None:
        """Reset all path/filepath variables to a new base path.

        Paths inside the old base (``self.path``) keep their place relative to
        it, so ``<id>.annos/x.csv`` stays in ``<id>.annos/``. A path outside it
        (e.g. a shared ``../classes.csv``) keeps its relative place too when
        that exists under the new base, and otherwise moves into the new base
        by its name (as without an old base). If a path is None, it remains
        None.

        Args:
            path (str, optional): New base path. If None, uses the current
                working directory.
        """
        if path is None:
            path = os.getcwd()

        # Normalize the new base path
        new_base_path = os.path.normpath(path)
        old_base_path = os.path.normpath(self.path) if self.path else None

        # List of path attributes to reset
        path_attributes = [
            "ply_filepath",
            "ply_dec_path",
            "ply_full_path",
            "cams_xml_filepath",
            "cams_meta_json_filepath",
            "markers_filepath",
            "annotations_filepath",
            "photos_path",
            "cropped_path",
            "thumbnail_path",
            "classes_filepath",
            "classifier_filepath",
        ]

        # Reset each path attribute
        for attr_name in path_attributes:
            current_path = getattr(self, attr_name, None)
            if current_path is not None:
                new_path = _rebase_path(current_path, old_base_path, new_base_path)
                setattr(self, attr_name, new_path)

        # Update the base path itself
        self.path = new_base_path

        # Update yaml_path if it exists
        # (keep it in the same directory as the new path)
        if self.yaml_path is not None:
            yaml_filename = os.path.basename(self.yaml_path)
            self.yaml_path = os.path.join(new_base_path, yaml_filename)


_PROJECT_ID = _re.compile(
    r"(?P<site>[A-Za-z0-9]+)_(?P<loc>[A-Za-z0-9]+)_(?P<depth>\d+(?:\.\d+)?)m"
    r"(?:_(?P<date>\w+))?"
)


def parse_project_id(name: str) -> dict | None:
    """The parts of a project id named ``site_location_depth[_date]``.

    E.g. ``cur_sna_20m_20200303`` gives ``location`` ``"cur_sna"``,
    ``depth_m`` 20.0 and ``date`` ``"20200303"`` (None when the name has no
    date part).

    Args:
        name: A project id or folder name.

    Returns:
        dict with ``location``, ``depth_m`` and ``date``, or None when the name
        does not follow the convention.
    """
    m = _PROJECT_ID.fullmatch(os.path.basename(os.path.normpath(str(name))))
    if m is None:
        return None
    return {
        "location": f"{m['site']}_{m['loc']}",
        "depth_m": float(m["depth"]),
        "date": m["date"],
    }


def _is_project_dir(path: str) -> bool:
    """A folder named as a project id that holds ``<id>.yaml`` or ``<id>.ply``."""
    name = os.path.basename(os.path.normpath(path))
    return parse_project_id(name) is not None and any(
        os.path.isfile(os.path.join(path, name + ext)) for ext in (".yaml", ".ply"))


def find_projects(target: str = ".", max_depth: int = 5) -> list:
    """Project folders below a parent folder, or with an id prefix.

    ``target`` is either a folder, searched for project folders (named
    ``site_location_depth_date`` and holding ``<id>.yaml`` or ``<id>.ply``;
    nothing inside a project is searched), or a prefix of project ids
    (``cur``, ``cur_sna``, also with a folder: ``data/cur``), matched whole
    underscore-separated parts at a time (``sam_sa1`` matches ``sam_sa1_20m_…``
    and not ``sam_sa10_…``) and searched for below the current folder (or the
    prefix's folder).

    Args:
        target: Parent folder or project-id prefix.
        max_depth: Folder levels searched below the parent folder.

    Returns:
        list of project folder paths, sorted by location, depth and date.
    """
    if os.path.isdir(target):
        root, prefix = target, None
    else:
        root = os.path.dirname(target) or "."
        prefix = os.path.basename(target).rstrip("_")
    found = []
    if _is_project_dir(root):
        found.append(os.path.normpath(root))
    else:
        root = os.path.normpath(root)
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, _ in os.walk(root, followlinks=True):
            keep = []
            for d in sorted(dirnames):
                if d.startswith(".") or "." in d:  # (hidden, <id>.photos, …)
                    continue
                p = os.path.join(dirpath, d)
                if _is_project_dir(p):
                    found.append(p)  # (not searched inside)
                elif p.count(os.sep) - base_depth < max_depth:
                    keep.append(d)
            dirnames[:] = keep
    if prefix:
        found = [p for p in found
                 if os.path.basename(p) == prefix
                 or os.path.basename(p).startswith(prefix + "_")]

    def order(p):
        info = parse_project_id(p)
        return (info["location"], info["depth_m"], info["date"] or "", p)

    return sorted(found, key=order)


def _relative_to(path: str, base: str | None) -> str:
    """``path`` relative to ``base`` when it lies inside it, else as it is."""
    if not base or not isinstance(path, str) or not os.path.isabs(path):
        return path
    base = os.path.abspath(str(base))
    try:
        inside = os.path.commonpath([base, os.path.abspath(path)]) == base
    except ValueError:  # (another drive)
        return path
    return os.path.relpath(path, base) if inside else path


def _project_folder(path: str | None, yaml_path: str, warn: bool = True) -> str:
    """The folder a project YAML's relative file names are taken from: its ``path`` (relative: from the YAML's
    folder) when that folder exists, else the YAML's own folder (with a warning when ``path`` was given)."""
    here = os.path.dirname(os.path.abspath(yaml_path))
    if path in (None, ""):
        return here
    folder = os.path.normpath(os.path.join(here, str(path)))  # (an absolute path stays as it is)
    if os.path.isdir(folder):
        return str(path) if os.path.isabs(str(path)) else folder
    if warn:
        logger.warning(f"{yaml_path}: path {path!r} does not exist; using the YAML's folder {here}")
    return here


def _rebase_path(path: str, old_base: str | None, new_base: str) -> str:
    """Move ``path`` from ``old_base`` to ``new_base`` (see reset_paths_to_local).

    Works on the strings alone, so the old base may be on another machine.
    """
    name = os.path.basename(os.path.normpath(path))
    if old_base:
        rel = os.path.relpath(os.path.normpath(path), old_base)
        if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
            return os.path.join(new_base, rel)
        moved = os.path.normpath(os.path.join(new_base, rel))
        if os.path.exists(moved):
            return moved
    return os.path.join(new_base, name)


class _YamlFlowList(list):
    """Wrapper list to force YAML flow-style (bracketed) sequences."""


def _represent_flow_list(dumper, data):
    """YAML representer to serialize lists in flow-style."""
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


def _ensure_yaml_flow_registered() -> None:
    """Register the YAML representer for flow-style lists once."""
    if _YamlFlowList not in yaml.Dumper.yaml_representers:
        yaml.add_representer(_YamlFlowList, _represent_flow_list)  # type: ignore[arg-type]


def set_project_yaml_keys(yaml_path: str, values: dict) -> None:
    """Set top-level keys in a project YAML, leaving the rest of the file as is.

    Each key's existing block (its line plus indented continuation lines) is
    removed and the new values are appended; a value of None only removes the
    key. Like :meth:`ProjectInitializer.save_config_to_yaml` this keeps
    comments, relative paths and keys the initializer does not model.

    Args:
        yaml_path: The project YAML to update (written atomically, its
            permission mode kept).
        values: Mapping of top-level key to value (arrays become flow lists).
    """
    with open(yaml_path) as f:
        text = f.read()
    _atomic_write_text(yaml_path, _set_yaml_keys_text(text, values), newline="")


def _set_yaml_keys_text(text: str, values: dict) -> str:
    """``text`` (a YAML file's) with the top-level keys of ``values`` set (see
    :func:`set_project_yaml_keys`)."""
    lines = text.splitlines(keepends=True)
    out, skipping = [], False
    for line in lines:
        # Block-sequence items ("- ...") may start at column 0 and still belong
        # to the key above
        is_top = bool(line.strip()) and line[0] not in " \t#-"
        if is_top:
            skipping = line.split(":", 1)[0].strip() in values
        elif skipping and line.strip() and line[0] in " \t-":
            continue
        if not skipping:
            out.append(line)
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"

    def _yamlable(v):
        if isinstance(v, dict):
            return {k: _yamlable(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)):
            return _as_flow_sequence(v)
        return v

    new = {k: _yamlable(v) for k, v in values.items() if v is not None}
    text = "".join(out)
    if new:
        text += yaml.dump(new, default_flow_style=False, sort_keys=False)
    return text


def _same_yaml_value(old, new) -> bool:
    """Whether a YAML value read back (``old``) equals the one to write (``new``)."""
    if isinstance(old, dict) and isinstance(new, dict):
        return old.keys() == new.keys() and all(_same_yaml_value(old[k], new[k]) for k in old)
    if isinstance(new, (list, tuple, np.ndarray)) or isinstance(old, (list, tuple)):
        try:
            a, b = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
        except (TypeError, ValueError):
            return list(old or []) == list(new)
        return a.shape == b.shape and bool(np.array_equal(a, b))
    return old == new


def _parse_link_transform(value, key: str) -> np.ndarray | None:
    """Parse a ``parent_transform``/``baseline_transform`` YAML value.

    Accepts a 4x4 or 3x4 matrix (the bottom row ``[0, 0, 0, 1]`` is added).

    Raises:
        ValueError: If the value is not a 3x4 or 4x4 matrix.
    """
    if value is None:
        return None
    try:
        m = np.array(value, dtype=float)
    except (TypeError, ValueError):
        m = None
    if m is None or m.shape not in ((3, 4), (4, 4)):
        raise ValueError(f"{key} must be a 3x4 or 4x4 matrix, got {value!r}")
    if m.shape == (3, 4):
        m = np.vstack([m, [0.0, 0.0, 0.0, 1.0]])
    return m


def _as_flow_sequence(value):
    """Convert array-like value to a flow-style YAML sequence (bracketed).

    Preserves nested list structure and ensures both outer and inner lists
    are written using bracketed syntax.
    """
    _ensure_yaml_flow_registered()
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        items = [
            _as_flow_sequence(v) if isinstance(v, (list, tuple, np.ndarray)) else v
            for v in list(value)
        ]
        return _YamlFlowList(items)
    return value
