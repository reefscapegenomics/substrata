# Standard Library
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import csv
import re
import hashlib
import json
import math
import os
from collections import Counter

# Third-Party Libraries
from PIL import Image
from tqdm.auto import tqdm

# Local Modules
from substrata import settings
from substrata.compat import renamed_kwargs as _renamed_kwargs
from substrata.fileio import atomic_write as _atomic_write
from substrata.imagecrops import classifier_crop_box  # noqa: F401 (re-exported)
from substrata.imagecrops import get_crop_img as _get_crop_img
from substrata.logging import logger


def get_image_classifier(checkpoint: str, device: Optional[str] = None) -> Any:
    """
    Load a FastAI image classifier (learner), similar to get_sam2_predictor.

    Args:
        checkpoint: Path to the learner .pkl file.
        device: Optional 'cuda'/'mps'/'cpu'. If None, auto-detect (prefers
            CUDA, then Apple MPS, then CPU).

    Returns:
        Loaded FastAI Learner placed on the selected device, or - for a
        ``.pt``/``.pth`` file from ``substrata train --arch dinov2_*`` - a
        :class:`substrata.pointfeatures.PointFeatureClassifier` (classifies
        points from backbone features instead of crops; accepted by every
        ``classify_*`` function here).
    """
    from substrata import pointfeatures

    if pointfeatures.is_point_classifier_path(checkpoint):
        return pointfeatures.PointFeatureClassifier.load(checkpoint, device=device)

    from fastai.vision.all import load_learner  # lazy heavy import

    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Learner file not found: {checkpoint}")

    try:
        import torch  # lazy

        if device is not None:
            dev = device
        elif torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    except Exception:  # noqa: BLE001 - torch import / probing failed.
        dev = device or "cpu"

    # load_learner(cpu=False) restores onto the default device; then move the
    # model AND the dataloaders explicitly (a fastai Learner has no ``.to``, so
    # the model must be moved via ``learn.model.to`` and batches via
    # ``learn.dls.device`` — otherwise inference silently runs on the CPU).
    learn = load_learner(checkpoint, cpu=(dev == "cpu"))
    if dev != "cpu":
        try:
            learn.model = learn.model.to(dev)
            if hasattr(learn.dls, "to"):
                learn.dls.to(dev)
            else:
                learn.dls.device = dev
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Could not move learner to device '%s' (%s); using CPU.", dev, e
            )
            try:
                learn.model = learn.model.to("cpu")
                learn.dls.device = "cpu"
            except Exception:  # noqa: BLE001
                pass
    return learn


def classifier_crop_size(learn: Any) -> Optional[int]:
    """The crop size (px) a classifier was trained on, if it records one.

    ``substrata train`` stores it on the exported learner (see
    :func:`train_classifier`); older classifiers return None.
    """
    try:
        size = getattr(learn, settings.CLASSIFIER_CROP_SIZE_ATTR, None)
    except Exception:  # noqa: BLE001 - fastai delegates unknown attributes
        return None
    return int(size) if size else None


def _ensure_learner(classifier: Union[str, Any]):
    """A loaded classifier: load it with ``get_image_classifier`` if given a path.

    Args:
        classifier: A path to a classifier (fastai crop classifier ``.pkl`` or point
            classifier ``.pt``) or an already loaded one.

    Returns:
        The loaded classifier (fastai Learner or ``PointFeatureClassifier``).
    """
    if isinstance(classifier, str):
        return get_image_classifier(classifier)
    return classifier


def _crop_from_stored_crop(
    image_match, crop_size: Union[int, Tuple[int, int]], crops_root: str
) -> Optional[Image.Image]:
    """Cut the classifier input out of the match's stored crop, if possible.

    Stored crops (:meth:`~substrata.cameras.ImageMatch.save_crop`) are centred
    on the match and never resized, so cutting ``crop_size`` from their centre
    (with the same box arithmetic as ``imagecrops.get_crop_img``) yields the
    same pixels as cropping the source photo, but decodes a far smaller JPEG.

    Returns:
        The crop, or None if there is no stored crop or it is too small.
    """
    try:
        path = image_match.find_crop(crops_root)
    except (AttributeError, ValueError):
        return None
    if not path:
        return None
    crop_w, crop_h = (
        (crop_size, crop_size) if isinstance(crop_size, int) else crop_size
    )
    x, y = image_match.x, image_match.y
    try:
        with Image.open(path) as stored:
            stored_w, stored_h = stored.size
            # the crop's box in photo pixels, relative to the stored crop's
            c_left, c_top, _r, _b = classifier_crop_box(x, y, crop_w, crop_h)
            s_left, s_top, _r, _b = classifier_crop_box(x, y, stored_w, stored_h)
            left, top = c_left - s_left, c_top - s_top
            if (
                left < 0
                or top < 0
                or left + crop_w > stored_w
                or top + crop_h > stored_h
            ):
                return None
            return stored.crop(
                (left, top, left + crop_w, top + crop_h)
            ).convert("RGB")
    except OSError:
        return None


def _crop_for_match(
    image_match, crop_size, crops_root: Optional[str] = None
) -> Optional[Image.Image]:
    """Return the classifier-input crop for an ImageMatch (or None on failure).

    Crops centred on the matched pixel ``(image_match.x, image_match.y)`` at
    ``crop_size`` (matching how training crops are cut); with ``crop_size=None``
    uses the whole image. Shared by :func:`classify_image_match` and the batched
    :func:`classify_image_matches_batch` so both feed the classifier the same
    pixels. With ``crops_root``, the centre of the match's stored crop is used
    when it is at least ``crop_size``; otherwise the source photo is cropped.
    """
    if crops_root is not None and crop_size is not None:
        crop = _crop_from_stored_crop(image_match, crop_size, crops_root)
        if crop is not None:
            return crop
    fp = getattr(image_match, "filepath", None)
    if not fp or not os.path.isfile(fp):
        return None
    try:
        if crop_size is not None:
            if isinstance(crop_size, int):
                crop_w = crop_h = crop_size
            else:
                crop_w, crop_h = crop_size
            return _get_crop_img(
                fp, image_match.x, image_match.y, crop_w, crop_h
            ).convert("RGB")
        with Image.open(fp) as im:
            return im.convert("RGB")
    except (OSError, ValueError):
        return None


def _learner_device(learn) -> str:
    """Best-effort device string for a fastai learner ('cuda', 'mps', 'cpu')."""
    try:
        param = next(learn.model.parameters())
        return str(param.device).split(":")[0]
    except Exception:  # noqa: BLE001
        try:
            return str(getattr(getattr(learn, "dls", None), "device", "unknown"))
        except Exception:  # noqa: BLE001
            return "unknown"


def result_from_probs(prob_list, vocab) -> Dict[str, Any]:
    """Build the standard classification result dict from a probability vector."""
    pred_idx = int(max(range(len(prob_list)), key=lambda i: prob_list[i]))
    if vocab is not None and len(vocab) == len(prob_list):
        probs_map = {str(vocab[i]): float(prob_list[i]) for i in range(len(vocab))}
        label = str(vocab[pred_idx])
        confidence = float(probs_map[label])
    else:
        probs_map = None
        label = str(pred_idx)
        confidence = float(prob_list[pred_idx])
    return {
        "label": label, "confidence": confidence,
        "probs": probs_map, "pred_idx": pred_idx,
    }


_result_from_probs = result_from_probs  # deprecated alias (renamed 2026-11-25)


def _classify_matches_point_features(
    image_matches: List[Any], clf: Any,
    batch_size: int = settings.POINT_BATCH_SIZE, n_jobs: int = -1,
    progress: bool = True, gsd_mm: Optional[float] = None,
    domain: Optional[str] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Classify ImageMatches with a point-feature classifier.

    Each match is classified at its pixel ``(x, y)`` on its photo, resampled
    as :func:`substrata.pointfeatures.photo_scale`: by its ground resolution
    (camera depth, see :func:`substrata.pointfeatures.image_match_gsd_mm`,
    else ``gsd_mm``) for classifiers with a physical target resolution, else
    by its photo's width when that is another camera's. ``domain``: standardise
    with that camera domain's statistics. Results are attached as
    ``.classification`` like the crop path.
    """
    from substrata import pointfeatures

    results: List[Optional[Dict[str, Any]]] = [None] * len(image_matches)

    def _usable(m):
        fp = getattr(m, "filepath", None)
        has_xy = getattr(m, "x", None) is not None and getattr(m, "y", None) is not None
        return bool(fp) and os.path.isfile(fp) and has_xy

    usable = [i for i, m in enumerate(image_matches) if _usable(m)]
    if not usable:
        return results
    matches = [image_matches[i] for i in usable]
    gsd = None
    if clf.target_mm_px:
        gsd = [pointfeatures.image_match_gsd_mm(m) or gsd_mm for m in matches]
        n_missing = sum(g is None for g in gsd)
        if n_missing and n_missing < len(gsd):
            logger.warning(
                "%d of %d match(es) have no camera geometry (and no --gsd-mm); "
                "they are resampled by their photo's width.", n_missing, len(matches))
    probs, ok = clf.classify_points(
        [m.filepath for m in matches], [float(m.x) for m in matches],
        [float(m.y) for m in matches], gsd_mm=gsd, batch_size=batch_size,
        n_jobs=n_jobs, progress=progress, domain=domain,
    )
    for i, res in zip(usable, clf.results(probs, ok)):
        results[i] = res
        if res is not None:
            setattr(image_matches[i], "classification", res)
    return results


def classify_image_matches_batch(
    image_matches: List[Any], classifier: Union[str, Any],
    crop_size: Optional[Union[int, Tuple[int, int]]] = None,
    batch_size: int = 64, n_jobs: int = -1,
    crops_root: Optional[str] = None, gsd_mm: Optional[float] = None,
    domain: Optional[str] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Classify many ImageMatches in batched GPU passes (fast path).

    Crops each match centred on ``(x, y)`` (like :func:`classify_image_match`),
    then runs a **single** ``learn.get_preds`` over all crops in batches of
    ``batch_size`` instead of a per-image ``learn.predict``. fastai's
    ``predict`` rebuilds a one-item dataloader on every call, so batching is
    typically an order of magnitude faster (more on GPU). The crops are loaded
    **in parallel** (``n_jobs`` threads) because decoding the full-resolution
    source photos is usually the real bottleneck - far more than the forward
    pass. Each match's ``.classification`` is set and a list of result dicts
    aligned with ``image_matches`` is returned (``None`` where the crop or
    inference failed). Falls back to per-image classification if batched
    inference is unavailable.

    Args:
        image_matches: ImageMatch instances to classify.
        classifier: A loaded classifier or a path to one (``.pkl`` crop classifier or
            ``.pt`` point classifier; loaded once).
        crop_size: Crop size (int or ``(w, h)``); ``None`` uses the full image.
        batch_size: Inference batch size.
        n_jobs: Threads for parallel crop loading (-1 = all cores).
        crops_root: Optional crops directory; matches with a stored crop at
            least ``crop_size`` are classified from its centre instead of the
            source photo (same pixels, much faster to decode).
        gsd_mm, domain: Point-feature classifiers only: the ground resolution
            (mm/px) of photos without camera geometry, and the camera domain
            whose statistics standardise the features
            (:func:`_classify_matches_point_features`).

    Returns:
        List of result dicts (or ``None``) aligned with ``image_matches``.
    """
    results: List[Optional[Dict[str, Any]]] = [None] * len(image_matches)
    if not image_matches:
        return results
    try:
        learn = _ensure_learner(classifier)
    except Exception as e:  # noqa: BLE001
        logger.error(str(e))
        return results

    from substrata import pointfeatures

    if pointfeatures.is_point_classifier(learn):
        return _classify_matches_point_features(
            image_matches, learn, batch_size=batch_size, n_jobs=n_jobs,
            gsd_mm=gsd_mm, domain=domain,
        )

    # Report the inference device so it is clear whether classification is
    # GPU-accelerated (a CPU learner is the usual reason batching feels slow).
    device = _learner_device(learn)
    accel = "GPU" if device not in ("cpu", "unknown") else "CPU"
    msg = (
        f"Classifying {len(image_matches)} image match(es) on {device} "
        f"({accel}, batch_size={batch_size})"
    )
    logger.info(msg)
    print(msg)

    # Load the crops in parallel (JPEG decode releases the GIL, so threads
    # scale). Decoding the full-resolution source photos is the dominant cost,
    # so this is the main speed lever - not the GPU forward pass. joblib
    # preserves input order, keeping results aligned with image_matches.
    from joblib import Parallel, delayed

    from substrata.logging import tqdm_joblib

    with tqdm_joblib(tqdm(
        total=len(image_matches),
        desc=f"Cropping image matches ({device})", unit="img",
    )):
        loaded = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_crop_for_match)(im, crop_size, crops_root)
            for im in image_matches
        )
    crops, idx_map = [], []
    for i, crop in enumerate(loaded):
        if crop is not None:
            crops.append(crop)
            idx_map.append(i)
    if not crops:
        return results

    vocab = getattr(getattr(learn, "dls", None), "vocab", None)
    try:
        # Single batched forward pass over all crops (order preserved).
        dl = learn.dls.test_dl(crops, bs=batch_size)
        probs, _ = learn.get_preds(dl=dl)
        for pos, prob in zip(idx_map, probs.tolist()):
            res = result_from_probs(prob, vocab)
            results[pos] = res
            setattr(image_matches[pos], "classification", res)
    except Exception as e:  # noqa: BLE001 - fall back to the per-image path.
        logger.warning(
            "Batched classification unavailable (%s); using per-image predict.", e
        )
        for pos in idx_map:
            results[pos] = classify_image_match(
                image_matches[pos], learn, crop_size, crops_root=crops_root
            )
    return results


def classify_image_match(
    image_match,
    classifier: Union[str, Any],
    crop_size: Optional[Union[int, Tuple[int, int]]] = None,
    show: bool = False,
    crops_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Run an image classifier on an ImageMatch and attach the result to the instance.

    - Accepts a loaded FastAI learner (recommended) or a path (will be loaded).
    - Optionally center-crops the source image to `crop_size`.
    - Calls learner.predict on the PIL image.
    - Stores the result on `image_match.classification` and returns it.

    Args:
        image_match: An instance of `cameras.ImageMatch`.
        classifier: A loaded classifier or a path to one (``.pkl`` or ``.pt``).
        crop_size: Optional int (square) or (width, height) tuple for center crop.
        show: If True, display the image crop and classification result
            (Jupyter notebook).
        crops_root: Optional crops directory; a stored crop at least
            ``crop_size`` is used instead of the source photo.

    Returns:
        A dict with keys: 'label', 'confidence', 'probs', 'pred_idx'.
        Returns None on failure.
    """
    try:
        learn = _ensure_learner(classifier)
    except Exception as e:
        logger.error(str(e))
        return None

    from substrata import pointfeatures

    if pointfeatures.is_point_classifier(learn):
        return _classify_matches_point_features(
            [image_match], learn, progress=False
        )[0]

    try:
        # Crop centred on the matched pixel (image_match.x, image_match.y),
        # matching how training crops are cut (generate_crop -> get_crop_img).
        img = _crop_for_match(image_match, crop_size, crops_root)
        if img is None and not os.path.isfile(
            getattr(image_match, "filepath", None) or ""
        ):
            logger.error(f"Image file not found: {image_match.filepath}")
            return None
        if img is None:
            logger.error(f"Could not crop image: {image_match.filepath}")
            return None

        pred_class, pred_idx, pred_probs = learn.predict(img)

        # Build probabilities mapping if vocab is available
        probs_map = None
        try:
            vocab = getattr(getattr(learn, "dls", None), "vocab", None)
            if vocab is not None and pred_probs is not None:
                probs = pred_probs.tolist()
                probs_map = {str(vocab[i]): float(probs[i]) for i in range(len(vocab))}
        except Exception:
            probs_map = None

        # Confidence as top-1 probability if available
        confidence = None
        if probs_map is not None:
            confidence = float(probs_map.get(str(pred_class), 0.0))
        elif pred_probs is not None:
            try:
                confidence = float(pred_probs[pred_idx].item())
            except Exception:
                pass

        result = {
            "label": str(pred_class),
            "confidence": confidence,
            "probs": probs_map,
            "pred_idx": int(pred_idx) if hasattr(pred_idx, "__int__") else pred_idx,
        }

        # --- Show the exact image crop and classification output if requested ---
        if show:
            try:
                import matplotlib.pyplot as plt

                plt.figure(figsize=(4, 4))
                plt.imshow(img)
                plt.axis('off')
                plt.title(
                    f"Classification: {result.get('label', '')}\n"
                    f"Confidence: {result.get('confidence', ''):.3f}"
                )
                plt.show()
            except Exception as e:
                logger.warning(f"Could not display classification input crop: {e}")
        # --------------------------------------------------------------------------

        # Attach to the ImageMatch instance
        setattr(image_match, "classification", result)
        return result

    except Exception as e:
        logger.error(f"Classification failed for {image_match.filepath}: {e}")
        return None


def aggregate_predictions(
    image_matches: List[Any],
    results: List[Optional[Dict[str, Any]]],
    method: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Combine per-crop predictions for one annotation into a single prediction.

    Methods:

    - ``"first"``: the prediction for the top-ranked match (matches are sorted
      by obstruction, then ``relevance``).
    - ``"weighted"``: the mean of the class-probability vectors, each crop
      weighted by ``relevance_min / relevance``. ``relevance`` (lower is better)
      scores how close the camera is and how central the point is in the image.
      A crop without a usable relevance (missing, zero, negative or not
      finite) is weighted as the least relevant crop that has one (all crops
      weigh the same when none has one), so it can never take all the weight.
      Crops flagged ``potentially_obstructed`` are left out unless every crop
      is. Averaging probabilities keeps a single overconfident crop from
      outvoting several consistent ones.

    Args:
        image_matches: The annotation's ImageMatch objects.
        results: Classification result dicts aligned with ``image_matches``
            (``None`` where classification failed).
        method: ``"weighted"`` or ``"first"``. Default:
            ``settings.PREDICTION_AGGREGATION``.

    Returns:
        ``{"label", "confidence", "n", "probs"}`` (``n`` = number of crops used;
        ``probs``: the combined probability of every class), or None if there
        is no result.
    """
    method = method or settings.PREDICTION_AGGREGATION
    pairs = [(im, res) for im, res in zip(image_matches, results) if res]
    if not pairs:
        return None
    if method == "first":
        _im, res = pairs[0]
        return {
            "label": res["label"],
            "confidence": float(res.get("confidence") or 0.0),
            "n": 1,
            "probs": dict(res.get("probs") or {
                res["label"]: float(res.get("confidence") or 0.0)}),
        }
    if method != "weighted":
        raise ValueError(f"Unknown prediction aggregation method: {method}")

    clear = [p for p in pairs if not getattr(p[0], "potentially_obstructed", False)]
    used = clear or pairs
    relevances = []
    for im, _ in used:
        try:
            rel = float(getattr(im, "relevance", None))
        except (TypeError, ValueError):
            rel = float("nan")
        relevances.append(rel if math.isfinite(rel) and rel > 0 else None)
    known = [r for r in relevances if r is not None]
    worst = max(known) if known else 1.0
    relevances = [worst if r is None else r for r in relevances]
    min_relevance = min(relevances)
    totals: Dict[str, float] = {}
    weight_sum = 0.0
    for (_im, res), relevance in zip(used, relevances):
        weight = min_relevance / relevance
        probs = res.get("probs") or {
            res["label"]: float(res.get("confidence") or 0.0)
        }
        for label, prob in probs.items():
            totals[label] = totals.get(label, 0.0) + weight * float(prob)
        weight_sum += weight
    label = max(totals, key=totals.get)
    return {"label": label, "confidence": totals[label] / weight_sum, "n": len(used),
            "probs": {c: v / weight_sum for c, v in totals.items()}}


# ---------------------------------------------------------------------------
# Classifier training (substrata train)
# ---------------------------------------------------------------------------
#
# The label-tree functions below mirror sandbox/annotations/count_labels.py so
# that `substrata train` renders the identical CATAMI hierarchy and uses the
# *bolded* tip/heavy-parent entries as the set of training labels. The bolding
# rule lives in a single helper (`_is_bold`) shared by render() and
# get_training_labels() so the displayed tree and the trained labels can never
# diverge. All tunable constants (column orders, ANSI styling, crop/image
# parameters) live in ``settings``.


def _class_column(name: str) -> str:
    """Normalise a classes CSV header, e.g. ``"level 2 "`` -> ``CATAMI_LEVEL_2``."""
    col = re.sub(r"\s+", "_", (name or "").strip()).upper()
    if re.fullmatch(r"LEVEL_?\d", col):
        col = "CATAMI_LEVEL_" + col[-1]
    return col


def load_classes(path: str) -> Tuple[Dict, Dict, List[str]]:
    """Load the CATAMI class hierarchy from a classes CSV.

    Args:
        path: Path to the classes CSV (SPECIES_CODE / CATAMI_PARENT_ID /
            CPC_CODES / CATAMI_LEVEL_1..7 columns).

    Returns:
        Tuple of (nodes, children, roots) where
        ``nodes[species_code] = {cpc, name, parent}``,
        ``children[species_code]`` lists child species codes, and ``roots``
        lists species codes whose parent is not itself a node.
    """
    nodes: Dict[str, Dict[str, str]] = {}
    children: Dict[str, List[str]] = {}
    rows = []
    # utf-8-sig: spreadsheet exports often start with a byte-order mark
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = [_class_column(c) for c in reader.fieldnames or []]
        missing = [
            c for c in ("SPECIES_CODE", "CATAMI_PARENT_ID", "CPC_CODES")
            if c not in columns
        ]
        if missing:
            raise ValueError(
                f"{path}: missing column(s) {', '.join(missing)} "
                f"(found: {', '.join(c for c in columns if c)})"
            )
        reader.fieldnames = columns
        for row in reader:
            # Skip blank/padding rows that have no species code.
            if not (row["SPECIES_CODE"] or "").strip():
                continue
            rows.append(row)

    codes = {row["SPECIES_CODE"].strip() for row in rows}

    for row in rows:
        code = row["SPECIES_CODE"].strip()
        # Display name = deepest non-empty CATAMI level for this row.
        name = code
        for col in settings.TRAIN_LEVEL_COLUMNS:
            if (row.get(col) or "").strip():
                name = row[col].strip()
        nodes[code] = {
            "cpc": (row["CPC_CODES"] or "").strip(),
            "name": name,
            "parent": (row["CATAMI_PARENT_ID"] or "").strip(),
        }
        children.setdefault(code, [])

    roots = []
    for code, node in nodes.items():
        parent = node["parent"]
        # A node is a root when its parent is empty, points to a code that
        # doesn't exist, or refers to itself.
        if parent and parent != code and parent in codes:
            children.setdefault(parent, []).append(code)
        else:
            roots.append(code)

    return nodes, children, roots


_FINGERPRINTS: Dict[Tuple[str, float, int], str] = {}


def classifier_fingerprint(path: str) -> str:
    """Which classifier made a prediction: ``<file stem>@<8 hex digits>``.

    The digits are a hash of the file's contents (its label map included), so a
    copied or moved classifier keeps its fingerprint and a retrained one gets a
    new one. Stored next to predictions (``pred_model``) to tell current ones
    from stale ones. Cached per file version (path, modification time, size).
    """
    path = os.path.abspath(path)
    st = os.stat(path)
    key = (path, st.st_mtime, st.st_size)
    fp = _FINGERPRINTS.get(key)
    if fp is None:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        fp = f"{os.path.splitext(os.path.basename(path))[0]}@{h.hexdigest()[:8]}"
        _FINGERPRINTS[key] = fp
    return fp


def included_in_training(row: Dict[str, Any]) -> bool:
    """Whether an annotation row's image match is used for training.

    Reads ``settings.TRAIN_INCLUDE_COLUMN``: a missing column or an empty cell
    counts as included; ``false``, ``0``, ``no`` (any case) exclude the row.
    """
    v = row.get(settings.TRAIN_INCLUDE_COLUMN)
    if v is None:
        return True
    return str(v).strip().lower() not in ("false", "0", "no", "f", "n")


def count_labels(
    files: List[str], class_codes: Optional[Set[str]], curation: Any = None,
) -> Tuple[Counter, Counter]:
    """Tally ``label`` column values across the given annotation CSVs.

    Args:
        files: Annotation CSV paths to scan.
        class_codes: Set of valid CPC codes (labels not in this set are
            collected separately as ``unknown``), or None to count every label.
        curation: Optional :class:`substrata.curation.CurationStore`; excluded
            points are not counted and relabelled ones count as their new label.
            Rows not included in training (:func:`included_in_training`) are
            not counted either.

    Returns:
        Tuple ``(counts, unknown)`` of Counters keyed by label/CPC code.
    """
    counts: Counter = Counter()
    unknown: Counter = Counter()
    for path in files:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if settings.TRAIN_LABEL_COLUMN not in (reader.fieldnames or []):
                continue
            for row in reader:
                if not included_in_training(row):
                    continue
                if curation is not None:
                    row, _action = curation.apply(row)
                    if row is None:
                        continue
                label = (row.get(settings.TRAIN_LABEL_COLUMN) or "").strip()
                if not label:
                    continue
                if class_codes is None or label in class_codes:
                    counts[label] += 1
                else:
                    unknown[label] += 1
    return counts, unknown


def subtree_totals(
    children: Dict, roots: List[str], direct: Dict
) -> Dict[str, int]:
    """Aggregate counts up the tree (``total = direct + sum of children``)."""
    total: Dict[str, int] = {}

    def walk(code: str) -> int:
        t = direct.get(code, 0)
        for child in children.get(code, []):
            t += walk(child)
        total[code] = t
        return t

    for root in roots:
        walk(root)
    return total


def _is_bold(
    has_visible_kids: bool, is_root: bool, direct_count: int,
    total_count: int, min_count: int, tips_only: bool,
) -> bool:
    """Whether a node is bolded (i.e. used as a training label).

    Shared by :func:`render` and :func:`get_training_labels` so the displayed
    tree and the training-label set always agree. ``min_count`` controls only
    bolding, not visibility - sub-threshold entries are still shown, just not
    bolded.

    A node is bolded when it is a *tip* (no visible subcategories and not a
    bare root-level category) whose aggregated count reaches ``min_count``,
    or - unless ``tips_only`` - a *heavy parent* (has visible children and its
    own direct count reaches ``min_count``). Both use ``>=``, as ``--min-count``
    documents (parents used ``>`` before 2026-11).
    """
    is_tip = not has_visible_kids and not is_root
    is_tip_bold = is_tip and total_count >= min_count
    is_heavy_parent = (
        has_visible_kids and direct_count >= min_count and not tips_only
    )
    return is_tip_bold or is_heavy_parent


def _node_is_bold(
    node_label: str, has_visible_kids: bool, is_root: bool, direct_count: int,
    total_count: int, min_count: int, tips_only: bool,
    include_labels: Optional[Set[str]],
) -> bool:
    """Bolding decision for one node.

    When ``include_labels`` is given, a node is bolded iff its label is in that
    set (an explicit override of the count-based rules); otherwise the
    :func:`_is_bold` tip/heavy-parent rule applies.
    """
    if include_labels is not None:
        return node_label in include_labels
    return _is_bold(
        has_visible_kids, is_root, direct_count, total_count, min_count, tips_only
    )


def render(
    nodes: Dict, children: Dict, roots: List[str], direct: Dict, total: Dict,
    lines: List[str], min_count: int = 1, tips_only: bool = False,
    include_labels: Optional[Set[str]] = None,
) -> None:
    """Append the CATAMI tree to ``lines``.

    All nodes with at least ``settings.TRAIN_MIN_VISIBLE_COUNT`` occurrences are
    shown. Which are bolded (i.e. training labels) is decided by
    :func:`_node_is_bold`: by the ``min_count`` tip/heavy-parent rule, or - when
    ``include_labels`` is given - exactly the labels in that set.
    """
    vis = settings.TRAIN_MIN_VISIBLE_COUNT

    def walk(code, prefix, is_last, is_root=False):
        if total.get(code, 0) < vis:
            return
        node = nodes[code]
        connector = "└── " if is_last else "├── "
        d = direct.get(code, 0)
        t = total.get(code, 0)

        kids = [c for c in children.get(code, []) if total.get(c, 0) >= vis]
        kids.sort(key=lambda c: (-total.get(c, 0), nodes[c]["name"]))

        # Show the subtree total; add the node's own direct count if it also
        # has visible children that contributed.
        if kids:
            count_str = f"{t}" + (f" (self {d})" if d else "")
        else:
            count_str = f"{t}"
        label = node["cpc"] or code
        text = f"{node['name']} [{label}]: {count_str}"
        if _node_is_bold(
            label, bool(kids), is_root, d, t, min_count, tips_only, include_labels
        ):
            text = f"{settings.TRAIN_BOLD}{text}{settings.TRAIN_RESET}"
        lines.append(f"{prefix}{connector}{text}")

        new_prefix = prefix + ("    " if is_last else "│   ")
        for i, child in enumerate(kids):
            walk(child, new_prefix, i == len(kids) - 1)

    visible_roots = [r for r in roots if total.get(r, 0) >= vis]
    visible_roots.sort(key=lambda c: (-total.get(c, 0), nodes[c]["name"]))
    for i, root in enumerate(visible_roots):
        walk(root, "", i == len(visible_roots) - 1, is_root=True)


def get_training_labels(
    nodes: Dict, children: Dict, roots: List[str], direct: Dict, total: Dict,
    min_count: int = 1, tips_only: bool = False,
    include_labels: Optional[Set[str]] = None,
) -> Set[str]:
    """Return the labels of exactly the entries :func:`render` bolds.

    Walks the same visible tree as :func:`render` and collects the CPC code
    (falling back to the species code) of every bolded node. When
    ``include_labels`` is given, the result is that set restricted to labels
    that actually appear in the tree, so the caller can detect (and reject) any
    requested category that is absent.
    """
    labels: Set[str] = set()
    vis = settings.TRAIN_MIN_VISIBLE_COUNT

    def walk(code, is_root=False):
        if total.get(code, 0) < vis:
            return
        kids = [c for c in children.get(code, []) if total.get(c, 0) >= vis]
        d = direct.get(code, 0)
        t = total.get(code, 0)
        label = nodes[code]["cpc"] or code
        if _node_is_bold(
            label, bool(kids), is_root, d, t, min_count, tips_only, include_labels
        ):
            labels.add(label)
        for child in kids:
            walk(child)

    for root in roots:
        if total.get(root, 0) >= vis:
            walk(root, is_root=True)
    return labels


def get_label_collapse_map(
    nodes: Dict, children: Dict, roots: List[str], direct: Dict, total: Dict,
    min_count: int = 1, tips_only: bool = False,
    include_labels: Optional[Set[str]] = None, collapse: bool = False,
) -> Dict[str, str]:
    """Map each visible label to the training class it collapses into.

    Walks the same visible tree as :func:`render`/:func:`get_training_labels`,
    carrying the nearest *bolded* ancestor down each branch. Keys and values are
    CPC codes (the raw ``label`` values, which are also the crop folder names).

    A bolded node always maps to itself (it is its own training class). A
    *non-bolded* visible node is, by default, excluded (omitted from the map).
    When ``collapse`` is True it instead folds into its nearest bolded ancestor
    (if any) - so e.g. with ``include_labels={'MAF'}`` and ``collapse=True`` the
    descendants ``MAFG``/``MAF_T`` are trained as ``MAF``; without ``collapse``
    only ``MAF`` itself is trained and its descendants are excluded.

    Args:
        nodes, children, roots, direct, total: Label-tree structures from
            :func:`load_classes` / :func:`subtree_totals`.
        min_count: Bolding threshold (see :func:`_is_bold`).
        tips_only: Only bold tip entries (not heavy parents).
        include_labels: Explicit bolded set; when given it overrides the
            count-based rules (see :func:`_node_is_bold`).
        collapse: Fold non-bolded descendants into their nearest bolded
            ancestor instead of excluding them.

    Returns:
        Mapping ``raw_label -> training_class`` for the non-excluded labels.
    """
    mapping: Dict[str, str] = {}
    vis = settings.TRAIN_MIN_VISIBLE_COUNT

    def walk(code, nearest_bold: Optional[str], is_root=False):
        if total.get(code, 0) < vis:
            return
        kids = [c for c in children.get(code, []) if total.get(c, 0) >= vis]
        d = direct.get(code, 0)
        t = total.get(code, 0)
        label = nodes[code]["cpc"] or code
        if _node_is_bold(
            label, bool(kids), is_root, d, t, min_count, tips_only, include_labels
        ):
            nearest_bold = label
            mapping[label] = label
        elif collapse and nearest_bold is not None:
            mapping[label] = nearest_bold
        for child in kids:
            walk(child, nearest_bold)

    for root in roots:
        if total.get(root, 0) >= vis:
            walk(root, None, is_root=True)
    return mapping


def build_label_tree(
    classes_path: str, csv_files: List[str], min_count: int = 1,
    tips_only: bool = False, include_labels: Optional[Set[str]] = None,
    collapse: bool = False, curation: Any = None,
) -> Tuple[List[str], Set[str], Counter, Counter, Dict[str, str]]:
    """Render the CATAMI label tree and derive the training-label set.

    Combines :func:`load_classes`, :func:`count_labels`, :func:`subtree_totals`,
    :func:`render` and :func:`get_training_labels` into one call.

    Args:
        classes_path: Path to the classes CSV.
        csv_files: Annotation CSV paths to count labels across.
        min_count: Bold (i.e. select as a training label) only entries whose
            count reaches this; lower-count entries are still shown, unbolded.
        tips_only: Only bold tip entries (not heavy parents).
        include_labels: Explicit set of labels to bold/train on. When given it
            overrides ``min_count``/``tips_only``; the returned training-label
            set is this restricted to labels present in the tree, so the caller
            can detect any requested category that is absent.
        collapse: Fold non-selected descendants into their nearest selected
            ancestor in the collapse map instead of excluding them (see
            :func:`get_label_collapse_map`).

    Returns:
        Tuple ``(lines, training_labels, counts, unknown, collapse_map)`` where
        ``lines`` is the rendered tree (with ANSI bold styling),
        ``training_labels`` is the set of bolded CPC codes, ``counts`` maps CPC
        code -> count, ``unknown`` maps unrecognised label -> count, and
        ``collapse_map`` (see :func:`get_label_collapse_map`) maps each
        non-excluded raw label to the training class it collapses into.
    """
    nodes, children, roots = load_classes(classes_path)
    cpc_to_code = {n["cpc"]: code for code, n in nodes.items() if n["cpc"]}

    counts, unknown = count_labels(csv_files, set(cpc_to_code), curation)

    direct: Counter = Counter()
    for cpc, n in counts.items():
        direct[cpc_to_code[cpc]] += n

    total = subtree_totals(children, roots, direct)

    lines: List[str] = []
    lines.append(f"Scanned {len(csv_files)} CSV file(s).")
    lines.append(f"Total annotations counted: {sum(counts.values())}")
    lines.append(f"Distinct labels found: {len(counts)}")
    lines.append("")
    if include_labels is not None:
        lines.append(
            "Label occurrences on the CATAMI hierarchy "
            "(bolded = --include-classes categories, used for training):"
        )
    elif min_count > 1:
        lines.append(
            "Label occurrences on the CATAMI hierarchy "
            f"(bolded = count >= {min_count}, used for training):"
        )
    else:
        lines.append("Label occurrences on the CATAMI hierarchy:")
    lines.append("")
    render(
        nodes, children, roots, direct, total, lines, min_count, tips_only,
        include_labels=include_labels,
    )

    if unknown:
        lines.append("")
        lines.append("Labels not found in classes.csv (not shown in tree):")
        for label, n in unknown.most_common():
            lines.append(f"  {label}: {n}")

    training_labels = get_training_labels(
        nodes, children, roots, direct, total, min_count, tips_only,
        include_labels=include_labels,
    )
    collapse_map = get_label_collapse_map(
        nodes, children, roots, direct, total, min_count, tips_only,
        include_labels=include_labels, collapse=collapse,
    )
    return lines, training_labels, counts, unknown, collapse_map


def build_flat_labels(
    csv_files: List[str], min_count: int = 1,
    include_labels: Optional[Set[str]] = None,
    exclude_labels: Optional[Set[str]] = None, curation: Any = None,
) -> Tuple[List[str], Set[str], Counter, Counter, Dict[str, str]]:
    """Flat (non-hierarchical) counterpart of :func:`build_label_tree`.

    Used when no classes file is available: every label found in the CSVs is
    listed by count, and labels are selected by ``min_count`` (or exactly
    ``include_labels``) without any hierarchy or collapsing.

    Args:
        csv_files: Annotation CSV paths to count labels across.
        min_count: Select labels whose count reaches this.
        include_labels: Explicit set of labels to train on; overrides
            ``min_count`` (restricted to labels present).
        exclude_labels: Labels to drop entirely (e.g. "unclear" codes).

    Returns:
        Same tuple as :func:`build_label_tree`, with an empty ``unknown`` and
        an identity ``collapse_map`` over the selected labels.
    """
    counts, unknown = count_labels(csv_files, None, curation)
    for label in exclude_labels or ():
        counts.pop(label, None)
    if include_labels is not None:
        training_labels = set(include_labels) & set(counts)
    else:
        training_labels = {lab for lab, n in counts.items() if n >= min_count}

    lines: List[str] = [
        f"Scanned {len(csv_files)} CSV file(s).",
        f"Total annotations counted: {sum(counts.values())}",
        f"Distinct labels found: {len(counts)}",
        "",
        "Label occurrences (no classes file; bolded = used for training):",
        "",
    ]
    for label, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        text = f"[{label}]: {n}"
        if label in training_labels:
            text = f"{settings.TRAIN_BOLD}{text}{settings.TRAIN_RESET}"
        lines.append(f"  {text}")

    collapse_map = {lab: lab for lab in training_labels}
    return lines, training_labels, counts, unknown, collapse_map


# ---------------------------------------------------------------------------
# Label map (selection + hierarchical collapse), decoupled from crops
# ---------------------------------------------------------------------------
#
# Crops are generated for every *visible* raw label (folder named by the raw
# label), independent of which categories are trained. Which labels are trained
# and how they collapse lives in an editable CSV (``label,count,training_class``)
# so changing the considered categories only re-reads this file and never
# regenerates crops. A blank ``training_class`` means the label is excluded from
# training. The file is seeded from the label tree (:func:`get_label_collapse_map`);
# the CLI re-seeds it from the current selection flags by default, or preserves
# hand edits and only appends new labels under ``--keep-map``
# (:func:`merge_label_map`).

_LABEL_MAP_COLUMNS = ("label", "count", "training_class")


def write_label_map(
    path: str, labels: Set[str], counts: Counter, collapse_map: Dict[str, str],
) -> None:
    """Write a fresh ``label,count,training_class`` map for ``labels``.

    One row per label in ``labels`` (sorted), with the seed ``training_class``
    taken from ``collapse_map`` (blank for any label not in it). Callers seed
    only the selected/training labels, so the file stays free of blank rows for
    excluded labels; a row can still be blanked by hand to drop that label. The
    ``count`` column is an informational hint for hand-editing.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _atomic_write(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_LABEL_MAP_COLUMNS)
        for label in sorted(labels):
            writer.writerow(
                [label, counts.get(label, 0), collapse_map.get(label, "")]
            )


def load_label_map(path: str) -> Dict[str, str]:
    """Read a label map, returning ``{raw_label: training_class}``.

    Rows with a blank ``training_class`` are treated as excluded and omitted, so
    the returned mapping contains only labels that participate in training.
    """
    mapping: Dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            label = (row.get("label") or "").strip()
            training_class = (row.get("training_class") or "").strip()
            if label and training_class:
                mapping[label] = training_class
    return mapping


def merge_label_map(
    path: str, labels: Set[str], counts: Counter, collapse_map: Dict[str, str],
    reseed: bool = False,
) -> Dict[str, str]:
    """Seed or update the on-disk label map and return the active mapping.

    When the file does not exist (or ``reseed`` is True) it is written fresh
    from ``collapse_map``. Otherwise existing rows are preserved verbatim
    (keeping the user's hand edits) and only labels not already present are
    appended with their seed mapping - so newly added annotation CSVs surface
    their labels without clobbering prior edits.

    Args:
        path: Map CSV path.
        labels: Visible raw labels that should be represented.
        counts: Label -> count (for the informational ``count`` column).
        collapse_map: Seed ``raw_label -> training_class`` mapping.
        reseed: Overwrite any existing file from the seed mapping.

    Returns:
        The active ``{raw_label: training_class}`` mapping (excluded labels
        omitted), as read back from disk.
    """
    if reseed or not os.path.isfile(path):
        write_label_map(path, labels, counts, collapse_map)
        return load_label_map(path)

    with open(path, newline="") as f:
        existing_rows = list(csv.DictReader(f))
    known = {(r.get("label") or "").strip() for r in existing_rows}
    new_labels = sorted(lab for lab in labels if lab not in known)
    if new_labels:
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            for label in new_labels:
                writer.writerow(
                    [label, counts.get(label, 0), collapse_map.get(label, "")]
                )
        logger.info(
            "Added %d new label(s) to %s (existing edits preserved).",
            len(new_labels), path,
        )
    return load_label_map(path)


# ---------------------------------------------------------------------------
# Collation, path repair and crop generation
# ---------------------------------------------------------------------------


def model_name_from_filename(filename: str, pattern: str) -> str:
    """Derive a model name from an annotation filename and a glob pattern.

    The model name is the filename with the literal text following the ``*``
    in ``pattern`` stripped from its end. For ``pattern='*_slope_intercepts.csv'``
    and ``filename='ton_ko1_05m_20241005_slope_intercepts.csv'`` this returns
    ``'ton_ko1_05m_20241005'``.

    Args:
        filename: Annotation CSV filename (basename or path).
        pattern: Glob pattern with a single ``*`` wildcard.

    Returns:
        The derived model name.
    """
    base = os.path.basename(filename)
    suffix = pattern.split("*")[-1] if "*" in pattern else ""
    if suffix and base.endswith(suffix):
        return base[: -len(suffix)]
    return os.path.splitext(base)[0]


def convention_dir_for_model(model_path: str, model_name: str, last_folder: str) -> str:
    """Build the standard directory path for a model's image folder.

    Follows the ``site_location_depth_date`` naming convention, nesting by
    site_location / site_location_depth / model_name. For ``model_name=
    'ton_ko1_05m_20241005'`` and ``last_folder='ton_ko1_05m_20241005.photos'``
    this returns
    ``<model_path>/ton_ko1/ton_ko1_05m/ton_ko1_05m_20241005/<last_folder>``.

    Args:
        model_path: Base directory holding the model project folders.
        model_name: ``site_location_depth_date`` model name.
        last_folder: Final path component to preserve (e.g. ``<id>.photos``).

    Returns:
        The candidate directory path.
    """
    parts = model_name.split("_")
    # site_location = first two underscore-parts; +depth = first three.
    site_loc = "_".join(parts[:2]) if len(parts) >= 2 else model_name
    site_loc_depth = "_".join(parts[:3]) if len(parts) >= 3 else model_name
    return os.path.join(
        model_path, site_loc, site_loc_depth, model_name, last_folder
    )


def resolve_cam_dirs(
    cam_dirs: Set[str], model_path: str, model_name: str,
    prompt: bool = True,
) -> Dict[str, str]:
    """Resolve (and if needed remap) camera image directories.

    For each directory in ``cam_dirs`` that exists, it maps to itself. For a
    missing directory, tries the standard convention path
    (:func:`convention_dir_for_model`) preserving the original final folder.
    If that also does not exist and ``prompt`` is True, asks the user for a
    substitution directory (the original final folder is appended to whatever
    base the user supplies, preserving the final-folder + filename layout).

    Args:
        cam_dirs: Unique directories referenced by ``cam_filepath`` entries.
        model_path: Base directory for convention-based fallback.
        model_name: Model name used to build the convention path.
        prompt: Whether to interactively prompt for unresolved directories.

    Returns:
        Mapping ``old_dir -> new_dir`` for every input directory.

    Raises:
        FileNotFoundError: If a directory cannot be resolved and ``prompt`` is
            False (or the user provides no substitution).
    """
    mapping: Dict[str, str] = {}
    for old_dir in sorted(cam_dirs):
        if old_dir and os.path.isdir(old_dir):
            mapping[old_dir] = old_dir
            continue
        last_folder = os.path.basename(old_dir.rstrip("/")) if old_dir else ""
        candidate = convention_dir_for_model(model_path, model_name, last_folder)
        if os.path.isdir(candidate):
            logger.info("Remapped missing dir %s -> %s", old_dir, candidate)
            mapping[old_dir] = candidate
            continue
        if not prompt:
            raise FileNotFoundError(
                f"Camera directory not found and no fallback exists: {old_dir!r} "
                f"(tried convention path {candidate!r})."
            )
        print(
            f"\nCamera directory not found:\n  {old_dir}\n"
            f"Convention fallback also missing:\n  {candidate}"
        )
        sub = input(
            "Enter a substitution base directory (the final folder "
            f"{last_folder!r} will be appended), or blank to abort: "
        ).strip()
        if not sub:
            raise FileNotFoundError(
                f"No substitution provided for missing directory {old_dir!r}."
            )
        new_dir = os.path.join(sub, last_folder)
        if not os.path.isdir(new_dir):
            print(f"Warning: substituted directory does not exist: {new_dir}")
        mapping[old_dir] = new_dir
    return mapping


def confidence_passes(
    raw: str, min_conf: float, strict: bool = False,
) -> bool:
    """Return whether a ``label_conf`` value clears the ``min_conf`` threshold.

    An empty, non-numeric or non-finite (``nan``, ``inf``) ``label_conf`` is
    *included by default*; with ``strict`` it is instead treated as ``0`` and
    so excluded whenever ``min_conf`` is above zero.

    Args:
        raw: The raw ``label_conf`` cell (may be empty/None).
        min_conf: Minimum confidence to keep.
        strict: Treat an empty/non-numeric confidence as ``0`` rather than
            keeping it.

    Returns:
        True if the annotation should be kept.
    """
    raw = (raw or "").strip()
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value):
        # An empty, non-numeric or non-finite confidence: no value.
        return min_conf <= 0 if strict else True
    return value >= min_conf


def collate_training_annotations(
    csv_files: List[str], pattern: str, keep_labels: Set[str],
    output_path: str, model_path: str, prompt: bool = True,
    min_conf: Optional[float] = None, conf_strict: bool = False,
    curation: Any = None, curation_stats: Optional[Counter] = None,
    skipped: Optional[Counter] = None, split_by: str = settings.TRAIN_SPLIT_BY,
    test_files: Optional[List[str]] = None,
) -> Tuple[int, int, int]:
    """Write a consolidated training annotations CSV.

    Keeps every row whose ``label`` is in ``keep_labels`` (the *visible* labels,
    not just the trained ones - selection/collapse is applied later via the
    label map), rewrites ``cam_filepath`` directories via
    :func:`resolve_cam_dirs`, prefixes integer-only ``id`` values with the model
    name, and drops rows lacking the camera fields needed to make a crop.

    When ``min_conf`` is given, rows whose ``label_conf`` is below it are
    dropped first; an empty ``label_conf`` is kept by default (or treated as
    ``0`` when ``conf_strict`` is set). See :func:`confidence_passes`.

    Args:
        csv_files: Annotation CSV paths.
        pattern: Glob pattern used to derive the per-file model name.
        keep_labels: CPC codes to keep (typically the visible labels).
        output_path: Destination CSV path.
        model_path: Base directory for camera-directory fallback.
        prompt: Whether to prompt for unresolved camera directories.
        min_conf: If set, minimum ``label_conf`` to keep a row.
        conf_strict: Treat an empty ``label_conf`` as ``0`` (excluded when
            ``min_conf`` > 0) instead of keeping it.
        curation: Optional :class:`substrata.curation.CurationStore` applied
            first (excluded points dropped, relabelled ones take their new
            label); a curated label is kept whatever its ``label_conf``, unless
            the decision has a confidence of its own (``min_conf`` then applies
            to that).
        curation_stats: Optional Counter filled with the decisions applied
            (``exclude`` / ``relabel`` / ``accept``).
        skipped: Optional Counter; ``not_in_training`` counts the rows left
            out by ``settings.TRAIN_INCLUDE_COLUMN``
            (:func:`included_in_training`).
        split_by: How points are grouped into the train/validation/test split
            (the ``split_key`` column, see :func:`row_split_key`): ``"photo"``
            (default; all points of a photo share a split, so neighbouring
            points of one photo never sit on both sides), ``"plot"`` (all
            points of an annotation file's plot) or ``"point"`` (each point on
            its own: the behaviour before 2026-11, to reproduce older runs).
        test_files: Annotation CSVs (among ``csv_files``) whose points form the
            test split; the others are all training points. The CSV then gets
            the ``settings.TRAIN_SPLIT_COLUMN`` column, which fixes each point's
            split (an external test set, e.g. another site). None: the usual
            split by ``split_key``.

    Returns:
        Tuple ``(n_written, n_dropped_missing_cam, n_dropped_low_conf)``.
    """
    test_set = {os.path.abspath(p) for p in (test_files or [])}
    if split_by not in settings.TRAIN_SPLIT_BY_CHOICES:
        raise ValueError(f"split_by must be one of "
                         f"{settings.TRAIN_SPLIT_BY_CHOICES}, not {split_by!r}")
    # First pass: collect kept rows and the unique camera directories per file.
    kept: List[Dict[str, str]] = []
    dir_mapping: Dict[str, str] = {}
    n_dropped_conf = 0
    from substrata import sidecars  # lazy (light; avoids an import cycle)

    for path in csv_files:
        model_name = model_name_from_filename(path, pattern)
        file_dirs: Set[str] = set()
        rows: List[Dict[str, str]] = []
        # a set of another camera (its sidecar `domain`, e.g. an image set of AUV frames): its points are
        # standardised with that camera's statistics in training, as curate pools' points are
        set_domain = str((sidecars.read_annotation_sidecar(path) or {}).get("domain") or "").strip()
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not included_in_training(row):
                    if skipped is not None:
                        skipped["not_in_training"] += 1
                    continue
                action = curated_conf = None
                if curation is not None:
                    curated_conf = curation.confidence(row)
                    row, action = curation.apply(row)
                    if curation_stats is not None and action:
                        curation_stats[action] += 1
                    if row is None:
                        continue
                label = (row.get("label") or "").strip()
                if label not in keep_labels:
                    continue
                # a curated label skips the threshold, unless the reviewer
                # gave it a confidence
                checked = min_conf is not None and (
                    action is None or curated_conf is not None)
                conf = (row.get("label_conf") if curated_conf is None
                        else str(curated_conf))
                if checked and not confidence_passes(conf, min_conf, conf_strict):
                    n_dropped_conf += 1
                    continue
                cam_fp = (row.get("cam_filepath") or "").strip()
                if cam_fp:
                    file_dirs.add(os.path.dirname(cam_fp))
                if set_domain and not (row.get("domain") or "").strip():
                    row["domain"] = set_domain
                row["_model_name"] = model_name
                row["_split_name"] = ("test" if os.path.abspath(path) in test_set else "train") if test_set else ""
                rows.append(row)
        # Resolve this file's directories (per-model convention fallback).
        file_map = resolve_cam_dirs(file_dirs, model_path, model_name, prompt)
        dir_mapping.update(file_map)
        kept.extend(rows)

    n_written = 0
    n_dropped = 0
    with _atomic_write(output_path, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(list(settings.TRAIN_ANN_COLUMNS) + ([settings.TRAIN_SPLIT_COLUMN] if test_set else []))
        for row in kept:
            cam_fp = (row.get("cam_filepath") or "").strip()
            cam_x = (row.get("cam_x") or "").strip()
            cam_y = (row.get("cam_y") or "").strip()
            if not cam_fp or not cam_x or not cam_y:
                n_dropped += 1
                continue
            old_dir = os.path.dirname(cam_fp)
            new_dir = dir_mapping.get(old_dir, old_dir)
            new_fp = os.path.join(new_dir, os.path.basename(cam_fp))

            ann_id = (row.get("id") or "").strip()
            if ann_id.isdigit():
                ann_id = f"{row['_model_name']}_{ann_id}"

            writer.writerow([
                ann_id,
                row.get("orig_x", ""),
                row.get("orig_y", ""),
                row.get("orig_z", ""),
                row.get("label", ""),
                row.get("label_conf", ""),
                row.get("world_x", ""),
                row.get("world_y", ""),
                row.get("world_z", ""),
                new_fp,
                cam_x,
                cam_y,
                row.get("depth", ""),
                row_split_key(row, split_by, new_fp),
                row.get("cam_gsd_mm", ""),
                row.get("domain", ""),
            ] + ([row["_split_name"]] if test_set else []))
            n_written += 1
    return n_written, n_dropped, n_dropped_conf


def row_split_key(
    row: Dict[str, Any], split_by: str = settings.TRAIN_SPLIT_BY,
    cam_filepath: Optional[str] = None,
) -> str:
    """The ``split_key`` of a collated training row (see :func:`split_for_id`).

    ``"photo"``: the row's own ``split_key`` (CoralNet points and pool points
    already carry their image), else the photo's file stem. ``"plot"``: the
    plot (model) name of the row's annotation file (``_model_name``), else its
    photo. ``"point"``: the row's own ``split_key`` or empty (the point id
    decides, as before 2026-11).

    Args:
        row: Annotation row (``split_key``, ``cam_filepath``, ``_model_name``).
        split_by: ``"photo"``, ``"plot"`` or ``"point"``.
        cam_filepath: The (remapped) photo path; default the row's.
    """
    own = (row.get("split_key") or "").strip()
    if split_by == "point":
        return own
    photo = os.path.splitext(os.path.basename(
        (cam_filepath or row.get("cam_filepath") or "").strip()))[0]
    if split_by == "plot":
        return (row.get("_model_name") or "").strip() or own or photo
    return own or photo


# ---------------------------------------------------------------------------
# CoralNet-style (image-only) point annotations
# ---------------------------------------------------------------------------
#
# A CoralNet export lists points per image (``Name,Row,Column,Label code``)
# without any 3-D information. Each export is converted into a standard
# training annotations CSV (``settings.TRAIN_ANN_COLUMNS``) so the rest of the
# training pipeline is shared; ``split_key`` is the image, so the points of one
# image never straddle train/validation/test.


def index_image_dir(image_dir: str) -> Dict[str, Dict[str, str]]:
    """Index the images under ``image_dir`` per candidate folder.

    Args:
        image_dir: Root directory holding the images, either directly or in
            one subfolder per dataset (searched recursively).

    Returns:
        Mapping ``folder -> {basename: path}`` for ``image_dir`` itself (all
        images below it) and for each of its direct subfolders.
    """
    image_dir = os.path.abspath(image_dir)
    index: Dict[str, Dict[str, str]] = {image_dir: {}}
    for root, _dirs, files in os.walk(image_dir):
        rel = os.path.relpath(root, image_dir)
        top = None if rel == "." else os.path.join(image_dir, rel.split(os.sep)[0])
        for name in files:
            if not name.lower().endswith(settings.CORALNET_IMAGE_EXTS):
                continue
            path = os.path.join(root, name)
            index[image_dir].setdefault(name, path)
            if top is not None:
                index.setdefault(top, {}).setdefault(name, path)
    return index


def link_image_dir(
    names: Set[str], image_index: Dict[str, Dict[str, str]],
) -> Tuple[Optional[str], Dict[str, str], int]:
    """Pick the indexed folder that holds most of the given image names.

    Ties favour a subfolder over the root, so datasets whose images share
    filenames resolve to their own folder.

    Args:
        names: Image filenames referenced by one annotations CSV.
        image_index: Output of :func:`index_image_dir` (root listed first).

    Returns:
        Tuple ``(folder, {basename: path}, n_found)``; ``folder`` is None when
        none of the names are found.
    """
    best, best_n = None, 0
    for folder, files in image_index.items():
        n_found = len(names.intersection(files))
        if n_found > best_n or (n_found and n_found == best_n):
            best, best_n = folder, n_found
    if best is None:
        return None, {}, 0
    return best, image_index[best], best_n


@_renamed_kwargs(out_path="output_path")
def convert_coralnet_csv(
    csv_path: str, image_index: Dict[str, Dict[str, str]], output_path: str,
    include_column: bool = False,
) -> Dict[str, Any]:
    """Convert a CoralNet point export into a training annotations CSV.

    Reads ``Name`` (image filename), ``Row`` (pixel y), ``Column`` (pixel x)
    and ``Label code`` (or ``Label`` in older exports). Points on images that
    cannot be found are dropped.

    Args:
        csv_path: CoralNet annotations export.
        image_index: Output of :func:`index_image_dir`.
        output_path: Destination CSV (``settings.TRAIN_ANN_COLUMNS``).
        include_column: Also write ``settings.TRAIN_INCLUDE_COLUMN`` (True for
            every row), as an annotation set to edit from then on.

    Returns:
        Dict with ``folder`` (linked image folder), ``n_points``, ``n_written``,
        ``n_images``/``n_images_found`` and ``n_missing`` (points dropped).

    Raises:
        ValueError: If the CSV lacks the CoralNet columns.
    """
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        label_col = next(
            (c for c in settings.CORALNET_LABEL_COLUMNS if c in fields), None
        )
        if label_col is None or not {"Name", "Row", "Column"} <= set(fields):
            raise ValueError(
                f"{csv_path} is not a CoralNet export (needs Name, Row, Column "
                f"and one of {settings.CORALNET_LABEL_COLUMNS}); got {fields}"
            )
        rows = list(reader)

    names = {(row.get("Name") or "").strip() for row in rows} - {""}
    folder, files, n_images_found = link_image_dir(names, image_index)
    csv_stem = os.path.splitext(os.path.basename(csv_path))[0]
    # No 3-D position: NaN coords (as for image-only points elsewhere)
    blank = {col: "" for col in settings.TRAIN_ANN_COLUMNS}
    for axis in "xyz":
        blank[f"orig_{axis}"] = blank[f"world_{axis}"] = "nan"
    columns = list(settings.TRAIN_ANN_COLUMNS)
    if include_column:
        columns.append(settings.TRAIN_INCLUDE_COLUMN)
        blank[settings.TRAIN_INCLUDE_COLUMN] = "True"
    n_written = 0
    with _atomic_write(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for i, row in enumerate(rows):
            name = (row.get("Name") or "").strip()
            label = (row.get(label_col) or "").strip()
            if not label or name not in files:
                continue
            writer.writerow({
                **blank,
                "id": f"{csv_stem}_{i}",
                "label": label,
                "cam_filepath": files[name],
                "cam_x": row["Column"].strip(),
                "cam_y": row["Row"].strip(),
                "split_key": os.path.splitext(name)[0],
            })
            n_written += 1
    return {
        "folder": folder,
        "n_points": len(rows),
        "n_written": n_written,
        "n_images": len(names),
        "n_images_found": n_images_found,
        "n_missing": sum(
            1 for row in rows if (row.get("Name") or "").strip() not in files
        ),
    }


def split_for_id(ann_id: str, split: Tuple[int, int, int]) -> int:
    """Deterministically assign an annotation id to a split.

    Args:
        ann_id: Annotation id.
        split: ``(train, validation, test)`` percentages summing to 100.

    Returns:
        ``0`` for train, ``1`` for validation, ``2`` for test.
    """
    h = int(hashlib.md5(ann_id.encode()).hexdigest(), 16) % 100
    if h < split[0]:
        return 0
    if h < split[0] + split[1]:
        return 1
    return 2


def crop_filename(ann_id: str, cam_filepath: str, cam_x: float, cam_y: float) -> str:
    """Build the encoded crop filename ``<id>_<camstem>_<x>_<y>.jpg``.

    Encoding the camera filename and integer pixel centre in the name means a
    changed annotation produces a different filename, so the stale old crop is
    detected and removed while the new one is generated.
    """
    cam_stem = os.path.splitext(os.path.basename(cam_filepath))[0]
    return f"{ann_id}_{cam_stem}_{int(round(cam_x))}_{int(round(cam_y))}.jpg"


def plan_crops(
    annotations_path: str, output_dir: str,
    split: Tuple[int, int, int] = settings.TRAIN_SPLIT,
    crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
) -> Dict[str, Dict[str, Any]]:
    """Compute the expected crop file for every annotation.

    Each annotation's split is drawn from its ``split_key`` (written by
    :func:`collate_training_annotations`; by default the photo), so rows
    sharing a ``split_key`` all land in the same split, avoiding
    train/validation leakage; rows without one are split by their ``id``.

    Args:
        annotations_path: Consolidated training annotations CSV.
        output_dir: Base output directory holding the crop folders.
        split: Train/validation/test percentages.
        crop_dirs: Folder names for the three splits.

    Returns:
        Mapping ``abs_crop_path -> {cam_filepath, cam_x, cam_y, label, id}``.
    """
    expected: Dict[str, Dict[str, Any]] = {}
    with open(annotations_path, newline="") as f:
        for row in csv.DictReader(f):
            ann_id = (row.get("id") or "").strip()
            label = (row.get("label") or "").strip()
            cam_fp = (row.get("cam_filepath") or "").strip()
            cam_x = (row.get("cam_x") or "").strip()
            cam_y = (row.get("cam_y") or "").strip()
            if not (ann_id and label and cam_fp and cam_x and cam_y):
                continue
            cx, cy = float(cam_x), float(cam_y)
            split_key = (row.get("split_key") or "").strip() or ann_id
            split_dir = crop_dirs[split_for_id(split_key, split)]
            fname = crop_filename(ann_id, cam_fp, cx, cy)
            abs_path = os.path.join(output_dir, split_dir, label, fname)
            expected[abs_path] = {
                "cam_filepath": cam_fp,
                "cam_x": cx,
                "cam_y": cy,
                "label": label,
                "id": ann_id,
            }
    return expected


def existing_crops(
    output_dir: str, crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
) -> Set[str]:
    """Return the set of existing crop image paths under the crop folders.

    Zero-byte files are treated as not present, so a previously botched (empty)
    crop is regenerated on the next sync rather than lingering.
    """
    found: Set[str] = set()
    for split_dir in crop_dirs:
        base = os.path.join(output_dir, split_dir)
        if not os.path.isdir(base):
            continue
        for root, _dirs, files in os.walk(base):
            for name in files:
                if not name.lower().endswith(settings.TRAIN_CROP_IMAGE_EXTS):
                    continue
                path = os.path.join(root, name)
                try:
                    if os.path.getsize(path) == 0:
                        continue
                except OSError:
                    continue
                found.add(path)
    return found


def _is_unreadable_image(path: str) -> bool:
    """Whether an image file is empty or cannot be decoded by PIL.

    Used to skip corrupt/zero-byte crops (e.g. produced from a truncated or
    0-byte source image) so they do not crash training/evaluation.
    """
    try:
        if os.path.getsize(path) == 0:
            return True
        with Image.open(path) as im:
            im.verify()
        return False
    except (OSError, ValueError):
        return True


def filter_readable_images(files: List[Any]) -> Tuple[List[Any], List[Any]]:
    """Partition image paths into (readable, unreadable).

    Args:
        files: Image file paths (str or path-like).

    Returns:
        Tuple ``(good, bad)`` preserving input order.
    """
    good: List[Any] = []
    bad: List[Any] = []
    for fp in tqdm(files, desc="Checking crops", unit="img"):
        if _is_unreadable_image(str(fp)):
            bad.append(fp)
        else:
            good.append(fp)
    return good, bad


@_renamed_kwargs(out_path="output_path")
def generate_crop(
    cam_filepath: str, cam_x: float, cam_y: float, crop_size: int, output_path: str
) -> bool:
    """Write a single square crop centred on ``(cam_x, cam_y)``.

    Args:
        cam_filepath: Source image path.
        cam_x: Crop centre x (pixels).
        cam_y: Crop centre y (pixels).
        crop_size: Square crop width/height (pixels).
        output_path: Destination JPEG path.

    Returns:
        True on success, False if the source image is missing/unreadable or
        the crop falls outside the image bounds.

    Note:
        Delegates the actual centred crop to
        :func:`substrata.imagecrops.get_crop_img` (the shared pixel-centred
        crop helper) rather than reimplementing the box maths here.
    """

    if not os.path.isfile(cam_filepath):
        logger.warning("Source image not found, skipping crop: %s", cam_filepath)
        return False
    try:
        if os.path.getsize(cam_filepath) == 0:
            logger.warning("Source image is empty, skipping crop: %s", cam_filepath)
            return False
    except OSError:
        return False
    try:
        crop = _get_crop_img(cam_filepath, cam_x, cam_y, crop_size, crop_size)
        crop = crop.convert("RGB")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        crop.save(output_path, "JPEG", quality=settings.TRAIN_CROP_JPEG_QUALITY)
    except (OSError, ValueError) as e:
        logger.warning("Could not crop %s: %s", cam_filepath, e)
        # Remove any partial/empty output so it is not treated as a valid crop.
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        return False
    return True


def stored_crop_size(output_dir: str, existing: Set[str]) -> Optional[int]:
    """The crop size of the existing crops in ``output_dir``, if known.

    Read from ``settings.TRAIN_CROPS_INFO_FILE``. Older crop folders have no
    such file; their size is then the largest side of a sample of the crops
    (crops at an image edge can be smaller).

    Args:
        output_dir: Base directory holding the crop folders.
        existing: The existing crop paths (see :func:`existing_crops`).

    Returns:
        The crop size in pixels, or None if there are no crops to tell.
    """
    info_path = os.path.join(output_dir, settings.TRAIN_CROPS_INFO_FILE)
    try:
        with open(info_path) as f:
            return int(json.load(f)["crop_size"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    size = None
    for path in sorted(existing)[:50]:
        try:
            with Image.open(path) as im:
                size = max(size or 0, *im.size)
        except OSError:
            continue
    return size


def _write_crop_size(output_dir: str, crop_size: int) -> None:
    """Record the crop size of the crop folders (see :func:`stored_crop_size`)."""
    os.makedirs(output_dir, exist_ok=True)
    with _atomic_write(os.path.join(output_dir, settings.TRAIN_CROPS_INFO_FILE), "w") as f:
        json.dump({"crop_size": int(crop_size)}, f)
        f.write("\n")


def sync_crops(
    annotations_path: str, output_dir: str, crop_size: int,
    split: Tuple[int, int, int] = settings.TRAIN_SPLIT,
    crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
    delete_stale: bool = True, prompt: bool = True,
    n_jobs: int = settings.TRAIN_CROP_JOBS,
) -> Dict[str, int]:
    """Incrementally regenerate crops to match the annotations.

    Deletes crops that no longer correspond to any annotation (after optional
    confirmation) and generates only the crops not already present. Crop
    generation runs in parallel (each crop is independent and writes its own
    file). Crop filenames do not include the size, so when ``crop_size``
    differs from that of the existing crops (:func:`stored_crop_size`) all of
    them are replaced; declining that deletion aborts, as a mixed-size set
    would be trained on silently.

    Args:
        annotations_path: Consolidated training annotations CSV.
        output_dir: Base output directory.
        crop_size: Square crop size in pixels.
        split: Train/validation/test percentages.
        crop_dirs: Folder names for the three splits.
        delete_stale: Whether to remove redundant crops.
        prompt: Whether to confirm deletion interactively.
        n_jobs: Parallel workers for crop generation (-1 = all cores).

    Returns:
        Stats dict with ``generated``, ``skipped_existing``, ``deleted``,
        ``failed`` counts.
    """
    expected = plan_crops(annotations_path, output_dir, split, crop_dirs)
    existing = existing_crops(output_dir, crop_dirs)
    old_size = stored_crop_size(output_dir, existing) if existing else None
    resized = old_size is not None and old_size != crop_size

    stale = sorted(existing if resized else existing - set(expected))
    deleted = 0
    removed_dirs = 0
    if stale and (delete_stale or resized):
        if resized:
            print(
                f"\nThe crop size changed from {old_size} to {crop_size} px: all "
                f"{len(stale)} existing crop(s) are replaced."
            )
        else:
            print(
                f"\n{len(stale)} redundant crop(s) no longer match any annotation."
            )
        # Show a few examples before deleting: if the wrong output directory
        # was given, this surfaces it before any files are removed.
        n_preview = min(settings.TRAIN_DELETE_PREVIEW, len(stale))
        print(f"Examples of files that would be deleted (showing {n_preview}):")
        for p in stale[:n_preview]:
            print(f"  {p}")
        do_delete = True
        if prompt:
            ans = input(f"Delete {len(stale)} crop(s)? [y/N]: ").strip()
            do_delete = ans.lower() in ("y", "yes")
        if resized and not do_delete:
            raise SystemExit(
                f"Kept the {old_size} px crops; use another --output for "
                f"{crop_size} px crops, or --crop-size {old_size}."
            )
        if do_delete:
            for p in stale:
                try:
                    os.remove(p)
                    deleted += 1
                    existing.discard(p)
                except OSError as e:
                    logger.warning("Could not delete %s: %s", p, e)
            removed_dirs = _remove_empty_category_dirs(output_dir, crop_dirs)
    if resized and existing:
        raise SystemExit(
            f"{len(existing)} crop(s) of {old_size} px could not be deleted."
        )
    _write_crop_size(output_dir, crop_size)

    to_make = sorted(set(expected) - existing)
    generated = 0
    failed = 0
    if to_make:
        from joblib import Parallel, delayed

        from substrata.logging import tqdm_joblib

        # Threads (not processes): generate_crop is dominated by JPEG
        # decode/encode and disk I/O, which release the GIL, and a thread
        # backend avoids re-importing the heavy visualizations module (and
        # pickling args) per worker.
        with tqdm_joblib(
            tqdm(total=len(to_make), desc="Generating crops", unit="crop")
        ):
            results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(generate_crop)(
                    expected[p]["cam_filepath"], expected[p]["cam_x"],
                    expected[p]["cam_y"], crop_size, p,
                )
                for p in to_make
            )
        generated = sum(1 for r in results if r)
        failed = len(results) - generated

    return {
        "generated": generated,
        "skipped_existing": len(expected) - len(to_make),
        "deleted": deleted,
        "removed_dirs": removed_dirs,
        "failed": failed,
    }


def _remove_empty_category_dirs(
    output_dir: str, crop_dirs: Tuple[str, str, str],
) -> int:
    """Remove now-empty category subfolders under each split crop directory.

    After stale crops are deleted a label folder can be left empty (e.g. a
    category that no longer has any annotations); these are removed so the crop
    tree only contains categories that are actually present.

    Returns:
        Number of empty category directories removed.
    """
    removed = 0
    for split_dir in crop_dirs:
        base = os.path.join(output_dir, split_dir)
        if not os.path.isdir(base):
            continue
        for name in os.listdir(base):
            cat_dir = os.path.join(base, name)
            if os.path.isdir(cat_dir) and not os.listdir(cat_dir):
                try:
                    os.rmdir(cat_dir)
                    removed += 1
                except OSError as e:
                    logger.warning("Could not remove empty dir %s: %s", cat_dir, e)
    return removed


def training_crops_by_class(
    annotations_path: str, output_dir: str, label_map: Dict[str, str],
    max_per_class: int = settings.TRAIN_PDF_MAX_PER_CLASS,
    crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
) -> Dict[str, Tuple[int, List[Tuple[str, str, str, str]]]]:
    """The existing crops per training class, e.g. for inspecting the labels.

    Uses :func:`plan_crops` for the annotation id of each crop (it cannot be
    parsed from the filename) and collapses raw labels to training classes via
    ``label_map``; raw labels absent from the map are skipped, as in
    :func:`count_crops_by_class`. A class with more crops than
    ``max_per_class`` is sampled by a hash of the id, so reruns show the same
    crops.

    Args:
        annotations_path: Consolidated training annotations CSV.
        output_dir: Base directory holding the crop folders.
        label_map: ``raw_label -> training_class`` mapping.
        max_per_class: Crops kept per class (0 = all).
        crop_dirs: Folder names for the three splits.

    Returns:
        Mapping ``class -> (n_crops, [(path, id, raw_label, split_dir), ...])``,
        classes sorted by name and each list by raw label and id.
    """
    split_of = {
        os.path.normpath(os.path.join(output_dir, d)): d for d in crop_dirs
    }
    per_class: Dict[str, List[Tuple[str, str, str, str]]] = {}
    for path, info in plan_crops(
        annotations_path, output_dir, crop_dirs=crop_dirs
    ).items():
        cls = label_map.get(info["label"])
        if cls is None:
            continue
        try:
            if os.path.getsize(path) == 0:
                continue
        except OSError:
            continue
        split_dir = split_of.get(os.path.dirname(os.path.dirname(path)), "")
        per_class.setdefault(cls, []).append(
            (path, info["id"], info["label"], split_dir)
        )

    def _hash(item):
        return hashlib.md5(item[1].encode()).hexdigest()

    result = {}
    for cls in sorted(per_class):
        items = per_class[cls]
        shown = items
        if max_per_class and len(items) > max_per_class:
            shown = sorted(items, key=_hash)[:max_per_class]
        result[cls] = (len(items), sorted(shown, key=lambda i: (i[2], i[1])))
    return result


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def count_crops_by_class(
    output_dir: str, label_map: Dict[str, str],
    crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
) -> Dict[str, Counter]:
    """Tally crops per training class for each split.

    Walks the crop split folders (named by the raw label), collapses each raw
    label to its training class via ``label_map`` (raw labels absent from the
    map are skipped, matching what training/evaluation use), and counts non-
    empty image files.

    Args:
        output_dir: Base directory holding the crop folders.
        label_map: ``raw_label -> training_class`` mapping.
        crop_dirs: Folder names for the three splits.

    Returns:
        Mapping ``split_dir -> Counter(training_class -> count)``.
    """
    result: Dict[str, Counter] = {split: Counter() for split in crop_dirs}
    for split in crop_dirs:
        base = os.path.join(output_dir, split)
        if not os.path.isdir(base):
            continue
        for raw_label in os.listdir(base):
            cls = label_map.get(raw_label)
            if cls is None:
                continue
            cat_dir = os.path.join(base, raw_label)
            if not os.path.isdir(cat_dir):
                continue
            for name in os.listdir(cat_dir):
                if not name.lower().endswith(settings.TRAIN_CROP_IMAGE_EXTS):
                    continue
                path = os.path.join(cat_dir, name)
                try:
                    if os.path.getsize(path) == 0:
                        continue
                except OSError:
                    continue
                result[split][cls] += 1
    return result


def final_metrics_from_learner(learn: Any) -> Dict[str, Any]:
    """Best-effort extraction of the last-epoch metrics from a fastai learner.

    Reads ``learn.recorder`` defensively (no fastai import needed) and returns a
    ``{metric_name: value}`` dict for the final epoch, or ``{}`` if unavailable.
    """
    out: Dict[str, Any] = {}
    try:
        rec = learn.recorder
        names = [
            n for n in getattr(rec, "metric_names", []) if n not in ("epoch", "time")
        ]
        values = list(getattr(rec, "values", []) or [])
        if names and values:
            for name, val in zip(names, values[-1]):
                try:
                    out[name] = round(float(val), 4)
                except (TypeError, ValueError):
                    out[name] = val
    except Exception:  # noqa: BLE001 - summary is best-effort, never fatal
        return {}
    return out


@_renamed_kwargs(pdf_path="output_path")
def write_training_summary_pdf(
    output_path: str, info: List[Tuple[str, Any]], counts_by_split: Dict[str, Counter],
    crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """Render a training-run summary to a multi-page PDF.

    See :func:`substrata.visualizations.save_training_summary_pdf`.
    """
    from substrata import visualizations  # lazy: figures only

    visualizations.save_training_summary_pdf(
        output_path, info, counts_by_split, crop_dirs=crop_dirs, metrics=metrics)


def _load_encoder_weights(model: Any, path: str) -> Any:
    """Load an encoder checkpoint (e.g. BenthicNet's ResNet-50) into a model.

    Accepts a plain state dict or a training checkpoint holding one under
    ``state_dict``/``model``; when the keys carry a ``backbone.``,
    ``encoder.`` or ``module.`` prefix, only those keys are used, with the
    prefix stripped. The classification head (``fc``) may be missing.

    Args:
        model: torchvision model to load the weights into.
        path: Checkpoint path.

    Returns:
        The model, with the encoder weights loaded.

    Raises:
        ValueError: If any non-head weight of the model is not in the file.
    """
    import torch  # lazy

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt))
    for prefix in ("backbone.", "encoder.", "module."):
        if any(k.startswith(prefix) for k in state):
            state = {
                k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)
            }
            break
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("fc.")]
    if missing:
        raise ValueError(
            f"{path} does not fit this architecture: {len(missing)} weight(s) "
            f"missing (e.g. {missing[:3]})"
        )
    logger.info(
        "Loaded encoder weights from %s (%d unused key(s))", path, len(unexpected)
    )
    return model


class PretrainedArch:
    """A torchvision architecture initialised from an encoder checkpoint.

    Used as the ``arch`` of a fastai ``vision_learner``: called by fastai to
    build the model (its ImageNet ``weights`` argument is ignored). A
    module-level class so that exported learners stay picklable.
    """

    def __init__(self, arch: str, weights_path: str) -> None:
        self.arch = arch
        self.weights_path = weights_path

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import torchvision  # lazy

        model = getattr(torchvision.models, self.arch)(weights=None)
        return _load_encoder_weights(model, self.weights_path)


def train_classifier(
    output_dir: str, model_path: str, label_map: Dict[str, str],
    arch: str = settings.TRAIN_DEFAULT_CROP_ARCH,
    epochs: int = settings.TRAIN_DEFAULT_EPOCHS,
    crop_dirs: Tuple[str, str, str] = settings.TRAIN_CROP_DIRS,
    pretrained_weights: Optional[str] = None,
    crop_size: Optional[int] = None,
    seed: Optional[int] = settings.TRAIN_SEED,
) -> Any:
    """Train a fastai image classifier on the generated crops.

    Builds a DataBlock over the training/validation crop folders (the test
    folder is excluded from items), fine-tunes the model, and exports the
    learner to ``model_path``. Crop folders are named by the *raw* label;
    ``label_map`` collapses each raw label into its training class (via
    ``get_y``) and crops whose raw label is excluded (absent from ``label_map``)
    are dropped from the items, so changing the considered categories needs only
    a different map - not regenerated crops.

    Args:
        output_dir: Base directory holding the crop folders.
        model_path: Destination ``.pkl`` path for the exported learner.
        label_map: ``raw_label -> training_class`` mapping (excluded labels
            absent); see :func:`get_label_collapse_map` / :func:`load_label_map`.
        arch: torchvision architecture name (e.g. ``resnet34``).
        epochs: Number of fine-tuning epochs.
        crop_dirs: Folder names for the three splits.
        pretrained_weights: Optional encoder checkpoint (e.g. BenthicNet's
            ResNet-50) to start from instead of the ImageNet weights; it must
            match ``arch``.
        crop_size: Crop size (px) of the training crops, stored on the
            exported learner so prediction and segmentation crop the same
            (see :func:`classifier_crop_size`).
        seed: Random seed of Python, NumPy and PyTorch (fastai ``set_seed``,
            with deterministic cuDNN) so a rerun trains the same model; None
            leaves the generators unseeded.

    Returns:
        The trained fastai Learner.
    """
    import torchvision  # lazy
    from fastai.vision.all import (
        DataBlock, ImageBlock, CategoryBlock, GrandparentSplitter,
        get_image_files, parent_label, vision_learner, accuracy, error_rate,
        Resize, set_seed,
    )

    if seed is not None:
        set_seed(int(seed), reproducible=True)

    train_name, valid_name, _test_name = crop_dirs

    def _items(path):
        # Only include train/validation folders; exclude the test folder.
        files = get_image_files(path, folders=[train_name, valid_name])
        # Drop crops whose raw label is excluded from training (not in the map).
        files = [f for f in files if parent_label(f) in label_map]
        # Drop empty/corrupt crops so a single bad image can't crash training.
        good, bad = filter_readable_images(list(files))
        if bad:
            logger.warning(
                "Ignoring %d empty/unreadable crop image(s) during training.",
                len(bad),
            )
            print(f"Ignored {len(bad)} empty/unreadable crop image(s).")
        return good

    def _get_y(o):
        # Collapse the raw-label folder name into its training class.
        return label_map[parent_label(o)]

    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_items=_items,
        get_y=_get_y,
        splitter=GrandparentSplitter(
            train_name=train_name, valid_name=valid_name
        ),
        item_tfms=Resize(settings.TRAIN_IMAGE_SIZE),
    )
    dls = dblock.dataloaders(output_dir)

    arch_fn = getattr(torchvision.models, arch)
    if pretrained_weights:
        from fastai.vision.all import model_meta

        # Same body cut, layer groups and (ImageNet) input normalisation as
        # the plain torchvision arch, but other starting weights
        custom = PretrainedArch(arch, pretrained_weights)
        model_meta[custom] = model_meta[arch_fn]
        arch_fn = custom
    learn = vision_learner(dls, arch_fn, metrics=[accuracy, error_rate])
    learn.fine_tune(epochs)
    if crop_size:
        setattr(learn, settings.CLASSIFIER_CROP_SIZE_ATTR, int(crop_size))
    learn.export(model_path)
    logger.info("Exported trained learner to %s", model_path)
    return learn


def _write_example_pages(pdf, plt, np, labels, examples):
    """Append example-classification pages to an open ``PdfPages``.

    See :func:`substrata.visualizations._classifier_example_pages`.
    """
    from substrata import visualizations  # lazy: figures only

    visualizations._classifier_example_pages(pdf, labels, examples)


@_renamed_kwargs(pdf_path="output_path")
def write_classifier_stats_pdf(
    output_path: str, split_folder: str, n: int, acc: float, report: str,
    cm: Any, labels: List[str],
    examples: Optional[Dict[str, List[Tuple[str, str]]]] = None,
) -> None:
    """Render the evaluation stats to a multi-page PDF.

    See :func:`substrata.visualizations.save_classifier_stats_pdf`.
    """
    from substrata import visualizations  # lazy: figures only

    visualizations.save_classifier_stats_pdf(
        output_path, split_folder, n, acc, report, cm, labels, examples=examples)


_write_stats_pdf = write_classifier_stats_pdf  # deprecated alias (renamed 2026-11-25)


def report_classifier_stats(
    classifier: Union[str, Any], crops_dir: str, split_folder: str,
    label_map: Dict[str, str], pdf_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a classifier over a crop split folder and report stats.

    Prints overall accuracy, a per-class precision/recall/F1 report and the
    confusion matrix, and optionally writes the same to a PDF. Crop folders are
    named by the raw label; ``label_map`` collapses each into its training class
    so evaluation classes match those the model was trained on, and crops whose
    raw label is excluded (absent from ``label_map``) are skipped.

    Args:
        classifier: A loaded classifier or a path to one (``.pkl`` or ``.pt``).
        crops_dir: Base directory holding the crop folders.
        split_folder: Which split to evaluate (e.g. ``validation_crops`` or
            ``test_crops``).
        label_map: ``raw_label -> training_class`` mapping (excluded labels
            absent); see :func:`load_label_map`.
        pdf_path: Optional path to write a stats PDF to.

    Returns:
        Dict with ``accuracy``, ``report`` (sklearn text), ``n``, the sorted
        label set, and ``pdf_path`` (or None).
    """
    from fastai.vision.all import get_image_files
    from sklearn.metrics import (
        classification_report, confusion_matrix, accuracy_score,
    )

    learn = _ensure_learner(classifier)
    split_dir = os.path.join(crops_dir, split_folder)
    files = get_image_files(split_dir)
    if not files:
        raise SystemExit(f"No crops found under {split_dir}.")

    # Skip crops whose raw label is excluded from training (not in the map);
    # otherwise their collapsed true label would be undefined.
    files = [
        f for f in files
        if os.path.basename(os.path.dirname(str(f))) in label_map
    ]
    if not files:
        raise SystemExit(
            f"No crops under {split_dir} match the label map "
            "(all excluded). Check training_label_map.csv."
        )

    # Drop empty/corrupt crops so a single bad image can't crash evaluation.
    files, bad = filter_readable_images(list(files))
    if bad:
        logger.warning(
            "Ignoring %d empty/unreadable crop image(s) during evaluation.",
            len(bad),
        )
        print(f"Ignored {len(bad)} empty/unreadable crop image(s).")
    if not files:
        raise SystemExit(f"No readable crops under {split_dir}.")

    y_true: List[str] = []
    y_pred: List[str] = []
    # Per true-class example crops (path, predicted label) for the PDF gallery.
    examples: Dict[str, List[Tuple[str, str]]] = {}
    per_class = settings.TRAIN_EXAMPLES_PER_CLASS
    for fp in tqdm(files, desc=f"Evaluating {split_folder}", unit="crop"):
        raw_label = os.path.basename(os.path.dirname(str(fp)))
        true_label = label_map[raw_label]
        img = Image.open(str(fp)).convert("RGB")
        pred_class, _idx, _probs = learn.predict(img)
        y_true.append(true_label)
        y_pred.append(str(pred_class))
        bucket = examples.setdefault(true_label, [])
        if len(bucket) < per_class:
            bucket.append((str(fp), str(pred_class)))

    labels = sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"\n=== Stats on {split_folder} ({len(files)} crops) ===")
    print(f"Overall accuracy: {acc:.4f}\n")
    print(report)
    print("Confusion matrix (rows=true, cols=pred):")
    print("labels:", labels)
    print(cm)

    if pdf_path is not None:
        write_classifier_stats_pdf(
            pdf_path, split_folder, len(files), acc, report, cm, labels,
            examples=examples,
        )

    return {
        "accuracy": acc, "report": report, "n": len(files),
        "labels": labels, "pdf_path": pdf_path,
    }
