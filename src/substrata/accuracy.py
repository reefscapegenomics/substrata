"""Accuracy of a classified map: blind evaluation samples and design-based estimates of accuracy and cover.

A map's accuracy is estimated from a sample of its cells labelled without seeing the map (a blind evaluation set),
drawn as a stratified random sample: strata are depth zones crossed with mapped groups, so rare but important
groups (e.g. *Acropora*) get enough points. Each point keeps its stratum, the stratum's size and its inclusion
probability, which the design-based estimators (Olofsson et al. 2014; Stehman 2014) need. These go in a separate
key file, so the set itself shows nothing of the map.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REST = "REST"  # the group of every mapped class not given a share of its own


def stratified_sample(
    cells: pd.DataFrame,
    zones: Sequence[float],
    shares: Mapping[str, float],
    n: int,
    seed: int,
    groups: Optional[Mapping[str, str]] = None,
    min_per_stratum: int = 3,
    label_column: str = "pred_label",
    depth_column: str = "depth",
) -> pd.DataFrame:
    """A stratified random sample of map cells for a blind evaluation set.

    Strata are depth zone x mapped group. A cell's group is its ``label_column`` mapped through ``groups`` (class ->
    group; default the class itself); groups without a share of their own, and unmapped classes, form ``"REST"``.
    Group g gets ``round(n * shares[g])`` points, spread over the depth zones it occurs in in proportion to the
    square root of each zone's number of cells, and at least ``min_per_stratum`` per stratum (or all of a smaller
    one). Zones are visited from the most to the fewest cells. Within a stratum, cells are drawn at random without
    replacement. Cells without a label are left out.

    Args:
        cells: One row per map cell (e.g. ``substrata segment``'s points CSV), with ``label_column`` and
            ``depth_column`` (metres, positive down).
        zones: Depth zone edges (metres), e.g. ``[0, 30, 45, 60, 80, 200]``; zones are ``(lo, hi]``.
        shares: Group -> share of ``n``, e.g. ``{"ACROPORA": 0.4, ..., "REST": 0.3}``.
        n: Points wanted (the minimum per stratum can add a few).
        seed: Random seed (the same seed and cells give the same sample).
        groups: Class -> group.
        min_per_stratum: Fewest points per stratum.
        label_column: The mapped class.
        depth_column: Depth (metres, positive down).

    Returns:
        The sampled rows of ``cells`` in random order, with ``group``, ``zone``, ``stratum`` (``"<group>|<zone>"``),
        ``stratum_cells`` (cells in the stratum) and ``incl_prob`` (points drawn / ``stratum_cells``).
    """
    d = cells[cells[label_column].notna()].copy()
    own = [g for g in shares if g != REST]
    group = d[label_column].map(groups) if groups is not None else d[label_column]
    d["group"] = group.where(group.isin(own), REST)
    labels = [f"{a:g}-{b:g}" for a, b in zip(zones[:-1], zones[1:])]
    d["zone"] = pd.cut(d[depth_column], list(zones), labels=labels)
    rng = np.random.default_rng(seed)
    picks: List[pd.DataFrame] = []
    for g, share in shares.items():
        sub = d[d["group"] == g]
        count = sub["zone"].value_counts()
        count = count[count > 0]
        if count.empty:
            continue
        weight = np.sqrt(count)
        alloc = np.maximum(min_per_stratum, np.round(round(n * share) * weight / weight.sum())).astype(int)
        for zone, k in alloc.items():
            s = sub[sub["zone"] == zone]
            k = min(int(k), len(s))
            p = s.iloc[rng.choice(len(s), k, replace=False)].copy()
            p["stratum"] = f"{g}|{zone}"
            p["stratum_cells"] = len(s)
            p["incl_prob"] = k / len(s)
            picks.append(p)
    if not picks:
        raise ValueError("No labelled cells in any stratum")
    return pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)


def blind_set_and_key(
    sample: pd.DataFrame, id_prefix: str,
    set_columns: Sequence[str] = ("id", "orig_x", "orig_y", "orig_z", "label", "label_conf",
                                  "world_x", "world_y", "world_z", "cam_filepath", "cam_x", "cam_y"),
    key_columns: Sequence[str] = ("id", "stratum", "stratum_cells", "incl_prob", "pred_label", "pred_conf",
                                  "depth", "world_x", "world_y", "world_z"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a :func:`stratified_sample` into the blind set (points to label: empty ``label``, nothing of the map)
    and its key (strata, inclusion probabilities and the map's prediction). Points get ids
    ``<id_prefix>_<n>``."""
    s = sample.copy()
    s["id"] = [f"{id_prefix}_{i}" for i in range(len(s))]
    s["label"], s["label_conf"] = "", ""
    blind = s[[c for c in set_columns if c in s.columns]]
    key = s[[c for c in key_columns if c in s.columns]]
    return blind, key


def parse_shares(items: Sequence[str]) -> Dict[str, float]:
    """``["ACROPORA=0.4", "REST=0.3"]`` -> ``{"ACROPORA": 0.4, "REST": 0.3}`` (order kept)."""
    out: Dict[str, float] = {}
    for it in items:
        name, _, value = it.partition("=")
        if not name or not value:
            raise ValueError(f"--share takes GROUP=FRACTION, not {it!r}")
        out[name.strip()] = float(value)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Design-based accuracy and area estimates (Stehman 2014; Olofsson et al. 2014)
# ---------------------------------------------------------------------------------------------------------------------

Z95 = 1.959964


def _stratum_sums(d: pd.DataFrame, strata: pd.Series, y: pd.Series):
    """Per stratum h of d: (N_h, n_h, mean of y, variance of y)."""
    for h, g in d.groupby("stratum"):
        v = y.loc[g.index].astype(float)
        yield strata[h], len(g), v.mean(), (v.var(ddof=1) if len(g) > 1 else 0.0)


def proportion(d: pd.DataFrame, strata: pd.Series, y: pd.Series) -> Tuple[float, float]:
    """Estimated share of the population (the strata present in ``d``) with indicator ``y``, and its standard error:
    p = sum_h (N_h/N) mean_h(y), V = sum_h (N_h/N)^2 (1 - n_h/N_h) s2_h(y) / n_h."""
    est = var = n_pop = 0.0
    for nh_pop, nh, mean, s2 in _stratum_sums(d, strata, y):
        est += nh_pop * mean
        n_pop += nh_pop
        var += nh_pop ** 2 * (1 - nh / nh_pop) * s2 / nh
    return est / n_pop, np.sqrt(var) / n_pop


def ratio(d: pd.DataFrame, strata: pd.Series, y: pd.Series, x: pd.Series) -> Tuple[float, float]:
    """Ratio estimator R = Y / X of two indicator totals (e.g. user's accuracy: correct and mapped as c / mapped as
    c), and its standard error from the residuals y - R x. NaN when X is 0."""
    big_y = sum(nh_pop * mean for nh_pop, _, mean, _ in _stratum_sums(d, strata, y))
    big_x = sum(nh_pop * mean for nh_pop, _, mean, _ in _stratum_sums(d, strata, x))
    if big_x == 0:
        return np.nan, np.nan
    r = big_y / big_x
    var = sum(nh_pop ** 2 * (1 - nh / nh_pop) * s2 / nh
              for nh_pop, nh, _, s2 in _stratum_sums(d, strata, (y - r * x).astype(float)))
    return r, np.sqrt(var) / big_x


def map_accuracy(
    key: pd.DataFrame, labels: pd.DataFrame, groups: Optional[Mapping[str, str]] = None,
    classes: Optional[Sequence[str]] = None, unknown: Sequence[str] = ("UNK",),
) -> Dict[str, pd.DataFrame]:
    """Accuracy of a map and its error-adjusted cover, from a labelled blind evaluation set and its key.

    The design-based estimators of Stehman (2014), which hold for strata that differ from the map classes (here
    depth zone x mapped group) and for unequal inclusion probabilities. A point's map class is the key's
    ``pred_label`` and its reference class the set's ``label``, both mapped through ``groups`` (default as given).
    Points labelled as one of ``unknown``, or whose label has no group, are left out (assumed missing at random
    within their stratum) and counted in ``dropped``. Depth-zone results are domain estimates over the zone's
    strata (the zone is a stratification variable). Confidence intervals: estimate +- 1.96 SE, clipped to 0-1.

    Args:
        key: The key of :func:`blind_set_and_key` (``id``, ``stratum``, ``stratum_cells``, ``pred_label``).
        labels: The labelled set (``id``, ``label``).
        groups: Class -> group.
        classes: Groups to report, in order (default: all that occur).
        unknown: Labels that mean "could not tell".

    Returns:
        ``{"accuracy", "cover", "confusion", "dropped"}``: accuracy (``class``: ``OVERALL`` or a group; ``measure``:
        ``overall`` / ``user`` / ``producer``; ``est``, ``se``, ``lo``, ``hi``, ``n``), cover per ``zone`` (``all``
        and each zone; ``map_cover``, ``adj_cover``, ``se``, ``lo``, ``hi``, ``n_ref``, ``n_points``, ``cells``),
        confusion (estimated area proportions; rows map, columns reference) and the dropped points.
    """
    d = key.merge(labels[["id", "label"]], on="id", how="left", validate="1:1")
    if d["label"].isna().any():
        raise ValueError(f"{int(d['label'].isna().sum())} point(s) of the key are not labelled")
    to_group = (lambda s: s.map(groups)) if groups is not None else (lambda s: s)
    d["map"], d["ref"] = to_group(d["pred_label"]), to_group(d["label"])
    strata = d.groupby("stratum")["stratum_cells"].first()
    drop = d["label"].isin(list(unknown)) | d["ref"].isna()
    dropped, d = d[drop], d[~drop].copy()
    d["zone"] = d["stratum"].str.split("|").str[1]
    classes = list(classes) if classes is not None else sorted(set(d["map"]) | set(d["ref"]))

    rows = []
    est, se = proportion(d, strata, d["map"] == d["ref"])
    rows.append(dict(**{"class": "OVERALL", "measure": "overall"}, est=est, se=se, n=len(d)))
    for c in classes:
        hit = (d["map"] == c) & (d["ref"] == c)
        for measure, x in (("user", d["map"] == c), ("producer", d["ref"] == c)):
            est, se = ratio(d, strata, hit, x)
            rows.append(dict(**{"class": c, "measure": measure}, est=est, se=se, n=int(x.sum())))
    acc = pd.DataFrame(rows)
    acc["lo"], acc["hi"] = (acc["est"] - Z95 * acc["se"]).clip(0, 1), (acc["est"] + Z95 * acc["se"]).clip(0, 1)

    confusion = pd.DataFrame({r: [proportion(d, strata, (d["map"] == m) & (d["ref"] == r))[0] for m in classes]
                              for r in classes}, index=classes)
    confusion.index.name = "map \\ reference"

    cover = []
    zones = sorted(d["zone"].unique(), key=lambda z: float(str(z).split("-")[0]))
    for zone in ["all"] + zones:
        dd = d if zone == "all" else d[d["zone"] == zone]
        cells = int(sum(strata[h] for h in dd["stratum"].unique()))
        for c in classes:
            p, se = proportion(dd, strata, dd["ref"] == c)
            pm, _ = proportion(dd, strata, dd["map"] == c)
            cover.append(dict(zone=zone, **{"class": c}, map_cover=pm, adj_cover=p, se=se,
                              lo=max(0.0, p - Z95 * se), hi=min(1.0, p + Z95 * se),
                              n_ref=int((dd["ref"] == c).sum()), n_points=len(dd), cells=cells))
    return {"accuracy": acc, "cover": pd.DataFrame(cover), "confusion": confusion, "dropped": dropped}


# ---------------------------------------------------------------------------------------------------------------------
# Correcting a map's cover for its misclassifications
# ---------------------------------------------------------------------------------------------------------------------

def _labelled_points(key, labels, groups, classes, unknown, band_edges):
    """Key + labels, mapped to groups, unknown / unmapped labels dropped, with class indices and depth band."""
    d = key.merge(labels[["id", "label"]], on="id", how="left", validate="1:1")
    to_group = (lambda s: s.map(groups)) if groups is not None else (lambda s: s)
    d["map"], d["ref"] = to_group(d["pred_label"]), to_group(d["label"])
    d = d[~d["label"].isin(list(unknown)) & d["ref"].isin(classes) & d["map"].isin(classes)].copy()
    index = {c: i for i, c in enumerate(classes)}
    d["j"], d["k"] = d["map"].map(index), d["ref"].map(index)
    zone_top = d["stratum"].str.split("|").str[1].str.split("-").str[0].astype(float)
    d["band"] = np.searchsorted(np.asarray(band_edges, float), zone_top.to_numpy(), side="right")
    return d


def _rates(d: pd.DataFrame, strata: pd.Series, n_classes: int, rng=None) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Per band: P[j, k] = P(reference k | map j), the stratified ratio estimator sum_h N_h mean_h(1[j,k]) /
    sum_h N_h mean_h(1[j]); rows without sampled points are the identity (left uncorrected). With ``rng``, the points
    are first resampled with replacement within each stratum (one bootstrap replicate)."""
    out = {}
    for band, bd in d.groupby("band"):
        num, den = np.zeros((n_classes, n_classes)), np.zeros(n_classes)
        for h, g in bd.groupby("stratum"):
            if rng is not None:
                g = g.iloc[rng.integers(0, len(g), len(g))]
            w = strata[h] / len(g)
            np.add.at(num, (g["j"].to_numpy(), g["k"].to_numpy()), w)
            den += np.bincount(g["j"].to_numpy(), minlength=n_classes) * w
        p, sampled = np.eye(n_classes), den > 0
        p[sampled] = num[sampled] / den[sampled, None]
        out[int(band)] = (p, sampled)
    return out


def misclassification_rates(
    key: pd.DataFrame, labels: pd.DataFrame, classes: Sequence[str], groups: Optional[Mapping[str, str]] = None,
    band_edges: Sequence[float] = (80.0,), unknown: Sequence[str] = ("UNK",),
) -> Dict[int, Tuple[np.ndarray, List[str]]]:
    """How often each mapped class is really each reference class, from a labelled blind set: P(reference = k |
    map = j), pooled within depth bands (``band_edges``: band 0 above the first edge, band 1 below it, ...; a point
    belongs to the band of its stratum's zone), with the stratified ratio estimator of Stehman (2014).

    Returns:
        ``{band: (P (classes x classes, rows map, columns reference), mapped classes without sampled points)}``;
        rows of the latter are the identity.
    """
    d = _labelled_points(key, labels, groups, list(classes), unknown, band_edges)
    strata = key.groupby("stratum")["stratum_cells"].first()
    return {b: (p, [c for c, s in zip(classes, ok) if not s]) for b, (p, ok) in _rates(d, strata, len(classes)).items()}


def correct_cover(
    map_cover: pd.DataFrame, depth: Sequence[float], key: pd.DataFrame, labels: pd.DataFrame,
    classes: Sequence[str], groups: Optional[Mapping[str, str]] = None, band_edges: Sequence[float] = (80.0,),
    n_boot: int = 2000, ci: float = 95.0, seed: int = 0, unknown: Sequence[str] = ("UNK",),
) -> pd.DataFrame:
    """A map's cover corrected for its misclassifications: at each depth, corrected cover = map cover x P (the
    :func:`misclassification_rates` of that depth's band), i.e. each mapped class's cover redistributed over the
    reference classes it really is. Assumes the rates are about the same at all depths within a band. Confidence
    intervals: the blind points resampled with replacement within their strata, ``n_boot`` times.

    Args:
        map_cover: Map cover per depth (rows) and class (columns ``classes``; shares of all classified cells, e.g.
            a :meth:`Segmentation.cover_profile`); rows with NaN stay NaN.
        depth: The depth (m) of each row.
        key, labels, classes, groups, band_edges, unknown: As :func:`misclassification_rates`.
        n_boot, ci, seed: Bootstrap replicates, confidence level (%) and random seed.

    Returns:
        ``depth`` and, per class, the corrected cover and ``<class>_lo`` / ``<class>_hi``.
    """
    classes = list(classes)
    d = _labelled_points(key, labels, groups, classes, unknown, band_edges)
    strata = key.groupby("stratum")["stratum_cells"].first()
    m = map_cover[classes].to_numpy(float)
    band = np.searchsorted(np.asarray(band_edges, float), np.asarray(depth, float), side="right")

    def apply(rates):
        out = m.copy()
        for b in np.unique(band):
            if b in rates:
                out[band == b] = m[band == b] @ rates[b][0]
        return out

    est = apply(_rates(d, strata, len(classes)))
    rng = np.random.default_rng(seed)
    boots = np.stack([apply(_rates(d, strata, len(classes), rng)) for _ in range(n_boot)])
    a = (100.0 - ci) / 2
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(boots, a, 0), np.nanpercentile(boots, 100 - a, 0)
    res = pd.DataFrame({"depth": np.asarray(depth, float)})
    for i, c in enumerate(classes):
        res[c], res[f"{c}_lo"], res[f"{c}_hi"] = est[:, i], lo[:, i], hi[:, i]
    return res
