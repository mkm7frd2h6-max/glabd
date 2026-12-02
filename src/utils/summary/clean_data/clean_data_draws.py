"""The calls that see a share of the detectors' clean data, read draw by draw.

A share below 100% is a nested random subset: one call per subset seed and
fold, written under defense_ablation_runs with the share's flag. At 100% the
draw is the call with the default flags. The transfer calls of
tab:domain_transfer and tab:domain_pairs also fit at 25% of the fit sources,
so the fit share leaves out every call with --transfer_from. fig:ablation
and tab:ablation read reduced_set_measurements; tab:pool reads draw_rows
directly.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from typing import Any

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults


def draw_rows(results: StoredResults, dataset: str, defense: str, entries: tuple[str, ...], details: tuple[str, ...], flags: dict[str, Any]) -> list[dict[Any, Any]]:
    """One row per draw of a GCN dataset's calls of one defense and setting.

    A row holds the draw's attack and fold, the FPR (clean_rejection), TPR
    (detection_rate) and AUC (roc_auc) of each entry under the key
    (entry, metric), and the recorded details asked for (NaN where absent).
    flags is the share's flag, or empty for the default call.
    """
    rows = []

    for attack, _ in GRAPH_ATTACKS:

        for draws in results.fold_draws(dataset, attack, defense, **flags):

            for call in draws:

                measured = {(entry, metric): call.metric(entry, metric) for entry in entries for metric in ("clean_rejection", "detection_rate", "roc_auc")}

                recorded = {key: float(call.record["details"].get(key, np.nan)) for key in details}

                rows.append({"attack": attack, "fold": call.flags["fold"], **measured, **recorded})

    return rows


def per_fold(rows: list[dict[Any, Any]], key: Any) -> dict[int, float]:
    """Per fold, a value's mean over the draws and attacks, NaN left out."""
    folds = defaultdict(list)

    for row in rows:

        if not np.isnan(row[key]):

            folds[row["fold"]].append(row[key])

    return {fold: float(np.mean(values)) for fold, values in folds.items()}


def mean_over_folds(folds: dict[int, float]) -> float:
    """The mean of the per-fold values."""
    return float(np.mean(list(folds.values())))


def spread(rows: list[dict[Any, Any]], key: Any, group: str | None = None) -> float:
    """How much a value varies between the draws of a fold.

    It is the standard deviation over the draws of each fold, averaged over
    the folds. With group the spread is taken within each group (such as
    each attack) and then averaged over the groups. It is 0 when no fold has
    two draws.
    """
    groups = defaultdict(lambda: defaultdict(list))

    for row in rows:

        groups[row[group] if group else None][row["fold"]].append(row[key])

    spreads = []

    for folds in groups.values():

        deviations = [np.std(values, ddof=1) for values in folds.values() if len(values) > 1]

        spreads.append(float(np.mean(deviations)) if deviations else 0.0)

    return float(np.mean(spreads))


@cache
def reduced_set_measurements(results: StoredResults) -> dict[tuple[str, float], dict[str, Any]]:
    """What the three cuts of tab:ablation measured, per dataset and share.

    The statistical detector with a cut reference (--reference_fraction) is
    read on its statistical entry: its reference size, FPR, FPR spread and SD
    error do not depend on the attack and are read on the GTA cells; its TPR
    and AUC average the five attacks. The neural detector with a cut fitting
    set (--mlp_fit_fraction) or calibration set (--mlp_calibration_fraction)
    is read on its mlp entry over the five attacks.

    Returns:
        Under (dataset, share): reference_graphs, reference_fpr,
        reference_fpr_spread, reference_sd_error (reference_sd_rel_error_mid),
        reference_tpr, reference_auc; fit_graphs, fit_tpr, fit_auc;
        calibration_graphs, calibration_fpr, calibration_fpr_spread,
        budget_met (the share of draws whose threshold_attainable is set).
        Graphs are mean set sizes, the spreads come from spread, and every
        fpr, tpr, auc and the SD error are fold -> mean dicts (per_fold).
    """
    measured = {}

    for dataset in GRAPH_DATASETS:

        for share in (1.0, 0.75, 0.5, 0.25):

            reference = draw_rows(results, dataset, "statistical", ("statistical",), ("n_reference_sources", "reference_sd_rel_error_mid"), {"reference_fraction": share} if share < 1.0 else {})

            fitting = draw_rows(results, dataset, "neural", ("mlp",), ("n_clean_train",), {"mlp_fit_fraction": share, "transfer_from": None} if share < 1.0 else {})

            calibration = draw_rows(results, dataset, "neural", ("mlp",), ("n_calibration", "threshold_attainable"), {"mlp_calibration_fraction": share} if share < 1.0 else {})

            gta = [row for row in reference if row["attack"] == "gta"]

            measured[(dataset, share)] = {"reference_graphs": np.mean([row["n_reference_sources"] for row in gta]), "reference_fpr": per_fold(gta, ("statistical", "clean_rejection")), "reference_fpr_spread": spread(gta, ("statistical", "clean_rejection")), "reference_sd_error": per_fold(gta, "reference_sd_rel_error_mid"), "reference_tpr": per_fold(reference, ("statistical", "detection_rate")), "reference_auc": per_fold(reference, ("statistical", "roc_auc")), "fit_graphs": np.mean([row["n_clean_train"] for row in fitting]), "fit_tpr": per_fold(fitting, ("mlp", "detection_rate")), "fit_auc": per_fold(fitting, ("mlp", "roc_auc")), "calibration_graphs": np.mean([row["n_calibration"] for row in calibration]), "calibration_fpr": per_fold(calibration, ("mlp", "clean_rejection")), "calibration_fpr_spread": spread(calibration, ("mlp", "clean_rejection"), "attack"), "budget_met": np.mean([row["threshold_attainable"] for row in calibration])}

    return measured
