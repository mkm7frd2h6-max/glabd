"""tab:ablation: the detectors with a reduced share of one clean set.

The levels behind fig:ablation, with the set sizes and the spread over the
draws.
"""

from __future__ import annotations

from src.utils.summary.clean_data.clean_data_draws import mean_over_folds, reduced_set_measurements
from src.utils.summary.common.table_cells import dataset_rows, half_up, mark_columns, percent
from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:ablation, one per dataset and share (100, 75, 50, 25%).

    GCN victims, from reduced_set_measurements:
    - Statistical detector, reference: its size, FPR, FPR spread, SD error
      (in %), TPR and AUC;
    - Neural detector, fitting set: its size, TPR and AUC;
    - Neural detector, calibration set: its size, FPR, FPR spread and the
      share of draws in which the budget is met.
    FPR, TPR, AUC and SD error are means over the five folds of per-fold
    means over the draws (and attacks). Per dataset and column the lowest FPR
    and the highest TPR and AUC are best.
    """
    ranks = {"reference_fpr": ("percent", False), "reference_tpr": ("percent", True), "reference_auc": ("number", True), "fit_tpr": ("percent", True), "fit_auc": ("number", True), "calibration_fpr": ("percent", False)}

    measured = reduced_set_measurements(results)

    blocks = {}

    for dataset in GRAPH_DATASETS:

        block = []

        for share in (1.0, 0.75, 0.5, 0.25):

            value = measured[(dataset, share)]

            cells = {"share": str(int(share * 100)), "reference_graphs": str(int(round(value["reference_graphs"]))), "reference_fpr": mean_over_folds(value["reference_fpr"]), "reference_fpr_spread": percent(value["reference_fpr_spread"]), "reference_sd_error": half_up(100 * mean_over_folds(value["reference_sd_error"]), 1), "reference_tpr": mean_over_folds(value["reference_tpr"]), "reference_auc": mean_over_folds(value["reference_auc"]), "fit_graphs": str(int(round(value["fit_graphs"]))), "fit_tpr": mean_over_folds(value["fit_tpr"]), "fit_auc": mean_over_folds(value["fit_auc"]), "calibration_graphs": str(int(round(value["calibration_graphs"]))), "calibration_fpr": mean_over_folds(value["calibration_fpr"]), "calibration_fpr_spread": percent(value["calibration_fpr_spread"]), "budget_met": percent(value["budget_met"])}

            block.append(list(cells.values()))

        mark_columns(block, {list(cells).index(name): rank for name, rank in ranks.items()})

        blocks[dataset] = block

    return dataset_rows(blocks, "first")
