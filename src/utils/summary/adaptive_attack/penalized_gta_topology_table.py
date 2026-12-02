"""tab:gta_topology: GTA's triggered graphs by their change of topology."""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.trigger_edits import clean_model_rates, edit_rows, fold_means, pooled_mean
from src.utils.summary.common.stored_results import GRAPH_DATASETS, PENALTY_WEIGHTS, StoredResults
from src.utils.summary.common.table_cells import dash, half_up, percent, row


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:gta_topology, one per dataset.

    Each group of columns runs over the five penalty weights; GCN victims, the
    GTA cell at each weight:
    - Clean model, ASR: the share of the triggered graphs that the clean
      model of the fold sends to the target class (clean_model_rates), a
      five-fold mean;
    - Unchanged topology: the share of the triggered graphs that neither gain
      nor lose an edge (edit_rows), a five-fold mean;
    - TPR, new edge and TPR, unchanged topology: the neural detector's TPR
      (mlp_flagged) on the graphs that gain an edge and on those whose
      topology stays unchanged, folds pooled; -- where there is no such
      graph.
    """

    def unchanged(edit):
        return edit["edges_added"] == 0 and edit["edges_removed"] == 0

    lines = []

    for dataset in GRAPH_DATASETS:

        clean, kept, tpr_edge, tpr_kept = [], [], [], []

        for weight, _ in PENALTY_WEIGHTS:

            rows = edit_rows(results, dataset, "gta", weight)

            clean.append(half_up(clean_model_rates(results, dataset, "gta", weight)["triggered"], 3))

            kept.append(percent(np.mean(fold_means(rows, lambda edit: float(unchanged(edit))))))

            tpr_edge.append(dash(pooled_mean(rows, lambda edit: edit["mlp_flagged"], lambda edit: edit["edges_added"] > 0), percent))

            tpr_kept.append(dash(pooled_mean(rows, lambda edit: edit["mlp_flagged"], unchanged), percent))

        lines.append(row(dataset, *clean, *kept, *tpr_edge, *tpr_kept))

    return lines
