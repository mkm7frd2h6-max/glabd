"""tab:gta: penalized GTA, its edits and the two spectral detectors."""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_DATASETS, PENALTY_WEIGHTS, StoredResults, fold_mean
from src.utils.summary.common.table_cells import dash, dataset_rows, half_up, marked, percent
from src.utils.summary.common.detector_metrics import detector_cells, poisoned_model_cells
from src.utils.summary.common.trigger_edits import edit_rows, fold_means, pooled_mean


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:gta, per dataset one per penalty weight.

    GCN victims, the GTA cell's calls at the weight; a cell is a mean over
    the five folds unless it says otherwise:
    - Poisoned model: CA and ASR (poisoned_model_cells), and the ASR on the
      triggered graphs that gain no edge (victim_to_target where
      edges_added is 0, folds pooled);
    - Trigger edits (edit_rows): edges added per triggered graph; the share
      that gains no edge, and its standard deviation over the five folds in
      points; the share in which no generated node pair passes the topology
      threshold (proposed_edges is 0); the share whose node features change
      (feature_entries_changed above 0); the descriptor change
      (descriptor_change_z2);
    - Statistical and neural detector: FPR, TPR, AUC and ASR
      (detector_cells); the neural detector also its TPR on the graphs that
      gain no edge (mlp_flagged where edges_added is 0, folds pooled).
    Bold: the detector with the lower ASR. -- marks a subset with no graph.
    """

    def no_edge(edit):
        return edit["edges_added"] == 0

    blocks = {}

    for dataset in GRAPH_DATASETS:

        blocks[dataset] = []

        for weight, label in PENALTY_WEIGHTS:

            statistical = results.folds(dataset, "gta", "statistical", weight=weight)

            neural = results.folds(dataset, "gta", "neural", weight=weight)

            rows = edit_rows(results, dataset, "gta", weight)

            without_edge = fold_means(rows, lambda edit: float(no_edge(edit)))

            asr = marked([fold_mean(statistical, "statistical", "asr_after"), fold_mean(neural, "mlp", "asr_after")], second=False)

            poisoned = [*poisoned_model_cells(statistical), dash(pooled_mean(rows, lambda edit: edit["victim_to_target"], no_edge), lambda value: half_up(value, 3))]

            edits = [half_up(np.mean(fold_means(rows, lambda edit: edit["edges_added"])), 2), percent(np.mean(without_edge)), percent(np.std(without_edge, ddof=1)), percent(np.mean(fold_means(rows, lambda edit: float(edit["proposed_edges"] == 0)))), percent(np.mean(fold_means(rows, lambda edit: float(edit["feature_entries_changed"] > 0)))), half_up(np.mean(fold_means(rows, lambda edit: edit["descriptor_change_z2"])), 2)]

            detectors = [*detector_cells(statistical, "statistical", asr[0]), *detector_cells(neural, "mlp", asr[1]), dash(pooled_mean(rows, lambda edit: edit["mlp_flagged"], no_edge), percent)]

            blocks[dataset].append([label, *poisoned, *edits, *detectors])

    return dataset_rows(blocks, "rotated")
