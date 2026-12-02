"""tab:fusion and tab:gat_penalty: three neural detectors against penalized GTA.

The two tables share one layout: tab:fusion for the GCN victims, opened by
the poisoned model's CA and ASR, and tab:gat_penalty for the GAT victims,
without them.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_DATASETS, PENALTY_WEIGHTS, StoredResults
from src.utils.summary.common.detector_metrics import poisoned_model_cells, three_detectors
from src.utils.summary.common.table_cells import dataset_rows, marked, marked_percent


def table_rows(results: StoredResults, model: str, poisoned_model: bool) -> list[str]:
    """The rows for one victim model: per dataset, one per penalty weight.

    The weights are 0, 0.01 and 0.1; every detector was refitted for each.
    Five-fold means of the GTA cell's calls at the weight:
    - Poisoned model, when poisoned_model is set: CA and ASR without a
      detector (poisoned_model_cells);
    - the TPR at 5% FPR on the test graphs' ROC curve in % (tpr_at_05fpr),
      the AUC (roc_auc) and the ASR with the detector at the budget
      (asr_after) of the spectral, feature and multi-domain detectors
      (three_detectors).
    Per row and metric the highest TPR and AUC and the lowest ASR are best.
    """
    weights = [(weight, label) for weight, label in PENALTY_WEIGHTS if weight in (0.0, 0.01, 0.1)]

    blocks = {}

    for dataset in GRAPH_DATASETS:

        blocks[dataset] = []

        for weight, label in weights:

            poisoned = poisoned_model_cells(results.folds(dataset, "gta", "statistical", model, weight)) if poisoned_model else []

            tpr = marked_percent(three_detectors(results, dataset, "gta", "tpr_at_05fpr", weight, model), highest=True)

            auc = marked(three_detectors(results, dataset, "gta", "roc_auc", weight, model), highest=True)

            asr = marked(three_detectors(results, dataset, "gta", "asr_after", weight, model))

            blocks[dataset].append([label, *poisoned, *tpr, *auc, *asr])

    return dataset_rows(blocks, "multirow")
