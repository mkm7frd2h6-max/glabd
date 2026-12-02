"""tab:results and tab:gat: the detectors and baseline defenses, per attack.

The two tables share one layout: tab:results for the GCN victims, tab:gat for
the GAT victims.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults, fold_mean
from src.utils.summary.common.detector_metrics import detector_cells, poisoned_model_cells
from src.utils.summary.common.table_cells import dataset_rows, half_up, marked


def table_rows(results: StoredResults, model: str) -> list[str]:
    """The rows of the table for one victim model, one per dataset and attack.

    Every cell is a mean over the five folds of the cell's calls with the
    default flags:
    - Poisoned model: CA and ASR without a defense (poisoned_model_cells);
    - Statistical, Neural and Multi-domain detector and XGBD: FPR and TPR in
      %, AUC and ASR with the detector (detector_cells) of the entries
      statistical, mlp (neural call), fused (hybrid call) and xgbd;
    - RS, GraphProt-T and Subsampling: CA and ASR of the defended prediction,
      accuracy_after and asr_after of the entries rs, T (graphprot call) and
      retrained_smoothed (subsampling call).
    The seven ASRs of a row are ranked, lowest best. A dagger marks an attack
    whose XGBD threshold lies at the largest calibration score
    (threshold_at_ceiling) in three or more folds.
    """
    detectors = (("statistical", "statistical"), ("neural", "mlp"), ("hybrid", "fused"), ("xgbd", "xgbd"))

    voters = (("rs", "rs"), ("graphprot", "T"), ("subsampling", "retrained_smoothed"))

    blocks = {}

    for dataset in GRAPH_DATASETS:

        blocks[dataset] = []

        for attack, name in GRAPH_ATTACKS:

            calls = {defense: results.folds(dataset, attack, defense, model) for defense, _ in detectors + voters}

            asr = marked([fold_mean(calls[defense], entry, "asr_after") for defense, entry in detectors + voters])

            dagger = "$^{\\dagger}$" if sum(call.detail("threshold_at_ceiling") for call in calls["xgbd"]) >= 3 else ""

            cells = [name + dagger, *poisoned_model_cells(calls["statistical"])]

            for (defense, entry), residual in zip(detectors, asr):

                cells += detector_cells(calls[defense], entry, residual)

            for (defense, entry), residual in zip(voters, asr[len(detectors) :]):

                cells += [half_up(fold_mean(calls[defense], entry, "accuracy_after"), 3), residual]

            blocks[dataset].append(cells)

    return dataset_rows(blocks, "rotated")
