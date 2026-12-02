"""tab:transfer: the three detectors fitted without the tested attack.

Each fold's neural and multi-domain detectors are fitted on the triggered
graphs of the other four attacks (--fit_attacks) and tested on the held-out
one. The statistical detector reads no triggered graph, so its default call
is already fitted without the tested attack.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults, fold_mean
from src.utils.summary.common.table_cells import dataset_rows, marked, marked_percent, percent


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:transfer: per held-out attack, one per detector.

    Per dataset: the FPR and TPR in % and the ASR with the detector
    (clean_rejection, detection_rate, asr_after), GCN victims, five-fold
    means, of the statistical detector (entry statistical of the default
    call), the neural detector (entry mlp) and the multi-domain detector
    (entry fused of the hybrid call), the last two fitted on the other four
    attacks. Per attack, dataset and metric the highest TPR and the lowest
    ASR are best; the FPR is not ranked.
    """
    attacks = [attack for attack, _ in GRAPH_ATTACKS]

    detectors = (("Statistical", "statistical", "statistical"), ("Neural", "neural", "mlp"), ("Multi-domain", "hybrid", "fused"))

    blocks = {}

    for attack, name in GRAPH_ATTACKS:

        flags = {"fit_attacks": [other for other in attacks if other != attack]}

        columns = []

        for dataset in GRAPH_DATASETS:

            calls = [results.folds(dataset, attack, defense, **({} if defense == "statistical" else flags)) for _, defense, _ in detectors]

            entries = [(found, entry) for found, (_, _, entry) in zip(calls, detectors)]

            fpr = [percent(fold_mean(found, entry, "clean_rejection")) for found, entry in entries]

            tpr = marked_percent([fold_mean(found, entry, "detection_rate") for found, entry in entries], highest=True)

            asr = marked([fold_mean(found, entry, "asr_after") for found, entry in entries])

            columns.append(list(zip(fpr, tpr, asr)))

        blocks[name] = [[label, *(cell for column in columns for cell in column[position])] for position, (label, _, _) in enumerate(detectors)]

    return dataset_rows(blocks, "multirow")
