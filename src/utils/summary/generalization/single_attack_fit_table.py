"""tab:transfer_matrix: the neural detector fitted on one attack only.

Each fold's neural detector is fitted on the triggered graphs of a single
attack (--fit_attacks) and tested on the triggered graphs of every attack.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults, fold_mean
from src.utils.summary.common.table_cells import dataset_rows, marked_percent


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:transfer_matrix, per dataset one per attack fitted on.

    Each column is an attack tested on; the cell is the TPR in %
    (detection_rate of the mlp entry), GCN victims, five-fold means. The
    diagonal is the call with the default flags, fitted on the tested attack
    itself. Per dataset and column the highest TPR is best. The first three
    datasets stand in the left panel, the last three in the right one.
    """
    attacks = [attack for attack, _ in GRAPH_ATTACKS]

    blocks = {}

    for dataset in GRAPH_DATASETS:

        tpr = {(fitted, tested): fold_mean(results.folds(dataset, tested, "neural", **({} if fitted == tested else {"fit_attacks": [fitted]})), "mlp", "detection_rate") for fitted in attacks for tested in attacks}

        columns = {tested: marked_percent([tpr[(fitted, tested)] for fitted in attacks], highest=True) for tested in attacks}

        blocks[dataset] = [[name, *(columns[tested][position] for tested in attacks)] for position, (_, name) in enumerate(GRAPH_ATTACKS)]

    return dataset_rows(blocks, "multirow", panels=2)
