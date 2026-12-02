"""tab:hybrid: the spectral, feature and multi-domain detectors per attack.

The neural detector on the spectral descriptor, the same network on the
cosine descriptor, and the multi-domain detector on both.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults
from src.utils.summary.common.table_cells import dataset_rows, marked, marked_percent
from src.utils.summary.common.detector_metrics import three_detectors


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:hybrid, one per dataset and attack.

    The TPR in % (detection_rate) and the ASR with the detector (asr_after)
    of the spectral, feature and multi-domain detectors (three_detectors),
    GCN victims without the penalty, five-fold means. Per row and metric the
    highest TPR and the lowest ASR are best.
    """
    blocks = {}

    for dataset in GRAPH_DATASETS:

        blocks[dataset] = []

        for attack, name in GRAPH_ATTACKS:

            tpr = marked_percent(three_detectors(results, dataset, attack, "detection_rate"), highest=True)

            asr = marked(three_detectors(results, dataset, attack, "asr_after"))

            blocks[dataset].append([name, *tpr, *asr])

    return dataset_rows(blocks, "rotated")
