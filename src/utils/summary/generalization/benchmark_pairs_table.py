"""tab:domain_pairs: the neural and multi-domain detectors from one source to each target.

Each detector is fitted on a single source benchmark (--transfer_from) and
fine-tuned on a quarter of the target's fitting graphs.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults
from src.utils.summary.common.detector_metrics import attack_mean
from src.utils.summary.common.table_cells import percent, row


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:domain_pairs, one per source benchmark.

    On each target, in two panels: the TPR in % (detection_rate) of the
    neural detector (entry mlp) and the multi-domain detector (entry fused of
    the hybrid call) fitted on the source alone and fine-tuned on 25% of the
    target's fitting graphs (--transfer_from source, --fine_tune lower,
    --mlp_fit_fraction 0.25); means over the five attacks of five-fold means
    (attack_mean), GCN victims. The diagonal is the default call, fitted on
    all of the target's fitting graphs alone.
    """
    detectors = (("neural", "mlp"), ("hybrid", "fused"))

    lines = []

    for source in GRAPH_DATASETS:

        cells = []

        for defense, entry in detectors:

            cells += [""] if cells else []

            cells += [percent(attack_mean(results, target, defense, entry, "detection_rate", **({} if target == source else {"transfer_from": [source], "fine_tune": "lower", "mlp_fit_fraction": 0.25}))) for target in GRAPH_DATASETS]

        lines.append(row(source, *cells))

    return lines
