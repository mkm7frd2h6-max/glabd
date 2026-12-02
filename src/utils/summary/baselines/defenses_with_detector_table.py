"""tab:combined_detail: each baseline defense alone and behind a detector."""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.table_cells import dash, dataset_rows, half_up, marked, percent
from src.utils.summary.baselines.defended_conditions import condition_folds, defended
from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:combined_detail, per dataset one per condition.

    The conditions of defended, as Defense (None, XGBD, RS, GraphProt-T) and
    Detector (None, Neural, Multi-domain): the clean graphs accepted (%), the
    CA on the accepted graphs and the CA, and the triggered graphs accepted
    (%), the ASR on the accepted graphs and the ASR. Each is the mean over the
    five folds of per-fold means over the five attacks (condition_folds),
    GCN victims; -- where no graph was accepted in any fold. Of the eleven
    defended conditions the highest CA and the lowest ASR are best. The first
    three datasets stand in the left panel, the last three in the right one.
    """
    conditions = (("none", "None", "None"), ("mlp", "None", "Neural"), ("fused", "None", "Multi-domain"), ("xgbd", "XGBD", "None"), ("mlp+xgbd", "XGBD", "Neural"), ("fused+xgbd", "XGBD", "Multi-domain"), ("rs", "RS", "None"), ("mlp>rs", "RS", "Neural"), ("fused>rs", "RS", "Multi-domain"), ("gp_T", "GraphProt-T", "None"), ("mlp>gp_T", "GraphProt-T", "Neural"), ("fused>gp_T", "GraphProt-T", "Multi-domain"))

    rates = ("clean_acceptance", "ca_on_accepted", "ca", "triggered_acceptance", "asr_on_accepted", "asr")

    rows = defended(results)

    blocks = {}

    for dataset in GRAPH_DATASETS:

        means, cells = {}, {}

        for condition, _, _ in conditions:

            for rate in rates:

                folds = condition_folds(rows, dataset, condition, rate)

                means[(condition, rate)] = float(np.mean(list(folds.values()))) if folds else float("nan")

                cells[(condition, rate)] = dash(means[(condition, rate)], percent if rate.endswith("acceptance") else lambda value: half_up(value, 3))

        protected = [condition for condition, _, _ in conditions if condition != "none"]

        for rate, highest in (("ca", True), ("asr", False)):

            for condition, cell in zip(protected, marked([means[(condition, rate)] for condition in protected], highest=highest)):

                cells[(condition, rate)] = cell

        blocks[dataset] = [[f"\\multirow{{3}}{{*}}{{{defense}}}" if position % 3 == 0 else "", detector, *(cells[(condition, rate)] for rate in rates)] for position, (condition, defense, detector) in enumerate(conditions)]

    return dataset_rows(blocks, "rotated", panels=2)
