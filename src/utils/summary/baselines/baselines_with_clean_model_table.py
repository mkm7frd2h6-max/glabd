"""tab:clean_controls: three baseline defenses read with the clean model.

How often RS, subsampling and GraphProt-T send graphs to the target class
when the model behind them was never poisoned.
"""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults, fold_mean
from src.utils.summary.common.table_cells import half_up, row
from src.defenses import CLEAN, Decisions


def outside_share(decisions: Decisions, target: int) -> float:
    """The share of the clean graphs outside the target class sent to it."""
    outside = (decisions.population == CLEAN) & (decisions.label != target)

    return float((decisions.accepted & (decisions.prediction == target))[outside].mean())


def target_share(decisions: Decisions, target: int) -> float:
    """The share of all clean test graphs sent to the target class."""
    return float((decisions.prediction[decisions.population == CLEAN] == target).mean())


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:clean_controls, one per dataset.

    GCN victims, five-fold means of a share sent to the target class:
    - RS: of the clean test graphs outside the target class, under the noise
      of RS (outside_share of the entry rs), read by the clean model of the
      fold (the rs call of attack none) and by each attack's poisoned model;
      both must read the same graphs;
    - Subsampling: of each attack's triggered test graphs, read by a clean
      model trained and smoothed under subsampling (asr_after of the entry
      clean_smoothed);
    - GraphProt-T: of all clean test graphs (target_share of the entry T),
      read by the clean model and by each attack's poisoned model.

    Raises:
        ValueError: If a poisoned and the clean model's RS calls read other
            clean test graphs.
    """
    lines = []

    for dataset in GRAPH_DATASETS:

        target = results.call(dataset, GRAPH_ATTACKS[0][0], 0, "statistical").flags["target_class"]

        clean_rs = [call.decisions()["rs"] for call in results.folds(dataset, "none", "rs")]

        clean_graphprot = [call.decisions()["T"] for call in results.folds(dataset, "none", "graphprot")]

        rs, subsampling, graphprot = [], [], []

        for attack, _ in GRAPH_ATTACKS:

            poisoned_rs = [call.decisions()["rs"] for call in results.folds(dataset, attack, "rs")]

            for fold, (base, decisions) in enumerate(zip(clean_rs, poisoned_rs)):

                if not np.array_equal(decisions.source_id[decisions.population == CLEAN], base.source_id[base.population == CLEAN]):

                    raise ValueError(f"{dataset} {attack} fold {fold}: RS read other test graphs than with the clean model")

            rs.append(half_up(np.mean([outside_share(decisions, target) for decisions in poisoned_rs]), 3))

            subsampling.append(half_up(fold_mean(results.folds(dataset, attack, "subsampling"), "clean_smoothed", "asr_after"), 3))

            graphprot.append(half_up(np.mean([target_share(call.decisions()["T"], target) for call in results.folds(dataset, attack, "graphprot")]), 3))

        clean = [half_up(np.mean([outside_share(decisions, target) for decisions in clean_rs]), 3), half_up(np.mean([target_share(decisions, target) for decisions in clean_graphprot]), 3)]

        lines.append(row(dataset, clean[0], *rs, *subsampling, clean[1], *graphprot))

    return lines
