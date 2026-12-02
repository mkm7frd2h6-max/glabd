"""tab:pool: the detectors with access to a share of all their clean data.

Every set and statistic a detector uses comes from a subset of the fold's
clean training and validation graphs (--clean_pool_fraction).
"""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_DATASETS, MissingResult, StoredResults
from src.utils.summary.clean_data.clean_data_draws import draw_rows, mean_over_folds, per_fold
from src.utils.summary.common.table_cells import dataset_rows, mark_columns


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:pool, one per dataset and share (100, 75, 50, 25, 10%).

    GCN victims, from the draws of each share (draw_rows): the size of the
    clean subset (n_reference_sources of the statistical calls), then FPR,
    TPR and AUC of the statistical detector (statistical call), the neural
    detector (neural call, entry mlp), and the feature and multi-domain
    detectors (hybrid call, entries feature and fused). Each is a mean over
    the five folds of per-fold means over the draws and attacks. Per dataset
    and column the lowest FPR and the highest TPR and AUC are best.

    Raises:
        MissingResult: If a detector's metric is NaN in every draw of a fold.
    """
    detectors = (("statistical", "statistical"), ("neural", "mlp"), ("hybrid", "feature"), ("hybrid", "fused"))

    metrics = (("clean_rejection", ("percent", False)), ("detection_rate", ("percent", True)), ("roc_auc", ("number", True)))

    blocks = {}

    for dataset in GRAPH_DATASETS:

        block, ranking = [], {}

        for share in (1.0, 0.75, 0.5, 0.25, 0.1):

            flags = {"clean_pool_fraction": share} if share < 1.0 else {}

            rows = {defense: draw_rows(results, dataset, defense, tuple(entry for family, entry in detectors if family == defense), ("n_reference_sources",), flags) for defense in ("statistical", "neural", "hybrid")}

            cells = [str(round(100 * share)), str(round(np.mean([row["n_reference_sources"] for row in rows["statistical"]])))]

            for defense, entry in detectors:

                for metric, rank in metrics:

                    folds = per_fold(rows[defense], (entry, metric))

                    if len(folds) < len({row["fold"] for row in rows[defense]}):

                        raise MissingResult(f"{entry} {metric} of {dataset} at share {share:g} is NaN in a fold")

                    ranking[len(cells)] = rank

                    cells.append(mean_over_folds(folds))

            block.append(cells)

        mark_columns(block, ranking)

        blocks[dataset] = block

    return dataset_rows(blocks, "first")
