"""tab:trigger_effects: what each trigger changes, and which models it moves.

The trigger's edits per triggered test graph, and the share of the graphs
sent to the target class by the poisoned model without the trigger and by
the clean model with and without it.
"""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults, fold_mean
from src.utils.summary.common.trigger_edits import clean_model_rates, edit_rows, fold_means
from src.utils.summary.common.table_cells import dataset_rows, half_up, percent


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:trigger_effects, one per dataset and attack.

    GCN victims, every cell a mean over the five folds:
    - Trigger edits, per triggered test graph (edit_rows): edges added and
      removed, the share whose topology changes (an edge added or removed)
      and the descriptor change of eq. (13) (descriptor_change_z2);
    - Poisoned, No trigger: the poisoned model's target share on the
      triggered graphs' clean versions (asr_floor of the statistical call);
    - Clean model, No trigger and Trigger: clean_model_rates. The share
      without the trigger does not depend on the attack and fills one cell
      per dataset.
    The first three datasets stand in the left panel, the last three in the
    right one.

    Raises:
        ValueError: If the clean model's share without the trigger differs
            between the attacks of a dataset.
    """
    blocks = {}

    for dataset in GRAPH_DATASETS:

        clean = {attack: clean_model_rates(results, dataset, attack, 0.0) for attack, _ in GRAPH_ATTACKS}

        untriggered = {half_up(rates["clean"], 3) for rates in clean.values()}

        if len(untriggered) != 1:

            raise ValueError(f"{dataset}: the clean model reads other clean versions per attack")

        blocks[dataset] = []

        for position, (attack, name) in enumerate(GRAPH_ATTACKS):

            rows = edit_rows(results, dataset, attack, 0.0)

            added = np.mean(fold_means(rows, lambda edit: edit["edges_added"]))

            removed = np.mean(fold_means(rows, lambda edit: edit["edges_removed"]))

            changed = np.mean(fold_means(rows, lambda edit: float(edit["edges_added"] + edit["edges_removed"] > 0)))

            change = np.mean(fold_means(rows, lambda edit: edit["descriptor_change_z2"]))

            floor = fold_mean(results.folds(dataset, attack, "statistical"), "statistical", "asr_floor")

            spanning = f"\\multirow{{{len(GRAPH_ATTACKS)}}}{{*}}{{{next(iter(untriggered))}}}" if position == 0 else ""

            blocks[dataset].append([name, half_up(added, 2), half_up(removed, 2), percent(changed), half_up(change, 2), half_up(floor, 3), spanning, half_up(clean[attack]["triggered"], 3)])

    return dataset_rows(blocks, "rotated", panels=2)
