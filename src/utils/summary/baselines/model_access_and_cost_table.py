"""tab:costs: what each defense reads from the model, and its operations."""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.table_cells import count, ranked, row, scientific
from src.utils.summary.baselines.timed_steps import cost_rows, per_input
from src.utils.summary.common.stored_results import StoredResults


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:costs, one per defense, GCN victims on PROTEINS.

    - Model access: the output of the model the defense reads, a fact of the
      method;
    - Model queries: graphs passed through the model per input
      (victim_graph_evaluations summed over the defense's steps, per_input);
      a count that varies between inputs, as XGBD's tree search does, is
      given as its largest value with a less-or-equal sign, the others as
      their median;
    - FLOP: the median operations per input, as in tab:costgain.
    Per column the lowest values of the six defenses are best.
    """
    defenses = (("Model alone", "--", ("victim",)), ("Statistical detector", "none", ("spectrum", "statistical")), ("Neural detector", "none", ("spectrum", "mlp")), ("XGBD", "probabilities", ("xgbd",)), ("RS", "labels", ("rs",)), ("GraphProt-T", "labels", ("graphprot_plan", "graphprot_queries")), ("Subsampling", "training", ("subsampling",)))

    timed = cost_rows(results, "PROTEINS")

    queries, flop = [], []

    for _, _, steps in defenses:

        evaluations = per_input(timed, steps, "victim_graph_evaluations")

        varies = min(evaluations) != max(evaluations)

        queries.append(("$\\le$\\," + count(max(evaluations)) if varies else count(np.median(evaluations)), max(evaluations)))

        flop.append(scientific(np.median(per_input(timed, steps, "flops"))))

    query_cells = [queries[0][0], *ranked([cell for cell, _ in queries[1:]], [key for _, key in queries[1:]], False)]

    flop_cells = [flop[0][0], *ranked([cell for cell, _ in flop[1:]], [key for _, key in flop[1:]], False)]

    return [row(label, access, query, operations) for (label, access, _), query, operations in zip(defenses, query_cells, flop_cells)]
