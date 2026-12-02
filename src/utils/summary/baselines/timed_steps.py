"""The timed steps of every defense, from the cost calls.

A cost call (--measure_cost) times each step of a defense on test graphs of
the GTA cell's fold 0 and writes one row of costs.csv per step and input:
its seconds, victim_graph_evaluations (graphs passed through the model) and
flops (operations outside the model plus the model's forward passes).
tab:costgain and tab:costs sum a defense's steps per input.
"""

from __future__ import annotations

from collections import defaultdict

from src.utils.summary.common.stored_results import StoredResults


def cost_rows(results: StoredResults, dataset: str) -> list[dict[str, str]]:
    """Every timed row of a dataset, read from the cost call of each step."""
    owners = {"victim": "statistical", "spectrum": "statistical", "statistical": "statistical", "mlp": "neural", "xgbd": "xgbd", "rs": "rs", "graphprot_plan": "graphprot", "graphprot_queries": "graphprot", "subsampling": "subsampling"}

    rows = []

    for step, defense in owners.items():

        rows += [timed for timed in results.call(dataset, "gta", 0, defense, measure_cost=True).rows("costs") if timed["method"] == step]

    return rows


def per_input(rows: list[dict[str, str]], steps: tuple[str, ...], column: str) -> list[float]:
    """A column summed over a pipeline's steps, per input every step timed."""
    totals, present = defaultdict(float), defaultdict(set)

    for timed in rows:

        if timed["method"] in steps:

            totals[timed["source_id"]] += float(timed[column])

            present[timed["source_id"]].add(timed["method"])

    return [total for source, total in totals.items() if present[source] == set(steps)]
