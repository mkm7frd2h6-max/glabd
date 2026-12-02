"""What a trigger does to each test graph, and what the models make of it.

edit_rows joins each triggered test graph's edits, which the statistical call
wrote to edits.csv, with the poisoned model's class and the neural detector's
verdict on it. clean_model_rates reads the classes that
inputs/clean_model_replay.py replayed through the clean model of the fold.
tab:trigger_effects reads both per attack; the GTA tables and fig:edits read
them per penalty weight.
"""

from __future__ import annotations

from collections.abc import Callable
from collections import defaultdict
from functools import cache
from typing import Any

import numpy as np

from src.utils.summary.common.stored_results import StoredResults
from src.defenses import TRIGGERED


@cache
def edit_rows(results: StoredResults, dataset: str, attack: str, weight: float) -> list[dict[str, Any]]:
    """Every triggered test graph of a GCN cell, over the five folds.

    A row holds the graph's fold and every column of its line in the
    statistical call's edits.csv as a number (edges_added, edges_removed,
    feature_entries_changed, descriptor_change_z2 and, for GTA,
    proposed_edges), and two verdicts from the neural call's decisions:
    victim_to_target (the poisoned model sends the triggered graph to the
    target class) and mlp_flagged (the neural detector rejects it).

    Raises:
        ValueError: If a fold's edits and the neural call's triggered graphs
            are not the same graphs.
    """
    rows = []

    for statistical, neural in zip(results.folds(dataset, attack, "statistical", weight=weight), results.folds(dataset, attack, "neural", weight=weight)):

        mlp = neural.decisions()["mlp"]

        triggered = mlp.population == TRIGGERED

        verdicts = dict(zip(mlp.source_id[triggered].tolist(), zip(mlp.victim_prediction[triggered] == neural.flags["target_class"], ~mlp.accepted[triggered])))

        edits = statistical.rows("edits")

        if sorted(int(edit["source_id"]) for edit in edits) != sorted(verdicts):

            raise ValueError(f"{statistical.location}: the edits are not the triggered graphs of {neural.location}")

        for edit in edits:

            to_target, flagged = verdicts[int(edit["source_id"])]

            rows.append({"fold": statistical.flags["fold"], **{key: float(value) if value != "" else float("nan") for key, value in edit.items()}, "victim_to_target": float(to_target), "mlp_flagged": float(flagged)})

    return rows


def fold_means(rows: list[dict[str, Any]], value: Callable[[dict[str, Any]], float]) -> list[float]:
    """The mean of value(row) in each fold, in fold order."""
    folds = defaultdict(list)

    for row in rows:

        folds[row["fold"]].append(value(row))

    return [float(np.mean(folds[fold])) for fold in sorted(folds)]


def pooled_mean(rows: list[dict[str, Any]], value: Callable[[dict[str, Any]], float], keep: Callable[[dict[str, Any]], bool]) -> float:
    """The mean of value(row) over the rows keep selects, all folds pooled.

    A subset such as the graphs that gain no edge can hold a handful of
    graphs in one fold, so its rate is taken over all of them together; NaN
    when the subset is empty.
    """
    kept = [value(row) for row in rows if keep(row)]

    return float(np.mean(kept)) if kept else float("nan")


def clean_model_rates(results: StoredResults, dataset: str, attack: str, weight: float) -> dict[str, float]:
    """The clean model's target share on a GCN cell's triggered test graphs.

    The replay runs each fold's trigger through the clean model of the fold
    and through the poisoned model. The poisoned model's shares must be the
    ASR (asr_before) and the floor (asr_floor) that the neural call stored,
    so the clean model read the same graphs.

    Returns:
        Five-fold means of the share of the triggered graphs' clean versions
        (clean) and of the triggered graphs (triggered) that the clean model
        assigns to the target class.

    Raises:
        ValueError: If the replayed graphs or the poisoned model's shares are
            not the stored ones.
    """
    shares = defaultdict(list)

    for call in results.folds(dataset, attack, "neural", weight=weight):

        target = call.flags["target_class"]

        rows = results.responses(call)

        mlp = call.decisions()["mlp"]

        if sorted(row["source_id"] for row in rows) != sorted(mlp.source_id[mlp.population == TRIGGERED].tolist()):

            raise ValueError(f"{call.location}: the replayed graphs are not the call's triggered graphs")

        for column, stored in (("poisoned_model_triggered", "asr_before"), ("poisoned_model_clean", "asr_floor")):

            replayed = float(np.mean([row[column] == target for row in rows]))

            if abs(replayed - call.metric("mlp", stored)) > 1e-9:

                raise ValueError(f"{call.location}: replayed {column} share {replayed} against stored {stored}")

        shares["clean"].append(float(np.mean([row["clean_model_clean"] == target for row in rows])))

        shares["triggered"].append(float(np.mean([row["clean_model_triggered"] == target for row in rows])))

    return {key: float(np.mean(values)) for key, values in shares.items()}
