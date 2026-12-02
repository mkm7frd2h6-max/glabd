"""Every defense alone and behind a detector, rebuilt from the stored decisions.

tab:combined_detail prints the six rates of each condition, and
tab:costgain the change each brings against the undefended model.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, GRAPH_DATASETS, StoredResults
from src.utils.metrics_helper import in_series, measure


@cache
def defended(results: StoredResults) -> list[dict[str, Any]]:
    """The six rates of every condition on every GCN cell and fold.

    The conditions are built from the decisions of the cell's calls with the
    default flags: none (the poisoned model accepts and classifies every
    graph); stat, mlp and fused (a detector alone); xgbd, rs and gp_T
    (GraphProt-T) alone; and the neural (mlp) or multi-domain (fused)
    detector in front of xgbd (+), rs (>) and gp_T (>). In front means
    in_series: a graph passes only if both accept it and the second defense
    classifies it, so with XGBD a graph either flags is rejected.

    Returns:
        One row per dataset, attack, fold and condition with the rates of
        measure: clean_acceptance (1 - clean_rejection), ca_on_accepted
        (accuracy_accepted), ca (accuracy_after), triggered_acceptance
        (1 - detection_rate), asr_on_accepted (asr_accepted) and asr
        (asr_after). A rejected graph counts as misclassified and as a
        failed attack.
    """
    rows = []

    for dataset in GRAPH_DATASETS:

        for attack, _ in GRAPH_ATTACKS:

            for statistical, neural, hybrid, xgbd, rs, graphprot in zip(*(results.folds(dataset, attack, defense) for defense in ("statistical", "neural", "hybrid", "xgbd", "rs", "graphprot"))):

                mlp = neural.decisions()["mlp"]

                fused = hybrid.decisions()["fused"]

                rejector = xgbd.decisions()["xgbd"]

                smoothing = rs.decisions()["rs"]

                subgraphs = graphprot.decisions()["T"]

                conditions = {"none": replace(mlp, accepted=np.ones_like(mlp.accepted), prediction=mlp.victim_prediction), "stat": statistical.decisions()["statistical"], "mlp": mlp, "fused": fused, "xgbd": rejector, "mlp+xgbd": in_series(mlp, rejector), "fused+xgbd": in_series(fused, rejector), "rs": smoothing, "mlp>rs": in_series(mlp, smoothing), "fused>rs": in_series(fused, smoothing), "gp_T": subgraphs, "mlp>gp_T": in_series(mlp, subgraphs), "fused>gp_T": in_series(fused, subgraphs)}

                for name, decisions in conditions.items():

                    measured = measure(decisions, statistical.flags["target_class"])

                    rows.append({"dataset": dataset, "attack": attack, "fold": statistical.flags["fold"], "condition": name, "clean_acceptance": 1.0 - measured["clean_rejection"], "ca_on_accepted": measured["accuracy_accepted"], "ca": measured["accuracy_after"], "triggered_acceptance": 1.0 - measured["detection_rate"], "asr_on_accepted": measured["asr_accepted"], "asr": measured["asr_after"]})

    return rows


def condition_folds(rows: list[dict[str, Any]], dataset: str, condition: str, rate: str) -> dict[int, float]:
    """Per fold, one rate of a condition on a dataset, the mean over attacks.

    An attack where the rate is undefined (NaN, such as the ASR on accepted
    graphs when none is accepted) is left out of its fold.
    """
    folds = defaultdict(list)

    for found in rows:

        if found["dataset"] == dataset and found["condition"] == condition and not np.isnan(found[rate]):

            folds[found["fold"]].append(found[rate])

    return {fold: float(np.mean(values)) for fold, values in folds.items()}
