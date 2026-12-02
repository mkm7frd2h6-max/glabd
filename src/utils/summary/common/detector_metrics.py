"""The detector cells that several tables share.

A cell is a mean over the five folds of one entry's metric. The poisoned
model's CA and ASR open tab:results, tab:gat, tab:gta and tab:fusion; a
detector's FPR, TPR, AUC and ASR fill tab:results, tab:gat and tab:gta;
tab:hybrid, tab:fusion and tab:gat_penalty compare the spectral, feature and
multi-domain detectors; tab:domain_transfer and tab:domain_pairs average a
detector over the five attacks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, DefenseCall, StoredResults, fold_mean
from src.utils.summary.common.table_cells import half_up, percent


def poisoned_model_cells(statistical: list[DefenseCall]) -> list[str]:
    """The poisoned model's CA and ASR without a defense, five-fold means.

    They are the accuracy and asr_before the statistical calls measured on
    the clean and the triggered test graphs.
    """
    return [half_up(fold_mean(statistical, "statistical", "accuracy"), 3), half_up(fold_mean(statistical, "statistical", "asr_before"), 3)]


def detector_cells(calls: list[DefenseCall], entry: str, asr: str) -> list[str]:
    """A detector's FPR and TPR in %, its AUC, and its ASR cell, already marked.

    The first three are five-fold means of the entry's clean_rejection,
    detection_rate and roc_auc.
    """
    return [percent(fold_mean(calls, entry, "clean_rejection")), percent(fold_mean(calls, entry, "detection_rate")), half_up(fold_mean(calls, entry, "roc_auc"), 3), asr]


def three_detectors(results: StoredResults, dataset: str, attack: str, metric: str, weight: float = 0.0, model: str = "GCN") -> list[float]:
    """One metric of the spectral, feature and multi-domain detectors.

    Each value is a mean over the five folds. The spectral detector is the
    neural detector (entry mlp of the neural call); the feature and
    multi-domain detectors are the entries feature and fused of the hybrid
    call. weight is GTA's penalty weight.
    """
    return [fold_mean(results.folds(dataset, attack, defense, model, weight), entry, metric) for defense, entry in (("neural", "mlp"), ("hybrid", "feature"), ("hybrid", "fused"))]


def attack_mean(results: StoredResults, dataset: str, defense: str, entry: str, metric: str, **flags: Any) -> float:
    """One entry's metric on a GCN dataset, averaged over the five attacks.

    Each attack gives the mean over its five folds; flags select the calls.
    """
    return float(np.mean([fold_mean(results.folds(dataset, attack, defense, **flags), entry, metric) for attack, _ in GRAPH_ATTACKS]))
