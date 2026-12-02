"""The defense metrics of one cell, from what a defense did with each input.

measure reports, a rejected input counting neither as correct nor as a
successful attack:

- accuracy, accuracy_after, accuracy_accepted: the victim on the clean
  inputs, then correct and accepted over all and over accepted clean inputs;
- clean_rejection, detection_rate: the clean and triggered inputs rejected;
- asr_before, asr_after, asr_accepted: the victim on the triggered inputs,
  then sent to the target and accepted over all and over accepted ones;
- asr_floor, asr_floor_after, clean_rejection_paired: the same on the
  triggered inputs' own clean versions;
- roc_auc, roc_auc_paired, tpr_at_05fpr: how the scores separate clean
  from triggered.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import rankdata
import numpy as np

from src.defenses import CLEAN, TRIGGERED, Decisions


def _mean(values: np.ndarray) -> float:
    """Mean of a boolean or numeric array, NaN when empty."""
    return float(values.mean()) if values.size else float("nan")


def roc_auc(clean_scores: np.ndarray, backdoor_scores: np.ndarray) -> float:
    """P(backdoored score > clean score), ties half; NaN if either is empty."""
    if clean_scores.size == 0 or backdoor_scores.size == 0:

        return float("nan")

    ranks = rankdata(np.concatenate([clean_scores, backdoor_scores]))

    size = backdoor_scores.size

    return float((ranks[clean_scores.size :].sum() - size * (size + 1) / 2) / (size * clean_scores.size))


def tpr_at_fpr(clean_scores: np.ndarray, backdoor_scores: np.ndarray, budget: float) -> float:
    """True-positive rate at the strictest cut within a false-positive budget.

    The cut is the clean scores' 1 - budget quantile, taken at an observed
    score; NaN when either side is empty.
    """
    if clean_scores.size == 0 or backdoor_scores.size == 0:

        return float("nan")

    tau = float(np.quantile(clean_scores, 1.0 - budget, method="higher"))

    return float((backdoor_scores > tau).mean())


REPLAY_TOLERANCE = 1e-6


class ReplayMismatch(AssertionError):
    """Raised when a replayed ASR contradicts the recorded one."""


def verify_replay(attack: str, recorded_asr: float, replayed_asr: float) -> dict[str, float]:
    """The replay's drift from the recorded ASR, as {"replay_drift": drift}.

    Raises:
        ReplayMismatch: If an attack other than SBA drifts by more than 1e-6.
    """
    drift = abs(replayed_asr - recorded_asr)

    if attack != "sba" and drift > REPLAY_TOLERANCE:

        raise ReplayMismatch(f"{attack}: replayed ASR {replayed_asr:.6f} against recorded {recorded_asr:.6f}; the replay does not reproduce the run and its defense numbers cannot be read. Run the defense on the kind of device the run was trained on.")

    return {"replay_drift": drift}


def measure(decisions: Decisions, target_class: int) -> dict[str, float]:
    """Every metric of the module docstring for one defense on one cell."""
    clean = decisions.population == CLEAN

    triggered = decisions.population == TRIGGERED

    paired = clean & np.isin(decisions.source_id, decisions.source_id[triggered])

    correct = decisions.prediction == decisions.label

    to_target = decisions.prediction == target_class

    accepted = decisions.accepted.astype(bool)

    scored = ~np.isnan(decisions.score)

    def scores(mask: np.ndarray) -> np.ndarray:
        return decisions.score[mask & scored]

    return {"accuracy": _mean((decisions.victim_prediction == decisions.label)[clean]), "accuracy_after": _mean((correct & accepted)[clean]), "accuracy_accepted": _mean(correct[clean & accepted]), "clean_rejection": _mean(~accepted[clean]), "detection_rate": _mean(~accepted[triggered]), "asr_before": _mean((decisions.victim_prediction == target_class)[triggered]), "asr_after": _mean((to_target & accepted)[triggered]), "asr_accepted": _mean(to_target[triggered & accepted]), "asr_floor": _mean((decisions.victim_prediction == target_class)[paired]), "asr_floor_after": _mean((to_target & accepted)[paired]), "clean_rejection_paired": _mean(~accepted[paired]), "roc_auc": roc_auc(scores(clean), scores(triggered)), "roc_auc_paired": roc_auc(scores(paired), scores(triggered)), "tpr_at_05fpr": tpr_at_fpr(scores(clean), scores(triggered), 0.05)}


def in_series(first: Decisions, second: Decisions) -> Decisions:
    """Two defenses in series: an input passes only if both accept it.

    Prediction and score are the second defense's.
    """
    return Decisions(population=second.population, source_id=second.source_id, label=second.label, victim_prediction=second.victim_prediction, accepted=first.accepted & second.accepted, prediction=second.prediction, score=second.score)


@dataclass(frozen=True)
class Threshold:
    """A decision threshold.

    Attributes:
        tau: A score above it is flagged.
        n_cal: Calibration scores behind it.
        attainable: Whether the budget is at least 1 / n_cal and the cut
            is below the largest calibration score.
        at_ceiling: Whether the cut is the largest calibration score.
    """

    tau: float
    n_cal: int
    attainable: bool
    at_ceiling: bool


def empirical_threshold(clean_scores: np.ndarray, alpha: float) -> Threshold:
    """The threshold at the 1 - alpha quantile of clean scores, an observed one.

    tpr_at_fpr places its cut by the same rule.
    """
    tau = float(np.quantile(clean_scores, 1.0 - alpha, method="higher"))

    at_ceiling = bool(tau >= clean_scores.max())

    return Threshold(tau=tau, n_cal=int(clean_scores.size), attainable=alpha >= 1.0 / clean_scores.size and not at_ceiling, at_ceiling=at_ceiling)
