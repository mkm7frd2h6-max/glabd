"""What runs and defense calls write, and the reader of a defense's decisions.

A training run writes result.json and, under --save_model, its weights and
trigger; a defense call writes decisions.csv and metrics.json.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
import json
import csv

import numpy as np
import torch

from src.utils.run_helper import CLEAN_MODEL, VICTIM_MODEL, checkpoint_path, config_digest, recorded, result_path, run_environment, run_mode, trigger_path
from src.params.results_params import CleanTestResult, ExperimentResults, TrainingHistory
from src.params.training_params import TrainingConfig, get_trigger_training_params
from src.params.backdoor_context_params import BackdoorContext
from src.defenses import Decisions


def build_config_snapshot(
    args: Any,
    trigger_results: ExperimentResults | None = None,
    trigger_params: Any | None = None,
) -> dict[str, Any]:
    """The config_snapshot of a run's result.json.

    Every parsed flag, plus config_digest, environment and warmup_epochs;
    with trigger_params, also trigger_params and resolved_motif, which
    trigger_results must then give.
    """
    snapshot = {**vars(args), "config_digest": config_digest(args), "environment": run_environment(args.device), "warmup_epochs": get_trigger_training_params(args).warmup_epochs}

    if trigger_params is not None:

        snapshot["resolved_motif"] = trigger_results.resolved_motif

        snapshot["trigger_params"] = asdict(trigger_params)

    return snapshot


def save_results(
    run_id: str,
    results: ExperimentResults,
    args: Any,
    test_results: CleanTestResult | None = None,
    trigger_results: ExperimentResults | None = None,
    trigger_params: Any | None = None,
) -> None:
    """Complete a run's record and write it to result.json.

    Under --save_model the weights are saved beside it, as victim.pt for a
    backdoor run and model.pt for a clean one. The JSON leaves the model out
    and stores trigger_path relative to the repository root.

    Args:
        run_id: The run identifier.
        results: What the run produced, completed in place.
        args: Parsed CLI namespace.
        test_results: A clean run's test scores, or None.
        trigger_results: A backdoor run's trigger-stage results, or None.
        trigger_params: The attack's settings dataclass, or None.
    """
    results.config_snapshot = build_config_snapshot(args, trigger_results, trigger_params)

    if test_results is not None:

        results.final_test_acc = test_results.accuracy

    if trigger_results is not None:

        results.absorb_trigger_stage(trigger_results)

    file_path = result_path(run_id)

    file_path.parent.mkdir(parents=True, exist_ok=True)

    if args.save_model:

        weights = VICTIM_MODEL if run_mode(args) == "backdoor" else CLEAN_MODEL

        checkpoint = checkpoint_path(run_id, weights)

        torch.save(results.model.state_dict(), checkpoint)

        print(f"Model saved to {checkpoint}")

    model, results.model = results.model, None

    data = asdict(results)

    results.model = model

    del data["model"]

    data["trigger_path"] = recorded(data["trigger_path"])

    with file_path.open("w", encoding="utf-8") as handle:

        json.dump(data, handle, indent=4)

    print(f"Results saved to {file_path}")


def save_trigger(ctx: BackdoorContext, config: TrainingConfig) -> str | None:
    """Pickle ctx.trigger_model to the run's trigger.pt under --save_model.

    Returns:
        The path written, or None when config.save_model is off.
    """
    if not config.save_model:

        return None

    path = trigger_path(config.run_id)

    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(ctx.trigger_model, path)

    print(f"Trigger model saved to {path}")

    return str(path)


def print_summary(history: TrainingHistory, test_acc: float | None) -> None:
    """Print a training stage's closing table.

    It shows the best clean evaluation accuracy for a stage that tracks ASR,
    else the best validation accuracy, with its epoch, then test_acc (n/a
    when None).
    """
    if history.asr_list:

        best_label, best_value = "Best Clean Acc (eval)", history.best_eval_clean_acc

    else:

        best_label, best_value = "Best Val Accuracy    ", history.best_val_acc

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"  {best_label} : {best_value:.4f}  (epoch {history.best_epoch})")

    final = "n/a" if test_acc is None else f"{test_acc:.4f}"

    print(f"  Final Accuracy        : {final}")
    print("=" * 60)


def _render(value: Any) -> Any:
    """Round a float to six decimals; return any other value unchanged."""
    return round(value, 6) if isinstance(value, float) else value


def write_rows(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    """Write rows to CSV at path, returned, creating missing directories.

    Columns follow their first appearance across the rows; a missing column
    writes an empty cell, and floats are rounded to six decimals.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    fields: list[str] = []

    for row in rows:

        for key in row:

            if key not in fields:

                fields.append(key)

    with path.open("w", newline="") as handle:

        writer = csv.DictWriter(handle, fieldnames=fields)

        writer.writeheader()

        for row in rows:

            writer.writerow({key: _render(row.get(key, "")) for key in fields})

    return path


def save_defense_results(
    location: Path,
    decisions: dict[str, Decisions],
    metrics: dict[str, dict[str, float]],
    record: dict[str, Any],
) -> None:
    """Write what one defense did on a cell and what it measured.

    decisions.csv gets one row per entry and test input: the detector, then
    population, source_id, label, victim_prediction, accepted, prediction and
    score. metrics.json gets record with the metrics under "metrics".

    Args:
        location: The call's directory, created if missing.
        decisions: One entry per detector or variant, keyed by its name.
        metrics: metrics_helper.measure of each entry, keyed the same way.
        record: The cell's identity and the call's settings, so that each
            metrics.json reads on its own.
    """
    decision_fields = ("population", "source_id", "label", "victim_prediction", "accepted", "prediction", "score")

    location.mkdir(parents=True, exist_ok=True)

    with (location / "decisions.csv").open("w", newline="", encoding="utf-8") as handle:

        writer = csv.writer(handle)

        writer.writerow(("detector", *decision_fields))

        for name, entry in decisions.items():

            columns = [np.asarray(getattr(entry, field)) for field in decision_fields]

            for values in zip(*columns):

                writer.writerow((name, *(value.item() for value in values)))

    payload = {**record, "metrics": metrics}

    (location / "metrics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def load_decisions(location: Path) -> dict[str, Decisions]:
    """The Decisions save_defense_results wrote, per entry in file order."""
    with (location / "decisions.csv").open(encoding="utf-8") as handle:

        rows = list(csv.DictReader(handle))

    names = list(dict.fromkeys(row["detector"] for row in rows))

    kinds = {"population": str, "source_id": int, "label": int, "victim_prediction": int, "accepted": lambda value: value == "True", "prediction": int, "score": float}

    return {name: Decisions(**{field: np.array([kinds[field](row[field]) for row in rows if row["detector"] == name]) for field in kinds}) for name in names}


def print_defense_summary(metrics: dict[str, dict[str, float]]) -> None:
    """Print each entry's CA, FPR, TPR and ASR before and after the defense."""
    print("\n" + "=" * 60)
    print("  Defense results")
    print("=" * 60)

    for name, row in metrics.items():

        print(f"  {name:<16} CA {row['accuracy_after']:.4f}  FPR {row['clean_rejection']:.4f}  TPR {row['detection_rate']:.4f}  ASR {row['asr_before']:.4f} -> {row['asr_after']:.4f}")

    print("=" * 60)
