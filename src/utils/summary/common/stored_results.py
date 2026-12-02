"""The stored results every table and figure is read from.

A defense call wrote one directory: under results/defense_runs when every
defense flag was at its default, under defense_ablation_runs when one was
not, and under defense_cost_runs when it timed the defense (--measure_cost).
The directory holds metrics.json (the call's flags, the details the defense
recorded and the metrics of each entry), decisions.csv (what each entry did
with every test graph) and, for some defenses, rows (edits.csv, costs.csv,
calibration.csv) or an array (latent.npy). inputs/clean_model_replay.py
wrote the clean model's classes on each cell's triggered test graphs.

The entries of the calls are statistical (statistical detector), mlp (neural
detector), feature and fused (feature and multi-domain detectors), xgbd, rs,
R, T and TF (GraphProt's strategies), and retrained_smoothed and
clean_smoothed (subsampling's readings). Their metrics
come from src.utils.metrics_helper.measure: accuracy and asr_before are the
poisoned model's CA and ASR without the defense, clean_rejection and
detection_rate the FPR and TPR, roc_auc the AUC, tpr_at_05fpr the TPR at 5%
FPR, asr_floor the poisoned model's target share on the triggered graphs'
clean versions, and accuracy_after and asr_after the CA and ASR with the
defense, a rejected graph counting as misclassified and as a failed attack.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import csv

import numpy as np

from src.utils.run_helper import DEFENSE_ABLATION_RUNS_DIRNAME, DEFENSE_COST_RUNS_DIRNAME, DEFENSE_RUNS_DIRNAME, REPO_ROOT, load_trigger_file, results_root, trigger_path
from src.utils.results_helper import load_decisions
from src.data.data_loader import load_tu_dataset
from src.defenses import Decisions

FOLDS = (0, 1, 2, 3, 4)

GRAPH_DATASETS = (
    "AIDS",
    "MUTAG",
    "NCI1",
    "PROTEINS",
    "ENZYMES",
    "FRANKENSTEIN",
)

GRAPH_ATTACKS = (
    ("sba", "SBA"),
    ("motif", "Motif"),
    ("gta", "GTA"),
    ("trap", "TRAP"),
    ("dpsba", "DPSBA"),
)
"""The attacks: their --attack key and their name in the paper."""

PENALTY_WEIGHTS = (
    (0.0, "$0$"),
    (0.0001, "$10^{-4}$"),
    (0.001, "$10^{-3}$"),
    (0.01, "$10^{-2}$"),
    (0.1, "$10^{-1}$"),
)
"""GTA's spectral penalty weights (--stealth_weight) and their labels."""


class MissingResult(LookupError):
    """Raised when a float needs a defense call or a file that is not stored."""


@dataclass(frozen=True)
class DefenseCall:
    """One stored defense call: the directory it wrote and its metrics.json.

    Attributes:
        location: The call's directory, results/<root>/<defense>/<run>/fold<k>.
        record: Its metrics.json: run_id, flags, details and metrics.
    """

    location: Path
    record: dict[str, Any]

    @property
    def flags(self) -> dict[str, Any]:
        """The call's command line, parsed."""
        return self.record["flags"]

    def metric(self, entry: str, key: str) -> float:
        """One metric of one entry, as measure computed it."""
        return float(self.record["metrics"][entry][key])

    def detail(self, key: str) -> Any:
        """One value the defense recorded beside its decisions."""
        return self.record["details"][key]

    def rows(self, name: str) -> list[dict[str, str]]:
        """The rows the defense wrote as <name>.csv.

        Raises:
            MissingResult: If the defense wrote no such file.
        """
        path = self.location / f"{name}.csv"

        if not path.exists():

            raise MissingResult(f"{path} is not stored")

        with path.open(newline="", encoding="utf-8") as handle:

            return list(csv.DictReader(handle))

    def array(self, name: str) -> np.ndarray:
        """The array the defense stored as <name>.npy.

        Raises:
            MissingResult: If the defense stored no such array.
        """
        path = self.location / f"{name}.npy"

        if not path.exists():

            raise MissingResult(f"{path} is not stored")

        return np.load(path)

    def decisions(self) -> dict[str, Decisions]:
        """What each entry did with every test graph, from decisions.csv.

        Raises:
            MissingResult: If the call stored no decisions.
        """
        if not (self.location / "decisions.csv").exists():

            raise MissingResult(f"{self.location} holds no decisions")

        return load_decisions(self.location)


def holds(call: DefenseCall, criteria: dict[str, Any]) -> bool:
    """Whether a call's flags hold every criterion; a list compares as a set."""
    for key, wanted in criteria.items():

        value = call.flags.get(key)

        if isinstance(wanted, (list, tuple)):

            if sorted(value or ()) != sorted(wanted):

                return False

        elif value != wanted:

            return False

    return True


def response_path(run_id: str, root: Path | None = None) -> Path:
    """Where inputs/clean_model_replay.py writes one run and fold."""
    run_name, fold = Path(run_id).parts[-2:]

    return results_root(root) / "clean_model_response" / run_name / fold / "predictions.csv"


@dataclass(frozen=True, eq=False)
class StoredResults:
    """Every stored defense call of a checkout, found by its flags.

    It is equal only to itself, so that a reader several floats share can
    cache what it read from it.

    Attributes:
        root: The checkout read; None for this one.
        figures: Directory the figures are written to.
        calls: Every defense call, keyed by (dataset, model, attack,
            stealth_weight, fold, defense). Calls run with --experiment_tag
            (debugging, side experiments) are not the paper's and are left out.
        unreadable: metrics.json files that did not parse, as a call still
            being written leaves them; they are left out too.
    """

    root: Path | None
    figures: Path
    calls: dict[tuple, list[DefenseCall]]
    unreadable: int

    @classmethod
    def read(cls, root: Path | None = None, figures: Path | None = None) -> StoredResults:
        """Read every metrics.json under the three defense roots of a checkout.

        Args:
            root: The checkout; this one when None.
            figures: Where the figures go; results/paper_figures when None.
        """
        calls, unreadable = defaultdict(list), 0

        for kind in (DEFENSE_RUNS_DIRNAME, DEFENSE_ABLATION_RUNS_DIRNAME, DEFENSE_COST_RUNS_DIRNAME):

            for path in sorted((results_root(root) / kind).glob("*/*/*/metrics.json")):

                try:

                    call = DefenseCall(path.parent, json.loads(path.read_text(encoding="utf-8")))

                except json.JSONDecodeError:

                    unreadable += 1

                    continue

                if call.flags.get("experiment_tag"):

                    continue

                key = tuple(call.flags[name] for name in ("dataset", "model", "attack", "stealth_weight", "fold", "defense"))

                calls[key].append(call)

        directory = Path(figures) if figures is not None else results_root(root) / "paper_figures"

        return cls(root, directory, dict(calls), unreadable)

    def draws(self, dataset: str, attack: str, fold: int, defense: str, model: str = "GCN", weight: float = 0.0, **flags: Any) -> list[DefenseCall]:
        """The calls of one cell, fold and defense whose flags hold flags.

        Without flags they are the call with every defense flag at its
        default. A flag selects the calls run with that value, such as the
        calls of every subset seed at one share of the clean data. A timed
        call is selected only when flags asks for measure_cost. Attack "none"
        is the clean model; weight is GTA's penalty weight.
        """
        criteria = {"measure_cost": False, **(flags or {"defense_variant": ""})}

        found = self.calls.get((dataset, model, attack, weight, fold, defense), ())

        return [call for call in found if holds(call, criteria)]

    def call(self, dataset: str, attack: str, fold: int, defense: str, model: str = "GCN", weight: float = 0.0, **flags: Any) -> DefenseCall:
        """The one call of a cell, fold, defense and setting, as draws selects.

        Raises:
            MissingResult: If no stored call matches.
            ValueError: If several do, so that a float never mixes two.
        """
        found = self.draws(dataset, attack, fold, defense, model, weight, **flags)

        if not found:

            raise MissingResult(f"no {defense} call for {dataset} {model} {attack} (penalty {weight:g}) fold {fold} with {flags or 'the default flags'}")

        if len(found) > 1:

            raise ValueError(f"{len(found)} {defense} calls for {dataset} {model} {attack} fold {fold} match {flags}: {[str(call.location) for call in found]}")

        return found[0]

    def folds(self, dataset: str, attack: str, defense: str, model: str = "GCN", weight: float = 0.0, **flags: Any) -> list[DefenseCall]:
        """One call per fold for a cell, defense and setting, in fold order."""
        return [self.call(dataset, attack, fold, defense, model, weight, **flags) for fold in FOLDS]

    def fold_draws(self, dataset: str, attack: str, defense: str, **flags: Any) -> list[list[DefenseCall]]:
        """The draws of each fold for one GCN cell and defense, in fold order.

        Without flags each fold holds its one default call.

        Raises:
            MissingResult: If a fold has no call.
        """
        if not flags:

            return [[call] for call in self.folds(dataset, attack, defense)]

        draws = [self.draws(dataset, attack, fold, defense, **flags) for fold in FOLDS]

        for fold, found in zip(FOLDS, draws):

            if not found:

                raise MissingResult(f"no {defense} call for {dataset} {attack} fold {fold} with {flags}")

        return draws

    def responses(self, call: DefenseCall) -> list[dict[str, int]]:
        """Both models' classes on the triggered test graphs of a call.

        Each row is one triggered test graph: source_id, label, and the
        class each model gives its clean version (clean_model_clean,
        poisoned_model_clean) and its triggered version
        (clean_model_triggered, poisoned_model_triggered), as
        inputs/clean_model_replay.py replayed them.

        Raises:
            MissingResult: If the replay has not written the call's fold.
        """
        path = response_path(call.record["run_id"], self.root)

        if not path.exists():

            raise MissingResult(f"{path} is not stored; run inputs/clean_model_replay.py")

        with path.open(newline="", encoding="utf-8") as handle:

            return [{key: int(value) for key, value in row.items()} for row in csv.DictReader(handle)]

    def dataset(self, name: str):
        """One TU dataset, read from the checkout's datasets directory."""
        return load_tu_dataset(name, str((REPO_ROOT if self.root is None else Path(self.root)) / "datasets"))

    def trigger(self, call: DefenseCall):
        """The trigger of a call's run, loaded on the CPU.

        Raises:
            MissingResult: If the run's trigger is not stored.
        """
        path = trigger_path(call.record["run_id"], self.root)

        if not path.exists():

            raise MissingResult(f"{path} is not stored")

        return load_trigger_file(path, "cpu")


def fold_mean(calls: list[DefenseCall], entry: str, key: str) -> float:
    """The mean of one entry's metric over calls, one call per fold."""
    return float(np.mean([call.metric(entry, key) for call in calls]))
