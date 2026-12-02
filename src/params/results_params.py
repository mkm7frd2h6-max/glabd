"""Records of a run: per-epoch scores, the poison budget and the result JSON.

PoisonBudgetBasis names what --poison_rate is a fraction of: "eligible", the
pool of training graphs the attack may poison, or "train", the whole training
split.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Literal
import math

PoisonBudgetBasis = Literal["eligible", "train"]


@dataclass
class CleanTrainResult:
    """Loss and accuracy of one training epoch.

    Attributes:
        avg_loss: Mean training loss: a model's cross-entropy, or a trigger
            stage's own objective.
        accuracy: Share of the training items classified correctly; 0.0 for
            a trigger stage.
    """

    avg_loss: float
    accuracy: float


@dataclass
class CleanTestResult:
    """Loss and accuracy of a model on one clean split.

    Attributes:
        avg_loss: Mean cross-entropy over the split's items.
        accuracy: Share of the split's items classified correctly.
    """

    avg_loss: float
    accuracy: float


@dataclass(frozen=True)
class PoisonSelection:
    """How many training graphs a run meant to poison, and how many it did.

    The attack's selection builds the record with applied unset; building
    the poisoned training set completes it (with_application).

    Attributes:
        basis: What poison_rate is a fraction of, "eligible" or "train".
        poison_rate: The requested fraction.
        n_train_graphs: Graphs in the training split.
        n_eligible: Graphs of the eligible pool large enough for the trigger.
        basis_denominator: n_eligible or n_train_graphs, per basis.
        requested: The budget, denominator times poison_rate rounded down.
        selected: Graphs drawn from the eligible pool; fewer than requested
            when the pool is smaller.
        selected_source_ids: Dataset indices (source_id) of the selected
            graphs.
        selected_train_indices: Positions of the selected graphs in the
            training split.
        applied: Selected graphs the trigger accepted; None until the
            poisoned training set is built.
        eligible_pool: "nontarget" when the poisoned graphs come from outside
            the target class and are relabelled, "target" for the
            clean-label DPSBA.
    """

    basis: str
    poison_rate: float
    n_train_graphs: int
    n_eligible: int
    basis_denominator: int
    requested: int
    selected: int
    selected_source_ids: tuple[int, ...]
    selected_train_indices: tuple[int, ...] = ()
    applied: int | None = None
    eligible_pool: str = "nontarget"

    @property
    def realised_rate(self) -> float:
        """Poisoned share of the training split, applied / n_train_graphs.

        nan while applied is unset or when the training split is empty.
        """
        if self.applied is None or self.n_train_graphs == 0:

            return math.nan

        return self.applied / self.n_train_graphs

    def with_application(self, applied: int) -> "PoisonSelection":
        """A copy with applied, the selected graphs the trigger accepted."""
        return replace(self, applied=int(applied))

    def as_dict(self) -> dict[str, Any]:
        """Flatten the record for the result JSON.

        n_eligible is named after the pool (n_eligible_<pool>_train_graphs);
        the basis's unit (a fraction of the eligible or of all training
        graphs) and the realised rate with its parts are added.
        """
        poison_budget_units = {"eligible": "fraction_of_eligible_nontarget_train_graphs", "train": "fraction_of_train_graphs"}

        return {"basis": self.basis, "basis_unit": poison_budget_units[self.basis].replace("nontarget", self.eligible_pool), "poison_rate": self.poison_rate, "n_train_graphs": self.n_train_graphs, f"n_eligible_{self.eligible_pool}_train_graphs": self.n_eligible, "basis_denominator": self.basis_denominator, "requested": self.requested, "selected": self.selected, "applied": self.applied, "realised_rate_of_train_graphs": self.realised_rate, "selected_source_ids": list(self.selected_source_ids), "selected_train_indices": list(self.selected_train_indices), "realised_rate_numerator": self.applied, "realised_rate_denominator": self.n_train_graphs}


@dataclass
class BackdoorTestResult:
    """Clean accuracy, ASR and their diagnostics from one backdoor evaluation.

    Attributes:
        avg_loss: Clean loss on the evaluation split.
        clean_accuracy: Clean accuracy on the evaluation split.
        asr: Share of the triggered items predicted as target_class, over
            the non-target items the trigger accepts.
        clean_target_rate: How often target_class is predicted without a
            trigger, over the whole split.
        asr_denominator: How many items asr is averaged over.
        per_class_accuracy: Trigger-free recall per true class.
    """

    avg_loss: float
    clean_accuracy: float
    asr: float
    clean_target_rate: float = 0.0
    asr_denominator: int = 0
    per_class_accuracy: dict[int, float] = field(default_factory=dict)


@dataclass
class TrainingHistory:
    """Per-epoch metrics of one training run, and the epochs that stand out.

    A backdoor evaluation's clean metrics go to the eval_* fields, never to
    val_*. Every list holds one entry per recorded epoch, in order.

    Attributes:
        train_losses: Training loss per epoch; a trigger stage's own
            objective.
        train_accs: Training accuracy per epoch; 0.0 for a trigger stage.
        val_losses: Validation loss per epoch of a clean model or a victim.
        val_accs: Validation accuracy per epoch of a clean model or a victim.
        eval_losses: Clean loss on the backdoor evaluation split per epoch.
        eval_clean_accs: Clean accuracy on that split per epoch.
        asr_list: ASR on that split per epoch.
        clean_target_rates: BackdoorTestResult.clean_target_rate per epoch,
            over another population than asr_list.
        asr_denominators: Items each epoch's ASR is averaged over.
        per_class_accuracies: Trigger-free recall per true class, per epoch.
        best_val_acc: A clean model's highest validation accuracy; a victim's
            validation accuracy at its selected epoch.
        best_eval_clean_acc: Highest clean accuracy on the evaluation split.
        best_clean_acc: Highest clean accuracy tracked: on the validation
            split for a clean model, on the evaluation split otherwise.
        best_epoch: One-based epoch of best_clean_acc, the later on a tie.
        selection_epoch: One-based epoch whose weights were kept, 0 when
            none was; it need not be best_epoch.
    """

    train_losses: list[float] = field(default_factory=list)
    train_accs: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    val_accs: list[float] = field(default_factory=list)
    eval_losses: list[float] = field(default_factory=list)
    eval_clean_accs: list[float] = field(default_factory=list)
    asr_list: list[float] = field(default_factory=list)
    clean_target_rates: list[float] = field(default_factory=list)
    asr_denominators: list[int] = field(default_factory=list)
    per_class_accuracies: list[dict[int, float]] = field(default_factory=list)
    best_val_acc: float = 0.0
    best_eval_clean_acc: float = 0.0
    best_clean_acc: float = 0.0
    best_epoch: int = 0
    selection_epoch: int = 0

    def log_backdoor_epoch(self, train: CleanTrainResult, test: "BackdoorTestResult") -> None:
        """Append one epoch, or trigger-stage step, of backdoor metrics.

        The highest clean accuracy among them sets best_epoch.

        Args:
            train: The epoch's training loss and accuracy; a trigger stage
                passes its own objective with accuracy 0.0.
            test: The backdoor evaluation.
        """
        self.train_losses.append(train.avg_loss)

        self.train_accs.append(train.accuracy)

        self.eval_losses.append(test.avg_loss)

        self.eval_clean_accs.append(test.clean_accuracy)

        self.asr_list.append(test.asr)

        self.clean_target_rates.append(test.clean_target_rate)

        self.asr_denominators.append(test.asr_denominator)

        self.per_class_accuracies.append(dict(test.per_class_accuracy))

        if test.clean_accuracy >= self.best_eval_clean_acc:

            self.best_eval_clean_acc = test.clean_accuracy

            self.best_clean_acc = test.clean_accuracy

            self.best_epoch = len(self.train_losses)

    def record(
        self,
        train: CleanTrainResult,
        val: CleanTestResult,
        test: "BackdoorTestResult | None" = None,
    ) -> None:
        """Append one epoch of a clean model, or of a victim with test.

        A clean model's best_val_acc and best_epoch follow its validation
        accuracy; a victim's best_epoch follows its clean test accuracy, and
        select sets its best_val_acc.

        Args:
            train: The epoch's training loss and accuracy.
            val: The epoch's validation loss and accuracy.
            test: The victim's evaluation on the test split; None for a clean
                model.
        """
        if test is not None:

            self.log_backdoor_epoch(train, test)

            self.val_losses.append(val.avg_loss)

            self.val_accs.append(val.accuracy)

            return

        self.train_losses.append(train.avg_loss)

        self.train_accs.append(train.accuracy)

        self.val_losses.append(val.avg_loss)

        self.val_accs.append(val.accuracy)

        if val.accuracy >= self.best_val_acc:

            self.best_val_acc = val.accuracy

            self.best_clean_acc = val.accuracy

            self.best_epoch = len(self.train_losses)

    def select(self, epoch: int, val: CleanTestResult) -> None:
        """Mark the one-based epoch whose weights are kept.

        A victim also records val's accuracy as best_val_acc.
        """
        self.selection_epoch = epoch

        if self.asr_list:

            self.best_val_acc = val.accuracy


@dataclass
class ExperimentResults:
    """Everything a run produced; save_results writes it to result.json.

    Only the victim's result is written, after absorb_trigger_stage copied
    the trigger stage's record onto it; model is left out of the JSON.

    Attributes:
        history: Per-epoch metrics of the clean model or the victim.
        final_test_acc: Clean test accuracy of the kept weights.
        final_asr: The victim's ASR on the test split; for a trigger stage,
            the deployed trigger's ASR on the surrogate.
        surrogate_asr: The deployed trigger's ASR on the surrogate over the
            validation split; None for SBA, Motif and TRAP.
        surrogate_clean_acc: The surrogate's clean validation accuracy at the
            deployed trigger's step, or after its fitting for TRAP; None for
            SBA and Motif.
        config_snapshot: The run's flags with their digest, its environment
            and, for a backdoor run, the trigger's settings.
        trigger_path: Where the trigger was saved; None when it was not.
        poison_selection: Graph task: PoisonSelection.as_dict of the poison
            budget; None on the node task.
        clean_test_metrics: Graph task: the clean test accuracy with its
            numerator and denominator; None on the node task.
        experiment_protocol: The trigger stage's record of how the trigger
            was built; None for GTA, SBA and TRAP, which keep none.
        model: The trained model with its kept weights.
    """

    history: TrainingHistory = field(default_factory=TrainingHistory)
    final_test_acc: float = 0.0
    final_asr: float = 0.0
    surrogate_asr: float | None = None
    surrogate_clean_acc: float | None = None
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    trigger_path: str | None = None
    poison_selection: dict[str, Any] | None = None
    clean_test_metrics: dict[str, Any] | None = None
    experiment_protocol: dict[str, Any] | None = None
    model: Any | None = field(default=None, repr=False)

    def absorb_trigger_stage(self, trigger_results: "ExperimentResults") -> None:
        """Copy the trigger stage's record onto the victim's result.

        That is the surrogate's ASR and clean accuracy, experiment_protocol
        and trigger_path.
        """
        self.surrogate_asr = trigger_results.surrogate_asr

        self.surrogate_clean_acc = trigger_results.surrogate_clean_acc

        self.experiment_protocol = trigger_results.experiment_protocol

        self.trigger_path = trigger_results.trigger_path

    @property
    def resolved_motif(self) -> str | None:
        """The motif the census picked for a Motif run's trigger, else None."""
        return (self.experiment_protocol or {}).get("selected_motif")
