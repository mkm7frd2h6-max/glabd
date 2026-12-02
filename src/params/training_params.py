"""Settings of a training phase: clean model, victim or trigger stage."""

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of one training phase.

    The trigger stage's settings differ from the victim's only in epochs,
    warmup_epochs, framework, shadow_lr and train_subsample_ratio.

    Attributes:
        device: Torch device the phase trains on.
        batch_size: Mini-batch size of the loaders the phase builds itself:
            the poisoned training set and Motif's shadow data.
        lr: Adam learning rate of the trained model and of the surrogate.
        epochs: Epoch budget: --epochs for a clean model or the victim,
            --trigger_epochs for the trigger stage.
        weight_decay: Adam L2 weight decay.
        patience: Epochs without a selection after which training stops,
            when early_stopping is on.
        task: "graph" or "node".
        warmup_epochs: Clean epochs the surrogate is fitted for before trigger
            optimisation; SBA and Motif do not read it.
        save_model: Whether the trigger stage saves the trigger.
        seed: Run seed; the poison draws and the training subsampler are
            seeded with it.
        framework: Attack whose trigger loop runs (--attack).
        run_id: Run identifier (<kind>/<name>), which places the saved
            trigger.
        early_stopping: Whether training stops after patience epochs
            without a selection.
        selection_metric: Which epoch's weights the model keeps: the lowest
            validation loss ("val_loss"), the last epoch to reach the
            highest validation accuracy ("val_accuracy") or the last epoch
            of the budget ("last_epoch").
        shadow_lr: Learning rate of Motif's teacher and shadow; None
            follows lr.
        train_subsample_ratio: Share of node pairs each training graph keeps
            under randomized-subsampling training; 0 trains on whole graphs.
    """

    device: str
    batch_size: int
    lr: float
    epochs: int
    weight_decay: float
    patience: int
    task: str = "graph"
    warmup_epochs: int = 0
    save_model: bool = False
    seed: int = 42
    framework: str = "gta"
    run_id: str | None = None
    early_stopping: bool = True
    selection_metric: str = "val_loss"
    shadow_lr: float | None = None
    train_subsample_ratio: float = 0.0

    @property
    def effective_shadow_lr(self) -> float:
        """Motif's teacher and shadow learning rate: shadow_lr, else lr."""
        return self.lr if self.shadow_lr is None else self.shadow_lr


def get_model_training_params(args: Any, run_id: str | None = None) -> TrainingConfig:
    """Build the training settings of a clean model or of the victim.

    Args:
        args: Parsed CLI namespace; without train_subsample_ratio it is 0.
        run_id: Identifier of the run, or None for settings that save
            nothing.
    """
    return TrainingConfig(selection_metric=args.selection_metric, device=args.device, batch_size=args.batch_size, lr=args.lr, epochs=args.epochs, weight_decay=args.weight_decay, patience=args.patience, save_model=args.save_model, task=args.task, seed=args.seed, run_id=run_id, early_stopping=not args.disable_early_stopping, train_subsample_ratio=getattr(args, "train_subsample_ratio", 0.0))


def get_trigger_training_params(args: Any, run_id: str | None = None) -> TrainingConfig:
    """Build the trigger stage's training settings from the victim's.

    epochs is --trigger_epochs and subsampling is off. warmup_epochs is
    --warmup_epochs when given, else --epochs for GTA, TRAP and DPSBA,
    whose surrogate is fitted on the clean split first, and 0 otherwise.

    Args:
        args: Parsed CLI namespace.
        run_id: Identifier of the run, or None for settings that save
            nothing.
    """
    return replace(get_model_training_params(args, run_id), epochs=args.trigger_epochs, warmup_epochs=args.warmup_epochs if args.warmup_epochs is not None else args.epochs if args.attack in ("gta", "trap", "dpsba") else 0, framework=args.attack, shadow_lr=args.shadow_lr, train_subsample_ratio=0.0)
