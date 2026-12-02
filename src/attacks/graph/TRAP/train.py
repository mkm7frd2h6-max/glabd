"""Building the TRAP trigger and choosing the graphs to poison."""

from __future__ import annotations

from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import select_poison_graphs
from src.params.results_params import ExperimentResults
from src.attacks.graph.TRAP.trigger import TRAPTrigger
from src.params.training_params import TrainingConfig
from src.utils.results_helper import save_trigger
from src.params.attack_params import TRAPParams
from torch_geometric.loader import DataLoader
from train import warmup_surrogate
from test import clean_test
import torch.nn as nn
import numpy as np
import torch


def train_trigger_model(surrogate_model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: TrainingConfig, trap_params: TRAPParams, ctx: BackdoorContext) -> ExperimentResults:
    """Fit the surrogate, build the TRAP trigger and choose the poisoned graphs.

    The surrogate trains for config.warmup_epochs epochs on the clean
    training split, its epoch chosen on the validation split, then freezes.

    Args:
        surrogate_model: A fresh surrogate, trained here.
        train_loader: The clean training split; its order defines the poison
            indices.
        val_loader: The validation split, which selects the surrogate's epoch.
        config: Training settings; seed drives the choice of the poisoned
            graphs.
        trap_params: The TRAP settings.
        ctx: The run's context; trigger_model, poison_idx and
            poison_selection are set.

    Returns:
        The saved trigger's path and the surrogate's validation accuracy.
    """
    print("=== STEP 1: TRIGGER GENERATION (TRAP, gradient-guided edge flips) ===")

    device = torch.device(config.device)

    warmup_surrogate(surrogate_model, train_loader, config.warmup_epochs, config.lr, device, task=config.task, val_loader=val_loader, weight_decay=config.weight_decay)

    surrogate_model.eval().requires_grad_(False)

    surrogate_val_acc = clean_test(surrogate_model, val_loader, device, task=config.task, split="val").accuracy

    trigger = TRAPTrigger(surrogate_model, trap_params.trigger_size, trap_params.target_class)

    trigger.eval()

    ctx.trigger_model = trigger

    ctx.poison_idx, _, ctx.poison_selection = select_poison_graphs(list(train_loader.dataset), trap_params.target_class, trap_params.trigger_size, trap_params.poison_rate, np.random.default_rng(config.seed), trap_params.poison_budget_basis)

    print(f"[TRAP] flips={trap_params.trigger_size} surrogate_val_acc={surrogate_val_acc:.4f} budget_basis={ctx.poison_selection.basis} poisoned_graphs={len(ctx.poison_idx)}/{ctx.poison_selection.n_train_graphs} eligible={ctx.poison_selection.n_eligible}")

    print("=== TRAP TRIGGER GENERATION COMPLETED ===")

    return ExperimentResults(trigger_path=save_trigger(ctx, config), surrogate_clean_acc=surrogate_val_acc)
