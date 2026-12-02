"""Building the Motif-Backdoor trigger and choosing the graphs to poison."""

from __future__ import annotations

from src.attacks.graph.MOTIF.trigger import MOTIF_EDGES, MotifTrigger
from src.attacks.graph.MOTIF.shadow_classifier import fit_shadow
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import select_poison_graphs
from src.params.results_params import ExperimentResults
from src.params.training_params import TrainingConfig
from src.utils.results_helper import save_trigger
from src.params.attack_params import MotifParams
from torch_geometric.loader import DataLoader
from dataclasses import replace
from train import train_model
import torch.nn as nn
import numpy as np


def train_trigger_model(surrogate_model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: TrainingConfig, motif_params: MotifParams, ctx: BackdoorContext) -> ExperimentResults:
    """Choose the motif, fit its placement models, build the trigger, poison.

    The motif comes from the training-only census; a clean teacher is
    trained and the shadow distilled from it, both at
    config.effective_shadow_lr (--shadow_lr, else --lr).

    Args:
        surrogate_model: A fresh model, trained here as the clean teacher.
        train_loader: The clean training split; its order defines the poison
            indices.
        val_loader: The validation split, which selects the teacher's and the
            shadow's epochs.
        config: Training settings; seed drives the choice of the poisoned
            graphs.
        motif_params: The Motif settings.
        ctx: The run's context; trigger_model, poison_idx and
            poison_selection are set.

    Returns:
        The saved trigger's path and the chosen motif
        (experiment_protocol["selected_motif"]).
    """
    selected = MotifTrigger.choose_motif(list(train_loader.dataset), motif_params.target_class)

    train_model(surrogate_model, train_loader, val_loader, replace(config, lr=config.effective_shadow_lr))

    surrogate_model.eval().requires_grad_(False)

    shadow = fit_shadow(surrogate_model, train_loader, val_loader, config)

    size = int(selected[1])

    trigger = MotifTrigger(MOTIF_EDGES[selected], size, shadow, dc_num=motif_params.dc_num)

    trigger.eval().requires_grad_(False)

    ctx.trigger_model = trigger

    ctx.poison_idx, _, ctx.poison_selection = select_poison_graphs(list(train_loader.dataset), motif_params.target_class, size, motif_params.poison_rate, np.random.default_rng(config.seed), motif_params.poison_budget_basis)

    print(f"[Motif] motif={selected} (requested {motif_params.motif}, {motif_params.motif_selection}) trigger_size={size} dc_num={motif_params.dc_num} poisoned_graphs={len(ctx.poison_idx)}/{ctx.poison_selection.n_train_graphs}")

    return ExperimentResults(trigger_path=save_trigger(ctx, config), experiment_protocol={"selected_motif": selected})
