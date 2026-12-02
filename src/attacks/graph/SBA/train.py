"""Building the SBA trigger and choosing the graphs to poison."""

from __future__ import annotations

from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import select_poison_graphs
from src.attacks.graph.SBA.trigger import SBASubgraphTrigger
from src.params.results_params import ExperimentResults
from src.params.training_params import TrainingConfig
from src.utils.results_helper import save_trigger
from src.params.attack_params import SBAParams
from torch_geometric.loader import DataLoader
import torch.nn as nn
import numpy as np


def train_trigger_model(surrogate_model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: TrainingConfig, sba_params: SBAParams, ctx: BackdoorContext) -> ExperimentResults:
    """Build the SBA trigger, choose the poisoned graphs and save the trigger.

    Args:
        surrogate_model: Unused; SBA needs no surrogate.
        train_loader: The clean training split; its dataset order defines the
            indices of the poisoned graphs.
        val_loader: Unused.
        config: Training settings; seed drives the choice of the poisoned
            graphs and run_id names where the trigger is saved.
        sba_params: Size, edge probability and seed of the subgraph, the target
            class and the poisoning budget.
        ctx: The run's context; trigger_model, poison_idx and
            poison_selection are set on it.

    Returns:
        An ExperimentResults holding only the path of the saved trigger.
    """
    print("=== STEP 1: TRIGGER GENERATION (SBA, static subgraph) ===")

    graphs = list(train_loader.dataset)

    subgraph_edges = SBASubgraphTrigger.generate_subgraph(sba_params.trigger_size, prob=sba_params.prob, seed=sba_params.seed)

    trigger = SBASubgraphTrigger(subgraph_edges, sba_params.trigger_size, seed=sba_params.seed)

    rng = np.random.default_rng(config.seed)

    poison_idx, _, selection = select_poison_graphs(graphs, sba_params.target_class, sba_params.trigger_size, sba_params.poison_rate, rng, sba_params.poison_budget_basis)

    ctx.trigger_model = trigger

    ctx.poison_idx = poison_idx

    ctx.poison_selection = selection

    print(f"[SBA] trigger_size={sba_params.trigger_size} subgraph_edges={len(subgraph_edges)} budget_basis={selection.basis} poisoned_graphs={len(poison_idx)}/{selection.n_train_graphs} eligible={selection.n_eligible}")

    print("=== SBA TRIGGER GENERATION COMPLETED ===")

    return ExperimentResults(trigger_path=save_trigger(ctx, config))
