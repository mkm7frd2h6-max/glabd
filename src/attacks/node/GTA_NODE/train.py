"""GTA-Node trigger training: the NLL-only node baseline."""

from __future__ import annotations

from copy import deepcopy

from torch_geometric.loader import DataLoader
import torch.optim as optim
import torch.nn as nn
import torch

from src.utils.node_poison_helper import build_node_attack_inputs, generator_learning_rate, node_attack_protocol_record, select_eval_nodes, select_poison_nodes
from src.attacks.node.GTA_NODE.optimization import GTANodeTrainer, train_gta_node
from src.params.results_params import CleanTrainResult, ExperimentResults
from src.attacks.node.GTA_NODE.generator import GTANodeTrojanNet
from src.params.backdoor_context_params import BackdoorContext
from src.params.training_params import TrainingConfig
from src.params.attack_params import GTANodeParams
from src.attacks.node import GeneratedNodeTrigger
from src.utils.results_helper import save_trigger
from train import warmup_surrogate
from test import bd_test


def _setup(
    loader: DataLoader,
    trigger_model: GTANodeTrojanNet,
    gta_node_params: GTANodeParams,
    config: TrainingConfig,
    device: torch.device,
    surrogate_model: nn.Module,
    optimizer_surrogate: torch.optim.Optimizer,
    ctx: BackdoorContext,
) -> GTANodeTrainer:
    """Draw the poison nodes uniformly and build the trainer.

    Args:
        loader: Training loader wrapping the single Planetoid graph.
        trigger_model: The generator to train.
        gta_node_params: GTA-Node hyperparameters; generator_lr, when set,
            is the generator's step size.
        config: Training settings.
        device: Computation device.
        surrogate_model: Surrogate GNN used as the shadow model.
        optimizer_surrogate: Adam optimiser of the shadow model.
        ctx: The run's context; idx_attach and idx_eval are set.
    """
    data = next(iter(loader))

    idx_train, idx_attach = select_poison_nodes(data, gta_node_params.target_class, gta_node_params.vs_number, gta_node_params.vs_ratio, config.seed)

    inputs = build_node_attack_inputs(data, idx_train, idx_attach, gta_node_params.trigger_size, gta_node_params.target_class, ctx)

    trigger_model = trigger_model.to(device)

    return GTANodeTrainer(trojan=trigger_model, surrogate=surrogate_model, idx_attach=inputs.idx_attach, idx_train=inputs.idx_train, features=inputs.features, edge_weight=inputs.edge_weight, labels=inputs.labels, poison_edge_index=inputs.poison_edge_index, optimizer_surrogate=optimizer_surrogate, optimizer_trigger=optim.Adam(trigger_model.parameters(), lr=generator_learning_rate(gta_node_params, config), weight_decay=config.weight_decay))


def train_trigger_model(
    surrogate_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    gta_node_params: GTANodeParams,
    ctx: BackdoorContext,
) -> ExperimentResults:
    """Train the GTA-Node trigger.

    After the surrogate's warm-up, each of trojan_epochs epochs runs the
    joint steps with the shadow in train mode and scores the trigger on the
    validation nodes; the last epoch's generator is deployed, as in the
    reference. At a shared rate of 0.01 the generator diverges late in
    training; --generator_lr gives it a rate of its own.

    Args:
        surrogate_model: Surrogate GNN used as the shadow model.
        train_loader: The training split.
        val_loader: The validation split, on which ASR is measured.
        config: Training settings.
        gta_node_params: GTA-Node hyperparameters.
        ctx: The run's context, filled in place.

    Returns:
        The trigger stage's ExperimentResults.
    """
    device = torch.device(config.device)

    trigger_model = GTANodeTrojanNet(num_features=gta_node_params.num_features, trigger_size=gta_node_params.trigger_size, layernum=gta_node_params.layernum)

    print("=== STEP 1: TRIGGER MODEL TRAINING (GTA-Node) ===")

    warmup_surrogate(surrogate_model, train_loader, config.warmup_epochs, config.lr, device, task=config.task, val_loader=val_loader, weight_decay=config.weight_decay)

    surrogate_model.eval()

    optimizer_surrogate = torch.optim.Adam(surrogate_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    trainer = _setup(train_loader, trigger_model, gta_node_params, config, device, surrogate_model, optimizer_surrogate, ctx)

    results = ExperimentResults()

    idx_val_eval = select_eval_nodes(next(iter(val_loader)), gta_node_params.target_class, split="val")

    outer_losses: list[float] = []

    for epoch in range(gta_node_params.trojan_epochs):

        trainer.surrogate.train()

        loss_val = train_gta_node(trainer, gta_node_params.inner, gta_node_params.threshold)

        outer_losses.append(float(loss_val))

        ctx.trigger_model = GeneratedNodeTrigger(trojan_net=deepcopy(trainer.trojan), trigger_size=gta_node_params.trigger_size, threshold=gta_node_params.threshold)

        trainer.surrogate.to(device)

        test_res = bd_test(trainer.surrogate, val_loader, device, BackdoorContext(trigger_model=ctx.trigger_model, idx_eval=idx_val_eval), gta_node_params.target_class, task=config.task, split="val")

        results.history.log_backdoor_epoch(CleanTrainResult(avg_loss=loss_val, accuracy=0.0), test_res)

        print(f"[Trigger Epoch {epoch + 1}/{gta_node_params.trojan_epochs}] Train Loss={loss_val:.4f} | Clean Acc={test_res.clean_accuracy:.4f}, ASR={test_res.asr:.4f}")

    if results.history.asr_list:

        results.surrogate_asr = results.history.asr_list[-1]

        results.surrogate_clean_acc = results.history.eval_clean_accs[-1]

    results.final_asr = results.surrogate_asr or 0.0

    print("=== GTA-Node TRIGGER MODEL TRAINING COMPLETED ===")
    print(f"Deployed Trigger ASR (surrogate, val nodes): {results.final_asr:.4f}")

    results.experiment_protocol = node_attack_protocol_record(shadow_mode="train", checkpoint_rule="last_epoch", outer_losses=outer_losses, generator_lr=generator_learning_rate(gta_node_params, config), shadow_lr=config.lr)

    results.trigger_path = save_trigger(ctx, config)

    return results
