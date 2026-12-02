"""DPGBA trigger training: the setup and the epoch loop."""

from __future__ import annotations

from copy import deepcopy

from torch_geometric.loader import DataLoader
import torch.optim as optim
import torch.nn as nn
import numpy as np
import torch

from src.utils.node_poison_helper import build_node_attack_inputs, node_attack_protocol_record, select_eval_nodes, select_poison_nodes, select_unlabeled_nodes
from src.attacks.node.DPGBA.out_of_distribution import OODDetector, in_distribution_features
from src.attacks.node.DPGBA.optimization import DPGBATrainer, train_dpgba
from src.params.results_params import CleanTrainResult, ExperimentResults
from src.params.backdoor_context_params import BackdoorContext
from src.attacks.node.DPGBA.generator import DPGBATrojanNet
from src.params.training_params import TrainingConfig
from src.attacks.node import GeneratedNodeTrigger
from src.utils.results_helper import save_trigger
from src.params.attack_params import DPGBAParams
from train import warmup_surrogate
from test import bd_test


def _setup(
    loader: DataLoader,
    trigger_model: DPGBATrojanNet,
    dpgba_params: DPGBAParams,
    config: TrainingConfig,
    device: torch.device,
    surrogate_model: nn.Module,
    optimizer_surrogate: torch.optim.Optimizer,
    ctx: BackdoorContext,
) -> DPGBATrainer:
    """Select the node sets and the OOD reference features; build the trainer.

    Args:
        loader: Training loader wrapping the single Planetoid graph.
        trigger_model: The generator to train.
        dpgba_params: DPGBA hyperparameters.
        config: Training settings.
        device: Computation device.
        surrogate_model: Surrogate GNN used as the shadow model.
        optimizer_surrogate: Adam optimiser of the shadow model.
        ctx: The run's context; idx_attach and idx_eval are set.
    """
    data = next(iter(loader))

    idx_train, idx_attach = select_poison_nodes(data, dpgba_params.target_class, dpgba_params.vs_number, dpgba_params.vs_ratio, config.seed)

    idx_unlabeled = select_unlabeled_nodes(data)

    selected_features = in_distribution_features(data.x, device, dpgba_params.rec_epochs, dpgba_params.ood_range)

    inputs = build_node_attack_inputs(data, idx_train, idx_attach, dpgba_params.trigger_size, dpgba_params.target_class, ctx)

    ood_detector = OODDetector(num_features=inputs.features.shape[1]).to(device)

    trigger_model = trigger_model.to(device)

    return DPGBATrainer(trojan=trigger_model, surrogate=surrogate_model, ood_detector=ood_detector, selected_features=selected_features, idx_attach=inputs.idx_attach, idx_unlabeled=idx_unlabeled, idx_train=inputs.idx_train, features=inputs.features, edge_index=data.edge_index, edge_weight=inputs.edge_weight, labels=inputs.labels, poison_edge_index=inputs.poison_edge_index, optimizer_trojan=optim.Adam(trigger_model.parameters(), lr=config.lr, weight_decay=config.weight_decay), optimizer_shadow=optimizer_surrogate, optimizer_detector=optim.Adam(ood_detector.parameters(), lr=config.lr), rng=np.random.RandomState(config.seed))


def train_trigger_model(
    surrogate_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    dpgba_params: DPGBAParams,
    ctx: BackdoorContext,
) -> ExperimentResults:
    """Train the DPGBA trigger.

    After the surrogate's warm-up, each of trojan_epochs epochs runs one
    bilevel step with the shadow in train mode and scores the trigger on the
    validation nodes; the last epoch's generator is deployed, as in the
    reference. The test nodes are not read.

    Args:
        surrogate_model: Surrogate GNN used as the shadow model.
        train_loader: The training split.
        val_loader: The validation split, on which ASR is measured.
        config: Training settings.
        dpgba_params: DPGBA hyperparameters.
        ctx: The run's context, filled in place.

    Returns:
        The trigger stage's ExperimentResults.
    """
    device = torch.device(config.device)

    trigger_model = DPGBATrojanNet(num_features=dpgba_params.num_features, trigger_size=dpgba_params.trigger_size, layernum=dpgba_params.layernum)

    print("=== STEP 1: TRIGGER MODEL TRAINING (DPGBA) ===")

    warmup_surrogate(surrogate_model, train_loader, config.warmup_epochs, config.lr, device, task=config.task, val_loader=val_loader, weight_decay=config.weight_decay)

    surrogate_model.eval()

    optimizer_surrogate = torch.optim.Adam(surrogate_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    trainer = _setup(train_loader, trigger_model, dpgba_params, config, device, surrogate_model, optimizer_surrogate, ctx)

    results = ExperimentResults()

    idx_val_eval = select_eval_nodes(next(iter(val_loader)), dpgba_params.target_class, split="val")

    outer_losses: list[float] = []

    for epoch in range(dpgba_params.trojan_epochs):

        trainer.surrogate.train()

        loss_val = train_dpgba(trainer, dpgba_params)

        outer_losses.append(float(loss_val))

        ctx.trigger_model = GeneratedNodeTrigger(trojan_net=deepcopy(trainer.trojan), trigger_size=dpgba_params.trigger_size, threshold=dpgba_params.threshold)

        trainer.surrogate.to(device)

        test_res = bd_test(trainer.surrogate, val_loader, device, BackdoorContext(trigger_model=ctx.trigger_model, idx_eval=idx_val_eval), dpgba_params.target_class, task=config.task, split="val")

        results.history.log_backdoor_epoch(CleanTrainResult(avg_loss=loss_val, accuracy=0.0), test_res)

        print(f"[Trigger Epoch {epoch + 1}/{dpgba_params.trojan_epochs}] Train Loss={loss_val:.4f} | Clean Acc={test_res.clean_accuracy:.4f}, ASR={test_res.asr:.4f}")

    if results.history.asr_list:

        results.surrogate_asr = results.history.asr_list[-1]

        results.surrogate_clean_acc = results.history.eval_clean_accs[-1]

    results.final_asr = results.surrogate_asr or 0.0

    print("=== DPGBA TRIGGER MODEL TRAINING COMPLETED ===")
    print(f"Deployed Trigger ASR (surrogate, val nodes): {results.final_asr:.4f}")

    results.experiment_protocol = node_attack_protocol_record(shadow_mode="train", checkpoint_rule="last_epoch", outer_losses=outer_losses, generator_lr=config.lr, shadow_lr=config.lr)

    results.trigger_path = save_trigger(ctx, config)

    return results
