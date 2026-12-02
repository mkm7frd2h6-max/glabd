"""UGBA trigger training: the clustered poison nodes and the epoch loop."""

from __future__ import annotations

from copy import deepcopy

from torch_geometric.loader import DataLoader
import torch.optim as optim
import torch.nn as nn
import numpy as np
import torch

from src.utils.node_poison_helper import build_node_attack_inputs, generator_learning_rate, node_attack_protocol_record, select_eval_nodes, select_unlabeled_nodes
from src.attacks.node.UGBA.selection import select_poison_nodes_clustered
from src.params.results_params import CleanTrainResult, ExperimentResults
from src.attacks.node.UGBA.optimization import UGBATrainer, train_ugba
from src.params.backdoor_context_params import BackdoorContext
from src.attacks.node.UGBA.generator import UGBATrojanNet
from src.params.training_params import TrainingConfig
from src.attacks.node import GeneratedNodeTrigger
from src.utils.results_helper import save_trigger
from src.params.attack_params import UGBAParams
from train import warmup_surrogate
from test import bd_test


def _setup(
    loader: DataLoader,
    trigger_model: UGBATrojanNet,
    ugba_params: UGBAParams,
    config: TrainingConfig,
    device: torch.device,
    surrogate_model: nn.Module,
    optimizer_surrogate: torch.optim.Optimizer,
    ctx: BackdoorContext,
) -> UGBATrainer:
    """Select the poison nodes and build the trainer.

    The nodes are scored on the embeddings of a selection encoder, a copy of
    the surrogate fitted on the clean training nodes for config.epochs
    epochs; the surrogate itself may still have random weights.

    Args:
        loader: Training loader wrapping the single Planetoid graph.
        trigger_model: The generator to train.
        ugba_params: UGBA hyperparameters; generator_lr, when set, is the
            generator's step size.
        config: Training settings.
        device: Computation device.
        surrogate_model: Surrogate GNN used as the shadow model.
        optimizer_surrogate: Adam optimiser of the shadow model.
        ctx: The run's context; idx_attach and idx_eval are set.
    """
    data = next(iter(loader))

    encoder = deepcopy(surrogate_model)

    warmup_surrogate(encoder, loader, config.epochs, config.lr, device, task=config.task, val_loader=loader, weight_decay=config.weight_decay)

    encoder.eval()

    with torch.no_grad():

        embeddings = encoder.encode(data.x.to(device), data.edge_index.to(device)).detach().cpu()

    del encoder

    idx_train, idx_attach = select_poison_nodes_clustered(data, embeddings, ugba_params.target_class, ugba_params.vs_number, ugba_params.vs_ratio, config.seed, ugba_params.selection_method, ugba_params.dis_weight)

    idx_unlabeled = select_unlabeled_nodes(data)

    inputs = build_node_attack_inputs(data, idx_train, idx_attach, ugba_params.trigger_size, ugba_params.target_class, ctx)

    trigger_model = trigger_model.to(device)

    return UGBATrainer(trojan=trigger_model, surrogate=surrogate_model, idx_attach=inputs.idx_attach, idx_train=inputs.idx_train, idx_unlabeled=idx_unlabeled, features=inputs.features, edge_index=data.edge_index, edge_weight=inputs.edge_weight, labels=inputs.labels, poison_edge_index=inputs.poison_edge_index, optimizer_shadow=optimizer_surrogate, optimizer_trigger=optim.Adam(trigger_model.parameters(), lr=generator_learning_rate(ugba_params, config), weight_decay=config.weight_decay), rng=np.random.RandomState(config.seed))


def train_trigger_model(
    surrogate_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    ugba_params: UGBAParams,
    ctx: BackdoorContext,
) -> ExperimentResults:
    """Train the UGBA trigger.

    After the surrogate's warm-up, each of trojan_epochs epochs runs one
    bilevel step and scores the best-so-far generator on the validation
    nodes. Unlike the reference, the shadow is optimised in eval mode: in
    train mode BatchNorm lets the injected rows shift every prediction and
    the shadow does not fit the clean nodes.

    Args:
        surrogate_model: Surrogate GNN used as the shadow model.
        train_loader: The training split.
        val_loader: The validation split, on which ASR is measured.
        config: Training settings.
        ugba_params: UGBA hyperparameters.
        ctx: The run's context, filled in place.

    Returns:
        The trigger stage's ExperimentResults.
    """
    device = torch.device(config.device)

    trigger_model = UGBATrojanNet(num_features=ugba_params.num_features, trigger_size=ugba_params.trigger_size, layernum=ugba_params.layernum)

    print("=== STEP 1: TRIGGER MODEL TRAINING (UGBA) ===")

    warmup_surrogate(surrogate_model, train_loader, config.warmup_epochs, config.lr, device, task=config.task, val_loader=val_loader, weight_decay=config.weight_decay)

    surrogate_model.eval()

    optimizer_surrogate = torch.optim.Adam(surrogate_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    trainer = _setup(train_loader, trigger_model, ugba_params, config, device, surrogate_model, optimizer_surrogate, ctx)

    results = ExperimentResults()

    idx_val_eval = select_eval_nodes(next(iter(val_loader)), ugba_params.target_class, split="val")

    outer_losses: list[float] = []

    for epoch in range(ugba_params.trojan_epochs):

        trainer.surrogate.eval()

        loss_val = train_ugba(trainer, ugba_params)

        outer_losses.append(float(loss_val))

        eval_trojan = deepcopy(trainer.trojan)

        if trainer.weights_best is not None:

            eval_trojan.load_state_dict(trainer.weights_best)

        ctx.trigger_model = GeneratedNodeTrigger(trojan_net=eval_trojan, trigger_size=ugba_params.trigger_size, threshold=ugba_params.threshold)

        trainer.surrogate.to(device)

        test_res = bd_test(trainer.surrogate, val_loader, device, BackdoorContext(trigger_model=ctx.trigger_model, idx_eval=idx_val_eval), ugba_params.target_class, task=config.task, split="val")

        results.history.log_backdoor_epoch(CleanTrainResult(avg_loss=loss_val, accuracy=0.0), test_res)

        print(f"[Trigger Epoch {epoch + 1}/{ugba_params.trojan_epochs}] Train Loss={loss_val:.4f} | Clean Acc={test_res.clean_accuracy:.4f}, ASR={test_res.asr:.4f}")

    if results.history.asr_list:

        results.surrogate_asr = results.history.asr_list[-1]

        results.surrogate_clean_acc = results.history.eval_clean_accs[-1]

    results.final_asr = results.surrogate_asr or 0.0

    print("=== UGBA TRIGGER MODEL TRAINING COMPLETED ===")
    print(f"Deployed Trigger ASR (surrogate, val nodes): {results.final_asr:.4f}")

    results.experiment_protocol = node_attack_protocol_record(shadow_mode="eval", checkpoint_rule="lowest_outer_loss", outer_losses=outer_losses, generator_lr=generator_learning_rate(ugba_params, config), shadow_lr=config.lr)

    results.trigger_path = save_trigger(ctx, config)

    return results
