"""GTA-Node training core: one epoch of joint optimisation.

The shadow model and the generator take each step together, on the NLL of
the training nodes of the poisoned graph; there is no outer step. Reference:
Zhang et al., KDD 2024 (DPGBA/run/models/GTA.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn.functional as F
import torch.nn as nn
import torch

from src.utils.node_poison_helper import assemble_trigger_injection
from src.attacks.node.GTA_NODE.generator import GTANodeTrojanNet


@dataclass
class GTANodeTrainer:
    """All state train_gta_node needs across epochs, built once by _setup.

    Attributes:
        trojan: Trigger generator network.
        surrogate: Surrogate GNN acting as the shadow model.
        idx_attach: Training nodes selected for poisoning.
        idx_train: Labelled training nodes.
        features: Node feature matrix of the graph.
        edge_weight: Original edge weights, all ones.
        labels: Node labels with idx_attach set to target_class.
        poison_edge_index: The graph's edges plus the trigger edges of
            idx_attach.
        optimizer_surrogate: Adam for the shadow model.
        optimizer_trigger: Adam for the trigger generator.
    """

    trojan: GTANodeTrojanNet
    surrogate: nn.Module
    idx_attach: torch.Tensor
    idx_train: torch.Tensor
    features: torch.Tensor
    edge_weight: torch.Tensor
    labels: torch.Tensor
    poison_edge_index: torch.Tensor
    optimizer_surrogate: torch.optim.Optimizer
    optimizer_trigger: torch.optim.Optimizer


def train_gta_node(
    trainer: GTANodeTrainer,
    inner: int,
    threshold: float,
) -> float:
    """One epoch of inner joint steps; return the last step's loss.

    threshold binarises the trigger edge weights.
    """
    device = next(trainer.surrogate.parameters()).device

    features = trainer.features.to(device)

    edge_weight = trainer.edge_weight.to(device)

    labels = trainer.labels.to(device)

    idx_train = trainer.idx_train.to(device)

    idx_attach = trainer.idx_attach.to(device)

    poison_edge_index = trainer.poison_edge_index.to(device)

    last_loss = 0.0

    trainer.trojan.train()

    for _ in range(inner):

        trainer.optimizer_surrogate.zero_grad()

        trainer.optimizer_trigger.zero_grad()

        trigger_features, trigger_weights = assemble_trigger_injection(trainer.trojan, features[idx_attach], threshold, device)

        poisoned_features = torch.cat([features, trigger_features])

        poisoned_edge_weight = torch.cat([edge_weight, trigger_weights, trigger_weights])

        hidden = trainer.surrogate.encode(poisoned_features, poison_edge_index, edge_weight=poisoned_edge_weight)

        log_probs = F.log_softmax(trainer.surrogate.head(hidden), dim=1)

        loss_inner = F.nll_loss(log_probs[idx_train], labels[idx_train])

        loss_inner.backward()

        trainer.optimizer_surrogate.step()

        trainer.optimizer_trigger.step()

        last_loss = loss_inner.item()

    trainer.trojan.eval()

    return last_loss
