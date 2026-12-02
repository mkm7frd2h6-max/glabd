"""UGBA training core: one epoch of bilevel optimisation (Dai et al., WWW 2023).

Every trigger edge that survives binarisation is pushed to an endpoint
cosine similarity of at least homo_boost_thrd (L_homo), so similarity-based
edge pruning keeps it; there is no OOD detector and no contrastive term.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy

import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import numpy as np
import torch

from src.utils.node_poison_helper import assemble_poisoned_graph, assemble_trigger_injection
from src.attacks.node.UGBA.generator import UGBATrojanNet
from src.params.attack_params import UGBAParams


@dataclass
class UGBATrainer:
    """All state train_ugba needs across epochs, built once by _setup.

    Attributes:
        trojan: Trigger generator network.
        surrogate: Surrogate GNN acting as the shadow model.
        idx_attach: Training nodes selected for poisoning.
        idx_train: Labelled training nodes.
        idx_unlabeled: Unlabelled nodes the outer loop samples from.
        features: Node feature matrix of the graph.
        edge_index: Original edge index of the graph.
        edge_weight: Original edge weights, all ones.
        labels: Node labels with idx_attach set to target_class.
        poison_edge_index: edge_index plus the trigger edges of idx_attach.
        optimizer_shadow: Adam for the shadow model.
        optimizer_trigger: Adam for the trigger generator.
        weights_best: Generator state dict at the lowest outer loss so far.
        loss_best: Lowest outer loss so far.
        rng: Outer-sampling generator, seeded once, so each epoch draws a
            different outer subset.
    """

    trojan: UGBATrojanNet
    surrogate: nn.Module
    idx_attach: torch.Tensor
    idx_train: torch.Tensor
    idx_unlabeled: torch.Tensor
    features: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    labels: torch.Tensor
    poison_edge_index: torch.Tensor
    optimizer_shadow: optim.Optimizer
    optimizer_trigger: optim.Optimizer
    rng: np.random.RandomState
    weights_best: dict | None = field(default=None)
    loss_best: float = field(default=1e8)


def _homophily_loss(
    trigger_edge_index: torch.Tensor,
    trigger_edge_weights: torch.Tensor,
    features: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """L_homo: mean relu(threshold - cos(x[src], x[dst])) of surviving edges.

    Edges binarised to zero are dropped; with none left the loss is zero.

    Args:
        trigger_edge_index: [2, E] directed trigger edges, aligned 1:1 with
            trigger_edge_weights.
        trigger_edge_weights: [E] binarised trigger edge weights.
        features: Poisoned node feature matrix.
        threshold: Similarity floor (homo_boost_thrd).
    """
    surviving = trigger_edge_index[:, trigger_edge_weights > 0.0]

    if surviving.shape[1] == 0:

        return torch.zeros((), dtype=features.dtype, device=features.device)

    edge_sims = F.cosine_similarity(features[surviving[0]], features[surviving[1]])

    return torch.relu(threshold - edge_sims).mean()


def _train_shadow(
    trainer: UGBATrainer,
    ugba_params: UGBAParams,
    device: torch.device,
) -> None:
    """One inner step: one NLL step of the shadow on the poisoned graph.

    The loss reads idx_train, whose attached nodes already carry the target
    label; the trigger is detached, so only the surrogate is updated.
    """
    features = trainer.features.to(device)

    edge_weight = trainer.edge_weight.to(device)

    labels = trainer.labels.to(device)

    idx_train = trainer.idx_train.to(device)

    idx_attach = trainer.idx_attach.to(device)

    poison_edge_index = trainer.poison_edge_index.to(device)

    trainer.optimizer_shadow.zero_grad()

    trigger_features, trigger_weights_flat = assemble_trigger_injection(trainer.trojan, features[idx_attach], ugba_params.threshold, device)

    poisoned_features = torch.cat([features, trigger_features]).detach()

    poisoned_edge_weight = torch.cat([edge_weight, trigger_weights_flat, trigger_weights_flat]).detach()

    hidden = trainer.surrogate.encode(poisoned_features, poison_edge_index, edge_weight=poisoned_edge_weight)

    log_probs = F.log_softmax(trainer.surrogate.head(hidden), dim=1)

    F.nll_loss(log_probs[idx_train], labels[idx_train]).backward()

    trainer.optimizer_shadow.step()


def _optimize_trigger_generator(
    trainer: UGBATrainer,
    ugba_params: UGBAParams,
    device: torch.device,
) -> float:
    """One outer step of the generator; return the outer loss.

    Up to outer_size unlabelled nodes are sampled, triggers are attached to
    them and to idx_attach, and weight_target * L_T + homo_loss_weight *
    L_homo is minimised, L_T on idx_train and the sampled nodes. The weights
    are kept when the loss is the lowest so far.
    """
    features = trainer.features.to(device)

    edge_index = trainer.edge_index.to(device)

    edge_weight = trainer.edge_weight.to(device)

    labels = trainer.labels.to(device)

    idx_train = trainer.idx_train.to(device)

    idx_attach = trainer.idx_attach.to(device)

    idx_unlabeled = trainer.idx_unlabeled.to(device)

    trainer.optimizer_trigger.zero_grad()

    num_sampled = min(ugba_params.outer_size, len(idx_unlabeled))

    sampled_unlabeled = idx_unlabeled[trainer.rng.choice(len(idx_unlabeled), size=num_sampled, replace=False)]

    idx_outer = torch.cat([idx_attach, sampled_unlabeled])

    poisoned = assemble_poisoned_graph(trainer.trojan, features, edge_index, edge_weight, idx_outer, ugba_params.trigger_size, ugba_params.threshold, device)

    node_embeddings = trainer.surrogate.encode(poisoned.features, poisoned.edge_index, edge_weight=poisoned.edge_weight)

    log_probs = F.log_softmax(trainer.surrogate.head(node_embeddings), dim=1)

    labels_outer = labels.clone()

    labels_outer[idx_outer] = ugba_params.target_class

    idx_supervised = torch.cat([idx_train, sampled_unlabeled])

    loss_target = ugba_params.weight_target * F.nll_loss(log_probs[idx_supervised], labels_outer[idx_supervised])

    if ugba_params.homo_loss_weight > 0:

        loss_homo = _homophily_loss(poisoned.directed_trigger_edges, poisoned.trigger_weights, poisoned.features, ugba_params.homo_boost_thrd)

    else:

        loss_homo = torch.zeros((), dtype=poisoned.features.dtype, device=poisoned.features.device)

    loss_total = loss_target + ugba_params.homo_loss_weight * loss_homo

    loss_total.backward()

    trainer.optimizer_trigger.step()

    loss_val = loss_total.item()

    if loss_val < trainer.loss_best:

        trainer.weights_best = deepcopy(trainer.trojan.state_dict())

        trainer.loss_best = loss_val

    return loss_val


def train_ugba(
    trainer: UGBATrainer,
    ugba_params: UGBAParams,
) -> float:
    """One epoch: inner shadow steps, then one generator step.

    The generator is in train mode during the epoch and in eval mode after.

    Returns:
        The outer loss.
    """
    device = next(trainer.surrogate.parameters()).device

    trainer.trojan.train()

    for _ in range(ugba_params.inner):

        _train_shadow(trainer, ugba_params, device)

    loss_val = _optimize_trigger_generator(trainer, ugba_params, device)

    trainer.trojan.eval()

    return loss_val
