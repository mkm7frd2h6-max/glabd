"""DPGBA training core: one epoch of bilevel optimisation.

Zhang et al., KDD 2024. A poisoned node keeps its own features; its attached
trigger nodes reach its embedding through message passing. The generator's
losses are L_T (NLL toward the target class), L_E (contrastive embedding
loss) and L_D (the OOD detector should read the trigger features as
in-distribution).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import numpy as np
import torch

from src.utils.node_poison_helper import assemble_poisoned_graph, assemble_trigger_injection
from src.attacks.node.DPGBA.out_of_distribution import OODDetector
from src.attacks.node.DPGBA.generator import DPGBATrojanNet
from src.params.attack_params import DPGBAParams


@dataclass
class DPGBATrainer:
    """All state train_dpgba needs across epochs, built once by _setup.

    Attributes:
        trojan: Trigger generator network.
        surrogate: Surrogate GNN acting as the shadow model.
        ood_detector: Binary OOD detector MLP.
        selected_features: In-distribution reference features.
        idx_attach: Training nodes selected for poisoning.
        idx_unlabeled: Unlabelled nodes the outer loop samples from.
        idx_train: Labelled training nodes.
        features: Node feature matrix of the graph.
        edge_index: Original edge index of the graph.
        edge_weight: Original edge weights, all ones.
        labels: Node labels with idx_attach set to target_class.
        poison_edge_index: edge_index plus the trigger edges of idx_attach.
        optimizer_trojan: Adam for the trigger generator.
        optimizer_shadow: Adam for the shadow model.
        optimizer_detector: Adam for the OOD detector.
        rng: Outer-sampling generator, seeded once, so each epoch draws a
            different outer subset.
    """

    trojan: DPGBATrojanNet
    surrogate: nn.Module
    ood_detector: OODDetector
    selected_features: torch.Tensor
    idx_attach: torch.Tensor
    idx_unlabeled: torch.Tensor
    idx_train: torch.Tensor
    features: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    labels: torch.Tensor
    poison_edge_index: torch.Tensor
    optimizer_trojan: optim.Optimizer
    optimizer_shadow: optim.Optimizer
    optimizer_detector: optim.Optimizer
    rng: np.random.RandomState


def _cosine_similarity(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """[M, N] cosine similarities of the rows of [M, D] z1 and [N, D] z2."""
    z1 = F.normalize(z1, dim=1)

    z2 = F.normalize(z2, dim=1)

    return torch.mm(z1, z2.T)


def _contrastive_loss(
    z_outer: torch.Tensor,
    z_train: torch.Tensor,
    train_labels: torch.Tensor,
    train_output: torch.Tensor,
    target_class: int,
) -> torch.Tensor:
    """The contrastive part of L_E, a scalar.

    Pulls the outer nodes' embeddings toward the ten most confident
    target-class training nodes and away from the non-target ones.

    Args:
        z_outer: [M, D] embeddings of the outer-loop nodes.
        z_train: [T, D] embeddings of the labelled training nodes.
        train_labels: [T] labels of the training nodes.
        train_output: [T, C] their log-probabilities, which rank the
            target-class nodes by confidence.
        target_class: Backdoor target class.
    """
    target_mask = train_labels == target_class

    z_target = z_train[target_mask]

    target_conf = torch.exp(train_output[target_mask][:, target_class])

    z_non_target = z_train[~target_mask]

    num_anchors = min(10, z_target.shape[0])

    _, top_conf_idx = torch.sort(target_conf, descending=True)

    top_target_emb = z_target[top_conf_idx[:num_anchors]]

    target_sim = torch.exp(_cosine_similarity(z_outer, top_target_emb))

    non_target_sim = torch.exp(_cosine_similarity(z_outer, z_non_target))

    denominator = non_target_sim.sum(dim=1, keepdim=True).expand_as(target_sim) + target_sim

    return -torch.log(target_sim / denominator).mean()


def _train_shadow_and_detector(
    trainer: DPGBATrainer,
    dpgba_params: DPGBAParams,
    device: torch.device,
) -> None:
    """One inner step: train the shadow model, then the OOD detector.

    The shadow takes one NLL step on idx_train of the poisoned graph (the
    attached nodes already carry the target label). The detector then takes
    ood_steps steps on reference features (label 1) against trigger features
    (label 0). The trigger is detached, so the generator is not updated.
    """
    features = trainer.features.to(device)

    edge_weight = trainer.edge_weight.to(device)

    labels = trainer.labels.to(device)

    idx_train = trainer.idx_train.to(device)

    idx_attach = trainer.idx_attach.to(device)

    reference_features = trainer.selected_features.to(device)

    poison_edge_index = trainer.poison_edge_index.to(device)

    trainer.optimizer_shadow.zero_grad()

    trigger_features, trigger_weights_flat = assemble_trigger_injection(trainer.trojan, features[idx_attach], dpgba_params.threshold, device)

    poisoned_features = torch.cat([features, trigger_features]).detach()

    poisoned_edge_weight = torch.cat([edge_weight, trigger_weights_flat, trigger_weights_flat]).detach()

    hidden = trainer.surrogate.encode(poisoned_features, poison_edge_index, edge_weight=poisoned_edge_weight)

    log_probs = F.log_softmax(trainer.surrogate.head(hidden), dim=1)

    F.nll_loss(log_probs[idx_train], labels[idx_train]).backward()

    trainer.optimizer_shadow.step()

    detector_input = torch.cat([reference_features, trigger_features]).detach()

    num_trigger_nodes = len(trigger_features)

    for _ in range(dpgba_params.ood_steps):

        trainer.optimizer_detector.zero_grad()

        detector_log_probs = trainer.ood_detector(detector_input)

        num_sampled = min(num_trigger_nodes, len(reference_features))

        sampled_reference_idx = torch.randperm(len(reference_features), device=device)[:num_sampled]

        detector_batch = torch.cat([detector_log_probs[:-num_trigger_nodes][sampled_reference_idx], detector_log_probs[-num_trigger_nodes:]])

        ood_labels = torch.cat([torch.ones(num_sampled, dtype=torch.long, device=device), torch.zeros(num_trigger_nodes, dtype=torch.long, device=device)])

        F.nll_loss(detector_batch, ood_labels).backward()

        trainer.optimizer_detector.step()


def _target_loss(
    log_probs: torch.Tensor,
    idx_outer: torch.Tensor,
    labels: torch.Tensor,
    target_class: int,
) -> torch.Tensor:
    """L_T: NLL steering the outer nodes toward target_class.

    Each node is weighted by exp(-p_target) + 1, so the nodes not yet
    flipped weigh more.
    """
    poisoned_labels = labels.clone()

    poisoned_labels[idx_outer] = target_class

    target_probs = torch.exp(log_probs[idx_outer])[:, target_class]

    confidence_weights = torch.exp(-target_probs).detach()

    target_losses = F.nll_loss(log_probs[idx_outer], poisoned_labels[idx_outer], reduction="none")

    return (target_losses * (confidence_weights + 1)).mean()


def _embedding_loss(
    surrogate: nn.Module,
    features: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    node_embeddings: torch.Tensor,
    idx_outer: torch.Tensor,
    idx_train: torch.Tensor,
    idx_attach: torch.Tensor,
    labels: torch.Tensor,
    log_probs: torch.Tensor,
    target_class: int,
) -> torch.Tensor:
    """L_E: the contrastive loss minus the outer embeddings' mean similarity.

    Anchors and negatives come from the clean training nodes only, without
    the attached ones; the mean pairwise cosine similarity of the outer
    nodes' embeddings is subtracted.
    """
    idx_clean_train = idx_train[~torch.isin(idx_train, idx_attach)]

    train_embeddings = surrogate.encode(features, edge_index, edge_weight=edge_weight)

    loss_contrastive = _contrastive_loss(node_embeddings[idx_outer], train_embeddings[idx_clean_train], labels[idx_clean_train], log_probs[idx_clean_train], target_class)

    loss_diversity = _cosine_similarity(node_embeddings[idx_outer], node_embeddings[idx_outer])

    loss_diversity.fill_diagonal_(0.0)

    return loss_contrastive - loss_diversity.mean()


def _ood_loss(
    detector_log_probs: torch.Tensor,
    num_trigger_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    """L_D: NLL of the in-distribution label (1) on the trigger nodes."""
    return F.nll_loss(detector_log_probs[-num_trigger_nodes:], torch.ones(num_trigger_nodes, dtype=torch.long, device=device))


def _optimize_trigger_generator(
    trainer: DPGBATrainer,
    dpgba_params: DPGBAParams,
    device: torch.device,
) -> float:
    """One outer step of the generator; return the outer loss.

    Up to outer_size unlabelled nodes are sampled, triggers are attached to
    them and to idx_attach, and weight_target * L_T + weight_targetclass *
    L_E (+ weight_ood * L_D under use_ood_loss) is minimised.
    """
    features = trainer.features.to(device)

    edge_index = trainer.edge_index.to(device)

    edge_weight = trainer.edge_weight.to(device)

    labels = trainer.labels.to(device)

    idx_train = trainer.idx_train.to(device)

    idx_attach = trainer.idx_attach.to(device)

    idx_unlabeled = trainer.idx_unlabeled.to(device)

    trainer.optimizer_trojan.zero_grad()

    num_sampled = min(dpgba_params.outer_size, len(idx_unlabeled))

    sampled_unlabeled = idx_unlabeled[trainer.rng.choice(len(idx_unlabeled), size=num_sampled, replace=False)]

    idx_outer = torch.cat([idx_attach, sampled_unlabeled])

    poisoned = assemble_poisoned_graph(trainer.trojan, features, edge_index, edge_weight, idx_outer, dpgba_params.trigger_size, dpgba_params.threshold, device)

    node_embeddings = trainer.surrogate.encode(poisoned.features, poisoned.edge_index, edge_weight=poisoned.edge_weight)

    log_probs = F.log_softmax(trainer.surrogate.head(node_embeddings), dim=1)

    detector_log_probs = trainer.ood_detector(poisoned.features)

    loss_target = _target_loss(log_probs, idx_outer, labels, dpgba_params.target_class)

    loss_embedding = _embedding_loss(trainer.surrogate, features, edge_index, edge_weight, node_embeddings, idx_outer, idx_train, idx_attach, labels, log_probs, dpgba_params.target_class)

    loss_ood = _ood_loss(detector_log_probs, poisoned.trigger_features.shape[0], device)

    loss_total = dpgba_params.weight_target * loss_target + dpgba_params.weight_targetclass * loss_embedding

    if dpgba_params.use_ood_loss:

        loss_total = loss_total + dpgba_params.weight_ood * loss_ood

    loss_total.backward()

    trainer.optimizer_trojan.step()

    return loss_total.item()


def train_dpgba(
    trainer: DPGBATrainer,
    dpgba_params: DPGBAParams,
) -> float:
    """One epoch: inner shadow and detector steps, then one generator step.

    Returns:
        The outer loss.
    """
    device = next(trainer.surrogate.parameters()).device

    for _ in range(dpgba_params.inner):

        _train_shadow_and_detector(trainer, dpgba_params, device)

    return _optimize_trigger_generator(trainer, dpgba_params, device)
