"""Node-task poisoning: the poisoned nodes, the triggers and the poisoned graph.

The node attacks build a trigger the same way in training and at inference
(assemble_poisoned_graph). Trigger nodes are appended after the host graph's
nodes, and the trigger edges follow the [directed | mirrored] order of
build_trojan_edges.
"""

from __future__ import annotations

from src.params.backdoor_context_params import BackdoorContext
from src.utils.layers_helper import binarise_edge_weights
from src.utils.run_helper import NODE_ATTACK_PROTOCOL
from torch_geometric.data import Data
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import torch
import math


def poison_pool(
    data,
    target_class: int,
    num_poison: int,
    num_poison_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The node attacks' candidate pool and poison budget.

    The pool is the non-target-class training nodes. The budget is
    num_poison when positive, capped at the pool size, otherwise a
    num_poison_ratio share of the pool, at least one node.

    Args:
        data: The training graph, with its train_mask.
        target_class: Backdoor target class, excluded from the pool.
        num_poison: Number of nodes to poison; wins when positive.
        num_poison_ratio: Share of the pool to poison otherwise.

    Returns:
        (idx_train, non_target, n_attach): every training node, the pool,
        and how many of the pool to poison.
    """
    idx_train = data.train_mask.nonzero(as_tuple=False).squeeze(1)

    non_target = (data.train_mask & (data.y != target_class)).nonzero(as_tuple=False).squeeze(1)

    if num_poison > 0:

        n_attach = min(num_poison, len(non_target))

    else:

        n_attach = max(1, int(len(non_target) * num_poison_ratio))

    return idx_train, non_target, n_attach


def select_poison_nodes(
    data,
    target_class: int,
    num_poison: int,
    num_poison_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw poison_pool's budget uniformly from its pool (DPGBA, GTA_NODE).

    Returns:
        (idx_train, idx_attach): every training node and the drawn nodes.
    """
    idx_train, non_target, n_attach = poison_pool(data, target_class, num_poison, num_poison_ratio)

    rng = torch.Generator().manual_seed(seed)

    perm = torch.randperm(len(non_target), generator=rng)

    return idx_train, non_target[perm[:n_attach]]


def select_eval_nodes(data, target_class: int, split: str = "test") -> torch.Tensor:
    """The non-target nodes of one split, on which ASR is measured.

    split "val" gives the validation nodes the trigger phase monitors, so no
    test node is read before the victim is trained; any other value gives
    the test nodes.
    """
    mask = data.val_mask if split == "val" else data.test_mask

    return (mask & (data.y != target_class)).nonzero(as_tuple=False).squeeze(1)


def select_unlabeled_nodes(data) -> torch.Tensor:
    """The nodes outside every mask, DPGBA's and UGBA's outer-loop pool."""
    return (~(data.train_mask | data.val_mask | data.test_mask)).nonzero(as_tuple=False).squeeze(1)


def build_poisoned_node_graph(ctx: BackdoorContext, data: Data, target_class: int, device: torch.device) -> Data:
    """Build the poisoned training graph from the trained node trigger.

    Every node of ctx.idx_attach gets a trigger and the label target_class.
    The trigger nodes are appended with label 0 and every mask False; the
    trigger edge weights stay raw, and how many survive binarisation is
    printed.

    Args:
        ctx: The run's context, with trigger_model and idx_attach set.
        data: The node-classification graph; not modified.
        target_class: Label of the attached nodes.
        device: Device trigger.inject runs on.

    Returns:
        A copy of data with the trigger nodes, edges and edge_weight.
    """
    p_features, p_edge_index, p_edge_weight = ctx.trigger_model.inject(data.x, data.edge_index, ctx.idx_attach, device)

    poisoned = data.clone()

    poisoned.x = p_features

    poisoned.edge_index = p_edge_index

    poisoned.edge_weight = p_edge_weight

    surviving_edge_index, _ = binarise_edge_weights(p_edge_index, p_edge_weight)

    injected = p_edge_index.size(1) - data.edge_index.size(1)

    surviving = surviving_edge_index.size(1) - data.edge_index.size(1)

    print(f"Trigger edges: {injected} injected, {surviving} survive binarisation, {injected - surviving} dropped")

    num_new = p_features.size(0) - data.num_nodes

    poisoned.y = torch.cat([data.y, torch.zeros(num_new, dtype=data.y.dtype, device=data.y.device)], dim=0)

    for mask_name in ("train_mask", "val_mask", "test_mask"):

        mask = getattr(poisoned, mask_name)

        setattr(poisoned, mask_name, torch.cat([mask, torch.zeros(num_new, dtype=torch.bool, device=mask.device)], dim=0))

    poisoned.y[ctx.idx_attach] = target_class

    return poisoned


def build_trojan_edges(
    trigger_size: int,
    start: int,
    idx_attach: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """The undirected trigger edge index of every attached node.

    Each node of idx_attach gets trigger_size new nodes, numbered on from
    start (the original node count): an edge from it to the first of them
    and one between every pair of them. The blocks follow idx_attach.

    Returns:
        [2, 2 * D]: the D directed edges, then the same edges reversed.
    """
    template = torch.tensor([[0, 0]] + [[j, k] for j in range(trigger_size) for k in range(j)], dtype=torch.long).T.to(device)

    edge_list = []

    for idx in idx_attach:

        edges = template.clone()

        edges[0, 0] = idx.item()

        edges[1, 0] = start

        edges[:, 1:] = edges[:, 1:] + start

        edge_list.append(edges)

        start += trigger_size

    edge_index = torch.cat(edge_list, dim=1)

    row = torch.cat([edge_index[0], edge_index[1]])

    col = torch.cat([edge_index[1], edge_index[0]])

    return torch.stack([row, col])


@dataclass
class PoisonedGraph:
    """One differentiable poisoned graph and the trigger parts it is built from.

    The trigger parts are kept apart for the losses: UGBA's homophily term
    reads the edges, DPGBA's OOD term the feature rows.

    Attributes:
        features: Clean node features with the trigger rows appended.
        edge_index: Clean edges with the trigger edges appended.
        edge_weight: Clean edge weights with trigger_weights appended twice,
            once per direction.
        trigger_features: The appended feature rows.
        trigger_weights: Weights of the directed trigger edges.
        trigger_edges: The appended edges, both directions.
    """

    features: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    trigger_features: torch.Tensor
    trigger_weights: torch.Tensor
    trigger_edges: torch.Tensor

    @property
    def directed_trigger_edges(self) -> torch.Tensor:
        """The first half of trigger_edges, aligned 1:1 with trigger_weights."""
        return self.trigger_edges[:, : self.trigger_edges.shape[1] // 2]


def assemble_trigger_injection(
    trojan: torch.nn.Module,
    selected_features: torch.Tensor,
    threshold: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the generator and shape its output for injection.

    The caller owns the gradient context.

    Args:
        trojan: Generator called as trojan(selected_features, threshold).
        selected_features: [A, F] feature rows of the attached nodes.
        threshold: Binarisation threshold of the generator's edge head.
        device: Device of the attachment-edge weights.

    Returns:
        (trigger_features, trigger_weights_flat): [A * trigger_size, F]
        rows, and the edge weights in build_trojan_edges order, with a
        leading 1.0 per attached node for its edge to the first trigger node.
    """
    trigger_features, trigger_weights = trojan(selected_features, threshold)

    target_edge_weight = torch.ones(selected_features.shape[0], 1, dtype=torch.float, device=device)

    trigger_weights_flat = torch.cat([target_edge_weight, trigger_weights], dim=1).flatten()

    trigger_features = trigger_features.view(-1, selected_features.shape[1])

    return trigger_features, trigger_weights_flat


def assemble_poisoned_graph(
    trojan: torch.nn.Module,
    features: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    idx_inject: torch.Tensor,
    trigger_size: int,
    threshold: float,
    device: torch.device,
) -> PoisonedGraph:
    """Run the generator on idx_inject and splice its output into the graph.

    The result stays differentiable; the caller owns the gradient context.

    Args:
        trojan: Trigger generator.
        features: [N, F] clean node features, on device.
        edge_index: [2, E] clean edge index, on device.
        edge_weight: [E] clean edge weights, on device.
        idx_inject: Nodes that receive a trigger.
        trigger_size: Trigger nodes per injected node.
        threshold: Binarisation threshold of the generator's edge head.
        device: Device of the trigger tensors.
    """
    trigger_features, trigger_weights = assemble_trigger_injection(trojan, features[idx_inject], threshold, device)

    trigger_edges = build_trojan_edges(trigger_size, start=features.shape[0], idx_attach=idx_inject, device=device)

    return PoisonedGraph(features=torch.cat([features, trigger_features]), edge_index=torch.cat([edge_index, trigger_edges], dim=1), edge_weight=torch.cat([edge_weight, trigger_weights, trigger_weights]), trigger_features=trigger_features, trigger_weights=trigger_weights, trigger_edges=trigger_edges)


@dataclass
class NodeAttackInputs:
    """The fixed tensors a node attack's inner loop reads, built once.

    Attributes:
        features: The host graph's node features.
        labels: A copy of data.y with the attached nodes set to the target
            class; data.y stays clean.
        edge_weight: All-ones weights of the clean edges.
        poison_edge_index: data.edge_index followed by every attached node's
            trigger edges; in training only the generated weights change.
        idx_train: Every training node.
        idx_attach: The training nodes that receive a trigger.
    """

    features: torch.Tensor
    labels: torch.Tensor
    edge_weight: torch.Tensor
    poison_edge_index: torch.Tensor
    idx_train: torch.Tensor
    idx_attach: torch.Tensor


def build_node_attack_inputs(
    data: Data,
    idx_train: torch.Tensor,
    idx_attach: torch.Tensor,
    trigger_size: int,
    target_class: int,
    ctx: BackdoorContext,
) -> NodeAttackInputs:
    """Build a node attack's fixed inputs on the CPU and record its indices.

    ctx.idx_eval is set to the non-target test nodes, so every attack
    measures ASR on the same population.

    Args:
        data: The host graph.
        idx_train: Every training node.
        idx_attach: The nodes chosen to carry a trigger.
        trigger_size: Trigger nodes per attached node.
        target_class: Label of the attached nodes.
        ctx: The run's context; idx_attach and idx_eval are set on it.
    """
    labels = data.y.clone()

    labels[idx_attach] = target_class

    trojan_edges = build_trojan_edges(trigger_size, start=data.x.shape[0], idx_attach=idx_attach, device=torch.device("cpu"))

    ctx.idx_attach = idx_attach

    ctx.idx_eval = select_eval_nodes(data, target_class)

    return NodeAttackInputs(features=data.x, labels=labels, edge_weight=torch.ones(data.edge_index.shape[1], dtype=torch.float), poison_edge_index=torch.cat([data.edge_index, trojan_edges], dim=1), idx_train=idx_train, idx_attach=idx_attach)


def generator_learning_rate(attack_params: Any, config: Any) -> float:
    """The generator's step size: generator_lr, or config.lr when it is None."""
    value = attack_params.generator_lr

    return config.lr if value is None else value


def node_attack_protocol_record(
    *,
    shadow_mode: str,
    checkpoint_rule: str,
    outer_losses: Sequence[float],
    generator_lr: float,
    shadow_lr: float,
) -> dict[str, Any]:
    """Record what a node attack's trigger stage did that no flag records.

    Args:
        shadow_mode: "train" or "eval", the mode the shadow is optimised in.
        checkpoint_rule: "lowest_outer_loss" or "last_epoch", the rule that
            picks the deployed generator.
        outer_losses: The outer loss of every trigger epoch, in order.
        generator_lr: Step size of the generator's optimiser.
        shadow_lr: Step size of the shadow model's optimiser.

    Returns:
        The record for the result's experiment_protocol. Epochs count from
        1; lowest_outer_loss_epoch is the first epoch at the lowest finite
        loss.
    """
    finite = [(loss, epoch) for epoch, loss in enumerate(outer_losses, start=1) if math.isfinite(loss)]

    lowest = min(finite)[1] if finite else None

    last = len(outer_losses) or None

    return {"node_attack_protocol": NODE_ATTACK_PROTOCOL, "shadow_mode": shadow_mode, "generator_checkpoint_rule": checkpoint_rule, "generator_checkpoint_epoch": (lowest if checkpoint_rule == "lowest_outer_loss" else last), "lowest_outer_loss_epoch": lowest, "trigger_epochs_run": len(outer_losses), "generator_lr": generator_lr, "shadow_lr": shadow_lr}
