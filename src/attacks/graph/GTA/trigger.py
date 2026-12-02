"""GTACombinedTrigger: the trained toponet and featnet as one graph trigger.

The trigger replaces a region of the graph, as the reference does: the edges
among the region's nodes are cut, their feature rows zeroed, and the
generators write new ones. Its static methods are shared with training, so a
graph is placed and read the same way in training and at inference.
"""

from __future__ import annotations

import hashlib

from torch_geometric.utils import dense_to_sparse, to_dense_adj
from torch_geometric.data import Data
import numpy as np
import torch

from src.attacks.graph import GraphTrigger


class GTACombinedTrigger(GraphTrigger):
    """The GTA topology and feature generators as one trigger."""

    def __init__(
        self,
        toponet,
        featnet,
        max_num_nodes: int,
        num_features: int,
        topo_thrd: float,
        feat_activation: str,
        trigger_size: int,
        seed: int = 0,
    ) -> None:
        """Store the trained generators with their inference settings.

        The pickled trigger is loaded without a GTAParams, so everything apply
        reads is kept here.

        Args:
            toponet: Trained topology generator.
            featnet: Trained feature generator.
            max_num_nodes: Padding dimension; larger graphs are declined.
            num_features: Number of node features.
            topo_thrd: Threshold binarising the topology output.
            feat_activation: Activation of featnet, "relu" or "sigmoid".
            trigger_size: Nodes per trigger region.
            seed: Seed of the per-graph trigger-region draw.
        """
        super().__init__()

        self.toponet = toponet

        self.featnet = featnet

        self.max_num_nodes = max_num_nodes

        self.num_features = num_features

        self.topo_thrd = topo_thrd

        self.feat_activation = feat_activation

        self.trigger_size = trigger_size

        self.seed = seed

    @staticmethod
    def select_trigger_group(
        adjacency: torch.Tensor,
        trigger_size: int,
        seed: int,
    ) -> list[int] | None:
        """Draw the nodes one graph's trigger replaces.

        The draw is seeded by a digest of the clean dense adjacency plus seed,
        so a graph gets the same region in training and at inference.

        Returns:
            The region's node indices, or None when the graph has fewer than
            trigger_size nodes.
        """
        num_nodes = int(adjacency.shape[0])

        if num_nodes < trigger_size:

            return None

        digest = hashlib.md5(adjacency.detach().cpu().numpy().tobytes()).hexdigest()

        graph_seed = (int(digest[:8], 16) + seed) % (2**32)

        rng = np.random.default_rng(graph_seed)

        return rng.choice(num_nodes, size=trigger_size, replace=False).tolist()

    @staticmethod
    def clear_trigger_region(
        adjacency: torch.Tensor,
        features: torch.Tensor,
        group,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copies of adjacency and features with the region group cleared.

        The edges among the group's nodes are cut and their rows zeroed.
        """
        index = torch.as_tensor(list(group), dtype=torch.long, device=adjacency.device)

        adjacency = adjacency.clone().float()

        adjacency[index.unsqueeze(1), index.unsqueeze(0)] = 0.0

        features = features.clone().float()

        features[index] = 0.0

        return adjacency, features

    @staticmethod
    def generator_inputs(
        adjacency: torch.Tensor,
        features: torch.Tensor,
        max_num_nodes: int,
        num_features: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The generators' inputs of one cleared graph, zero-padded.

        The topology input is A + A @ A binarised, with its diagonal zeroed,
        and the feature input that matrix times the features.

        Returns:
            (topo_input, feat_input) of shapes [max_num_nodes, max_num_nodes]
            and [max_num_nodes, num_features], on the inputs' device.
        """
        num_nodes = adjacency.shape[0]

        topo_input = adjacency.clone().detach().float()

        topo_input = topo_input + torch.mm(topo_input, topo_input)

        topo_input = torch.where(topo_input > 0, torch.ones_like(topo_input), torch.zeros_like(topo_input))

        topo_input.fill_diagonal_(0.0)

        feat_input = torch.mm(topo_input, features.float())

        padded_topo_input = torch.zeros(max_num_nodes, max_num_nodes, device=adjacency.device)

        padded_topo_input[:num_nodes, :num_nodes] = topo_input

        padded_feat_input = torch.zeros(max_num_nodes, num_features, device=features.device)

        padded_feat_input[:num_nodes] = feat_input

        return padded_topo_input, padded_feat_input

    @staticmethod
    def build_trigger_masks(
        group,
        max_num_nodes: int,
        num_features: int,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The padded topology and feature masks of one graph's trigger region.

        The topology mask exposes every pair within group but self-loops, the
        feature mask the rows in group; device None means the CPU.

        Returns:
            (topo_mask, feat_mask) of shapes [max_num_nodes, max_num_nodes]
            and [max_num_nodes, num_features].
        """
        topo_mask = torch.zeros(max_num_nodes, max_num_nodes, device=device)

        for node_id in group:

            topo_mask[node_id, group] = 1.0

            topo_mask[node_id, node_id] = 0.0

        feat_mask = torch.zeros(max_num_nodes, num_features, device=device)

        feat_mask[group] = 1.0

        return topo_mask, feat_mask

    def _cleared_inputs(self, graph: Data, device) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Draw and clear one graph's region; build the inputs and masks.

        Returns:
            (group, adjacency, features, topo_input, feat_input, topo_mask,
            feat_mask) with the cleared adjacency and features, all on
            device, or None when apply declines the graph.
        """
        num_nodes = graph.num_nodes

        if num_nodes > self.max_num_nodes:

            return None

        adjacency = to_dense_adj(graph.edge_index, max_num_nodes=num_nodes).squeeze(0)

        group = GTACombinedTrigger.select_trigger_group(adjacency, self.trigger_size, self.seed)

        if group is None:

            return None

        adjacency, features = GTACombinedTrigger.clear_trigger_region(adjacency.to(device), graph.x.float().to(device), group)

        topo_input, feat_input = GTACombinedTrigger.generator_inputs(adjacency, features, self.max_num_nodes, self.num_features)

        topo_mask, feat_mask = GTACombinedTrigger.build_trigger_masks(group, self.max_num_nodes, self.num_features, device=device)

        return group, adjacency, features, topo_input, feat_input, topo_mask, feat_mask

    def topology_scores(self, graph: Data, device) -> tuple[list[int], torch.Tensor] | None:
        """The topology generator's scores on one graph, before its threshold.

        apply keeps the region's pairs scored above topo_thrd as edges.

        Returns:
            The trigger region and the [num_nodes, num_nodes] pair scores on
            the CPU, zero outside the region, or None when apply declines the
            graph.
        """
        num_nodes = graph.num_nodes

        prepared = self._cleared_inputs(graph, device)

        if prepared is None:

            return None

        trigger_group, _, _, topo_input, _, topo_mask, _ = prepared

        with torch.no_grad():

            scores = self.toponet.to(device).eval()(topo_input, topo_mask, torch.tensor(self.topo_thrd, device=device), "sigmoid", "topo", binarize=False)

        return trigger_group, scores[:num_nodes, :num_nodes].cpu()

    def apply(self, graph: Data, device) -> Data | None:
        """Replace the trigger region of one graph with the generated trigger.

        Both networks run in eval mode without gradients; the rest of the
        graph is unchanged.

        Returns:
            The poisoned graph, or None when the graph exceeds max_num_nodes
            or has fewer than trigger_size nodes.
        """
        num_nodes = graph.num_nodes

        with torch.no_grad():

            prepared = self._cleared_inputs(graph, device)

            if prepared is None:

                return None

            _, adjacency, features, topo_input, feat_input, topo_mask, feat_mask = prepared

            toponet = self.toponet.to(device).eval()

            featnet = self.featnet.to(device).eval()

            generated_adjacency = toponet(topo_input, topo_mask, torch.tensor(self.topo_thrd, device=device), "sigmoid", "topo")

            generated_features = featnet(feat_input, feat_mask, None, self.feat_activation, "feat")

            edge_index, _ = dense_to_sparse(generated_adjacency[:num_nodes, :num_nodes] + adjacency)

            poisoned_data = Data(x=(generated_features[:num_nodes] + features).cpu(), edge_index=edge_index.cpu())

            if hasattr(graph, "edge_attr") and graph.edge_attr is not None:

                num_edges = edge_index.shape[1]

                edge_attr_dim = graph.edge_attr.shape[1] if graph.edge_attr.dim() > 1 else 1

                poisoned_data.edge_attr = torch.zeros((num_edges, edge_attr_dim), dtype=graph.edge_attr.dtype)

            return poisoned_data
