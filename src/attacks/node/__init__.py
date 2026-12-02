"""Attacks on node classification: UGBA, DPGBA and node-level GTA."""

from __future__ import annotations

from src.utils.node_poison_helper import assemble_poisoned_graph
from src.attacks import BaseTrigger
from abc import abstractmethod
import torch


class NodeTrigger(BaseTrigger):
    """A node-classification trigger: inject augments the single host graph.

    The same trigger builds the poisoned training graph and the graph ASR is
    measured on.
    """

    @abstractmethod
    def inject(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        idx_attach: torch.Tensor,
        device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Attach a trigger subgraph to every node in idx_attach.

        Each attached node gets trigger_size new nodes, connected to it and
        to each other, appended after the original ones so every original
        node keeps its index.

        Returns:
            (features, edge_index, edge_weight) of the poisoned graph;
            edge_weight may be None.
        """


class GeneratedNodeTrigger(NodeTrigger):
    """A trained node-trigger generator behind the NodeTrigger interface.

    Injection goes through assemble_poisoned_graph, the construction the
    attacks train the generator through.

    Attributes:
        trojan_net: The trained generator.
        trigger_size: Number of trigger nodes per attached node.
        threshold: Binarisation threshold for the generator's edge head.
    """

    def __init__(
        self,
        trojan_net: torch.nn.Module,
        trigger_size: int,
        threshold: float,
    ) -> None:
        """Store the trained generator and its injection settings."""
        super().__init__()

        self.trojan_net = trojan_net

        self.trigger_size = trigger_size

        self.threshold = threshold

    def inject(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        idx_attach: torch.Tensor,
        device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attach one generated trigger to every node in idx_attach.

        The generator runs in eval mode without gradients on device, then
        goes back to the CPU.

        Returns:
            (features, edge_index, edge_weight) on the CPU; the edge weights
            are 1.0 on the clean edges and raw on the trigger edges.
        """
        features = features.to(device)

        edge_index = edge_index.to(device)

        edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float, device=device)

        self.trojan_net = self.trojan_net.to(device)

        self.trojan_net.eval()

        with torch.no_grad():

            poisoned = assemble_poisoned_graph(self.trojan_net, features, edge_index, edge_weight, idx_attach.to(device), self.trigger_size, self.threshold, device)

        self.trojan_net = self.trojan_net.cpu()

        return (poisoned.features.cpu(), poisoned.edge_index.cpu(), poisoned.edge_weight.cpu())
