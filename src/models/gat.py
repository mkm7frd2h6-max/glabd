"""The Graph Attention Network classifier, for the graph and node tasks."""

from src.utils.layers_helper import WeightedGATConv, add_self_loops_with_weights
from src.models.base_gnn import BaseGNN
import torch.nn.functional as F
import torch.nn as nn
import torch


class GAT(BaseGNN):
    """Graph Attention Network (Velickovic et al., 2018).

    WeightedGATConv layers, each followed by BatchNorm, ELU and dropout, then
    the BaseGNN head; the graph task pools by the mean. An edge of weight 0.0
    sends no message but still takes part in the attention softmax. Dropout
    acts on the layer outputs, as in GCN: with attention dropout before
    BatchNorm, a victim does not learn a structural trigger.

    Attributes:
        _num_heads: Attention heads of every layer but the last.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 3,
        num_heads: int = 3,
        dropout: float = 0.5,
        task: str = "graph",
        edge_weight_mode: str = "binarise",
    ) -> None:
        """Build the GAT backbone and the classification head.

        num_heads is stored before BaseGNN.__init__ runs, since _build_convs
        reads it.

        Args:
            in_channels: Width of the input node features.
            hidden_dim: Width of each attention head.
            num_classes: Number of output classes.
            num_layers: Number of attention layers.
            num_heads: Attention heads of every layer but the last.
            dropout: Dropout rate after each layer and in the head.
            task: "graph" or "node".
            edge_weight_mode: "binarise" or "honour", as in BaseGNN.
        """
        self._num_heads = num_heads

        super().__init__(in_channels, hidden_dim, num_classes, num_layers, dropout, task, edge_weight_mode=edge_weight_mode)

    def _build_convs(self, in_channels: int, hidden_dim: int, num_layers: int) -> None:
        """Fill convs and bns with num_layers attention layers, no self-loops.

        The first num_layers - 1 layers concatenate num_heads heads and the
        last has one; a single-layer model keeps the multi-head output.
        """
        num_heads = self._num_heads

        self.convs.append(WeightedGATConv(in_channels, hidden_dim, heads=num_heads, add_self_loops=False))

        self.bns.append(nn.BatchNorm1d(hidden_dim * num_heads))

        for _ in range(num_layers - 2):

            self.convs.append(WeightedGATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, add_self_loops=False))

            self.bns.append(nn.BatchNorm1d(hidden_dim * num_heads))

        if num_layers > 1:

            self.convs.append(WeightedGATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, add_self_loops=False))

            self.bns.append(nn.BatchNorm1d(hidden_dim))

    def _prepare_edges(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Add the self-loops the layers lack: one per node, at weight 1.0."""
        return add_self_loops_with_weights(edge_index, edge_weight, num_nodes=x.size(0))

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        """ELU, as in the GAT paper, rather than the base class's ReLU."""
        return F.elu(x)
