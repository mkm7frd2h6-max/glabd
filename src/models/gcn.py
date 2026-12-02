"""The Graph Convolutional Network classifier, for the graph and node tasks."""

from torch_geometric.nn import GCNConv
import torch.nn as nn

from src.models.base_gnn import BaseGNN


class GCN(BaseGNN):
    """Graph Convolutional Network (Kipf & Welling, 2017).

    num_layers blocks of GCNConv, BatchNorm, ReLU and dropout, then the
    BaseGNN head. GCN is the one backbone that accepts sum pooling, the CLI
    default.

    Attributes:
        zero_weight_removes_edge: True: GCNConv scales each message and the
            degree normalisation by the edge weight, so an edge of weight 0.0
            equals no edge.
    """

    zero_weight_removes_edge: bool = True

    def _build_convs(self, in_channels: int, hidden_dim: int, num_layers: int) -> None:
        """Stack num_layers GCNConv layers, each followed by BatchNorm."""
        self.convs.append(GCNConv(in_channels, hidden_dim))

        self.bns.append(nn.BatchNorm1d(hidden_dim))

        for _ in range(num_layers - 1):

            self.convs.append(GCNConv(hidden_dim, hidden_dim))

            self.bns.append(nn.BatchNorm1d(hidden_dim))
