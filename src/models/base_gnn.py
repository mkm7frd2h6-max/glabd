"""The base class of the GNN classifiers, and how they read edge weights.

The node attacks learn trigger edge weights and the GTA and DPSBA topology
generators pass switched-off pairs at weight zero, so how an encoder reads
edge_weight decides what the numbers mean. BaseGNN._resolve_edge_weights
decides it, by the model's edge_weight_mode, "binarise" or "honour".
"""

from __future__ import annotations

from torch_geometric.nn import global_add_pool, global_mean_pool
import torch.nn as nn
import torch

from src.utils.layers_helper import binarise_edge_weights, straight_through_edge_weights


class BaseGNN(nn.Module):
    """Shared structure of the GCN and GAT classifiers.

    A subclass implements _build_convs and may override _activate and
    _prepare_edges. Victim training, evaluation and the attacks' surrogates
    all run encode, so the surrogate and the victim read trigger edge
    weights the same way.

    Attributes:
        zero_weight_removes_edge: Whether an edge of weight 0.0 gives the
            same output as deleting it: True for GCN; False for GAT, where it
            still counts in the attention softmax.
        task: "graph" or "node".
        dropout: Dropout rate after every backbone layer and in the head.
        edge_weight_mode: How edge_weight is read, "binarise" or "honour".
        convs: The message-passing layers, in order.
        bns: The BatchNorm after each layer of convs.
        message_width: Width of the widest layer output, the values one
            edge's message holds; randomized smoothing sizes its batches by
            it.
        head: Two-layer MLP from the last embedding (pooled on the graph
            task) to the num_classes logits.
        graph_pooling: Graph task: the "mean" or "sum" readout, set by
            build_model; unset means mean.
    """

    zero_weight_removes_edge: bool = False

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 3,
        dropout: float = 0.5,
        task: str = "graph",
        edge_weight_mode: str = "binarise",
    ) -> None:
        """Build the backbone and the classification head.

        Args:
            in_channels: Width of the input node features.
            hidden_dim: Width of the backbone layers; per attention head for
                GAT.
            num_classes: Number of output classes.
            num_layers: Number of message-passing layers.
            dropout: Dropout rate of the backbone and the head.
            task: "graph" or "node".
            edge_weight_mode: "binarise" drops zero-weight edges and sets the
                rest to 1.0, so both architectures see the same graph;
                "honour" passes the continuous weights, which GCN folds into
                its degree normalisation and GAT scales the messages by.
        """
        super().__init__()

        self.task = task

        self.dropout = dropout

        self.edge_weight_mode = edge_weight_mode

        self.convs: nn.ModuleList = nn.ModuleList()

        self.bns: nn.ModuleList = nn.ModuleList()

        self._build_convs(in_channels, hidden_dim, num_layers)

        self.message_width = max(bn.num_features for bn in self.bns)

        head_in = self.bns[-1].num_features

        self.head = nn.Sequential(nn.Linear(head_in, head_in // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_in // 2, num_classes))

    def _resolve_edge_weights(
        self,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply the edge-weight mode before message passing.

        "honour" passes the tensors through; "binarise" drops the edges whose
        weight is not positive and sets the rest to 1.0. When the weights
        carry a gradient and zero_weight_removes_edge holds, "binarise"
        instead rounds them to 0.0 or 1.0 with a straight-through gradient,
        so dead trigger edges still pass a gradient to the generator; only
        zero-weight self-loops, which GCNConv would read as switching the
        node's own loop off, are dropped.

        Returns:
            (edge_index, edge_weight) for the convolutions; the weight stays
            None for an unweighted graph.
        """
        if self.edge_weight_mode == "honour":

            return edge_index, edge_weight

        if self.zero_weight_removes_edge and edge_weight is not None and edge_weight.requires_grad:

            edge_weight = straight_through_edge_weights(edge_weight)

            keep = ~((edge_weight == 0) & (edge_index[0] == edge_index[1]))

            return edge_index[:, keep], edge_weight[keep]

        return binarise_edge_weights(edge_index, edge_weight)

    def _build_convs(self, in_channels: int, hidden_dim: int, num_layers: int) -> None:
        """Fill convs and bns with the architecture's layers.

        __init__ reads the head's input width and message_width from the
        BatchNorms, so each must be as wide as its layer's output.

        Raises:
            NotImplementedError: Always; every architecture implements it.
        """
        raise NotImplementedError

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        """Non-linearity after every backbone layer: ReLU here, ELU in GAT."""
        return torch.relu(x)

    def _prepare_edges(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Alter the graph after the edge-weight mode; GAT adds self-loops here.

        x gives the node count. The default returns the edges unchanged.
        """
        return edge_index, edge_weight

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the backbone and return the last layer's node embeddings.

        After _resolve_edge_weights and _prepare_edges, every layer
        convolves, normalises, activates and drops out.

        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Graph connectivity [2, num_edges].
            edge_weight: Per-edge weights [num_edges], or None.
        """
        edge_index, edge_weight = self._resolve_edge_weights(edge_index, edge_weight)

        edge_index, edge_weight = self._prepare_edges(x, edge_index, edge_weight)

        for conv, bn in zip(self.convs, self.bns):

            x = conv(x, edge_index, edge_weight=edge_weight)

            x = bn(x)

            x = self._activate(x)

            x = nn.functional.dropout(x, p=self.dropout, training=self.training)

        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Class logits of every graph (graph task) or every node (node task).

        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Graph connectivity [2, num_edges].
            batch: Graph task: [num_nodes] graph index the readout pools by;
                None pools all nodes as one graph.
            edge_weight: Per-edge weights [num_edges], or None.
        """
        z = self.encode(x, edge_index, edge_weight=edge_weight)

        if self.task == "graph":

            pooling = getattr(self, "graph_pooling", "mean")

            pool = global_add_pool if pooling == "sum" else global_mean_pool

            return self.head(pool(z, batch))

        return self.head(z)
