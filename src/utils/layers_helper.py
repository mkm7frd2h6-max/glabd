"""Edge-weighted GAT convolution, the edge weights trigger generators emit, and GradWhere.

GCNConv takes edge_weight; GATConv does not, so WeightedGATConv multiplies
each message by its weight. Under --edge_weight_mode binarise every weight it
gets is 1.0, so its outputs equal GATConv's. GradWhere is the straight-through
threshold the trigger generators binarise their outputs with.
"""

from __future__ import annotations

from torch_geometric.utils import add_self_loops, remove_self_loops
from torch_geometric.nn import GATConv
import torch


def _scale_messages(messages: torch.Tensor, edge_weight: torch.Tensor | None) -> torch.Tensor:
    """Multiply each of the [E, ...] messages by its edge weight, if any.

    Raises:
        ValueError: If edge_weight does not have one entry per message, as
            when the convolution adds self-loops of its own.
    """
    if edge_weight is None:

        return messages

    if edge_weight.numel() != messages.size(0):

        raise ValueError(f"edge_weight has {edge_weight.numel()} entries but the convolution is passing {messages.size(0)} messages; construct it with add_self_loops=False and add self-loops before calling it.")

    return edge_weight.view(-1, *([1] * (messages.dim() - 1))) * messages


class WeightedGATConv(GATConv):
    """GATConv that scales each attention-weighted message by its weight.

    The scale comes after the attention softmax, so a zero-weight edge adds
    nothing and its attention share is not handed to the other neighbours.
    Build it with add_self_loops=False and add the self-loops first
    (add_self_loops_with_weights), so the weights line up with the messages.

    Attributes:
        _edge_weight: The weights of the forward pass in progress; None
            outside a pass.
    """

    _edge_weight: torch.Tensor | None = None

    def forward(self, x, edge_index, edge_weight=None, **kwargs):
        """GATConv.forward with the per-edge edge_weight visible to message."""
        self._edge_weight = edge_weight

        try:

            return super().forward(x, edge_index, **kwargs)

        finally:

            self._edge_weight = None

    def message(self, x_j: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """The [E, heads, channels] attention-weighted messages, edge-scaled."""
        return _scale_messages(alpha.unsqueeze(-1) * x_j, self._edge_weight)


def add_self_loops_with_weights(edge_index, edge_weight, num_nodes: int):
    """Replace any self-loops with one weight-1.0 loop per node.

    num_nodes gives isolated nodes a loop too; edge_weight stays None for an
    unweighted graph.
    """
    edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)

    fill = None if edge_weight is None else 1.0

    return add_self_loops(edge_index, edge_weight, fill_value=fill, num_nodes=num_nodes)


def binarise_edge_weights(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Turn thresholded edge weights into a topology.

    Edges of non-positive weight are dropped and the rest set to exactly 1.0
    as w + (1 - w).detach(), which keeps their straight-through gradient.
    With edge_weight None the inputs are returned unchanged.
    """
    if edge_weight is None:

        return edge_index, None

    keep = edge_weight > 0

    surviving = edge_weight[keep]

    return edge_index[:, keep], surviving + (1.0 - surviving).detach()


def straight_through_edge_weights(edge_weight: torch.Tensor) -> torch.Tensor:
    """Thresholded edge weights as exact 0/1 values, keeping every edge.

    The differentiable counterpart of binarise_edge_weights: a zero-weight
    edge stays in the autograd graph, so the generator learns whether turning
    it on lowers the loss. The result equals the pruned graph only where
    BaseGNN.zero_weight_removes_edge holds.
    """
    present = (edge_weight > 0).to(edge_weight.dtype)

    return edge_weight + (present - edge_weight).detach()


class GradWhere(torch.autograd.Function):
    """Straight-through threshold: a 0/1 step forward, the identity backward.

    GradWhere.apply(scores, threshold) is exactly 0 or 1, yet every score gets
    the upstream gradient unchanged.
    """

    @staticmethod
    def forward(ctx, input, threshold):
        """1 where input exceeds threshold and 0 elsewhere, in input's dtype."""
        return (input > threshold).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        """Pass the gradient to input unchanged; threshold gets none."""
        return grad_output.clone(), None
