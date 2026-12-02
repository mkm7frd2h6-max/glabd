"""DPGBATrojanNet: trigger generator network of the DPGBA attack.

A backbone of layernum - 1 Linear + ReLU layers of width num_features
reads the target node's features and feeds two heads:

- the feature head, Linear(num_features, trigger_size * num_features), gives
  the features of the trigger_size trigger nodes;
- the edge head, Linear(num_features, trigger_size * (trigger_size - 1) //
  2), gives the pairwise edge weights among them, binarised with
  GradWhere.
"""

from __future__ import annotations

import torch.nn as nn
import torch

from src.utils.layers_helper import GradWhere


class DPGBATrojanNet(nn.Module):
    """MLP trigger generator of the DPGBA node backdoor.

    One forward pass gives trigger features and binarised edge weights for a
    batch of target nodes. GTA_NODE and UGBA carry their own copy.
    """

    def __init__(
        self,
        num_features: int,
        trigger_size: int,
        layernum: int = 2,
        dropout: float = 0.0,
    ) -> None:
        """Build the shared backbone and the feature / edge heads.

        Args:
            num_features: Number of input node features.
            trigger_size: Trigger nodes per target node.
            layernum: Depth: layernum - 1 hidden layers plus the two heads;
                at least 1.
            dropout: Dropout rate around the hidden layers; 0 disables it.
        """
        super().__init__()

        layers: list[nn.Module] = []

        if dropout > 0:

            layers.append(nn.Dropout(p=dropout))

        for _ in range(layernum - 1):

            layers.append(nn.Linear(num_features, num_features))

            layers.append(nn.ReLU(inplace=True))

            if dropout > 0:

                layers.append(nn.Dropout(p=dropout))

        self.backbone = nn.Sequential(*layers)

        self.feat_head = nn.Linear(num_features, trigger_size * num_features)

        n_edges = trigger_size * (trigger_size - 1) // 2

        self.edge_head = nn.Linear(num_features, n_edges)

    def forward(
        self,
        node_features: torch.Tensor,
        threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trigger features and edge weights for a batch of target nodes.

        Returns:
            (trigger_features, edge_weight): [B, trigger_size * num_features]
            raw features and [B, trigger_size * (trigger_size - 1) // 2] edge
            weights binarised at threshold.
        """
        device = node_features.device

        hidden = self.backbone(node_features)

        trigger_features = self.feat_head(hidden)

        edge_weight = self.edge_head(hidden)

        edge_weight = GradWhere.apply(edge_weight, torch.tensor(threshold, device=device))

        return trigger_features, edge_weight
