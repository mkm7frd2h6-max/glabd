"""DPSBA's MLP trigger generator, which its release takes over from GTA."""

import torch.nn.functional as F
import torch.nn as nn
import torch

from src.utils.layers_helper import GradWhere


class GraphTrojanNet(nn.Module):
    """MLP that emits the trigger region's adjacency or feature rows.

    It serves as the topology and the feature generator; forward's
    output_kind tells the two roles apart.
    """

    def __init__(self, dim, layernum=1, dropout=0.05):
        """Build layernum linear layers of width dim, dropout before each."""
        super().__init__()

        layers = []

        if dropout > 0:

            layers.append(nn.Dropout(p=dropout))

        for _ in range(layernum - 1):

            layers.append(nn.Linear(dim, dim))

            layers.append(nn.ReLU(inplace=True))

            if dropout > 0:

                layers.append(nn.Dropout(p=dropout))

        layers.append(nn.Linear(dim, dim))

        self.layers = nn.Sequential(*layers)

    def forward(
        self,
        padded_input,
        mask,
        threshold,
        activation="sigmoid",
        output_kind="topo",
        binarize=True,
    ):
        """The trigger region's adjacency or feature rows, masked to it.

        Only the topology output is symmetrised and binarised; the feature
        output stays continuous.

        Args:
            padded_input: Padded generator input.
            mask: Binary mask of the trigger region.
            threshold: GradWhere threshold of the topology output; a feature
                call passes None.
            activation: "relu" or "sigmoid", applied after the MLP.
            output_kind: "topo" or "feat".
            binarize: If False, return the soft topology.
        """
        output = self.layers(padded_input)

        if activation == "relu":

            output = F.relu(output)

        elif activation == "sigmoid":

            output = torch.sigmoid(output)

        if output_kind == "topo":

            output = torch.div(torch.add(output, output.transpose(0, 1)), 2.0)

        if binarize and output_kind == "topo":

            output = GradWhere.apply(output, threshold)

        return torch.mul(output, mask)
