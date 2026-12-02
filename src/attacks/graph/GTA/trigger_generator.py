"""Graph Trojan Network: the MLP trigger generator the GTA framework uses."""

import torch.nn.functional as F
import torch.nn as nn
import torch

from src.utils.layers_helper import GradWhere


class GraphTrojanNet(nn.Module):
    """The MLP behind both GTA generators, toponet and featnet.

    forward's output_kind tells the two roles apart.
    """

    def __init__(self, dim, layernum=1, dropout=0.05):
        """Build the MLP stack.

        Args:
            dim: Input and output width: the padded node count for toponet,
                the feature width for featnet.
            layernum: Number of linear layers; 1 means no hidden layer.
            dropout: Dropout probability before each linear layer.
        """
        super(GraphTrojanNet, self).__init__()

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
        activation="relu",
        output_kind="topo",
        binarize=True,
    ):
        """The trigger's adjacency or feature rows, masked to its region.

        The caller adds the output to the cleared graph. Only the topology
        output is symmetrised and binarised; the feature output stays
        continuous.

        Args:
            padded_input: Padded generator input.
            mask: Binary mask of the trigger region.
            threshold: GradWhere threshold of the topology output; a feature
                call passes None.
            activation: "relu" or "sigmoid", applied after the MLP.
            output_kind: "topo" or "feat".
            binarize: If False, return the soft topology.
        """
        grad_where = GradWhere.apply

        perturbation = self.layers(padded_input)

        if activation == "relu":

            perturbation = F.relu(perturbation)

        elif activation == "sigmoid":

            perturbation = torch.sigmoid(perturbation)

        if output_kind == "topo":

            perturbation = torch.div(torch.add(perturbation, perturbation.transpose(0, 1)), 2.0)

        if binarize and output_kind == "topo":

            perturbation = grad_where(perturbation, threshold)

        perturbation = torch.mul(perturbation, mask)

        return perturbation
