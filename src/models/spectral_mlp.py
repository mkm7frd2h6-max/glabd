"""The network of the supervised detectors that read one block of inputs.

The neural detector fits it on the standardised spectrum, and hybrid on the
cosine descriptor as its feature MLP.
"""

import torch

from src.params.defense_params import MLPParams
from src.models.base_mlp import BaseMLP


class SpectralMLP(BaseMLP):
    """A BaseMLP with MLPParams.hidden_dim hidden units, seeded first.

    Reseeding torch's global generator with MLPParams.seed makes the initial
    weights depend on that seed alone.
    """

    def __init__(self, in_features: int, params: MLPParams) -> None:
        """Seed torch's global generator, then build the layers."""
        torch.manual_seed(params.seed)

        super().__init__(in_features, params.hidden_dim)
