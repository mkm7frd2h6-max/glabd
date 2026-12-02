"""The hybrid detector's network on the spectrum and the cosine descriptor."""

from torch import nn
import torch

from src.params.defense_params import MLPParams
from src.models.base_mlp import BaseMLP


class HybridMLP(nn.Module):
    """One hidden layer for each of two inputs, and a BaseMLP head on both.

    A row is the standardised spectral block, then the standardised
    cosine-descriptor block. Each block has its own hidden layer of
    MLPParams.hidden_dim ReLU units; the head, with hybrid_hidden_dim hidden
    units, reads both joined and gives one logit. hybrid fits it as its
    fused MLP.

    Attributes:
        spectral_width: Width of the spectral block, the first columns.
        spectral: Hidden layer of the spectral block.
        feature: Hidden layer of the cosine-descriptor block.
        head: The BaseMLP on the two hidden layers joined.
    """

    def __init__(self, spectral_width: int, in_features: int, params: MLPParams) -> None:
        """Seed torch's generator with params.seed, then build the layers.

        Args:
            spectral_width: Width of the spectral block.
            in_features: Width of a whole input row.
            params: Supervised-detector settings.
        """
        super().__init__()

        torch.manual_seed(params.seed)

        self.spectral_width = spectral_width

        self.spectral = nn.Sequential(nn.Linear(spectral_width, params.hidden_dim), nn.ReLU())

        self.feature = nn.Sequential(nn.Linear(in_features - spectral_width, params.hidden_dim), nn.ReLU())

        self.head = BaseMLP(2 * params.hidden_dim, params.hybrid_hidden_dim)

    @property
    def branches(self) -> tuple[nn.Module, ...]:
        """The layers a fine-tune trains: the two hidden layers."""
        return (self.spectral, self.feature)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[M, 1] logits of [M, in_features] standardised rows."""
        spectral = self.spectral(features[:, : self.spectral_width])

        feature = self.feature(features[:, self.spectral_width :])

        return self.head(torch.cat([spectral, feature], dim=1))
