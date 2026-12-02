"""OOD detection parts of the DPGBA attack.

A feature autoencoder, trained once on the clean features, picks the
in-distribution reference features; OODDetector learns in every inner step to
tell them (label 1) from the trigger features (label 0).
"""

from __future__ import annotations

import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import torch


class _FeatureAutoencoder(nn.Module):
    """Symmetric bottleneck autoencoder of the node features.

    Encoder: num_features → 2*num_features//3 → num_features//3
    Decoder: num_features//3 → 2*num_features//3 → num_features (Sigmoid)
    """

    def __init__(self, num_features: int) -> None:
        """Build the stack; the hidden widths are at least 1."""
        super().__init__()

        hidden_1 = max(1, 2 * num_features // 3)

        hidden_2 = max(1, num_features // 3)

        self.encoder = nn.Sequential(nn.Linear(num_features, hidden_1), nn.ReLU(inplace=True), nn.Linear(hidden_1, hidden_2), nn.ReLU(inplace=True))

        self.decoder = nn.Sequential(nn.Linear(hidden_2, hidden_1), nn.ReLU(inplace=True), nn.Linear(hidden_1, num_features), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The reconstruction of x, in [0, 1]."""
        return self.decoder(self.encoder(x))


def in_distribution_features(
    features: torch.Tensor,
    device: torch.device,
    epochs: int,
    ood_range: float,
) -> torch.Tensor:
    """The clean feature rows the autoencoder reconstructs normally, on device.

    The autoencoder takes epochs full-batch Adam steps on the features; a row
    is kept when its reconstruction error is below mean + ood_range * std of
    all rows' errors.
    """
    inputs = features.to(device)

    autoencoder = _FeatureAutoencoder(features.shape[1]).to(device)

    optimizer = optim.Adam(autoencoder.parameters(), lr=1e-3)

    criterion = nn.MSELoss()

    autoencoder.train()

    for _ in range(epochs):

        optimizer.zero_grad()

        loss = criterion(autoencoder(inputs), inputs)

        loss.backward()

        optimizer.step()

    autoencoder.eval()

    with torch.no_grad():

        errors = F.mse_loss(autoencoder(inputs), inputs, reduction="none").mean(dim=1).cpu()

    return features[errors < (errors.mean() + ood_range * errors.std())].to(device)


class OODDetector(nn.Module):
    """Binary MLP telling in-distribution features (1) from trigger ones (0).

    num_features -> hidden_dim -> 2 -> LogSoftmax.
    """

    def __init__(self, num_features: int, hidden_dim: int = 512) -> None:
        """Build the two-layer detector body."""
        super().__init__()

        self.body = nn.Sequential(nn.Linear(num_features, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 2] log-probabilities of each row of x."""
        return F.log_softmax(self.body(x), dim=1)
