"""The one-hidden-layer perceptron the defenses' detector networks build on."""

from torch import nn


class BaseMLP(nn.Sequential):
    """Linear, ReLU and Linear: one hidden layer, then a single logit.

    The initial weights come from torch's global generator as it stands, so
    a caller that needs reproducible weights seeds it first.
    """

    def __init__(self, in_features: int, hidden_dim: int) -> None:
        """Build the three layers; hidden_dim is the number of ReLU units."""
        super().__init__(nn.Linear(in_features, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    @property
    def branches(self) -> tuple[nn.Module, ...]:
        """The layers a fine-tune trains: the input layer alone."""
        return (self[0],)
