"""The models: the GNN classifiers of a run and the defenses' detector networks.

GCN and GAT derive from BaseGNN, and the builders here make them from the
CLI. The supervised detectors' networks (base_mlp.py, spectral_mlp.py and
hybrid_mlp.py) are imported by module path.
"""

from pathlib import Path
from typing import Any

import torch.nn as nn
import torch

from src.params.model_params import GNNParams, get_model_params
from src.utils.run_helper import derive_seed, set_seed
from src.models.gat import GAT
from src.models.gcn import GCN

__all__ = [
    "GCN",
    "GAT",
    "build_model",
    "build_surrogate",
    "build_victim",
    "load_victim",
]


def build_model(params: GNNParams) -> GCN | GAT:
    """Build the untrained GNN classifier that params describes.

    params.model_name is read in any case; GAT gets its default of 3
    attention heads.

    Raises:
        ValueError: If the architecture is unknown, the pooling is neither
            "mean" nor "sum", or "sum" is asked of an architecture
            other than GCN.
    """
    classes = {"GCN": GCN, "GAT": GAT}

    name = params.model_name.upper()

    if name not in classes:

        raise ValueError(f"Unknown model: {name}. Choose from GCN, GAT.")

    if params.graph_pooling not in ("mean", "sum"):

        raise ValueError(f"Unknown graph pooling: {params.graph_pooling}")

    if params.graph_pooling == "sum" and name != "GCN":

        raise ValueError("Explicit sum pooling is currently supported for GCN.")

    model = classes[name](params.in_channels, params.hidden_dim, params.num_classes, params.num_layers, dropout=params.dropout, task=params.task, edge_weight_mode=params.edge_weight_mode)

    model.graph_pooling = params.graph_pooling

    return model


def build_surrogate(args: Any, in_channels: int, num_classes: int, device: torch.device) -> nn.Module:
    """Build the attacker's untrained surrogate from its own seed stream.

    Seeding with derive_seed(--seed, "surrogate") keeps a surrogate of the
    victim's architecture from starting at the victim's initial weights.

    Args:
        args: Parsed CLI namespace.
        in_channels: Width of the input node features.
        num_classes: Number of output classes.
        device: Device the surrogate is moved to.

    Returns:
        The surrogate, of architecture --surrogate_model or else --model.
    """
    params = get_model_params(args, "surrogate", in_channels=in_channels, num_classes=num_classes)

    set_seed(derive_seed(args.seed, "surrogate"))

    return build_model(params).to(device)


def build_victim(args: Any, in_channels: int, num_classes: int, device: torch.device) -> nn.Module:
    """Build the untrained --model victim, re-seeded with --seed."""
    set_seed(args.seed)

    params = get_model_params(args, "clean", in_channels=in_channels, num_classes=num_classes)

    return build_model(params).to(device)


def load_victim(
    args: Any,
    in_channels: int,
    num_classes: int,
    checkpoint: str | Path,
    device: torch.device,
) -> nn.Module:
    """Rebuild a trained model, victim or clean, from its flags and state dict.

    Args:
        args: The run's flags: a test call's parsed CLI, or a run's recorded
            config_snapshot.
        in_channels: Width of the input node features.
        num_classes: Number of output classes.
        checkpoint: Path to the saved state dict.
        device: Device the model is placed on.

    Returns:
        The model in eval mode, with the run's edge-weight mode.
    """
    params = get_model_params(args, "clean", in_channels=in_channels, num_classes=num_classes)

    model = build_model(params).to(device)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    return model.eval()
