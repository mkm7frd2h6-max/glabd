"""Architecture settings of the GNN classifiers, victim and surrogate."""

from dataclasses import dataclass, replace
from typing import Any, Literal


@dataclass(frozen=True)
class GNNParams:
    """Architecture of one GCN or GAT classifier.

    The builders set every field from the CLI and the dataset; the defaults
    apply only to a direct construction.

    Attributes:
        model_name: Architecture, "GCN" or "GAT".
        in_channels: Width of the input node features; 0 until set from the
            dataset.
        hidden_dim: Width of every backbone layer; per attention head for GAT.
        num_classes: Number of output classes; 0 until set from the dataset.
        num_layers: Number of message-passing layers.
        dropout: Dropout rate of the backbone and the head.
        task: "graph" or "node".
        graph_pooling: Graph task: readout of the node embeddings, "mean"
            or "sum"; only GCN accepts "sum".
        edge_weight_mode: How the model reads trigger edge weights,
            "binarise" or "honour"; the victim and the surrogate share it, so
            the attack optimises the weights the way the victim reads them.
    """

    model_name: str = "GCN"
    in_channels: int = 0
    hidden_dim: int = 64
    num_classes: int = 0
    num_layers: int = 3
    dropout: float = 0.5
    task: str = "graph"
    graph_pooling: str = "mean"
    edge_weight_mode: str = "binarise"


def get_gnn_params(args: Any, model_name: str) -> GNNParams:
    """Build a model_name classifier's settings from the flags.

    in_channels and num_classes stay 0 for get_model_params to set.
    """
    return GNNParams(graph_pooling=args.graph_pooling, model_name=model_name, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout, task=args.task, edge_weight_mode=args.edge_weight_mode)


def get_surrogate_params(args: Any) -> GNNParams:
    """The surrogate's settings: the victim's, in its own architecture.

    The architecture is --surrogate_model, or --model when that is unset.
    """
    return get_gnn_params(args, (args.surrogate_model or args.model).upper())


def get_model_params(args: Any, model_type: Literal["clean", "surrogate"] = "clean", in_channels: int = 0, num_classes: int = 0) -> GNNParams:
    """Build the settings of the victim ("clean") or of the surrogate.

    Args:
        args: Parsed CLI namespace.
        model_type: "clean" for the clean model or the victim, built as
            --model; "surrogate" for the attacker's surrogate.
        in_channels: Node feature width, set when positive.
        num_classes: Number of output classes, set when positive.
    """
    params = get_gnn_params(args, args.model.upper()) if model_type == "clean" else get_surrogate_params(args)

    if in_channels > 0:

        params = replace(params, in_channels=in_channels)

    if num_classes > 0:

        params = replace(params, num_classes=num_classes)

    return params
