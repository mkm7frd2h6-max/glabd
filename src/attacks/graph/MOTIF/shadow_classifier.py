"""The shadow classifier that places the Motif trigger.

To stay black-box, the attacker trains a clean teacher of its own, fits the
shadow to the teacher's output probabilities instead of labels, and freezes
it.
"""

from __future__ import annotations

from torch_geometric.nn import GCNConv, global_add_pool
from src.params.training_params import TrainingConfig
from torch_geometric.loader import DataLoader
from src.utils.run_helper import set_seed
from torch_geometric.data import Data
from torch import nn
import torch
import copy


class DistilledShadow(nn.Module):
    """Two GCN layers of widths 256 and 512, a sum readout and a linear head."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        """Build the two convolutions and the head over num_classes classes."""
        super().__init__()

        self.conv1 = GCNConv(in_channels, 256)

        self.conv2 = GCNConv(256, 512)

        self.head = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Class logits, one row per graph of the batch."""
        x = self.conv1(x, edge_index).relu()

        x = self.conv2(x, edge_index).relu()

        return self.head(global_add_pool(x, batch))


@torch.no_grad()
def confidence_graphs(teacher: nn.Module, loader: DataLoader, device: torch.device) -> list[Data]:
    """CPU copies of a loader's graphs with the teacher's probabilities.

    Each copy gets teacher_probabilities of shape [1, num_classes].
    """
    teacher.eval()

    result = []

    for batch in loader:

        batch = batch.to(device)

        probabilities = teacher(batch.x, batch.edge_index, batch.batch).softmax(-1)

        for graph, probability in zip(batch.to_data_list(), probabilities):

            graph = graph.cpu()

            graph.teacher_probabilities = probability.detach().cpu().unsqueeze(0)

            result.append(graph)

    return result


def fit_shadow(teacher: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: TrainingConfig) -> DistilledShadow:
    """Fit the shadow to the teacher's probabilities and return it frozen.

    The loss is the cross-entropy against the teacher's probabilities; the
    lowest validation loss picks the weights, and config.early_stopping
    stops after config.patience epochs without improvement.

    Args:
        teacher: The trained clean teacher.
        train_loader: The training split.
        val_loader: The validation split, which selects the epoch.
        config: Training settings; the learning rate is
            effective_shadow_lr.
    """
    device = torch.device(config.device)

    train_graphs = confidence_graphs(teacher, train_loader, device)

    val_graphs = confidence_graphs(teacher, val_loader, device)

    set_seed(config.seed)

    shadow = DistilledShadow(train_graphs[0].num_node_features, train_graphs[0].teacher_probabilities.size(-1)).to(device)

    optimizer = torch.optim.Adam(shadow.parameters(), lr=config.effective_shadow_lr, weight_decay=config.weight_decay)

    loaders = (DataLoader(train_graphs, batch_size=config.batch_size, shuffle=True), DataLoader(val_graphs, batch_size=config.batch_size, shuffle=False))

    best_loss = float("inf")

    best_state = None

    stale = 0

    for epoch in range(1, config.epochs + 1):

        losses = []

        for training, loader in zip((True, False), loaders):

            shadow.train(training)

            total = 0.0

            for batch in loader:

                batch = batch.to(device)

                with torch.set_grad_enabled(training):

                    logits = shadow(batch.x, batch.edge_index, batch.batch)

                    loss = -(batch.teacher_probabilities * logits.log_softmax(-1))

                    loss = loss.sum(-1).mean()

                    if training:

                        optimizer.zero_grad()

                        loss.backward()

                        optimizer.step()

                total += float(loss.detach()) * batch.num_graphs

            losses.append(total / len(loader.dataset))

        if losses[1] < best_loss:

            best_loss = losses[1]

            best_state = copy.deepcopy(shadow.state_dict())

            stale = 0

        else:

            stale += 1

        if epoch % 10 == 0:

            print(f"Shadow epoch {epoch}: val soft CE={losses[1]:.6f}", flush=True)

        if config.early_stopping and stale >= config.patience:

            break

    shadow.load_state_dict(best_state)

    shadow.eval().requires_grad_(False)

    return shadow
