"""DPSBA generator optimisation: the adversarial phases and the surrogate step.

Each generator is trained against the surrogate and a discriminator of its
own (Eq. 7 and 8 of the paper); before every generator update the
discriminator takes one pass over the clean and poisoned training graphs. The
anomaly loss, the generator's term of the minimax objective (Eq. 5 and 6),
reaches the generator's gradient, which the release's does not.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch_geometric.nn import GCNConv, global_max_pool, global_mean_pool
from torch_geometric.utils import dense_to_sparse, to_dense_adj
from torch_geometric.data import Batch, Data
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import numpy as np
import torch

from src.attacks.graph.DPSBA.trigger import DPSBATrigger
from src.params.attack_params import DPSBAParams

CLEAN, POISONED = 0, 1
"""The discriminators' classes."""


class TopologyDiscriminator(nn.Module):
    """The release's Detector: two GCN layers and a mean readout per graph.

    It takes edge weights, so a switched-off trigger edge can enter with
    weight zero and keep the generator in the autograd graph.
    """

    def __init__(self, num_features: int, hidden_dim: int = 64) -> None:
        """Build the two convolutions; hidden_dim is the first one's width."""
        super().__init__()

        self.conv1 = GCNConv(num_features, hidden_dim)

        self.conv2 = GCNConv(hidden_dim, 2)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Log-probabilities [num_graphs, 2] of clean and poisoned."""
        x = F.relu(self.conv1(x, edge_index, edge_weight))

        x = F.dropout(x, p=0.2, training=self.training)

        x = self.conv2(x, edge_index, edge_weight)

        return F.log_softmax(global_mean_pool(x, batch), dim=1)


class FeatureDiscriminator(nn.Module):
    """The release's MLPDetector: a two-layer node MLP and a max readout."""

    def __init__(self, num_features: int, hidden_dim: int = 64) -> None:
        """Build the two linear layers; hidden_dim is the hidden width."""
        super().__init__()

        self.fc1 = nn.Linear(num_features, hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Log-probabilities [num_graphs, 2] of clean and poisoned."""
        x = F.relu(self.fc1(x))

        x = F.dropout(x, p=0.2, training=self.training)

        return F.log_softmax(global_max_pool(self.fc2(x), batch), dim=1)


@dataclass
class DPSBATrainer:
    """Everything the generator phases optimise over.

    The dicts are keyed by graph index and hold dense matrices of the
    poisoned graphs only; the clean graphs stay as they are.

    Attributes:
        graphs: The clean training graphs.
        base_adjacency: Adjacency with the trigger region cleared, to which
            the topology generator's output is added.
        base_features: Features with the trigger rows zeroed, to which the
            feature generator's output is added.
        poisoned_adjacency: Current poisoned adjacency.
        poisoned_features: Current poisoned features.
        poison_idx: Indices of the poisoned graphs.
        clean_idx: Indices of the other training graphs.
        target_class: Label of the poisoned graphs, which is their own.
        toponet: Topology generator.
        featnet: Feature generator.
        topology_discriminator: The topology generator's discriminator, kept
            across the rounds.
        feature_discriminator: The feature generator's discriminator, kept
            across the rounds.
        optimizer_topology_discriminator: Optimiser of topology_discriminator.
        optimizer_feature_discriminator: Optimiser of feature_discriminator.
        topomasks: Trigger-region masks of the topology generator.
        featmasks: Trigger-region masks of the feature generator.
        Ainputs: Padded toponet input of each cleared graph.
        Xinputs: Padded featnet input of each cleared graph.
    """

    graphs: list[Data]
    base_adjacency: dict
    base_features: dict
    poisoned_adjacency: dict
    poisoned_features: dict
    poison_idx: np.ndarray
    clean_idx: np.ndarray
    target_class: int
    toponet: nn.Module
    featnet: nn.Module
    topology_discriminator: nn.Module
    feature_discriminator: nn.Module
    optimizer_topology_discriminator: optim.Optimizer
    optimizer_feature_discriminator: optim.Optimizer
    topomasks: dict
    featmasks: dict
    Ainputs: dict
    Xinputs: dict


def build_trainer(
    graphs: list[Data],
    poison_idx: np.ndarray,
    clean_idx: np.ndarray,
    trigger_groups: dict[int, list[int]],
    toponet: nn.Module,
    featnet: nn.Module,
    params: DPSBAParams,
    device: torch.device,
) -> DPSBATrainer:
    """Clear the trigger regions; build the generator inputs and discriminators.

    The inputs are made from the cleared graph, as the trigger makes them at
    inference. The discriminators and their optimisers are built once, on
    device, for the whole training, as in the paper's Algorithm 1.

    Args:
        graphs: The clean training graphs.
        poison_idx: Indices of the poisoned graphs.
        clean_idx: Indices of the other training graphs.
        trigger_groups: Trigger nodes of every poisoned graph.
        toponet: Topology generator.
        featnet: Feature generator.
        params: DPSBA hyperparameters.
        device: Device the discriminators are built on.
    """
    base_adjacency, base_features = {}, {}

    topomasks, featmasks, Ainputs, Xinputs = {}, {}, {}, {}

    for graph_id in poison_idx:

        graph_id = int(graph_id)

        group = trigger_groups[graph_id]

        graph = graphs[graph_id]

        adjacency, features = DPSBATrigger.clear_trigger_region(to_dense_adj(graph.edge_index, max_num_nodes=graph.num_nodes).squeeze(0), graph.x.float(), group)

        base_adjacency[graph_id], base_features[graph_id] = adjacency, features

        Ainputs[graph_id], Xinputs[graph_id] = DPSBATrigger.generator_inputs(adjacency, features, params.max_num_nodes)

        topomasks[graph_id], featmasks[graph_id] = DPSBATrigger.build_trigger_masks(group, params.max_num_nodes, params.num_features)

    topology_discriminator = TopologyDiscriminator(params.num_features).to(device)

    feature_discriminator = FeatureDiscriminator(params.num_features).to(device)

    optimizer_topology_discriminator = optim.Adam(topology_discriminator.parameters(), lr=params.topology_discriminator_lr, weight_decay=params.discriminator_weight_decay)

    optimizer_feature_discriminator = optim.Adam(feature_discriminator.parameters(), lr=params.feature_discriminator_lr, weight_decay=params.discriminator_weight_decay)

    return DPSBATrainer(graphs=graphs, base_adjacency=base_adjacency, base_features=base_features, poisoned_adjacency={i: a.clone() for i, a in base_adjacency.items()}, poisoned_features={i: x.clone() for i, x in base_features.items()}, poison_idx=poison_idx, clean_idx=clean_idx, target_class=params.target_class, toponet=toponet, featnet=featnet, topology_discriminator=topology_discriminator, feature_discriminator=feature_discriminator, optimizer_topology_discriminator=optimizer_topology_discriminator, optimizer_feature_discriminator=optimizer_feature_discriminator, topomasks=topomasks, featmasks=featmasks, Ainputs=Ainputs, Xinputs=Xinputs)


def _clean_data(trainer: DPSBATrainer) -> list[Data]:
    """The clean training graphs as the discriminators' negatives."""
    return [Data(x=trainer.graphs[int(i)].x.float(), edge_index=trainer.graphs[int(i)].edge_index, is_poisoned=torch.tensor([CLEAN])) for i in trainer.clean_idx]


def _poisoned_data(trainer: DPSBATrainer) -> list[Data]:
    """The current poisoned graphs, detached from the generators."""
    data = []

    for graph_id in trainer.poison_idx:

        edge_index, _ = dense_to_sparse(trainer.poisoned_adjacency[int(graph_id)])

        data.append(Data(x=trainer.poisoned_features[int(graph_id)].float(), edge_index=edge_index, is_poisoned=torch.tensor([POISONED])))

    return data


def _train_discriminator(
    discriminator: nn.Module,
    optimizer: optim.Optimizer,
    samples: list[Data],
    batch_size: int,
    device: torch.device,
    uses_edges: bool,
) -> float:
    """One shuffled pass of a discriminator over samples; return the mean loss.

    samples are clean and poisoned graphs tagged is_poisoned; uses_edges says
    whether the discriminator reads the edges.
    """
    discriminator.train()

    order = torch.randperm(len(samples)).tolist()

    total = 0.0

    for start in range(0, len(order), batch_size):

        batch = Batch.from_data_list([samples[i] for i in order[start : start + batch_size]]).to(device)

        optimizer.zero_grad()

        if uses_edges:

            output = discriminator(batch.x, batch.edge_index, batch.batch)

        else:

            output = discriminator(batch.x, batch.batch)

        loss = F.nll_loss(output, batch.is_poisoned)

        loss.backward()

        optimizer.step()

        total += float(loss.detach()) * batch.num_graphs

    discriminator.eval()

    return total / len(samples)


def _anomaly_loss(output: torch.Tensor) -> torch.Tensor:
    """The generator's anomaly loss, the mean of log(1 - D(clean)).

    With two classes that is the mean log-probability of poisoned, low when
    the discriminator answers clean.
    """
    return output[:, POISONED].mean()


def train_topology_generator(
    trainer: DPSBATrainer,
    params: DPSBAParams,
    surrogate: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train the topology generator against the surrogate and its discriminator.

    A fresh Adam optimiser is built on each call, as in the release. Every
    pair of the trigger region is passed as an edge, those below topo_thrd
    with weight zero, so a switched-off pair keeps its gradient.

    Args:
        trainer: The training state; poisoned_adjacency is updated.
        params: DPSBA hyperparameters.
        surrogate: Surrogate classifier, left unchanged.
        device: Computation device.

    Returns:
        (attack_loss, anomaly_loss) of the last epoch.
    """
    discriminator = trainer.topology_discriminator

    optimizer = optim.Adam(trainer.toponet.parameters(), lr=params.gtn_lr, weight_decay=params.generator_weight_decay)

    clean = _clean_data(trainer)

    threshold = torch.tensor(params.topo_thrd, device=device)

    target = torch.full((len(trainer.poison_idx),), trainer.target_class, dtype=torch.long).to(device)

    trainer.toponet.to(device).train()

    surrogate.eval()

    attack_loss = anomaly_loss = 0.0

    for _ in range(params.gtn_epochs):

        optimizer.zero_grad()

        weighted = []

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_adjacency = trainer.base_adjacency[graph_id].to(device)

            num_nodes = base_adjacency.shape[0]

            mask = trainer.topomasks[graph_id].to(device)

            generated = trainer.toponet(trainer.Ainputs[graph_id].to(device), mask, threshold, "sigmoid", "topo")

            adjacency = generated[:num_nodes, :num_nodes] + base_adjacency

            trainer.poisoned_adjacency[graph_id] = adjacency.detach().cpu()

            support = ((adjacency > 0) | (mask[:num_nodes, :num_nodes] > 0)).nonzero()

            edge_index = support.t().contiguous()

            weighted.append(Data(x=trainer.poisoned_features[graph_id].float().to(device), edge_index=edge_index, edge_attr=adjacency[edge_index[0], edge_index[1]]))

        _train_discriminator(discriminator, trainer.optimizer_topology_discriminator, clean + _poisoned_data(trainer), params.discriminator_batch_size, device, True)

        batch = Batch.from_data_list(weighted)

        attack = F.cross_entropy(surrogate(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_attr), target)

        anomaly = _anomaly_loss(discriminator(batch.x, batch.edge_index, batch.batch, batch.edge_attr))

        (attack + params.anomaly_weight_topo * anomaly).backward()

        optimizer.step()

        attack_loss, anomaly_loss = float(attack.detach()), float(anomaly.detach())

    trainer.toponet.eval()

    return attack_loss, anomaly_loss


def regenerate_topology(trainer: DPSBATrainer, params: DPSBAParams, device: torch.device) -> None:
    """Rewrite each poisoned adjacency with the eval-mode topology generator."""
    toponet = trainer.toponet.to(device).eval()

    threshold = torch.tensor(params.topo_thrd, device=device)

    with torch.no_grad():

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_adjacency = trainer.base_adjacency[graph_id].to(device)

            num_nodes = base_adjacency.shape[0]

            generated = toponet(trainer.Ainputs[graph_id].to(device), trainer.topomasks[graph_id].to(device), threshold, "sigmoid", "topo")

            trainer.poisoned_adjacency[graph_id] = (generated[:num_nodes, :num_nodes] + base_adjacency).cpu()


def train_feature_generator(
    trainer: DPSBATrainer,
    params: DPSBAParams,
    surrogate: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train the feature generator against the surrogate and its discriminator.

    A fresh Adam optimiser is built on each call, as in the release; the
    graphs keep the adjacency regenerate_topology wrote.

    Args:
        trainer: The training state; poisoned_features is updated.
        params: DPSBA hyperparameters.
        surrogate: Surrogate classifier, left unchanged.
        device: Computation device.

    Returns:
        (attack_loss, anomaly_loss) of the last epoch.
    """
    discriminator = trainer.feature_discriminator

    optimizer = optim.Adam(trainer.featnet.parameters(), lr=params.gtn_lr, weight_decay=params.generator_weight_decay)

    clean = _clean_data(trainer)

    target = torch.full((len(trainer.poison_idx),), trainer.target_class, dtype=torch.long).to(device)

    edges = {int(graph_id): dense_to_sparse(trainer.poisoned_adjacency[int(graph_id)])[0].to(device) for graph_id in trainer.poison_idx}

    trainer.featnet.to(device).train()

    surrogate.eval()

    attack_loss = anomaly_loss = 0.0

    for _ in range(params.gtn_epochs):

        optimizer.zero_grad()

        generated_graphs = []

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_features = trainer.base_features[graph_id].to(device)

            generated = trainer.featnet(trainer.Xinputs[graph_id].to(device), trainer.featmasks[graph_id].to(device), None, params.feat_activation, "feat")

            features = generated[: base_features.shape[0]] + base_features

            trainer.poisoned_features[graph_id] = features.detach().cpu()

            generated_graphs.append(Data(x=features, edge_index=edges[graph_id]))

        _train_discriminator(discriminator, trainer.optimizer_feature_discriminator, clean + _poisoned_data(trainer), params.discriminator_batch_size, device, False)

        batch = Batch.from_data_list(generated_graphs)

        attack = F.cross_entropy(surrogate(batch.x, batch.edge_index, batch.batch), target)

        anomaly = _anomaly_loss(discriminator(batch.x, batch.batch))

        (attack + params.anomaly_weight_feat * anomaly).backward()

        optimizer.step()

        attack_loss, anomaly_loss = float(attack.detach()), float(anomaly.detach())

    trainer.featnet.eval()

    return attack_loss, anomaly_loss


def regenerate_features(trainer: DPSBATrainer, params: DPSBAParams, device: torch.device) -> None:
    """Rewrite the poisoned features with the eval-mode feature generator."""
    featnet = trainer.featnet.to(device).eval()

    with torch.no_grad():

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_features = trainer.base_features[graph_id].to(device)

            generated = featnet(trainer.Xinputs[graph_id].to(device), trainer.featmasks[graph_id].to(device), None, params.feat_activation, "feat")

            trainer.poisoned_features[graph_id] = (generated[: base_features.shape[0]] + base_features).cpu()


def fine_tune_surrogate(
    trainer: DPSBATrainer,
    params: DPSBAParams,
    surrogate: nn.Module,
    device: torch.device,
) -> float:
    """Train the surrogate on the poisoned training set; return the last loss.

    As in the release, each of surrogate_steps epochs takes one step of a
    fresh, scheduled Adam optimiser on the mean cross-entropy of the poisoned
    graphs plus lambd times that of the clean ones, batched apart in train
    mode. No label changes: the poisoned graphs carry the target label.

    Args:
        trainer: The training state.
        params: DPSBA hyperparameters.
        surrogate: Surrogate classifier, updated in place.
        device: Computation device.
    """
    poisoned = [Data(x=graph.x, edge_index=graph.edge_index, y=torch.tensor([trainer.target_class])) for graph in _poisoned_data(trainer)]

    clean = [Data(x=trainer.graphs[int(i)].x.float(), edge_index=trainer.graphs[int(i)].edge_index, y=trainer.graphs[int(i)].y.view(-1)) for i in trainer.clean_idx]

    sets = [[Batch.from_data_list(graphs[start : start + params.surrogate_batch_size]).to(device) for start in range(0, len(graphs), params.surrogate_batch_size)] for graphs in (poisoned, clean)]

    optimizer = optim.Adam(surrogate.parameters(), lr=params.surrogate_lr, betas=params.surrogate_betas, weight_decay=params.surrogate_weight_decay)

    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(params.surrogate_milestones), gamma=params.surrogate_gamma)

    surrogate.train()

    loss = torch.zeros((), device=device)

    for _ in range(params.surrogate_steps):

        optimizer.zero_grad()

        means = []

        for batches in sets:

            total = torch.zeros((), device=device)

            count = 0

            for batch in batches:

                total = total + F.cross_entropy(surrogate(batch.x, batch.edge_index, batch.batch), batch.y) * batch.num_graphs

                count += batch.num_graphs

            means.append(total / max(count, 1))

        loss = means[0] + params.lambd * means[1]

        loss.backward()

        optimizer.step()

        scheduler.step()

    surrogate.eval()

    return float(loss.detach())
