"""GTA trigger-generator optimisation: the training state and one bilevel step.

The generators are trained with the reference's label-level cross-entropy,
the poisoned graphs weighted up to the clean ones. The optional stealth
penalty adds to the topology generator's loss

    beta * mean_j [ (lambda_j^poisoned - lambda_j^clean) / (sigma_j + eps) ]^2,

with sigma estimated from the attacker's training split.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from torch_geometric.utils import dense_to_sparse, to_dense_adj
from torch_geometric.data import Batch, Data
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import numpy as np
import torch

from src.utils.spectrum_helper import EPS, MIN_NODES, grid_spectrum
from src.attacks.graph.GTA.trigger import GTACombinedTrigger
from src.params.attack_params import GTAParams
from src.utils.layers_helper import GradWhere


@dataclass(frozen=True)
class CleanSpectralReference:
    """The clean spectral moments an attacker estimates from its own data.

    Attributes:
        mean: [p] clean mean per retained grid position.
        sd: [p] clean standard deviation per retained position.
        columns: Indices of the retained positions in the 101-point grid.
        n_graphs: Graphs behind the estimate.
    """

    mean: torch.Tensor
    sd: torch.Tensor
    columns: torch.Tensor
    n_graphs: int

    def standardise(self, spectrum: torch.Tensor) -> torch.Tensor:
        """[p] clean-reference z-scores of a [101] grid spectrum."""
        return (spectrum[self.columns] - self.mean) / (self.sd + EPS)

    def to(self, device: torch.device) -> "CleanSpectralReference":
        """This reference with its tensors on device."""
        return CleanSpectralReference(mean=self.mean.to(device), sd=self.sd.to(device), columns=self.columns.to(device), n_graphs=self.n_graphs)


def clean_reference(adjacencies: list[torch.Tensor]) -> CleanSpectralReference:
    """Estimate the clean spectral moments from the attacker's training graphs.

    Graphs smaller than MIN_NODES are skipped, and so are the grid positions
    whose clean standard deviation is below 1e-6.

    Args:
        adjacencies: Dense clean adjacencies of the graphs.
    """
    spectra = []

    with torch.no_grad():

        for adjacency in adjacencies:

            if int(adjacency.shape[0]) < MIN_NODES:

                continue

            spectra.append(grid_spectrum(adjacency.double()))

    block = torch.stack(spectra)

    sd = block.std(dim=0, unbiased=True)

    columns = torch.nonzero(sd >= 1e-6, as_tuple=False).flatten()

    return CleanSpectralReference(mean=block[:, columns].mean(dim=0), sd=sd[columns], columns=columns, n_graphs=int(block.shape[0]))


def stealth_loss(
    poisoned_adjacency: torch.Tensor,
    clean_adjacency: torch.Tensor,
    reference: CleanSpectralReference,
) -> torch.Tensor:
    """The scalar stealth penalty of one poisoned graph.

    Args:
        poisoned_adjacency: [n, n] poisoned adjacency, carrying a gradient to
            the topology generator.
        clean_adjacency: [n, n] clean adjacency of the same graph.
        reference: The attacker's clean spectral reference.
    """
    poisoned = reference.standardise(grid_spectrum(poisoned_adjacency))

    with torch.no_grad():

        clean = reference.standardise(grid_spectrum(clean_adjacency))

    return ((poisoned - clean) ** 2).mean()


@dataclass
class GTATrainer:
    """Everything one GTA resample step optimises over.

    The dicts are keyed by graph index and hold dense matrices of the
    poisoned graphs only; the clean graphs stay as they are.

    Attributes:
        graphs: The clean training graphs.
        poison_idx: Indices of the poisoned graphs.
        clean_idx: Indices of the clean graphs.
        labels: Label of every training graph, the poisoned ones set to
            target_class.
        max_num_nodes: Padding size of the generators.
        num_features: Number of node features.
        toponet: Topology generator.
        featnet: Feature generator.
        clean_adjacency: Clean adjacency, for the stealth penalty.
        base_adjacency: Adjacency with the trigger region cleared, to which
            the topology generator's output is added.
        base_features: Features with the trigger rows zeroed, to which the
            feature generator's output is added.
        poisoned_adjacency: Current poisoned adjacency.
        poisoned_features: Current poisoned features.
        topomasks: Trigger-region masks of the topology generator's input.
        featmasks: Trigger-region masks of the feature generator's input.
        Ainputs: Padded toponet input, built from the cleared graph.
        Xinputs: Padded featnet input, built from the cleared graph.
        stealth_reference: The attacker's clean spectral moments, or None
            when the stealth penalty is off.
    """

    graphs: list[Data]
    poison_idx: np.ndarray
    clean_idx: np.ndarray
    labels: torch.Tensor
    max_num_nodes: int
    num_features: int
    toponet: nn.Module
    featnet: nn.Module
    clean_adjacency: dict
    base_adjacency: dict
    base_features: dict
    poisoned_adjacency: dict
    poisoned_features: dict
    topomasks: dict
    featmasks: dict
    Ainputs: dict
    Xinputs: dict
    stealth_reference: CleanSpectralReference | None = None


def build_trainer(
    graphs: list[Data],
    poison_idx: np.ndarray,
    clean_idx: np.ndarray,
    toponet: nn.Module,
    featnet: nn.Module,
    gta_params: GTAParams,
    seed: int,
    stealth_reference: CleanSpectralReference | None,
) -> GTATrainer:
    """Draw and clear each poisoned graph's trigger region; build its inputs.

    Regions, inputs and masks are made as GTACombinedTrigger makes them at
    inference. A graph with fewer than trigger_size nodes cannot host a
    trigger and moves from poison_idx to clean_idx.

    Args:
        graphs: The clean training graphs.
        poison_idx: Indices of the graphs sampled for poisoning.
        clean_idx: Indices of the other training graphs.
        toponet: Topology generator, reused across resample steps.
        featnet: Feature generator, reused across resample steps.
        gta_params: GTA hyperparameters.
        seed: Seed of the trigger-region draw.
        stealth_reference: The attacker's clean spectral reference, or None.

    Returns:
        The trainer, whose poison_idx may be shorter than the argument.
    """
    clean_adjacency, base_adjacency, base_features = {}, {}, {}

    topomasks, featmasks, Ainputs, Xinputs = {}, {}, {}, {}

    for graph_id in poison_idx:

        graph = graphs[int(graph_id)]

        adjacency = to_dense_adj(graph.edge_index, max_num_nodes=graph.num_nodes).squeeze(0)

        group = GTACombinedTrigger.select_trigger_group(adjacency, gta_params.trigger_size, seed)

        if group is None:

            continue

        graph_id = int(graph_id)

        clean_adjacency[graph_id] = adjacency

        base_adjacency[graph_id], base_features[graph_id] = GTACombinedTrigger.clear_trigger_region(adjacency, graph.x.float(), group)

        Ainputs[graph_id], Xinputs[graph_id] = GTACombinedTrigger.generator_inputs(base_adjacency[graph_id], base_features[graph_id], gta_params.max_num_nodes, gta_params.num_features)

        topomasks[graph_id], featmasks[graph_id] = GTACombinedTrigger.build_trigger_masks(group, gta_params.max_num_nodes, gta_params.num_features)

    hosted = np.array([i for i in poison_idx if int(i) in base_adjacency], dtype=poison_idx.dtype)

    if hosted.size < poison_idx.size:

        evicted = [i for i in poison_idx if int(i) not in base_adjacency]

        print(f"[GTA] {len(evicted)} of {poison_idx.size} sampled graphs hold fewer than trigger_size={gta_params.trigger_size} nodes and cannot host a trigger; they stay clean. Poison budget is now {hosted.size}.")

        clean_idx = np.sort(np.concatenate((clean_idx, np.array(evicted, dtype=clean_idx.dtype))))

        poison_idx = hosted

    labels = torch.LongTensor([int(graph.y.item()) for graph in graphs])

    labels[poison_idx] = gta_params.target_class

    return GTATrainer(graphs=graphs, poison_idx=poison_idx, clean_idx=clean_idx, labels=labels, max_num_nodes=gta_params.max_num_nodes, num_features=gta_params.num_features, toponet=toponet, featnet=featnet, clean_adjacency=clean_adjacency, base_adjacency=base_adjacency, base_features=base_features, poisoned_adjacency={i: a.clone() for i, a in base_adjacency.items()}, poisoned_features={i: x.clone() for i, x in base_features.items()}, topomasks=topomasks, featmasks=featmasks, Ainputs=Ainputs, Xinputs=Xinputs, stealth_reference=stealth_reference)


def _build_batch(
    trainer: GTATrainer,
    graph_ids,
    device: torch.device,
    soft_adj_info: dict | None = None,
) -> Batch:
    """Batch the graphs on device, each poisoned one in its current version.

    With soft_adj_info, edge_attr holds the topology generator's
    differentiable edge weights on the poisoned graphs and 1 on the others.

    Args:
        trainer: The training state.
        graph_ids: Graph indices to include.
        device: Device of the batch.
        soft_adj_info: Poisoned graph index to (edge_index, edge_weight)
            from the topology generator.
    """
    use_edge_weight = soft_adj_info is not None

    data = []

    for graph_id in graph_ids:

        graph_id = int(graph_id)

        if graph_id in trainer.poisoned_adjacency:

            x = trainer.poisoned_features[graph_id].cpu()

            if use_edge_weight:

                edge_index, edge_weight = soft_adj_info[graph_id]

                data.append(Data(x=x.float(), edge_index=edge_index, edge_attr=edge_weight.cpu()))

                continue

            edge_index, _ = dense_to_sparse(trainer.poisoned_adjacency[graph_id].cpu())

        else:

            x, edge_index = trainer.graphs[graph_id].x, trainer.graphs[graph_id].edge_index

        edge_attr = torch.ones(edge_index.shape[1]) if use_edge_weight else None

        data.append(Data(x=x.float(), edge_index=edge_index, edge_attr=edge_attr))

    return Batch.from_data_list(data).to(device)


def pn_weights(n_poisoned: int, n_clean: int, pn_rate: float) -> tuple[float, float]:
    """The (poisoned, clean) weight of a graph in the generators' loss.

    The reference repeats the smaller set, ceil-rounded, until it matches the
    other at pn_rate; both weights are 1 when either set is empty.
    """
    if n_poisoned == 0 or n_clean == 0:

        return 1.0, 1.0

    if n_poisoned > n_clean:

        return 1.0, float(math.ceil(n_poisoned / (n_clean * pn_rate)))

    return float(math.ceil(n_clean * pn_rate / n_poisoned)), 1.0


def balanced_loss(
    trainer: GTATrainer,
    model: nn.Module,
    labels: torch.Tensor,
    pn_rate: float,
    soft_adj_info: dict | None = None,
) -> torch.Tensor:
    """The generators' loss: surrogate cross-entropy weighted by pn_weights.

    Weighting each graph once equals the reference's repetition, since the
    surrogate runs in eval mode and scores each graph on its own.

    Args:
        trainer: The training state.
        model: Surrogate classifier, in eval mode.
        labels: Label of every training graph on the model's device, the
            poisoned ones set to target_class.
        pn_rate: Ratio of poisoned to clean graphs the loss is balanced to.
        soft_adj_info: As for _build_batch, or None to read the poisoned
            graphs' current adjacency.
    """
    device = next(model.parameters()).device

    graph_ids = np.concatenate((trainer.poison_idx, trainer.clean_idx))

    targets = labels[torch.as_tensor(graph_ids, dtype=torch.long, device=device)]

    batch = _build_batch(trainer, graph_ids, device, soft_adj_info)

    if soft_adj_info is not None:

        logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_attr)

    else:

        logits = model(batch.x, batch.edge_index, batch.batch)

    poisoned_weight, clean_weight = pn_weights(len(trainer.poison_idx), len(trainer.clean_idx), pn_rate)

    weights = torch.cat([torch.full((len(trainer.poison_idx),), poisoned_weight), torch.full((len(trainer.clean_idx),), clean_weight)]).to(device)

    return (weights * F.cross_entropy(logits, targets, reduction="none")).sum() / weights.sum()


def train_topology_generator(
    trainer: GTATrainer,
    gta_params: GTAParams,
    model: nn.Module,
    device: torch.device,
) -> float:
    """Train the topology generator for gtn_epochs epochs; return the last loss.

    The loss is balanced_loss, the release's label-level objective rather
    than the paper's embedding one, plus the stealth penalty when a reference
    is set. Every pair of the trigger region is passed as an edge, those
    below topo_thrd with weight zero, so a switched-off entry keeps its
    gradient.

    Args:
        trainer: The training state; poisoned_adjacency is updated.
        gta_params: GTA hyperparameters.
        model: Surrogate classifier, left unchanged.
        device: Computation device.
    """
    cpu = torch.device("cpu")

    model.eval()

    model.to(device)

    labels = trainer.labels.to(device)

    trainer.toponet.to(device)

    optimizer = optim.Adam(trainer.toponet.parameters(), lr=gta_params.gtn_lr, weight_decay=gta_params.generator_weight_decay)

    topo_thrd = torch.tensor(gta_params.topo_thrd, device=device)

    trainer.toponet.train()

    last_topo_loss = 0.0

    stealth_reference = trainer.stealth_reference.to(device) if trainer.stealth_reference is not None else None

    for _ in range(gta_params.gtn_epochs):

        optimizer.zero_grad()

        soft_adj_info = {}

        stealth_terms: list[torch.Tensor] = []

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_adjacency = trainer.base_adjacency[graph_id].to(device)

            num_nodes = base_adjacency.shape[0]

            topo_mask = trainer.topomasks[graph_id].to(device)

            soft_adjacency = trainer.toponet(trainer.Ainputs[graph_id].to(device), topo_mask, topo_thrd, "sigmoid", "topo", binarize=False)

            hard_adjacency = GradWhere.apply(soft_adjacency, topo_thrd)

            poisoned_adjacency = hard_adjacency[:num_nodes, :num_nodes] + base_adjacency

            trainer.poisoned_adjacency[graph_id] = poisoned_adjacency.detach().cpu()

            adjacency_support = ((poisoned_adjacency > 0) | (topo_mask[:num_nodes, :num_nodes] > 0)).float()

            edge_index, _ = dense_to_sparse(adjacency_support.detach().cpu())

            row, col = edge_index.to(device)

            soft_adj_info[graph_id] = (edge_index, poisoned_adjacency[row, col])

            if stealth_reference is not None and num_nodes >= MIN_NODES:

                stealth_terms.append(stealth_loss(poisoned_adjacency.double(), trainer.clean_adjacency[graph_id].to(device).double(), stealth_reference))

        loss = balanced_loss(trainer, model, labels, gta_params.pn_rate, soft_adj_info)

        if stealth_terms:

            loss = loss + gta_params.stealth_weight * torch.stack(stealth_terms).mean().to(loss.dtype)

        loss.backward()

        optimizer.step()

        last_topo_loss = loss.item()

    trainer.toponet.to(cpu)

    model.to(cpu)

    return last_topo_loss


def train_feature_generator(
    trainer: GTATrainer,
    gta_params: GTAParams,
    model: nn.Module,
    device: torch.device,
) -> float:
    """Train the feature generator for gtn_epochs epochs; return the last loss.

    The loss is balanced_loss, read on the adjacency the topology generator
    left; a poisoned graph's features are its cleared ones plus the output.

    Args:
        trainer: The training state; poisoned_features is updated.
        gta_params: GTA hyperparameters.
        model: Surrogate classifier, left unchanged.
        device: Computation device.
    """
    cpu = torch.device("cpu")

    model.eval()

    model.to(device)

    labels = trainer.labels.to(device)

    trainer.featnet.to(device)

    optimizer = optim.Adam(trainer.featnet.parameters(), lr=gta_params.gtn_lr, weight_decay=gta_params.generator_weight_decay)

    trainer.featnet.train()

    last_feat_loss = 0.0

    for _ in range(gta_params.gtn_epochs):

        optimizer.zero_grad()

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_features = trainer.base_features[graph_id].to(device)

            poisoned_feat_delta = trainer.featnet(trainer.Xinputs[graph_id].to(device), trainer.featmasks[graph_id].to(device), None, gta_params.feat_activation, "feat")

            trainer.poisoned_features[graph_id] = torch.add(poisoned_feat_delta[: base_features.shape[0]], base_features).cpu()

        loss = balanced_loss(trainer, model, labels, gta_params.pn_rate)

        last_feat_loss = loss.item()

        loss.backward()

        optimizer.step()

        for graph_id in trainer.poison_idx:

            trainer.poisoned_features[int(graph_id)] = trainer.poisoned_features[int(graph_id)].detach().cpu()

    trainer.featnet.to(cpu)

    model.to(cpu)

    return last_feat_loss


def regenerate_poisoned(
    trainer: GTATrainer,
    gta_params: GTAParams,
    device: torch.device,
) -> None:
    """Write every poisoned graph with the trained generators, in eval mode.

    The graphs are the ones GTACombinedTrigger.apply returns for the same
    training graphs.

    Args:
        trainer: The training state; poisoned_adjacency and
            poisoned_features are overwritten.
        gta_params: GTA hyperparameters.
        device: Computation device.
    """
    cpu = torch.device("cpu")

    toponet = trainer.toponet.to(device).eval()

    featnet = trainer.featnet.to(device).eval()

    topo_thrd = torch.tensor(gta_params.topo_thrd, device=device)

    with torch.no_grad():

        for graph_id in trainer.poison_idx:

            graph_id = int(graph_id)

            base_adjacency = trainer.base_adjacency[graph_id].to(device)

            num_nodes = base_adjacency.shape[0]

            generated_adjacency = toponet(trainer.Ainputs[graph_id].to(device), trainer.topomasks[graph_id].to(device), topo_thrd, "sigmoid", "topo")

            trainer.poisoned_adjacency[graph_id] = (generated_adjacency[:num_nodes, :num_nodes] + base_adjacency).cpu()

            generated_features = featnet(trainer.Xinputs[graph_id].to(device), trainer.featmasks[graph_id].to(device), None, gta_params.feat_activation, "feat")

            trainer.poisoned_features[graph_id] = (generated_features[:num_nodes] + trainer.base_features[graph_id].to(device)).cpu()

    toponet.to(cpu)

    featnet.to(cpu)


def train_surrogate_on_poisoned(
    trainer: GTATrainer,
    gta_params: GTAParams,
    model: nn.Module,
    device: torch.device,
) -> float:
    """Train the surrogate on the poisoned training set; return the last loss.

    As in the reference, each of surrogate_epochs epochs takes one step of a
    fresh, scheduled Adam optimiser on the mean cross-entropy of the poisoned
    graphs plus lambd times that of the clean ones, batched apart in train
    mode.

    Args:
        trainer: The training state.
        gta_params: GTA hyperparameters.
        model: Surrogate classifier, updated in place.
        device: Computation device.
    """
    cpu = torch.device("cpu")

    model.to(device)

    labels = trainer.labels.to(device)

    size = gta_params.surrogate_batch_size

    sets = [[(_build_batch(trainer, ids[start : start + size], device), labels[torch.as_tensor(ids[start : start + size], dtype=torch.long, device=device)]) for start in range(0, len(ids), size)] for ids in (trainer.poison_idx, trainer.clean_idx)]

    optimizer = optim.Adam(model.parameters(), lr=gta_params.surrogate_lr, betas=gta_params.surrogate_betas, weight_decay=gta_params.surrogate_weight_decay)

    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(gta_params.surrogate_milestones), gamma=gta_params.surrogate_gamma)

    model.train()

    last_loss = 0.0

    for _ in range(gta_params.surrogate_epochs):

        optimizer.zero_grad()

        means = []

        for batches in sets:

            total = torch.zeros((), device=device)

            count = 0

            for batch, targets in batches:

                total = total + F.cross_entropy(model(batch.x, batch.edge_index, batch.batch), targets) * batch.num_graphs

                count += batch.num_graphs

            means.append(total / max(count, 1))

        loss = means[0] + gta_params.lambd * means[1]

        loss.backward()

        optimizer.step()

        scheduler.step()

        last_loss = loss.item()

    model.eval()

    model.to(cpu)

    return last_loss
