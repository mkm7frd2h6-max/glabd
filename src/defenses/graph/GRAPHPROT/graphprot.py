"""GraphProt's filtration, subgraph sampling and vote (Yang et al., IJCAI 2025).

No code was released; the points Section 4.2 leaves open are settled so:

* Filtration drops the nodes in the smaller cluster of both a two-way
  spectral clustering of A + I and a two-component Gaussian mixture of the
  features, as the text says (Eq. 2 reads one clustering); equal clusters
  name none.
* T and TF draw one node per cluster of max(1, floor(|V'| / K)) spectral
  clusters of the filtered graph; R draws max(1, floor(p |V'|)) nodes.
* The vote's ties go to the smaller class, and each input's draws come from
  its own generator.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections.abc import Sequence
from dataclasses import dataclass
import warnings

from sklearn.cluster import SpectralClustering
from torch_geometric.data import Batch, Data
from sklearn.mixture import GaussianMixture
from torch_geometric.utils import subgraph
import numpy as np
import torch

from src.params.defense_params import DefenseParams, GraphProtParams
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import graph_test_inputs
from src.defenses import TRIGGERED, CostStep, Decisions
from src.utils.spectrum_helper import dense_adjacency


@dataclass(frozen=True)
class SubgraphPlan:
    """The subgraphs one input is classified on.

    Attributes:
        kept: Node ids left by the filtration.
        subgraphs: Per variant, one (nodes, feature mask) pair per subgraph;
            the mask is None unless TF masks features.
    """

    kept: np.ndarray
    subgraphs: dict[str, list[tuple[np.ndarray, np.ndarray | None]]]


def _minority(labels: np.ndarray) -> set[int]:
    """Nodes of the smaller of two clusters; none if they are equally large."""
    counts = np.bincount(labels, minlength=2)

    if counts[0] == counts[1]:

        return set()

    return set(np.nonzero(labels == int(np.argmin(counts)))[0].tolist())


def spectral_labels(affinity: np.ndarray, clusters: int, seed: int) -> np.ndarray:
    """[n] spectral-clustering labels of a precomputed [n, n] affinity.

    One cluster, or n or more, needs no clustering; seed drives the
    eigensolver and k-means.
    """
    n = affinity.shape[0]

    if clusters <= 1:

        return np.zeros(n, dtype=np.int64)

    if clusters >= n:

        return np.arange(n, dtype=np.int64)

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        return SpectralClustering(n_clusters=clusters, affinity="precomputed", random_state=seed).fit_predict(affinity)


def feature_labels(features: np.ndarray, seed: int) -> np.ndarray:
    """[n] two-component Gaussian-mixture labels of [n, d] node features.

    All zero when the rows do not differ; seed initialises the mixture.
    """
    if np.unique(features, axis=0).shape[0] < 2:

        return np.zeros(features.shape[0], dtype=np.int64)

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        return GaussianMixture(n_components=2, random_state=seed).fit_predict(features)


def anomalous_nodes(adjacency: np.ndarray, features: np.ndarray, seed: int) -> set:
    """Nodes both clusterings put in their smaller cluster; none below 3 nodes.

    Args:
        adjacency: [n, n] symmetric 0/1 adjacency.
        features: [n, d] node features.
        seed: Seed of both clusterings.
    """
    n = adjacency.shape[0]

    if n < 3:

        return set()

    topology = spectral_labels(adjacency + np.eye(n), 2, seed)

    return _minority(topology) & _minority(feature_labels(features, seed))


def plan_subgraphs(
    adjacency: np.ndarray,
    features: np.ndarray,
    subgraphs: int,
    sample_rate: float,
    feature_fraction: float,
    seed_sequence: np.random.SeedSequence,
    variants: tuple[str, ...] = ("R", "T", "TF"),
) -> SubgraphPlan:
    """Filter one input and draw the subgraphs every variant classifies.

    T and TF share the node draws; TF adds a feature mask per subgraph.

    Args:
        adjacency: [n, n] symmetric 0/1 adjacency.
        features: [n, d] node features.
        subgraphs: Number K of subgraphs per variant.
        sample_rate: Share p of the filtered nodes in a random subgraph.
        feature_fraction: Share r of feature dimensions TF keeps.
        seed_sequence: Seed of this input's clusterings and draws.
        variants: Which of R, T and TF to plan.
    """
    rng = np.random.default_rng(seed_sequence)

    seed = int(seed_sequence.generate_state(1)[0] % (2**31 - 1))

    n = adjacency.shape[0]

    anomalous = anomalous_nodes(adjacency, features, seed)

    kept = np.array([v for v in range(n) if v not in anomalous], dtype=np.int64)

    plans: dict[str, list[tuple[np.ndarray, np.ndarray | None]]] = {}

    if "R" in variants:

        size = max(1, int(np.floor(sample_rate * kept.size)))

        plans["R"] = [(np.sort(rng.choice(kept, size=size, replace=False)), None) for _ in range(subgraphs)]

    if "T" in variants or "TF" in variants:

        clusters = max(1, kept.size // subgraphs)

        sub = adjacency[np.ix_(kept, kept)] + np.eye(kept.size)

        labels = spectral_labels(sub, clusters, seed)

        members = [kept[labels == label] for label in np.unique(labels)]

        drawn = [np.sort(np.array([rng.choice(group) for group in members])) for _ in range(subgraphs)]

        if "T" in variants:

            plans["T"] = [(nodes, None) for nodes in drawn]

        if "TF" in variants:

            width = features.shape[1]

            keep = int(np.ceil(feature_fraction * width))

            masks = []

            for _ in range(subgraphs):

                mask = np.zeros(width, dtype=np.float32)

                mask[rng.choice(width, size=keep, replace=False)] = 1.0

                masks.append(mask)

            plans["TF"] = list(zip(drawn, masks))

    return SubgraphPlan(kept=kept, subgraphs=plans)


def plan_input(graph: Data, params: GraphProtParams, seed_sequence: np.random.SeedSequence) -> SubgraphPlan:
    """Plan one graph's subgraphs from its float64 adjacency and features."""
    adjacency = dense_adjacency(graph.edge_index, int(graph.num_nodes)).numpy()

    return plan_subgraphs(adjacency, graph.x.cpu().numpy().astype(np.float64), params.subgraphs, params.sample_rate, params.feature_fraction, seed_sequence, params.variants)


def _plan_task(task: tuple[Data, GraphProtParams, tuple[int, ...]]) -> SubgraphPlan:
    """plan_input in a planning process, seeded by the input's entropy."""
    graph, params, entropy = task

    return plan_input(graph, params, np.random.SeedSequence(entropy))


def vote(predictions: np.ndarray, num_classes: int) -> int:
    """The most frequent of the [K] predicted labels, the smaller on a tie."""
    return int(np.argmax(np.bincount(predictions, minlength=num_classes)))


def subgraph_vote(
    model: torch.nn.Module,
    graph: Data,
    subgraphs: list[tuple[np.ndarray, np.ndarray | None]],
    num_classes: int,
    device: torch.device,
) -> int:
    """Classify an input's subgraphs in one batch and return the voted class."""
    pieces = []

    for nodes, mask in subgraphs:

        subset = torch.as_tensor(nodes, dtype=torch.long)

        edge_index, _ = subgraph(subset, graph.edge_index.cpu(), relabel_nodes=True, num_nodes=int(graph.num_nodes))

        x = graph.x.cpu()[subset].float()

        if mask is not None:

            x = x * torch.as_tensor(mask, dtype=x.dtype)

        pieces.append(Data(x=x, edge_index=edge_index))

    batch = Batch.from_data_list(pieces).to(device)

    with torch.no_grad():

        logits = model(batch.x, batch.edge_index, batch.batch)

    return vote(logits.argmax(dim=-1).cpu().numpy(), num_classes)


class GraphProt:
    """GraphProt as a defense: the vote over an input's subgraphs answers it.

    Nothing is fitted or rejected; each variant is one entry. An input's
    draws are seeded by (seed, population, source_id), population 0 clean and
    1 triggered, so a clean test graph gets the same subgraphs under a
    backdoored and a clean model of its fold.

    Attributes:
        details: After decide, the mean share of an input's nodes the
            filtration removed, over the clean and the triggered inputs, and
            the mean node count of the clean inputs and of their subgraphs,
            per variant.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the defense call's settings."""
        self.params = params

        self.details: dict[str, float] = {}

    def fit(
        self,
        victim: torch.nn.Module,
        train_data: Sequence[Data],
        val_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> None:
        """Nothing is fitted: GraphProt reads only the victim's labels."""

    def decide(
        self,
        victim: torch.nn.Module,
        test_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> dict[str, Decisions]:
        """Classify every test input by the vote over its subgraphs.

        Args:
            victim: The run's victim, in eval mode.
            test_data: The fold's test split.
            ctx: The run's context; trigger_model is None for a clean model.

        Returns:
            One entry per variant: the voted class, every input accepted, no
            score.
        """
        device = torch.device(self.params.device)

        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, device)

        graphs = inputs.graphs

        triggered = inputs.population == TRIGGERED

        tasks = [(Data(x=graph.x.cpu(), edge_index=graph.edge_index.cpu()), self.params.graphprot, (self.params.seed, int(role), int(graph.source_id))) for graph, role in zip(graphs, triggered)]

        with ProcessPoolExecutor(max_workers=self.params.workers, mp_context=get_context("spawn")) as pool:

            plans = list(pool.map(_plan_task, tasks, chunksize=4))

        removed = np.array([(int(graph.num_nodes) - plan.kept.size) / int(graph.num_nodes) for graph, plan in zip(graphs, plans)])

        clean_plans = [plan for plan, role in zip(plans, triggered) if not role]

        self.details = {"removed_share_clean": float(removed[~triggered].mean()), "removed_share_triggered": (float(removed[triggered].mean()) if triggered.any() else float("nan")), "nodes_mean": float(np.mean([int(graph.num_nodes) for graph in inputs.clean])), **{f"subgraph_nodes_mean_{variant}": float(np.mean([nodes.size for plan in clean_plans for nodes, _ in plan.subgraphs[variant]])) for variant in self.params.graphprot.variants}}

        num_classes = int(victim.head[-1].out_features)

        accepted = np.ones(len(graphs), dtype=bool)

        score = np.full(len(graphs), np.nan)

        return {variant: inputs.decisions(accepted, np.array([subgraph_vote(victim, graph, plan.subgraphs[variant], num_classes, device) for graph, plan in zip(graphs, plans)]), score) for variant in self.params.graphprot.variants}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """Filtration and draws on one input, then the victim's vote on them.

        The vote reads the plan drawn for the same input, so the two are
        timed apart; every input is planned from SeedSequence(seed).

        Args:
            victim: The run's victim, in eval mode.

        Returns:
            The steps "graphprot_plan" (on the CPU) and "graphprot_queries".
        """
        device = torch.device(self.params.device)

        num_classes = int(victim.head[-1].out_features)

        planned: dict[int, SubgraphPlan] = {}

        def plan(graph: Data) -> float:
            planned[int(graph.source_id)] = plan_input(graph, self.params.graphprot, np.random.SeedSequence(self.params.seed))

            return 0.0

        def query(graph: Data) -> float:
            subgraphs = planned[int(graph.source_id)].subgraphs

            for variant in self.params.graphprot.variants:

                subgraph_vote(victim, graph, subgraphs[variant], num_classes, device)

            return 0.0

        return {"graphprot_plan": CostStep(torch.device("cpu"), plan), "graphprot_queries": CostStep(device, query)}
