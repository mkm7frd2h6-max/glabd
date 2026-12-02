"""XGBD's score for one graph, and XGBD read as an input filter.

As in the reference, SubgraphX explains the classifier's prediction with at
most k + 2 nodes, k the known trigger size, and the score is the
cross-entropy on the edges touching them with the nodes those edges reach; a
poisoned graph should score low. Departures from the reference:

* the kept nodes keep their own features, not one-hot degrees;
* the reward scores each masked copy as its own graph, not all pooled;
* only the predicted class is explained, not every class;
* each graph has its own generator;
* a graph with no edge touching an explaining node is scored on its nodes.

Incoming graphs carry no label, so each is scored against the victim's
prediction, and minus the loss is its suspicion score.
"""

from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor
from multiprocessing.sharedctypes import Synchronized
from multiprocessing import get_context
from collections.abc import Sequence
from typing import Any
import copy

from torch_geometric.utils import remove_isolated_nodes, to_networkx
from torch_geometric.data import Data
import torch.nn.functional as F
import numpy as np
import torch

from src.defenses.graph.XGBD.subgraphx import MCTS, find_closest_node_result
from src.defenses.graph.XGBD.shapley import class_probability, mc_l_shapley
from src.params.defense_params import DefenseParams, XGBDParams
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import graph_test_inputs
from src.defenses.graph.SPECTRAL.common import fit_pools
from src.utils.metrics_helper import empirical_threshold
from src.defenses import TRIGGERED, CostStep, Decisions
from test import predict_one_graph


_WORKER: dict[str, Any] = {}
"""A scoring process's victim and device, set by _init_worker."""


def explaining_nodes(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    params: XGBDParams,
    rng,
) -> list[int]:
    """Sorted ids of the nodes SubgraphX holds responsible for the prediction.

    Args:
        model: The graph classifier, in eval mode.
        x: [n, F] node features.
        edge_index: [2, E] edge index.
        params: Search and reward settings, and the trigger size.
        rng: Source of randomness with a permutation method.
    """
    with torch.no_grad():

        predicted = int(model(x, edge_index).argmax(dim=-1))

    value = class_probability(model, x, edge_index, predicted)

    graph = to_networkx(Data(x=x, edge_index=edge_index))

    def reward(coalition: list[int]) -> float:
        return mc_l_shapley(coalition, graph, value, params.local_radius, params.sample_num, rng, x.device)

    search = MCTS(x, edge_index, reward, n_rollout=params.rollout, min_atoms=params.min_atoms, c_puct=params.c_puct, expand_atoms=params.expand_atoms)

    return find_closest_node_result(search.run(), params.trigger_size + 2).coalition


def explanatory_subgraph(x: torch.Tensor, edge_index: torch.Tensor, nodes: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Features and edges of the subgraph the explaining nodes' edges span.

    The nodes are renumbered; when no edge touches an explaining node, every
    node is returned without edges.
    """
    chosen = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)

    chosen[nodes] = True

    touching = edge_index[:, chosen[edge_index[0]] | chosen[edge_index[1]]]

    if touching.size(1) == 0:

        return x, touching

    kept_edges, _, kept_nodes = remove_isolated_nodes(touching, num_nodes=x.size(0))

    return x[kept_nodes], kept_edges


def backdoor_score(
    model: torch.nn.Module,
    graph: Data,
    params: XGBDParams,
    rng,
    device: torch.device,
) -> float:
    """XGBD's loss for one graph; low means suspected of poisoning.

    Args:
        model: The classifier trained on the possibly poisoned set, in eval
            mode.
        graph: The graph, with the label its loss is taken against in y.
        params: XGBD settings.
        rng: Source of randomness with a permutation method.
        device: Computation device.

    Returns:
        The classifier's cross-entropy on the explanatory subgraph.
    """
    x = graph.x.to(device)

    edge_index = graph.edge_index.to(device)

    nodes = explaining_nodes(model, x, edge_index, params, rng)

    sub_x, sub_edges = explanatory_subgraph(x, edge_index, nodes)

    with torch.no_grad():

        logits = model(sub_x, sub_edges)

    return float(F.cross_entropy(logits, graph.y.view(-1).to(device)))


def _init_worker(victim: torch.nn.Module, on_gpu: bool, started: Synchronized) -> None:
    """Put a scoring process's victim on its device, on one thread.

    Args:
        victim: The process's CPU copy of the victim.
        on_gpu: Whether the call runs on the GPU; the processes then take the
            visible GPUs in turn.
        started: Count of the processes that have taken a GPU.
    """
    torch.set_num_threads(1)

    device = torch.device("cpu")

    if on_gpu:

        with started.get_lock():

            index = started.value

            started.value += 1

        device = torch.device("cuda", index % torch.cuda.device_count())

    _WORKER["victim"] = victim.to(device)

    _WORKER["device"] = device


def _loss(task: tuple[Data, XGBDParams, tuple[int, ...]]) -> float:
    """backdoor_score of one graph in a scoring process, with its own seed."""
    graph, params, seed = task

    return backdoor_score(_WORKER["victim"], graph, params, np.random.default_rng(seed), _WORKER["device"])


class XGBD:
    """XGBD as a defense: an input filter that rejects what it flags.

    The calibration graphs are the calibration sources of the spectral
    defense's clean pool, so XGBD spends the same false-positive budget on
    the same held-out clean graphs; the cut is placed on their scores. A
    graph is explained with the generator seeded (seed, population,
    source_id), population 0 for calibration, 1 clean and 2 triggered, and a
    graph over XGBDParams.max_nodes nodes is accepted unscored.

    Attributes:
        budget: After fit, the false-positive budget of the cut.
        calibration: After fit, the calibration graphs, in ascending source
            id, at most XGBDParams.calibration_graphs of them.
        details: After decide, how many calibration scores the cut rests on
            and the threshold's attainable and at_ceiling flags.
        rows: After decide, the calibration graphs' source ids.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the defense call's settings."""
        self.params = params

        self.details: dict[str, float | int | str] = {}

        self.rows: dict[str, list[dict]] = {}

    def _explains(self, graph: Data) -> bool:
        """Whether the graph is small enough to be explained."""
        return int(graph.num_nodes) <= self.params.xgbd.max_nodes

    def _scores(
        self,
        pool: Executor,
        graphs: Sequence[Data],
        labels: np.ndarray,
        roles: np.ndarray,
    ) -> np.ndarray:
        """[N] minus XGBD's loss of each graph; NaN where unexplained.

        Args:
            pool: The scoring processes.
            graphs: The graphs.
            labels: [N] the class each graph's loss is taken against.
            roles: [N] each graph's population number in its seed.
        """
        explained = [self._explains(graph) for graph in graphs]

        tasks = [(Data(x=graph.x.cpu(), edge_index=graph.edge_index.cpu(), y=torch.tensor([int(label)])), self.params.xgbd, (self.params.seed, int(role), int(graph.source_id))) for graph, label, role, keep in zip(graphs, labels, roles, explained) if keep]

        losses = iter(pool.map(_loss, tasks, chunksize=1))

        return np.array([-next(losses) if keep else np.nan for keep in explained], dtype=np.float64)

    def fit(
        self,
        victim: torch.nn.Module,
        train_data: Sequence[Data],
        val_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> None:
        """Take the budget and calibration graphs from the spectral clean pool.

        They are those of the neural detector (fit_pools with no trigger, so
        nothing is replayed).

        Args:
            victim: The run's victim.
            train_data: The fold's training split.
            val_data: The fold's validation split.
            ctx: The run's context.

        Raises:
            ValueError: If no calibration graph is small enough to be
                explained, so no threshold could be placed.
        """
        _, _, self.budget, _, _, pool = fit_pools(self.params, train_data, val_data, [])

        calibration = list(pool.graphs)

        cap = self.params.xgbd.calibration_graphs

        if cap < len(calibration):

            drawn = np.random.default_rng(self.params.seed).choice(len(calibration), cap, replace=False)

            calibration = [calibration[i] for i in np.sort(drawn)]

        self.calibration = tuple(calibration)

        if not any(self._explains(graph) for graph in self.calibration):

            raise ValueError(f"No calibration graph has at most {self.params.xgbd.max_nodes} nodes (--xgbd_max_nodes), so XGBD cannot place its threshold; raise --xgbd_max_nodes.")

    def decide(
        self,
        victim: torch.nn.Module,
        test_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> dict[str, Decisions]:
        """Score the calibration graphs and every test input, then filter.

        Every graph is scored against the victim's prediction; the
        calibration graphs are scored here, so a cost measurement after fit
        does not pay for them.

        Args:
            victim: The run's victim, in eval mode.
            test_data: The fold's test split.
            ctx: The run's context; trigger_model is None for a clean model.

        Returns:
            The one entry "xgbd": the victim's class, the inputs scoring
            above the cut rejected, and minus the loss as the score.
        """
        device = torch.device(self.params.device)

        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, device)

        calibration_labels = np.array([predict_one_graph(victim, graph, device) for graph in self.calibration])

        context = get_context("spawn")

        with ProcessPoolExecutor(max_workers=self.params.workers, mp_context=context, initializer=_init_worker, initargs=(copy.deepcopy(victim).to(torch.device("cpu")), self.params.xgbd.device == "cuda", context.Value("i", 0))) as pool:

            calibration_score = self._scores(pool, self.calibration, calibration_labels, np.full(len(self.calibration), 0))

            score = self._scores(pool, inputs.graphs, inputs.victim_prediction, 1 + (inputs.population == TRIGGERED))

        threshold = empirical_threshold(calibration_score[~np.isnan(calibration_score)], self.budget)

        self.details = {"n_calibration": threshold.n_cal, "threshold_attainable": int(threshold.attainable), "threshold_at_ceiling": int(threshold.at_ceiling)}

        self.rows = {"calibration": [{"source_id": int(graph.source_id)} for graph in self.calibration]}

        return {"xgbd": inputs.decisions(~(score > threshold.tau), inputs.victim_prediction, score)}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """XGBD's explanation and loss of one input, as in a scoring process.

        It runs on --xgbd_device and outside deterministic mode, as the
        scoring processes do.

        Args:
            victim: The run's victim; a copy of it is explained.

        Returns:
            The one step "xgbd"; it declines a graph it does not explain.
        """
        device = torch.device(self.params.device) if self.params.xgbd.device == "cuda" else torch.device("cpu")

        explainer = copy.deepcopy(victim).to(device)

        def run(graph: Data) -> float | None:
            if not self._explains(graph):

                return None

            deterministic = torch.are_deterministic_algorithms_enabled()

            torch.use_deterministic_algorithms(False)

            try:

                backdoor_score(explainer, graph, self.params.xgbd, np.random.default_rng(self.params.seed), device)

            finally:

                torch.use_deterministic_algorithms(deterministic)

            return 0.0

        return {"xgbd": CostStep(device, run)}
