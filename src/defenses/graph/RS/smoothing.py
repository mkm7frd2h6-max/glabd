"""The smoothed classifier: Bernoulli noise on the adjacency, then a vote.

Each node pair keeps its status with probability keep_probability and flips
otherwise, independently. The prediction is the most frequent class over
num_samples noisy graphs if a two-sided binomial test at level alpha
separates it from the runner-up, else -1 (abstain). Unlike the reference's
Smooth_Ber, the noisy graphs are classified in batches and the adjacency
covers every node, not only those up to the largest id with an edge.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch_geometric.data import Data
from scipy.stats import binomtest
import numpy as np
import torch

from src.params.backdoor_context_params import BackdoorContext
from src.params.defense_params import DefenseParams, RSParams
from src.utils.graph_poison_helper import graph_test_inputs
from src.defenses import CostStep, Decisions


def noisy_copies(
    edge_index: torch.Tensor,
    num_nodes: int,
    copies: int,
    flip_probability: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Edge index of copies independently perturbed copies of one graph.

    Each node pair flips with flip_probability; generator lives on the edge
    index's device.

    Returns:
        [2, E'] both directions of every edge of the copies' disjoint union;
        copy c uses node ids c * num_nodes to (c + 1) * num_nodes - 1.
    """
    device = edge_index.device

    row, col = torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.bool, device=device)

    adjacency[edge_index[0], edge_index[1]] = True

    adjacency = adjacency | adjacency.t()

    status = adjacency[row, col]

    flips = torch.rand(copies, row.numel(), device=device, generator=generator) < flip_probability

    copy_id, pair = torch.nonzero(status.unsqueeze(0) ^ flips, as_tuple=True)

    offset = copy_id * num_nodes

    upper = torch.stack([row[pair] + offset, col[pair] + offset])

    return torch.cat([upper, upper.flip(0)], dim=1)


def class_counts(
    model: torch.nn.Module,
    graph: Data,
    params: RSParams,
    generator: torch.Generator,
    device: torch.device,
) -> np.ndarray:
    """[C] class counts of the base classifier over num_samples noisy graphs.

    The copies go through in chunks sized by params.message_budget.
    """
    x = graph.x.to(device)

    edge_index = graph.edge_index.to(device)

    num_nodes = x.size(0)

    pairs = max(num_nodes * (num_nodes - 1) // 2, 1)

    held = pairs * model.message_width

    chunk = max(1, min(params.num_samples, params.message_budget // held))

    counts: np.ndarray | None = None

    done = 0

    while done < params.num_samples:

        copies = min(chunk, params.num_samples - done)

        edges = noisy_copies(edge_index, num_nodes, copies, 1.0 - params.keep_probability, generator)

        batch = torch.arange(copies, device=device).repeat_interleave(num_nodes)

        with torch.no_grad():

            logits = model(x.repeat(copies, 1), edges, batch)

        votes = torch.bincount(logits.argmax(dim=-1), minlength=logits.size(-1))

        counts = votes.cpu().numpy() if counts is None else counts + votes.cpu().numpy()

        done += copies

    return counts


def smoothed_prediction(
    model: torch.nn.Module,
    graph: Data,
    params: RSParams,
    generator: torch.Generator,
    device: torch.device,
) -> int:
    """The smoothed classifier's prediction for one graph.

    Returns:
        The majority class, or -1 (abstain) when a two-sided binomial test at
        level params.alpha does not separate it from the runner-up.
    """
    counts = class_counts(model, graph, params, generator, device)

    first, second = np.argsort(counts)[::-1][:2]

    top, runner_up = int(counts[first]), int(counts[second])

    if binomtest(top, top + runner_up, p=0.5).pvalue > params.alpha:

        return -1

    return int(first)


class RandomizedSmoothing:
    """Randomized smoothing as a defense: the smoothed victim answers.

    Nothing is fitted, and an input on which the vote abstains is rejected.
    One generator seeded with DefenseParams.seed draws the noise for every
    input in order, the clean test graphs first, so a clean graph gets the
    same copies under a backdoored and a clean model; a generator on another
    kind of device draws other copies.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the defense call's settings."""
        self.params = params

    def fit(
        self,
        victim: torch.nn.Module,
        train_data: Sequence[Data],
        val_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> None:
        """Nothing is fitted: the base classifier is the victim itself."""

    def decide(
        self,
        victim: torch.nn.Module,
        test_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> dict[str, Decisions]:
        """Smooth the victim on every test input.

        Args:
            victim: The run's victim, in eval mode.
            test_data: The fold's test split.
            ctx: The run's context; trigger_model is None for a clean model.

        Returns:
            The one entry "rs": the smoothed class, -1 with the input
            rejected where the vote abstains, and no score.
        """
        device = torch.device(self.params.device)

        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, device)

        generator = torch.Generator(device=device).manual_seed(self.params.seed)

        prediction = np.array([smoothed_prediction(victim, graph, self.params.rs, generator, device) for graph in inputs.graphs])

        return {"rs": inputs.decisions(prediction != -1, prediction, np.full(prediction.size, np.nan))}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """The one step "rs": the smoothed vote on one input, seeded afresh."""
        device = torch.device(self.params.device)

        def run(graph: Data) -> float:
            generator = torch.Generator(device=device).manual_seed(self.params.seed)

            smoothed_prediction(victim, graph, self.params.rs, generator, device)

            return 0.0

        return {"rs": CostStep(device, run)}
