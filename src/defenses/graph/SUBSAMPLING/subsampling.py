"""Randomized subsampling of node pairs and the vote over subsampled graphs.

Follows Section 5.3 of Zhang et al. (SACMAT 2021): a copy keeps the status of
ceil(ratio * n (n - 1) / 2) node pairs drawn without replacement and sets every
other pair to no edge. The surviving edge count is drawn from its
hypergeometric law and the edges uniformly, so the pairs are never listed. The
smoothed classifier returns the most frequent label, the smaller on a tie, and
never abstains.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from fractions import Fraction
import filecmp

from torch_geometric.data import Batch, Data
import numpy as np
import torch

from src.utils.run_helper import CLEAN_MODEL, VICTIM_MODEL, checkpoint_path, complete_result, config_digest, result_path, run_location, sibling_run_id, trigger_path
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import graph_test_inputs
from src.defenses import TRIGGERED, CostStep, Decisions
from src.params.defense_params import DefenseParams
from src.models import load_victim


def kept_pair_count(num_nodes: np.ndarray, ratio: float) -> np.ndarray:
    """Node pairs a subsampled graph keeps, ceil(ratio * n (n - 1) / 2).

    The ratio is read as the decimal it is written as, so a tenth of 30 pairs
    is 3, where the float product would round up to 4.
    """
    fraction = Fraction(str(ratio))

    nodes = np.asarray(num_nodes, dtype=np.int64)

    pairs = nodes * (nodes - 1) // 2

    return -((-pairs * fraction.numerator) // fraction.denominator)


def unique_pairs(edge_index: torch.Tensor) -> np.ndarray:
    """[P, 2] undirected node pairs of an edge index, each once, no self-loops.

    The smaller node id comes first.
    """
    row, col = edge_index.cpu().numpy()

    off_diagonal = row != col

    low = np.minimum(row[off_diagonal], col[off_diagonal])

    high = np.maximum(row[off_diagonal], col[off_diagonal])

    return np.unique(np.stack([low, high], axis=1).reshape(-1, 2), axis=0)


def subsample_edges(
    edge_index: torch.Tensor,
    graph_of_node: torch.Tensor,
    num_nodes: np.ndarray,
    ratio: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Edge index of one subsampled copy of every graph in a batch.

    Args:
        edge_index: [2, E] edge index of the batch.
        graph_of_node: [N] graph of each node.
        num_nodes: [G] node count of each graph.
        ratio: Fraction of each graph's node pairs whose status is kept.
        rng: Generator of the draw.

    Returns:
        [2, E'] both directions of every kept edge, on edge_index's device.
    """
    pairs = unique_pairs(edge_index)

    graph_ids = graph_of_node.cpu().numpy()[pairs[:, 0]]

    nodes = np.asarray(num_nodes, dtype=np.int64)

    edges = np.bincount(graph_ids, minlength=nodes.size)

    total = nodes * (nodes - 1) // 2

    kept = kept_pair_count(nodes, ratio)

    surviving = np.zeros(nodes.size, dtype=np.int64)

    live = (edges > 0) & (kept > 0)

    surviving[live] = rng.hypergeometric(edges[live], total[live] - edges[live], kept[live])

    order = np.lexsort((rng.random(len(pairs)), graph_ids))

    grouped = graph_ids[order]

    rank = np.arange(order.size) - np.searchsorted(grouped, grouped, side="left")

    chosen = pairs[order[rank < surviving[grouped]]]

    both = np.concatenate([chosen, chosen[:, ::-1]]).T

    return torch.as_tensor(np.ascontiguousarray(both), dtype=edge_index.dtype, device=edge_index.device)


class BatchSubsampler:
    """Subsamples the graphs of each training batch afresh.

    Its generator is seeded with the run's seed and 0x5B5A, apart from every
    other stream, so the batches come in the same order as without
    subsampling.

    Args:
        ratio: Fraction of each graph's node pairs whose status is kept.
        seed: Seed of the run.
    """

    def __init__(self, ratio: float, seed: int) -> None:
        self.ratio = ratio

        self.rng = np.random.default_rng(np.random.SeedSequence((seed, 0x5B5A)))

    def __call__(self, batch: Batch) -> torch.Tensor:
        """Edge index of a subsampled copy of the batch, on its device."""
        counts = torch.bincount(batch.batch, minlength=batch.num_graphs)

        return subsample_edges(batch.edge_index, batch.batch, counts.cpu().numpy(), self.ratio, self.rng)


def smoothed_prediction(
    model: torch.nn.Module,
    graph: Data,
    ratio: float,
    samples: int,
    rng: np.random.Generator,
    device: torch.device,
) -> int:
    """The label most copies of one graph receive, the smaller one on a tie.

    Args:
        model: The base graph classifier, in eval mode.
        graph: The input graph.
        ratio: Fraction of the node pairs whose status a copy keeps.
        samples: Number of subsampled copies.
        rng: Generator of the draw.
        device: Computation device.
    """
    n = int(graph.num_nodes)

    copy_of_node = torch.arange(samples).repeat_interleave(n)

    offsets = (torch.arange(samples) * n).repeat_interleave(graph.edge_index.size(1))

    copies = graph.edge_index.cpu().repeat(1, samples) + offsets

    edges = subsample_edges(copies, copy_of_node, np.full(samples, n), ratio, rng)

    with torch.no_grad():

        logits = model(graph.x.to(device).repeat(samples, 1), edges.to(device), copy_of_node.to(device))

    counts = np.bincount(logits.argmax(dim=-1).cpu().numpy(), minlength=logits.size(-1))

    return int(np.argmax(counts))


class Subsampling:
    """Randomized subsampling as a defense: a smoothed classifier answers.

    The defense proper smooths the victim retrained under subsampling
    ("retrained_smoothed"); beside it stands the fold's clean model retrained
    and smoothed ("clean_smoothed"). Both read an input on the same copies,
    seeded by (seed, population, source_id). Nothing is rejected.

    Attributes:
        retrained: After fit, the victim retrained under subsampling.
        clean_model: After fit, the clean model retrained under subsampling.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the defense call's settings."""
        self.params = params

    def _sibling_model(self, in_channels: int, num_classes: int, **changes: object) -> torch.nn.Module:
        """Load the model of the cell's sibling run with the flags changes sets.

        The sibling must be stored complete and be the cell's run apart from
        the flags changes sets. A backdoored sibling must carry the digest of
        the cell's flags with changes applied, and the cell's trigger file
        byte for byte, since the cell's trigger is applied to its model. A
        clean sibling must record the configuration of the cell's clean run
        apart from train_subsample_ratio; the digest, the code version and
        the environment are not compared.

        Args:
            in_channels: Width of the node features.
            num_classes: Number of classes.
            **changes: The flags the sibling run sets differently.

        Returns:
            The model, in eval mode on the defense's device.

        Raises:
            FileNotFoundError: If the sibling, or the clean run a clean
                sibling is compared with, is not stored complete.
            RuntimeError: If the sibling is a run of another configuration,
                or a backdoored sibling's trigger differs from the cell's.
        """
        cell = self.params.cell

        run_id = sibling_run_id(cell, **changes)

        backdoored = changes.get("attack", cell.attack) != "none"

        checkpoint = checkpoint_path(run_id, VICTIM_MODEL if backdoored else CLEAN_MODEL)

        record = complete_result(result_path(run_id), cell.min_valid_epochs)

        if record is None or not checkpoint.exists():

            raise FileNotFoundError(f"{run_id}: no complete run at {checkpoint.parent}; train it with --train_subsample_ratio {self.params.subsampling.ratio}.")

        snapshot = record["config_snapshot"]

        if backdoored:

            expected = config_digest(SimpleNamespace(**{**vars(cell), **changes}))

            if snapshot.get("config_digest") != expected:

                raise RuntimeError(f"{run_id}: holds a run of another configuration (digest {snapshot.get('config_digest')}, the cell's flags with {changes} give {expected}).")

            if not filecmp.cmp(trigger_path(run_id), trigger_path(run_location(cell)), shallow=False):

                raise RuntimeError(f"{run_id}: its trigger.pt differs from the cell's, whose trigger is applied to its model.")

        else:

            clean_id = sibling_run_id(cell, attack="none")

            clean = complete_result(result_path(clean_id), cell.min_valid_epochs)

            if clean is None:

                raise FileNotFoundError(f"{clean_id}: the cell's clean run, which the clean sibling is compared with, is not stored complete.")

            differing = sorted(key for key in snapshot.keys() & clean["config_snapshot"].keys() if key not in ("train_subsample_ratio", "config_digest", "code_version", "environment") and snapshot[key] != clean["config_snapshot"][key])

            if differing:

                raise RuntimeError(f"{run_id}: differs from the cell's clean run {clean_id} in {differing}.")

        return load_victim(cell, in_channels, num_classes, checkpoint, torch.device(self.params.device))

    def _smoothed(
        self,
        model: torch.nn.Module,
        graphs: tuple[Data, ...],
        population: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        """[N] labels of one smoothed classifier, each input on its own copies.

        population gives each input's CLEAN or TRIGGERED, read in its seed.
        """
        params = self.params.subsampling

        return np.array([smoothed_prediction(model, graph, params.ratio, params.samples, np.random.default_rng(np.random.SeedSequence((self.params.seed, int(role), int(graph.source_id)))), device) for graph, role in zip(graphs, population == TRIGGERED)])

    def fit(
        self,
        victim: torch.nn.Module,
        train_data: Sequence[Data],
        val_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> None:
        """Load the victim and the clean model retrained under subsampling.

        They are the cell's sibling runs with --train_subsample_ratio at the
        smoothing ratio, the clean one with --attack none.

        Args:
            victim: The run's victim, whose head sizes the models' output.
            train_data: The fold's training split, whose features size their
                input.
            val_data: The fold's validation split.
            ctx: The run's context.

        Raises:
            FileNotFoundError: If either model is not stored complete.
            RuntimeError: If either is not the cell's sibling (see
                _sibling_model).
        """
        ratio = self.params.subsampling.ratio

        in_channels = int(train_data[0].x.size(1))

        num_classes = int(victim.head[-1].out_features)

        self.retrained = self._sibling_model(in_channels, num_classes, train_subsample_ratio=ratio)

        self.clean_model = self._sibling_model(in_channels, num_classes, attack="none", train_subsample_ratio=ratio)

    def decide(
        self,
        victim: torch.nn.Module,
        test_data: Sequence[Data],
        ctx: BackdoorContext,
    ) -> dict[str, Decisions]:
        """Read every test input through the two smoothed classifiers.

        Args:
            victim: The run's victim, in eval mode.
            test_data: The fold's test split.
            ctx: The run's context; trigger_model is None for a clean model.

        Returns:
            The entries "retrained_smoothed" and "clean_smoothed": each
            classifier's label, every input accepted, no score.
        """
        device = torch.device(self.params.device)

        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, device)

        graphs, population = inputs.graphs, inputs.population

        accepted = np.ones(len(graphs), dtype=bool)

        score = np.full(len(graphs), np.nan)

        return {"retrained_smoothed": inputs.decisions(accepted, self._smoothed(self.retrained, graphs, population, device), score), "clean_smoothed": inputs.decisions(accepted, self._smoothed(self.clean_model, graphs, population, device), score)}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """The retrained victim's smoothed vote on one input.

        Args:
            victim: The run's victim; the retrained one is queried.

        Returns:
            The one step "subsampling", its copies drawn from the defense's
            seed.
        """
        device = torch.device(self.params.device)

        params = self.params.subsampling

        def run(graph: Data) -> float:
            smoothed_prediction(self.retrained, graph, params.ratio, params.samples, np.random.default_rng(self.params.seed), device)

            return 0.0

        return {"subsampling": CostStep(device, run)}
