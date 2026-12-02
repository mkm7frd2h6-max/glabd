"""What the three outlier detectors share.

The clean pool (the fold's training and validation graphs), its usable
spectral positions, the statistical test and its false-positive budget, the
pools a network is fitted and calibrated on, the supervised network and the
filter over the test inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import copy

from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from scipy.special import erfc
import numpy as np
import torch

from src.params.defense_params import DefenseParams, GaussianParams, MLPParams, SpectrumParams
from src.utils.outlier_helper import clean_pool_subset, disk_cached, nested_subset
from src.utils.metrics_helper import Threshold, empirical_threshold
from src.params.backdoor_context_params import BackdoorContext
from src.utils.run_helper import sibling_run_id, trigger_path
from src.utils.graph_poison_helper import GraphTestInputs
from src.defenses import CLEAN, TRIGGERED, Decisions
from src.utils.spectrum_helper import graph_spectra
from src.attacks import BaseTrigger


@dataclass(frozen=True)
class GraphPool:
    """Graphs with their source ids and spectra, row by row.

    Attributes:
        sources: [P] source id of each graph.
        spectra: [P, G] spectrum of each graph.
        graphs: [P] the graphs.
    """

    sources: np.ndarray
    spectra: np.ndarray
    graphs: tuple[Data, ...]

    def take(self, sources: np.ndarray) -> GraphPool:
        """The rows whose source is among sources, in their order here."""
        keep = np.isin(self.sources, sources)

        return GraphPool(sources=self.sources[keep], spectra=self.spectra[keep], graphs=tuple(graph for graph, kept in zip(self.graphs, keep) if kept))

    @classmethod
    def build(cls, sources: Sequence[int], graphs: Sequence[Data], spectrum: SpectrumParams) -> GraphPool:
        """The graphs that have a spectrum, with their sources and spectra."""
        spectra, missing = graph_spectra(graphs, spectrum)

        return cls(sources=np.asarray(sources, dtype=np.int64).reshape(-1)[~missing], spectra=spectra[~missing], graphs=tuple(graph for graph, gone in zip(graphs, missing) if not gone))


@dataclass(frozen=True)
class SupervisedDetector:
    """A fitted network, its input scaler and, once calibrated, its threshold.

    Attributes:
        scaler: Standardiser fitted on the training rows.
        network: The network; one logit per row.
        threshold: The threshold, None before calibration.
    """

    scaler: StandardScaler
    network: torch.nn.Module
    threshold: Threshold | None = None

    def score(self, rows: np.ndarray) -> np.ndarray:
        """[M] triggered-class probability of each of [M, C] rows."""
        if rows.shape[0] == 0:

            return np.zeros(0, dtype=np.float64)

        features = self.scaler.transform(rows.astype(np.float64))

        with torch.no_grad():

            logits = self.network(torch.tensor(features, dtype=torch.float32))

        return torch.sigmoid(logits).squeeze(1).numpy().astype(np.float64)

    def calibrate(self, rows: np.ndarray, alpha: float) -> SupervisedDetector:
        """This detector with its threshold placed on clean rows at alpha."""
        return replace(self, threshold=empirical_threshold(self.score(rows), alpha))

    def decide(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The probabilities of rows and whether each is flagged."""
        score = self.score(rows)

        return score, score > self.threshold.tau


def usable_columns(spectra: np.ndarray, grid: np.ndarray, gaussian: GaussianParams) -> np.ndarray:
    """The positions past zero whose clean spread reaches sd_floor.

    Args:
        spectra: [U, G] clean spectra.
        grid: [G] normalized positions.
        gaussian: The Gaussian test's settings.

    Returns:
        The column indices, ascending.
    """
    keep = spectra.std(axis=0, ddof=1) >= gaussian.sd_floor

    keep &= grid > 0.0

    return np.nonzero(keep)[0]


def reject_any(z: np.ndarray, alpha: float) -> np.ndarray:
    """Whether Holm's test rejects each row of deviations at some position.

    Holm rejects at some position exactly when the smallest two-sided p-value
    times the number of positions is below alpha.

    Args:
        z: [M, R] standardised deviations.
        alpha: Family-wise level.

    Returns:
        [M] flags.
    """
    if z.size == 0:

        return np.zeros(z.shape[0], dtype=bool)

    return erfc(np.abs(np.asarray(z, dtype=np.float64)).max(axis=1) / np.sqrt(2.0)) * z.shape[1] < alpha


def clean_rejection_budget(spectra: np.ndarray, columns: np.ndarray, gaussian: GaussianParams) -> float:
    """The false-positive budget: the test's leave-one-out rejection rate.

    Each clean graph is standardised against all the others, in closed form.

    Args:
        spectra: [P, G] clean spectra.
        columns: Positions scored.
        gaussian: The test's level and eps.

    Returns:
        Share of the clean graphs the test rejects.
    """
    block = spectra[:, columns].astype(np.float64)

    count = block.shape[0]

    centred = block - block.mean(axis=0)

    mean_loo = (centred.sum(axis=0) - centred) / (count - 1)

    ss_loo = ((centred**2).sum(axis=0) - centred**2) - (count - 1) * mean_loo**2

    sd_loo = np.sqrt(np.maximum(ss_loo, 0.0) / (count - 2))

    return float(reject_any((centred - mean_loo) / (sd_loo + gaussian.eps), gaussian.alpha).mean())


def build_clean_pool(params: DefenseParams, train_data: Sequence[Data], val_data: Sequence[Data]) -> GraphPool:
    """The clean pool: training and validation graphs with a spectrum.

    Args:
        params: The call's settings.
        train_data: The fold's training split.
        val_data: The fold's validation split.

    Returns:
        The clean pool.
    """
    ordered = sorted([*train_data, *val_data], key=lambda graph: int(graph.source_id))

    return GraphPool.build([int(graph.source_id) for graph in ordered], ordered, params.spectrum)


def own_trigger(params: DefenseParams, ctx: BackdoorContext) -> list[tuple[BaseTrigger, Path]]:
    """The run's trigger with its file, or nothing for a clean model.

    Args:
        params: The call's settings.
        ctx: The run's context.

    Returns:
        The triggers to replay.
    """
    if ctx.trigger_model is None:

        return []

    return [(ctx.trigger_model, trigger_path(sibling_run_id(params.cell)))]


def fit_pools(params: DefenseParams, train_data: Sequence[Data], val_data: Sequence[Data], triggers: list[tuple[BaseTrigger, Path]]) -> tuple[GraphPool, np.ndarray, float, GraphPool, GraphPool, GraphPool]:
    """The pools a network is fitted and calibrated on.

    split.calibration_fraction of the clean pool's sources, drawn with
    split.seed, are held out for calibration; the rest are the fit sources.
    The positives are the triggered graphs of the fit sources, trigger by
    trigger, without those a trigger declines or that have no spectrum; the
    negatives are the clean graphs of the same sources, each once.
    --clean_pool_fraction keeps a subset of the fold's graphs for the clean
    pool, and --mlp_fit_fraction and --mlp_calibration_fraction a subset of
    the fit and calibration sources; at 1, their default, everything is kept.
    Each trigger's graphs are cached by disk_cached, keyed by the trigger
    file, the clean pool's sources, the grid and the device type.

    Args:
        params: The call's settings.
        train_data: The fold's training split.
        val_data: The fold's validation split.
        triggers: The triggers with the files they were loaded from.

    Returns:
        The clean pool, its usable spectral positions, the false-positive
        budget, the negatives, the positives and the calibration graphs.
    """
    device = torch.device(params.device)

    pool = build_clean_pool(params, *clean_pool_subset(params, train_data, val_data))

    columns = usable_columns(pool.spectra, params.spectrum.grid, params.gaussian)

    budget = clean_rejection_budget(pool.spectra, columns, params.gaussian)

    shuffled = np.random.default_rng(params.split.seed).permutation(np.unique(pool.sources))

    cut = int(round(len(shuffled) * (1.0 - params.split.calibration_fraction)))

    fit_sources, calibration_sources = np.sort(shuffled[:cut]), np.sort(shuffled[cut:])

    def key(path: Path) -> bytes:
        stat = Path(path).stat()

        return "|".join((f"{GraphPool.__module__}.{GraphPool.__qualname__}", str(Path(path).resolve()), str(stat.st_size), str(stat.st_mtime_ns), str(params.spectrum.grid_points), device.type)).encode() + pool.sources.tobytes()

    def build(trigger: BaseTrigger) -> GraphPool:
        accepted = [(int(source), poisoned) for source, poisoned in zip(pool.sources, (trigger.apply(graph, device) for graph in pool.graphs)) if poisoned is not None]

        return GraphPool.build([source for source, _ in accepted], [poisoned for _, poisoned in accepted], params.spectrum)

    parts = [disk_cached(partial(key, path), partial(build, trigger)) for trigger, path in triggers]

    triggered = GraphPool(sources=np.concatenate([np.zeros(0, dtype=np.int64), *(part.sources for part in parts)]), spectra=np.concatenate([np.zeros((0, params.spectrum.grid.size)), *(part.spectra for part in parts)]), graphs=tuple(graph for part in parts for graph in part.graphs))

    positives = triggered.take(nested_subset(fit_sources, params.split.mlp_fit_fraction, 2, params))

    return pool, columns, budget, pool.take(np.unique(positives.sources)), positives, pool.take(nested_subset(calibration_sources, params.split.mlp_calibration_fraction, 3, params))


def fit_detector(negatives: np.ndarray, positives: np.ndarray, build: Callable[[int, MLPParams], torch.nn.Module], params: MLPParams, start: torch.nn.Module | None = None) -> SupervisedDetector:
    """Standardise clean and triggered rows and train a network on them.

    The rows are stacked column-major, which fixes the order of the scaler's
    sums and so its statistics to the last bit. Training is binary
    cross-entropy with Adam on one thread, in a seeded order, so the weights
    are reproducible.

    Args:
        negatives: [N, C] clean rows.
        positives: [M, C] triggered rows.
        build: Builds the untrained network from the row width.
        params: Architecture and optimiser settings.
        start: A fitted network to tune instead: a copy of it is trained in
            its input layers (branches) alone, with the rest kept.

    Returns:
        The fitted detector, without a threshold.
    """
    rows = np.asfortranarray(np.concatenate([negatives, positives]))

    scaler = StandardScaler().fit(rows)

    features = torch.tensor(scaler.transform(rows), dtype=torch.float32)

    targets = torch.tensor(np.concatenate([np.zeros(negatives.shape[0]), np.ones(positives.shape[0])]), dtype=torch.float32).unsqueeze(1)

    if start is None:

        network = build(features.shape[1], params)

        trained = list(network.parameters())

    else:

        network = copy.deepcopy(start)

        network.requires_grad_(False)

        for branch in network.branches:

            branch.requires_grad_(True)

        trained = [parameter for branch in network.branches for parameter in branch.parameters()]

    optimiser = torch.optim.Adam(trained, lr=params.learning_rate)

    loss_function = torch.nn.BCEWithLogitsLoss()

    generator = torch.Generator().manual_seed(params.seed)

    threads = torch.get_num_threads()

    torch.set_num_threads(1)

    network.train()

    try:

        for _ in range(params.epochs):

            order = torch.randperm(features.shape[0], generator=generator)

            for begin in range(0, features.shape[0], params.batch_size):

                batch = order[begin : begin + params.batch_size]

                optimiser.zero_grad()

                loss = loss_function(network(features[batch]), targets[batch])

                loss.backward()

                optimiser.step()

    finally:

        torch.set_num_threads(threads)

    network.eval()

    return SupervisedDetector(scaler=scaler, network=network)


def filter_decisions(inputs: GraphTestInputs, features: np.ndarray, missing: np.ndarray, reader: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]) -> Decisions:
    """A filter's verdicts; an input without a spectrum passes.

    The clean and the triggered inputs are read as separate blocks.

    Args:
        inputs: The test inputs.
        features: [R, C] what the filter reads of each input.
        missing: [R] the inputs without a spectrum.
        reader: Scores and flags a block of rows.

    Returns:
        The decisions: the victim's class where accepted.
    """
    accepted = np.ones(missing.size, dtype=bool)

    score = np.full(missing.size, np.nan)

    for population in (CLEAN, TRIGGERED):

        rows = (inputs.population == population) & ~missing

        score[rows], flagged = reader(features[rows])

        accepted[rows] = ~flagged

    return inputs.decisions(accepted, inputs.victim_prediction, score)
