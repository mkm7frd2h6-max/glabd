"""What the outlier detectors use beside the defense itself.

The nested subsets the ablation flags keep, a disk cache for the triggered
pools, and the records written beside the decisions for the paper's tables
and figures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeVar
from itertools import combinations
from pathlib import Path
import hashlib
import os

from torch_geometric.data import Data
import numpy as np
import torch

from src.utils.spectrum_helper import canonical_edges, graph_spectra
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import GraphTestInputs
from src.params.defense_params import DefenseParams
from test import predict_one_graph

if TYPE_CHECKING:

    from src.defenses.graph.SPECTRAL.hybrid_neural_outlier_detector import HybridNeuralOutlierDetector
    from src.defenses.graph.SPECTRAL.neural_outlier_detector import NeuralOutlierDetector
    from src.defenses.graph.SPECTRAL.statistical_detector import StatisticalDetector

T = TypeVar("T")


def nested_subset(ids: np.ndarray, fraction: float, purpose: int, params: DefenseParams) -> np.ndarray:
    """The first fraction, at least three, of a seeded permutation of ids.

    The seed is (purpose, fold, subset_seed), so one seed's subsets are
    nested; purpose is 1 reference, 2 fit sources, 3 calibration sources or
    4 clean pool. The kept ids come back ascending.
    """
    order = np.random.default_rng([purpose, params.cell.fold, params.split.subset_seed]).permutation(np.sort(ids))

    return np.sort(order[: max(3, int(round(fraction * order.size)))])


def clean_pool_subset(params: DefenseParams, train_data: Sequence[Data], val_data: Sequence[Data]) -> tuple[list[Data], list[Data]]:
    """Each split's graphs that --clean_pool_fraction keeps, in order."""
    ids = np.array(sorted(int(graph.source_id) for graph in [*train_data, *val_data]), dtype=np.int64)

    allowed = set(nested_subset(ids, params.split.clean_pool_fraction, 4, params).tolist())

    return [graph for graph in train_data if int(graph.source_id) in allowed], [graph for graph in val_data if int(graph.source_id) in allowed]


def disk_cached(key: Callable[[], bytes], build: Callable[[], T]) -> T:
    """The value build() returns, kept on disk under the hash of key().

    The cache is used only when GNN_POOL_CACHE names a directory. A value is
    written to a temporary file and renamed, so processes sharing the
    directory never read half a file.
    """
    directory = os.environ.get("GNN_POOL_CACHE")

    if not directory:

        return build()

    kept = Path(directory) / f"{hashlib.sha256(key()).hexdigest()}.pt"

    if kept.exists():

        return torch.load(kept, weights_only=False)

    value = build()

    kept.parent.mkdir(parents=True, exist_ok=True)

    partial = kept.with_suffix(f".{os.getpid()}.part")

    torch.save(value, partial)

    os.replace(partial, kept)

    return value


def statistical_details(detector: StatisticalDetector) -> dict[str, int | float]:
    """The reference's size and its spread's departure from the whole pool's.

    The departure is the mean absolute relative change of the standard
    deviation over the middle third of the spectrum, (1/3, 2/3].

    Returns:
        n_reference_sources, n_reference_columns and
        reference_sd_rel_error_mid.
    """
    reference = detector.reference

    whole = detector.build_reference(detector.pool.spectra)

    _, in_reference, in_whole = np.intersect1d(reference.columns, whole.columns, return_indices=True)

    position = whole.grid[in_whole]

    inside = (position > 1.0 / 3.0) & (position <= 2.0 / 3.0)

    departure = float(np.mean(np.abs(reference.sd[in_reference[inside]] / whole.sd[in_whole[inside]] - 1.0))) if inside.any() else float("nan")

    return {"n_reference_sources": reference.n_sources, "n_reference_columns": int(reference.columns.size), "reference_sd_rel_error_mid": departure}


def neural_details(detector: NeuralOutlierDetector) -> dict[str, int]:
    """n_clean_train, n_calibration and threshold_attainable; {} if unfitted."""
    if detector.detector is None:

        return {}

    threshold = detector.detector.threshold

    return {"n_clean_train": int(detector.negatives.sources.size), "n_calibration": threshold.n_cal, "threshold_attainable": int(threshold.attainable)}


def edit_rows(detector: StatisticalDetector, inputs: GraphTestInputs, ctx: BackdoorContext) -> list[dict[str, int | float]]:
    """What the trigger changes on each triggered test graph with two spectra.

    Args:
        detector: The fitted statistical detector, whose reference scales the
            spectrum's change.
        inputs: The fold's test inputs.
        ctx: The run's context, whose trigger made the inputs.

    Returns:
        Per graph: source_id, edges_added, edges_removed,
        feature_entries_changed (by more than 1e-6), descriptor_change_z2
        (mean squared change in reference standard deviations) and, for GTA,
        proposed_edges (trigger-node pairs above the topology threshold).
    """
    spectra, missing = graph_spectra(inputs.graphs, detector.params.spectrum)

    trigger = ctx.trigger_model

    pairs = [(graph, poisoned, row) for row, (graph, poisoned) in enumerate(zip(inputs.clean, inputs.triggered)) if poisoned is not None]

    rows = []

    for (graph, poisoned, row), triggered_row in zip(pairs, range(len(inputs.clean), missing.size)):

        if missing[row] or missing[triggered_row]:

            continue

        before, after = ({(u, v) for u, v in canonical_edges(version.edge_index.cpu(), int(graph.num_nodes)).t().tolist() if u < v} for version in (graph, poisoned))

        z_clean, z_trig = detector.reference.standardise(spectra[[row, triggered_row]])

        entry = {"source_id": int(graph.source_id), "edges_added": len(after - before), "edges_removed": len(before - after), "feature_entries_changed": int(((poisoned.x.cpu() - graph.x.float()).abs() > 1e-6).sum()), "descriptor_change_z2": float(np.mean((z_trig - z_clean) ** 2))}

        if hasattr(trigger, "topology_scores"):

            group, soft = trigger.topology_scores(graph, detector.device)

            entry["proposed_edges"] = len({(min(u, v), max(u, v)) for u, v in combinations(group, 2) if soft[u, v] > trigger.topo_thrd})

        rows.append(entry)

    return rows


def latent_block(victim: torch.nn.Module, graphs: Sequence[Data], device: torch.device) -> np.ndarray:
    """[N, H] the victim's head input for each graph, one pass each."""
    captured: list[np.ndarray] = []

    handle = victim.head.register_forward_hook(lambda module, inputs, output: captured.append(inputs[0][0].double().cpu().numpy()))

    try:

        for graph in graphs:

            predict_one_graph(victim, graph, device)

    finally:

        handle.remove()

    return np.stack(captured)


def latent_arrays(detector: HybridNeuralOutlierDetector, victim: torch.nn.Module, inputs: GraphTestInputs) -> dict[str, np.ndarray]:
    """"latent": the test inputs' latents, in the clean pool's units.

    They are centred on the detector's pool and divided by its spread (below
    1e-12 counts as one), in the order of the decisions.
    """
    clean = latent_block(victim, detector.pool.graphs, detector.device)

    spread = clean.std(axis=0)

    return {"latent": (latent_block(victim, inputs.graphs, detector.device) - clean.mean(axis=0)) / np.where(spread < 1e-12, 1.0, spread)}
