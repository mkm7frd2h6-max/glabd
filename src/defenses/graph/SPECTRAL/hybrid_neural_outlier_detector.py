"""The hybrid neural outlier detector: MLPs on the spectrum and node features.

The cosine descriptor profiles, over the nodes, how alike each node's features
are to its neighbours'. The feature MLP reads the descriptor; the fused MLP
reads the spectrum and the descriptor, each through its own hidden layer. Both
are fitted and calibrated as the neural detector is.
"""

from __future__ import annotations

from functools import partial, reduce
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace

from torch_geometric.data import Data
import numpy as np
import torch

from src.defenses.graph.SPECTRAL.common import SupervisedDetector, filter_decisions, fit_detector, fit_pools, own_trigger
from src.utils.run_helper import load_trigger_file, sibling_run_id, trigger_path
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import graph_test_inputs, load_fit_source
from src.utils.spectrum_helper import canonical_edges, graph_spectra
from src.params.defense_params import DefenseParams
from src.models.spectral_mlp import SpectralMLP
from src.models.hybrid_mlp import HybridMLP
from src.defenses import CostStep, Decisions


class HybridNeuralOutlierDetector:
    """The feature MLP and the fused MLP as filters.

    Attributes:
        pool: After fit, the clean pool.
        columns: After fit, the spectral positions the fused MLP reads.
        detectors: After fit, "feature" and "fused" with their
            thresholds.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the call's settings."""
        self.params = params

        self.device = torch.device(params.device)

    @staticmethod
    def _rank_positions(counts: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indices and weight of points even ranks among sorted values."""
        position = np.linspace(0.0, 1.0, points) * (counts[:, None] - 1)

        lower = np.minimum(np.floor(position).astype(np.int64), np.maximum(counts[:, None] - 2, 0))

        return lower, np.minimum(lower + 1, counts[:, None] - 1), position - lower

    def _cosine(self, graphs: Sequence[Data]) -> np.ndarray:
        """The cosine descriptor of each graph.

        Each node's sorted cosine similarities to its neighbours are read at
        cosine.node_points ranks, and each such coordinate over the nodes
        at cosine.graph_points ranks. A graph without edges gets zeros.

        Args:
            graphs: The graphs.

        Returns:
            [len(graphs), node_points * graph_points] descriptors.
        """
        params = self.params.cosine

        width = params.node_points * params.graph_points

        descriptors = []

        for graph in graphs:

            source, target = canonical_edges(graph.edge_index.cpu(), int(graph.num_nodes)).numpy()

            if source.size == 0:

                descriptors.append(np.zeros(width))

                continue

            features = graph.x.detach().cpu().double().numpy()

            norm = np.linalg.norm(features, axis=1)

            dot = np.einsum("ij,ij->i", features[source], features[target])

            scale = norm[source] * norm[target]

            cosine = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0.0)

            order = np.lexsort((cosine, source))

            source, cosine = source[order], cosine[order]

            _, start, degree = np.unique(source, return_index=True, return_counts=True)

            lower, upper, weight = self._rank_positions(degree, params.node_points)

            nodes = np.sort((1.0 - weight) * cosine[start[:, None] + lower] + weight * cosine[start[:, None] + upper], axis=0)

            lower, upper, weight = self._rank_positions(np.array([nodes.shape[0]]), params.graph_points)

            descriptors.append(((1.0 - weight[0][:, None]) * nodes[lower[0]] + weight[0][:, None] * nodes[upper[0]]).T.reshape(-1))

        return np.array(descriptors, dtype=np.float64).reshape(-1, width)

    def _rows(self, spectra: np.ndarray, graphs: Sequence[Data]) -> dict[str, np.ndarray]:
        """Each network's rows: the descriptor, and the spectrum with it."""
        cosine = self._cosine(graphs)

        return {"feature": cosine, "fused": np.hstack([spectra[:, self.columns], cosine])}

    def fit(self, victim: torch.nn.Module, train_data: Sequence[Data], val_data: Sequence[Data], ctx: BackdoorContext) -> None:
        """Fit both networks on the pools of fit_pools; place the thresholds.

        --fit_attacks takes the positives from other attacks' triggers of
        the same cell instead of the run's own. --transfer_from fits the
        networks on the same cell of other datasets instead, each built as
        its own call builds it and used whole, on the spectral positions
        usable in all of them; --fine_tune lower then trains their input
        layers again on this cell, with the head kept. The thresholds are
        always placed on this cell.

        Args:
            victim: The run's victim; not queried.
            train_data: The fold's training split.
            val_data: The fold's validation split.
            ctx: The run's context, whose trigger gives the positives.
        """
        mlp = self.params.mlp

        sources = []

        for dataset in mlp.transfer_from:

            cell = SimpleNamespace(**{**vars(self.params.cell), "dataset": dataset})

            source_train, source_val, source_ctx = load_fit_source(cell, self.device)

            source_params = replace(self.params, cell=cell, split=replace(self.params.split, clean_pool_fraction=1.0, mlp_fit_fraction=1.0))

            _, source_columns, _, source_negatives, source_positives, _ = fit_pools(source_params, source_train, source_val, own_trigger(source_params, source_ctx))

            sources.append((source_negatives, source_positives, source_columns))

        if mlp.fit_attacks:

            paths = [trigger_path(sibling_run_id(self.params.cell, attack=attack, stealth_weight=0.0)) for attack in mlp.fit_attacks]

            triggers = [(load_trigger_file(path, self.device), path) for path in paths]

        else:

            triggers = own_trigger(self.params, ctx)

        self.pool, columns, budget, negatives, positives, calibration = fit_pools(self.params, train_data, val_data, triggers)

        self.columns = reduce(np.intersect1d, (source_columns for _, _, source_columns in sources), columns)

        rows = [self._rows(part.spectra, part.graphs) for part in (negatives, positives, calibration)]

        fit_rows = [[self._rows(part.spectra, part.graphs) for part in (source_negatives, source_positives)] for source_negatives, source_positives, _ in sources] or [rows[:2]]

        self.detectors: dict[str, SupervisedDetector] = {}

        for name, build in (("feature", SpectralMLP), ("fused", partial(HybridMLP, self.columns.size))):

            network = fit_detector(np.concatenate([fit[0][name] for fit in fit_rows]), np.concatenate([fit[1][name] for fit in fit_rows]), build, mlp)

            if sources and mlp.fine_tune == "lower":

                network = fit_detector(rows[0][name], rows[1][name], build, mlp, start=network.network)

            self.detectors[name] = network.calibrate(rows[2][name], budget)

    def decide(self, victim: torch.nn.Module, test_data: Sequence[Data], ctx: BackdoorContext) -> dict[str, Decisions]:
        """Filter the test graphs, clean and triggered, with both networks.

        Args:
            victim: The run's victim.
            test_data: The fold's test split.
            ctx: The run's context.

        Returns:
            The entries "feature" and "fused".
        """
        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, self.device)

        spectra, missing = graph_spectra(inputs.graphs, self.params.spectrum)

        features = self._rows(spectra, inputs.graphs)

        return {name: filter_decisions(inputs, features[name], missing, detector.decide) for name, detector in self.detectors.items()}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """The steps of reading one test graph on the CPU, run in this order.

        A graph without a spectrum is not read, as in decide. With n
        nodes, d features, E stored directed edges (every dataset
        stores each edge both ways, without self-loops), P node points,
        Q graph points, h hidden units and k head units, the
        operations counted are:

        - spectrum: 4/3 n^3;
        - cosine: the norms 2nd, the dot products 2Ed, the
          cosines 2E and the rank interpolations 4P(n + Q), with every
          node counted; the sorts are not counted, and a graph without edges
          costs nothing;
        - feature: on the c = PQ descriptor, the scaler's 2c, the
          hidden layer's 2(ch + h) and the output's 2h;
        - fused: on s spectral positions and the descriptor, the
          scaler's 2(s + c), the two hidden layers' 2(sh + h) + 2(ch +
          h), the head's 2(2hk + k) and the output's 2k.

        Args:
            victim: The run's victim; not queried.

        Returns:
            spectrum, cosine, feature and fused.
        """
        computed: dict[int, tuple[np.ndarray, np.ndarray | None] | None] = {}

        points, mlp = self.params.cosine, self.params.mlp

        width, hidden, head = points.node_points * points.graph_points, mlp.hidden_dim, mlp.hybrid_hidden_dim

        def spectrum(graph: Data) -> float | None:
            rows, missing = graph_spectra([graph], self.params.spectrum)

            computed[int(graph.source_id)] = None if missing[0] else (rows[0, self.columns], None)

            return None if missing[0] else 4.0 / 3.0 * int(graph.num_nodes) ** 3

        def cosine(graph: Data) -> float | None:
            if computed[int(graph.source_id)] is None:

                return None

            computed[int(graph.source_id)] = (computed[int(graph.source_id)][0], self._cosine([graph])[0])

            nodes, edges, features = int(graph.num_nodes), int(graph.edge_index.size(1)), int(graph.x.size(1))

            return 0.0 if edges == 0 else 2.0 * nodes * features + 2.0 * edges * features + 2.0 * edges + 4.0 * points.node_points * (nodes + points.graph_points)

        def feature(graph: Data) -> float | None:
            if computed[int(graph.source_id)] is None:

                return None

            self.detectors["feature"].decide(computed[int(graph.source_id)][1][None, :])

            return 2 * width + 2 * (width * hidden + hidden) + 2 * hidden

        def fused(graph: Data) -> float | None:
            if computed[int(graph.source_id)] is None:

                return None

            self.detectors["fused"].decide(np.hstack(computed[int(graph.source_id)])[None, :])

            columns = int(self.columns.size)

            return 2 * (columns + width) + 2 * (columns * hidden + hidden) + 2 * (width * hidden + hidden) + 2 * (2 * hidden * head + head) + 2 * head

        return {"spectrum": CostStep(torch.device("cpu"), spectrum), "cosine": CostStep(torch.device("cpu"), cosine), "feature": CostStep(torch.device("cpu"), feature), "fused": CostStep(torch.device("cpu"), fused)}
