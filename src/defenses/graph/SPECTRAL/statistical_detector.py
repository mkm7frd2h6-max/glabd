"""The statistical outlier detector: a pointwise Gaussian test on the spectrum.

Each usable spectral position is standardised against the clean pool's mean and
standard deviation; a graph is flagged when a Holm-corrected two-sided test
rejects at some position. It needs no trigger.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from torch_geometric.data import Data
import numpy as np
import torch

from src.defenses.graph.SPECTRAL.common import GraphPool, build_clean_pool, filter_decisions, reject_any, usable_columns
from src.utils.graph_poison_helper import graph_test_inputs, load_fit_source
from src.utils.outlier_helper import clean_pool_subset, nested_subset
from src.params.backdoor_context_params import BackdoorContext
from src.params.defense_params import DefenseParams
from src.utils.spectrum_helper import graph_spectra
from src.defenses import CostStep, Decisions


@dataclass(frozen=True)
class CleanReference:
    """The clean mean and spread at each scored spectral position.

    Attributes:
        columns: Grid indices of the scored positions.
        grid: The scored positions.
        mean: Clean mean at each.
        sd: Clean standard deviation at each.
        n_sources: Clean graphs behind the estimate.
        eps: Added to sd before dividing.
    """

    columns: np.ndarray
    grid: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    n_sources: int
    eps: float

    def standardise(self, spectra: np.ndarray) -> np.ndarray:
        """Standardised deviations of [M, G] spectra."""
        return (spectra[:, self.columns].astype(np.float64) - self.mean) / (self.sd + self.eps)


class StatisticalDetector:
    """The statistical detector as a filter.

    Attributes:
        pool: After fit, the clean pool.
        reference: After fit, the clean reference.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the call's settings."""
        self.params = params

        self.device = torch.device(params.device)

    def build_reference(self, spectra: np.ndarray) -> CleanReference:
        """The reference of [U, G] clean spectra."""
        grid = self.params.spectrum.grid

        columns = usable_columns(spectra, grid, self.params.gaussian)

        block = spectra[:, columns].astype(np.float64)

        return CleanReference(columns=columns, grid=grid[columns].astype(np.float64), mean=block.mean(axis=0), sd=block.std(axis=0, ddof=1), n_sources=int(block.shape[0]), eps=self.params.gaussian.eps)

    def _flag(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each spectrum's largest absolute deviation and its flag."""
        z = self.reference.standardise(spectra)

        return np.abs(z).max(axis=1), reject_any(z, self.params.gaussian.alpha)

    def fit(self, victim: torch.nn.Module, train_data, val_data, ctx: BackdoorContext) -> None:
        """Build the clean pool and its reference.

        --clean_pool_fraction keeps a subset of the fold's graphs for the
        pool and --reference_fraction a subset of the pool's sources for
        the reference; at 1, their default, everything is kept.
        --transfer_from builds the reference from the clean pools of the
        same cell on other datasets instead, with all their graphs.

        Args:
            victim: The run's victim; not queried.
            train_data: The fold's training split.
            val_data: The fold's validation split.
            ctx: The run's context; not read.
        """
        self.pool: GraphPool = build_clean_pool(self.params, *clean_pool_subset(self.params, train_data, val_data))

        sources = []

        for dataset in self.params.mlp.transfer_from:

            cell = SimpleNamespace(**{**vars(self.params.cell), "dataset": dataset})

            source_train, source_val, _ = load_fit_source(cell, self.device)

            sources.append(build_clean_pool(self.params, source_train, source_val).spectra)

        reference = np.concatenate(sources) if sources else self.pool.take(nested_subset(self.pool.sources, self.params.split.reference_fraction, 1, self.params)).spectra

        self.reference = self.build_reference(reference)

    def decide(self, victim: torch.nn.Module, test_data, ctx: BackdoorContext) -> dict[str, Decisions]:
        """Filter the test graphs, clean and triggered.

        Args:
            victim: The run's victim.
            test_data: The fold's test split.
            ctx: The run's context.

        Returns:
            The entry "statistical".
        """
        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, self.device)

        spectra, missing = graph_spectra(inputs.graphs, self.params.spectrum)

        return {"statistical": filter_decisions(inputs, spectra, missing, self._flag)}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """The steps of reading one test graph on the CPU, run in this order.

        Args:
            victim: The run's victim; not queried.

        Returns:
            spectrum (4/3 n^3 operations) and statistical (none
            counted).
        """
        computed: dict[int, np.ndarray | None] = {}

        def spectrum(graph: Data) -> float | None:
            rows, missing = graph_spectra([graph], self.params.spectrum)

            computed[int(graph.source_id)] = None if missing[0] else rows[0]

            return None if missing[0] else 4.0 / 3.0 * int(graph.num_nodes) ** 3

        def statistical(graph: Data) -> float | None:
            row = computed[int(graph.source_id)]

            if row is None:

                return None

            self._flag(row[None, :])

            return 0.0

        return {"spectrum": CostStep(torch.device("cpu"), spectrum), "statistical": CostStep(torch.device("cpu"), statistical)}
