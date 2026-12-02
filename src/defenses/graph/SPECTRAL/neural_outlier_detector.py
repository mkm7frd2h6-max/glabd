"""The neural outlier detector: an MLP on the spectrum.

The network is fitted on the clean fit sources the run's trigger accepts and
on their triggered versions; its threshold is placed on the clean calibration
sources at the statistical test's false-positive budget. A clean model has no
trigger, so the detector is not fitted and reports nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from dataclasses import replace
from functools import reduce

from torch_geometric.data import Data
import numpy as np
import torch

from src.defenses.graph.SPECTRAL.common import SupervisedDetector, filter_decisions, fit_detector, fit_pools, own_trigger
from src.utils.run_helper import load_trigger_file, sibling_run_id, trigger_path
from src.utils.graph_poison_helper import graph_test_inputs, load_fit_source
from src.params.backdoor_context_params import BackdoorContext
from src.params.defense_params import DefenseParams
from src.utils.spectrum_helper import graph_spectra
from src.models.spectral_mlp import SpectralMLP
from src.defenses import CostStep, Decisions


class NeuralOutlierDetector:
    """The neural detector as a filter.

    Attributes:
        pool: After fit, the clean pool.
        columns: After fit, the spectral positions the network reads.
        negatives: After fit, the clean graphs it was fitted on.
        detector: After fit, the network with its threshold, or None
            without a trigger.
    """

    def __init__(self, params: DefenseParams) -> None:
        """Keep the call's settings."""
        self.params = params

        self.device = torch.device(params.device)

        self.detector: SupervisedDetector | None = None

    def fit(self, victim: torch.nn.Module, train_data, val_data, ctx: BackdoorContext) -> None:
        """Fit the network on the pools of fit_pools and place its threshold.

        --fit_attacks takes the positives from other attacks' triggers of
        the same cell instead of the run's own. --transfer_from fits the
        network on the same cell of other datasets instead, each built as
        its own call builds it and used whole, on the spectral positions
        usable in all of them; --fine_tune lower then trains its input
        layer again on this cell, with the output layer kept. The
        threshold is always placed on this cell.

        Args:
            victim: The run's victim; not queried.
            train_data: The fold's training split.
            val_data: The fold's validation split.
            ctx: The run's context, whose trigger gives the positives.
        """
        params = self.params

        sources = []

        for dataset in params.mlp.transfer_from:

            cell = SimpleNamespace(**{**vars(params.cell), "dataset": dataset})

            source_train, source_val, source_ctx = load_fit_source(cell, self.device)

            source_params = replace(params, cell=cell, split=replace(params.split, clean_pool_fraction=1.0, mlp_fit_fraction=1.0))

            _, source_columns, _, source_negatives, source_positives, _ = fit_pools(source_params, source_train, source_val, own_trigger(source_params, source_ctx))

            sources.append((source_negatives, source_positives, source_columns))

        if params.mlp.fit_attacks:

            paths = [trigger_path(sibling_run_id(params.cell, attack=attack, stealth_weight=0.0)) for attack in params.mlp.fit_attacks]

            triggers = [(load_trigger_file(path, self.device), path) for path in paths]

        else:

            triggers = own_trigger(params, ctx)

        self.pool, self.columns, budget, self.negatives, positives, calibration = fit_pools(params, train_data, val_data, triggers)

        if not positives.sources.size:

            return

        self.columns = reduce(np.intersect1d, (source_columns for _, _, source_columns in sources), self.columns)

        fit_rows = [(source_negatives.spectra, source_positives.spectra) for source_negatives, source_positives, _ in sources] or [(self.negatives.spectra, positives.spectra)]

        network = fit_detector(np.concatenate([fit[0][:, self.columns] for fit in fit_rows]), np.concatenate([fit[1][:, self.columns] for fit in fit_rows]), SpectralMLP, params.mlp)

        if sources and params.mlp.fine_tune == "lower":

            network = fit_detector(self.negatives.spectra[:, self.columns], positives.spectra[:, self.columns], SpectralMLP, params.mlp, start=network.network)

        self.detector = network.calibrate(calibration.spectra[:, self.columns], budget)

    def decide(self, victim: torch.nn.Module, test_data, ctx: BackdoorContext) -> dict[str, Decisions]:
        """Filter the test graphs, clean and triggered.

        Args:
            victim: The run's victim.
            test_data: The fold's test split.
            ctx: The run's context.

        Returns:
            The entry "mlp", or nothing without a fitted network.
        """
        if self.detector is None:

            return {}

        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, self.device)

        spectra, missing = graph_spectra(inputs.graphs, self.params.spectrum)

        return {"mlp": filter_decisions(inputs, spectra[:, self.columns], missing, self.detector.decide)}

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """The steps of reading one test graph on the CPU, run in this order.

        Args:
            victim: The run's victim; not queried.

        Returns:
            spectrum (4/3 n^3 operations) and mlp (the scaler's
            2c, the hidden layer's 2(ch + h) and the output's 2h),
            or nothing without a fitted network.
        """
        if self.detector is None:

            return {}

        computed: dict[int, np.ndarray | None] = {}

        def spectrum(graph: Data) -> float | None:
            rows, missing = graph_spectra([graph], self.params.spectrum)

            computed[int(graph.source_id)] = None if missing[0] else rows[0]

            return None if missing[0] else 4.0 / 3.0 * int(graph.num_nodes) ** 3

        def mlp(graph: Data) -> float | None:
            row = computed[int(graph.source_id)]

            if row is None:

                return None

            self.detector.decide(row[None, self.columns])

            columns, hidden = int(self.columns.size), self.params.mlp.hidden_dim

            return 2 * columns + 2 * (columns * hidden + hidden) + 2 * hidden

        return {"spectrum": CostStep(torch.device("cpu"), spectrum), "mlp": CostStep(torch.device("cpu"), mlp)}
