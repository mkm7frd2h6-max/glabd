"""The defenses of graph classifiers, one package per method under graph/.

Each package offers one class with the Defense interface: fit sees the
fold's training and validation splits, decide its test split, and the
Decisions it returns become the reported metrics. A package reads
src.utils, src.params, src.models, the root test module, this module and
itself; it may also read SPECTRAL, and only SPECTRAL reads the attacks.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from torch_geometric.data import Data
import numpy as np
import torch

CLEAN = "clean"
TRIGGERED = "triggered"


@dataclass(frozen=True)
class Decisions:
    """What one defense did with every test input of a cell.

    A test input is a test graph, clean or carrying the run's trigger; a
    defense that only filters returns the victim's class.

    Attributes:
        population: [N] CLEAN or TRIGGERED.
        source_id: [N] index of the input's graph or node in its dataset; a
            triggered input shares it with its own clean version.
        label: [N] true label.
        victim_prediction: [N] the victim's class for the input, without
            the defense.
        accepted: [N] False where the defense rejected the input.
        prediction: [N] the class the defense returned for the input.
        score: [N] how suspicious the input looked; NaN where the defense
            gives no score.
    """

    population: np.ndarray
    source_id: np.ndarray
    label: np.ndarray
    victim_prediction: np.ndarray
    accepted: np.ndarray
    prediction: np.ndarray
    score: np.ndarray


@dataclass(frozen=True)
class CostStep:
    """One timed step of a defense on a single input.

    Attributes:
        device: Where the step runs, so that the timer synchronises it.
        run: Reads one input and returns the operations it spent outside the
            victim's forward passes, or None when it does not read the input.
    """

    device: torch.device
    run: Callable[[Data], float | None]


class Defense(Protocol):
    """One defense read on one cell, built from DefenseParams.

    The data are the fold's splits; ctx is the run's BackdoorContext, whose
    trigger_model is None for a clean model.
    """

    def fit(
        self,
        victim: torch.nn.Module,
        train_data,
        val_data,
        ctx,
    ) -> None:
        """Fit what the defense needs from the training split."""

    def decide(
        self,
        victim: torch.nn.Module,
        test_data,
        ctx,
    ) -> dict[str, Decisions]:
        """Read every test input; one entry per detector or variant reported."""

    def cost_steps(self, victim: torch.nn.Module) -> dict[str, CostStep]:
        """The named steps costs.measure_cost times one input through."""
