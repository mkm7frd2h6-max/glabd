"""Attacks on graph classification: SBA, Motif-Backdoor, GTA, TRAP and DPSBA."""

from __future__ import annotations

from torch_geometric.data import Data
from src.attacks import BaseTrigger
from abc import abstractmethod


class GraphTrigger(BaseTrigger):
    """A graph-classification trigger: apply poisons one graph at a time.

    A graph the trigger declines stays clean, in training and at test time.
    """

    @abstractmethod
    def apply(self, graph: Data, device) -> Data | None:
        """A poisoned copy of one graph on device, or None to decline it.

        graph must stay unchanged, since the callers keep it as the clean
        version.
        """
