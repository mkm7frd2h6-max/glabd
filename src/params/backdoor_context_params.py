"""What a backdoor run's stages hand each other: the trigger and its inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.params.results_params import PoisonSelection


@dataclass
class BackdoorContext:
    """Mutable state of a backdoor run, filled by the trigger stage.

    Poisoning and evaluation read it, and test.load_test_context rebuilds it
    from a stored run; a field the task does not use stays None.

    Attributes:
        trigger_model: The trained trigger, a BaseTrigger of src.attacks.
        poison_idx: Graph task: positions in the training split of the graphs
            selected for poisoning.
        idx_attach: Node task: the training nodes the trigger is attached to.
        idx_eval: Node task: the non-target test nodes ASR is measured on.
        poison_selection: Graph task: what the poison budget asked for and
            delivered; building the poisoned training set adds applied.
    """

    trigger_model: object | None = None
    poison_idx: np.ndarray | None = None
    idx_attach: torch.Tensor | None = None
    idx_eval: torch.Tensor | None = None
    poison_selection: PoisonSelection | None = None
