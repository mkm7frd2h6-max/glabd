"""Backdoor attacks, one package per attack under graph/ and node/.

Each package's train.py exposes train_trigger_model(surrogate_model,
train_loader, val_loader, config, params, ctx), which the root
train.train_trigger_model calls by --attack. It fills ctx.trigger_model and
ctx.poison_idx (graph) or ctx.idx_attach and ctx.idx_eval (node). No attack
package imports another; shared helpers live in src.utils.
"""

from abc import ABC

import torch.nn as nn


class BaseTrigger(ABC, nn.Module):
    """Base class of every trigger, through GraphTrigger or NodeTrigger.

    A trigger is an nn.Module saved whole, pickled, so
    run_helper.load_trigger_file returns it ready to use.
    """
