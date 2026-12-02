"""The two MUTAG test graphs that fig:example and fig:shifts show.

A figure of a graph needs its edges, which no defense call stores, so the two
GTA triggers of fold 0, without the penalty and with gamma 0.01, are loaded
and applied again on the CPU.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from torch_geometric.data import Data
import numpy as np
import torch

from src.utils.spectrum_helper import GRID, canonical_edges, edge_spectrum
from src.data.data_splits import graph_fold_indices, graph_labels
from src.utils.summary.common.stored_results import StoredResults
from src.utils.summary.common.figure_style import EXAMPLE_WEIGHT


def edge_set(graph: Data) -> set[tuple[int, int]]:
    """A graph's undirected edges, each once as (a, b) with a < b."""
    edges = canonical_edges(graph.edge_index.cpu(), int(graph.num_nodes))

    return {(int(a), int(b)) for a, b in edges.t().tolist() if a < b}


@cache
def chosen_examples(results: StoredResults) -> list[dict[str, Any]]:
    """The two test graphs, each replayed under both triggers.

    Both triggers are applied to every MUTAG test graph of fold 0 outside the
    target class; graphs too small for either trigger are skipped. The first
    graph has the median descriptor change under the standard trigger; the
    second has, among the graphs to which the penalised trigger still adds an
    edge, the median ratio of its added edges to those of the standard
    trigger. The median is the lower one, ties broken by source id.

    Returns:
        Per graph: its source id, node count and clean edges, and per trigger
        (standard, penalised) its edges, the edges it added, the nodes whose
        features it changed, and its descriptor change: the mean absolute
        change of the spectrum at the descriptor's grid positions (GRID
        without r = 0).
    """
    calls = {arm: results.call("MUTAG", "gta", 0, "statistical", weight=weight) for arm, weight in (("standard", 0.0), ("penalised", EXAMPLE_WEIGHT))}

    triggers = {arm: results.trigger(call) for arm, call in calls.items()}

    flags = calls["standard"].flags

    dataset = results.dataset("MUTAG")

    _, test = graph_fold_indices(graph_labels(dataset), flags["n_folds"], 0, flags["split_seed"])

    replayed = []

    for source in test:

        graph = dataset[int(source)]

        if int(graph.y) == flags["target_class"]:

            continue

        poisoned = {arm: trigger.apply(graph, torch.device("cpu")) for arm, trigger in triggers.items()}

        if any(item is None for item in poisoned.values()):

            continue

        nodes, clean = int(graph.num_nodes), edge_set(graph)

        spectrum = edge_spectrum(graph.edge_index, nodes, GRID)[1:]

        arms = {arm: {"edges": edge_set(item), "added": edge_set(item) - clean, "touched": torch.nonzero((item.x.cpu() != graph.x).any(dim=1)).flatten().tolist(), "change": float(np.abs(edge_spectrum(item.edge_index.cpu(), nodes, GRID)[1:] - spectrum).mean())} for arm, item in poisoned.items()}

        replayed.append({"source": int(source), "nodes": nodes, "clean_edges": clean, "arms": arms})

    by_change = sorted(replayed, key=lambda example: (example["arms"]["standard"]["change"], example["source"]))

    still_adding = [example for example in replayed if example["arms"]["penalised"]["added"]]

    by_ratio = sorted(still_adding, key=lambda example: (len(example["arms"]["penalised"]["added"]) / max(len(example["arms"]["standard"]["added"]), 1), example["source"]))

    return [by_change[(len(by_change) - 1) // 2], by_ratio[(len(by_ratio) - 1) // 2]]
