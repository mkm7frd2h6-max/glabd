"""fig:example: two MUTAG test graphs under GTA, without and with the penalty.

Drawn to example_graph.pdf.
"""

from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import networkx as nx

from src.utils.summary.common.figure_style import ARM_COLORS, CLEAN_COLOR, SURFACE, TEXT_MUTED, save
from src.utils.summary.adaptive_attack.example_graphs import chosen_examples
from src.utils.summary.common.stored_results import StoredResults


def draw_graph(axis: Axes, example: dict[str, Any], arm: str | None, title: str) -> None:
    """Draw an example graph on an axis.

    Thick colored edges are those the trigger of arm added, colored nodes
    those whose features it changed; arm None draws the clean graph.
    """
    graph = nx.Graph()

    graph.add_nodes_from(range(example["nodes"]))

    graph.add_edges_from(example["clean_edges"])

    positions = nx.kamada_kawai_layout(graph)

    added = sorted(example["arms"][arm]["added"]) if arm else []

    touched = example["arms"][arm]["touched"] if arm else []

    color = ARM_COLORS[arm] if arm else CLEAN_COLOR

    nx.draw_networkx_edges(graph, positions, ax=axis, edgelist=sorted(example["clean_edges"]), edge_color=TEXT_MUTED, width=0.9)

    if added:

        nx.draw_networkx_edges(graph, positions, ax=axis, edgelist=added, edge_color=color, width=2.0)

    nx.draw_networkx_nodes(graph, positions, ax=axis, nodelist=[node for node in graph.nodes if node not in touched], node_color=CLEAN_COLOR, node_size=26, linewidths=1.0, edgecolors=SURFACE)

    if touched:

        nx.draw_networkx_nodes(graph, positions, ax=axis, nodelist=touched, node_color=color, node_size=44, linewidths=1.0, edgecolors=SURFACE)

    axis.set_title(title, loc="left")

    axis.set_axis_off()

    axis.margins(0.08)


def draw(results: StoredResults) -> list[str]:
    """Draw fig:example: one row per graph of chosen_examples.

    Each row shows the graph clean, triggered by GTA and triggered by GTA
    with the penalty; colored nodes carry perturbed features and thick edges
    are added by the trigger, the layout being that of the clean graph. The
    printed lines give the edges each trigger adds, which the text counts.
    """
    chosen = chosen_examples(results)

    figure, axes = plt.subplots(2, 3, figsize=(3.5, 2.55))

    lines = []

    for position, (example, letters) in enumerate(zip(chosen, ("abc", "def"))):

        draw_graph(axes[position, 0], example, None, f"({letters[0]}) Clean")

        draw_graph(axes[position, 1], example, "standard", f"({letters[1]}) GTA")

        draw_graph(axes[position, 2], example, "penalised", f"({letters[2]}) Penalized GTA")

        lines.append(f"% row {position + 1} (MUTAG graph {example['source']}): GTA adds {len(example['arms']['standard']['added'])} edges, penalized GTA {len(example['arms']['penalised']['added'])}")

    figure.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01, wspace=0.04, hspace=0.18)

    return [save(figure, results.figures / "example_graph.pdf"), *lines]
