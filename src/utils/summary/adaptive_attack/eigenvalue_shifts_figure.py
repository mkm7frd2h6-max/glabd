"""fig:shifts: how GTA moves each eigenvalue of the two graphs of fig:example.

Drawn to eigenvalue_shifts.pdf.
"""

from __future__ import annotations

from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.utils.summary.common.figure_style import ARM_COLORS, CLEAN_COLOR, SURFACE, save
from src.utils.summary.adaptive_attack.example_graphs import chosen_examples
from src.utils.summary.common.stored_results import StoredResults
from src.utils.spectrum_helper import normalized_laplacian
from src.utils.summary.common.table_cells import half_up


def eigenvalues(edges: set[tuple[int, int]], nodes: int) -> np.ndarray:
    """The normalized-Laplacian eigenvalues of the graph an edge set gives."""
    adjacency = torch.zeros(nodes, nodes, dtype=torch.float64)

    for a, b in edges:

        adjacency[a, b] = adjacency[b, a] = 1.0

    return torch.linalg.eigvalsh(normalized_laplacian(adjacency)).clamp(0.0, 2.0).numpy()


def draw(results: StoredResults) -> list[str]:
    """Draw fig:shifts: one panel per graph of chosen_examples.

    A trigger keeps the node count, so each eigenvalue is compared with the
    clean one of the same rank: the panel plots the shift of each eigenvalue
    under GTA without and with the penalty against its normalized rank. The
    printed lines give the caption's mean absolute change of the descriptor
    coordinates under each trigger.
    """
    looks = (("standard", "GTA", "s", 2.6, 0.5, 4, 1.2), ("penalised", "Penalized GTA", "^", 2.6, 0.4, 5, 0.9))

    chosen = chosen_examples(results)

    shifts = [{arm: eigenvalues(example["arms"][arm]["edges"], example["nodes"]) - eigenvalues(example["clean_edges"], example["nodes"]) for arm in ("standard", "penalised")} for example in chosen]

    bound = 1.15 * max(float(np.abs(values).max()) for shift in shifts for values in shift.values())

    figure, axes = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True)

    lines = []

    for axis, example, shift, title in zip(axes, chosen, shifts, ("(a)", "(b)")):

        rank = np.arange(example["nodes"]) / (example["nodes"] - 1)

        axis.axhline(0.0, color=CLEAN_COLOR, linewidth=1.0, label="Clean", zorder=3)

        for arm, label, marker, size, edge_width, order, width in looks:

            axis.plot(rank, shift[arm], color=ARM_COLORS[arm], marker=marker, markersize=size, markeredgecolor=SURFACE, markeredgewidth=edge_width, label=label, zorder=order, linewidth=width)

        axis.set_xlabel("Normalized rank $r$")

        axis.set_xlim(-0.02, 1.02)

        axis.set_xticks([0, 0.5, 1.0])

        axis.set_ylim(-bound, bound)

        axis.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))

        axis.set_title(title, loc="left")

        lines.append(f"% {title} mean absolute change of the descriptor coordinates: GTA {half_up(example['arms']['standard']['change'], 3)}, penalized GTA {half_up(example['arms']['penalised']['change'], 3)}")

    axes[0].set_ylabel(r"Eigenvalue shift $\Delta\lambda$")

    handles, labels = axes[0].get_legend_handles_labels()

    figure.legend(handles, labels, loc="lower center", ncol=3, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)

    figure.subplots_adjust(left=0.14, right=0.985, top=0.9, bottom=0.31, wspace=0.12)

    return [save(figure, results.figures / "eigenvalue_shifts.pdf"), *lines]
