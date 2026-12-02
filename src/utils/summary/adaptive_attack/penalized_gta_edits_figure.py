"""fig:edits: GTA's edits and their detection as the penalty weight grows.

Drawn to penalty_edits.pdf; tab:gta gives the numbers behind it.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.utils.summary.common.stored_results import GRAPH_DATASETS, PENALTY_WEIGHTS, StoredResults
from src.utils.summary.common.figure_style import TEXT_PRIMARY, TEXT_SECONDARY, save
from src.utils.summary.common.trigger_edits import edit_rows, fold_means


def draw(results: StoredResults) -> list[str]:
    """Draw fig:edits: one panel per dataset, the penalty weight on the x axis.

    From edit_rows, GCN victims, five-fold means: stacked bars split the
    triggered GTA test graphs into those that gain at least one edge, those
    whose generated edges all exist already (no new edge, but a generated
    pair passed the threshold), and those in which no generated node pair
    passes the topology threshold (proposed_edges is 0); lines give the ASR
    (victim_to_target) and the neural detector's TPR (mlp_flagged).
    """
    figure, axes = plt.subplots(1, len(GRAPH_DATASETS), figsize=(7.16, 1.85), sharey=True)

    xs = np.arange(len(PENALTY_WEIGHTS))

    for axis, dataset in zip(axes, GRAPH_DATASETS):

        weights = [edit_rows(results, dataset, "gta", weight) for weight, _ in PENALTY_WEIGHTS]

        no_edge = [np.mean(fold_means(rows, lambda edit: float(edit["edges_added"] == 0))) for rows in weights]

        nothing = [np.mean(fold_means(rows, lambda edit: float(edit["proposed_edges"] == 0))) for rows in weights]

        existing = [a - b for a, b in zip(no_edge, nothing)]

        edge = [1 - a for a in no_edge]

        axis.bar(xs, [100 * v for v in edge], color="#2a78d6", width=0.7, label="New edge")

        axis.bar(xs, [100 * v for v in existing], bottom=[100 * v for v in edge], color="#9ec5f0", width=0.7, label="Generated edges already present")

        axis.bar(xs, [100 * v for v in nothing], bottom=[100 * (a + b) for a, b in zip(edge, existing)], color="#e1e0d9", width=0.7, hatch="////", edgecolor="#c3c2b7", linewidth=0, label="No generated pair above threshold")

        axis.plot(xs, [100 * np.mean(fold_means(rows, lambda edit: edit["mlp_flagged"])) for rows in weights], color="#eb6834", marker="o", markersize=3, label="Neural detector TPR")

        axis.plot(xs, [100 * np.mean(fold_means(rows, lambda edit: edit["victim_to_target"])) for rows in weights], color=TEXT_PRIMARY, marker="s", markersize=2.6, linestyle="--", label="ASR")

        axis.set_xticks(xs)

        axis.set_xticklabels(["0", *(label for _, label in PENALTY_WEIGHTS[1:])], fontsize=5.5)

        axis.set_title(dataset)

        axis.set_ylim(0, 105)

    axes[0].set_ylabel("Triggered test graphs (%)")

    handles, labels = axes[0].get_legend_handles_labels()

    figure.legend(handles, labels, loc="lower center", ncol=5, handlelength=1.8, borderaxespad=0.1, columnspacing=1.0)

    figure.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0.17, 1, 1))

    figure.supxlabel(r"Penalty weight $\gamma$", y=0.1, fontsize=7, color=TEXT_SECONDARY)

    return [save(figure, results.figures / "penalty_edits.pdf")]
