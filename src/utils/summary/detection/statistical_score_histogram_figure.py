"""fig:hist: the statistical detector's score, clean against GTA-triggered.

Drawn to max_deviation_hist.pdf.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from scipy.stats import norm
import numpy as np

from src.utils.summary.common.figure_style import ARM_COLORS, CLEAN_COLOR, EXAMPLE_WEIGHT, TEXT_PRIMARY, TEXT_SECONDARY, save
from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults
from src.utils.summary.common.table_cells import half_up, percent
from src.defenses import CLEAN, TRIGGERED


def scores(results: StoredResults, dataset: str) -> tuple[dict[str, np.ndarray], float]:
    """The statistical detector's score of each clean and GTA-triggered graph.

    The score is a graph's largest standardized deviation max_j |z_j| from
    the reference, read from the statistical calls' decisions of the five
    folds; a graph is flagged when it exceeds the Holm threshold
    norm.isf(alpha / (2 K)) over the K scored coordinates.

    Returns:
        The scores of the clean test graphs and of the graphs triggered by
        GTA without (standard) and with (penalised) the penalty, pooled over
        the folds, and the threshold.

    Raises:
        ValueError: If the scores do not give the TPR and FPR the calls
            recorded.
    """
    found, gaps = {"clean": [], "standard": [], "penalised": []}, []

    for arm, weight in (("standard", 0.0), ("penalised", EXAMPLE_WEIGHT)):

        for call in results.folds(dataset, "gta", "statistical", weight=weight):

            limit = float(norm.isf(call.flags["gaussian_alpha"] / (2 * call.detail("n_reference_columns"))))

            statistical = call.decisions()["statistical"]

            triggered = statistical.score[statistical.population == TRIGGERED]

            found[arm].append(triggered)

            gaps.append(abs((triggered > limit).mean() - call.metric("statistical", "detection_rate")))

            if arm == "standard":

                clean = statistical.score[statistical.population == CLEAN]

                found["clean"].append(clean)

                gaps.append(abs((clean > limit).mean() - call.metric("statistical", "clean_rejection")))

    if max(gaps) >= 1e-6:

        raise ValueError(f"{dataset}: the scores do not give the recorded rates ({max(gaps)})")

    return {name: np.concatenate(blocks) for name, blocks in found.items()}, limit


def draw(results: StoredResults) -> list[str]:
    """Draw fig:hist: one panel per dataset, GCN victims.

    Each panel shows the share of the clean test graphs and of the graphs
    triggered by GTA without and with the penalty (gamma 0.01) in each of 30
    logarithmic bins of the score, pooled over the five folds (scores), and
    the Holm threshold as a vertical line. The printed lines give each
    dataset's threshold and the share of each group above it.

    Raises:
        ValueError: If a score lies outside the bins.
    """
    bins = np.logspace(np.log10(0.3), np.log10(200.0), 30)

    names = {"clean": "Clean", "standard": "GTA", "penalised": "Penalized GTA"}

    colors = {"clean": CLEAN_COLOR, **ARM_COLORS}

    read = {dataset: scores(results, dataset) for dataset in GRAPH_DATASETS}

    for dataset, (found, _) in read.items():

        if min(values.min() for values in found.values()) < bins[0] or max(values.max() for values in found.values()) > bins[-1]:

            raise ValueError(f"{dataset}: a score lies outside the histogram's bins")

    figure, axes = plt.subplots(len(GRAPH_DATASETS) // 2, 2, figsize=(3.5, 4.2), sharex=True, sharey=True)

    lines = []

    for axis, dataset in zip(axes.flat, GRAPH_DATASETS):

        found, limit = read[dataset]

        for name in ("clean", "standard", "penalised"):

            share = np.histogram(found[name], bins=bins)[0] / found[name].size

            if name == "clean":

                axis.stairs(share, bins, color=colors[name], fill=True, alpha=0.18, linewidth=0)

            axis.stairs(share, bins, color=colors[name], linewidth=1.3 if name != "penalised" else 1.0, label=names[name])

        axis.axvline(limit, color=TEXT_PRIMARY, linewidth=0.7)

        axis.set_xscale("log")

        axis.set_title(dataset, loc="left")

        axis.set_xticks([1, 10, 100])

        axis.set_xticklabels(["1", "10", "100"])

        above = ", ".join(f"{names[name]} {percent((found[name] > limit).mean())}% of {found[name].size}" for name in names)

        lines.append(f"% {dataset}: Holm threshold {half_up(limit, 2)}; above it: {above}")

    figure.supxlabel(r"Largest deviation $\max_j |z_j|$", y=0.0, fontsize=7, color=TEXT_SECONDARY)

    figure.supylabel("Share of graphs", x=0.01, fontsize=7, color=TEXT_SECONDARY)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    figure.legend(handles, labels, loc="upper center", ncol=3, handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.52, 1.0))

    figure.subplots_adjust(left=0.11, right=0.985, top=0.9, bottom=0.09, hspace=0.32, wspace=0.1)

    return [save(figure, results.figures / "max_deviation_hist.pdf"), *lines]
