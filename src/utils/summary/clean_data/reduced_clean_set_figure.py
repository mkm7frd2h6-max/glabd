"""fig:ablation: the change from cutting one clean set of a detector.

Drawn to reference_ablation.pdf; tab:ablation gives the levels behind it.
"""

from __future__ import annotations

from scipy.stats import t as student
import matplotlib.pyplot as plt
import numpy as np

from src.utils.summary.clean_data.clean_data_draws import reduced_set_measurements
from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults
from src.utils.summary.common.figure_style import TEXT_MUTED, save


def interval(differences: list[float]) -> tuple[float, float, float]:
    """The mean of per-fold differences and the ends of its 95% t interval.

    NaN folds are left out; with fewer than two folds the ends are NaN.
    """
    values = np.asarray(differences, dtype=float)

    values = values[~np.isnan(values)]

    mean = float(values.mean())

    if values.size < 2:

        return mean, float("nan"), float("nan")

    half = student.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size)

    return mean, mean - half, mean + half


def draw(results: StoredResults) -> list[str]:
    """Draw fig:ablation: two panels, one line per dataset, GCN victims.

    (a) The statistical detector's FPR with a cut reference and (b) the
    neural detector's TPR with a cut fitting set, averaged over the five
    attacks, both from reduced_set_measurements. A point at 25, 50 or 75% is
    the mean over the folds of the difference to the full set, taken within
    each fold, with its 95% t interval over the folds.
    """
    shares = (0.25, 0.5, 0.75)

    looks = {"AIDS": ("#2a78d6", "o", "-"), "MUTAG": ("#eb6834", "s", "--"), "NCI1": ("#1f9e74", "^", "-."), "PROTEINS": ("#8a5cc7", "D", ":"), "ENZYMES": ("#eda100", "v", (0, (3, 1, 1, 1, 1, 1))), "FRANKENSTEIN": ("#e87ba4", "P", (0, (6, 1.5)))}

    measured = reduced_set_measurements(results)

    figure, axes = plt.subplots(1, 2, figsize=(3.5, 2.2))

    for dataset in GRAPH_DATASETS:

        color, marker, line = looks[dataset]

        for axis, key in ((axes[0], "reference_fpr"), (axes[1], "fit_tpr")):

            full = measured[(dataset, 1.0)][key]

            means, lows, highs = [], [], []

            for share in shares:

                part = measured[(dataset, share)][key]

                mean, low, high = interval([part[fold] - full[fold] for fold in sorted(full)])

                means.append(100 * mean)

                lows.append(100 * (mean - low))

                highs.append(100 * (high - mean))

            axis.errorbar([100 * share for share in shares] + [100], means + [0.0], yerr=[lows + [0.0], highs + [0.0]], color=color, marker=marker, linestyle=line, markersize=3, capsize=1.5, elinewidth=0.6, label=dataset)

    for axis in axes:

        axis.axhline(0.0, color=TEXT_MUTED, linewidth=0.6)

        axis.set_xticks([25, 50, 75, 100])

        axis.set_xlabel("Share of the clean data (%)")

    axes[0].set_title("(a) Statistical detector")

    axes[0].set_ylabel("Change in FPR (pp)")

    axes[1].set_title("(b) Neural detector")

    axes[1].set_ylabel("Change in TPR (pp)")

    handles, labels = axes[0].get_legend_handles_labels()

    figure.legend(handles, labels, loc="lower center", ncol=3, handlelength=2.4, borderaxespad=0.1, columnspacing=1.2)

    figure.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.16, 1, 1))

    return [save(figure, results.figures / "reference_ablation.pdf")]
