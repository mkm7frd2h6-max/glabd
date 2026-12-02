"""fig:tsne: AIDS test graphs in the latent space of three poisoned models.

Drawn to latent_tsne_AIDS_fold0.pdf.
"""

from __future__ import annotations

from threadpoolctl import threadpool_limits
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, StoredResults
from src.utils.summary.common.figure_style import SURFACE, TEXT_MUTED, save
from src.utils.summary.common.table_cells import half_up
from src.defenses import TRIGGERED


def neighbour_share(latent: np.ndarray, triggered: np.ndarray) -> tuple[float, float]:
    """How much the triggered graphs keep to themselves in the latent space.

    Args:
        latent: [N, H] the test graphs' latent representations.
        triggered: [N] which of them are triggered.

    Returns:
        The mean over the triggered graphs of the share of their ten nearest
        other graphs that are triggered, and that share under even mixing.
    """
    rows = np.flatnonzero(triggered)

    distance = np.linalg.norm(latent[rows][:, None, :] - latent[None, :, :], axis=2)

    distance[np.arange(rows.size), rows] = np.inf

    nearest = np.argsort(distance, axis=1)[:, : min(10, len(latent) - 1)]

    return float(triggered[nearest].mean()), (rows.size - 1) / (len(latent) - 1)


def draw(results: StoredResults) -> list[str]:
    """Draw fig:tsne: one panel per attack (SBA, Motif, GTA).

    Each panel is the 2-D t-SNE projection (seed 0) of the latent
    representations that the hybrid call of AIDS fold 0 stored (latent.npy,
    the poisoned GCN's readout): clean graphs by class, triggered graphs by
    whether the poisoned model sends them to the target class. The printed
    lines give the caption's numbers: the ASR, and the share of a triggered
    graph's ten nearest neighbours in the full latent space that are
    triggered, with that share under even mixing (neighbour_share). t-SNE
    runs on one thread: its gradient sums in parallel, so the projection
    would change with the number of threads.
    """
    colors = {"other": TEXT_MUTED, "target": "#2a78d6", "triggered": "#eb6834"}

    names = dict(GRAPH_ATTACKS)

    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.15))

    lines = []

    for letter, axis, attack in zip("abc", axes, ("sba", "motif", "gta")):

        call = results.call("AIDS", attack, 0, "hybrid")

        latent = call.array("latent")

        decisions = call.decisions()["fused"]

        triggered = decisions.population == TRIGGERED

        target = int(call.flags["target_class"])

        with threadpool_limits(limits=1):

            points = TSNE(n_components=2, perplexity=min(30.0, (len(latent) - 1) / 3.0), init="pca", learning_rate="auto", random_state=0).fit_transform(latent)

        clean, trig = points[~triggered], points[triggered]

        label = decisions.label[~triggered]

        hit = decisions.victim_prediction[triggered] == target

        ring = dict(edgecolors=SURFACE, linewidths=0.25)

        axis.scatter(*clean[label != target].T, s=7, c=colors["other"], marker="o", **ring)

        axis.scatter(*clean[label == target].T, s=7, c=colors["target"], marker="o", **ring)

        axis.scatter(*trig[~hit].T, s=9, facecolors="none", edgecolors=colors["triggered"], marker="^", linewidths=0.6)

        axis.scatter(*trig[hit].T, s=9, c=colors["triggered"], marker="^", **ring)

        axis.set_xticks([])

        axis.set_yticks([])

        axis.set_title(f"({letter}) {names[attack]}", loc="left", pad=3)

        share, chance = neighbour_share(latent, triggered)

        lines.append(f"% ({letter}) {names[attack]}: ASR {half_up(100 * hit.mean(), 0)}%, triggered neighbours {half_up(100 * share, 0)}%, even mixing {half_up(100 * chance, 0)}%")

    handles = [Line2D([], [], linestyle="", marker="o", markersize=3.6, color=colors["other"], label="Clean, other class"), Line2D([], [], linestyle="", marker="o", markersize=3.6, color=colors["target"], label="Clean, target class"), Line2D([], [], linestyle="", marker="^", markersize=4, color=colors["triggered"], label="Triggered, sent to the target class"), Line2D([], [], linestyle="", marker="^", markersize=4, markerfacecolor="none", markeredgecolor=colors["triggered"], label="Triggered, not sent to the target class")]

    figure.legend(handles=handles, loc="upper center", ncol=4, handletextpad=0.3, columnspacing=1.4)

    figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / figure.get_figheight()), w_pad=0.6, h_pad=0.5)

    return [save(figure, results.figures / "latent_tsne_AIDS_fold0.pdf"), *lines]
