"""The one look of the paper's figures.

A figure carries no title or note that its caption gives; it has panels,
axes and a legend only. write_summary draws every figure under STYLE.
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure
import matplotlib.pyplot as plt

SURFACE = "#ffffff"

TEXT_PRIMARY = "#0b0b0b"

TEXT_SECONDARY = "#52514e"

TEXT_MUTED = "#898781"

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "text.color": TEXT_PRIMARY,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "xtick.labelcolor": TEXT_SECONDARY,
    "ytick.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": "#c3c2b7",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "lines.linewidth": 1.2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "pdf.fonttype": 42,
}
"""The matplotlib settings every figure is drawn with."""

CLEAN_COLOR = TEXT_SECONDARY
"""The color of clean graphs."""

ARM_COLORS = {"standard": "#2a78d6", "penalised": "#eb6834"}
"""The colors of GTA without (standard) and with (penalised) the penalty."""

EXAMPLE_WEIGHT = 0.01
"""Penalised GTA's penalty weight in fig:hist, fig:example and fig:shifts."""


def save(figure: Figure, path: Path) -> str:
    """Write a figure to path and close it.

    Returns:
        The line the summary prints for it.
    """
    figure.savefig(path)

    plt.close(figure)

    return f"% wrote {path}"
