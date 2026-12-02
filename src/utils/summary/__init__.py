"""The paper's tables and figures, one file each, from the stored results.

python -m src.utils.summary graph goes through the floats of main.tex in the
paper's order. For each it prints the float's number, label and caption, the
file that produces it, and what that file printed: a table's rows, exactly
as main.tex should hold them, or the figure's PDF and the numbers its caption
gives. A table's rows are then compared with main.tex. The protocol checks
come last. A full run also writes everything it printed to
results/paper_figures/graph_summary.txt, beside the figures.

How a float is produced:
1. common/stored_results.py finds every stored defense call by its flags.
2. The float's file, listed in SUMMARY_SECTIONS, selects the calls it needs
   (dataset, attack, fold, defense and flags), reads one metric of one entry
   from each and averages it over the five folds; common/table_cells.py
   prints the cells and marks the best ones.
3. checks/main_tex.py reads the float's rows in main.tex and compares them
   with the printed ones.

The folders follow the paper: setup (Section 6), detection (7.1 and 7.2),
clean_data (7.3), generalization (7.4), baselines (7.5) and adaptive_attack
(7.6); a topic's appendix tables sit with it. inputs/clean_model_replay.py
writes, on a GPU, the clean model's classes that two tables read.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from src.utils.summary.adaptive_attack import eigenvalue_shifts_figure, example_graphs_figure, penalized_gta_detectors_table, penalized_gta_edits_figure, penalized_gta_table, penalized_gta_topology_table
from src.utils.summary.detection import detectors_and_baselines_table, spectral_feature_multidomain_table, statistical_score_histogram_figure, trigger_edits_and_clean_model_table
from src.utils.summary.baselines import baselines_with_clean_model_table, cost_and_gain_table, defenses_with_detector_table, latent_space_figure, model_access_and_cost_table
from src.utils.summary.generalization import benchmark_pairs_table, single_attack_fit_table, unseen_attack_table, unseen_benchmark_table
from src.utils.summary.clean_data import clean_data_share_table, reduced_clean_set_figure, reduced_clean_set_table
from src.utils.summary.common.stored_results import MissingResult, StoredResults
from src.utils.summary.checks.main_tex import compare_rows, paper_floats
from src.utils.summary.checks.protocol_audit import audit_lines
from src.utils.summary.setup import benchmark_statistics_table
from src.utils.summary.common.figure_style import STYLE

SUMMARY_SECTIONS: tuple[tuple[str, Callable[..., list[str]] | None, dict[str, Any]], ...] = (
    ("tab:attacks", None, {}),
    ("tab:metrics", None, {}),
    ("fig:architecture", None, {}),
    ("tab:dataset_stats_graph", benchmark_statistics_table.table_rows, {}),
    ("tab:results", detectors_and_baselines_table.table_rows, {"model": "GCN"}),
    ("tab:hybrid", spectral_feature_multidomain_table.table_rows, {}),
    ("fig:ablation", reduced_clean_set_figure.draw, {}),
    ("tab:transfer", unseen_attack_table.table_rows, {}),
    ("tab:domain_transfer", unseen_benchmark_table.table_rows, {}),
    ("tab:domain_pairs", benchmark_pairs_table.table_rows, {}),
    ("tab:fusion", penalized_gta_detectors_table.table_rows, {"model": "GCN", "poisoned_model": True}),
    ("tab:settings", None, {}),
    ("tab:baselines", None, {}),
    ("fig:hist", statistical_score_histogram_figure.draw, {}),
    ("tab:trigger_effects", trigger_edits_and_clean_model_table.table_rows, {}),
    ("tab:ablation", reduced_clean_set_table.table_rows, {}),
    ("tab:pool", clean_data_share_table.table_rows, {}),
    ("tab:transfer_matrix", single_attack_fit_table.table_rows, {}),
    ("tab:combined_detail", defenses_with_detector_table.table_rows, {}),
    ("fig:tsne", latent_space_figure.draw, {}),
    ("tab:clean_controls", baselines_with_clean_model_table.table_rows, {}),
    ("tab:costgain", cost_and_gain_table.table_rows, {}),
    ("tab:costs", model_access_and_cost_table.table_rows, {}),
    ("fig:edits", penalized_gta_edits_figure.draw, {}),
    ("tab:gta", penalized_gta_table.table_rows, {}),
    ("tab:gta_topology", penalized_gta_topology_table.table_rows, {}),
    ("fig:example", example_graphs_figure.draw, {}),
    ("fig:shifts", eigenvalue_shifts_figure.draw, {}),
    ("tab:gat", detectors_and_baselines_table.table_rows, {"model": "GAT"}),
    ("tab:gat_penalty", penalized_gta_detectors_table.table_rows, {"model": "GAT", "poisoned_model": False}),
)
"""Every float of main.tex in the paper's order: its label, the function that
produces it (None for a float written by hand, with no stored result behind
it) and the options that function takes."""


def header(label: str, producer: Callable[..., list[str]] | None, options: dict[str, Any], paper: dict[str, dict[str, Any]]) -> list[str]:
    """The lines that open a float: its number, label, caption and file."""
    if label in paper:

        found = paper[label]

        title = f"{found['kind']} {found['number']} ({label}): {found['caption'].split('. ')[0]}"

    else:

        title = f"{label} (not in main.tex)"

    if producer is None:

        made = "written by hand in main.tex; no stored result behind it"

    else:

        where = producer.__module__.removeprefix("src.utils.summary.").replace(".", "/")

        made = f"{where}.py, {producer.__name__}({', '.join(f'{key}={value}' for key, value in options.items())})"

    return [f"% ===== {title} =====", f"% {made}"]


def write_summary(labels: list[str] | None = None, root: Path | None = None, figures: Path | None = None) -> list[str]:
    """Produce the paper's floats, or those labels names, and print them.

    Args:
        labels: main.tex labels of the floats to produce, and audit for the
            protocol checks; every float and the checks when None.
        root: The checkout whose results are read; this one when None.
        figures: Where the figures and graph_summary.txt go;
            results/paper_figures when None.

    Returns:
        The printed lines. A run of every float also writes them to
        graph_summary.txt beside the figures.
    """
    results = StoredResults.read(root, figures)

    paper = paper_floats(root)

    results.figures.mkdir(parents=True, exist_ok=True)

    lines = [f"% {results.unreadable} metrics.json could not be read, as a call still being written leaves them, and were left out"] if results.unreadable else []

    with plt.rc_context(STYLE):

        for label, producer, options in SUMMARY_SECTIONS:

            if labels is not None and label not in labels:

                continue

            lines += header(label, producer, options, paper)

            if producer is None:

                continue

            try:

                printed = producer(results, **options)

            except MissingResult as missing:

                lines.append(f"% missing: {missing}")

                continue

            lines += printed

            if label.startswith("tab:") and label in paper:

                lines += compare_rows(printed, paper[label]["rows"])

    if labels is None:

        listed = {label for label, _, _ in SUMMARY_SECTIONS}

        for label in paper:

            if label not in listed:

                lines += [*header(label, None, {}, paper)[:1], "% no file produces this float: add it to SUMMARY_SECTIONS"]

    if labels is None or "audit" in labels:

        lines += ["% ===== Protocol checks =====", *audit_lines(results)]

    text = "\n".join(lines) + "\n"

    print(text, end="")

    if labels is None:

        (results.figures / "graph_summary.txt").write_text(text, encoding="utf-8")

    return lines
