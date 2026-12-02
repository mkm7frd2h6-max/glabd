"""The floats of main.tex, which the summary names and checks its rows against.

paper_floats reads every table and figure of main.tex in source order, the
order LaTeX numbers them in: its kind and number, its caption and, for a
table, the rows between the header's \\midrule and \\bottomrule.
compare_rows says whether the rows a table's file printed are main.tex's.
"""

from __future__ import annotations

from itertools import zip_longest
from pathlib import Path
from typing import Any
import re

from src.utils.run_helper import REPO_ROOT


def caption_of(body: str) -> str:
    """The text of a float's first \\caption{...}, braces matched."""
    start = body.find("\\caption{")

    if start < 0:

        return ""

    depth, end = 1, start + len("\\caption{")

    while depth:

        depth += {"{": 1, "}": -1}.get(body[end], 0)

        end += 1

    return body[start + len("\\caption{") : end - 1]


def paper_floats(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every labelled table and figure of main.tex, by its label.

    Returns:
        Per label: kind (Table or Figure), number, caption and, for a table,
        rows (each row with its runs of whitespace collapsed); empty when the
        checkout holds no main.tex.
    """
    path = (REPO_ROOT if root is None else Path(root)) / "main.tex"

    if not path.exists():

        return {}

    floats, numbers = {}, {"table": 0, "figure": 0}

    for found in re.finditer(r"\\begin\{(table|figure)\*?\}(.*?)\\end\{\1\*?\}", path.read_text(encoding="utf-8"), re.S):

        kind, body = found.groups()

        numbers[kind] += 1

        label = re.search(r"\\label\{([^}]*)\}", body)

        if label is None:

            continue

        rows = []

        if kind == "table":

            lines = body.splitlines()

            start = next(position for position, line in enumerate(lines) if "\\begin{tabular" in line)

            header = next(position for position in range(start, len(lines)) if lines[position].strip() == "\\midrule")

            end = next(position for position in range(header, len(lines)) if lines[position].strip() == "\\bottomrule")

            rows = [" ".join(line.split()) for line in lines[header + 1 : end] if line.strip()]

        floats[label.group(1)] = {"kind": kind.capitalize(), "number": numbers[kind], "caption": caption_of(body), "rows": rows}

    return floats


def compare_rows(printed: list[str], paper: list[str]) -> list[str]:
    """Whether the rows a table's file printed are the rows main.tex holds.

    Comment lines (starting with %) are not rows, and runs of whitespace do
    not count.

    Returns:
        The lines the summary prints: one when the rows are the same,
        otherwise every row that differs, as main.tex has it and as printed.
    """
    rows = [" ".join(line.split()) for line in printed if not line.startswith("%")]

    if rows == paper:

        return [f"% main.tex: the same {len(rows)} rows"]

    lines = [f"% main.tex: the rows differ ({len(paper)} in main.tex, {len(rows)} printed)"]

    for position, (held, made) in enumerate(zip_longest(paper, rows, fillvalue="(none)")):

        if held != made:

            lines += [f"%   row {position + 1} in main.tex: {held}", f"%   row {position + 1} printed:     {made}"]

    return lines
