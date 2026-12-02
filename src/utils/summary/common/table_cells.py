"""How the tables print their numbers, marks and rows.

Numbers are rounded half up, as by hand. In a comparison the best entry is
marked \\best and the second best \\second, main.tex's macros for bold and
underline. A row is a LaTeX row as main.tex holds it: cells joined by & and
closed by \\\\.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np


def half_up(value: float, places: int) -> str:
    """value rounded half up to places decimals, float noise cleared first.

    Half to even on the binary value would print 0.0625 as 0.062, and a value
    one ulp below a half would round down.
    """
    quantum = Decimal(1).scaleb(-places)

    return str(Decimal(repr(round(float(value), 10))).quantize(quantum, ROUND_HALF_UP))


def percent(value: float) -> str:
    """A share as a percentage with one decimal."""
    return half_up(100.0 * float(value), 1)


def signed(value: float) -> str:
    """A change with three decimals and an explicit sign; zero has none."""
    cell = half_up(abs(value), 3)

    if float(cell) == 0:

        return cell

    return ("$-$" if value < 0 else "$+$") + cell


def scientific(value: float) -> tuple[str, float]:
    """A positive count as a$\\cdot$10$^{k}$ with two significant digits.

    Returns:
        The printed count and the value it shows, by which it is ranked.
    """
    value = float(value)

    exponent = int(np.floor(np.log10(value)))

    mantissa = Decimal(repr(value / 10**exponent)).quantize(Decimal("0.1"), ROUND_HALF_UP)

    if mantissa >= 10:

        mantissa, exponent = Decimal("1.0"), exponent + 1

    return f"{mantissa}$\\cdot$10$^{{{exponent}}}$", float(mantissa) * 10.0**exponent


def count(value: float) -> str:
    """A whole count as the tables print it.

    Below 1000 as it is, a power of ten as 10$^{k}$, any other count as
    scientific prints it.
    """
    if value < 1000:

        return str(int(value))

    exponent = round(np.log10(value))

    if value == 10**exponent:

        return f"10$^{{{exponent}}}$"

    return scientific(value)[0]


def dash(value: float, show) -> str:
    """value printed by show, or -- when there is none (NaN)."""
    if np.isnan(value):

        return "--"

    return show(value)


def ranked(cells: list[str], keys: list[float], highest: bool, second: bool = True) -> list[str]:
    """One comparison's cells, the best key's in \\best, the next's in \\second.

    The best key is the lowest, or the highest with highest. Equal keys share
    a mark, and a comparison whose keys are all equal is left unmarked.
    second=False marks the best alone.
    """
    ranks = sorted(set(keys), reverse=highest)

    if len(ranks) == 1:

        return cells

    best, runner = ranks[0], ranks[1] if second else None

    return [f"\\best{{{cell}}}" if key == best else f"\\second{{{cell}}}" if key == runner else cell for cell, key in zip(cells, keys)]


def marked(values: list[float], places: int = 3, highest: bool = False, second: bool = True) -> list[str]:
    """Numbers rounded to places decimals and ranked as printed.

    Equal printed cells share a mark.
    """
    cells = [half_up(value, places) for value in values]

    return ranked(cells, [float(cell) for cell in cells], highest, second)


def marked_percent(values: list[float], highest: bool = False) -> list[str]:
    """Shares as percentages with one decimal, ranked as printed."""
    return marked([100.0 * float(value) for value in values], 1, highest)


def mark_columns(block: list[list[Any]], columns: dict[int, tuple[str, bool]]) -> None:
    """Print a block's ranked columns in place, with the two best marked.

    columns maps a column to how its values print, "percent" or "number"
    (three decimals), and to whether its highest value is best.
    """
    for column, (kind, highest) in columns.items():

        values = [cells[column] for cells in block]

        printed = marked_percent(values, highest) if kind == "percent" else marked(values, 3, highest)

        for cells, cell in zip(block, printed):

            cells[column] = cell


def row(*cells: object) -> str:
    """One LaTeX row: the cells joined by & and closed by \\\\."""
    return " & ".join(str(cell) for cell in cells) + " \\\\"


def dataset_rows(blocks: dict[str, list[list[str]]], label: str, panels: int = 1) -> list[str]:
    """The rows of a table with a block of rows per dataset, ruled apart.

    Each block gets a first cell naming its dataset: "rotated" sets the name
    upright beside the block (\\multirow and \\rotatebox, FRANKENSTEIN
    shortened to FRANKEN.), "multirow" sets it beside the block, and "first"
    writes it into the block's first row alone. With two panels the second
    half of the datasets stands beside the first half, an empty column
    between them.
    """
    short = {"FRANKENSTEIN": "FRANKEN."}

    named = {}

    for dataset, rows in blocks.items():

        if label == "rotated":

            name = f"\\multirow{{{len(rows)}}}{{*}}{{\\rotatebox[origin=c]{{90}}{{{short.get(dataset, dataset)}}}}}"

        elif label == "multirow":

            name = f"\\multirow{{{len(rows)}}}{{*}}{{{dataset}}}"

        else:

            name = dataset

        named[dataset] = [[name if position == 0 else "", *cells] for position, cells in enumerate(rows)]

    datasets = list(named)

    half = len(datasets) // panels

    lines = []

    for position, group in enumerate(zip(*(datasets[start : start + half] for start in range(0, len(datasets), half)))):

        if position > 0:

            lines.append("\\midrule")

        for cells in zip(*(named[dataset] for dataset in group)):

            joined = list(cells[0])

            for more in cells[1:]:

                joined += ["", *more]

            lines.append(row(*joined))

    return lines
