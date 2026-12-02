"""The paper's tables and figures from the stored results.

Run from the repository root: python -m src.utils.summary graph produces
every float of main.tex and the protocol checks; python -m src.utils.summary
graph tab:gta fig:edits produces only those floats, and audit only the
checks.
"""

import argparse

from src.utils.summary import SUMMARY_SECTIONS, write_summary


def main() -> None:
    """Read the task and the labels, and produce what they name."""
    known = [label for label, producer, _ in SUMMARY_SECTIONS if producer is not None] + ["audit"]

    parser = argparse.ArgumentParser(prog="python -m src.utils.summary", description="Produce the paper's tables and figures from the stored results.")

    parser.add_argument("task", choices=("graph",), help="the paper's task, graph classification")

    parser.add_argument("labels", nargs="*", metavar="label", help="main.tex labels of the floats to produce, or audit for the protocol checks; every float and the checks when none is given")

    arguments = parser.parse_args()

    unknown = [label for label in arguments.labels if label not in known]

    if unknown:

        parser.error(f"unknown labels {unknown}; known: {', '.join(known)}")

    write_summary(arguments.labels or None)


if __name__ == "__main__":
    main()
