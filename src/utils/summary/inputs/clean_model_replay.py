"""The clean model of a fold on the triggered test graphs of its GCN cells.

write_responses replays the stored trigger of every GCN cell (the five
attacks, and GTA at each penalty weight) on its fold's test graphs, as the
cell's defense calls do, and reads the triggered graphs and their clean
versions through the clean model of the same dataset and fold and through the
cell's poisoned model. The poisoned model's classes must equal those the
cell's neural detector call stored, so the replayed graphs are the ones the
paper's other numbers read. Each fold's rows go to
results/clean_model_response/<run name>/fold<k>/predictions.csv, which
common/trigger_edits.py reads for tab:trigger_effects and tab:gta_topology.
Run from the repository root, one process per GPU, for example:
OMP_NUM_THREADS=1 python -c "from src.utils.summary.inputs.clean_model_replay
import write_responses; write_responses('cuda:0', ['AIDS', 'MUTAG', 'NCI1'])".
"""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import contextlib
import csv
import io

import numpy as np
import torch

from src.utils.summary.common.stored_results import GRAPH_ATTACKS, PENALTY_WEIGHTS, DefenseCall, StoredResults, response_path
from src.utils.run_helper import enable_deterministic_algorithms, results_root, set_seed
from src.params.data_loader_params import get_dataloader_params
from src.utils.graph_poison_helper import graph_test_inputs
from test import load_test_context, predict_one_graph
from src.data.data_factory import data_provider
from src.defenses import CLEAN, TRIGGERED
from src.models import load_victim


def replay(call: DefenseCall, device: torch.device) -> list[dict[str, int]]:
    """Both models of a fold on its triggered graphs and their clean versions.

    Args:
        call: The cell's neural detector call, whose flags name the run and
            whose decisions hold the poisoned model's stored classes.
        device: Device the trigger and the models run on; the run's own kind
            of device reproduces its triggers.

    Returns:
        Per triggered test graph: source_id, label, and the class of the
        clean and of the poisoned model on its clean and triggered version.

    Raises:
        RuntimeError: If the poisoned model's classes differ from the stored
            ones, so the replay is not the graphs the call read.
    """
    args = SimpleNamespace(**call.flags)

    clean_args = SimpleNamespace(**{**call.flags, "attack": "none"})

    set_seed(args.seed)

    with contextlib.redirect_stdout(io.StringIO()):

        test_data, test_loader = data_provider(get_dataloader_params(args), flag="test")

        ctx, victim_path = load_test_context(args, test_loader, device)

        _, clean_path = load_test_context(clean_args, test_loader, device)

        victim = load_victim(args, test_data.num_node_features, test_data.num_classes, victim_path, device)

        clean = load_victim(clean_args, test_data.num_node_features, test_data.num_classes, clean_path, device)

        inputs = graph_test_inputs(victim, test_data, ctx, args.target_class, device)

    stored = call.decisions()["mlp"]

    for population, predicted in ((CLEAN, inputs.clean_prediction), (TRIGGERED, inputs.triggered_prediction)):

        chosen = stored.population == population

        ids = inputs.source_id if population == CLEAN else np.array([int(g.source_id) for g in inputs.triggered if g is not None])

        if not (np.array_equal(stored.source_id[chosen], ids) and np.array_equal(stored.victim_prediction[chosen], predicted)):

            raise RuntimeError(f"{call.record['run_id']}: the replayed {population} graphs are not those the neural call read")

    rows = []

    triggered_row = 0

    for graph, poisoned, poisoned_clean in zip(inputs.clean, inputs.triggered, inputs.clean_prediction):

        if poisoned is None:

            continue

        rows.append({"source_id": int(graph.source_id), "label": int(graph.y), "clean_model_clean": predict_one_graph(clean, graph, device), "clean_model_triggered": predict_one_graph(clean, poisoned, device), "poisoned_model_clean": int(poisoned_clean), "poisoned_model_triggered": int(inputs.triggered_prediction[triggered_row])})

        triggered_row += 1

    return rows


def write_responses(device: str, datasets: list[str], root: Path | None = None) -> None:
    """Replay every GCN cell of the datasets on every fold and write its rows.

    The defense calls ran with --deterministic, so the replay makes torch
    deterministic too, before any CUDA work.
    """
    enable_deterministic_algorithms()

    results = StoredResults.read(root)

    cells = [(attack, 0.0) for attack, _ in GRAPH_ATTACKS] + [("gta", weight) for weight, _ in PENALTY_WEIGHTS if weight > 0]

    for dataset in datasets:

        for attack, weight in cells:

            for call in results.folds(dataset, attack, "neural", weight=weight):

                rows = replay(call, torch.device(device))

                path = response_path(call.record["run_id"], root)

                path.parent.mkdir(parents=True, exist_ok=True)

                with path.open("w", newline="", encoding="utf-8") as handle:

                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))

                    writer.writeheader()

                    writer.writerows(rows)

                print(f"{path.relative_to(results_root(root))}: {len(rows)} triggered graphs", flush=True)
