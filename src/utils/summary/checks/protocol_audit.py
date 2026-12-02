"""The protocol behind every stored result, checked call by call and run by run.

Every defense call read exactly its fold's test graphs; the replay of every
attack but SBA reproduced the run's ASR; XGBD calibrated on graphs of the
fold's training pool. Every training run used the paper's split (five folds,
split seed 12345) and seed 0, and no test graph for training or selection.
"""

from __future__ import annotations

import json

import numpy as np

from src.utils.run_helper import BACKDOOR_RUNS_DIRNAMES, CLEAN_RUNS_DIRNAME, RESULT_FILENAME, results_root
from src.utils.summary.common.stored_results import GRAPH_DATASETS, MissingResult, StoredResults
from src.data.data_splits import graph_fold_indices, graph_labels
from src.utils.metrics_helper import REPLAY_TOLERANCE
from src.defenses import CLEAN


def audit_lines(results: StoredResults) -> list[str]:
    """Check every stored graph defense call and training run.

    Timed calls and calls or runs with an experiment tag are not the paper's
    and are skipped.

    Returns:
        A count of what was checked, then one FAIL line per failed check.
    """
    failures, checked, splits = [], 0, {}

    for (dataset, _, attack, _, fold, _), calls in sorted(results.calls.items(), key=str):

        if dataset not in GRAPH_DATASETS:

            continue

        for call in calls:

            if call.flags["measure_cost"]:

                continue

            key = (dataset, call.flags["n_folds"], fold, call.flags["split_seed"])

            if key not in splits:

                splits[key] = graph_fold_indices(graph_labels(results.dataset(dataset)), *key[1:])

            pool, test = splits[key]

            checked += 1

            try:

                for entry, decisions in call.decisions().items():

                    if not np.array_equal(decisions.source_id[decisions.population == CLEAN], test):

                        failures.append(f"FAIL {call.location}: {entry} did not read the fold's test graphs")

                replay = call.record.get("replay")

                if replay and attack != "sba" and replay["replay_drift"] > REPLAY_TOLERANCE:

                    failures.append(f"FAIL {call.location}: replay drift {replay['replay_drift']}")

                if call.flags["defense"] == "xgbd" and np.setdiff1d([int(row["source_id"]) for row in call.rows("calibration")], pool).size:

                    failures.append(f"FAIL {call.location}: XGBD calibrated outside the pool")

            except MissingResult as missing:

                failures.append(f"FAIL {missing}")

    runs = 0

    for kind in (CLEAN_RUNS_DIRNAME, BACKDOOR_RUNS_DIRNAMES["graph"]):

        for path in sorted((results_root(results.root) / kind).glob(f"*/*/{RESULT_FILENAME}")):

            record = json.loads(path.read_text(encoding="utf-8"))

            snapshot = record.get("config_snapshot", {})

            if snapshot.get("task") != "graph" or snapshot.get("experiment_tag"):

                continue

            runs += 1

            where = path.parent.relative_to(results_root(results.root))

            if (record.get("experiment_protocol") or {}).get("test_used_for_training_or_selection") is True:

                failures.append(f"FAIL {where}: test used for training or selection")

            if any(snapshot.get(name) != value for name, value in {"split_seed": 12345, "seed": 0, "n_folds": 5}.items()):

                failures.append(f"FAIL {where}: split or seed differs")

    return [f"% {checked} defense calls and {runs} training runs checked, {len(failures)} failed checks", *failures]
