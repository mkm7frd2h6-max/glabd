"""The defense stage of a test call: one defense read on a stored run's fold.

python main.py --defense <name> loads the stored run its flags name and
calls defend, which fits the named defense on the run's fold, then measures
its decisions on the test split or, under --measure_cost, times it.
"""

from typing import Any
import argparse
import json

import torch.nn as nn
import numpy as np

from src.defenses.graph.SPECTRAL import HybridNeuralOutlierDetector, NeuralOutlierDetector, StatisticalDetector
from src.utils.outlier_helper import edit_rows, latent_arrays, neural_details, statistical_details
from src.utils.results_helper import print_defense_summary, save_defense_results, write_rows
from src.params.backdoor_context_params import BackdoorContext
from src.utils.run_helper import defense_location, result_path
from src.utils.metrics_helper import measure, verify_replay
from src.utils.graph_poison_helper import graph_test_inputs
from src.params.defense_params import get_defense_params
from src.defenses.graph.SUBSAMPLING import Subsampling
from config.defense_args import add_defense_arguments
from src.defenses.graph.RS import RandomizedSmoothing
from src.defenses.graph.GRAPHPROT import GraphProt
from src.defenses.graph.XGBD import XGBD


def variant_name(args: Any) -> str:
    """Name a defense call by the defense flags it sets off their defaults.

    Each such flag adds a part, in the parser's order, except defense and
    train_subsample_ratio (the directory names them), workers and
    xgbd_device (where the work runs) and measure_cost (defense_cost_runs
    names it). A part is the flag's name without the defense's prefix
    (rs_samples is samples under --defense rs) and its value:
    <name>-<item>-<item> for a list, <name>-<value> for a string and
    <name><value> for a number, a float formatted with :g.

    Args:
        args: Parsed CLI namespace of a defense call, holding every flag of
            config.defense_args.

    Returns:
        The parts joined by _, e.g. reference_fraction0.25_subset_seed3, or
        "" when every flag is at its default.
    """
    parser = argparse.ArgumentParser()

    add_defense_arguments(parser)

    parts = []

    for dest, default in vars(parser.parse_args([])).items():

        value = getattr(args, dest)

        if dest in ("defense", "workers", "xgbd_device", "train_subsample_ratio", "measure_cost") or value == default:

            continue

        name = dest.removeprefix(f"{args.defense}_")

        if isinstance(value, (list, tuple)):

            parts.append(f"{name}-{'-'.join(map(str, value))}")

        elif isinstance(value, str):

            parts.append(f"{name}-{value}")

        else:

            parts.append(f"{name}{value:g}" if isinstance(value, float) else f"{name}{value}")

    return "_".join(parts)


def defend(
    args: Any,
    run_id: str,
    victim: nn.Module,
    train_data,
    val_data,
    test_data,
    ctx: BackdoorContext,
) -> None:
    """Fit one defense on a stored run's fold, read it, and write the results.

    Under --measure_cost the fitted defense is timed on single clean test
    graphs and makes no decisions; otherwise each detector or variant it
    reports is measured and printed, and for a backdoor run the first
    entry's asr_before must replay the run's final_asr (verify_replay).

    The call's directory receives costs.csv under --measure_cost,
    decisions.csv and metrics.json (the run, flags, details, replay drift
    and metrics; empty of decisions and metrics under --measure_cost), and
    the defense's rows as <name>.csv and arrays as <name>.npy. The
    statistical detector's details and, on a backdoor run, its edits.csv,
    the neural detector's details and the hybrid detector's latent.npy
    (without --transfer_from) come from src.utils.outlier_helper.

    Args:
        args: Parsed CLI namespace of the call; defense_variant is set on it.
        run_id: The stored run's identifier.
        victim: The run's model: the backdoored victim, or the clean model of
            an --attack none run.
        train_data: The fold's training split, which the defense is fitted on.
        val_data: The fold's validation split, passed to fit.
        test_data: The fold's test split, which the defense reads or is timed
            on.
        ctx: The run's context; trigger_model is None for a clean run.

    Raises:
        ValueError: If the call's task is not graph classification, the only
            task the defenses read.
        ReplayMismatch: If the replayed ASR of any attack but SBA drifts from
            the recorded one by more than 1e-6.
    """
    if args.task != "graph":

        raise ValueError(f"--defense {args.defense} reads a graph classification run; no defense reads a --task {args.task} run.")

    defenses = {"statistical": StatisticalDetector, "neural": NeuralOutlierDetector, "hybrid": HybridNeuralOutlierDetector, "xgbd": XGBD, "rs": RandomizedSmoothing, "graphprot": GraphProt, "subsampling": Subsampling}

    print(f"\n--- Running Defense Mode: {args.defense} ---")

    args.defense_variant = variant_name(args)

    defense = defenses[args.defense](get_defense_params(args))

    defense.fit(victim, train_data, val_data, ctx)

    location = defense_location(args)

    if args.measure_cost:

        from src.utils.costs import measure_cost

        costs = measure_cost(defense, victim, test_data, args.cost_graphs, args.cost_warmup, args.cost_seed)

        write_rows(costs, location / "costs.csv")

        decisions, defense_results = {}, {}

    else:

        decisions = defense.decide(victim, test_data, ctx)

        defense_results = {name: measure(entry, args.target_class) for name, entry in decisions.items()}

        print_defense_summary(defense_results)

    if args.defense == "statistical":

        details = statistical_details(defense)

    elif args.defense == "neural":

        details = neural_details(defense)

    else:

        details = getattr(defense, "details", {})

    record = {"run_id": run_id, "flags": vars(args), "details": details}

    if args.attack != "none" and defense_results:

        recorded = json.loads(result_path(run_id).read_text())["final_asr"]

        replayed = next(iter(defense_results.values()))["asr_before"]

        record["replay"] = verify_replay(args.attack, recorded, replayed)

    save_defense_results(location, decisions, defense_results, record)

    rows, arrays = getattr(defense, "rows", {}), getattr(defense, "arrays", {})

    if decisions and args.defense == "statistical" and ctx.trigger_model is not None:

        rows = {"edits": edit_rows(defense, graph_test_inputs(victim, test_data, ctx, args.target_class, defense.device), ctx)}

    if decisions and args.defense == "hybrid" and not args.transfer_from:

        arrays = latent_arrays(defense, victim, graph_test_inputs(victim, test_data, ctx, args.target_class, defense.device))

    for name, entries in rows.items():

        write_rows(entries, location / f"{name}.csv")

    for name, array in arrays.items():

        np.save(location / f"{name}.npy", array)
