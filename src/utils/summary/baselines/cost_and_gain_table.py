"""tab:costgain: each defense's operations per input against what it gains."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.utils.summary.common.table_cells import half_up, ranked, row, scientific, signed
from src.utils.summary.baselines.defended_conditions import condition_folds, defended
from src.utils.summary.common.stored_results import GRAPH_ATTACKS, StoredResults
from src.utils.summary.baselines.timed_steps import cost_rows, per_input


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:costgain, one per defense, and the note under it.

    Per dataset (AIDS, MUTAG, NCI1, PROTEINS), GCN victims:
    - FLOP: the median over the timed inputs of the operations per input,
      summed over the defense's steps (per_input); XGBD with neural detector
      adds the medians of both;
    - Delta CA and Delta ASR: the change of the CA and of the ASR against the
      undefended poisoned model, the mean over the five folds of per-fold
      means over the five attacks (condition_folds of defended). Subsampling
      retrains the model, so its change is that of its retrained_smoothed
      entry against the poisoned model measured in the same call.
    Per dataset and column the lowest FLOP, the highest change of the CA and
    the largest fall of the ASR of the seven defenses are best. The note's
    clustering time, which FLOP does not count, is the range over these
    datasets of the median time of GraphProt-T's planning step
    (graphprot_plan).
    """
    datasets = ("AIDS", "MUTAG", "NCI1", "PROTEINS")

    defenses = (("Model alone", (("victim",),), None), ("Statistical detector", (("spectrum", "statistical"),), "stat"), ("Neural detector", (("spectrum", "mlp"),), "mlp"), ("XGBD", (("xgbd",),), "xgbd"), ("XGBD with neural detector", (("spectrum", "mlp"), ("xgbd",)), "mlp+xgbd"), ("RS", (("rs",),), "rs"), ("GraphProt-T$^{\\dagger}$", (("graphprot_plan", "graphprot_queries"),), "gp_T"), ("Subsampling", (("subsampling",),), "subsampling"))

    rows = defended(results)

    columns = {label: [] for label, _, _ in defenses}

    clustering = []

    for dataset in datasets:

        timed = cost_rows(results, dataset)

        clustering.append(1e3 * np.median(per_input(timed, ("graphprot_plan",), "seconds")))

        flop, ca, asr = {}, {}, {}

        for label, pipelines, condition in defenses:

            flop[label] = scientific(sum(np.median(per_input(timed, steps, "flops")) for steps in pipelines))

            if condition == "subsampling":

                changes = {"ca": defaultdict(list), "asr": defaultdict(list)}

                for attack, _ in GRAPH_ATTACKS:

                    for call in results.folds(dataset, attack, "subsampling"):

                        changes["ca"][call.flags["fold"]].append(call.metric("retrained_smoothed", "accuracy_after") - call.metric("retrained_smoothed", "accuracy"))

                        changes["asr"][call.flags["fold"]].append(call.metric("retrained_smoothed", "asr_after") - call.metric("retrained_smoothed", "asr_before"))

                ca[label] = float(np.mean([np.mean(values) for values in changes["ca"].values()]))

                asr[label] = float(np.mean([np.mean(values) for values in changes["asr"].values()]))

            elif condition is not None:

                for rate, change in (("ca", ca), ("asr", asr)):

                    protected, undefended = condition_folds(rows, dataset, condition, rate), condition_folds(rows, dataset, "none", rate)

                    change[label] = float(np.mean([protected[fold] - undefended[fold] for fold in sorted(protected)]))

        compared = [label for label, _, condition in defenses if condition is not None]

        flop_cells = ranked([flop[label][0] for label in compared], [flop[label][1] for label in compared], False)

        ca_cells = ranked([signed(ca[label]) for label in compared], [float(half_up(ca[label], 3)) for label in compared], True)

        asr_cells = ranked([signed(asr[label]) for label in compared], [float(half_up(asr[label], 3)) for label in compared], False)

        columns["Model alone"] += [flop["Model alone"][0], "--", "--"]

        for label, *cells in zip(compared, flop_cells, ca_cells, asr_cells):

            columns[label] += cells

    note = f"% note ($^{{\\dagger}}$): GraphProt-T's clustering (graphprot_plan) takes {half_up(min(clustering), 1)}--{half_up(max(clustering), 1)} ms per input (median per dataset)"

    return [row(label, *cells) for label, cells in columns.items()] + [note]
