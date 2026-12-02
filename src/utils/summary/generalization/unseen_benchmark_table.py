"""tab:domain_transfer: the three detectors carried across benchmarks.

The neural and multi-domain detectors are fitted on the other five
benchmarks first (--transfer_from) and calibrated on the target, with or
without fine-tuning. The statistical detector has no weights to fine-tune and
no threshold to calibrate: it is carried over zero-shot alone, with its
reference built from the other five benchmarks' clean graphs.
"""

from __future__ import annotations

from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults
from src.utils.summary.common.table_cells import dataset_rows, half_up, marked, marked_percent, percent
from src.utils.summary.common.detector_metrics import attack_mean


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:domain_transfer: per target benchmark, one per detector.

    The TPR and FPR in % (detection_rate, clean_rejection) and the ASR with
    the detector (asr_after), means over the five attacks of five-fold means
    (attack_mean), GCN victims, of the statistical detector (entry
    statistical), the neural detector (entry mlp) and the multi-domain
    detector (entry fused of the hybrid calls), in four settings: fitted on
    the target alone (Target only, the default call); fitted on the other
    five benchmarks pooled and applied with only its threshold calibrated on
    the target (Zero-shot, --fine_tune none; for the statistical detector,
    the reference built from their clean graphs); or after fine-tuning the
    network's input layers (--fine_tune lower) on 25% or 100% of the
    target's fitting graphs (--mlp_fit_fraction), which the statistical
    detector has no counterpart of (--). For the neural and multi-domain
    detectors, per row and metric the highest TPR and the lowest ASR are
    best; the FPR is not ranked. The statistical detector's row is not
    ranked: its FPR is not calibrated on the target, so its two settings
    differ in FPR.
    """
    detectors = (("Statistical", "statistical", "statistical"), ("Neural", "neural", "mlp"), ("Multi-domain", "hybrid", "fused"))

    settings = ({"fine_tune": "none", "mlp_fit_fraction": 1.0}, {"fine_tune": "lower", "mlp_fit_fraction": 0.25}, {"fine_tune": "lower", "mlp_fit_fraction": 1.0})

    blocks = {}

    for target in GRAPH_DATASETS:

        sources = [source for source in GRAPH_DATASETS if source != target]

        blocks[target] = []

        for label, defense, entry in detectors:

            flags = [{}, {"transfer_from": sources}] if defense == "statistical" else [{}] + [{"transfer_from": sources, **setting} for setting in settings]

            measured = {metric: [attack_mean(results, target, defense, entry, metric, **chosen) for chosen in flags] for metric in ("detection_rate", "clean_rejection", "asr_after")}

            missing = ["--"] * (len(settings) + 1 - len(flags))

            if defense == "statistical":

                tpr, asr = [percent(value) for value in measured["detection_rate"]], [half_up(value, 3) for value in measured["asr_after"]]

            else:

                tpr, asr = marked_percent(measured["detection_rate"], highest=True), marked(measured["asr_after"])

            blocks[target].append([label, *tpr, *missing, *(percent(value) for value in measured["clean_rejection"]), *missing, *asr, *missing])

    return dataset_rows(blocks, "multirow")
