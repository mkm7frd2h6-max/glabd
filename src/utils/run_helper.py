"""One run: its identity, where its files live, and how it is set up.

run_location names a run by kind, dataset, architecture, attack and fold;
that identifier places every file. config_digest hashes what defines the
experiment and is stored in the result, so a finished run is skipped only by
the command that made it, and another configuration at the same location is
refused. Locations under results/::

    clean_runs/<dataset>_<model>/fold<k>/
    graph_backdoor_runs/<dataset>_<model>_<attack>/fold<k>/
    node_backdoor_runs/<dataset>_<model>_<attack>/fold<k>/
    graph_subsampling_runs/<dataset>_<model>[_<attack>]_subsample<r>/fold<k>/
    defense_runs/<defense>/<combination>/fold<k>/
    defense_ablation_runs/<defense>_<variant>/<combination>/fold<k>/
    defense_cost_runs/<defense>[_<variant>]/<combination>/fold<k>/
    paper_figures/

Paths inside a result JSON are relative to the repository root, and every
root argument here is that root, this checkout by default.
"""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
from typing import Any
import hashlib
import random
import json
import sys
import os

import numpy as np
import torch

from src.params.training_params import get_trigger_training_params

REPO_ROOT = Path(__file__).resolve().parents[2]
CLEAN_RUNS_DIRNAME = "clean_runs"
BACKDOOR_RUNS_DIRNAMES = {
    "graph": "graph_backdoor_runs",
    "node": "node_backdoor_runs",
}
DEFENSE_RUNS_DIRNAME = "defense_runs"
DEFENSE_ABLATION_RUNS_DIRNAME = "defense_ablation_runs"
DEFENSE_COST_RUNS_DIRNAME = "defense_cost_runs"

RESULT_FILENAME = "result.json"

CLEAN_MODEL = "model"
VICTIM_MODEL = "victim"

RUN_ID_OPTIONAL_KEYS: dict[str, Any] = {
    "shadow_lr": None,
    "motif_selection": "auto",
    "selection_metric": "val_accuracy",
    "graph_pooling": "mean",
    "topo_thrd": 0.5,
    "feat_activation": "relu",
    "gtn_lr": 0.01,
    "gtn_epochs": 20,
    "trigger_epochs": 20,
    "resample_steps": 3,
    "bilevel_steps": 4,
    "lambd": 1.0,
    "lambda_ret": 1.0,
    "sba_prob": 0.5,
    "motif_dc_num": 10,
    "poison_budget_basis": "eligible",
    "disable_early_stopping": False,
    "stealth_weight": 0.0,
    "sba_placement": "random",
    "generator_lr": None,
    "deterministic": False,
    "dpsba_alpha": 1.0,
    "dpsba_beta": 1.0,
    "dpsba_surrogate_steps": 40,
    "train_subsample_ratio": 0.0,
    "labels_per_class": 20,
    "val_size": 500,
    "gta_generator_weight_decay": 5e-4,
    "gta_pn_rate": 1.0,
    "gta_surrogate_epochs": 40,
    "gta_surrogate_batch_size": 16,
    "gta_surrogate_lr": 0.01,
    "gta_surrogate_betas": [0.5, 0.999],
    "gta_surrogate_weight_decay": 5e-4,
    "gta_surrogate_milestones": [25, 35],
    "gta_surrogate_gamma": 0.1,
    "dpsba_surrogate_batch_size": 128,
    "dpsba_surrogate_lr": 0.01,
    "dpsba_surrogate_betas": [0.5, 0.999],
    "dpsba_surrogate_weight_decay": 5e-4,
    "dpsba_surrogate_milestones": [80, 120],
    "dpsba_surrogate_gamma": 0.1,
    "dpsba_discriminator_batch_size": 128,
    "dpsba_topology_discriminator_lr": 1e-3,
    "dpsba_feature_discriminator_lr": 1e-2,
    "dpsba_generator_weight_decay": 5e-4,
    "dpsba_discriminator_weight_decay": 5e-4,
}
"""Experiment flags that enter the digest only when off their baseline.

Adding them to config_digest's fixed keys would change every stored run's
digest. The values are frozen baselines, not the CLI defaults: never change
one when a default moves, or a run at the new value hashes like a stored run
at the baseline.
"""


NODE_ATTACK_PROTOCOL = "dead_edge_gradient_v1"
"""Version tag of the node attacks in a node backdoor run's digest; frozen.

It covers three behaviours: under binarise, a GCN surrogate keeps zero-weight
trigger edges so the generator gets their gradient, while a GAT surrogate
prunes them; UGBA optimises its shadow in eval mode, DPGBA and GTA_NODE in
train mode; DPGBA and GTA_NODE deploy their last epoch's generator, UGBA its
lowest-loss one.
"""


def derive_seed(seed: int, stream: str) -> int:
    """A 32-bit seed for the named stream, derived from the run seed.

    It is the first four bytes, little-endian, of the SHA-256 of
    "<stream>:<seed>", so different streams get independent seeds.
    """
    digest = hashlib.sha256(f"{stream}:{seed}".encode("utf-8")).digest()

    return int.from_bytes(digest[:4], "little")


def run_mode(args: Any) -> str:
    """"clean" under --attack none, else "backdoor"."""
    return "clean" if args.attack == "none" else "backdoor"


def config_digest(args: Any, length: int = 10) -> str:
    """The first length hex characters of the experiment's digest.

    An MD5 over the fixed run-identity keys, the RUN_ID_OPTIONAL_KEYS flags
    off their baseline and, for a backdoor run, the protocol tags and the
    surrogate's graph_pooling. train_mode, trigger_training_framework,
    trigger_type, split_mode and warmup_epochs are derived here, as for the
    stored runs, and a key args lacks hashes as its retired value or None. A
    --test or --defense call hashes like the run it reads.
    """
    run_id_keys = ("task", "dataset", "model", "surrogate_model", "train_mode", "trigger_training_framework", "trigger_type", "trigger_size", "motif", "poison_rate", "vs_number", "vs_ratio", "target_class", "threshold", "trojan_epochs", "inner", "outer_size", "homo_loss_weight", "homo_boost_thrd", "dis_weight", "selection_method", "weight_target", "weight_targetclass", "weight_ood", "use_ood_loss", "ood_steps", "rec_epochs", "ood_range", "gtn_layernum", "edge_weight_mode", "n_folds", "fold", "split_seed", "split_mode", "seed", "epochs", "warmup_epochs", "lr", "weight_decay", "patience", "batch_size", "hidden_dim", "num_layers", "dropout", "train_ratio", "val_ratio", "disable_imperceptibility_loss", "disable_smoothness_loss", "disable_continuity_loss", "disable_transferability_loss", "disable_embedding_preservation_loss", "disable_embedding_alignment_loss")

    run_id_retired_keys = {"disable_imperceptibility_loss": False, "disable_smoothness_loss": False, "disable_continuity_loss": False, "disable_transferability_loss": False, "disable_embedding_preservation_loss": False, "disable_embedding_alignment_loss": False, "train_ratio": 0.75}

    trigger_types = {"none": "graph_trigger", "gta": "graph_trigger", "dpgba": "node_trigger", "gta_node": "gta_node_trigger", "ugba": "ugba_trigger", "sba": "subgraph_trigger", "motif": "motif_trigger", "trap": "perturbation_trigger", "dpsba": "clean_label_trigger"}

    backdoor_protocol = "independent_surrogate_v1"

    mode = run_mode(args)

    values = {key: getattr(args, key, run_id_retired_keys.get(key)) for key in run_id_keys}

    values["train_mode"] = mode

    values["trigger_training_framework"] = "gta" if args.attack == "none" else args.attack

    values["trigger_type"] = trigger_types[args.attack]

    values["split_mode"] = "kfold" if args.task == "node" else "public"

    values["warmup_epochs"] = get_trigger_training_params(args).warmup_epochs

    payload = "|".join(f"{key}={values[key]!r}" for key in run_id_keys)

    off_default = [f"{key}={value!r}" for key, default in RUN_ID_OPTIONAL_KEYS.items() if (value := getattr(args, key, default)) != default]

    if off_default:

        payload += "|" + "|".join(off_default)

    if getattr(args, "task", None) == "graph" and mode == "backdoor":

        payload += "|poison_selection_algorithm='seeded_permutation_prefix_v2'"

    if mode == "backdoor":

        payload += f"|backdoor_protocol={backdoor_protocol!r}"

        payload += f"|surrogate_graph_pooling={args.graph_pooling!r}"

        if getattr(args, "task", None) == "node":

            payload += f"|node_attack_protocol={NODE_ATTACK_PROTOCOL!r}"

    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:length]


def results_root(root: Path | str | None = None) -> Path:
    """<root>/results."""
    base = REPO_ROOT if root is None else Path(root)

    return base / "results"


def run_location(args: Any) -> str:
    """The run identifier, <kind>/<combination>/fold<k>, under results.

    The combination is dataset, architecture and attack; a penalised attack
    is filed as <attack>_penalty<weight>, a subsampled run under
    graph_subsampling_runs with the suffix subsample<ratio>, and
    --experiment_tag appends a suffix. A --test or --defense call resolves
    to the run it reads.
    """
    parts = [args.dataset, args.model]

    if run_mode(args) == "clean":

        kind = CLEAN_RUNS_DIRNAME

    else:

        kind = BACKDOOR_RUNS_DIRNAMES[args.task]

        attack = args.attack

        if args.stealth_weight:

            attack += f"_penalty{args.stealth_weight:g}"

        parts.append(attack)

    ratio = getattr(args, "train_subsample_ratio", 0.0)

    if ratio:

        kind = "graph_subsampling_runs"

        parts.append(f"subsample{ratio:g}")

    if args.experiment_tag:

        parts.append(args.experiment_tag)

    return f"{kind}/{'_'.join(parts)}/fold{args.fold}"


def defense_location(args: Any) -> Path:
    """The directory one defense call writes to.

    A call with every defense flag at its default writes to
    defense_runs/<defense>/<combination>/fold<k>, a call with a variant
    (args.defense_variant, the flags off their defaults) to
    defense_ablation_runs/<defense>_<variant>/<combination>/fold<k>, and a
    --measure_cost call to defense_cost_runs/<defense>[_<variant>]/<combination>/fold<k>;
    the combination and fold are those of the run the call reads.
    """
    combination, fold = run_location(args).split("/")[1:]

    name = f"{args.defense}_{args.defense_variant}" if args.defense_variant else args.defense

    root = DEFENSE_COST_RUNS_DIRNAME if args.measure_cost else DEFENSE_ABLATION_RUNS_DIRNAME if args.defense_variant else DEFENSE_RUNS_DIRNAME

    return results_root() / root / name / combination / fold


def sibling_run_id(args: Any, **changes: Any) -> str:
    """The identifier of the same cell's run with the flags changes sets."""
    return run_location(SimpleNamespace(**{**vars(args), **changes}))


def run_dir(run_id: str, root: Path | str | None = None) -> Path:
    """<root>/results/<run_id>, which holds everything the run produced."""
    return results_root(root) / run_id


def result_path(run_id: str, root: Path | str | None = None) -> Path:
    """The path of a run's result.json, which may not exist yet."""
    return run_dir(run_id, root) / RESULT_FILENAME


def resolve_recorded(raw: str | None, root: Path | str | None = None) -> Path | None:
    """The existing path a result JSON recorded, or None; recorded's inverse.

    A relative path is anchored on the repository root, not on the JSON's
    location.
    """
    if not raw:

        return None

    base = REPO_ROOT if root is None else Path(root)

    path = Path(raw)

    if not path.is_absolute():

        path = base / Path(path.as_posix().removeprefix("./"))

    return path if path.exists() else None


def recorded(path: Path | str | None, root: Path | str | None = None) -> str | None:
    """A path in the repository-relative form a result JSON stores.

    The inverse of resolve_recorded, so a result tree keeps its meaning on
    another machine.

    Returns:
        The ./-prefixed POSIX path relative to the repository root, the
        absolute path when it lies outside the repository, or None for an
        empty path.
    """
    if not path:

        return None

    base = (REPO_ROOT if root is None else Path(root)).resolve()

    absolute = Path(path).resolve()

    try:

        return "./" + absolute.relative_to(base).as_posix()

    except ValueError:

        return str(absolute)


def checkpoint_path(run_id: str, name: str = CLEAN_MODEL, root: Path | str | None = None) -> Path:
    """<run directory>/<name>.pt, for CLEAN_MODEL, VICTIM_MODEL or "trigger".

    Nothing is created here; the writer creates the run directory.
    """
    return run_dir(run_id, root) / f"{name}.pt"


def trigger_path(run_id: str, root: Path | str | None = None) -> Path:
    """<run directory>/trigger.pt, the run's pickled trigger."""
    return checkpoint_path(run_id, "trigger", root)


def load_trigger_file(path: str | Path, device: torch.device | str) -> torch.nn.Module:
    """Load a trigger this project saved, mapped onto device.

    Triggers are pickled whole, not as state dicts, so the full unpickler
    reads them; load only files this project wrote, since unpickling can run
    code stored in the file.
    """
    return torch.load(path, map_location=device, weights_only=False)


def complete_result(path: Path | str, min_epochs: int = 5) -> dict | None:
    """The parsed result JSON of a finished, usable run, or None.

    The file must parse, have a non-null final_test_acc and record at least
    min_epochs training epochs (history.train_losses), so an aborted smoke
    run does not count as finished.
    """
    path = Path(path)

    if not path.exists():

        return None

    try:

        with path.open(encoding="utf-8") as handle:

            data = json.load(handle)

    except (json.JSONDecodeError, OSError):

        return None

    if data.get("final_test_acc") is None:

        return None

    history = data.get("history") or {}

    return data if len(history.get("train_losses") or []) >= min_epochs else None


def skip_if_complete(args: Any, run_id: str) -> bool:
    """Whether a training call's run is stored complete and is to be skipped.

    Complete means complete_result accepts it with --min_valid_epochs. A
    --test or --defense call is never skipped: the run it reads must be
    complete and of its configuration. --force_rerun makes a training call
    train again; a skip prints a SKIP line.

    Raises:
        FileNotFoundError: If a --test or --defense call's run is not
            stored complete.
        RuntimeError: If the complete result at this location has another
            config_digest, i.e. belongs to another configuration.
    """
    if args.force_rerun and not (args.test or args.defense):

        return False

    existing = result_path(run_id)

    record = complete_result(existing, args.min_valid_epochs)

    if record is None:

        if args.test or args.defense:

            raise FileNotFoundError(f"{existing.parent} holds no complete run of these flags (a run of fewer than --min_valid_epochs {args.min_valid_epochs} epochs does not count); train it first with the same command without --test and --defense.")

        return False

    snapshot = record.get("config_snapshot") or {}

    digest = config_digest(args)

    if snapshot.get("config_digest") != digest:

        raise RuntimeError(f"{existing.parent} holds a finished run of another configuration (digest {snapshot.get('config_digest')}, this command {digest}). Give this run its own directory with --experiment_tag, or retrain it with --force_rerun and without --test and --defense.")

    if args.test or args.defense:

        return False

    print(f"SKIP: {run_id} already complete at {existing}")

    return True


def set_seed(seed: int = 42) -> None:
    """Seed Python's random, NumPy and torch, and make cuDNN deterministic.

    It runs at the start of a run and before the victim, the surrogate and
    Motif's shadow are built. GPU scatter operations may still sum in a
    varying order; enable_deterministic_algorithms covers those.
    """
    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


def enable_deterministic_algorithms() -> None:
    """Make later torch operations deterministic, or raise where one cannot be.

    A command then repeats bit for bit on the same device and library
    versions. Call it before any CUDA work: it sets CUBLAS_WORKSPACE_CONFIG
    when the environment does not have it.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.use_deterministic_algorithms(True)


def make_reproducible(args: Any) -> None:
    """Apply --deterministic, then seed every generator from --seed."""
    if args.deterministic:

        enable_deterministic_algorithms()

    set_seed(args.seed)


def select_device(args: Any) -> torch.device:
    """Pick the device --device names, or the least loaded one; set args.device.

    Without --device the pick is the CUDA GPU with the least memory in use
    (the first on a tie; a GPU whose memory cannot be read is skipped, and
    cuda:0 is taken when none can), then MPS, then the CPU.
    """
    if args.device:

        device = torch.device(args.device)

    elif torch.cuda.is_available():

        count = torch.cuda.device_count()

        used = {}

        for index in range(count if count > 1 else 0):

            try:

                free, total = torch.cuda.mem_get_info(index)

                used[index] = total - free

            except Exception:

                continue

        device = torch.device(f"cuda:{min(used, key=used.get) if used else 0}")

    elif torch.backends.mps.is_available():

        device = torch.device("mps")

    else:

        device = torch.device("cpu")

    args.device = str(device)

    return device


def print_run_header(args: Any, run_id: str, train_data, val_data, test_data) -> None:
    """Print the call's device, run, split, data sizes and backdoor settings."""
    print(f"Device       : {args.device}")
    print(f"Task         : {args.task}")
    print(f"Model        : {args.model}")
    print(f"Run          : {run_id}")

    if args.deterministic:

        print("Deterministic: on (unsupported operations raise)")

    if args.n_folds > 1:

        print(f"Split        : fold {args.fold}/{args.n_folds} (split_seed {args.split_seed})")

    print(f"Dataset      : {args.dataset}")
    print(f"Train size   : {len(train_data)}")
    print(f"Val size     : {len(val_data)}")
    print(f"Test size    : {len(test_data)}")
    print(f"Classes      : {train_data.num_classes}")
    print(f"Node features: {train_data.num_node_features}")
    print(f"Epochs       : {args.epochs}")

    if run_mode(args) == "backdoor":

        print(f"Attack       : {args.attack}")
        print(f"Target class : {args.target_class}")
        print(f"Poison rate  : {args.poison_rate}")


def run_environment(device: torch.device | str | None = None) -> dict[str, Any]:
    """The run's library versions, device and determinism settings, as JSON.

    Stored beside the result, since bit-for-bit reproduction holds only
    against these; device may be None when it is not known yet.
    """
    import torch_geometric

    resolved = None if device is None else torch.device(device)

    device_name = None

    if resolved is not None and resolved.type == "cuda" and torch.cuda.is_available():

        device_name = torch.cuda.get_device_name(resolved)

    return {"python": sys.version.split()[0], "torch": torch.__version__, "torch_geometric": torch_geometric.__version__, "numpy": np.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "num_threads": torch.get_num_threads(), "device": None if resolved is None else str(resolved), "device_name": device_name, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "deterministic_warn_only": (torch.is_deterministic_algorithms_warn_only_enabled()), "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
