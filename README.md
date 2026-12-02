# GNN-Backdoor

A PyTorch Geometric library for **backdoor attacks on graph neural networks** and **defenses that inspect the input graph**.
It trains backdoored graph classifiers under one five-fold protocol and evaluates spectral detectors and baseline defenses on the same clean and triggered test graphs.

---

## Table of Contents

- [Introduction](#introduction)
- [Library Architecture](#library-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Attacks](#attacks)
- [Defenses](#defenses)
- [Datasets](#datasets)
- [Models](#models)
- [Configuration System](#configuration-system)
- [Reproducing the Paper](#reproducing-the-paper)
- [Extending the Library](#extending-the-library)

---

## Introduction

A backdoored GNN classifies clean graphs correctly but sends any graph that carries the attacker's trigger to a target class. The detectors of this library read only the input graph, never the model: the eigenvalues of its normalized Laplacian and, in the multi-domain detector, how similar each node's features are to its neighbours'.

**GNN-Backdoor** provides:

- **Eight backdoor attacks**: five on graph classification (SBA, Motif, GTA, TRAP, DPSBA) and three on node classification (GTA, DPGBA, UGBA).
- **Seven defenses** for graph classification: the statistical, neural and multi-domain detectors, and XGBD, randomized smoothing, GraphProt and randomized subsampling as baselines.
- **An adaptive attacker**: GTA trained with a penalty on the spectral change of its triggers (`--stealth_weight`).
- **One call per cell**: `main.py` trains, tests or defends one dataset, fold and attack; a finished run is skipped and a run of another configuration is refused.
- **Checked replays**: a defense call replays the stored trigger on the stored victim and, for every attack but SBA, refuses a cell whose attack success rate (ASR) differs from the recorded one.

---

## Library Architecture

```
GNN-Backdoor/
├── main.py                  # Entry point: one call trains, tests or defends one cell
├── train.py                 # Training of the clean model, the trigger and the poisoned victim
├── test.py                  # How a model and a trigger are measured
├── defend.py                # Defense stage: fit on the training split, decide on the test split
│
├── config/                  # Flags of main.py
│   ├── args.py              # Shared: task, dataset, fold, model, training
│   ├── attack_args.py       # --attack and the attack settings
│   └── defense_args.py      # --defense and the defense settings
│
├── src/
│   ├── attacks/graph/       # SBA, MOTIF, GTA, TRAP, DPSBA: one package per attack
│   ├── attacks/node/        # GTA_NODE, DPGBA, UGBA
│   ├── defenses/graph/      # SPECTRAL (the three detectors), XGBD, RS, GRAPHPROT, SUBSAMPLING
│   ├── data/                # TUDataset and Planetoid loading, stratified folds
│   ├── models/              # GCN, GAT and the detectors' MLPs
│   ├── params/              # Typed settings and result records built from the flags
│   └── utils/               # Shared helpers: poisoning, spectra, metrics, run directories
│       └── summary/         # The paper's tables and figures, one file per table or figure
│
├── scripts/                 # The paper's calls: common.sh and graph/01_train.sh … 04_paper.sh
└── requirements.txt
```

### How It Works

```
python main.py <flags>
  │   config/ → src/params    the flags become typed settings; a finished run of the same flags is skipped
  │   src/data                fold k of a stratified five-fold split
  │
  ├── --attack none           train.py    the clean model                          → results/clean_runs/
  ├── --attack <attack>       train.py    a trigger against a surrogate, then the
  │                                       victim on the poisoned training split    → results/graph_backdoor_runs/
  ├── --test                  test.py     the stored trigger on the stored victim
  └── --defense <defense>     defend.py   fit on the training split, then decide
                                          on every clean and triggered test graph  → results/defense_runs/
```

---

## Installation

```bash
# download and unpack the anonymized repository, then enter its folder
cd GNN-Backdoor
pip install -r requirements.txt    # Python ≥ 3.10, PyTorch ≥ 2.0, PyTorch Geometric ≥ 2.4
```

Datasets download into `datasets/` on first use.

---

## Quick Start

```bash
# Show every flag
python main.py --help

# Clean GCN on MUTAG, fold 0
python main.py --dataset MUTAG --fold 0 --attack none --save_model

# GTA backdoor on the same cell: trigger, poisoned victim and their scores
python main.py --dataset MUTAG --fold 0 --attack gta --target_class 0 --save_model

# Score the stored trigger on the stored victim
python main.py --dataset MUTAG --fold 0 --attack gta --target_class 0 --test

# Read the statistical detector on the same cell (--defense neural and hybrid likewise)
python main.py --dataset MUTAG --fold 0 --attack gta --target_class 0 --defense statistical
```

Test and defense calls take the flags of the run they read; a missing, unfinished or differently configured run is refused. A replay needs the kind of device and the `--deterministic` setting the run was trained with. The parser's defaults are not the paper's protocol: its calls are in `scripts/`.

### Results

```
results/
├── clean_runs/<dataset>_<model>/fold<k>/                       result.json, model.pt
├── graph_backdoor_runs/<dataset>_<model>_<attack>/fold<k>/     result.json, victim.pt, trigger.pt
├── node_backdoor_runs/<dataset>_<model>_<attack>/fold<k>/
├── graph_subsampling_runs/<combination>_subsample<r>/fold<k>/  runs retrained under randomized subsampling
├── defense_runs/<defense>/<combination>/fold<k>/               decisions.csv, metrics.json
├── defense_ablation_runs/<defense>_<variant>/<combination>/fold<k>/
│                                                               a call with a defense flag off its default
├── defense_cost_runs/<defense>[_<variant>]/<combination>/fold<k>/
│                                                               costs.csv of a --measure_cost call
└── paper_figures/                                              the tables and figures of 04_paper.sh
```

`decisions.csv` holds what the defense did with every test input, `metrics.json` the call's flags and what was measured. `--experiment_tag` files a variant of a run beside it, and `--force_rerun` trains it again.

---

## Attacks

Every attack is a package under `src/attacks/` with a trigger class and a `train_trigger_model` function. Use the `--attack` flag to select one; `--attack none` trains the clean model.

| Key | Attack | Paper | Venue |
|-----|--------|-------|-------|
| `sba` | **SBA** | Backdoor Attacks to Graph Neural Networks | [SACMAT 2021](https://doi.org/10.1145/3450569.3463560) |
| `motif` | **Motif-Backdoor** | Motif-Backdoor: Rethinking the Backdoor Attack on Graph Neural Networks via Motifs | [IEEE TCSS 2024](https://doi.org/10.1109/TCSS.2023.3267094) |
| `gta` | **GTA** | Graph Backdoor | [USENIX Security 2021](https://www.usenix.org/conference/usenixsecurity21/presentation/xi) |
| `trap` | **TRAP** | Transferable Graph Backdoor Attack | [RAID 2022](https://doi.org/10.1145/3545948.3545976) |
| `dpsba` | **DPSBA** | Stealthy Yet Effective: Distribution-Preserving Backdoor Attacks on Graph Classification | [NeurIPS 2025](https://arxiv.org/abs/2509.26032) |
| `gta_node` | **GTA** (node) | Graph Backdoor | [USENIX Security 2021](https://www.usenix.org/conference/usenixsecurity21/presentation/xi) |
| `dpgba` | **DPGBA** | Rethinking Graph Backdoor Attacks: A Distribution-Preserving Perspective | [KDD 2024](https://doi.org/10.1145/3637528.3671910) |
| `ugba` | **UGBA** | Unnoticeable Backdoor Attacks on Graph Neural Networks | [WWW 2023](https://doi.org/10.1145/3543507.3583392) |

The last three run with `--task node`. GTA with a `--stealth_weight` above 0 is the adaptive attacker and is filed as an attack of its own, `gta_penalty<weight>`.

---

## Defenses

Every defense is a package under `src/defenses/graph/`. It is fitted on the training split of a stored run and decides on its test split. Use the `--defense` flag to select one.

| Key | Defense | Paper | Venue |
|-----|---------|-------|-------|
| `statistical` | **Statistical detector**: a pointwise Gaussian test of the spectrum against clean reference spectra, Holm-corrected | — | — |
| `neural` | **Neural detector**: an MLP on the spectrum, fitted on clean graphs and their triggered versions | — | — |
| `hybrid` | **Multi-domain detector**: an MLP on the spectrum and the feature similarity of neighbouring nodes; also the feature detector on the similarity alone | — | — |
| `xgbd` | **XGBD** | XGBD: Explanation-Guided Graph Backdoor Detection | [ECAI 2023](https://doi.org/10.3233/FAIA230363) |
| `rs` | **Randomized smoothing** | Certified Robustness of Graph Neural Networks against Adversarial Structural Perturbation | [KDD 2021](https://doi.org/10.1145/3447548.3467295) |
| `graphprot` | **GraphProt** (R, T, TF) | GraphProt: Certified Black-Box Shielding Against Backdoored Graph Models | [IJCAI 2025](https://doi.org/10.24963/ijcai.2025/70) |
| `subsampling` | **Randomized subsampling** | Backdoor Attacks to Graph Neural Networks | [SACMAT 2021](https://doi.org/10.1145/3450569.3463560) |

`statistical`, `neural` and `hybrid` are this library's detectors, all in `SPECTRAL`. GraphProt and randomized subsampling are reimplemented, as no code was released for them; subsampling votes with a model retrained on subsampled graphs (`--train_subsample_ratio 0.1` in `01_train.sh`).

---

## Datasets

All six are TUDataset benchmarks, named by `--dataset` and split into five stratified folds (`--fold 0` … `4`).

| Dataset | Domain | Graphs | Classes | Mean nodes | Node features |
|---------|--------|-------:|--------:|-----------:|--------------:|
| AIDS | molecules | 2000 | 2 | 15.69 | 38 |
| MUTAG | molecules | 188 | 2 | 17.93 | 7 |
| NCI1 | molecules | 4110 | 2 | 29.87 | 37 |
| PROTEINS | proteins | 1113 | 2 | 39.06 | 3 |
| ENZYMES | proteins | 600 | 6 | 32.63 | 3 |
| FRANKENSTEIN | molecules | 4337 | 2 | 16.90 | 780 |

FRANKENSTEIN is read with its continuous node attributes. The node attacks use Cora and CiteSeer (Planetoid).

---

## Models

| Model | Key | Use |
|-------|-----|-----|
| GCN | `GCN` | victim and surrogate: two layers, 64 hidden units, batch normalization, sum readout |
| GAT | `GAT` | victim with mean readout (`--graph_pooling mean`); the scripts train its triggers on a GCN surrogate (`--surrogate_model GCN`) |

The detectors' MLPs are in `src/models/` (`base_mlp.py`, `spectral_mlp.py`, `hybrid_mlp.py`).

---

## Configuration System

`config/` only defines the flags; `src/params/` turns them into typed dataclasses.

| Module | Holds | Examples |
|--------|-------|----------|
| `config/args.py` | shared settings | `--task`, `--dataset`, `--fold`, `--model`, `--epochs`, `--seed`, `--deterministic` |
| `config/attack_args.py` | the attack | `--attack`, `--target_class`, `--poison_rate`, `--trigger_size`, `--stealth_weight` |
| `config/defense_args.py` | the defense | `--defense`, `--reference_fraction`, `--fit_attacks`, `--rs_samples`, `--graphprot_subgraphs` |
| `src/params/` | typed settings | `get_attack_params`, `get_defense_params`, `get_model_params` |

A defense flag set away from its default makes a variant of that defense, filed under `defense_ablation_runs/` in a directory of its own (`--defense statistical --reference_fraction 0.25` → `statistical_reference_fraction0.25`); a `--measure_cost` call is filed under `defense_cost_runs/`.

---

## Reproducing the Paper

Run the scripts from the repository root, in this order; the defense calls read the runs `01_train.sh` trains.

```bash
bash scripts/graph/01_train.sh        # every run: clean, five attacks, GCN and GAT victims, penalized GTA, subsampling
bash scripts/graph/02_detect.sh       # every defense on every cell
bash scripts/graph/03_experiments.sh  # attack transfer, clean-data sizes, multi-domain detector, clean-model controls, costs
bash scripts/graph/04_paper.sh        # tables and figures
```

| Variable | Default | Meaning |
|----------|---------|---------|
| `ATTACKS` | `none sba motif gta trap dpsba` | the cells the scripts run |
| `GPUS`, `PER_GPU` | `0 1`, `6` | the GPUs, and the calls at a time on each |
| `RS_GPU` | last of `GPUS` | the GPU randomized smoothing runs alone on |
| `XGBD_CALLS`, `XGBD_WORKERS` | `3`, `10` | XGBD calls at a time on the CPU, and processes per call |
| `XGBD_GPU_WORKERS` | `5` | processes per XGBD call on the GPU (NCI1, FRANKENSTEIN) |
| `GNN_POOL_CACHE` | `results/pool_cache` | triggered test graphs kept between calls; empty it after changing how a trigger is applied |
| `DRY_RUN` | unset | `1` prints the calls instead of running them |

A training call skips a finished run, but a defense call always runs again, so a rerun should name only the attacks that changed, after their old runs are moved away. The cost calls at the end of `03_experiments.sh` should run alone on the machine. `04_paper.sh` runs `src/utils/summary/`, which writes every table and figure of the paper from the stored results; the cost calls use `src/utils/costs.py`, which is not in the repository.

---

## Extending the Library

### Adding a New Attack

1. Create `src/attacks/graph/MYATTACK/trigger.py`:

```python
from torch_geometric.data import Data

from src.attacks.graph import GraphTrigger


class MyTrigger(GraphTrigger):

    def apply(self, graph: Data, device) -> Data | None:
        # Return a poisoned copy of the graph, or None to leave it clean
        poisoned = graph.clone()
        ...
        return poisoned
```

2. Create `src/attacks/graph/MYATTACK/train.py`:

```python
import numpy as np

from src.attacks.graph.MYATTACK.trigger import MyTrigger
from src.params.results_params import ExperimentResults
from src.utils.graph_poison_helper import select_poison_graphs
from src.utils.results_helper import save_trigger


def train_trigger_model(surrogate_model, train_loader, val_loader, config, params, ctx):
    rng = np.random.default_rng(config.seed)
    poison_idx, _, selection = select_poison_graphs(list(train_loader.dataset), params.target_class, params.trigger_size, params.poison_rate, rng, params.poison_budget_basis)
    ctx.trigger_model, ctx.poison_idx, ctx.poison_selection = MyTrigger(), poison_idx, selection
    return ExperimentResults(trigger_path=save_trigger(ctx, config))
```

3. Register the key `myattack`:
   - `train.py`: `"myattack": "src.attacks.graph.MYATTACK.train"` in the `trigger_trainers` dict of `train_trigger_model`
   - `config/attack_args.py`: add it to the `attacks` choices of `add_attack_arguments`, with its flags
   - `src/params/attack_params.py`: a `MyAttackParams` dataclass, `get_myattack_params(args)` and its entry in `get_attack_params`
   - `src/utils/run_helper.py`: its entry in the `trigger_types` dict of `config_digest`, and its flags with their defaults in `RUN_ID_OPTIONAL_KEYS`, so that they enter the run's identifier
   - `src/params/training_params.py`: the key in `get_trigger_training_params`, if its surrogate is first trained on the clean split

`main.py` then trains the victim with the graphs in `ctx.poison_idx` triggered and relabelled. A defense call refuses a cell whose replayed ASR differs from the recorded one, so `apply` must return the same graph for the same input. The trigger is stored pickled, so its class must stay where it was when the run was trained.

### Adding a New Defense

1. Create `src/defenses/graph/MYDEFENSE/__init__.py`:

```python
import numpy as np
import torch

from src.defenses import Decisions
from src.params.defense_params import DefenseParams
from src.utils.graph_poison_helper import graph_test_inputs


class MyDefense:

    def __init__(self, params: DefenseParams) -> None:
        self.params = params

    def score(self, graph) -> float:
        # How suspicious a graph looks
        return float(graph.num_nodes)

    def fit(self, victim, train_data, val_data, ctx) -> None:
        self.threshold = np.quantile([self.score(graph) for graph in train_data], 0.95)

    def decide(self, victim, test_data, ctx) -> dict[str, Decisions]:
        device = torch.device(self.params.device)
        inputs = graph_test_inputs(victim, test_data, ctx, self.params.cell.target_class, device)
        score = np.array([self.score(graph) for graph in inputs.graphs])
        return {"mydefense": inputs.decisions(score <= self.threshold, inputs.victim_prediction, score)}
```

2. Register the key `mydefense`:
   - `defend.py`: `"mydefense": MyDefense` in the `defenses` dict of `defend`
   - `config/defense_args.py`: add it to the `defenses` choices of `add_defense_arguments`, with its flags named `--mydefense_<setting>`
   - `src/params/defense_params.py`: a dataclass for its settings, a field of `DefenseParams` and its entry in `get_defense_params`

`inputs.graphs` holds the clean test graphs, then their triggered versions. Every entry `decide` returns is measured as a detector of its own. A `cost_steps(victim)` method is needed only to time the defense (`--measure_cost`).
