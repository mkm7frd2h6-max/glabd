"""DPSBA trigger training: the hard samples and the paper's rounds."""

from __future__ import annotations

from collections.abc import Sequence
import copy

from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
import torch.nn as nn
import numpy as np
import torch

from src.attacks.graph.DPSBA.adversarial_training import build_trainer, fine_tune_surrogate, regenerate_features, regenerate_topology, train_feature_generator, train_topology_generator
from src.params.results_params import CleanTrainResult, ExperimentResults, PoisonBudgetBasis, PoisonSelection
from src.attacks.graph.DPSBA.trigger_generator import GraphTrojanNet
from src.params.backdoor_context_params import BackdoorContext
from src.attacks.graph.DPSBA.trigger import DPSBATrigger
from src.params.training_params import TrainingConfig
from src.utils.results_helper import save_trigger
from src.params.attack_params import DPSBAParams
from test import bd_test, clean_test
from train import warmup_surrogate


@torch.no_grad()
def target_confidence(
    surrogate: nn.Module,
    graphs: Sequence[Data],
    target_class: int,
    batch_size: int = 128,
) -> np.ndarray:
    """The surrogate's target-class probability for each graph, in order."""
    device = next(surrogate.parameters()).device

    surrogate.eval()

    confidence = []

    for batch in DataLoader(list(graphs), batch_size=batch_size, shuffle=False):

        batch = batch.to(device)

        logits = surrogate(batch.x.float(), batch.edge_index, batch.batch)

        confidence.append(logits.softmax(-1)[:, target_class].double().cpu())

    return torch.cat(confidence).numpy()


def select_hard_samples(
    surrogate: nn.Module,
    graphs: Sequence[Data],
    target_class: int,
    trigger_size: int,
    poison_rate: float,
    basis: PoisonBudgetBasis = "train",
) -> tuple[np.ndarray, np.ndarray, PoisonSelection]:
    """Split the training graphs into the poisoned hard samples and the rest.

    A graph is eligible when it has the target label and at least
    trigger_size nodes. The budget goes to the eligible graphs the surrogate
    is least sure of (the paper's Eq. 2), ties to the lower index.

    Args:
        surrogate: Classifier trained on clean graphs.
        graphs: Training graphs, indexed as the poison indices will be.
        target_class: Backdoor target class; only its graphs are poisoned.
        trigger_size: Node count the trigger needs.
        poison_rate: Fraction of the basis, rounded down.
        basis: "train" for the training split, "eligible" for the eligible
            graphs.

    Returns:
        (poison_idx, clean_idx, selection): sorted indices that partition
        range(len(graphs)), and the PoisonSelection record.

    Raises:
        ValueError: If the budget asks for more graphs than are eligible.
    """
    eligible = np.array([i for i, graph in enumerate(graphs) if int(graph.y.item()) == target_class and int(graph.num_nodes) >= trigger_size], dtype=np.int64)

    denominator = len(eligible) if basis == "eligible" else len(graphs)

    n_poison = int(np.floor(denominator * poison_rate))

    if n_poison > len(eligible):

        raise ValueError(f"A poison_rate of {poison_rate} on basis {basis!r} asks for {n_poison} graphs, but only {len(eligible)} of the {len(graphs)} training graphs carry the target label and can host the trigger. A clean-label attack cannot poison more; lower the rate.")

    confidence = target_confidence(surrogate, [graphs[int(i)] for i in eligible], target_class)

    order = np.lexsort((np.arange(len(eligible)), confidence))

    poison_idx = np.sort(eligible[order[:n_poison]])

    poisoned = set(poison_idx.tolist())

    clean_idx = np.array([i for i in range(len(graphs)) if i not in poisoned])

    selection = PoisonSelection(basis=basis, poison_rate=float(poison_rate), n_train_graphs=len(graphs), n_eligible=len(eligible), basis_denominator=int(denominator), requested=int(n_poison), selected=int(poison_idx.size), selected_source_ids=tuple(int(getattr(graphs[int(i)], "source_id", int(i))) for i in poison_idx), selected_train_indices=tuple(int(i) for i in poison_idx), eligible_pool="target")

    return poison_idx, clean_idx, selection


def train_trigger_model(
    surrogate_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    dpsba_params: DPSBAParams,
    ctx: BackdoorContext,
) -> ExperimentResults:
    """Train the DPSBA trigger, the rounds of the paper's Algorithm 1.

    A frozen copy of the clean surrogate picks the poisoned graphs and every
    graph's trigger nodes. Each round runs the topology phase, a surrogate
    step, the feature phase and a second surrogate step, then scores the
    trigger on the validation split; ASR 1.0 ends training, and the last
    round's trigger is deployed.

    Args:
        surrogate_model: Fresh surrogate, fitted here on the clean training
            split and then on the poisoned one.
        train_loader: The clean training split; its order defines the poison
            indices.
        val_loader: The validation split; it selects the surrogate's clean
            weights and decides the early stop.
        config: Training settings; warmup_epochs is the clean surrogate's
            budget.
        dpsba_params: DPSBA hyperparameters.
        ctx: The run's context; trigger_model, poison_idx and
            poison_selection are set.

    Returns:
        The trigger stage's ExperimentResults.
    """
    print("=== STEP 1: TRIGGER MODEL TRAINING (DPSBA) ===")

    device = torch.device(config.device)

    warmup_surrogate(surrogate_model, train_loader, config.warmup_epochs, config.lr, device, task=config.task, val_loader=val_loader, weight_decay=config.weight_decay)

    surrogate_model.eval()

    clean_val_acc = clean_test(surrogate_model, val_loader, device, task=config.task).accuracy

    placement = copy.deepcopy(surrogate_model).eval().requires_grad_(False)

    graphs = list(train_loader.dataset)

    poison_idx, clean_idx, selection = select_hard_samples(placement, graphs, dpsba_params.target_class, dpsba_params.trigger_size, dpsba_params.poison_rate, dpsba_params.poison_budget_basis)

    trigger_groups = {int(i): DPSBATrigger.select_trigger_nodes(placement, graphs[int(i)], dpsba_params.trigger_size) for i in poison_idx}

    ctx.poison_idx = poison_idx

    ctx.poison_selection = selection

    print(f"[DPSBA] clean surrogate val acc={clean_val_acc:.4f} | poisoned_graphs={len(poison_idx)}/{selection.n_train_graphs} of {selection.n_eligible} target-class graphs (budget_basis={selection.basis})")

    toponet = GraphTrojanNet(dpsba_params.max_num_nodes, layernum=dpsba_params.gtn_layernum)

    featnet = GraphTrojanNet(dpsba_params.num_features, layernum=dpsba_params.gtn_layernum)

    trigger = DPSBATrigger(toponet=toponet, featnet=featnet, placement=placement, max_num_nodes=dpsba_params.max_num_nodes, num_features=dpsba_params.num_features, topo_thrd=dpsba_params.topo_thrd, feat_activation=dpsba_params.feat_activation, trigger_size=dpsba_params.trigger_size)

    ctx.trigger_model = trigger

    trainer = build_trainer(graphs, poison_idx, clean_idx, trigger_groups, toponet, featnet, dpsba_params, device)

    results = ExperimentResults()

    test_res = None

    for round_index in range(dpsba_params.bilevel_steps):

        topo_attack, topo_anomaly = train_topology_generator(trainer, dpsba_params, surrogate_model, device)

        regenerate_topology(trainer, dpsba_params, device)

        fine_tune_surrogate(trainer, dpsba_params, surrogate_model, device)

        feat_attack, feat_anomaly = train_feature_generator(trainer, dpsba_params, surrogate_model, device)

        regenerate_features(trainer, dpsba_params, device)

        loss_surrogate = fine_tune_surrogate(trainer, dpsba_params, surrogate_model, device)

        test_res = bd_test(surrogate_model, val_loader, device, ctx, dpsba_params.target_class, task=config.task)

        results.history.log_backdoor_epoch(CleanTrainResult(avg_loss=topo_attack, accuracy=0.0), test_res)

        print(f"[DPSBA Round {round_index + 1}/{dpsba_params.bilevel_steps}] Topo attack={topo_attack:.4f} anomaly={topo_anomaly:.4f}, Feat attack={feat_attack:.4f} anomaly={feat_anomaly:.4f}, Surrogate Loss={loss_surrogate:.4f} | Clean Acc={test_res.clean_accuracy:.4f}, ASR={test_res.asr:.4f}, Clean Target Rate={test_res.clean_target_rate:.4f}, ASR N={test_res.asr_denominator}")

        if test_res.asr >= 1.0:

            print(f"[DPSBA] ASR 1.0 on the validation split: training stops after round {round_index + 1}.")

            break

    trigger._group_cache.clear()

    results.final_asr = test_res.asr

    results.surrogate_asr = results.final_asr

    results.surrogate_clean_acc = test_res.clean_accuracy

    print("=== DPSBA TRIGGER MODEL TRAINING COMPLETED ===")
    print(f"Deployed Trigger ASR (surrogate val): {results.final_asr:.4f}")

    results.experiment_protocol = {"surrogate_epochs": config.warmup_epochs, "clean_surrogate_val_accuracy": clean_val_acc, "test_used_for_training_or_selection": False}

    results.trigger_path = save_trigger(ctx, config)

    return results
