"""GTA trigger training: the reference's resample x bilevel loop."""

from __future__ import annotations

from torch_geometric.utils import to_dense_adj
from torch_geometric.loader import DataLoader
import torch.nn as nn
import numpy as np
import torch

from src.attacks.graph.GTA.bilevel_optimization import build_trainer, clean_reference, regenerate_poisoned, train_feature_generator, train_surrogate_on_poisoned, train_topology_generator
from src.params.results_params import CleanTrainResult, ExperimentResults
from src.attacks.graph.GTA.trigger_generator import GraphTrojanNet
from src.params.backdoor_context_params import BackdoorContext
from src.utils.graph_poison_helper import select_poison_graphs
from src.attacks.graph.GTA.trigger import GTACombinedTrigger
from src.params.training_params import TrainingConfig
from src.utils.results_helper import save_trigger
from src.params.attack_params import GTAParams
from train import warmup_surrogate
from test import bd_test


def train_trigger_model(
    surrogate_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    gta_params: GTAParams,
    ctx: BackdoorContext,
) -> ExperimentResults:
    """Train the GTA trigger on a poison set drawn once.

    After the surrogate's clean warm-up, each bilevel step trains the
    topology and the feature generator, writes the poisoned graphs and
    trains the surrogate on them, then scores the trigger on the validation
    split. A step at 100% ASR ends its resample step, as in the reference;
    the last step's trigger is deployed.

    Args:
        surrogate_model: Surrogate GNN classifier.
        train_loader: The clean training split.
        val_loader: The validation split, on which ASR is measured.
        config: Training settings, with seed and device.
        gta_params: GTA hyperparameters.
        ctx: The run's context, filled in place.

    Returns:
        The trigger stage's ExperimentResults.
    """
    print("=== STEP 1: TRIGGER MODEL TRAINING (GTA) ===")

    device = torch.device(config.device)

    warmup_surrogate(surrogate_model, train_loader, config.warmup_epochs, config.lr, device, task=config.task, val_loader=val_loader, weight_decay=config.weight_decay)

    surrogate_model.eval()

    dataset = train_loader.dataset

    graphs = [dataset[i] for i in range(len(dataset))]

    poison_idx, clean_idx, ctx.poison_selection = select_poison_graphs(graphs, gta_params.target_class, gta_params.trigger_size, gta_params.poison_rate, np.random.default_rng(config.seed), gta_params.poison_budget_basis)

    toponet = GraphTrojanNet(gta_params.max_num_nodes, layernum=gta_params.gtn_layernum)

    featnet = GraphTrojanNet(gta_params.num_features, layernum=gta_params.gtn_layernum)

    stealth_reference = None

    if gta_params.stealth_weight > 0:

        stealth_reference = clean_reference([to_dense_adj(graph.edge_index, max_num_nodes=graph.num_nodes).squeeze(0) for graph in graphs])

        print(f"[GTA] spectral stealth: beta={gta_params.stealth_weight} clean reference from {stealth_reference.n_graphs} training graphs over {int(stealth_reference.columns.numel())} grid positions")

    results = ExperimentResults()

    test_res = None

    for resample_step in range(gta_params.resample_steps):

        trainer = build_trainer(graphs, poison_idx, clean_idx, toponet, featnet, gta_params, config.seed, stealth_reference)

        ctx.poison_idx = trainer.poison_idx

        for bilevel_step in range(gta_params.bilevel_steps):

            loss_topo = train_topology_generator(trainer, gta_params, surrogate_model, device)

            loss_feat = train_feature_generator(trainer, gta_params, surrogate_model, device)

            regenerate_poisoned(trainer, gta_params, device)

            loss_surrogate = train_surrogate_on_poisoned(trainer, gta_params, surrogate_model, device)

            ctx.trigger_model = GTACombinedTrigger(toponet=trainer.toponet, featnet=trainer.featnet, max_num_nodes=trainer.max_num_nodes, num_features=trainer.num_features, topo_thrd=gta_params.topo_thrd, feat_activation=gta_params.feat_activation, trigger_size=gta_params.trigger_size, seed=config.seed)

            surrogate_model.to(device)

            test_res = bd_test(surrogate_model, val_loader, device, ctx, gta_params.target_class, task=config.task)

            results.history.log_backdoor_epoch(CleanTrainResult(avg_loss=float(loss_topo), accuracy=0.0), test_res)

            print(f"[GTA Resample {resample_step + 1}/{gta_params.resample_steps} | Bilevel {bilevel_step + 1}/{gta_params.bilevel_steps}] Topo Loss={loss_topo:.4f}, Feat Loss={loss_feat:.4f}, Surrogate Loss={loss_surrogate:.4f} | Clean Acc={test_res.clean_accuracy:.4f}, ASR={test_res.asr:.4f}, Clean Target Rate={test_res.clean_target_rate:.4f}, ASR N={test_res.asr_denominator}, Per-Class Acc={test_res.per_class_accuracy}")

            if test_res.asr >= 1.0:

                print(f"[GTA] ASR 1.0 on the validation split: resample step {resample_step + 1} ends after bilevel step {bilevel_step + 1}.")

                break

    print("=== GTA TRIGGER MODEL TRAINING COMPLETED ===")
    print(f"Deployed Trigger ASR (surrogate val): {test_res.asr:.4f}")

    results.final_asr = test_res.asr

    results.surrogate_asr = test_res.asr

    results.surrogate_clean_acc = test_res.clean_accuracy

    results.trigger_path = save_trigger(ctx, config)

    return results
