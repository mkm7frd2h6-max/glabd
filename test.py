from __future__ import annotations

from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from typing import Any
import torch.nn as nn
import torch

from src.utils.run_helper import CLEAN_MODEL, VICTIM_MODEL, checkpoint_path, load_trigger_file, run_location, run_mode, trigger_path
from src.params.results_params import BackdoorTestResult, CleanTestResult
from src.params.backdoor_context_params import BackdoorContext
from src.utils.node_poison_helper import select_eval_nodes


@torch.no_grad()
def predict_one_graph(model: nn.Module, graph: Data, device: torch.device) -> int:
    """A model's predicted class for one graph, read without edge weights.

    The caller puts model in eval mode.
    """
    batch_vec = torch.zeros(graph.num_nodes, dtype=torch.long, device=device)

    logit = model(graph.x.to(device), graph.edge_index.to(device), batch_vec)

    return int(logit.argmax(dim=-1).item())


@torch.no_grad()
def clean_test(
    model: nn.Module,
    loader,
    device: torch.device,
    task: str = "graph",
    split: str = "test",
) -> CleanTestResult:
    """Measure a model's clean loss and accuracy on one split.

    Graph task: averaged over every graph of the loader. Node task: over the
    split mask's nodes, averaged over batches, reading batch.edge_weight as
    compute_asr and train.train_epoch do.

    Args:
        model: The GNN to evaluate; set to eval mode here.
        loader: The split: batches of graphs, or for the node task the graph
            with its masks.
        device: Device each batch is moved to.
        task: "graph" or "node".
        split: Node task: "val" reads val_mask, any other value test_mask.

    Returns:
        The mean cross-entropy and the accuracy.

    Raises:
        ValueError: If task is neither "graph" nor "node".
    """
    criterion = nn.CrossEntropyLoss()

    model.eval()

    if task == "graph":

        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:

            batch = batch.to(device)

            logits = model(batch.x, batch.edge_index, batch.batch)

            loss = criterion(logits, batch.y)

            total_loss += loss.item() * batch.num_graphs

            correct += logits.argmax(dim=-1).eq(batch.y).sum().item()

            total += batch.num_graphs

        return CleanTestResult(avg_loss=total_loss / total, accuracy=correct / total)

    if task == "node":

        total_loss, total_acc, n_batches = 0.0, 0.0, 0

        for batch in loader:

            batch = batch.to(device)

            edge_weight = getattr(batch, "edge_weight", None)

            logits = model(batch.x, batch.edge_index, edge_weight=edge_weight)

            mask = batch.val_mask if split == "val" else batch.test_mask

            total_loss += criterion(logits[mask], batch.y[mask]).item()

            total_acc += logits[mask].argmax(dim=-1).eq(batch.y[mask]).float().mean().item()

            n_batches += 1

        n_batches = max(1, n_batches)

        return CleanTestResult(avg_loss=total_loss / n_batches, accuracy=total_acc / n_batches)

    raise ValueError(f"Unknown task: '{task}'. Expected 'graph' or 'node'.")


def clean_diagnostics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_class: int,
    task: str,
    split: str = "test",
) -> tuple[float, dict[int, float]]:
    """Measure the trigger-free target-prediction rate and per-class recall.

    The rate is taken over every item of the split, unlike ASR, which reads
    the non-target items only, so their difference is not the trigger's lift.

    Args:
        model: The GNN to evaluate; set to eval mode here.
        loader: The split: batches of graphs, or for the node task the graph
            with its masks.
        device: Device each batch is moved to.
        target_class: The backdoor's target class.
        task: "graph" or "node".
        split: Node task: "val" reads val_mask, any other value test_mask.

    Returns:
        (clean_target_rate, per_class_accuracy): the share of items predicted
        as target_class (0.0 for an empty split), and the recall of every true
        class present, keyed by class index.
    """
    model.eval()

    total, target_preds = 0, 0

    class_correct: dict[int, int] = {}

    class_total: dict[int, int] = {}

    for batch in loader:

        batch = batch.to(device)

        if task == "graph":

            preds = model(batch.x, batch.edge_index, batch.batch).argmax(dim=-1)

            labels = batch.y

        else:

            edge_weight = getattr(batch, "edge_weight", None)

            logits = model(batch.x, batch.edge_index, edge_weight=edge_weight)

            mask = batch.val_mask if split == "val" else batch.test_mask

            preds = logits[mask].argmax(dim=-1)

            labels = batch.y[mask]

        total += labels.numel()

        target_preds += (preds == target_class).sum().item()

        for cls in labels.unique().tolist():

            cls = int(cls)

            cls_mask = labels == cls

            class_total[cls] = class_total.get(cls, 0) + cls_mask.sum().item()

            class_correct[cls] = class_correct.get(cls, 0) + (preds[cls_mask] == labels[cls_mask]).sum().item()

    per_class = {cls: class_correct.get(cls, 0) / count for cls, count in class_total.items() if count > 0}

    return (target_preds / total if total > 0 else 0.0), per_class


def compute_asr(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ctx: BackdoorContext,
    target_class: int,
    task: str = "graph",
) -> tuple[float, int]:
    """Measure the ASR of the trigger in ctx and the count it is taken over.

    Graph task: the trigger is applied to each non-target graph of
    loader.dataset, and the graphs it declines are skipped. Node task: it is
    injected at all of ctx.idx_eval at once, and the non-target ones count.

    Args:
        model: The GNN to evaluate; set to eval mode here.
        loader: The split: its dataset graph by graph on the graph task, its
            batches on the node task.
        device: Device the inputs are moved to.
        ctx: The context with trigger_model and, on the node task, idx_eval.
        target_class: The label the trigger aims at.
        task: "graph" or "node".

    Returns:
        (asr, denominator): the share of counted items predicted as
        target_class, 0.0 when none is counted, and how many were counted.

    Raises:
        RuntimeError: If ctx.idx_eval is not set on the node task.
        ValueError: If task is neither "graph" nor "node".
    """
    if task == "graph":

        trigger = ctx.trigger_model

        model.eval()

        hits, total = 0, 0

        with torch.no_grad():

            for graph in loader.dataset:

                if hasattr(graph, "y") and graph.y.item() == target_class:

                    continue

                poisoned = trigger.apply(graph, device)

                if poisoned is None:

                    continue

                hits += int(predict_one_graph(model, poisoned, device) == target_class)

                total += 1

        return (hits / total if total > 0 else 0.0), total

    if task == "node":

        actual_trigger = ctx.trigger_model

        idx_eval = ctx.idx_eval

        if idx_eval is None:

            raise RuntimeError("ctx.idx_eval is not set: the evaluation nodes were never selected, so a node attack success rate cannot be measured.")

        model.eval()

        hits, total = 0, 0

        with torch.no_grad():

            for batch in loader:

                batch = batch.to(device)

                p_x, p_ei, p_ew = actual_trigger.inject(batch.x, batch.edge_index, idx_eval, device)

                p_x = p_x.to(device)

                p_ei = p_ei.to(device)

                if p_ew is not None:

                    p_ew = p_ew.to(device)

                logits = model(p_x, p_ei, edge_weight=p_ew)

                idx_attack_dev = idx_eval.to(device)

                true_labels = batch.y[idx_attack_dev]

                flip_mask = true_labels != target_class

                flip_idx = idx_attack_dev[flip_mask]

                if flip_idx.numel() == 0:

                    continue

                preds = logits[flip_idx].argmax(dim=-1)

                hits += (preds == target_class).sum().item()

                total += flip_idx.numel()

        return (hits / total if total > 0 else 0.0), total

    raise ValueError(f"No attack success rate is defined for task {task!r}.")


@torch.no_grad()
def bd_test(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ctx: BackdoorContext,
    target_class: int,
    task: str = "graph",
    split: str = "test",
) -> BackdoorTestResult:
    """Measure a backdoored model's clean accuracy, ASR and its diagnostics.

    The diagnostics (clean_target_rate, asr_denominator, per_class_accuracy)
    tell a working backdoor from a victim collapsed onto the target class,
    which also scores a perfect ASR.

    Args:
        model: The GNN to evaluate.
        loader: The split: batches of graphs, or for the node task the graph
            with its masks.
        device: Device the inputs are moved to.
        ctx: The context with the trigger and, on the node task, the
            evaluation nodes.
        target_class: The label the trigger aims at.
        task: "graph" or "node".
        split: Node task: the mask of the clean metrics, "test" or "val";
            ASR always reads ctx.idx_eval.

    Raises:
        ValueError: If task is neither "graph" nor "node".
    """
    result = clean_test(model, loader, device, task=task, split=split)

    if task == "graph":

        clean_target_rate, per_class_accuracy = clean_diagnostics(model, loader, device, target_class, task)

        asr, asr_denominator = compute_asr(model, loader, device, ctx, target_class, task=task)

    else:

        asr, asr_denominator = compute_asr(model, loader, device, ctx, target_class, task=task)

        clean_target_rate, per_class_accuracy = clean_diagnostics(model, loader, device, target_class, task, split=split)

    return BackdoorTestResult(avg_loss=result.avg_loss, clean_accuracy=result.accuracy, asr=asr, clean_target_rate=clean_target_rate, asr_denominator=asr_denominator, per_class_accuracy=per_class_accuracy)


def test_pretrained_trigger(
    target_model: nn.Module,
    loader,
    device: torch.device,
    ctx: BackdoorContext,
    target_class: int,
    task: str = "graph",
) -> None:
    """Print a stored run's clean test accuracy and, with a trigger, its ASR.

    What main.py --test runs; nothing is written. A clean run has no trigger,
    so only its accuracy is printed.

    Args:
        target_model: The run's model, loaded from its checkpoint.
        loader: The fold's test split.
        device: Device the inputs are moved to.
        ctx: The run's context from load_test_context.
        target_class: The label the trigger aims at.
        task: "graph" or "node".
    """
    result = clean_test(target_model, loader, device, task=task, split="test")

    asr = None if ctx.trigger_model is None else compute_asr(target_model, loader, device, ctx, target_class, task=task)[0]

    print("\n" + "=" * 50)
    print("CLEAN TEST RESULTS" if asr is None else "BACKDOOR TEST RESULTS")
    print("=" * 50)
    print(f"  Clean Test Accuracy : {result.accuracy:.4f}")

    if asr is not None:

        print(f"  ASR                 : {asr:.4f}")

    print("=" * 50)


def load_test_context(args: Any, test_loader: DataLoader, device: torch.device) -> tuple[BackdoorContext, str]:
    """Load the stored run a test call reads: its context and its model's path.

    The run is the one the call's flags name. A backdoor run's context holds
    its trigger, loaded onto device, and on the node task the non-target test
    nodes; a clean run's is empty. The model's path is printed.

    Args:
        args: Parsed CLI namespace of a --test or --defense call.
        test_loader: The fold's test split; on the node task its graph gives
            the evaluation nodes.
        device: Device the trigger is loaded onto.

    Returns:
        The context, and the path of the clean model's state dict for an
        --attack none run or of the victim's otherwise.

    Raises:
        FileNotFoundError: If the run's weights or, for a backdoor run, its
            trigger are not stored, which --save_model writes.
    """
    run_id = run_location(args)

    clean = run_mode(args) == "clean"

    checkpoint = checkpoint_path(run_id, CLEAN_MODEL if clean else VICTIM_MODEL)

    for stored in (checkpoint,) if clean else (checkpoint, trigger_path(run_id)):

        if not stored.exists():

            raise FileNotFoundError(f"{run_id} holds no {stored.name}: the run was trained without --save_model. Train it again with --save_model and --force_rerun.")

    model = str(checkpoint)

    print(f"Checkpoint   : {model}")

    if clean:

        return BackdoorContext(), model

    ctx = BackdoorContext(trigger_model=load_trigger_file(trigger_path(run_id), device))

    if args.task == "node":

        ctx.idx_eval = select_eval_nodes(next(iter(test_loader)), args.target_class)

    return ctx, model
