from collections.abc import Callable
import importlib
import copy

from torch_geometric.loader import DataLoader
import torch.nn as nn
import torch

from src.params.results_params import CleanTrainResult, ExperimentResults, TrainingHistory
from src.utils.node_poison_helper import build_poisoned_node_graph
from src.utils.graph_poison_helper import build_poisoned_loader
from src.params.backdoor_context_params import BackdoorContext
from src.defenses.graph.SUBSAMPLING import BatchSubsampler
from src.params.training_params import TrainingConfig
from test import bd_test, clean_test, compute_asr


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task: str = "graph",
    edge_transform: Callable | None = None,
) -> CleanTrainResult:
    """Train a model for one epoch, one cross-entropy step per batch.

    Graph task: loss and accuracy are averaged over the epoch's graphs. Node
    task: the loss is taken over each batch's train_mask nodes and averaged
    over batches, and batch.edge_weight is passed to the model, as
    test.compute_asr does.

    Args:
        model: The GNN to train; set to train mode here.
        loader: The training split: batches of graphs, or for the node task
            the graph with its masks.
        optimizer: The optimiser of model's parameters.
        device: Device each batch is moved to.
        task: "graph" or "node".
        edge_transform: Graph task only: maps a batch, before it is moved to
            device, to the edge index to train on, such as a subsampled copy
            (BatchSubsampler); None keeps the batch's edges.

    Returns:
        The epoch's mean loss and accuracy.

    Raises:
        ValueError: If edge_transform is given outside the graph task, or
            task is neither "graph" nor "node".
    """
    criterion = nn.CrossEntropyLoss()

    model.train()

    if edge_transform is not None and task != "graph":

        raise ValueError("An edge transform applies to the graph task only.")

    if task == "graph":

        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:

            if edge_transform is not None:

                batch.edge_index = edge_transform(batch)

            batch = batch.to(device)

            logits = model(batch.x, batch.edge_index, batch.batch)

            loss = criterion(logits, batch.y)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * batch.num_graphs

            correct += logits.argmax(dim=-1).eq(batch.y).sum().item()

            total += batch.num_graphs

        return CleanTrainResult(avg_loss=total_loss / total, accuracy=correct / total)

    elif task == "node":

        total_loss, total_acc, n_batches = 0.0, 0.0, 0

        for batch in loader:

            batch = batch.to(device)

            edge_weight = getattr(batch, "edge_weight", None)

            logits = model(batch.x, batch.edge_index, edge_weight=edge_weight)

            mask = batch.train_mask

            loss = criterion(logits[mask], batch.y[mask])

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            total_acc += logits[mask].argmax(dim=-1).eq(batch.y[mask]).float().mean().item()

            n_batches += 1

        n_batches = max(n_batches, 1)

        return CleanTrainResult(avg_loss=total_loss / n_batches, accuracy=total_acc / n_batches)

    else:

        raise ValueError(f"Unknown task: '{task}'. Expected 'graph' or 'node'.")


def warmup_surrogate(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    task: str = "graph",
    *,
    val_loader: DataLoader,
    weight_decay: float,
) -> None:
    """Fit a model on clean data and keep its lowest-validation-loss weights.

    A new Adam optimiser trains for epochs epochs without early stopping; the
    first epoch at the lowest validation loss is loaded back, and epochs 0
    leaves the model unchanged.

    Args:
        model: The model to fit, trained in place.
        loader: The clean training split.
        epochs: Number of epochs.
        lr: Learning rate of the optimiser.
        device: Device the batches are moved to.
        task: "graph" or "node".
        val_loader: The data whose validation loss selects the weights: the
            validation split, or on the node task a graph whose val_mask is
            read.
        weight_decay: Weight decay of the optimiser.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, best_state = float("inf"), None

    for _ in range(epochs):

        train_epoch(model, loader, optimizer, device, task=task)

        val_loss = clean_test(model, val_loader, device, task=task, split="val").avg_loss

        if val_loss < best_loss:

            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    if best_state is not None:

        model.load_state_dict(best_state)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    *,
    ctx: BackdoorContext | None = None,
    test_loader: DataLoader | None = None,
    target_class: int | None = None,
) -> ExperimentResults:
    """Train a model and keep the weights of the epoch its config selects.

    Every epoch trains once, on subsampled batches when
    config.train_subsample_ratio is set, and is measured on the validation
    split. Under config.selection_metric an epoch is selected when:

    - last_epoch: always;
    - val_loss: its validation loss is lower than every earlier one;
    - val_accuracy: its validation accuracy is at least the best so far.

    With config.early_stopping, training ends after config.patience epochs
    in a row without a selection. A victim (ctx given) is also measured on
    the test split every epoch, which takes no part in the selection.

    Args:
        model: The GNN to train, moved to config.device and trained in
            place.
        train_loader: The training split; for a victim, the poisoned one.
        val_loader: The clean validation split.
        config: The phase's training settings.
        ctx: A backdoor run's context, whose trigger is measured every epoch;
            None for a clean model.
        test_loader: The clean test split; needed with ctx.
        target_class: The label the trigger aims at; needed with ctx.

    Returns:
        The history and the model with its selected weights loaded; when no
        epoch ran, the weights stay as they were.

    Raises:
        ValueError: If config.selection_metric is unknown, or subsampling is
            set for the node task.
    """
    if config.selection_metric not in ("last_epoch", "val_loss", "val_accuracy"):

        raise ValueError(f"Unknown selection metric {config.selection_metric!r}.")

    device = torch.device(config.device)

    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    edge_transform = BatchSubsampler(config.train_subsample_ratio, config.seed) if config.train_subsample_ratio else None

    history = TrainingHistory()

    best_state: dict | None = None

    no_improve = 0

    best_val_loss = float("inf")

    for epoch in range(1, config.epochs + 1):

        train_result = train_epoch(model, train_loader, optimizer, device, task=config.task, edge_transform=edge_transform)

        val_result = clean_test(model, val_loader, device, task=config.task, split="val")

        test_result = None if ctx is None else bd_test(model, test_loader, device, ctx, target_class, task=config.task)

        history.record(train_result, val_result, test_result)

        line = f"Epoch {epoch:03d}/{config.epochs} | Train Loss: {train_result.avg_loss:.4f}  Acc: {train_result.accuracy:.4f} | Val Loss: {val_result.avg_loss:.4f}  Acc: {val_result.accuracy:.4f}"

        print(line if test_result is None else f"{line} | Test Acc: {test_result.clean_accuracy:.4f}  ASR: {test_result.asr:.4f}")

        if config.selection_metric == "last_epoch":

            improved = True

        elif config.selection_metric == "val_loss":

            improved = val_result.avg_loss < best_val_loss

        else:

            improved = val_result.accuracy >= history.best_val_acc

        if improved:

            best_val_loss = val_result.avg_loss

            best_state = {k: v.clone() for k, v in model.state_dict().items()}

            history.select(epoch, val_result)

            no_improve = 0

        else:

            no_improve += 1

        if config.early_stopping and no_improve >= config.patience:

            print(f"\nEarly stopping at epoch {epoch} (no val improvement for {config.patience} epochs).")

            break

    if best_state is not None:

        model.load_state_dict(best_state)

    return ExperimentResults(history=history, model=model)


def train_trigger_model(
    surrogate_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    trigger_train_config: TrainingConfig,
    trigger_model_params=None,
) -> tuple[ExperimentResults, BackdoorContext]:
    """Train the trigger of the attack trigger_train_config.framework names.

    Only that attack's train module is imported; its train_trigger_model
    fills a new BackdoorContext.

    Args:
        surrogate_model: The surrogate GNN the trigger is trained against.
        train_loader: The clean training split.
        val_loader: The clean validation split.
        trigger_train_config: The trigger stage's settings; framework names
            the attack.
        trigger_model_params: The attack's settings dataclass.

    Returns:
        The trigger stage's ExperimentResults, and the BackdoorContext with
        the trained trigger and what it poisons.

    Raises:
        NotImplementedError: If the framework names no attack.
        ValueError: If the attack is one of the other task, which its
            package under src.attacks names.
    """
    trigger_trainers = {"gta": "src.attacks.graph.GTA.train", "dpgba": "src.attacks.node.DPGBA.train", "gta_node": "src.attacks.node.GTA_NODE.train", "ugba": "src.attacks.node.UGBA.train", "sba": "src.attacks.graph.SBA.train", "motif": "src.attacks.graph.MOTIF.train", "trap": "src.attacks.graph.TRAP.train", "dpsba": "src.attacks.graph.DPSBA.train"}

    framework = trigger_train_config.framework

    if framework not in trigger_trainers:

        raise NotImplementedError(f"Unknown trigger training framework: '{framework}'. Valid options: {sorted(trigger_trainers)}.")

    task = trigger_trainers[framework].split(".")[2]

    if trigger_train_config.task != task:

        raise ValueError(f"--attack {framework} is a {task} attack and cannot run with --task {trigger_train_config.task}; pass --task {task}.")

    mod = importlib.import_module(trigger_trainers[framework])

    ctx = BackdoorContext()

    results = mod.train_trigger_model(surrogate_model, train_loader, val_loader, trigger_train_config, trigger_model_params, ctx)

    return results, ctx


def poison_model(
    target_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    target_class: int,
    model_train_config: TrainingConfig,
    ctx: BackdoorContext,
) -> ExperimentResults:
    """Train the victim on the poisoned training split and measure its backdoor.

    The poison set's graphs (build_poisoned_loader) or attack nodes
    (build_poisoned_node_graph) get the trigger and the label target_class.
    On the weights train_model keeps, the final ASR is measured and printed,
    with the poison budget, and the clean test accuracy is measured.

    Args:
        target_model: The freshly built victim, trained in place.
        train_loader: The clean training split.
        val_loader: The clean validation split.
        test_loader: The clean test split.
        target_class: The label of every poisoned graph or node.
        model_train_config: The victim's training settings.
        ctx: The context the trigger stage filled.

    Returns:
        The victim's ExperimentResults with final_asr and final_test_acc,
        and on the graph task poison_selection and clean_test_metrics.
    """
    task = model_train_config.task

    device = torch.device(model_train_config.device)

    print("=== STEP 2: POISONED DATASET CONSTRUCTION ===")

    if task == "graph":

        poisoned_train_loader = build_poisoned_loader(ctx, train_loader, target_class, device, model_train_config.batch_size)

    else:

        poisoned_train_loader = DataLoader([build_poisoned_node_graph(ctx, train_loader.dataset[0], target_class, device)], batch_size=1)

    print("=== STEP 3: MODEL POISONING (VICTIM TRAINING) ===")

    results = train_model(target_model, poisoned_train_loader, val_loader, model_train_config, ctx=ctx, test_loader=test_loader, target_class=target_class)

    final_asr, _ = compute_asr(target_model, test_loader, device, ctx, target_class, task=task)

    print("=== MODEL POISONING COMPLETED ===")

    print(f"Final Attack Success Rate (ASR): {final_asr:.4f}")

    results.final_asr = final_asr

    if ctx.poison_selection is not None:

        results.poison_selection = ctx.poison_selection.as_dict()

        print(f"Poison budget: basis={ctx.poison_selection.basis} requested={ctx.poison_selection.requested} selected={ctx.poison_selection.selected} poisoned={ctx.poison_selection.applied} of {ctx.poison_selection.n_train_graphs} training graphs ({ctx.poison_selection.realised_rate:.4f})")

    final_clean = clean_test(target_model, test_loader, device, task=task)

    results.final_test_acc = final_clean.accuracy

    if task == "graph":

        n_test = len(test_loader.dataset)

        results.clean_test_metrics = {"numerator": round(final_clean.accuracy * n_test), "denominator": n_test, "accuracy": final_clean.accuracy if n_test else float("nan")}

    return results
