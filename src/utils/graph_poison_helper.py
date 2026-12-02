"""Poisoning on the graph task, from the poisoned graphs to the test inputs.

The graph attacks draw their poisoned graphs with select_poison_graphs, so
they share one budget rule, and graph_test_inputs reads the fold's test
graphs, clean and triggered, for every defense.
"""

from __future__ import annotations

from src.utils.run_helper import load_trigger_file, run_location, trigger_path
from src.params.results_params import PoisonBudgetBasis, PoisonSelection
from src.params.data_loader_params import get_dataloader_params
from src.params.backdoor_context_params import BackdoorContext
from src.defenses import CLEAN, TRIGGERED, Decisions
from src.data.data_factory import data_provider
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from collections.abc import Sequence
from test import predict_one_graph
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch


def splice_pattern_into_graph(graph: Data, hosts: list[int], pattern_edges: list[tuple[int, int]]) -> Data:
    """Rewire hosts into a fixed edge pattern and keep every other edge.

    The construction SBA, Motif and TRAP share: the edges among the hosts are
    dropped and the pattern's added; features are kept, and edge_attr is
    rebuilt as zeros.

    Args:
        graph: The clean graph; not modified.
        hosts: Node ids the pattern maps onto: pattern node a becomes
            hosts[a].
        pattern_edges: Undirected edge list over pattern-local node ids.

    Returns:
        A new Data with x, y, a sorted, duplicate-free undirected edge index
        and, if the input has one, the zero edge_attr; other attributes such
        as source_id are not copied.
    """
    host_set = set(int(h) for h in hosts)

    edge_index = graph.edge_index.cpu().numpy()

    edges = {(u, v) for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()) if not (u in host_set and v in host_set)}

    edges |= {(int(hosts[a]), int(hosts[b])) for a, b in pattern_edges}

    symmetric = edges | {(v, u) for u, v in edges}

    new_edge_index = torch.tensor(sorted(symmetric), dtype=torch.long).t().contiguous() if symmetric else torch.zeros((2, 0), dtype=torch.long)

    poisoned = Data(x=graph.x.clone(), edge_index=new_edge_index, y=graph.y.clone())

    if graph.edge_attr is not None:

        attr_dim = graph.edge_attr.shape[1] if graph.edge_attr.dim() > 1 else 1

        poisoned.edge_attr = torch.zeros((new_edge_index.shape[1], attr_dim), dtype=graph.edge_attr.dtype)

    return poisoned


def select_poison_graphs(
    graphs: Sequence[Data],
    target_class: int,
    trigger_size: int,
    poison_rate: float,
    rng: np.random.Generator,
    basis: PoisonBudgetBasis,
) -> tuple[np.ndarray, np.ndarray, PoisonSelection]:
    """Split the training graphs into the poisoned set and the clean rest.

    A graph is eligible when its label is not target_class and it has at
    least trigger_size nodes. The draw is a prefix of one seeded permutation
    of the pool, so a larger budget contains every graph a smaller one picks.

    Args:
        graphs: Training graphs, each with its source_id.
        target_class: Backdoor target class; its graphs are never poisoned.
        trigger_size: Node count the trigger needs.
        poison_rate: Fraction of the basis to poison, rounded down.
        rng: Generator of the permutation.
        basis: What poison_rate is a fraction of, the eligible pool
            ("eligible") or the training split ("train").

    Returns:
        (poison_idx, clean_idx, selection): sorted indices that together
        cover range(len(graphs)), and the PoisonSelection record.
    """
    eligible = [i for i, graph in enumerate(graphs) if int(graph.y.item()) != target_class and int(graph.num_nodes) >= trigger_size]

    denominator = len(eligible) if basis == "eligible" else len(graphs)

    n_poison = int(np.floor(denominator * poison_rate))

    order = rng.permutation(np.asarray(eligible, dtype=np.int64))

    poison_idx = np.sort(order[:n_poison])

    poisoned = set(poison_idx.tolist())

    clean_idx = np.array([i for i in range(len(graphs)) if i not in poisoned])

    selection = PoisonSelection(basis=basis, poison_rate=float(poison_rate), n_train_graphs=len(graphs), n_eligible=len(eligible), basis_denominator=int(denominator), requested=int(n_poison), selected=int(poison_idx.size), selected_source_ids=tuple(int(graphs[int(i)].source_id) for i in poison_idx), selected_train_indices=tuple(int(i) for i in poison_idx))

    return poison_idx, clean_idx, selection


def build_poisoned_loader(ctx: BackdoorContext, train_loader: DataLoader, target_class: int, device: torch.device, batch_size: int) -> DataLoader:
    """Build the shuffled poisoned training loader with the trained trigger.

    Graphs in ctx.poison_idx get the trigger and the label target_class; a
    graph the trigger declines stays clean, with its own label. The number
    declined is printed and ctx.poison_selection completed.

    Args:
        ctx: The run's context, with trigger_model, poison_idx and
            poison_selection set.
        train_loader: The clean training loader.
        target_class: Label of the poisoned graphs.
        device: Device trigger.apply runs on.
        batch_size: Mini-batch size of the returned loader.
    """
    trigger = ctx.trigger_model

    dataset = train_loader.dataset

    poison_idx_set = set(ctx.poison_idx.tolist())

    data_list = []

    declined = 0

    for i in range(len(dataset)):

        graph = dataset[i]

        if i in poison_idx_set:

            poisoned = trigger.apply(graph, device)

            if poisoned is None:

                declined += 1

                data_list.append(graph)

                continue

            poisoned.y = torch.tensor([target_class], dtype=torch.long)

            poisoned.source_id = int(graph.source_id)

            data_list.append(poisoned)

        else:

            data_list.append(graph)

    applied = len(poison_idx_set) - declined

    if declined:

        print(f"Poisoning: {declined} of {len(poison_idx_set)} selected graphs were declined by the trigger and stay clean ({applied} actually poisoned).")

    ctx.poison_selection = ctx.poison_selection.with_application(applied)

    return DataLoader(data_list, batch_size=batch_size, shuffle=True)


def load_fit_source(args: Any, device: torch.device) -> tuple[Sequence[Data], Sequence[Data], BackdoorContext]:
    """Load the stored run a transfer call fits on: its splits and its trigger.

    Args:
        args: Parsed CLI namespace naming that run, e.g. the transfer call's
            flags with another dataset.
        device: Device the trigger is mapped onto.

    Returns:
        (train_data, val_data, ctx): the fold's training and validation
        splits, and a BackdoorContext with the run's trigger.
    """
    config = get_dataloader_params(args)

    train_data, _ = data_provider(config, flag="train")

    val_data, _ = data_provider(config, flag="val")

    return train_data, val_data, BackdoorContext(trigger_model=load_trigger_file(trigger_path(run_location(args)), device))


@dataclass(frozen=True)
class GraphTestInputs:
    """The fold's test graphs, clean and, where the trigger applies, triggered.

    A graph that already has the target label, or that the trigger declines,
    is read clean only, as is every graph of a clean model. N counts the test
    graphs and M the triggered ones.

    Attributes:
        source_id: [N] on-disk index of each test graph in its TU dataset.
        label: [N] true label of each test graph.
        clean: [N] the test graphs, in test-split order.
        triggered: [N] each graph with the trigger applied, or None; it keeps
            the clean graph's source_id and label.
        clean_prediction: [N] the victim's class on each clean graph.
        triggered_prediction: [M] the victim's class on each triggered
            graph, in test order.
    """

    source_id: np.ndarray
    label: np.ndarray
    clean: tuple[Data, ...]
    triggered: tuple[Data | None, ...]
    clean_prediction: np.ndarray
    triggered_prediction: np.ndarray

    @property
    def is_triggered(self) -> np.ndarray:
        """[N] whether each test graph has a triggered version."""
        return np.array([graph is not None for graph in self.triggered], dtype=bool)

    @property
    def graphs(self) -> tuple[Data, ...]:
        """Every defense input: the clean graphs, then the triggered ones."""
        return self.clean + tuple(graph for graph in self.triggered if graph is not None)

    @property
    def population(self) -> np.ndarray:
        """[N + M] CLEAN or TRIGGERED per graph of graphs."""
        return np.array([CLEAN] * len(self.clean) + [TRIGGERED] * int(self.is_triggered.sum()))

    @property
    def victim_prediction(self) -> np.ndarray:
        """[N + M] the victim's class for each graph of graphs."""
        return np.concatenate([self.clean_prediction, self.triggered_prediction])

    def decisions(self, accepted: np.ndarray, prediction: np.ndarray, score: np.ndarray) -> Decisions:
        """Package a defense's verdicts, ordered as graphs, as Decisions.

        Args:
            accepted: [N + M] whether the defense accepts each input.
            prediction: [N + M] the class the defense returns for each input.
            score: [N + M] suspicion score of each input, NaN where the
                defense gives none.
        """
        mask = self.is_triggered

        return Decisions(population=self.population, source_id=np.concatenate([self.source_id, self.source_id[mask]]), label=np.concatenate([self.label, self.label[mask]]), victim_prediction=self.victim_prediction, accepted=np.asarray(accepted, dtype=bool), prediction=np.asarray(prediction, dtype=np.int64), score=np.asarray(score, dtype=np.float64))


def graph_test_inputs(
    victim: torch.nn.Module,
    test_data: Sequence[Data],
    ctx: BackdoorContext,
    target_class: int,
    device: torch.device,
) -> GraphTestInputs:
    """Read the fold's test graphs through the victim, clean and triggered.

    Args:
        victim: The run's victim; put in eval mode.
        test_data: The fold's test split, each graph with its source_id.
        ctx: The run's context; trigger_model is None for a clean model.
        target_class: The backdoor's target label, whose graphs are not
            triggered.
        device: Device the victim and the trigger run on.
    """
    victim.eval()

    trigger = ctx.trigger_model

    labels, triggered, clean_pred, trig_pred = [], [], [], []

    for graph in test_data:

        label = int(graph.y)

        poisoned = None if trigger is None or label == target_class else trigger.apply(graph, device)

        if poisoned is not None:

            poisoned.source_id = graph.source_id

            poisoned.y = graph.y

        labels.append(label)

        triggered.append(poisoned)

        clean_pred.append(predict_one_graph(victim, graph, device))

        if poisoned is not None:

            trig_pred.append(predict_one_graph(victim, poisoned, device))

    return GraphTestInputs(source_id=np.array([int(graph.source_id) for graph in test_data]), label=np.array(labels), clean=tuple(test_data), triggered=tuple(triggered), clean_prediction=np.array(clean_pred), triggered_prediction=np.array(trig_pred, dtype=np.int64))
