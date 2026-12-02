"""Dataset loaders for the graph and node tasks.

The graph task runs stratified k-fold cross-validation over the graphs, the
node task over the nodes of the Planetoid graph. A partition depends only on
the dataset, n_folds, fold and split_seed, so the separate train, val and
test loaders agree.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, TUDataset

from src.data.data_splits import (
    graph_fold_indices,
    graph_labels,
    planetoid_fold_masks,
)


def load_tu_dataset(name: str, root: str) -> TUDataset:
    """Load a TUDataset, downloaded to and cached in root.

    A labelled dataset keeps its one-hot node labels as features, and
    FRANKENSTEIN reads its continuous attributes.
    """
    return TUDataset(
        root=root, name=name, use_node_attr=name.upper() in {"FRANKENSTEIN"}
    )


def _source_graph(dataset: TUDataset, index: int) -> Data:
    """Clone a dataset graph and retain its stable on-disk source index."""
    graph = dataset[index].clone()
    graph.source_id = int(index)
    return graph


def _split_dataset_kfold(
    dataset: TUDataset,
    n_folds: int,
    fold: int,
    split_seed: int,
    val_ratio: float,
) -> tuple[list[Data], list[Data], list[Data]]:
    """Split a TUDataset into train, val and test lists by stratified k-fold.

    Fold fold is the test split; validation is a stratified draw of val_ratio
    of the whole dataset from the rest (about 9 graphs on MUTAG at 0.05), and
    the remainder is the training split.

    Raises:
        ValueError: If fold is outside [0, n_folds).
    """

    labels = graph_labels(dataset)
    pool_idx, test_idx = graph_fold_indices(labels, n_folds, fold, split_seed)

    val_fraction_of_pool = val_ratio * len(labels) / len(pool_idx)
    val_splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_fraction_of_pool, random_state=split_seed
    )
    rel_train, rel_val = next(
        val_splitter.split(np.zeros(len(pool_idx)), labels[pool_idx])
    )

    train_idx = pool_idx[rel_train]
    val_idx = pool_idx[rel_val]

    return (
        [_source_graph(dataset, int(i)) for i in train_idx],
        [_source_graph(dataset, int(i)) for i in val_idx],
        [_source_graph(dataset, int(i)) for i in test_idx],
    )


class TUGraphLoader(Dataset):
    """One split of a TUDataset, chosen by flag ("train", "val" or "test").

    It also keeps max_num_nodes, the largest node count of the whole
    dataset, which GTA and DPSBA pad their generators to.

    Args:
        root_path: Directory the dataset is downloaded to and cached in.
        name: TUDataset name, e.g. "MUTAG".
        flag: Split to return.
        val_ratio: Fraction of the dataset used for validation.
        n_folds: Number of cross-validation folds.
        fold: Zero-based fold index used as the test split.
        split_seed: Seed of the k-fold partition.
    """

    def __init__(
        self,
        root_path: str,
        name: str,
        flag: str = "train",
        val_ratio: float = 0.1,
        n_folds: int = 5,
        fold: int = 0,
        split_seed: int = 12345,
    ) -> None:
        """Load the TUDataset and keep the requested split.

        Raises:
            ValueError: If flag is not "train", "val" or "test".
        """
        raw = load_tu_dataset(name, root_path)
        train_data, val_data, test_data = _split_dataset_kfold(
            raw, n_folds, fold, split_seed, val_ratio
        )

        split_map = {"train": train_data, "val": val_data, "test": test_data}
        if flag not in split_map:
            raise ValueError(f"Invalid flag '{flag}'. Choose from: train, val, test.")

        self.graphs: list[Data] = split_map[flag]
        self.num_classes: int = raw.num_classes
        self.num_node_features: int = (
            raw.num_node_features if raw.num_node_features > 0 else 1
        )
        self.max_num_nodes: int = max(
            int(graph.num_nodes) for split in split_map.values() for graph in split
        )

    def __len__(self) -> int:
        """Number of graphs in the selected split."""
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Data:
        """Return the graph at idx within the selected split."""
        return self.graphs[idx]


class PlanetoidNodeLoader(Dataset):
    """A Planetoid graph (Cora, CiteSeer) with the fold's masks.

    Every split returns the same graph; the trainer applies the mask.

    Args:
        root_path: Directory the dataset is downloaded to and cached in.
        name: "Cora" or "CiteSeer".
        flag: Split name; only validated.
        n_folds: Number of cross-validation folds.
        fold: Zero-based fold index used as the test mask.
        split_seed: Seed of the k-fold partition.
        labels_per_class: Labelled training nodes per class.
        val_size: Validation nodes.
    """

    def __init__(
        self,
        root_path: str,
        name: str,
        flag: str = "train",
        n_folds: int = 5,
        fold: int = 0,
        split_seed: int = 12345,
        *,
        labels_per_class: int,
        val_size: int,
    ) -> None:
        """Load the Planetoid graph and install the fold's masks.

        Raises:
            ValueError: If flag is not a split name.
        """
        if flag not in ("train", "val", "test"):
            raise ValueError(f"Invalid flag '{flag}'. Choose from: train, val, test.")
        raw = Planetoid(root=root_path, name=name)
        self.graph: Data = planetoid_fold_masks(
            raw[0], n_folds, fold, split_seed, labels_per_class, val_size
        )
        self.num_classes: int = raw.num_classes
        self.num_node_features: int = raw.num_node_features

    def __len__(self) -> int:
        """Always 1: the whole split is the single host graph."""
        return 1

    def __getitem__(self, idx: int) -> Data:
        """Return the host graph, the split's only item.

        Raises:
            IndexError: If idx is not 0 or -1; this also ends an iteration
                over the split after its one graph.
        """
        if idx not in (0, -1):
            raise IndexError(f"A node split holds one graph; index {idx} is out of range.")
        return self.graph
