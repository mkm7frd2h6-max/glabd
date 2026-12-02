"""The fold partitions a victim is trained and judged under.

data_loader builds the splits from them, and the summary reuses them, so it
reads the exact split a run was trained on.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch_geometric.data import Data


def graph_fold_indices(
    labels: np.ndarray,
    n_folds: int,
    fold: int,
    split_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The training-pool and test indices of a stratified k-fold partition.

    The indices are positions in the dataset's on-disk order, so they
    identify a graph across runs.

    Raises:
        ValueError: If fold is outside [0, n_folds).
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold ({fold}) must lie in [0, n_folds={n_folds}).")
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    pool_idx, test_idx = list(splitter.split(np.zeros(len(labels)), labels))[fold]
    return pool_idx, test_idx


def graph_labels(dataset) -> np.ndarray:
    """[N] label of every graph of a TU dataset, in on-disk order."""
    return np.array([int(dataset[i].y) for i in range(len(dataset))])


def planetoid_fold_masks(
    graph: Data,
    n_folds: int,
    fold: int,
    split_seed: int,
    labels_per_class: int,
    val_size: int,
) -> Data:
    """A clone of a Planetoid graph with stratified k-fold masks.

    Fold fold over all nodes is the test mask. From the rest,
    labels_per_class training nodes per class and val_size validation nodes
    are drawn, stratified; at 20 and 500 this keeps the public split's label
    budget. The other nodes stay unmasked: they are the unlabelled pool of
    the DPGBA and UGBA outer loops.

    Raises:
        ValueError: If fold is outside [0, n_folds).
    """
    out = graph.clone()
    labels = graph.y.cpu().numpy()
    num_nodes = labels.shape[0]

    pool_idx, test_idx = graph_fold_indices(labels, n_folds, fold, split_seed)

    rng = np.random.RandomState(split_seed)
    train_idx: list[int] = []
    for label in np.unique(labels):
        candidates = pool_idx[labels[pool_idx] == label]
        take = min(labels_per_class, len(candidates))
        train_idx.extend(rng.choice(candidates, size=take, replace=False).tolist())
    train_idx_arr = np.array(train_idx, dtype=np.int64)

    remaining = np.setdiff1d(pool_idx, train_idx_arr, assume_unique=False)
    val_count = min(val_size, len(remaining))
    if val_count < len(remaining):
        val_splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=val_count, random_state=split_seed
        )
        _, rel_val = next(
            val_splitter.split(np.zeros(len(remaining)), labels[remaining])
        )
        val_idx = remaining[rel_val]
    else:
        val_idx = remaining

    for name, idx in (
        ("train_mask", train_idx_arr),
        ("val_mask", val_idx),
        ("test_mask", test_idx),
    ):
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[torch.from_numpy(np.asarray(idx, dtype=np.int64))] = True
        setattr(out, name, mask)

    return out
