"""Settings of the dataset, its cross-validation split and its loaders."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GNNDataConfig:
    """Which dataset is loaded, how it is split, and the loaders' batch size.

    The test split is fold fold of a stratified n_folds-fold partition, and
    the validation and training splits come from the other folds.

    Attributes:
        dataset_name: TUDataset name on the graph task, Planetoid name on the
            node task.
        data_root: Directory the datasets are downloaded to and read from.
        val_ratio: Graph task: size of the validation split as a fraction of
            the whole dataset, drawn stratified from the non-test folds.
        batch_size: Graphs per mini-batch; the node task's single graph is
            one batch.
        task: "graph" or "node".
        n_folds: Number of stratified cross-validation folds.
        fold: Zero-based index of the fold used as the test split.
        split_seed: Seed of the partition alone; the model and the trigger
            draw from --seed.
        labels_per_class: Node task: labelled training nodes drawn per class
            from the non-test folds.
        val_size: Node task: validation nodes drawn from the non-test folds.
    """

    dataset_name: str
    data_root: str
    val_ratio: float
    batch_size: int
    task: str = "graph"
    n_folds: int = 5
    fold: int = 0
    split_seed: int = 12345
    labels_per_class: int = 20
    val_size: int = 500


def get_dataloader_params(args: Any) -> GNNDataConfig:
    """Build the data settings from the flags of the same names (--dataset)."""
    return GNNDataConfig(dataset_name=args.dataset, data_root=args.data_root, val_ratio=args.val_ratio, batch_size=args.batch_size, task=args.task, n_folds=args.n_folds, fold=args.fold, split_seed=args.split_seed, labels_per_class=args.labels_per_class, val_size=args.val_size)
