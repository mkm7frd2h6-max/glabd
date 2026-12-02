"""Turn a GNNDataConfig into a dataset split and its loader."""

from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader

from src.data.data_loader import PlanetoidNodeLoader, TUGraphLoader
from src.params.data_loader_params import GNNDataConfig


def data_provider(config: GNNDataConfig, flag: str) -> tuple[Dataset, DataLoader]:
    """The flag split ("train", "val" or "test") and its DataLoader.

    The graph task reads a TUDataset, the node task the Planetoid graph; only
    the graph task's training loader shuffles.

    Raises:
        ValueError: If config.task is neither "graph" nor "node".
    """
    task = config.task

    if task == "graph":
        dataset = TUGraphLoader(
            root_path=config.data_root,
            name=config.dataset_name,
            flag=flag,
            val_ratio=config.val_ratio,
            n_folds=config.n_folds,
            fold=config.fold,
            split_seed=config.split_seed,
        )
        shuffle = flag == "train"

    elif task == "node":
        dataset = PlanetoidNodeLoader(
            root_path=config.data_root,
            name=config.dataset_name,
            flag=flag,
            n_folds=config.n_folds,
            fold=config.fold,
            split_seed=config.split_seed,
            labels_per_class=config.labels_per_class,
            val_size=config.val_size,
        )
        shuffle = False

    else:
        raise ValueError(f"Unknown task '{task}'. Choose from: graph, node.")

    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle)
    return dataset, loader
