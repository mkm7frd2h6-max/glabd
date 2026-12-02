import argparse

from config.defense_args import add_defense_arguments
from config.attack_args import add_attack_arguments


def args_parser(argv: list[str] | None = None) -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Backdoor attacks on GNNs and their defenses, one cell per call")

    parser.add_argument("--task", type=str, default="graph", choices=["graph", "node"], help="GNN task: graph (graph classification) or node (node classification)")

    parser.add_argument("--dataset", type=str, default="MUTAG", help="Dataset name. graph→TUDataset (AIDS/MUTAG/NCI1/PROTEINS/ENZYMES/FRANKENSTEIN). node→Planetoid (Cora/CiteSeer)")

    parser.add_argument("--data_root", type=str, default="./datasets", help="Root directory to download/store datasets")

    parser.add_argument("--model", type=str, default="GCN", choices=["GCN", "GAT"], help="GNN model architecture (clean / surrogate model)")

    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden layer dimension of the GNN classifiers (victim and surrogate). The node-attack trigger generator is as wide as the node features, as in the reference, and does not read this")

    parser.add_argument("--num_layers", type=int, default=2, help="Number of GNN layers")

    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate")

    parser.add_argument("--epochs", type=int, default=300, help="Number of victim training epochs")

    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for DataLoader")

    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")

    parser.add_argument("--weight_decay", type=float, default=5e-4, help="L2 weight decay")

    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience (epochs without val improvement)")

    parser.add_argument("--disable_early_stopping", action="store_true", help="Run the full epoch budget while retaining validation checkpoint selection")

    parser.add_argument("--val_ratio", type=float, default=0.05, help="Fraction of data used for validation (rest goes to test)")

    parser.add_argument("--selection_metric", choices=("val_accuracy", "val_loss", "last_epoch"), default="val_loss", help="Which epoch's weights the trained model keeps: the one with the lowest validation loss, the last one to reach the highest validation accuracy, or, under 'last_epoch', the last of the epoch budget, with no early stopping; the validation split is then recorded but takes no part in the choice")

    parser.add_argument("--graph_pooling", choices=("mean", "sum"), default="sum", help="[graph] Readout over node embeddings, of the victim and the surrogate; only GCN implements 'sum', the other backbones need 'mean'")

    parser.add_argument("--n_folds", type=int, default=5, help="Number of stratified cross-validation folds, over the graphs (graph task) or the nodes (node task)")

    parser.add_argument("--fold", type=int, default=0, help="Zero-based fold index used as the test split; run one job per fold")

    parser.add_argument("--split_seed", type=int, default=12345, help="Seed controlling the data partition only. Hold fixed and vary --fold so the reported std is data-partition variance, not init variance")

    parser.add_argument("--labels_per_class", type=int, default=20, help="[node] Labelled training nodes per class drawn from a fold's pool, the label budget of the public Planetoid split")

    parser.add_argument("--val_size", type=int, default=500, help="[node] Validation nodes drawn from a fold's pool")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for model/trigger initialisation and poison-set draw (see --split_seed for the data partition)")

    parser.add_argument("--deterministic", action="store_true", help="Run under torch.use_deterministic_algorithms(True), so the same command on the same machine and library versions repeats bit for bit. An operation with no deterministic implementation raises instead of falling back. Off unless passed; every script line passes it")

    parser.add_argument("--device", type=str, default=None, help="Device: cuda / cpu (auto-selected if not set)")

    parser.add_argument("--save_model", action="store_true", help="Save the best model's weights, and the trigger, in the run directory")

    parser.add_argument("--force_rerun", action="store_true", help="Recompute a run even when a complete result file already exists for its configuration")

    parser.add_argument("--min_valid_epochs", type=int, default=5, help="Minimum recorded epochs for an existing result to count as complete; shorter files are treated as aborted and re-run")

    parser.add_argument("--experiment_tag", type=str, default=None, help="Suffix appended to the run's directory name, which files a variant of a cell beside the run without one; recorded in the config snapshot")

    parser.add_argument("--test", action="store_true", help="Score the saved trigger on the saved victim of the run the flags name; for an --attack none run, print the saved clean model's test accuracy")

    add_attack_arguments(parser)

    add_defense_arguments(parser)

    return parser.parse_args(argv)
