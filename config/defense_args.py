import argparse


def add_defense_arguments(parser: argparse.ArgumentParser) -> None:

    defenses = ("statistical", "neural", "hybrid", "xgbd", "rs", "graphprot", "subsampling")

    parser.add_argument("--defense", choices=defenses, default=None, help="Defense read on the fold of the stored run the flags name (a test call); unset trains the run")

    parser.add_argument("--defense_seed", type=int, default=0, help="Seed of a defense's own randomness: smoothing noise, subgraph draws")

    parser.add_argument("--workers", type=int, default=1, help="Processes XGBD and GraphProt score inputs with")

    parser.add_argument("--measure_cost", action="store_true", help="Time each input through the defense and count its FLOP, instead of measuring what it detects")

    parser.add_argument("--cost_graphs", type=int, default=50, help="Clean test graphs of the fold each step is timed on under --measure_cost")

    parser.add_argument("--cost_warmup", type=int, default=3, help="Graphs each step reads under --measure_cost before the ones it times")

    parser.add_argument("--cost_seed", type=int, default=0, help="Seed of the order the clean test graphs are read in under --measure_cost")

    group = parser.add_argument_group("spectral detectors")

    group.add_argument("--grid_points", type=int, default=101, help="Points of the normalized-position grid a spectrum is read on")

    group.add_argument("--gaussian_alpha", type=float, default=0.05, help="Family-wise level of the Holm-corrected pointwise test")

    group.add_argument("--mlp_hidden_dim", type=int, default=64, help="Hidden width of the MLP")

    group.add_argument("--hybrid_hidden_dim", type=int, default=16, help="Width of the layer the fused MLP of the hybrid detector joins the spectral and the cosine hidden layers in")

    group.add_argument("--mlp_epochs", type=int, default=200, help="Training epochs of the MLP")

    group.add_argument("--mlp_learning_rate", type=float, default=1e-3, help="Adam learning rate of the MLP")

    group.add_argument("--mlp_seed", type=int, default=0, help="Seed of the MLP's weights and batches")

    group.add_argument("--calibration_fraction", type=float, default=0.3, help="Share of the fold's clean training sources held out to place the MLP's threshold")

    group.add_argument("--calibration_seed", type=int, default=0, help="Seed of the partition into fit and calibration sources")

    group.add_argument("--clean_pool_fraction", type=float, default=1.0, help="Share of the fold's clean training and validation graphs the detectors may see; their reference, positions, budget, scaler, fit and calibration sources all come from it")

    group.add_argument("--reference_fraction", type=float, default=1.0, help="Share of the clean pool the statistical reference is built from")

    group.add_argument("--mlp_fit_fraction", type=float, default=1.0, help="Share of the fit sources the MLP is fitted on")

    group.add_argument("--mlp_calibration_fraction", type=float, default=1.0, help="Share of the calibration sources the MLP's threshold is placed on")

    group.add_argument("--subset_seed", type=int, default=0, help="Seed of the permutation the shares above are prefixes of; the subsets of one seed are nested")

    group.add_argument("--fit_attacks", nargs="+", default=None, help="Attacks whose triggered pools the networks are fitted on; the run's own attack when omitted")

    group.add_argument("--transfer_from", nargs="+", default=None, help="Datasets whose runs of the same cell the networks are fitted on before the cell's own, or the statistical reference is built from; the cell alone when omitted")

    group.add_argument("--fine_tune", choices=("lower", "none"), default="lower", help="What --transfer_from trains again on the cell's fit sources: the layers that read the inputs, with the head kept, or nothing")

    group = parser.add_argument_group("hybrid")

    group.add_argument("--cosine_node_points", type=int, default=5, help="Positions each node's sorted similarities to its neighbours are read at")

    group.add_argument("--cosine_graph_points", type=int, default=21, help="Positions each of those coordinates is read at over the graph's nodes")

    group = parser.add_argument_group("XGBD")

    group.add_argument("--xgbd_calibration_graphs", type=int, default=200, help="Largest number of calibration graphs scored")

    group.add_argument("--xgbd_max_nodes", type=int, default=100, help="Graphs with more nodes are not explained and are accepted unscored")

    group.add_argument("--xgbd_device", choices=("cpu", "cuda"), default="cpu", help="Device the explanations run on; GPU processes take the visible GPUs in turn")

    group = parser.add_argument_group("randomized smoothing")

    group.add_argument("--rs_keep_probability", type=float, default=0.8, help="Probability that a node pair keeps its edge status")

    group.add_argument("--rs_samples", type=int, default=10000, help="Noisy graphs per prediction")

    group.add_argument("--rs_alpha", type=float, default=0.001, help="Level of the binomial test behind an abstention")

    group = parser.add_argument_group("GraphProt")

    group.add_argument("--graphprot_subgraphs", type=int, default=5, help="Subgraphs K per input")

    group.add_argument("--graphprot_sample_rate", type=float, default=0.2, help="Share p of the filtered nodes in a random subgraph")

    group.add_argument("--graphprot_feature_fraction", type=float, default=0.8, help="Share r of the feature dimensions TF keeps")

    group.add_argument("--graphprot_variants", nargs="+", choices=("R", "T", "TF"), default=["R", "T", "TF"], help="Sampling strategies read")

    group = parser.add_argument_group("randomized subsampling")

    group.add_argument("--train_subsample_ratio", type=float, default=0.0, help="[Defense] Train the clean model or the victim on randomized subsamples (Zhang et al., SACMAT 2021): in every batch, each graph keeps the status of this fraction of its node pairs and loses the edges among the rest. The trigger stage is unchanged. Such a run is filed under graph_subsampling_runs/; 0 trains on whole graphs")

    group.add_argument("--subsampling_ratio", type=float, default=0.1, help="Share beta of an input's node pairs a subsampled copy keeps")

    group.add_argument("--subsampling_samples", type=int, default=100, help="Subsampled copies per input")
