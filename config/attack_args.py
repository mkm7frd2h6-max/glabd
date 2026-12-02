import argparse


def add_attack_arguments(parser: argparse.ArgumentParser) -> None:

    attacks = ("none", "sba", "motif", "gta", "trap", "dpsba", "ugba", "dpgba", "gta_node")

    parser.add_argument("--attack", choices=attacks, default="none", help="Attack the run trains; 'none' trains the clean model")

    group = parser.add_argument_group("attack", "Shared by every attack.")

    group.add_argument("--target_class", type=int, default=1, help="Target label injected by the backdoor attack")

    group.add_argument("--poison_rate", type=float, default=0.1, help="Fraction of the --poison_budget_basis denominator to poison")

    group.add_argument("--poison_budget_basis", type=str, default="train", choices=["eligible", "train"], help="[graph] What --poison_rate is a fraction of. 'eligible' is the non-target training graphs large enough to host the trigger, which is what this project has always used. 'train' is the whole training split, which is how the SBA and Motif papers state their budget. Both draw from the same eligible pool; only the denominator changes, so 'train' poisons more graphs at the same rate.")

    group.add_argument("--trigger_size", type=int, default=4, help="Number of nodes in the trigger subgraph (bkd_size); for TRAP, the number of edge flips per graph")

    group.add_argument("--surrogate_model", type=str, default=None, choices=["GCN", "GAT"], help="Surrogate GNN architecture for trigger training; defaults to --model when unset. Lets the surrogate differ from the victim (--model) for transferability / sensitivity studies")

    group.add_argument("--trigger_epochs", type=int, default=300, help="Epoch budget for the trigger phase's own model fitting. Read by Motif's clean teacher and distilled shadow and by UGBA's poison-node selection encoder; GTA's generators use --gtn_epochs instead and the other frameworks ignore it")

    group.add_argument("--warmup_epochs", type=int, default=None, help="Clean-data epochs the surrogate is fit for before trigger optimisation, keeping its best-validation weights. Omitted: --epochs for GTA, TRAP and DPSBA, 0 for the node attacks (whose shadow is trained jointly with the trigger, as in their references). SBA and Motif never read it")

    group.add_argument("--stealth_weight", type=float, default=0.0, help="[GTA] Weight beta of the spectral-stealth penalty added to the trigger objective, L = L_attack + beta * L_stealth: the distance of the poisoned spectrum from its own clean counterpart. Zero disables the term entirely rather than multiplying it by zero")

    group = parser.add_argument_group("SBA")

    group.add_argument("--sba_prob", type=float, default=0.8, help="[SBA] Edge probability of the Erdos-Renyi trigger subgraph")

    group.add_argument("--sba_placement", type=str, default="deterministic", choices=["deterministic"], help="[SBA] How host nodes are chosen: uniformly at random with a seed derived from the graph, so a graph receives the same hosts whenever it is triggered. The only value; it stays a flag because it enters every run's identifier")

    group = parser.add_argument_group("Motif-Backdoor")

    group.add_argument("--motif", type=str, default="M44", choices=["M31", "M32", "M41", "M42", "M43", "M44", "M45", "M46"], help="Motif-Backdoor trigger motif; its second digit is the node count (e.g. M44 is a 4-node triangle with a tail)")

    group.add_argument("--motif_dc_num", type=int, default=10, help="Motif-Backdoor degree-centrality candidate pool size scored for host-node placement")

    group.add_argument("--motif_selection", choices=("auto",), default="auto", help="How the Motif trigger's motif is decided: the training-only graphlet census picks it, and --motif is only recorded as the requested motif")

    group.add_argument("--shadow_lr", type=float, default=None, help="Learning rate for the Motif attack-side models (teacher and distilled shadow) only; unset means they follow --lr, which is the reference setting. The victim optimiser always reads --lr, so setting this splits victim optimisation from attack-side fitting")

    group = parser.add_argument_group("GTA and DPSBA", "The trigger generators of GTA and DPSBA.")

    group.add_argument("--gtn_layernum", type=int, default=None, help="Number of layers in the trigger generator; framework-dependent default when omitted: GTA 3, DPGBA 3, GTA_NODE 3, UGBA 2 (the UGBA paper's value)")

    group.add_argument("--resample_steps", type=int, default=3, help="[GTA] Times the bilevel loop runs on the poison set, which is drawn once, as the reference's resampling draws the same set each time")

    group.add_argument("--bilevel_steps", type=int, default=4, help="[GTA, DPSBA] GTA: bilevel iterations per resample step. DPSBA: rounds of its training loop, the paper's iterations (the scripts pass 3)")

    group.add_argument("--gtn_lr", type=float, default=0.01, help="[GTA, DPSBA] Adam learning rate of the trigger generators: GTA's reference value 0.01; the scripts pass DPSBA's 0.001")

    group.add_argument("--gtn_epochs", type=int, default=20, help="[GTA] Generator (toponet/featnet) epochs per bi-level step. Only GTAParams reads this; the trigger phase's own epoch budget is --trigger_epochs")

    group.add_argument("--feat_activation", type=str, default="relu", choices=["sigmoid", "relu"], help="[GTA, DPSBA] Output activation of the feature generator: relu for GTA, as in its release, and sigmoid for DPSBA; the topology generator's output always passes through a sigmoid")

    group.add_argument("--topo_thrd", type=float, default=0.5, help="Binarisation threshold for the topology generator output")

    group.add_argument("--lambd", type=float, default=1.0, help="[GTA, DPSBA] Weight of the clean graphs' cross-entropy in the surrogate's loss on the poisoned training set")

    group.add_argument("--gta_generator_weight_decay", type=float, default=5e-4, help="[GTA] Weight decay of the generators' Adam optimisers; the reference's value")

    group.add_argument("--gta_pn_rate", type=float, default=1.0, help="[GTA] Ratio of poisoned to clean graphs the generators' loss is balanced to; the reference's pn_rate")

    group.add_argument("--gta_surrogate_epochs", type=int, default=40, help="[GTA] Epochs the surrogate trains on the poisoned set in each bilevel step, one optimiser step each; the reference's train_epochs")

    group.add_argument("--gta_surrogate_batch_size", type=int, default=16, help="[GTA] Graphs per batch of the surrogate's training in each bilevel step, which reads the poisoned and the clean graphs in separate batches as the reference does; the reference's batch_size")

    group.add_argument("--gta_surrogate_lr", type=float, default=0.01, help="[GTA] Adam learning rate of the surrogate in each bilevel step; the reference's lr")

    group.add_argument("--gta_surrogate_betas", type=float, nargs=2, default=[0.5, 0.999], help="[GTA] Adam betas of the surrogate's optimiser in each bilevel step; the reference's")

    group.add_argument("--gta_surrogate_weight_decay", type=float, default=5e-4, help="[GTA] Weight decay of the surrogate's optimiser in each bilevel step; the reference's weight_decay")

    group.add_argument("--gta_surrogate_milestones", type=int, nargs="+", default=[25, 35], help="[GTA] Epochs at which the surrogate's learning rate drops in each bilevel step; the reference's lr_decay_steps")

    group.add_argument("--gta_surrogate_gamma", type=float, default=0.1, help="[GTA] Factor of each drop of the surrogate's learning rate")

    group = parser.add_argument_group("DPSBA")

    group.add_argument("--dpsba_alpha", type=float, default=1.0, help="[DPSBA] Weight of the topology discriminator's anomaly loss in the topology generator's objective")

    group.add_argument("--dpsba_beta", type=float, default=1.0, help="[DPSBA] Weight of the feature discriminator's anomaly loss in the feature generator's objective")

    group.add_argument("--dpsba_surrogate_steps", type=int, default=40, help="[DPSBA] Epochs of each surrogate step on the poisoned training set after a generator phase, one optimiser step each; the release's train_epochs")

    group.add_argument("--dpsba_surrogate_batch_size", type=int, default=128, help="[DPSBA] Graphs per batch of a surrogate step, which reads the poisoned and the clean graphs in separate batches as the release does; the release's batch_size")

    group.add_argument("--dpsba_surrogate_lr", type=float, default=0.01, help="[DPSBA] Adam learning rate of each surrogate step; the release's lr")

    group.add_argument("--dpsba_surrogate_betas", type=float, nargs=2, default=[0.5, 0.999], help="[DPSBA] Adam betas of each surrogate step's optimiser; the release's")

    group.add_argument("--dpsba_surrogate_weight_decay", type=float, default=5e-4, help="[DPSBA] Weight decay of each surrogate step's optimiser; the release's weight_decay")

    group.add_argument("--dpsba_surrogate_milestones", type=int, nargs="+", default=[80, 120], help="[DPSBA] Steps at which a surrogate step's learning rate drops; the release's lr_decay_steps")

    group.add_argument("--dpsba_surrogate_gamma", type=float, default=0.1, help="[DPSBA] Factor of each drop of a surrogate step's learning rate")

    group.add_argument("--dpsba_discriminator_batch_size", type=int, default=128, help="[DPSBA] Graphs per batch of a discriminator's pass; the release's SIGNETbatch_size")

    group.add_argument("--dpsba_topology_discriminator_lr", type=float, default=1e-3, help="[DPSBA] Adam learning rate of the topology discriminator; the release's")

    group.add_argument("--dpsba_feature_discriminator_lr", type=float, default=1e-2, help="[DPSBA] Adam learning rate of the feature discriminator; the release's")

    group.add_argument("--dpsba_generator_weight_decay", type=float, default=5e-4, help="[DPSBA] Weight decay of the generators' Adam optimisers; the release's")

    group.add_argument("--dpsba_discriminator_weight_decay", type=float, default=5e-4, help="[DPSBA] Weight decay of the discriminators' Adam optimisers; the release's")

    group = parser.add_argument_group("node attacks", "Shared by UGBA, DPGBA and node-level GTA.")

    group.add_argument("--vs_number", type=int, default=40, help="[DPGBA/GTA_NODE/UGBA] Number of training nodes to poison (takes precedence over --vs_ratio)")

    group.add_argument("--vs_ratio", type=float, default=0.0, help="[DPGBA/GTA_NODE/UGBA] Fraction of non-target training nodes to poison (used when --vs_number=0)")

    group.add_argument("--threshold", type=float, default=0.5, help="[DPGBA/GTA_NODE/UGBA] Binarisation threshold for trigger edge weights")

    group.add_argument("--edge_weight_mode", type=str, default="binarise", choices=["binarise", "honour"], help="[node] How every model interprets trigger edge weights. 'binarise' drops zero-weight trigger edges from the graph and normalises survivors to 1.0, so GCN and GAT see the identical topology; this is the paper default. 'honour' propagates the continuous weights instead; GCN folds the weight into the degree used for its symmetric normalisation while GAT only scales the message, so a sweep that mixes the two under 'honour' compares two different operators rather than two different victims")

    group.add_argument("--trojan_epochs", type=int, default=400, help="[DPGBA/GTA_NODE/UGBA] Outer-loop epochs to train the trigger generator")

    group.add_argument("--inner", type=int, default=1, help="[DPGBA/GTA_NODE/UGBA] Inner-loop iterations per outer epoch (shadow model updates; DPGBA also updates the OOD detector)")

    group.add_argument("--outer_size", type=int, default=None, help="[DPGBA/UGBA] Unlabelled nodes sampled per outer epoch for trigger optimisation; framework-dependent default when omitted: DPGBA 4096, UGBA 512 (the UGBA paper's value)")

    group.add_argument("--weight_target", type=float, default=1.0, help="[DPGBA/UGBA] Loss weight for L_T (attack loss)")

    group.add_argument("--generator_lr", type=float, default=None, help="[UGBA, GTA_NODE] Learning rate of the trigger generator's optimiser only; unset means it follows --lr. The shadow model, UGBA's selection encoder and the victim always read --lr. The other attacks' generators do not read it")

    group = parser.add_argument_group("DPGBA")

    group.add_argument("--ood_steps", type=int, default=5, help="[DPGBA] OOD detector gradient steps per inner iteration")

    group.add_argument("--weight_targetclass", type=float, default=1.0, help="[DPGBA] Loss weight for L_E (embedding consistency loss)")

    group.add_argument("--weight_ood", type=float, default=1.0, help="[DPGBA] Loss weight for L_D (OOD detection loss)")

    group.add_argument("--rec_epochs", type=int, default=100, help="[DPGBA] Epochs to pre-train the feature autoencoder for OOD detection")

    group.add_argument("--ood_range", type=float, default=1.0, help="[DPGBA] Std multiplier that defines the in-distribution feature range for AE training")

    group.add_argument("--use_ood_loss", action=argparse.BooleanOptionalAction, default=True, help="[DPGBA] Enable/disable L_D (OOD loss). Use --no-use_ood_loss for ablation.")

    group = parser.add_argument_group("UGBA")

    group.add_argument("--homo_loss_weight", type=float, default=100.0, help="[UGBA] Loss weight for L_homo (homophily hinge that makes the trigger prune-resistant)")

    group.add_argument("--homo_boost_thrd", type=float, default=0.8, help="[UGBA] Minimum endpoint cosine similarity demanded of every surviving trigger edge")

    group.add_argument("--dis_weight", type=float, default=1.0, help="[UGBA] Weight of the normalised degree term in cluster_degree poison-node scoring; the lowest combined score wins, so raising this biases selection toward LOW-degree candidates (matches the reference implementation)")

    group.add_argument("--selection_method", type=str, default="cluster_degree", choices=["random", "cluster", "cluster_degree"], help="[UGBA] Poison-node selection heuristic: 'random' (matches the DPGBA/GTA_NODE draw), 'cluster' (closest to own embedding-cluster centre), or 'cluster_degree' (cluster distance + weighted degree)")
