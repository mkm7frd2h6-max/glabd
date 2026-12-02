"""Settings of each attack's trigger, one frozen dataclass per attack.

get_attack_params sets every field from its flag or from the data, so the
defaults here apply only to a direct construction; an omitted --gtn_layernum
or --outer_size gives the attack's own default. The settings are recorded
under trigger_params in the run's config snapshot.
"""

from src.params.results_params import PoisonBudgetBasis
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class GTAParams:
    """Settings of the GTA trigger generators and their bilevel schedule.

    The poison set is drawn once; each of resample_steps steps runs
    bilevel_steps alternations of generator and surrogate training. The
    fields from generator_weight_decay on default to the reference's values
    (zhaohan-xi/GraphBackdoor) through the --gta_* flags.

    Attributes:
        max_num_nodes: Padding size of the generators, the dataset's largest
            node count; larger graphs are declined.
        num_features: Width of the node features.
        gtn_layernum: Layers of each generator.
        trigger_size: Nodes of a graph's trigger region; smaller graphs are
            not poisoned.
        resample_steps: Times the bilevel loop runs on the poison set.
        bilevel_steps: Alternations per resample step.
        gtn_lr: Adam learning rate of the generators.
        gtn_epochs: Epochs each generator trains per alternation.
        feat_activation: Output activation of the feature generator, "relu"
            or "sigmoid".
        topo_thrd: Threshold binarising the topology generator's output.
        lambd: Weight of the clean graphs' cross-entropy in the surrogate's
            loss.
        target_class: Label the backdoor aims at.
        poison_rate: Fraction of the poison_budget_basis to poison.
        poison_budget_basis: What poison_rate is a fraction of, "eligible"
            or "train".
        stealth_weight: Weight beta of the spectral-stealth penalty on the
            topology generator; 0 drops the term.
        generator_weight_decay: Weight decay of the generators' optimisers.
        pn_rate: Ratio of poisoned to clean graphs the generators' loss is
            balanced to.
        surrogate_epochs: Surrogate epochs per bilevel step, one optimiser
            step each.
        surrogate_batch_size: Graphs per surrogate batch; poisoned and clean
            graphs are batched apart.
        surrogate_lr: Adam learning rate of the surrogate.
        surrogate_betas: Adam betas of the surrogate.
        surrogate_weight_decay: Weight decay of the surrogate.
        surrogate_milestones: Epochs at which the surrogate's learning rate
            drops.
        surrogate_gamma: Factor of each drop.
    """

    max_num_nodes: int = 0
    num_features: int = 0
    gtn_layernum: int = 3
    trigger_size: int = 3
    resample_steps: int = 3
    bilevel_steps: int = 4
    gtn_lr: float = 0.01
    gtn_epochs: int = 20
    feat_activation: str = "relu"
    topo_thrd: float = 0.5
    lambd: float = 1.0
    target_class: int = 0
    poison_rate: float = 0.1
    poison_budget_basis: PoisonBudgetBasis = "eligible"
    stealth_weight: float = 0.0
    generator_weight_decay: float = 5e-4
    pn_rate: float = 1.0
    surrogate_epochs: int = 40
    surrogate_batch_size: int = 16
    surrogate_lr: float = 0.01
    surrogate_betas: tuple[float, float] = (0.5, 0.999)
    surrogate_weight_decay: float = 5e-4
    surrogate_milestones: tuple[int, ...] = (25, 35)
    surrogate_gamma: float = 0.1


@dataclass(frozen=True)
class DPGBAParams:
    """Settings of the DPGBA trigger generator and its bilevel schedule.

    Each outer epoch takes inner shadow-model updates, each followed by
    ood_steps OOD-detector steps, then one generator step on
    weight_target * L_T + weight_targetclass * L_E (+ weight_ood * L_D).

    Attributes:
        num_features: Width of the node features, the generator's input and
            output width.
        trigger_size: Generated trigger nodes attached to each poisoned node.
        layernum: Layers of the trigger generator.
        vs_number: Training nodes to poison; wins over vs_ratio when
            positive.
        vs_ratio: Fraction of the non-target training nodes to poison, used
            when vs_number is 0.
        threshold: Threshold binarising the trigger edge weights.
        trojan_epochs: Outer epochs of trigger training.
        inner: Shadow-model updates per outer epoch.
        ood_steps: OOD-detector steps after each shadow-model update.
        outer_size: Unlabelled nodes sampled per outer epoch for the
            generator step.
        weight_target: Weight of the attack loss L_T towards target_class.
        weight_targetclass: Weight of the loss L_E pulling the embeddings
            towards the target class's.
        weight_ood: Weight of the loss L_D keeping the OOD detector from
            flagging the trigger features.
        rec_epochs: Pre-training epochs of the feature autoencoder.
        ood_range: Nodes whose reconstruction error is below the mean plus
            ood_range standard deviations are the in-distribution reference.
        use_ood_loss: Whether L_D enters the generator's loss.
        target_class: Label the backdoor aims at.
    """

    num_features: int = 0
    trigger_size: int = 3
    layernum: int = 3
    vs_number: int = 40
    vs_ratio: float = 0.0
    threshold: float = 0.5
    trojan_epochs: int = 400
    inner: int = 1
    ood_steps: int = 5
    outer_size: int = 4096
    weight_target: float = 1.0
    weight_targetclass: float = 1.0
    weight_ood: float = 1.0
    rec_epochs: int = 100
    ood_range: float = 1.0
    use_ood_loss: bool = True
    target_class: int = 0


@dataclass(frozen=True)
class GTANodeParams:
    """Settings of the GTA_NODE trigger generator, the NLL-only node baseline.

    Attributes:
        num_features: Width of the node features, the generator's input and
            output width.
        trigger_size: Generated trigger nodes attached to each poisoned node.
        layernum: Layers of the trigger generator.
        vs_number: Training nodes to poison; wins over vs_ratio when
            positive.
        vs_ratio: Fraction of the non-target training nodes to poison, used
            when vs_number is 0.
        threshold: Threshold binarising the trigger edge weights.
        trojan_epochs: Outer epochs of trigger training.
        inner: Shadow-model updates per outer epoch.
        target_class: Label the backdoor aims at.
        generator_lr: Learning rate of the generator alone; None follows
            --lr, which the shadow model always reads.
    """

    num_features: int = 0
    trigger_size: int = 3
    layernum: int = 3
    vs_number: int = 40
    vs_ratio: float = 0.0
    threshold: float = 0.5
    trojan_epochs: int = 400
    inner: int = 1
    target_class: int = 0
    generator_lr: float | None = None


@dataclass(frozen=True)
class UGBAParams:
    """Settings of the UGBA trigger generator and its poison-node selection.

    Each outer epoch takes inner shadow-model updates, then one generator
    step on weight_target * L_T + homo_loss_weight * L_homo. layernum and
    outer_size default to the reference's values (Dai et al., WWW 2023).

    Attributes:
        num_features: Width of the node features, the generator's input and
            output width.
        trigger_size: Generated trigger nodes attached to each poisoned node.
        layernum: Layers of the trigger generator.
        vs_number: Training nodes to poison; wins over vs_ratio when
            positive.
        vs_ratio: Fraction of the non-target training nodes to poison, used
            when vs_number is 0.
        threshold: Threshold binarising the trigger edge weights.
        trojan_epochs: Outer epochs of trigger training.
        inner: Shadow-model updates per outer epoch.
        outer_size: Unlabelled nodes sampled per outer epoch for the
            generator step.
        weight_target: Weight of the attack loss L_T.
        homo_loss_weight: Weight of the homophily loss L_homo; 0 drops it.
        homo_boost_thrd: Endpoint cosine similarity L_homo demands of each
            surviving trigger edge, so similarity pruning keeps it.
        dis_weight: Weight of the normalised degree in "cluster_degree"
            scoring; the lowest score wins, so more weight favours low
            degrees.
        selection_method: How the poisoned nodes are chosen: "random",
            "cluster" (closest to their embedding cluster's centre) or
            "cluster_degree" (that distance plus the degree term).
        target_class: Label the backdoor aims at.
        generator_lr: Learning rate of the generator alone; None follows
            --lr, which the shadow model and the selection encoder read.
    """

    num_features: int = 0
    trigger_size: int = 3
    layernum: int = 2
    vs_number: int = 40
    vs_ratio: float = 0.0
    threshold: float = 0.5
    trojan_epochs: int = 400
    inner: int = 1
    outer_size: int = 512
    weight_target: float = 1.0
    homo_loss_weight: float = 100.0
    homo_boost_thrd: float = 0.8
    dis_weight: float = 1.0
    selection_method: str = "cluster_degree"
    target_class: int = 0
    generator_lr: float | None = None


@dataclass(frozen=True)
class SBAParams:
    """Settings of the static Subgraph-Based Backdoor Attack (SBA).

    The trigger is one fixed Erdos-Renyi subgraph spliced onto host nodes of
    each poisoned graph; nothing is learned.

    Attributes:
        trigger_size: Nodes of the trigger subgraph; smaller graphs are not
            poisoned.
        prob: Edge probability of the Erdos-Renyi subgraph.
        target_class: Label the backdoor aims at.
        poison_rate: Fraction of the poison_budget_basis to poison.
        poison_budget_basis: What poison_rate is a fraction of, "eligible"
            or "train".
        seed: Seed of the subgraph and of the host draws, which add a hash
            of each graph.
    """

    trigger_size: int = 4
    prob: float = 0.5
    target_class: int = 0
    poison_rate: float = 0.1
    poison_budget_basis: PoisonBudgetBasis = "eligible"
    seed: int = 0


@dataclass(frozen=True)
class MotifParams:
    """Settings of the Motif-Backdoor attack (Motif-DC-B variant).

    The trigger is a fixed motif spliced onto the most important of the
    highest-degree nodes; nothing is learned.

    Attributes:
        motif: The requested motif, e.g. "M44"; only recorded.
        trigger_size: Node count of motif, its second character; the run
            uses the node count of the motif the census picks.
        dc_num: Highest-degree candidates the hosts are picked from; at
            least 4.
        target_class: Label the backdoor aims at.
        poison_rate: Fraction of the poison_budget_basis to poison.
        poison_budget_basis: What poison_rate is a fraction of, "eligible"
            or "train".
        motif_selection: Always "auto": the training-only graphlet census
            picks the motif.
    """

    motif: str = "M44"
    trigger_size: int = 4
    dc_num: int = 10
    target_class: int = 0
    poison_rate: float = 0.1
    poison_budget_basis: PoisonBudgetBasis = "eligible"
    motif_selection: str = "auto"


@dataclass(frozen=True)
class TRAPParams:
    """Settings of the TRAP attack.

    The trigger of a graph is a set of edge flips chosen by a surrogate's
    gradient; there is no pattern and no generator.

    Attributes:
        trigger_size: Edge flips per graph; also the fewest nodes a graph
            needs to be poisoned, as for SBA and Motif.
        target_class: Label the backdoor aims at.
        poison_rate: Fraction of the poison_budget_basis to poison.
        poison_budget_basis: What poison_rate is a fraction of, "eligible"
            or "train".
    """

    trigger_size: int = 4
    target_class: int = 0
    poison_rate: float = 0.1
    poison_budget_basis: PoisonBudgetBasis = "eligible"


@dataclass(frozen=True)
class DPSBAParams:
    """Settings of the DPSBA trigger generators and their schedule.

    The generator fields come from GTA's flags, whose defaults are GTA's; the
    scripts pass DPSBA's values. The poisoned graphs are the target-class
    training graphs the clean surrogate is least sure of, labels kept. The
    fields from surrogate_batch_size on default to the release's values
    (TheCoderOfs/DPSBA) through the --dpsba_* flags.

    Attributes:
        max_num_nodes: Padding size of the generators, the dataset's largest
            node count; larger graphs are declined.
        num_features: Width of the node features.
        gtn_layernum: Layers of each generator.
        trigger_size: Trigger nodes of a poisoned graph, chosen with the
            clean surrogate.
        bilevel_steps: Rounds of the training loop (the paper's Algorithm 1).
        gtn_lr: Adam learning rate of the generators.
        gtn_epochs: Epochs of each generator phase.
        feat_activation: Output activation of the feature generator.
        topo_thrd: Threshold binarising the topology generator's output.
        lambd: Weight of the clean graphs' cross-entropy in each surrogate
            step.
        anomaly_weight_topo: Weight alpha of the topology discriminator's
            loss in the topology phase.
        anomaly_weight_feat: Weight beta of the feature discriminator's loss
            in the feature phase.
        surrogate_steps: Epochs of each surrogate step, one optimiser step
            each.
        target_class: Label the backdoor aims at.
        poison_rate: Fraction of the poison_budget_basis to poison.
        poison_budget_basis: What poison_rate is a fraction of, "eligible"
            or "train".
        surrogate_batch_size: Graphs per surrogate batch; poisoned and clean
            graphs are batched apart.
        discriminator_batch_size: Graphs per batch of a discriminator's pass.
        topology_discriminator_lr: Adam learning rate of the topology
            discriminator.
        feature_discriminator_lr: Adam learning rate of the feature
            discriminator.
        generator_weight_decay: Weight decay of the generators' optimisers.
        discriminator_weight_decay: Weight decay of the discriminators'
            optimisers.
        surrogate_lr: Adam learning rate of the surrogate step.
        surrogate_betas: Adam betas of the surrogate step.
        surrogate_weight_decay: Weight decay of the surrogate step.
        surrogate_milestones: Steps at which its learning rate drops.
        surrogate_gamma: Factor of each drop.
    """

    max_num_nodes: int = 0
    num_features: int = 0
    gtn_layernum: int = 3
    trigger_size: int = 4
    bilevel_steps: int = 3
    gtn_lr: float = 0.001
    gtn_epochs: int = 20
    feat_activation: str = "sigmoid"
    topo_thrd: float = 0.5
    lambd: float = 1.0
    anomaly_weight_topo: float = 1.0
    anomaly_weight_feat: float = 1.0
    surrogate_steps: int = 40
    target_class: int = 0
    poison_rate: float = 0.1
    poison_budget_basis: PoisonBudgetBasis = "train"
    surrogate_batch_size: int = 128
    discriminator_batch_size: int = 128
    topology_discriminator_lr: float = 1e-3
    feature_discriminator_lr: float = 1e-2
    generator_weight_decay: float = 5e-4
    discriminator_weight_decay: float = 5e-4
    surrogate_lr: float = 0.01
    surrogate_betas: tuple[float, float] = (0.5, 0.999)
    surrogate_weight_decay: float = 5e-4
    surrogate_milestones: tuple[int, ...] = (80, 120)
    surrogate_gamma: float = 0.1


def _resolve(value: Any, framework_default: Any) -> Any:
    """The flag's value, or framework_default when the flag was omitted."""
    return framework_default if value is None else value


def get_gta_params(args: Any, train_data=None) -> GTAParams:
    """Build the GTA settings, sizing the generators from the dataset.

    Args:
        args: Parsed CLI namespace.
        train_data: The training split, whose max_num_nodes and node feature
            width are read; None leaves both at 0.

    Returns:
        The GTA settings.
    """
    max_num_nodes = train_data.max_num_nodes if train_data is not None else 0

    num_features = train_data[0].num_node_features if train_data is not None else 0

    return GTAParams(max_num_nodes=max_num_nodes, num_features=num_features, gtn_layernum=_resolve(args.gtn_layernum, GTAParams.gtn_layernum), trigger_size=args.trigger_size, resample_steps=args.resample_steps, bilevel_steps=args.bilevel_steps, gtn_lr=args.gtn_lr, gtn_epochs=args.gtn_epochs, feat_activation=args.feat_activation, topo_thrd=args.topo_thrd, lambd=args.lambd, target_class=args.target_class, poison_rate=args.poison_rate, poison_budget_basis=args.poison_budget_basis, stealth_weight=args.stealth_weight, generator_weight_decay=args.gta_generator_weight_decay, pn_rate=args.gta_pn_rate, surrogate_epochs=args.gta_surrogate_epochs, surrogate_batch_size=args.gta_surrogate_batch_size, surrogate_lr=args.gta_surrogate_lr, surrogate_betas=tuple(args.gta_surrogate_betas), surrogate_weight_decay=args.gta_surrogate_weight_decay, surrogate_milestones=tuple(args.gta_surrogate_milestones), surrogate_gamma=args.gta_surrogate_gamma)


def get_dpgba_params(args: Any) -> DPGBAParams:
    """Build the DPGBA settings; get_attack_params sets num_features."""
    return DPGBAParams(trigger_size=args.trigger_size, layernum=_resolve(args.gtn_layernum, DPGBAParams.layernum), vs_number=args.vs_number, vs_ratio=args.vs_ratio, threshold=args.threshold, trojan_epochs=args.trojan_epochs, inner=args.inner, ood_steps=args.ood_steps, outer_size=_resolve(args.outer_size, DPGBAParams.outer_size), weight_target=args.weight_target, weight_targetclass=args.weight_targetclass, weight_ood=args.weight_ood, rec_epochs=args.rec_epochs, ood_range=args.ood_range, use_ood_loss=args.use_ood_loss, target_class=args.target_class)


def get_gta_node_params(args: Any) -> GTANodeParams:
    """Build the GTA_NODE settings; get_attack_params sets num_features."""
    return GTANodeParams(trigger_size=args.trigger_size, layernum=_resolve(args.gtn_layernum, GTANodeParams.layernum), vs_number=args.vs_number, vs_ratio=args.vs_ratio, threshold=args.threshold, trojan_epochs=args.trojan_epochs, inner=args.inner, target_class=args.target_class, generator_lr=args.generator_lr)


def get_ugba_params(args: Any) -> UGBAParams:
    """Build the UGBA settings; get_attack_params sets num_features."""
    return UGBAParams(trigger_size=args.trigger_size, layernum=_resolve(args.gtn_layernum, UGBAParams.layernum), vs_number=args.vs_number, vs_ratio=args.vs_ratio, threshold=args.threshold, trojan_epochs=args.trojan_epochs, inner=args.inner, outer_size=_resolve(args.outer_size, UGBAParams.outer_size), weight_target=args.weight_target, homo_loss_weight=args.homo_loss_weight, homo_boost_thrd=args.homo_boost_thrd, dis_weight=args.dis_weight, selection_method=args.selection_method, target_class=args.target_class, generator_lr=args.generator_lr)


def get_sba_params(args: Any) -> SBAParams:
    """Build the SBA settings; prob comes from --sba_prob, seed from --seed."""
    return SBAParams(trigger_size=args.trigger_size, prob=args.sba_prob, target_class=args.target_class, poison_rate=args.poison_rate, poison_budget_basis=args.poison_budget_basis, seed=args.seed)


def get_motif_params(args: Any) -> MotifParams:
    """Build the Motif settings; trigger_size is the motif name's node count.

    The second character of the name is the node count, so M44 gives 4.
    """
    motif = args.motif

    trigger_size = int(motif[1])

    return MotifParams(motif=motif, trigger_size=trigger_size, dc_num=args.motif_dc_num, target_class=args.target_class, poison_rate=args.poison_rate, poison_budget_basis=args.poison_budget_basis, motif_selection=args.motif_selection)


def get_trap_params(args: Any) -> TRAPParams:
    """Build the TRAP settings; trigger_size is the number of flips."""
    return TRAPParams(trigger_size=args.trigger_size, target_class=args.target_class, poison_rate=args.poison_rate, poison_budget_basis=args.poison_budget_basis)


def get_dpsba_params(args: Any, train_data=None) -> DPSBAParams:
    """Build the DPSBA settings, sizing the generators from the dataset.

    Args:
        args: Parsed CLI namespace; the anomaly weights come from
            --dpsba_alpha and --dpsba_beta.
        train_data: The training split, whose max_num_nodes and node feature
            width are read; None leaves both at 0.

    Returns:
        The DPSBA settings.
    """
    return DPSBAParams(max_num_nodes=(train_data.max_num_nodes if train_data is not None else 0), num_features=(train_data[0].num_node_features if train_data is not None else 0), gtn_layernum=_resolve(args.gtn_layernum, DPSBAParams.gtn_layernum), trigger_size=args.trigger_size, bilevel_steps=args.bilevel_steps, gtn_lr=args.gtn_lr, gtn_epochs=args.gtn_epochs, feat_activation=args.feat_activation, topo_thrd=args.topo_thrd, lambd=args.lambd, anomaly_weight_topo=args.dpsba_alpha, anomaly_weight_feat=args.dpsba_beta, surrogate_steps=args.dpsba_surrogate_steps, target_class=args.target_class, poison_rate=args.poison_rate, poison_budget_basis=args.poison_budget_basis, surrogate_batch_size=args.dpsba_surrogate_batch_size, discriminator_batch_size=args.dpsba_discriminator_batch_size, topology_discriminator_lr=args.dpsba_topology_discriminator_lr, feature_discriminator_lr=args.dpsba_feature_discriminator_lr, generator_weight_decay=args.dpsba_generator_weight_decay, discriminator_weight_decay=args.dpsba_discriminator_weight_decay, surrogate_lr=args.dpsba_surrogate_lr, surrogate_betas=tuple(args.dpsba_surrogate_betas), surrogate_weight_decay=args.dpsba_surrogate_weight_decay, surrogate_milestones=tuple(args.dpsba_surrogate_milestones), surrogate_gamma=args.dpsba_surrogate_gamma)


def get_attack_params(args: Any, train_data=None, in_channels: int = 0) -> GTAParams | DPGBAParams | GTANodeParams | UGBAParams | SBAParams | MotifParams | TRAPParams | DPSBAParams:
    """Build the settings of --attack's trigger.

    Args:
        args: Parsed CLI namespace.
        train_data: Training graphs, from which GTA and DPSBA size their
            generators.
        in_channels: Node feature width, set as the node attacks'
            num_features when positive.

    Returns:
        The attack's settings dataclass.

    Raises:
        KeyError: If --attack is "none".
    """
    builders = {"gta": lambda: get_gta_params(args, train_data), "dpgba": lambda: get_dpgba_params(args), "gta_node": lambda: get_gta_node_params(args), "ugba": lambda: get_ugba_params(args), "sba": lambda: get_sba_params(args), "motif": lambda: get_motif_params(args), "trap": lambda: get_trap_params(args), "dpsba": lambda: get_dpsba_params(args, train_data)}

    params = builders[args.attack]()

    if in_channels > 0 and isinstance(params, (DPGBAParams, GTANodeParams, UGBAParams)):

        params = replace(params, num_features=in_channels)

    return params
