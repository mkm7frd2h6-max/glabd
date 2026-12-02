"""Settings of the defenses in src.defenses, one dataclass per part.

DefenseParams holds them all with the settings every defense shares, and
get_defense_params builds it from the parsed flags. Every default equals its
flag's default; a field without a flag keeps its default.
"""

from dataclasses import dataclass
from typing import Any
import argparse

import numpy as np


@dataclass(frozen=True)
class XGBDParams:
    """Settings of XGBD with its SubgraphX explainer.

    The search settings (rollout to sample_num) have no flag and keep the
    reference implementation's values.

    Attributes:
        trigger_size: Trigger size the defender assumes; the explanation is
            the best-rewarded coalition of at most trigger_size + 2 nodes.
        rollout: Rollouts of the Monte-Carlo tree search.
        min_atoms: Coalition size at which a rollout stops.
        c_puct: Weight of the search's exploration bonus.
        expand_atoms: Largest number of children of a tree node.
        local_radius: Hops of the local region of the Shapley reward.
        sample_num: Monte-Carlo samples per reward.
        calibration_graphs: Largest number of calibration graphs scored, a
            seeded draw.
        max_nodes: Graphs with more nodes are accepted unscored.
        device: "cpu" or "cuda", where the explanations run.
    """

    trigger_size: int = 4
    rollout: int = 20
    min_atoms: int = 5
    c_puct: float = 10.0
    expand_atoms: int = 14
    local_radius: int = 4
    sample_num: int = 100
    calibration_graphs: int = 200
    max_nodes: int = 100
    device: str = "cpu"


@dataclass(frozen=True)
class RSParams:
    """Settings of randomized smoothing over the adjacency matrix.

    keep_probability, num_samples and alpha default to the reference's
    graph-classification values; message_budget has no flag.

    Attributes:
        keep_probability: Probability that a node pair keeps its edge status.
        num_samples: Noisy graphs per prediction.
        alpha: Level of the binomial test behind an abstention.
        message_budget: Largest number of message values held at once
            (sampled node pairs times BaseGNN.message_width), which sets how
            many noisy graphs one forward pass classifies. Another budget
            draws the noise differently, so the votes move within sampling
            noise.
    """

    keep_probability: float = 0.8
    num_samples: int = 10000
    alpha: float = 0.001
    message_budget: int = 64_000_000


def get_xgbd_params(args: Any) -> XGBDParams:
    """Build the XGBD settings from --trigger_size and the --xgbd_* flags."""
    return XGBDParams(trigger_size=args.trigger_size, calibration_graphs=args.xgbd_calibration_graphs, max_nodes=args.xgbd_max_nodes, device=args.xgbd_device)


def get_rs_params(args: Any) -> RSParams:
    """Build the smoothing settings from the --rs_* flags."""
    return RSParams(keep_probability=args.rs_keep_probability, num_samples=args.rs_samples, alpha=args.rs_alpha)


@dataclass(frozen=True)
class GraphProtParams:
    """Settings of GraphProt; the defaults are the paper's.

    Attributes:
        subgraphs: Subgraphs K classified per input.
        sample_rate: Share p of the filtered nodes in a random subgraph.
        feature_fraction: Share r of the feature dimensions TF keeps.
        variants: Sampling strategies evaluated: "R" (random nodes),
            "T" (one node per spectral cluster) and "TF" ("T" on a
            random share of the feature dimensions).
    """

    subgraphs: int = 5
    sample_rate: float = 0.2
    feature_fraction: float = 0.8
    variants: tuple[str, ...] = ("R", "T", "TF")


@dataclass(frozen=True)
class SubsamplingParams:
    """Settings of randomized subsampling; the defaults are the paper's.

    Attributes:
        ratio: Share beta of an input's node pairs whose status a copy
            keeps; the defense reads the models trained with
            --train_subsample_ratio at this value.
        samples: Subsampled copies d per input.
    """

    ratio: float = 0.1
    samples: int = 100


def get_subsampling_params(args: Any) -> SubsamplingParams:
    """Build the subsampling settings from the --subsampling_* flags."""
    return SubsamplingParams(ratio=args.subsampling_ratio, samples=args.subsampling_samples)


def get_graphprot_params(args: Any) -> GraphProtParams:
    """Build the GraphProt settings from the --graphprot_* flags."""
    return GraphProtParams(subgraphs=args.graphprot_subgraphs, sample_rate=args.graphprot_sample_rate, feature_fraction=args.graphprot_feature_fraction, variants=tuple(args.graphprot_variants))


@dataclass(frozen=True)
class DetectorSplitParams:
    """How a detector may divide the clean sources it is allowed to see.

    Attributes:
        calibration_fraction: Share of the clean pool's sources held out to
            place the decision threshold.
        seed: Seed of the partition into fit and calibration sources.
        clean_pool_fraction: Share of the fold's clean training and
            validation graphs the detectors may see, drawn before anything
            else.
        reference_fraction: Share of the clean pool the statistical reference
            is built from.
        mlp_fit_fraction: Share of the fit sources the MLP is fitted on.
        mlp_calibration_fraction: Share of the calibration sources the MLP's
            threshold is placed on.
        subset_seed: Seed of the permutations the four shares above are
            prefixes of, so the subsets of one seed are nested.
    """

    calibration_fraction: float = 0.3
    seed: int = 0
    clean_pool_fraction: float = 1.0
    reference_fraction: float = 1.0
    mlp_fit_fraction: float = 1.0
    mlp_calibration_fraction: float = 1.0
    subset_seed: int = 0


def get_detector_split_params(args: argparse.Namespace) -> DetectorSplitParams:
    """Build the source-split settings; seed comes from --calibration_seed."""
    return DetectorSplitParams(calibration_fraction=args.calibration_fraction, seed=args.calibration_seed, clean_pool_fraction=args.clean_pool_fraction, reference_fraction=args.reference_fraction, mlp_fit_fraction=args.mlp_fit_fraction, mlp_calibration_fraction=args.mlp_calibration_fraction, subset_seed=args.subset_seed)


@dataclass(frozen=True)
class GaussianParams:
    """Settings of the clean-reference pointwise Gaussian test.

    Attributes:
        alpha: Family-wise level the Holm-corrected test controls.
        eps: Added to the clean standard deviation before dividing by it.
        sd_floor: Smallest clean standard deviation at which a position is
            scored.
    """

    alpha: float = 0.05
    eps: float = 1e-6
    sd_floor: float = 1e-6


def get_gaussian_params(args: argparse.Namespace) -> GaussianParams:
    """Build the Gaussian test settings; alpha comes from --gaussian_alpha."""
    return GaussianParams(alpha=args.gaussian_alpha)


@dataclass(frozen=True)
class MLPParams:
    """Architecture and training settings of the supervised detectors.

    They serve the spectral MLP and hybrid's two MLPs; batch_size has no flag.

    Attributes:
        hidden_dim: Width of the hidden layer, or of each input branch's in
            the fused MLP.
        hybrid_hidden_dim: Hidden width of the fused MLP's head, which reads
            the two branches joined.
        epochs: Passes over the training rows.
        learning_rate: Adam step size.
        batch_size: Mini-batch size.
        seed: Seed of the initial weights and of the batch order.
        fit_attacks: Attacks whose triggered pools are the positives; empty
            means the cell's own attack.
        transfer_from: Datasets whose runs of the same cell the networks
            are fitted on before the cell's own, or the statistical
            reference is built from; empty uses the cell alone.
        fine_tune: What is trained again on the cell after transfer_from:
            "lower", the input layers with the head kept, or "none".
    """

    hidden_dim: int = 64
    hybrid_hidden_dim: int = 16
    epochs: int = 200
    learning_rate: float = 1e-3
    batch_size: int = 256
    seed: int = 0
    fit_attacks: tuple[str, ...] = ()
    transfer_from: tuple[str, ...] = ()
    fine_tune: str = "lower"


def get_mlp_params(args: argparse.Namespace) -> MLPParams:
    """Build the supervised detector settings; an omitted list flag gives ()."""
    return MLPParams(hidden_dim=args.mlp_hidden_dim, hybrid_hidden_dim=args.hybrid_hidden_dim, epochs=args.mlp_epochs, learning_rate=args.mlp_learning_rate, seed=args.mlp_seed, fit_attacks=tuple(args.fit_attacks or ()), transfer_from=tuple(args.transfer_from or ()), fine_tune=args.fine_tune)


@dataclass(frozen=True)
class SpectrumParams:
    """How a graph is turned into a spectrum comparable across graphs.

    Attributes:
        grid_points: Points of the grid on [0, 1] at which a graph's sorted
            normalized-Laplacian eigenvalues are read.
    """

    grid_points: int = 101

    @property
    def grid(self) -> np.ndarray:
        """[grid_points] normalized positions spanning [0, 1]."""
        return np.linspace(0.0, 1.0, self.grid_points)


def get_spectrum_params(args: argparse.Namespace) -> SpectrumParams:
    """Build the spectrum settings from --grid_points."""
    return SpectrumParams(grid_points=args.grid_points)


@dataclass(frozen=True)
class CosineParams:
    """How a graph's node features become its cosine descriptor.

    The descriptor has node_points * graph_points values.

    Attributes:
        node_points: Positions at which each node's sorted cosine
            similarities to its neighbours are read.
        graph_points: Positions at which each of those coordinates is read
            over the graph's nodes.
    """

    node_points: int = 5
    graph_points: int = 21


def get_cosine_params(args: argparse.Namespace) -> CosineParams:
    """Build the cosine-descriptor settings from the --cosine_* flags."""
    return CosineParams(node_points=args.cosine_node_points, graph_points=args.cosine_graph_points)


@dataclass(frozen=True)
class DefenseParams:
    """Every setting one defense call reads.

    Attributes:
        device: Torch device the defense runs on.
        seed: Seed of the defense's own randomness (noise, subgraph draws).
        workers: Processes XGBD and GraphProt score inputs with.
        spectrum: How a graph becomes a spectrum.
        cosine: How a graph's node features become its cosine descriptor.
        split: How the clean sources a detector may see are divided.
        gaussian: The pointwise Gaussian test.
        mlp: The supervised detectors.
        xgbd: XGBD.
        rs: Randomized smoothing.
        graphprot: GraphProt.
        subsampling: Randomized subsampling.
        cell: The call's parsed flags, which give the cell's target class,
            fold and other runs (run_helper.sibling_run_id).
    """

    device: str
    seed: int
    workers: int
    spectrum: SpectrumParams
    cosine: CosineParams
    split: DetectorSplitParams
    gaussian: GaussianParams
    mlp: MLPParams
    xgbd: XGBDParams
    rs: RSParams
    graphprot: GraphProtParams
    subsampling: SubsamplingParams
    cell: argparse.Namespace


def get_defense_params(args: argparse.Namespace) -> DefenseParams:
    """Build the settings of one defense call, with cell set to args itself."""
    return DefenseParams(device=args.device, seed=args.defense_seed, workers=args.workers, spectrum=get_spectrum_params(args), cosine=get_cosine_params(args), split=get_detector_split_params(args), gaussian=get_gaussian_params(args), mlp=get_mlp_params(args), xgbd=get_xgbd_params(args), rs=get_rs_params(args), graphprot=get_graphprot_params(args), subsampling=get_subsampling_params(args), cell=args)
