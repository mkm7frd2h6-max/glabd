"""The normalized-Laplacian spectrum on a shared normalized-position grid.

Graphs of different size have no comparable eigenvalue indices, so a spectrum
is indexed by normalized position r = k / (n - 1) and linearly resampled onto
one grid; the normalized Laplacian's spectrum lies in [0, 2] for every graph.
GTA's stealth penalty and the defenses share this definition.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch_geometric.utils import coalesce, remove_self_loops, to_undirected
from torch_geometric.data import Data
import numpy as np
import torch

from src.params.defense_params import SpectrumParams

GRID = np.linspace(0.0, 1.0, 101)


EPS = 1e-6


MIN_NODES = 3


def normalized_laplacian(adjacency: torch.Tensor) -> torch.Tensor:
    """L = I - D^(-1/2) A D^(-1/2) of a dense adjacency, symmetrised.

    An isolated node keeps the identity's row, so it adds an eigenvalue of
    exactly 1. L keeps the adjacency's dtype, device and gradient.
    """
    n = adjacency.shape[0]

    degree = adjacency.sum(dim=1)

    inverse = torch.where(degree > 0, degree.clamp(min=1e-12).rsqrt(), torch.zeros_like(degree))

    identity = torch.eye(n, dtype=adjacency.dtype, device=adjacency.device)

    laplacian = identity - inverse[:, None] * adjacency * inverse[None, :]

    return 0.5 * (laplacian + laplacian.transpose(0, 1))


class _ResampleCache:
    """Interpolation indices and weights, cached per node count and grid.

    The map from a sorted spectrum of length n to the grid depends on n
    alone, so it is built once per n instead of for every graph in every
    epoch of the stealth penalty.

    Attributes:
        _entries: (n, grid bytes) to the CPU (lower, upper, weight) tensors.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[int, bytes], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get(self, n: int, grid: np.ndarray, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(lower, upper, weight) on device for n >= 2 eigenvalues.

        Grid point i of the resampled spectrum s is
        (1 - weight[i]) * s[lower[i]] + weight[i] * s[upper[i]]; weight has
        dtype.
        """
        key = (n, grid.tobytes())

        if key not in self._entries:

            position = grid * (n - 1)

            lower = np.clip(np.floor(position).astype(np.int64), 0, n - 2)

            weight = position - lower

            self._entries[key] = (torch.as_tensor(lower), torch.as_tensor(lower + 1), torch.as_tensor(weight))

        lower, upper, weight = self._entries[key]

        return (lower.to(device), upper.to(device), weight.to(device=device, dtype=dtype))


_RESAMPLE = _ResampleCache()


def grid_spectrum(adjacency: torch.Tensor, grid: np.ndarray = GRID) -> torch.Tensor:
    """The resampled normalized-Laplacian spectrum of one dense adjacency.

    Differentiable in adjacency, for GTA's stealth penalty.

    Args:
        adjacency: [n, n] dense symmetric adjacency, n >= 2.
        grid: Target positions in [0, 1]; by default the 101-point GRID.

    Returns:
        [len(grid)] ascending eigenvalues resampled onto the grid.
    """
    n = int(adjacency.shape[0])

    eigenvalues = torch.linalg.eigvalsh(normalized_laplacian(adjacency))

    lower, upper, weight = _RESAMPLE.get(n, grid, adjacency.device, eigenvalues.dtype)

    return (1.0 - weight) * eigenvalues[lower] + weight * eigenvalues[upper]


def canonical_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """The edge index without self-loops, symmetrised, sorted and deduplicated.

    num_nodes is needed since isolated high-index nodes are invisible in
    edge_index.
    """
    edge_index, _ = remove_self_loops(edge_index)

    edge_index = to_undirected(edge_index, num_nodes=num_nodes)

    return coalesce(edge_index, num_nodes=num_nodes)


def dense_adjacency(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """The float64 CPU 0/1 adjacency of canonical_edges(edge_index)."""
    edges = canonical_edges(edge_index.cpu(), num_nodes)

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)

    if edges.numel():

        adjacency[edges[0], edges[1]] = 1.0

    return adjacency


def edge_spectrum(edge_index: torch.Tensor, num_nodes: int, grid: np.ndarray) -> np.ndarray | None:
    """The resampled spectrum of one graph from its edges, without gradient.

    Returns:
        [len(grid)] spectrum clipped to [0, 2], or None for a graph with
        fewer than two nodes.
    """
    if num_nodes < 2:

        return None

    with torch.no_grad():

        return grid_spectrum(dense_adjacency(edge_index, num_nodes), grid).clamp(0.0, 2.0).cpu().numpy()


def graph_spectra(graphs: Sequence[Data], spectrum: SpectrumParams) -> tuple[np.ndarray, np.ndarray]:
    """The spectra of graphs on spectrum's grid, row by row.

    Returns:
        The [N, G] spectra, NaN for a graph with fewer than two nodes, and
        the [N] mask of those graphs.
    """
    rows = [edge_spectrum(graph.edge_index, int(graph.num_nodes), spectrum.grid) for graph in graphs]

    missing = np.array([row is None for row in rows], dtype=bool)

    return np.asarray([np.full(spectrum.grid.size, np.nan) if row is None else row for row in rows], dtype=np.float64).reshape(-1, spectrum.grid.size), missing
