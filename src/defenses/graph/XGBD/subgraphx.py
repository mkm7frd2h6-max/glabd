"""SubgraphX's Monte-Carlo tree search for the subgraph a prediction rests on.

The search starts from the whole graph and removes one node at a time; a
tree node is a connected coalition, rewarded by its local Shapley value. It
follows the SubgraphX code shipped with the reference, without plotting,
caching and the node-classification branch.
"""

from __future__ import annotations

from typing import Callable
import math

from torch_geometric.utils import remove_self_loops, to_networkx
from torch_geometric.data import Data
import networkx as nx
import torch

RewardFunction = Callable[[list[int]], float]


class MCTSNode:
    """One coalition in the search tree.

    Attributes:
        coalition: Sorted node ids of the coalition.
        children: Coalitions reached by removing one node.
        W: Sum of the rewards backed up through this node.
        N: Number of visits.
        P: The coalition's own reward; zero until it is scored.
    """

    def __init__(self, coalition: list[int], c_puct: float) -> None:
        self.coalition = coalition

        self.c_puct = c_puct

        self.children: list[MCTSNode] = []

        self.W = 0.0

        self.N = 0

        self.P = 0.0

    def Q(self) -> float:
        """Mean reward backed up through this node."""
        return self.W / self.N if self.N > 0 else 0.0

    def U(self, total_visits: int) -> float:
        """Exploration bonus given the visits of all siblings."""
        return self.c_puct * self.P * math.sqrt(total_visits) / (1 + self.N)


class MCTS:
    """Monte-Carlo tree search over the connected subgraphs of one graph."""

    def __init__(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        reward: RewardFunction,
        n_rollout: int,
        min_atoms: int,
        c_puct: float,
        expand_atoms: int,
    ) -> None:
        """Build the root of the search.

        Args:
            x: [n, F] node features.
            edge_index: [2, E] edge index.
            reward: Scores a coalition.
            n_rollout: Number of rollouts.
            min_atoms: Coalition size at which a rollout stops.
            c_puct: Weight of the exploration bonus.
            expand_atoms: Largest number of children a tree node is given.
        """
        self.reward = reward

        self.n_rollout = n_rollout

        self.min_atoms = min_atoms

        self.c_puct = c_puct

        self.expand_atoms = expand_atoms

        self.graph = to_networkx(Data(x=x, edge_index=remove_self_loops(edge_index)[0]), to_undirected=True)

        self.root = MCTSNode(sorted(range(self.graph.number_of_nodes())), c_puct)

        self.state_map: dict[str, MCTSNode] = {str(self.root.coalition): self.root}

    def _expand(self, tree_node: MCTSNode) -> None:
        """Create the children of a tree node and score the new ones.

        A child removes one node of the coalition, among its expand_atoms
        nodes of lowest degree, as the reference does, and keeps the largest
        connected part of what remains.
        """
        coalition = tree_node.coalition

        by_degree = sorted(self.graph.subgraph(coalition).degree, key=lambda item: item[1])

        all_nodes = [node for node, _ in by_degree]

        expand_nodes = all_nodes[: self.expand_atoms]

        for removed in expand_nodes:

            remaining = [node for node in all_nodes if node != removed]

            components = [self.graph.subgraph(component) for component in nx.connected_components(self.graph.subgraph(remaining))]

            main = components[0]

            for component in components:

                if component.number_of_nodes() > main.number_of_nodes():

                    main = component

            new_coalition = sorted(main.nodes())

            child = self.state_map.get(str(new_coalition))

            if child is None:

                child = MCTSNode(new_coalition, self.c_puct)

                self.state_map[str(new_coalition)] = child

            if child not in tree_node.children:

                tree_node.children.append(child)

        for child in tree_node.children:

            if child.P == 0:

                child.P = self.reward(child.coalition)

    def _rollout(self, tree_node: MCTSNode) -> float:
        """Walk from a tree node to a leaf and back the leaf's reward up."""
        if len(tree_node.coalition) <= self.min_atoms:

            return tree_node.P

        if not tree_node.children:

            self._expand(tree_node)

        total_visits = sum(child.N for child in tree_node.children)

        selected = max(tree_node.children, key=lambda child: child.Q() + child.U(total_visits))

        value = self._rollout(selected)

        selected.W += value

        selected.N += 1

        return value

    def run(self) -> list[MCTSNode]:
        """Run the rollouts; return all coalitions, best reward first."""
        for _ in range(self.n_rollout):

            self._rollout(self.root)

        return sorted(self.state_map.values(), key=lambda node: node.P, reverse=True)


def find_closest_node_result(results: list[MCTSNode], max_nodes: int) -> MCTSNode:
    """The best-rewarded coalition of at most max_nodes nodes.

    When no coalition is that small, the smallest one is returned.
    """
    results = sorted(results, key=lambda node: len(node.coalition))

    chosen = results[0]

    for node in results:

        if len(node.coalition) <= max_nodes and node.P > chosen.P:

            chosen = node

    return chosen
