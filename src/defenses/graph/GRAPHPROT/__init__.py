"""GraphProt: a black-box defense that votes over subgraphs of the input.

Each input is filtered, K subgraphs are drawn from the rest (R, T or TF),
and the classifier's majority label over them is returned; the paper's
certificate is not computed. Yang et al., "GraphProt: Certified Black-Box
Shielding Against Backdoored Graph Models", IJCAI 2025.
"""

from src.defenses.graph.GRAPHPROT.graphprot import GraphProt

__all__ = ["GraphProt"]
