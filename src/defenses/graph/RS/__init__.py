"""RS: randomized smoothing of a graph classifier over its input's edges.

The smoothed classifier returns the class the base classifier gives most
often when each node pair's edge status flips with a fixed probability.
Nothing is retrained, and the reference's certified size is not computed.
"""

from src.defenses.graph.RS.smoothing import RandomizedSmoothing

__all__ = ["RandomizedSmoothing"]
