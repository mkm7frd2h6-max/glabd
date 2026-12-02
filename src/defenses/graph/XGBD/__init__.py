"""XGBD: explanation-guided detection of poisoned training graphs.

A backdoored classifier decides a poisoned graph on its trigger alone, so
its loss on the subgraph an explainer picks stays low against the poisoned
label. Ported from the reference with its SubgraphX explainer and defaults;
the departures are listed in detect.py.
"""

from src.defenses.graph.XGBD.detect import XGBD

__all__ = ["XGBD"]
