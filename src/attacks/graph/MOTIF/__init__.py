"""Motif-Backdoor (Zheng et al., IEEE TCSS 2024) for graph classification.

The trigger is a fixed network motif placed on the most influential nodes of
each graph (Motif-DC-B): degree centrality prunes the candidates, and a
shadow classifier distilled from a clean teacher scores each by the
probability change its deletion causes. Nothing is generated.
"""
