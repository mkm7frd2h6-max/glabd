"""UGBA: Unnoticeable Graph Backdoor Attack (Dai et al., WWW 2023), node task.

The generator, injection and bilevel loop are DPGBA's; the outer loss is
weight_target * L_T + homo_loss_weight * L_homo, a hinge on each surviving
trigger edge's endpoint similarity, and the poison nodes come from a cluster
heuristic, so edge pruning by similarity keeps the trigger.
"""
