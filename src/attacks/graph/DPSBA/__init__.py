"""DPSBA: Distribution-Preserving Stealthy Backdoor Attack.

A clean-label graph backdoor (Wang et al., NeurIPS 2025): a small region of
the target-class training graphs the clean surrogate is least sure of is
replaced by a generated trigger, trained against the surrogate and two
anomaly discriminators. The paper is followed; its release fills what the
paper leaves open.
"""
