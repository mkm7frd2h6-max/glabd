"""Randomized subsampling, the certified defense of the SBA study.

Every input is classified on copies that keep the status of a fixed share of
its node pairs, and the majority label is returned; the base classifier is
trained on subsampled graphs too (--train_subsample_ratio). The certified
trigger size is not computed. Zhang et al., SACMAT 2021, Section 5.3.
"""

from src.defenses.graph.SUBSAMPLING.subsampling import BatchSubsampler, Subsampling

__all__ = ["BatchSubsampler", "Subsampling"]
