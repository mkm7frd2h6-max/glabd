"""The spectral outlier detectors of the graph task, one class per file.

StatisticalDetector (--defense statistical, entry "statistical"),
NeuralOutlierDetector (--defense neural, entry "mlp") and
HybridNeuralOutlierDetector (--defense hybrid, entries "feature" and
"fused") are fitted as in the paper at the flags' defaults; the ablation and
transfer flags change their fit alone. common.py holds what they share; the
records written beside the decisions are in src.utils.outlier_helper.
"""

from src.defenses.graph.SPECTRAL.hybrid_neural_outlier_detector import HybridNeuralOutlierDetector
from src.defenses.graph.SPECTRAL.neural_outlier_detector import NeuralOutlierDetector
from src.defenses.graph.SPECTRAL.statistical_detector import StatisticalDetector

__all__ = ["StatisticalDetector", "NeuralOutlierDetector", "HybridNeuralOutlierDetector"]
