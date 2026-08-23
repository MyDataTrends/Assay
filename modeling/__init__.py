"""Modeling utilities and analyzer registry."""

from .analyzers.anomaly import AnomalyAnalyzer
from .analyzers.classification import ClassificationAnalyzer
from .analyzers.cluster import ClusterAnalyzer
from .analyzers.descriptive import DescriptiveAnalyzer
from .analyzers.regression import RegressionAnalyzer

REGISTRY = {
    "RegressionAnalyzer": RegressionAnalyzer,
    "ClassificationAnalyzer": ClassificationAnalyzer,
    "ClusterAnalyzer": ClusterAnalyzer,
    "AnomalyAnalyzer": AnomalyAnalyzer,
    "DescriptiveAnalyzer": DescriptiveAnalyzer,
}
