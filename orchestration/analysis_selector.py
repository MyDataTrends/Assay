"""Analyzer selection logic for choosing appropriate ML models."""

from typing import Any

import pandas as pd

from modeling import REGISTRY
from utils.metrics import suitability_score as dataset_score


def select_analyzer(df: pd.DataFrame, preferred: str | None = None) -> Any:
    """
    Select the best analyzer for the given dataset.
    
    Args:
        df: Input DataFrame
        preferred: Optional preferred analyzer class name
        
    Returns:
        Analyzer instance
    """
    if preferred and preferred in REGISTRY:
        return REGISTRY[preferred]()

    # Auto-select based on dataset characteristics
    best_analyzer = None
    best_score = -1

    for analyzer_class in REGISTRY.values():
        analyzer = analyzer_class()
        score = dataset_score(df) * analyzer.suitability_score(df)
        if score > best_score:
            best_score = score
            best_analyzer = analyzer
    
    return best_analyzer
