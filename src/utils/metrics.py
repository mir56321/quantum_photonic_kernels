"""
Performance measurement and evaluation utilities.
"""
import numpy as np
import time
from typing import Dict, Any, Callable, List, Tuple

def measure_execution_time(func: Callable, *args, **kwargs) -> Tuple[Any, float]:
    """
    Measures the execution time of a function.
    
    Args:
        func: Function to measure.
        *args, **kwargs: Arguments to pass to the function.
        
    Returns:
        result: Result of the function call.
        execution_time: Time taken to execute in seconds.
    """
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    return result, end_time - start_time

def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluates a classifier using various metrics.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        
    Returns:
        Dictionary of evaluation metrics.
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1': f1_score(y_true, y_pred, average='weighted')
    }