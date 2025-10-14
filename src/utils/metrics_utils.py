"""
NetWeaver Evaluation Metrics Module

This module provides comprehensive evaluation metrics for stock prediction models,
including ranking metrics (MRR, Precision@k, IRR) and accuracy metrics (MAE, Direction Accuracy).

Main Components:
- Ranking Quality Metrics (MRR, Precision@k, IRR)
- Classification Metrics (Accuracy, Direction Matching)
- Regression Metrics (MAE, MSE)
"""

import numpy as np


# ============================================================================
# RANKING METRICS
# ============================================================================

def calculate_daily_mrr(actual, pred, k=5):
    """
    Calculate Mean Reciprocal Rank for a single day.
    
    Measures how well the predicted ranking matches the actual top performers.
    Higher values indicate better ranking quality.
    
    Args:
        actual (np.ndarray): Actual return values for all stocks (shape: [num_stocks])
        pred (np.ndarray): Predicted return values for all stocks
        k (int): Number of top stocks to consider
        
    Returns:
        float: MRR score (0 to 1)
        
    Example:
        >>> actual = np.array([0.05, 0.02, -0.01, 0.08, 0.03])
        >>> pred = np.array([0.04, 0.03, 0.01, 0.07, 0.02])
        >>> mrr = calculate_daily_mrr(actual, pred, k=3)
        >>> print(f"MRR@3: {mrr:.4f}")
    """
    pred_ranking = np.argsort(pred)[::-1]
    actual_ranking = np.argsort(actual)[::-1]
    
    mrr = 0.0
    for i in range(min(k, len(actual_ranking))):
        actual_best_stock = actual_ranking[i]
        pred_rank = np.where(pred_ranking == actual_best_stock)[0][0] + 1
        mrr += 1.0 / pred_rank
    
    return mrr / k


def calculate_daily_precision(actual, pred, k=5):
    """
    Calculate Precision@k for a single day.
    
    Measures the proportion of predicted top-k stocks that are in actual top-k.
    
    Args:
        actual (np.ndarray): Actual return values
        pred (np.ndarray): Predicted return values
        k (int): Number of top stocks to consider
        
    Returns:
        float: Precision score (0 to 1)
        
    Example:
        >>> actual = np.array([0.05, 0.02, -0.01, 0.08, 0.03])
        >>> pred = np.array([0.04, 0.03, 0.01, 0.07, 0.02])
        >>> precision = calculate_daily_precision(actual, pred, k=3)
        >>> print(f"Precision@3: {precision:.4f}")
    """
    pred_top_k = set(np.argsort(pred)[-k:])
    actual_top_k = set(np.argsort(actual)[-k:])
    intersection = len(pred_top_k.intersection(actual_top_k))
    return intersection / k


def calculate_daily_irr(actual, pred, k=5):
    """
    Calculate Information Ratio Regret for a single day.
    
    Measures the difference between actual returns of top-k performers and
    the model's predicted top-k selections (using actual returns).
    Lower values indicate better predictions.
    
    Args:
        actual (np.ndarray): Actual return values
        pred (np.ndarray): Predicted return values
        k (int): Number of top stocks to consider
        
    Returns:
        float: IRR value (higher is worse, 0 is perfect)
        
    Example:
        >>> actual = np.array([0.05, 0.02, -0.01, 0.08, 0.03])
        >>> pred = np.array([0.04, 0.03, 0.01, 0.07, 0.02])
        >>> irr = calculate_daily_irr(actual, pred, k=3)
        >>> print(f"IRR@3: {irr:.4f}")
    """
    pred_top_k_indices = np.argsort(pred)[-k:]
    actual_top_k_indices = np.argsort(actual)[-k:]
    actual_top_k_return = np.sum(actual[actual_top_k_indices])
    pred_top_k_return = np.sum(actual[pred_top_k_indices])
    return actual_top_k_return - pred_top_k_return


# ============================================================================
# CLASSIFICATION METRICS
# ============================================================================

def calculate_daily_accuracy(actual_cls, pred_cls, threshold=0.5):
    """
    Calculate classification accuracy for direction prediction.
    
    Args:
        actual_cls (np.ndarray): Actual direction labels (0 or 1)
        pred_cls (np.ndarray): Predicted direction probabilities
        threshold (float): Classification threshold (default: 0.5)
        
    Returns:
        float: Classification accuracy (0 to 1)
        
    Example:
        >>> actual_cls = np.array([1, 0, 1, 1, 0])
        >>> pred_cls = np.array([0.8, 0.3, 0.6, 0.9, 0.2])
        >>> acc = calculate_daily_accuracy(actual_cls, pred_cls)
        >>> print(f"Accuracy: {acc:.4f}")
    """
    pred_binary = (pred_cls > threshold).astype(int)
    actual_binary = actual_cls.astype(int)
    return np.mean(pred_binary == actual_binary)


def compute_accuracy(pred, actual, threshold=0):
    """
    Calculate direction/class accuracy with custom threshold.
    
    Args:
        pred (np.ndarray): Predicted values
        actual (np.ndarray): Actual values
        threshold (float): Threshold for binary classification
        
    Returns:
        np.ndarray: Boolean array of correct predictions
        
    Example:
        >>> pred = np.array([0.05, -0.02, 0.03])
        >>> actual = np.array([0.04, -0.01, -0.02])
        >>> correct = compute_accuracy(pred, actual, threshold=0)
        >>> print(f"Correct predictions: {np.sum(correct)}/{len(correct)}")
    """
    return (pred > threshold) == (actual > threshold)


# ============================================================================
# REGRESSION METRICS
# ============================================================================

def calculate_mae(actual, pred):
    """
    Calculate Mean Absolute Error.
    
    Args:
        actual (np.ndarray): Actual values
        pred (np.ndarray): Predicted values
        
    Returns:
        float: Mean absolute error
        
    Example:
        >>> actual = np.array([0.05, 0.02, -0.01])
        >>> pred = np.array([0.04, 0.03, 0.01])
        >>> mae = calculate_mae(actual, pred)
        >>> print(f"MAE: {mae:.4f}")
    """
    return np.mean(np.abs(actual - pred))


def calculate_mse(actual, pred):
    """
    Calculate Mean Squared Error.
    
    Args:
        actual (np.ndarray): Actual values
        pred (np.ndarray): Predicted values
        
    Returns:
        float: Mean squared error
    """
    return np.mean((actual - pred) ** 2)


def calculate_rmse(actual, pred):
    """
    Calculate Root Mean Squared Error.
    
    Args:
        actual (np.ndarray): Actual values
        pred (np.ndarray): Predicted values
        
    Returns:
        float: Root mean squared error
    """
    return np.sqrt(calculate_mse(actual, pred))


# ============================================================================
# COMBINED METRICS
# ============================================================================

def compute_metrics(pred_returns, actual_returns, pred_cls, actual_cls):
    """
    Calculate comprehensive metrics for a stock or day.
    
    Args:
        pred_returns (np.ndarray): Predicted returns
        actual_returns (np.ndarray): Actual returns
        pred_cls (np.ndarray): Predicted classifications
        actual_cls (np.ndarray): Actual classifications
    
    Returns:
        tuple: (return_dir_acc, cls_acc, mae)
        
    Example:
        >>> pred_ret = np.array([0.05, -0.02, 0.03])
        >>> actual_ret = np.array([0.04, -0.01, -0.02])
        >>> pred_cls = np.array([0.8, 0.3, 0.6])
        >>> actual_cls = np.array([1, 0, 0])
        >>> metrics = compute_metrics(pred_ret, actual_ret, pred_cls, actual_cls)
        >>> print(f"Return Dir Acc: {metrics[0]:.2f}, Cls Acc: {metrics[1]:.2f}, MAE: {metrics[2]:.4f}")
    """
    return_dir_acc = np.mean(compute_accuracy(pred_returns, actual_returns))
    cls_acc = np.mean(compute_accuracy(pred_cls, actual_cls, threshold=0.5))
    mae = calculate_mae(actual_returns, pred_returns)
    return return_dir_acc, cls_acc, mae


def compute_all_metrics(actual, pred, actual_cls=None, pred_cls=None, ks_list=[5, 10, 20]):
    """
    Calculate all available metrics for comprehensive evaluation.
    
    Args:
        actual (np.ndarray): Actual return values
        pred (np.ndarray): Predicted return values
        actual_cls (np.ndarray, optional): Actual direction labels
        pred_cls (np.ndarray, optional): Predicted direction probabilities
        ks_list (list): List of k values for ranking metrics
        
    Returns:
        dict: Dictionary containing all computed metrics
        
    Example:
        >>> actual = np.array([0.05, 0.02, -0.01, 0.08, 0.03])
        >>> pred = np.array([0.04, 0.03, 0.01, 0.07, 0.02])
        >>> metrics = compute_all_metrics(actual, pred, ks_list=[3, 5])
        >>> print(f"MAE: {metrics['mae']:.4f}, MRR@5: {metrics['mrr_5']:.4f}")
    """
    results = {
        'mae': calculate_mae(actual, pred),
        'mse': calculate_mse(actual, pred),
        'rmse': calculate_rmse(actual, pred),
    }
    
    # Add ranking metrics for each k
    for k in ks_list:
        results[f'mrr_{k}'] = calculate_daily_mrr(actual, pred, k)
        results[f'precision_{k}'] = calculate_daily_precision(actual, pred, k)
        results[f'irr_{k}'] = calculate_daily_irr(actual, pred, k)
    
    # Add classification metrics if provided
    if actual_cls is not None and pred_cls is not None:
        results['accuracy'] = calculate_daily_accuracy(actual_cls, pred_cls)
        results['return_dir_acc'] = np.mean(compute_accuracy(pred, actual))
    
    return results


# ============================================================================
# BATCH EVALUATION
# ============================================================================

def evaluate_multiple_days(actual_list, pred_list, actual_cls_list=None, pred_cls_list=None, ks_list=[5, 10, 20]):
    """
    Evaluate metrics across multiple days and aggregate results.
    
    Args:
        actual_list (list): List of actual return arrays for each day
        pred_list (list): List of predicted return arrays for each day
        actual_cls_list (list, optional): List of actual direction arrays
        pred_cls_list (list, optional): List of predicted direction arrays
        ks_list (list): List of k values for ranking metrics
        
    Returns:
        dict: Aggregated metrics with mean and std for each metric
        
    Example:
        >>> actuals = [np.array([0.05, 0.02]), np.array([0.03, -0.01])]
        >>> preds = [np.array([0.04, 0.03]), np.array([0.02, 0.01])]
        >>> results = evaluate_multiple_days(actuals, preds, ks_list=[2])
        >>> print(f"Mean MAE: {results['mae_mean']:.4f} ± {results['mae_std']:.4f}")
    """
    all_metrics = []
    
    for i in range(len(actual_list)):
        actual_cls = actual_cls_list[i] if actual_cls_list else None
        pred_cls = pred_cls_list[i] if pred_cls_list else None
        
        day_metrics = compute_all_metrics(
            actual_list[i], 
            pred_list[i], 
            actual_cls, 
            pred_cls, 
            ks_list
        )
        all_metrics.append(day_metrics)
    
    # Aggregate results
    aggregated = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        aggregated[f'{key}_mean'] = np.mean(values)
        aggregated[f'{key}_std'] = np.std(values)
        aggregated[f'{key}_min'] = np.min(values)
        aggregated[f'{key}_max'] = np.max(values)
    
    return aggregated


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_metrics_summary(metrics, title="Metrics Summary"):
    """
    Pretty print metrics summary.
    
    Args:
        metrics (dict): Dictionary of computed metrics
        title (str): Title for the summary
    """
    print(f"\n{'='*70}")
    print(f"{title:^70}")
    print(f"{'='*70}")
    
    # Group metrics by type
    regression_metrics = {k: v for k, v in metrics.items() if k in ['mae', 'mse', 'rmse']}
    classification_metrics = {k: v for k, v in metrics.items() if 'accuracy' in k or 'acc' in k}
    ranking_metrics = {k: v for k, v in metrics.items() if any(x in k for x in ['mrr', 'precision', 'irr'])}
    
    if regression_metrics:
        print("\n📊 Regression Metrics:")
        for key, value in regression_metrics.items():
            print(f"  {key.upper():<15}: {value:>10.6f}")
    
    if classification_metrics:
        print("\n🎯 Classification Metrics:")
        for key, value in classification_metrics.items():
            print(f"  {key.replace('_', ' ').title():<25}: {value*100:>8.2f}%")
    
    if ranking_metrics:
        print("\n📈 Ranking Metrics:")
        for key, value in ranking_metrics.items():
            print(f"  {key.upper():<15}: {value:>10.6f}")
    
    print(f"{'='*70}\n")