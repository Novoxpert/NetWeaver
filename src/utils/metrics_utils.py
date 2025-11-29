"""
NetWeaver Evaluation Metrics Module

Provides comprehensive evaluation metrics for stock prediction models,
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
    Higher values indicate better ranking quality.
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
    Proportion of predicted top-k stocks that are in actual top-k.
    """
    pred_top_k = set(np.argsort(pred)[-k:])
    actual_top_k = set(np.argsort(actual)[-k:])
    intersection = len(pred_top_k.intersection(actual_top_k))
    return intersection / k


def calculate_daily_irr(actual, pred, k=5):
    """
    Calculate Information Ratio Regret for a single day.
    Measures the difference between actual returns of top-k performers and
    the model's predicted top-k selections.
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
    """
    pred_binary = (pred_cls > threshold).astype(int)
    actual_binary = actual_cls.astype(int)
    return np.mean(pred_binary == actual_binary)


def compute_accuracy(pred, actual, threshold=0):
    """
    Calculate direction/class accuracy with custom threshold.
    """
    return (pred > threshold) == (actual > threshold)


# ============================================================================
# REGRESSION METRICS
# ============================================================================

def calculate_mae(actual, pred):
    """Calculate Mean Absolute Error."""
    return np.mean(np.abs(actual - pred))


def calculate_mse(actual, pred):
    """Calculate Mean Squared Error."""
    return np.mean((actual - pred) ** 2)


def calculate_rmse(actual, pred):
    """Calculate Root Mean Squared Error."""
    return np.sqrt(calculate_mse(actual, pred))


# ============================================================================
# COMBINED METRICS
# ============================================================================

def compute_metrics(pred_returns, actual_returns, pred_cls, actual_cls):
    """
    Calculate comprehensive metrics for a stock or day.
    """
    return_dir_acc = np.mean(compute_accuracy(pred_returns, actual_returns))
    cls_acc = np.mean(compute_accuracy(pred_cls, actual_cls, threshold=0.5))
    mae = calculate_mae(actual_returns, pred_returns)
    return return_dir_acc, cls_acc, mae


def compute_all_metrics(actual, pred, actual_cls=None, pred_cls=None, ks_list=[5, 10, 20]):
    """
    Calculate all available metrics for comprehensive evaluation.
    """
    results = {
        'mae': calculate_mae(actual, pred),
        'mse': calculate_mse(actual, pred),
        'rmse': calculate_rmse(actual, pred),
    }
    
    for k in ks_list:
        results[f'mrr_{k}'] = calculate_daily_mrr(actual, pred, k)
        results[f'precision_{k}'] = calculate_daily_precision(actual, pred, k)
        results[f'irr_{k}'] = calculate_daily_irr(actual, pred, k)
    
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
    """
    print(f"\n{'='*70}")
    print(f"{title:^70}")
    print(f"{'='*70}")
    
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
