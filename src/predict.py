"""
NetWeaver Stock Prediction Script

Loads the latest trained model and makes predictions on new data.

Usage:
    # Basic prediction
    python predict.py
    
    # With specific model
    python predict.py --model_path results/saved_models/best_model_CAT_train_20250101_1200.pth
    
    # With custom device
    python predict.py --device cuda:0
    
    # Save detailed results
    python predict.py --save_details
"""

import pickle
import numpy as np
import pandas as pd
import os
import torch
import sys
from datetime import datetime, timedelta
import time
import argparse
import json

# Add model path
sys.path.append(os.path.join(os.path.dirname(__file__), "../apps/Financial-GraphAttention"))
from model.graph_pool import CategoricalGraph, CategoricalGraphAtt, CategoricalGraphPool

# Import metrics
try:
    from utils.metrics_utils import (
        calculate_daily_mrr,
        calculate_daily_precision, 
        calculate_daily_irr,
        calculate_daily_accuracy
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    print("⚠️  Warning: metrics_utils not found. Using fallback metrics.")

# Try to import analysis utilities
try:
    from utils.analysis_utils import run_complete_analysis
    ANALYSIS_AVAILABLE = True
except ImportError:
    ANALYSIS_AVAILABLE = False
    print("⚠️  Warning: analysis_utils not found. Analysis features will be disabled.")


# ============================================================================
# FALLBACK METRICS
# ============================================================================

if not METRICS_AVAILABLE:
    def calculate_daily_mrr(actual, pred, k=5):
        pred_ranking = np.argsort(pred)[::-1]
        actual_ranking = np.argsort(actual)[::-1]
        mrr = 0.0
        for i in range(min(k, len(actual_ranking))):
            actual_best_stock = actual_ranking[i]
            pred_rank = np.where(pred_ranking == actual_best_stock)[0][0] + 1
            mrr += 1.0 / pred_rank
        return mrr / k

    def calculate_daily_precision(actual, pred, k=5):
        pred_top_k = set(np.argsort(pred)[-k:])
        actual_top_k = set(np.argsort(actual)[-k:])
        intersection = len(pred_top_k.intersection(actual_top_k))
        return intersection / k

    def calculate_daily_irr(actual, pred, k=5):
        pred_top_k_indices = np.argsort(pred)[-k:]
        actual_top_k_indices = np.argsort(actual)[-k:]
        actual_top_k_return = np.sum(actual[actual_top_k_indices])
        pred_top_k_return = np.sum(actual[pred_top_k_indices])
        return actual_top_k_return - pred_top_k_return

    def calculate_daily_accuracy(actual_cls, pred_cls):
        pred_binary = (pred_cls > 0.5).astype(int)
        actual_binary = actual_cls.astype(int)
        return np.mean(pred_binary == actual_binary)


# ============================================================================
# PATH SETUP
# ============================================================================

def setup_paths():
    """Initialize project directory structure."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    data_dir = os.path.join(project_root, "data")
    raw_data_dir = os.path.join(data_dir, "raw", "predict")
    processed_data_dir = os.path.join(data_dir, "processed", "predict")
    model_save_dir = os.path.join(project_root, "results", "saved_models")
    results_dir = os.path.join(project_root, "results", "predict")
    config_dir = os.path.join(project_root, "config")
    
    # Create results directory
    os.makedirs(results_dir, exist_ok=True)
    
    return (script_dir, project_root, data_dir, raw_data_dir, 
            processed_data_dir, model_save_dir, results_dir, config_dir)


# ============================================================================
# MODEL LOADING
# ============================================================================

def find_latest_model(model_save_dir):
    """
    Find the most recent saved model.
    
    Args:
        model_save_dir (str): Directory containing saved models
    
    Returns:
        str or None: Path to latest model file
    """
    if not os.path.exists(model_save_dir):
        return None
    
    model_files = [f for f in os.listdir(model_save_dir) if f.endswith('.pth')]
    
    if not model_files:
        return None
    
    # Get full paths with modification times
    model_paths = [os.path.join(model_save_dir, f) for f in model_files]
    
    # Sort by modification time (newest first)
    model_paths.sort(key=os.path.getmtime, reverse=True)
    
    return model_paths[0]


def load_model(model_path, device):
    """
    Load a saved model from checkpoint.
    
    Args:
        model_path (str): Path to model checkpoint
        device: PyTorch device
    
    Returns:
        tuple: (model, checkpoint_data)
    """
    print(f"\n📂 Loading model from: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract model configuration
    config = checkpoint['model_config']
    edges = checkpoint['edges']
    
    model_name = config['model_name']
    input_dim = config['input_dim']
    time_step = config['time_step']
    hidden_dim = config['hidden_dim']
    agg_week_num = config['agg_week_num']
    use_gru = config.get('use_gru', True)
    num_sectors = config['num_sectors']
    max_stocks = config['max_stocks']
    
    # Convert edges to tensors
    inner_edge = torch.tensor(edges['inner_edge'], dtype=torch.int64).to(device)
    inner10_edge = torch.tensor(edges['inner10_edge'], dtype=torch.int64).to(device)
    inner1Sec_edge = torch.tensor(edges['inner1Sec_edge'], dtype=torch.int64).to(device)
    outer_edge = torch.tensor(edges['outer_edge'], dtype=torch.int64).to(device)
    
    # Initialize model
    if model_name == "CG":
        model = CategoricalGraph(
            input_dim, time_step, hidden_dim, inner10_edge, 
            outer_edge, agg_week_num, device
        ).to(device)
    elif model_name == "CAT":
        model = CategoricalGraphAtt(
            input_dim, time_step, hidden_dim, inner_edge, outer_edge,
            agg_week_num, use_gru, num_sectors, max_stocks, device
        ).to(device)
    elif model_name == "CPool":
        model = CategoricalGraphPool(
            input_dim, time_step, hidden_dim, inner_edge, inner1Sec_edge,
            outer_edge, agg_week_num, use_gru, num_sectors, max_stocks, device
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_name}")
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded successfully")
    print(f"   - Model Type: {model_name}")
    print(f"   - Training Mode: {checkpoint.get('mode', 'unknown')}")
    print(f"   - Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"   - Best MRR@10: {checkpoint.get('best_MRR', 0):.4f}")
    
    return model, checkpoint


# ============================================================================
# DATA LOADING
# ============================================================================


def load_prediction_data(processed_data_dir, config_dir):
    """
    Load prediction data from pickle file.
    
    Args:
        processed_data_dir (str): Path to processed data directory
        config_dir (str): Path to config directory
        
    Returns:
        dict: Contains prediction data with metadata
    """
    pickle_path = os.path.join(processed_data_dir, "predict_data.pickle")
    
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(
            f"Prediction data not found: {pickle_path}\n"
            f"Please run: python src/data_pipeline.py --mode predict --start START --end END"
        )
    
    print(f"\n📂 Loading prediction data...")
    print(f"   File: {pickle_path}")
    
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    
    # Load company information
    groups_df = pd.read_csv(os.path.join(config_dir, "equal_groups_40.csv"))
    
    # Get stock symbols from data
    stock_symbols = data.get('stock_symbols', list(data['features'].keys()))
    
    # Map symbols to company names
    company_names = []
    for symbol in stock_symbols:
        match = groups_df[groups_df['symbol'] == symbol]
        if len(match) > 0:
            company_names.append(match['name'].iloc[0])
        else:
            company_names.append(symbol)
    
    # استخراج metadata اگر موجود باشد
    metadata = data.get('metadata', {})
    last_data_timestamp = None
    
    if metadata and 'last_data_timestamp' in metadata:
        try:
            last_data_timestamp = pd.to_datetime(metadata['last_data_timestamp'])
            print(f"   Last data timestamp: {last_data_timestamp}")
        except Exception as e:
            print(f"   Warning: Could not parse timestamp: {e}")
    
    print(f"✅ Data loaded successfully")
    print(f"   - Number of stocks: {len(stock_symbols)}")
    print(f"   - Number of samples: {len(list(data['features'].values())[0])}")
    
    return {
        'features': data['features'],
        'Y_buy_or_not': data.get('Y_buy_or_not', {}),
        'normalize_scalar': data.get('normalize_scalar', {}),
        'stock_symbols': stock_symbols,
        'company_names': company_names,
        'groups_df': groups_df,
        'last_data_timestamp': last_data_timestamp,
        'metadata': metadata
    }


# ============================================================================
# PREDICTION (تغییر یافته)
# ============================================================================

def run_prediction(model, data_dict, device, checkpoint, save_details=False):
    """
    Run predictions on the loaded data.
    
    Args:
        model: Loaded model
        data_dict: Dictionary containing prediction data
        device: PyTorch device
        checkpoint: Model checkpoint data
        save_details (bool): Whether to save detailed predictions
    
    Returns:
        dict: Prediction results
    """
    print(f"\n🔮 Running predictions...")
    
    features = data_dict['features']
    Y_buy_or_not = data_dict['Y_buy_or_not']
    stock_symbols = data_dict['stock_symbols']
    company_names = data_dict['company_names']
    last_data_timestamp = data_dict.get('last_data_timestamp')
    
    # Get model configuration
    config = checkpoint['model_config']
    agg_week_num = config['agg_week_num']
    
    # Get number of samples (days)
    first_stock = stock_symbols[0]
    num_samples = len(features[first_stock])
    
    # Check if we have enough data for the model
    min_samples_required = 7 + (4 - 1)  # 7 days window + 3 weeks lookback
    if num_samples < min_samples_required:
        print(f"⚠️  Warning: Only {num_samples} samples available. Model requires at least {min_samples_required} samples.")
        print(f"   Using available data but results may be limited.")
    
    # Prepare data in sliding window format (similar to training)
    max_weeks = 4
    usable_samples = max(0, num_samples - 7 - (max_weeks - 2))
    
    if usable_samples <= 0:
        raise ValueError(
            f"Not enough data for prediction. Have {num_samples} samples, "
            f"need at least {7 + (max_weeks - 1)} samples."
        )
    
    print(f"   Processing {usable_samples} prediction windows...")
    
    # محاسبه زمان آخرین پیش‌بینی
    # آخرین sample به روز (sample_idx = usable_samples - 1) اشاره دارد
    # که پیش‌بینی برای روز target_idx را می‌دهد
    last_sample_idx = usable_samples - 1
    last_target_idx = last_sample_idx + (max_weeks - 1) + 7
    
    # هر sample معادل 3 دقیقه است
    minutes_interval = 3
    future_prediction_minutes = last_target_idx * minutes_interval
    
    # محاسبه زمان پیش‌بینی آینده
    future_prediction_timestamp = None
    if last_data_timestamp:
        future_prediction_timestamp = last_data_timestamp + timedelta(minutes=future_prediction_minutes)
        print(f"   Last data timestamp: {last_data_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   Future prediction for: {future_prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S')} ({future_prediction_minutes} minutes ahead)")
    
    # Create sliding windows
    all_predictions = []
    all_day_info = []
    
    ks_list = [5, 10, 20]
    
    for sample_idx in range(usable_samples):
        # Prepare weekly data
        weekly_data = []
        for w in range(max_weeks):
            week_data = []
            for symbol in stock_symbols:
                stock_features = features[symbol]
                window_data = stock_features.iloc[sample_idx + w : sample_idx + w + 7, :].values
                week_data.append(window_data)
            weekly_data.append(np.array(week_data))
        
        # Convert to tensors and take last agg_week_num weeks
        batch_weekly = [torch.tensor(w, dtype=torch.float32).to(device) for w in weekly_data[-agg_week_num:]]
        
        # Run prediction
        with torch.no_grad():
            reg_pred, cls_pred = model(batch_weekly)
            reg_pred = reg_pred.cpu().numpy()
            cls_pred = cls_pred.cpu().numpy()
        
        # Get actual values (target day is sample_idx + max_weeks - 1 + 7)
        target_idx = sample_idx + (max_weeks - 1) + 7
        
        # محاسبه timestamp برای این پیش‌بینی
        prediction_minutes = target_idx * minutes_interval
        prediction_timestamp = None
        if last_data_timestamp:
            prediction_timestamp = last_data_timestamp + timedelta(minutes=prediction_minutes)
        
        actual_reg = []
        actual_cls = []
        for symbol in stock_symbols:
            if target_idx < len(features[symbol]):
                actual_reg.append(features[symbol]["return ratio"].iloc[target_idx])
                if symbol in Y_buy_or_not and target_idx < len(Y_buy_or_not[symbol]):
                    actual_cls.append(Y_buy_or_not[symbol].iloc[target_idx])
                else:
                    actual_cls.append(0)
            else:
                actual_reg.append(0)
                actual_cls.append(0)
        
        actual_reg = np.array(actual_reg)
        actual_cls = np.array(actual_cls)
        
        # Calculate metrics for this day
        day_results = {
            'sample_idx': sample_idx,
            'target_idx': target_idx,
            'prediction_minutes_ahead': prediction_minutes,
            'prediction_timestamp': prediction_timestamp.isoformat() if prediction_timestamp else None,
            'prediction_timestamp_readable': prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S') if prediction_timestamp else None
        }
        
        for k in ks_list:
            top_k_indices = np.argsort(reg_pred)[-k:][::-1]
            
            mrr = calculate_daily_mrr(actual_reg, reg_pred, k)
            precision = calculate_daily_precision(actual_reg, reg_pred, k)
            irr = calculate_daily_irr(actual_reg, reg_pred, k)
            
            day_results[f"MRR_k{k}"] = mrr
            day_results[f"Precision_k{k}"] = precision
            day_results[f"IRR_k{k}"] = irr
            
            # Store top stocks info
            if k == 10:  # Store detailed info for k=10
                top_stocks = []
                for idx in top_k_indices:
                    stock_info = {
                        "rank": int(np.where(top_k_indices == idx)[0][0] + 1),
                        "symbol": stock_symbols[idx],
                        "company": company_names[idx],
                        "predicted_return": float(reg_pred[idx]),
                        "actual_return": float(actual_reg[idx]),
                        "predicted_direction": float(cls_pred[idx]),
                        "actual_direction": float(actual_cls[idx]),
                        "prediction_correct": bool((cls_pred[idx] > 0.5) == (actual_cls[idx] > 0.5))
                    }
                    top_stocks.append(stock_info)
                day_results['top_10_stocks'] = top_stocks
        
        # ذخیره همه سهام برای آخرین پیش‌بینی
        if sample_idx == last_sample_idx:
            all_stocks_prediction = []
            for i, symbol in enumerate(stock_symbols):
                stock_info = {
                    "rank": int(np.argsort(reg_pred)[::-1].tolist().index(i) + 1),
                    "symbol": symbol,
                    "company": company_names[i],
                    "predicted_return": float(reg_pred[i]),
                    "actual_return": float(actual_reg[i]),
                    "predicted_direction": float(cls_pred[i]),
                    "actual_direction": float(actual_cls[i]),
                    "prediction_correct": bool((cls_pred[i] > 0.5) == (actual_cls[i] > 0.5))
                }
                all_stocks_prediction.append(stock_info)
            # مرتب‌سازی بر اساس predicted_return
            all_stocks_prediction.sort(key=lambda x: x['predicted_return'], reverse=True)
            # اضافه کردن rank دوباره بعد از مرتب‌سازی
            for rank, stock in enumerate(all_stocks_prediction, 1):
                stock['rank'] = rank
            
            day_results['all_stocks_prediction'] = all_stocks_prediction
        
        # Calculate overall metrics
        mae = np.mean(np.abs(actual_reg - reg_pred))
        accuracy = calculate_daily_accuracy(actual_cls, cls_pred)
        
        day_results['MAE'] = mae
        day_results['Accuracy'] = accuracy
        
        all_day_info.append(day_results)
        
        # Store all predictions
        all_predictions.append({
            'sample_idx': sample_idx,
            'target_idx': target_idx,
            'prediction_timestamp': prediction_timestamp.isoformat() if prediction_timestamp else None,
            'predictions_return': reg_pred.tolist(),
            'predictions_direction': cls_pred.tolist(),
            'actual_return': actual_reg.tolist(),
            'actual_direction': actual_cls.tolist()
        })
    
    # Calculate summary statistics
    summary = {}
    for k in ks_list:
        summary[f'avg_MRR_k{k}'] = np.mean([d[f'MRR_k{k}'] for d in all_day_info])
        summary[f'avg_Precision_k{k}'] = np.mean([d[f'Precision_k{k}'] for d in all_day_info])
        summary[f'avg_IRR_k{k}'] = np.mean([d[f'IRR_k{k}'] for d in all_day_info])
    
    summary['avg_MAE'] = np.mean([d['MAE'] for d in all_day_info])
    summary['avg_Accuracy'] = np.mean([d['Accuracy'] for d in all_day_info])
    
    print(f"✅ Predictions completed")
    print(f"   - Samples processed: {usable_samples}")
    
    # اضافه کردن اطلاعات آخرین پیش‌بینی به metadata
    last_prediction_info = {
        'last_data_timestamp': last_data_timestamp.isoformat() if last_data_timestamp else None,
        'last_data_timestamp_readable': last_data_timestamp.strftime('%Y-%m-%d %H:%M:%S') if last_data_timestamp else None,
        'future_prediction_timestamp': future_prediction_timestamp.isoformat() if future_prediction_timestamp else None,
        'future_prediction_timestamp_readable': future_prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S') if future_prediction_timestamp else None,
        'future_prediction_minutes': future_prediction_minutes,
        'minutes_interval': minutes_interval
    }
    
    return {
        'summary': summary,
        'daily_results': all_day_info,
        'all_predictions': all_predictions if save_details else None,
        'last_prediction': all_day_info[-1] if all_day_info else None,  # آخرین پیش‌بینی
        'metadata': {
            'num_stocks': len(stock_symbols),
            'num_samples': usable_samples,
            'stock_symbols': stock_symbols,
            'company_names': company_names,
            'model_name': config['model_name'],
            'prediction_date': datetime.now().isoformat(),
            **last_prediction_info
        }
    }


# ============================================================================
# SAVE RESULTS
# ============================================================================

def convert_to_native_types(obj):
    """
    Recursively convert NumPy types to native Python types for JSON serialization.
    
    Args:
        obj: Object to convert
    
    Returns:
        Object with native Python types
    """
    import numpy as np
    
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_native_types(item) for item in obj)
    else:
        return obj



def save_results(results, results_dir, save_details=False):
    """
    Save prediction results to files.
    
    Args:
        results (dict): Prediction results
        results_dir (str): Directory to save results
        save_details (bool): Whether to save detailed predictions
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\n💾 Saving results to: {results_dir}")
    
    # Convert all results to native Python types
    results_native = convert_to_native_types(results)
    
    # Save summary
    summary_file = os.path.join(results_dir, f"prediction_summary_{timestamp}.json")
    with open(summary_file, 'w') as f:
        json.dump({
            'summary': results_native['summary'],
            'metadata': results_native['metadata']
        }, f, indent=2)
    print(f"   ✓ Summary: {os.path.basename(summary_file)}")
    
    # Save daily results
    daily_results_file = os.path.join(results_dir, f"daily_results_{timestamp}.json")
    with open(daily_results_file, 'w') as f:
        json.dump(results_native['daily_results'], f, indent=2)
    print(f"   ✓ Daily results: {os.path.basename(daily_results_file)}")
    
    # ذخیره آخرین پیش‌بینی (برای همه سهام)
    if results['last_prediction'] and 'all_stocks_prediction' in results['last_prediction']:
        last_pred_file = os.path.join(results_dir, f"future_prediction_{timestamp}.json")
        with open(last_pred_file, 'w') as f:
            json.dump({
                'prediction_info': {
                    'last_data_timestamp': results_native['metadata']['last_data_timestamp_readable'],
                    'prediction_for_timestamp': results_native['metadata']['future_prediction_timestamp_readable'],
                    'minutes_ahead': results_native['metadata']['future_prediction_minutes'],
                    'sample_idx': results_native['last_prediction']['sample_idx'],
                    'target_idx': results_native['last_prediction']['target_idx']
                },
                'metrics': {
                    'MRR@10': results_native['last_prediction']['MRR_k10'],
                    'Precision@10': results_native['last_prediction']['Precision_k10'],
                    'IRR@10': results_native['last_prediction']['IRR_k10'],
                    'MAE': results_native['last_prediction']['MAE'],
                    'Accuracy': results_native['last_prediction']['Accuracy']
                },
                'all_stocks': results_native['last_prediction']['all_stocks_prediction']
            }, f, indent=2)
        print(f"   ✓ Future prediction (all stocks): {os.path.basename(last_pred_file)}")
        
        # ذخیره CSV برای آخرین پیش‌بینی
        df_future = pd.DataFrame(results['last_prediction']['all_stocks_prediction'])
        csv_future_file = os.path.join(results_dir, f"future_prediction_{timestamp}.csv")
        df_future.to_csv(csv_future_file, index=False)
        print(f"   ✓ Future prediction CSV: {os.path.basename(csv_future_file)}")
    
    # Save top stocks CSV
    top_stocks_data = []
    for day in results['daily_results']:
        if 'top_10_stocks' in day:
            for stock in day['top_10_stocks']:
                row = {
                    'sample_idx': int(day['sample_idx']),
                    'prediction_timestamp': day.get('prediction_timestamp_readable', 'N/A'),
                    'rank': int(stock['rank']),
                    'symbol': stock['symbol'],
                    'company': stock['company'],
                    'predicted_return': float(stock['predicted_return']),
                    'actual_return': float(stock['actual_return']),
                    'predicted_direction': float(stock['predicted_direction']),
                    'actual_direction': float(stock['actual_direction']),
                    'correct': bool(stock['prediction_correct'])
                }
                top_stocks_data.append(row)
    
    if top_stocks_data:
        df = pd.DataFrame(top_stocks_data)
        csv_file = os.path.join(results_dir, f"top_10_stocks_{timestamp}.csv")
        df.to_csv(csv_file, index=False)
        print(f"   ✓ Top stocks CSV: {os.path.basename(csv_file)}")
    
    # Save detailed predictions if requested
    if save_details and results_native['all_predictions']:
        details_file = os.path.join(results_dir, f"detailed_predictions_{timestamp}.json")
        with open(details_file, 'w') as f:
            json.dump(results_native['all_predictions'], f, indent=2)
        print(f"   ✓ Detailed predictions: {os.path.basename(details_file)}")
    
    print(f"✅ All results saved successfully")


# ============================================================================
# PRINT SUMMARY (تغییر یافته)
# ============================================================================

def print_summary(results):
    """Print prediction summary to console."""
    summary = results['summary']
    metadata = results['metadata']
    
    print("\n" + "="*100)
    print("PREDICTION SUMMARY")
    print("="*100)
    print(f"Model: {metadata['model_name']}")
    print(f"Stocks: {metadata['num_stocks']}")
    print(f"Samples: {metadata['num_samples']}")
    print(f"Date: {metadata['prediction_date']}")
    
    # نمایش اطلاعات timestamp
    if metadata.get('last_data_timestamp_readable'):
        print(f"\nData Timeline:")
        print(f"  Last data timestamp: {metadata['last_data_timestamp_readable']}")
        print(f"  Future prediction for: {metadata['future_prediction_timestamp_readable']}")
        print(f"  Minutes ahead: {metadata['future_prediction_minutes']} ({metadata['future_prediction_minutes']/60:.1f} hours)")
    
    print("\n" + "-"*100)
    print(f"{'Metric':<20} {'k=5':<15} {'k=10':<15} {'k=20':<15}")
    print("-"*100)
    
    for metric in ['MRR', 'Precision', 'IRR']:
        values = []
        for k in [5, 10, 20]:
            key = f'avg_{metric}_k{k}'
            values.append(f"{summary[key]:.4f}")
        print(f"{metric:<20} {values[0]:<15} {values[1]:<15} {values[2]:<15}")
    
    print("-"*100)
    print(f"{'MAE':<20} {summary['avg_MAE']:.4f}")
    print(f"{'Accuracy':<20} {summary['avg_Accuracy']:.4f}")
    print("="*100)
    
    # نمایش آخرین پیش‌بینی (پیش‌بینی آینده)
    if results.get('last_prediction') and 'all_stocks_prediction' in results['last_prediction']:
        print("\n" + "="*100)
        print(f"FUTURE PREDICTION - Top 10 Stocks")
        print(f"Prediction for: {metadata['future_prediction_timestamp_readable']}")
        print(f"({metadata['future_prediction_minutes']} minutes / {metadata['future_prediction_minutes']/60:.1f} hours ahead)")
        print("="*100)
        
        last_pred = results['last_prediction']
        print(f"Metrics: MRR@10={last_pred['MRR_k10']:.4f}, Precision@10={last_pred['Precision_k10']:.4f}, "
              f"IRR@10={last_pred['IRR_k10']:.4f}, MAE={last_pred['MAE']:.4f}")
        
        print("\n" + "-"*100)
        print(f"{'Rank':<6} {'Symbol':<12} {'Company':<30} {'Pred Return':<12} {'Pred Direction':<15}")
        print("-"*100)
        
        for stock in last_pred['all_stocks_prediction'][:10]:
            direction_text = "UP" if stock['predicted_direction'] > 0.5 else "DOWN"
            print(f"{stock['rank']:<6} {stock['symbol']:<12} {stock['company'][:28]:<30} "
                  f"{stock['predicted_return']:<12.4f} {direction_text:<15}")
        
        print("="*100)
        print(f"\n💡 Full list of all {len(last_pred['all_stocks_prediction'])} stocks saved to future_prediction_*.csv and future_prediction_*.json")
    
    # نمایش Sample از اولین پیش‌بینی
    if results['daily_results'] and 'top_10_stocks' in results['daily_results'][0]:
        print("\n" + "="*100)
        print("SAMPLE PREDICTIONS (First Prediction Window, Top 5 Stocks)")
        print("="*100)
        
        first_day = results['daily_results'][0]
        if first_day.get('prediction_timestamp_readable'):
            print(f"Prediction for: {first_day['prediction_timestamp_readable']}")
        print(f"Sample Index: {first_day['sample_idx']}")
        print(f"MRR@10: {first_day['MRR_k10']:.4f}, Precision@10: {first_day['Precision_k10']:.4f}")
        print("\n" + "-"*100)
        print(f"{'Rank':<6} {'Symbol':<12} {'Company':<30} {'Pred Return':<12} {'Actual Return':<12}")
        print("-"*100)
        
        for stock in first_day['top_10_stocks'][:5]:
            print(f"{stock['rank']:<6} {stock['symbol']:<12} {stock['company'][:28]:<30} "
                  f"{stock['predicted_return']:<12.4f} {stock['actual_return']:<12.4f}")
        
        print("="*100)
# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='NetWeaver Stock Prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic prediction (uses latest model)
  python predict.py
  
  # With specific model
  python predict.py --model_path results/saved_models/best_model_CAT_train_20250101_1200.pth
  
  # Save detailed predictions
  python predict.py --save_details
  
  # Custom device
  python predict.py --device cuda:0
        """
    )
    
    parser.add_argument(
        '--model_path', '-m',
        type=str,
        default=None,
        help='Path to specific model file (default: use latest)'
    )
    
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='Device to use (default: cuda:0 if available, else cpu)'
    )
    
    parser.add_argument(
        '--save_details',
        action='store_true',
        help='Save detailed predictions for all stocks and samples'
    )
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    # Setup paths
    script_dir, project_root, data_dir, raw_data_dir, processed_data_dir, model_save_dir, results_dir, config_dir = setup_paths()
    
    print("="*100)
    print("NetWeaver STOCK PREDICTION")
    print("="*100)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {args.device}")
    print(f"Results Directory: {results_dir}")
    print("="*100)
    
    try:
        # Load model
        if args.model_path:
            model_path = args.model_path
        else:
            model_path = find_latest_model(model_save_dir)
            if model_path is None:
                raise FileNotFoundError(
                    f"No trained models found in {model_save_dir}\n"
                    "Please train a model first using: python train.py"
                )
            print(f"📂 Using latest model: {os.path.basename(model_path)}")
        
        device = torch.device(args.device)
        model, checkpoint = load_model(model_path, device)
        
        # Load prediction data
        data_dict = load_prediction_data(processed_data_dir, config_dir)
        
        # Run predictions
        results = run_prediction(
            model=model,
            data_dict=data_dict,
            device=device,
            checkpoint=checkpoint,
            save_details=args.save_details
        )
        
        # Save results
        save_results(results, results_dir, save_details=args.save_details)
        
        # Print summary
        print_summary(results)
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️  Total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*100)
        print("✅ PREDICTION COMPLETED SUCCESSFULLY!")
        print("="*100)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Prediction interrupted by user (Ctrl+C)")
        
    except Exception as e:
        print(f"\n{'='*100}")
        print("❌ ERROR DURING PREDICTION")
        print("="*100)
        print(f"Error: {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        print("="*100)
        sys.exit(1)


if __name__ == "__main__":
    main()