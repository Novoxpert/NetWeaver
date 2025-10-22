"""
NetWeaver Stock Prediction Script

Loads the latest trained model and makes predictions on new data.

Usage:
    # Basic prediction (latest available)
    python predict.py
    
    # Predict 5 steps ahead (15 minutes)
    python predict.py --future_steps 5
    
    # Predict 10 steps ahead (30 minutes)
    python predict.py --future_steps 10
    
    # fixed output names
    python predict.py --no_timestamp

    # With specific model
    python predict.py --model_path results/saved_models/best_model_CAT_train_20250101_1200.pth --future_steps 5
    
    # Save detailed results
    python predict.py --save_details --future_steps 10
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
    
    # استخراج metadata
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
        'normalize_scalar': data.get('normalize_scalar', {}),
        'stock_symbols': stock_symbols,
        'company_names': company_names,
        'groups_df': groups_df,
        'last_data_timestamp': last_data_timestamp,
        'metadata': metadata
    }


# ============================================================================
# PREDICTION (فقط پیش‌بینی بدون actual)
# ============================================================================

def run_prediction(model, data_dict, device, checkpoint, save_details=False, future_steps=None):
    """
    Run predictions on the loaded data.
    
    Args:
        model: Loaded model
        data_dict: Dictionary containing prediction data
        device: PyTorch device
        checkpoint: Model checkpoint data
        save_details (bool): Whether to save detailed predictions
        future_steps (int): Number of steps ahead to predict (None = latest available)
    
    Returns:
        dict: Prediction results
    """
    print(f"\n🔮 Running predictions...")
    
    features = data_dict['features']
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
    
    # Prepare data in sliding window format
    max_weeks = 4
    usable_samples = max(0, num_samples - 7 - (max_weeks - 2))
    
    if usable_samples <= 0:
        raise ValueError(
            f"Not enough data for prediction. Have {num_samples} samples, "
            f"need at least {7 + (max_weeks - 1)} samples."
        )
    
    print(f"   Processing {usable_samples} prediction windows...")
    
    # تعیین sample_idx برای پیش‌بینی
    if future_steps is None:
        # حالت پیش‌فرض: آخرین sample
        target_sample_idx = usable_samples - 1
        print(f"   Using latest available data (default mode)")
    else:
        # محاسبه sample_idx برای future_steps
        # future_steps نشان‌دهنده تعداد گام‌های جلوتر از آخرین داده است
        target_sample_idx = usable_samples - 1 - future_steps
        
        if target_sample_idx < 0:
            raise ValueError(
                f"Not enough data for {future_steps} steps ahead prediction. "
                f"Maximum available: {usable_samples - 1} steps"
            )
        
        print(f"   Predicting {future_steps} steps ahead ({future_steps * 3} minutes)")
    
    # محاسبه زمان برای target prediction
    target_idx = target_sample_idx + (max_weeks - 1) + 7
    
    # هر sample معادل 3 دقیقه است
    minutes_interval = 3
    prediction_minutes = target_idx * minutes_interval
    
    # محاسبه زمان پیش‌بینی
    prediction_timestamp = None
    if last_data_timestamp:
        prediction_timestamp = last_data_timestamp + timedelta(minutes=prediction_minutes)
        print(f"   Last data timestamp: {last_data_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   Target prediction for: {prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S')} ({prediction_minutes} minutes / {prediction_minutes/60:.1f} hours ahead)")
    
    # Create sliding windows and make predictions (only for target sample)
    sample_idx = target_sample_idx
    # Create sliding windows and make predictions (only for target sample)
    sample_idx = target_sample_idx
    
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
    
    # Store predictions with stock information
    predictions_list = []
    for i, symbol in enumerate(stock_symbols):
        stock_info = {
            "symbol": symbol,
            "company": company_names[i],
            "predicted_return": float(reg_pred[i]),
            "predicted_direction": float(cls_pred[i]),
            "direction_label": "UP" if cls_pred[i] > 0.5 else "DOWN"
        }
        predictions_list.append(stock_info)
    
    # Sort by predicted return (descending)
    predictions_list.sort(key=lambda x: x['predicted_return'], reverse=True)
    
    # Add rank
    for rank, stock in enumerate(predictions_list, 1):
        stock['rank'] = rank
    
    print(f"✅ Prediction completed")
    print(f"   - Target sample index: {sample_idx}")
    print(f"   - Top predicted stock: {predictions_list[0]['symbol']} ({predictions_list[0]['company']})")
    
    # Metadata
    prediction_info = {
        'sample_idx': int(sample_idx),
        'target_idx': int(target_idx),
        'prediction_minutes_ahead': int(prediction_minutes),
        'prediction_hours_ahead': round(prediction_minutes / 60, 2),
        'last_data_timestamp': last_data_timestamp.isoformat() if last_data_timestamp else None,
        'last_data_timestamp_readable': last_data_timestamp.strftime('%Y-%m-%d %H:%M:%S') if last_data_timestamp else None,
        'prediction_timestamp': prediction_timestamp.isoformat() if prediction_timestamp else None,
        'prediction_timestamp_readable': prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S') if prediction_timestamp else None,
        'future_steps': future_steps if future_steps is not None else 0,
        'minutes_interval': minutes_interval
    }
    
    return {
        'predictions': predictions_list,
        'top_20': predictions_list[:20],
        'metadata': {
            'num_stocks': len(stock_symbols),
            'num_available_windows': usable_samples,
            'stock_symbols': stock_symbols,
            'company_names': company_names,
            'model_name': config['model_name'],
            'prediction_run_date': datetime.now().isoformat(),
            **prediction_info
        }
    }


# ============================================================================
# SAVE RESULTS
# ============================================================================

def convert_to_native_types(obj):
    """
    Recursively convert NumPy types to native Python types for JSON serialization.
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


def save_results(results, results_dir, save_details=False, no_timestamp=False):

    """
    Save prediction results to files.
    
    Args:
        results (dict): Prediction results
        results_dir (str): Directory to save results
        save_details (bool): Whether to save detailed predictions
    """
    timestamp = "" if no_timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    metadata = results['metadata']


    # اضافه کردن future_steps به نام فایل
    future_steps = metadata.get('future_steps', 0)
    if future_steps > 0:
        step_suffix = f"_step{future_steps}"
    else:
        step_suffix = "_latest"
    
    suffix = f"{step_suffix}_{timestamp}" if timestamp else ""
    print(f"\n💾 Saving results to: {results_dir}")
    
    # Convert all results to native Python types
    results_native = convert_to_native_types(results)
    
    # Save metadata
    metadata_file = os.path.join(results_dir, f"prediction_metadata{suffix}.json")
    with open(metadata_file, 'w') as f:
        json.dump(results_native['metadata'], f, indent=2)
    print(f"   ✓ Metadata: {os.path.basename(metadata_file)}")
    
    # Save future prediction
    future_pred_file = os.path.join(results_dir, f"future_prediction{suffix}.json")
    with open(future_pred_file, 'w') as f:
        json.dump({
            'prediction_info': {
                'last_data_timestamp': metadata['last_data_timestamp_readable'],
                'prediction_for_timestamp': metadata['prediction_timestamp_readable'],
                'minutes_ahead': metadata['prediction_minutes_ahead'],
                'hours_ahead': metadata['prediction_hours_ahead'],
                'future_steps': metadata['future_steps'],
                'sample_idx': metadata['sample_idx'],
                'target_idx': metadata['target_idx']
            },
            'top_20_stocks': results_native['top_20'],
            'all_stocks': results_native['predictions'] if save_details else None
        }, f, indent=2)
    print(f"   ✓ Future prediction: {os.path.basename(future_pred_file)}")
    
    # Save CSV for future prediction (top 10)
    df_top20 = pd.DataFrame(results_native['top_20'])
    csv_top20_file = os.path.join(results_dir, f"future_prediction{suffix}.csv")
    df_top20.to_csv(csv_top20_file, index=False)
    print(f"   ✓ Future prediction CSV (Top 20): {os.path.basename(csv_top20_file)}")

    # Save all stocks CSV if details requested
    if save_details:
        df_all = pd.DataFrame(results_native['predictions'])
        csv_all_file = os.path.join(results_dir, f"future_prediction_all{suffix}.csv")
        df_all.to_csv(csv_all_file, index=False)
        print(f"   ✓ Future prediction CSV (All stocks): {os.path.basename(csv_all_file)}")
    
    print(f"✅ All results saved successfully")


# ============================================================================
# PRINT SUMMARY
# ============================================================================

def print_summary(results):
    """Print prediction summary to console."""
    metadata = results['metadata']
    top_20 = results['top_20']
    
    print("\n" + "="*100)
    print("PREDICTION SUMMARY")
    print("="*100)
    print(f"Model: {metadata['model_name']}")
    print(f"Stocks: {metadata['num_stocks']}")
    print(f"Available Windows: {metadata['num_available_windows']}")
    print(f"Prediction Run Date: {datetime.fromisoformat(metadata['prediction_run_date']).strftime('%Y-%m-%d %H:%M:%S')}")
    
    # نمایش اطلاعات timestamp
    if metadata.get('last_data_timestamp_readable'):
        print(f"\nData Timeline:")
        print(f"  Last data timestamp: {metadata['last_data_timestamp_readable']}")
        print(f"  Prediction for: {metadata['prediction_timestamp_readable']}")
        
        if metadata['future_steps'] > 0:
            print(f"  Future steps: {metadata['future_steps']} steps ahead")
        else:
            print(f"  Mode: Latest available data")
        
        print(f"  Time ahead: {metadata['prediction_minutes_ahead']} minutes ({metadata['prediction_hours_ahead']} hours)")
    
    print("\n" + "="*100)
    print(f"FUTURE PREDICTION - Top 20 Stocks")
    if metadata.get('prediction_timestamp_readable'):
        print(f"Prediction for: {metadata['prediction_timestamp_readable']}")
    print("="*100)
    
    print("\n" + "-"*100)
    print(f"{'Rank':<6} {'Symbol':<12} {'Company':<35} {'Predicted Return':<17} {'Direction':<12}")
    print("-"*100)
    
    for stock in top_20:
        print(f"{stock['rank']:<6} {stock['symbol']:<12} {stock['company'][:33]:<35} "
              f"{stock['predicted_return']:<17.6f} {stock['direction_label']:<12}")
    
    print("="*100)


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='NetWeaver Stock Prediction (Pure Prediction Mode)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic prediction (uses latest model and latest available data)
  python predict.py
  
  # Predict 5 steps ahead (15 minutes)
  python predict.py --future_steps 5
  
  # Predict 10 steps ahead (30 minutes)
  python predict.py --future_steps 10
  
  # With specific model and future steps
  python predict.py --model_path results/saved_models/best_model_CAT_train_20250101_1200.pth --future_steps 5
  
  # Save detailed predictions (all stocks)
  python predict.py --save_details --future_steps 10
  
  # Custom device
  python predict.py --device cuda:0 --future_steps 5

  # fixed output names
  python predict.py --no_timestamp

        """
        
    )
    parser.add_argument(
        '--no_timestamp',
        action='store_true',
        help='Save output files with fixed names (no timestamp suffix)'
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
        help='Save detailed predictions for all stocks'
    )
    
    parser.add_argument(
        '--future_steps',
        type=int,
        default=None,
        help='Number of steps ahead to predict (default: latest available, e.g., 5=15min, 10=30min)'
    )
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    # Setup paths
    script_dir, project_root, data_dir, raw_data_dir, processed_data_dir, model_save_dir, results_dir, config_dir = setup_paths()
    
    print("="*100)
    print("NetWeaver STOCK PREDICTION (Pure Prediction Mode)")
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
            save_details=args.save_details,
            future_steps=args.future_steps
        )
        
        # Save results
        save_results(results, results_dir, save_details=args.save_details, no_timestamp=args.no_timestamp)

        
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