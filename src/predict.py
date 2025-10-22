"""
NetWeaver Stock Prediction Script

Loads the latest trained model and makes predictions on ALL available data.
The model predicts on all samples once, then future_steps parameter is used
only to SELECT which prediction to display/save.

Usage:
    # Predict on all data and show latest
    python predict.py
    
    # Predict on all data and show 5 steps ahead (15 minutes)
    python predict.py --future_steps 5
    
    # Predict on all data and show 10 steps ahead (30 minutes)
    python predict.py --future_steps 10
    
    # Fixed output names
    python predict.py --no_timestamp

    # With specific model and show specific step
    python predict.py --model_path results/saved_models/best_model_CAT_train_20250101_1200.pth --future_steps 5
    
    # Save detailed results for all predictions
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
    
    # Extract metadata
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
# PREDICTION - روی تمام داده‌ها یکبار
# ============================================================================

def run_all_predictions(model, data_dict, device, checkpoint):
    """
    Run predictions on ALL available samples at once.
    
    Args:
        model: Loaded model
        data_dict: Dictionary containing prediction data
        device: PyTorch device
        checkpoint: Model checkpoint data
    
    Returns:
        dict: All predictions for all samples
    """
    print(f"\n🔮 Running predictions on ALL available data...")
    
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
    max_weeks = 4
    min_samples_required = 7 + (max_weeks - 1)
    
    if num_samples < min_samples_required:
        raise ValueError(
            f"Not enough data for prediction. Have {num_samples} samples, "
            f"need at least {min_samples_required} samples."
        )
    
    # Calculate usable samples
    usable_samples = num_samples - 7 - (max_weeks - 2)
    
    print(f"   Total samples: {num_samples}")
    print(f"   Usable prediction windows: {usable_samples}")
    print(f"   Processing all {usable_samples} predictions...")
    
    # Store all predictions
    all_predictions = []
    
    # Predict for ALL samples
    for sample_idx in range(usable_samples):
        # Prepare weekly data for this sample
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
        
        # Calculate target index and timestamp
        target_idx = sample_idx + (max_weeks - 1) + 7
        minutes_interval = 3
        prediction_minutes = target_idx * minutes_interval
        
        prediction_timestamp = None
        if last_data_timestamp:
            prediction_timestamp = last_data_timestamp + timedelta(minutes=prediction_minutes)
        
        # Store predictions for this sample with stock information
        sample_predictions = []
        for i, symbol in enumerate(stock_symbols):
            stock_info = {
                "symbol": symbol,
                "company": company_names[i],
                "predicted_return": float(reg_pred[i]),
                "predicted_direction": float(cls_pred[i]),
                "direction_label": "UP" if cls_pred[i] > 0.5 else "DOWN"
            }
            sample_predictions.append(stock_info)
        
        # Sort by predicted return (descending)
        sample_predictions.sort(key=lambda x: x['predicted_return'], reverse=True)
        
        # Add rank
        for rank, stock in enumerate(sample_predictions, 1):
            stock['rank'] = rank
        
        # Store in all_predictions with metadata
        all_predictions.append({
            'sample_idx': sample_idx,
            'target_idx': target_idx,
            'prediction_minutes_ahead': prediction_minutes,
            'prediction_hours_ahead': round(prediction_minutes / 60, 2),
            'prediction_timestamp': prediction_timestamp.isoformat() if prediction_timestamp else None,
            'prediction_timestamp_readable': prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S') if prediction_timestamp else None,
            'predictions': sample_predictions,
            'top_20': sample_predictions[:20]
        })
        
        # Progress indicator
        if (sample_idx + 1) % 10 == 0 or sample_idx == usable_samples - 1:
            print(f"   Processed {sample_idx + 1}/{usable_samples} predictions...")
    
    print(f"✅ All predictions completed!")
    print(f"   Total predictions: {len(all_predictions)}")
    
    return {
        'all_predictions': all_predictions,
        'metadata': {
            'num_stocks': len(stock_symbols),
            'total_predictions': len(all_predictions),
            'stock_symbols': stock_symbols,
            'company_names': company_names,
            'model_name': config['model_name'],
            'prediction_run_date': datetime.now().isoformat(),
            'last_data_timestamp': last_data_timestamp.isoformat() if last_data_timestamp else None,
            'last_data_timestamp_readable': last_data_timestamp.strftime('%Y-%m-%d %H:%M:%S') if last_data_timestamp else None,
            'minutes_interval': 3
        }
    }


def select_prediction_to_display(all_results, future_steps=None):
    """
    Select which prediction to display based on future_steps parameter.

    Args:
        all_results: Results from run_all_predictions
        future_steps: Number of steps ahead to display (None = latest)

    Returns:
        dict: Selected prediction with metadata
    """
    all_predictions = all_results['all_predictions']
    metadata = all_results['metadata']

    total_predictions = len(all_predictions)
    minutes_interval = metadata.get('minutes_interval', 3)

    if total_predictions == 0:
        raise ValueError("No predictions available to select.")

    # Determine which prediction to display
    if future_steps is None:
        # Default: show latest prediction
        selected_idx = total_predictions - 1
        steps_ahead = selected_idx  # تعداد قدم‌ها از ابتدای پیش‌بینی
        display_mode = "latest available"
    else:
        selected_idx = total_predictions - 1 - future_steps
        if selected_idx < 0:
            raise ValueError(
                f"Not enough predictions for {future_steps} steps ahead. "
                f"Maximum available: {total_predictions - 1} steps"
            )
        steps_ahead = future_steps
        display_mode = f"{future_steps} steps ahead ({future_steps * minutes_interval} minutes)"

    # Get selected prediction
    selected_prediction = all_predictions[selected_idx]

    # محاسبه دقیق زمان پیش‌بینی بر اساس steps_ahead و last_data_timestamp
    last_data_timestamp = metadata.get('last_data_timestamp')
    if last_data_timestamp:
        prediction_minutes = steps_ahead * minutes_interval
        if isinstance(last_data_timestamp, str):
            last_data_timestamp = pd.to_datetime(last_data_timestamp)
        prediction_timestamp = last_data_timestamp + pd.Timedelta(minutes=prediction_minutes)
        selected_prediction['prediction_minutes_ahead'] = prediction_minutes
        selected_prediction['prediction_hours_ahead'] = round(prediction_minutes / 60, 2)
        selected_prediction['prediction_timestamp'] = prediction_timestamp.isoformat()
        selected_prediction['prediction_timestamp_readable'] = prediction_timestamp.strftime('%Y-%m-%d %H:%M:%S')

    print(f"\n📊 Selected prediction: {display_mode}")
    print(f"   Sample index: {selected_prediction['sample_idx']} (out of {total_predictions})")
    print(f"   Target index: {selected_prediction['target_idx']}")
    if 'prediction_timestamp_readable' in selected_prediction:
        print(f"   Prediction for: {selected_prediction['prediction_timestamp_readable']}")
        print(f"   Time ahead: {selected_prediction['prediction_minutes_ahead']} minutes "
              f"({selected_prediction['prediction_hours_ahead']} hours)")

    return {
        'selected_prediction': selected_prediction,
        'selection_info': {
            'future_steps': future_steps if future_steps is not None else 0,
            'selected_idx': selected_idx,
            'total_available': total_predictions,
            'display_mode': display_mode
        },
        'metadata': metadata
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


def save_results(all_results, selected_results, results_dir, save_details=False, no_timestamp=False):
    """
    Save prediction results to files.
    
    Args:
        all_results: All predictions from run_all_predictions
        selected_results: Selected prediction to display
        results_dir (str): Directory to save results
        save_details (bool): Whether to save detailed predictions
        no_timestamp (bool): Whether to use fixed filenames
    """
    timestamp = "" if no_timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    
    selected_prediction = selected_results['selected_prediction']
    selection_info = selected_results['selection_info']
    metadata = selected_results['metadata']
    
    # Add future_steps to filename
    future_steps = selection_info['future_steps']
    if future_steps > 0:
        step_suffix = f"_step{future_steps}"
    else:
        step_suffix = "_latest"
    
    suffix = f"{step_suffix}_{timestamp}" if timestamp else ""
    
    print(f"\n💾 Saving results to: {results_dir}")
    
    # Convert all results to native Python types
    all_results_native = convert_to_native_types(all_results)
    selected_results_native = convert_to_native_types(selected_results)
    
    # 1. Save metadata
    metadata_file = os.path.join(results_dir, f"prediction_metadata{suffix}.json")
    with open(metadata_file, 'w') as f:
        json.dump({
            **metadata,
            'selection_info': selection_info
        }, f, indent=2)
    print(f"   ✓ Metadata: {os.path.basename(metadata_file)}")
    
    # 2. Save selected prediction (for display)
    selected_pred_file = os.path.join(results_dir, f"selected_prediction{suffix}.json")
    with open(selected_pred_file, 'w') as f:
        json.dump({
            'prediction_info': {
                'last_data_timestamp': metadata['last_data_timestamp_readable'],
                'prediction_for_timestamp': selected_prediction['prediction_timestamp_readable'],  # زمان پیش‌بینی
                'minutes_ahead': selected_prediction['prediction_minutes_ahead'],
                'hours_ahead': selected_prediction['prediction_hours_ahead'],
                'future_steps': future_steps,
                'sample_idx': selected_prediction['sample_idx'],
                'target_idx': selected_prediction['target_idx'],
                'display_mode': selection_info['display_mode']
            },
            'top_20_stocks': selected_prediction['top_20'],
            'all_stocks': selected_prediction['predictions'] if save_details else None
        }, f, indent=2)
    print(f"   ✓ Selected prediction: {os.path.basename(selected_pred_file)}")
    
    # 3. Save CSV for selected prediction (top 20)
    df_top20 = pd.DataFrame(selected_prediction['top_20'])
    df_top20['prediction_for_timestamp'] = selected_prediction['prediction_timestamp_readable']
    csv_top20_file = os.path.join(results_dir, f"selected_prediction{suffix}.csv")
    df_top20.to_csv(csv_top20_file, index=False)
    print(f"   ✓ Selected prediction CSV (Top 20): {os.path.basename(csv_top20_file)}")
    
    # 4. Save all predictions if details requested
    if save_details:
        all_predictions_file = os.path.join(results_dir, f"all_predictions{suffix}.json")
        with open(all_predictions_file, 'w') as f:
            json.dump(all_results_native, f, indent=2)
        print(f"   ✓ All predictions: {os.path.basename(all_predictions_file)}")
        
        # Also save summary of all predictions as CSV
        summary_data = []
        for pred in all_results_native['all_predictions']:
            top_stock = pred['predictions'][0]
            summary_data.append({
                'sample_idx': pred['sample_idx'],
                'prediction_timestamp': pred['prediction_timestamp_readable'],
                'minutes_ahead': pred['prediction_minutes_ahead'],
                'top_symbol': top_stock['symbol'],
                'top_company': top_stock['company'],
                'top_predicted_return': top_stock['predicted_return'],
                'top_direction': top_stock['direction_label']
            })
        
        df_summary = pd.DataFrame(summary_data)
        csv_summary_file = os.path.join(results_dir, f"all_predictions_summary{suffix}.csv")
        df_summary.to_csv(csv_summary_file, index=False)
        print(f"   ✓ All predictions summary CSV: {os.path.basename(csv_summary_file)}")
    
    print(f"✅ All results saved successfully")


# ============================================================================
# PRINT SUMMARY
# ============================================================================

def print_summary(selected_results):
    """Print selected prediction summary to console."""
    selected_prediction = selected_results['selected_prediction']
    selection_info = selected_results['selection_info']
    metadata = selected_results['metadata']
    top_20 = selected_prediction['top_20']
    
    print("\n" + "="*100)
    print("PREDICTION SUMMARY")
    print("="*100)
    print(f"Model: {metadata['model_name']}")
    print(f"Stocks: {metadata['num_stocks']}")
    print(f"Total Available Predictions: {metadata['total_predictions']}")
    print(f"Prediction Run Date: {datetime.fromisoformat(metadata['prediction_run_date']).strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Display selection info
    print(f"\n📊 Selected Prediction:")
    print(f"  Mode: {selection_info['display_mode']}")
    print(f"  Sample Index: {selected_prediction['sample_idx']} (out of {selection_info['total_available']})")
    
    # Display timestamp info
    if metadata.get('last_data_timestamp_readable'):
        print(f"\nData Timeline:")
        print(f"  Last data timestamp: {metadata['last_data_timestamp_readable']}")
        print(f"  Prediction for: {selected_prediction['prediction_timestamp_readable']}")
        print(f"  Time ahead: {selected_prediction['prediction_minutes_ahead']} minutes ({selected_prediction['prediction_hours_ahead']} hours)")
    
    print("\n" + "="*100)
    print(f"SELECTED PREDICTION - Top 20 Stocks")
    if selected_prediction['prediction_timestamp_readable']:
        print(f"Prediction for: {selected_prediction['prediction_timestamp_readable']}")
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
        description='NetWeaver Stock Prediction (Predicts on ALL data, displays selected step)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict on all data and show latest
  python predict.py
  
  # Predict on all data and show 5 steps ahead (15 minutes)
  python predict.py --future_steps 5
  
  # Predict on all data and show 10 steps ahead (30 minutes)
  python predict.py --future_steps 10
  
  # With specific model
  python predict.py --model_path results/saved_models/best_model_CAT_train_20250101_1200.pth --future_steps 5
  
  # Save detailed predictions (all samples)
  python predict.py --save_details --future_steps 10
  
  # Custom device
  python predict.py --device cuda:0 --future_steps 5

  # Fixed output names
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
        help='Save detailed predictions for all samples and stocks'
    )
    
    parser.add_argument(
        '--future_steps',
        type=int,
        default=None,
        help='Which prediction to display: steps ahead from latest (default: show latest, e.g., 5=15min, 10=30min)'
    )
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    # Setup paths
    script_dir, project_root, data_dir, raw_data_dir, processed_data_dir, model_save_dir, results_dir, config_dir = setup_paths()
    
    print("="*100)
    print("NetWeaver STOCK PREDICTION (Predict All, Display Selected)")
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
        
        # Run predictions on ALL data
        all_results = run_all_predictions(
            model=model,
            data_dict=data_dict,
            device=device,
            checkpoint=checkpoint
        )
        
        # Select which prediction to display
        selected_results = select_prediction_to_display(
            all_results=all_results,
            future_steps=args.future_steps
        )
        
        # Save results
        save_results(
            all_results=all_results,
            selected_results=selected_results,
            results_dir=results_dir,
            save_details=args.save_details,
            no_timestamp=args.no_timestamp
        )
        
        # Print summary
        print_summary(selected_results)
        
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