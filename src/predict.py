"""
NetWeaver Stock Prediction Script

Usage (from Code directory):
    cd C:\Project\FinGAT\Code
    
    # Latest prediction (most recent data)
    python -m NetWeaver.src.predict
    
    # Predict 5 steps ahead (15 minutes)
    python -m NetWeaver.src.predict --future_steps 5
    
    # Predict with detailed output
    python -m NetWeaver.src.predict --future_steps 10 --save_details
    
    # Use specific model
    python -m NetWeaver.src.predict --model_path path/to/model.pth
    
    # Save without timestamp
    python -m NetWeaver.src.predict --no_timestamp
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
from pathlib import Path

# ============================================================================
# PATH SETUP - اصلاح شده برای اجرا از فولدر Code
# ============================================================================

# Get project paths
SCRIPT_DIR = Path(__file__).resolve().parent  # NetWeaver/src
PROJECT_ROOT = SCRIPT_DIR.parent  # NetWeaver
CODE_ROOT = PROJECT_ROOT.parent  # Code

# Add Financial-GraphAttention to path - اصلاح شده
# ابتدا در NetWeaver/apps بررسی کنید
GRAPH_ATTENTION_PATH = PROJECT_ROOT / "apps" / "Financial-GraphAttention"
if not GRAPH_ATTENTION_PATH.exists():
    # اگر نبود، در Code/apps بررسی کنید
    GRAPH_ATTENTION_PATH = CODE_ROOT / "apps" / "Financial-GraphAttention"

if not GRAPH_ATTENTION_PATH.exists():
    print(f"❌ Error: Financial-GraphAttention not found!")
    print(f"   Searched in:")
    print(f"   1. {PROJECT_ROOT / 'apps' / 'Financial-GraphAttention'}")
    print(f"   2. {CODE_ROOT / 'apps' / 'Financial-GraphAttention'}")
    print(f"\nPlease check the location of Financial-GraphAttention directory.")
    sys.exit(1)

print(f"📂 Financial-GraphAttention path: {GRAPH_ATTENTION_PATH}")

if str(GRAPH_ATTENTION_PATH) not in sys.path:
    sys.path.insert(0, str(GRAPH_ATTENTION_PATH))

# Add Code directory to path for NetWeaver imports
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

# Import from Financial-GraphAttention
try:
    from model.graph_pool import CategoricalGraph, CategoricalGraphAtt, CategoricalGraphPool
except ImportError as e:
    print(f"❌ Error importing graph_pool: {e}")
    print(f"   GRAPH_ATTENTION_PATH: {GRAPH_ATTENTION_PATH}")
    print(f"   Make sure Financial-GraphAttention exists at: {GRAPH_ATTENTION_PATH}")
    sys.exit(1)


def setup_paths():
    """Initialize and validate project directory structure."""
    data_dir = PROJECT_ROOT / "data"
    raw_data_dir = data_dir / "raw" / "predict"
    processed_data_dir = data_dir / "processed" / "predict"
    model_save_dir = PROJECT_ROOT / "results" / "saved_models"
    results_dir = PROJECT_ROOT / "results" / "predict"
    config_dir = PROJECT_ROOT / "config"
    
    # Create results directory
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Path Configuration:")
    print(f"   Script directory: {SCRIPT_DIR}")
    print(f"   Project root (NetWeaver): {PROJECT_ROOT}")
    print(f"   Code directory: {CODE_ROOT}")
    print(f"   Data directory: {data_dir}")
    print(f"   Processed data: {processed_data_dir}")
    print(f"   Config directory: {config_dir}")
    print(f"   Model directory: {model_save_dir}")
    print(f"   Results directory: {results_dir}")
    
    return (
        str(SCRIPT_DIR), 
        str(PROJECT_ROOT), 
        str(data_dir), 
        str(raw_data_dir),
        str(processed_data_dir), 
        str(model_save_dir), 
        str(results_dir), 
        str(config_dir)
    )


# ============================================================================
# MODEL LOADING
# ============================================================================

def find_latest_model(model_save_dir):
    """Find the most recent saved model."""
    if not os.path.exists(model_save_dir):
        return None
    
    model_files = [f for f in os.listdir(model_save_dir) if f.endswith('.pth')]
    
    if not model_files:
        return None
    
    model_paths = [os.path.join(model_save_dir, f) for f in model_files]
    model_paths.sort(key=os.path.getmtime, reverse=True)
    
    return model_paths[0]


def load_model(model_path, device):
    """Load a saved model from checkpoint."""
    print(f"\n📂 Loading model from: {os.path.basename(model_path)}")
    print(f"   Full path: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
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
    
    # Initialize model based on type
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
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded successfully")
    print(f"   - Model Type: {model_name}")
    print(f"   - Training Mode: {checkpoint.get('mode', 'unknown')}")
    print(f"   - Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"   - Best MRR@10: {checkpoint.get('best_MRR', 0):.4f}")
    if checkpoint.get('baseline_mrr'):
        print(f"   - Baseline MRR@10: {checkpoint['baseline_mrr']:.4f}")
    
    return model, checkpoint


# ============================================================================
# DATA LOADING
# ============================================================================

def load_prediction_data(processed_data_dir, config_dir):
    """Load prediction data from pickle file."""
    pickle_path = os.path.join(processed_data_dir, "predict_data.pickle")
    
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(
            f"Prediction data not found: {pickle_path}\n"
            f"Please run: python -m NetWeaver.src.data_pipeline --mode predict --start START --end END"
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
# PREDICTION
# ============================================================================

def run_all_predictions(model, data_dict, device, checkpoint):
    """Run predictions on ALL available samples at once."""
    print(f"\n🔮 Running predictions on ALL available data...")
    
    features = data_dict['features']
    stock_symbols = data_dict['stock_symbols']
    company_names = data_dict['company_names']
    last_data_timestamp = data_dict.get('last_data_timestamp')
    
    config = checkpoint['model_config']
    agg_week_num = config['agg_week_num']
    
    # Get number of available samples
    first_stock = stock_symbols[0]
    num_samples = len(features[first_stock])
    
    # Calculate usable prediction windows
    max_weeks = 4
    min_samples_required = 7 + (max_weeks - 1)
    
    if num_samples < min_samples_required:
        raise ValueError(
            f"Not enough data for prediction. Have {num_samples} samples, "
            f"need at least {min_samples_required} samples."
        )
    
    usable_samples = num_samples - 7 - (max_weeks - 2)
    
    print(f"   Total samples: {num_samples}")
    print(f"   Usable prediction windows: {usable_samples}")
    print(f"   Processing all {usable_samples} predictions...")
    
    all_predictions = []
    
    for sample_idx in range(usable_samples):
        # Prepare 4 weeks of data
        weekly_data = []
        for w in range(max_weeks):
            week_data = []
            for symbol in stock_symbols:
                stock_features = features[symbol]
                window_data = stock_features.iloc[sample_idx + w : sample_idx + w + 7, :].values
                week_data.append(window_data)
            weekly_data.append(np.array(week_data))
        
        # Convert to tensors
        batch_weekly = [torch.tensor(w, dtype=torch.float32).to(device) for w in weekly_data[-agg_week_num:]]
        
        # Make prediction
        with torch.no_grad():
            reg_pred, cls_pred = model(batch_weekly)
            reg_pred = reg_pred.cpu().numpy()
            cls_pred = cls_pred.cpu().numpy()
        
        # Calculate target index and prediction timestamp
        target_idx = sample_idx + (max_weeks - 1) + 7
        minutes_interval = 3
        prediction_minutes = target_idx * minutes_interval
        
        prediction_timestamp = None
        if last_data_timestamp:
            prediction_timestamp = last_data_timestamp + timedelta(minutes=prediction_minutes)
        
        # Organize predictions by stock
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
        
        # Sort by predicted return
        sample_predictions.sort(key=lambda x: x['predicted_return'], reverse=True)
        
        # Add rank
        for rank, stock in enumerate(sample_predictions, 1):
            stock['rank'] = rank
        
        # Store all prediction info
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
        
        # Progress update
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
    """Select which prediction to display based on future_steps parameter."""
    all_predictions = all_results['all_predictions']
    metadata = all_results['metadata']

    total_predictions = len(all_predictions)
    minutes_interval = metadata.get('minutes_interval', 3)

    if total_predictions == 0:
        raise ValueError("No predictions available to select.")

    if future_steps is None:
        # Default: latest prediction (closest to present)
        selected_idx = total_predictions - 1
        steps_ahead = selected_idx
        display_mode = "latest available"
    else:
        # Select prediction N steps into the future
        selected_idx = total_predictions - 1 - future_steps
        if selected_idx < 0:
            raise ValueError(
                f"Not enough predictions for {future_steps} steps ahead. "
                f"Maximum available: {total_predictions - 1} steps"
            )
        steps_ahead = future_steps
        display_mode = f"{future_steps} steps ahead ({future_steps * minutes_interval} minutes)"

    selected_prediction = all_predictions[selected_idx]

    # Update timestamps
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
# SAVE & PRINT FUNCTIONS
# ============================================================================

def convert_to_native_types(obj):
    """Convert NumPy types to native Python types for JSON serialization."""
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
    """Save prediction results to files."""
    timestamp = "" if no_timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    
    selected_prediction = selected_results['selected_prediction']
    selection_info = selected_results['selection_info']
    metadata = selected_results['metadata']
    
    future_steps = selection_info['future_steps']
    if future_steps > 0:
        step_suffix = f"_step{future_steps}"
    else:
        step_suffix = "_latest"
    
    suffix = f"{step_suffix}_{timestamp}" if timestamp else ''
    
    print(f"\n💾 Saving results to: {results_dir}")
    
    # Convert to native Python types
    all_results_native = convert_to_native_types(all_results)
    selected_results_native = convert_to_native_types(selected_results)
    
    # 1. Save metadata
    metadata_file = os.path.join(results_dir, f"prediction_metadata{suffix}.json")
    with open(metadata_file, 'w') as f:
        json.dump({**metadata, 'selection_info': selection_info}, f, indent=2)
    print(f"   ✓ Metadata: {os.path.basename(metadata_file)}")
    
    # 2. Save selected prediction (JSON)
    selected_pred_file = os.path.join(results_dir, f"selected_prediction{suffix}.json")
    with open(selected_pred_file, 'w') as f:
        json.dump({
            'prediction_info': {
                'last_data_timestamp': metadata['last_data_timestamp_readable'],
                'prediction_for_timestamp': selected_prediction['prediction_timestamp_readable'],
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
    
    # 3. Save selected prediction (CSV - Top 20)
    df_top20 = pd.DataFrame(selected_prediction['top_20'])
    df_top20['prediction_for_timestamp'] = selected_prediction['prediction_timestamp_readable']
    csv_top20_file = os.path.join(results_dir, f"selected_prediction{suffix}.csv")
    df_top20.to_csv(csv_top20_file, index=False)
    print(f"   ✓ Selected prediction CSV (Top 20): {os.path.basename(csv_top20_file)}")
    
    # 4. Save all predictions if requested
    if save_details:
        all_predictions_file = os.path.join(results_dir, f"all_predictions{suffix}.json")
        with open(all_predictions_file, 'w') as f:
            json.dump(all_results_native, f, indent=2)
        print(f"   ✓ All predictions: {os.path.basename(all_predictions_file)}")
        
        # Also save summary CSV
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
    
    print(f"\n📊 Selected Prediction:")
    print(f"  Mode: {selection_info['display_mode']}")
    print(f"  Sample Index: {selected_prediction['sample_idx']} (out of {selection_info['total_available']})")
    
    if metadata.get('last_data_timestamp_readable'):
        print(f"\n📅 Data Timeline:")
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
        description='NetWeaver Stock Prediction - Predict future stock returns',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (run from Code directory):
  # Latest prediction (most recent data)
  python -m NetWeaver.src.predict
  
  # Predict 5 steps ahead (15 minutes)
  python -m NetWeaver.src.predict --future_steps 5
  
  # Predict with detailed output (saves all predictions)
  python -m NetWeaver.src.predict --future_steps 10 --save_details
  
  # Use specific model
  python -m NetWeaver.src.predict --model_path path/to/model.pth
  
  # Save without timestamp in filename
  python -m NetWeaver.src.predict --no_timestamp

Arguments:
  --future_steps INT    Number of steps ahead to predict (each step = 3 minutes)
                        If not specified, uses latest available prediction
  
  --model_path PATH     Path to specific model file (optional)
                        If not specified, uses most recent model
  
  --device DEVICE       Device to run on (default: cuda:0 if available, else cpu)
  
  --save_details        Save all predictions to JSON (not just selected one)
                        Creates detailed CSV summary of all predictions
  
  --no_timestamp        Save files without timestamp suffix
                        Useful for automation/overwriting previous results
        """
    )
    
    parser.add_argument('--future_steps', type=int, default=None,
                       help='Number of steps ahead to predict (each step = 3 minutes)')
    parser.add_argument('--model_path', '-m', type=str, default=None,
                       help='Path to specific model file')
    parser.add_argument('--device', '-d', type=str, 
                       default='cuda:0' if torch.cuda.is_available() else 'cpu',
                       help='Device to run on (default: cuda:0 or cpu)')
    parser.add_argument('--save_details', action='store_true',
                       help='Save all predictions to JSON and CSV')
    parser.add_argument('--no_timestamp', action='store_true',
                       help='Save files without timestamp suffix')
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    # Setup paths
    script_dir, project_root, data_dir, raw_data_dir, processed_data_dir, model_save_dir, results_dir, config_dir = setup_paths()
    
    print("\n" + "="*100)
    print("NetWeaver STOCK PREDICTION")
    print("="*100)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {args.device}")
    if args.future_steps is not None:
        print(f"Prediction Mode: {args.future_steps} steps ahead ({args.future_steps * 3} minutes)")
    else:
        print(f"Prediction Mode: Latest available")
    print(f"Save Details: {'Yes' if args.save_details else 'No'}")
    print(f"Timestamp in Filename: {'No' if args.no_timestamp else 'Yes'}")
    print("="*100)
    
    try:
        # Find or use specified model
        if args.model_path:
            model_path = args.model_path
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            print(f"📂 Using specified model: {os.path.basename(model_path)}")
        else:
            model_path = find_latest_model(model_save_dir)
            if model_path is None:
                raise FileNotFoundError(
                    f"No trained models found in {model_save_dir}\n"
                    "Please train a model first using:\n"
                    "  python -m NetWeaver.src.train --model CAT --epochs 20"
                )
            print(f"📂 Using latest model: {os.path.basename(model_path)}")
        
        # Load model
        device = torch.device(args.device)
        model, checkpoint = load_model(model_path, device)
        
        # Load prediction data
        data_dict = load_prediction_data(processed_data_dir, config_dir)
        
        # Run predictions on all data
        all_results = run_all_predictions(model, data_dict, device, checkpoint)
        
        # Select which prediction to display
        selected_results = select_prediction_to_display(all_results, args.future_steps)
        
        # Save results
        save_results(all_results, selected_results, results_dir, 
                    args.save_details, args.no_timestamp)
        
        # Print summary
        print_summary(selected_results)
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️  Total time: {elapsed_time:.2f} seconds")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*100)
        print("✅ PREDICTION COMPLETED SUCCESSFULLY!")
        print("="*100)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Prediction interrupted by user (Ctrl+C)")
        print("Cleaning up...")
        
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