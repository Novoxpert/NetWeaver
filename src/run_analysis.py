"""
NetWeaver Results Analysis Runner

This script loads a trained model and runs comprehensive analysis on test data.
Can be used independently after training to generate detailed performance reports.

Usage:
    python run_analysis.py --model_path results/saved_models/best_model_CAT_20250113_1830.pth
"""
import os
import sys
import pickle
import torch
import numpy as np
import pandas as pd
import argparse
from pathlib import Path


sys.path.append(os.path.join(os.path.dirname(__file__), "../apps/Financial-GraphAttention"))
from model.graph_pool import CategoricalGraph, CategoricalGraphAtt, CategoricalGraphPool


from utils.analysis_utils import run_complete_analysis

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
def load_model_and_data(model_path, data_dir):
    """
    Load trained model and test data.
    
    Args:
        model_path (str): Path to saved model checkpoint file
        data_dir (str): Path to data directory
        
    Returns:
        tuple: (model, test_data, test_y, test_cls, company_names, groups_df, device)
    """
    print(f"📂 Loading model from: {model_path}")
    
    # Load saved model checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    
    model_config = checkpoint['model_config']
    model_name = model_config['model_name']
    
    print(f"✅ Model type: {model_name}")
    print(f"   Configuration: {model_config}")
    
    # Load edges
    edges = checkpoint['edges']
    device = torch.device(model_config['device'] if torch.cuda.is_available() else 'cpu')
    
    inner_edge = torch.tensor(edges['inner_edge'], dtype=torch.int64).to(device)
    inner10_edge = torch.tensor(edges['inner10_edge'], dtype=torch.int64).to(device)
    inner1Sec_edge = torch.tensor(edges['inner1Sec_edge'], dtype=torch.int64).to(device)
    outer_edge = torch.tensor(edges['outer_edge'], dtype=torch.int64).to(device)
    
    # Initialize model
    if model_name == "CG":
        model = CategoricalGraph(
            model_config['input_dim'],
            model_config['time_step'],
            model_config['hidden_dim'],
            inner10_edge,
            outer_edge,
            model_config['agg_week_num'],
            device
        ).to(device)
    elif model_name == "CAT":
        model = CategoricalGraphAtt(
            model_config['input_dim'],
            model_config['time_step'],
            model_config['hidden_dim'],
            inner_edge,
            outer_edge,
            model_config['agg_week_num'],
            model_config['use_gru'],
            model_config['num_sectors'],
            model_config['max_stocks'],
            device
        ).to(device)
    elif model_name == "CPool":
        model = CategoricalGraphPool(
            model_config['input_dim'],
            model_config['time_step'],
            model_config['hidden_dim'],
            inner_edge,
            inner1Sec_edge,
            outer_edge,
            model_config['agg_week_num'],
            model_config['use_gru'],
            model_config['num_sectors'],
            model_config['max_stocks'],
            device
        ).to(device)
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded successfully")
    print(f"   Best MRR@10: {checkpoint['best_MRR']:.4f}")
    print(f"   Trained for {checkpoint['epoch']} epochs")
    
    # Load test data
    print(f"\n📂 Loading test data from: {data_dir}")
    
    processed_data_dir = os.path.join(data_dir, "processed")
    config_dir = os.path.join(Path(data_dir).parent, "config")
    
    pickle_path = os.path.join(processed_data_dir, "model_data.pickle")
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    
    # Load company names and group info from equal_groups_40.csv
    groups_df = pd.read_csv(os.path.join(config_dir, "equal_groups_40.csv"))
    company_names = checkpoint.get('company_names', groups_df["name"].tolist())
    
    # Prepare test data
    test_w1 = torch.Tensor(data["test"]["x1"]).float().to(device)
    test_w2 = torch.Tensor(data["test"]["x2"]).float().to(device)
    test_w3 = torch.Tensor(data["test"]["x3"]).float().to(device)
    test_w4 = torch.Tensor(data["test"]["x4"]).float().to(device)
    test_data = [test_w1, test_w2, test_w3, test_w4]
    
    test_y = data["test"]["y_return ratio"]
    test_cls = data["test"]["y_up_or_down"]
    
    print(f"✅ Test data loaded successfully")
    print(f"   Test samples: {test_y.shape[0]} days × {test_y.shape[1]} stocks")
    
    return model, test_data, test_y, test_cls, company_names, groups_df, device


def parse_args():
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description='Run comprehensive analysis on trained NetWeaver model')
    
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to saved model checkpoint (.pth file)'
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='./data',
        help='Path to data directory (default: ./data)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./results/analysis',
        help='Directory to save analysis results (default: ./results/analysis)'
    )
    
    parser.add_argument(
        '--ks',
        type=int,
        nargs='+',
        default=[5, 10, 20],
        help='K values for top-k analysis (default: 5 10 20)'
    )
    
    parser.add_argument(
        '--num_days_show',
        type=int,
        default=5,
        help='Number of first/last days to show in detailed analysis (default: 5)'
    )
    
    return parser.parse_args()


def main():
    """
    Main analysis execution function.
    
    This function:
    1. Parses command line arguments
    2. Loads the trained model and test data
    3. Runs comprehensive analysis
    4. Saves results to CSV files and log file
    """
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Redirect output to file
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = os.path.join(args.output_dir, f"analysis_{timestamp}.txt")
    
    # Open log file
    log_file = open(log_file_path, 'w', encoding='utf-8')
    
    class TeeLogger:
        """Logger that writes to both console and file simultaneously."""
        
        def __init__(self, *files):
            self.files = files
        
        def write(self, text):
            for f in self.files:
                f.write(text)
                f.flush()
        
        def flush(self):
            for f in self.files:
                f.flush()
    
    original_stdout = sys.stdout
    sys.stdout = TeeLogger(original_stdout, log_file)
    
    try:
        print("=" * 100)
        print("NetWeaver MODEL ANALYSIS")
        print("=" * 100)
        print(f"Timestamp: {timestamp}")
        print(f"Model path: {args.model_path}")
        print(f"Data directory: {args.data_dir}")
        print(f"Output directory: {args.output_dir}")
        print(f"K values: {args.ks}")
        print("=" * 100)
        
        # Load model and data
        model, test_data, test_y, test_cls, company_names, groups_df, device = load_model_and_data(
            args.model_path, 
            args.data_dir
        )
        
        # Run comprehensive analysis
        print("\n🔄 Starting comprehensive analysis...")
        
        stock_perf, sector_perf, daily_perf = run_complete_analysis(
            model=model,
            test_data=test_data,
            test_y=test_y,
            test_cls=test_cls,
            company_names=company_names,
            sp500_df=groups_df,  # Changed from sp500_df to groups_df
            device=device,
            best_top_stocks=None,  # Can be loaded if saved separately
            ks_list=args.ks
        )
        
        # Save results to CSV files
        if stock_perf:
            stock_perf_df = pd.DataFrame(stock_perf)
            stock_csv_path = os.path.join(args.output_dir, f"stock_performance_{timestamp}.csv")
            stock_perf_df.to_csv(stock_csv_path, index=False)
            print(f"\n💾 Stock performance saved to: {stock_csv_path}")
        
        if sector_perf:
            sector_data = []
            for sector, stats in sector_perf.items():
                sector_data.append({
                    'sector': sector,
                    'count': stats['count'],
                    'avg_return_acc': np.mean(stats['return_dir_accs']),
                    'avg_cls_acc': np.mean(stats['cls_accs']),
                    'avg_mae': np.mean(stats['maes'])
                })
            sector_perf_df = pd.DataFrame(sector_data)
            sector_csv_path = os.path.join(args.output_dir, f"sector_performance_{timestamp}.csv")
            sector_perf_df.to_csv(sector_csv_path, index=False)
            print(f"💾 Sector performance saved to: {sector_csv_path}")
        
        if daily_perf:
            daily_perf_df = pd.DataFrame(daily_perf)
            daily_csv_path = os.path.join(args.output_dir, f"daily_performance_{timestamp}.csv")
            daily_perf_df.to_csv(daily_csv_path, index=False)
            print(f"💾 Daily performance saved to: {daily_csv_path}")
        
        print(f"\n✅ Analysis completed successfully!")
        print(f"📝 Full log saved to: {log_file_path}")
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Restore original stdout and close log file
        sys.stdout = original_stdout
        log_file.close()
        print(f"\n📝 Analysis log saved to: {log_file_path}")


if __name__ == "__main__":
    main()