"""
NetWeaver Stock Prediction Model Training Script

Handles complete training pipeline including data loading, model training,
evaluation, and comprehensive performance analysis.

Each mode (train/finetune) uses its own data directories:
- train mode: data/raw/train/ and data/processed/train/
- finetune mode: data/raw/finetune/ and data/processed/finetune/

Usage:
    # Training mode (default)
    python train.py --model CAT --epochs 20 --lr 0.0005 --device cuda:0
    python train.py --model CAT --epochs 20 --mode train
    
    # Fine-tuning mode
    python train.py --model CAT --epochs 20 --mode finetune
    
    # With analysis control
    python train.py --model CAT --epochs 20 --no_analysis
    python train.py --model CAT --epochs 20 --analysis_level basic
    python train.py --model CAT --epochs 20 --mode finetune --analysis_level full
"""

import pickle
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
from torch import optim
import sys
from datetime import datetime
import time
import copy

# مسیر relative به فایل فعلی
sys.path.append(os.path.join(os.path.dirname(__file__), "../apps/Financial-GraphAttention"))
from model.graph_pool import CategoricalGraph, CategoricalGraphAtt, CategoricalGraphPool
from parse_arg import parse_basic_args
from utils.data_utils import get_sector_info
from utils.training_logger import setup_training_logger, restore_logger

# Import metrics module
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

# Try to import analysis utilities (optional)
try:
    from utils.analysis_utils import run_complete_analysis
    ANALYSIS_AVAILABLE = True
except ImportError:
    ANALYSIS_AVAILABLE = False
    print("⚠️  Warning: analysis_utils not found. Analysis features will be disabled.")


# ============================================================================
# FALLBACK METRICS (if metrics_utils is not available)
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
# ANALYSIS CONFIGURATION
# ============================================================================

class AnalysisConfig:
    """
    Configuration for controlling analysis behavior.
    
    Args:
        enabled (bool): Whether to run analysis
        level (str): Analysis detail level - 'none', 'basic', 'medium', 'full'
        **kwargs: Additional options (run_daily_topk, run_all_stocks, save_csv, 
                  num_days_show, ks_list)
    """
    
    def __init__(self, enabled=True, level='full', **kwargs):
        self.enabled = enabled and ANALYSIS_AVAILABLE
        self.level = level.lower() if enabled else 'none'
        
        # Set defaults based on level
        if self.level == 'none':
            self.run_daily_topk = False
            self.run_all_stocks = False
        elif self.level == 'basic':
            self.run_daily_topk = False
            self.run_all_stocks = False
        elif self.level == 'medium':
            self.run_daily_topk = True
            self.run_all_stocks = False
        else:  # 'full'
            self.run_daily_topk = True
            self.run_all_stocks = True
        
        # Allow override via kwargs
        self.run_daily_topk = kwargs.get('run_daily_topk', self.run_daily_topk)
        self.run_all_stocks = kwargs.get('run_all_stocks', self.run_all_stocks)
        self.save_csv = kwargs.get('save_csv', True)
        self.num_days_show = kwargs.get('num_days_show', 5)
        self.ks_list = kwargs.get('ks_list', [5, 10, 20])
        
        if enabled and not ANALYSIS_AVAILABLE:
            print("⚠️  Analysis requested but analysis_utils module not available!")
            self.enabled = False
    
    def print_config(self):
        """Print current analysis configuration."""
        print("\n" + "="*80)
        print("📊 ANALYSIS CONFIGURATION")
        print("="*80)
        if not self.enabled:
            print("  Status: DISABLED ⏭️")
        else:
            print("  Status: ENABLED ✅")
            print(f"  Level:             {self.level}")
            print(f"  Daily Top-K:       {'Yes' if self.run_daily_topk else 'No'}")
            print(f"  All Stocks:        {'Yes' if self.run_all_stocks else 'No'}")
            print(f"  Save CSV:          {'Yes' if self.save_csv else 'No'}")
            print(f"  Days to Show:      {self.num_days_show}")
            print(f"  K Values:          {self.ks_list}")
        print("="*80)


def run_analysis_if_enabled(config, model, test_data, test_y, test_cls, 
                            company_names, sp500_df, device, best_top_stocks=None):
    """
    Run analysis based on configuration settings.
    
    Args:
        config (AnalysisConfig): Analysis configuration
        model: Trained model
        test_data: Test dataset
        test_y: Actual returns
        test_cls: Actual directions
        company_names: List of company names
        sp500_df: Sector information DataFrame
        device: PyTorch device
        best_top_stocks: Daily top-k stocks info (optional)
    
    Returns:
        dict or None: Analysis results if successful
    """
    if not config.enabled or not ANALYSIS_AVAILABLE or model is None:
        return None
    
    print("\n" + "="*100)
    print("RUNNING ANALYSIS")
    print("="*100)
    config.print_config()
    
    try:
        if config.level == 'basic':
            print("\n📊 Running basic analysis (summary only)...")
            print("✅ Basic analysis completed")
            return None
            
        elif config.level in ['medium', 'full']:
            print("\n📊 Running comprehensive analysis...")
            print("This may take a few minutes...\n")
            
            results = run_complete_analysis(
                model=model,
                test_data=test_data,
                test_y=test_y,
                test_cls=test_cls,
                company_names=company_names,
                sp500_df=sp500_df,
                device=device,
                best_top_stocks=best_top_stocks if config.run_daily_topk else None,
                ks_list=config.ks_list
            )
            
            print("\n✅ Analysis completed successfully")
            return results
        
    except Exception as e:
        print(f"\n⚠️  Analysis failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def setup_paths(mode='train'):
    """
    Initialize and validate project directory structure based on mode.
    
    Args:
        mode (str): Training mode - 'train' or 'finetune' (default: 'train')
    
    Returns:
        tuple: (script_dir, project_root, data_dir, raw_data_dir, 
                processed_data_dir, model_save_dir, results_dir, config_dir)
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    data_dir = os.path.join(project_root, "data")
    
    # Mode-specific directories
    raw_data_dir = os.path.join(data_dir, "raw", mode)
    processed_data_dir = os.path.join(data_dir, "processed", mode)
    
    model_save_dir = os.path.join(project_root, "results", "saved_models")
    results_dir = os.path.join(project_root, "results", mode)
    config_dir = os.path.join(project_root, "config")
    
    for directory in [raw_data_dir, processed_data_dir, model_save_dir, results_dir, config_dir]:
        os.makedirs(directory, exist_ok=True)
    
    return (script_dir, project_root, data_dir, raw_data_dir, 
            processed_data_dir, model_save_dir, results_dir, config_dir)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_training_data(processed_data_dir, raw_data_dir, config_dir, mode='train'):
    """
    Load all required training data from mode-specific directories.
    
    Args:
        processed_data_dir (str): Path to processed data directory (mode-specific)
        raw_data_dir (str): Path to raw data directory (mode-specific)
        config_dir (str): Path to config directory (contains equal_groups_40.csv)
        mode (str): Training mode ('train' or 'finetune')
        
    Returns:
        dict: Contains all loaded data (tensors, edges, labels, company names)
    """
    pickle_path = os.path.join(processed_data_dir, "model_data.pickle")
    
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(
            f"Training data not found: {pickle_path}\n"
            f"Please run: python src/data_pipeline.py --mode {mode} --start START --end END"
        )
    
    print(f"📂 Loading data from {mode} mode directories...")
    print(f"   Pickle file: {pickle_path}")
    
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    
    # Load from equal_groups_40.csv in config directory
    groups_df = pd.read_csv(os.path.join(config_dir, "equal_groups_40.csv"))
    company_names = groups_df["name"].tolist()
    
    # Load edge data from mode-specific raw directory
    print(f"   Edge files: {raw_data_dir}")
    
    inner_edge = np.load(os.path.join(raw_data_dir, "full_inner_edge.npy"))
    inner10_edge = np.load(os.path.join(raw_data_dir, "edge_10.npy"))
    inner1Sec_edge = np.load(os.path.join(raw_data_dir, "inner1Sec_edge.npy"))
    outer_edge = np.load(os.path.join(raw_data_dir, "outer_edge.npy"))
    
    print(f"✅ Data loaded successfully from {mode} mode")
    
    return {
        "data": data,
        "groups_df": groups_df,
        "company_names": company_names,
        "inner_edge": inner_edge,
        "inner10_edge": inner10_edge,
        "inner1Sec_edge": inner1Sec_edge,
        "outer_edge": outer_edge,
    }


# ============================================================================
# MODEL TRAINING
# ============================================================================

def load_last_baseline_model(model_save_dir, mode='train'):
    """
    Load the most recently saved model for comparison.
    
    Args:
        model_save_dir (str): Directory containing saved models
        mode (str): Current training mode ('train' or 'finetune')
    
    Returns:
        tuple: (baseline_mrr, baseline_model_path) or (None, None) if not found
    """
    if not os.path.exists(model_save_dir):
        return None, None
    
    # Get all model files
    model_files = [f for f in os.listdir(model_save_dir) if f.endswith('.pth')]
    
    if not model_files:
        return None, None
    
    # Get full paths with modification times
    model_paths = [os.path.join(model_save_dir, f) for f in model_files]
    
    # Sort by modification time (newest first)
    model_paths.sort(key=os.path.getmtime, reverse=True)
    
    # Get the most recent model
    last_model_path = model_paths[0]
    
    try:
        checkpoint = torch.load(last_model_path, map_location='cpu')
        baseline_mrr = checkpoint.get('best_MRR', 0)
        return baseline_mrr, last_model_path
    except Exception as e:
        print(f"⚠️  Could not load last model: {str(e)}")
        return None, None


def train(args, data_dict, device, model_save_dir, mode='train'):
    """
    Execute complete training pipeline.
    
    Args:
        args: Parsed command-line arguments
        data_dict: Dictionary containing all loaded data
        device: PyTorch device
        model_save_dir: Directory for saving best model
        mode (str): Training mode - 'train' or 'finetune'
    
    Returns:
        tuple: (best_model, best_results_MRR, best_top_stocks, test_data, test_y, test_cls)
    """
    model_name = args.model
    l2 = args.l2
    lr = args.lr
    beta = args.beta
    gamma = args.gamma
    alpha = args.alpha
    epochs = args.epochs
    hidden_dim = args.dim
    use_gru = args.use_gru
    agg_week_num = args.week_num
    
    data = data_dict["data"]
    company_names = data_dict["company_names"]
    inner_edge = data_dict["inner_edge"]
    inner10_edge = data_dict["inner10_edge"]
    inner1Sec_edge = data_dict["inner1Sec_edge"]
    outer_edge = data_dict["outer_edge"]
    
    num_sectors, stocks_per_sector, max_stocks, min_stocks = get_sector_info()
    
    time_step = data["train"]["x1"].shape[-2]
    input_dim = data["train"]["x1"].shape[-1]
    num_weeks = data["train"]["x1"].shape[0]
    
    print(f"🚀 Starting training with {num_sectors} sectors, max_stocks {max_stocks}")
    print(f"🚀 Model: {model_name}")
    print(f"Configuration: Time steps={time_step}, Features={input_dim}, Train samples={num_weeks}")
    print(f"Learning rate={lr}, L2={l2}, Alpha={alpha}, Beta={beta}, Gamma={gamma}")
    
    # Convert data to tensors
    train_w1 = torch.Tensor(data["train"]["x1"]).float().to(device)
    train_w2 = torch.Tensor(data["train"]["x2"]).float().to(device)
    train_w3 = torch.Tensor(data["train"]["x3"]).float().to(device)
    train_w4 = torch.Tensor(data["train"]["x4"]).float().to(device)
    
    inner_edge = torch.tensor(inner_edge.T, dtype=torch.int64).to(device)
    inner10_edge = torch.tensor(inner10_edge.T, dtype=torch.int64).to(device)
    inner1Sec_edge = torch.tensor(inner1Sec_edge.T, dtype=torch.int64).to(device)
    outer_edge = torch.tensor(outer_edge.T, dtype=torch.int64).to(device)
    
    test_w1 = torch.Tensor(data["test"]["x1"]).float().to(device)
    test_w2 = torch.Tensor(data["test"]["x2"]).float().to(device)
    test_w3 = torch.Tensor(data["test"]["x3"]).float().to(device)
    test_w4 = torch.Tensor(data["test"]["x4"]).float().to(device)
    test_data = [test_w1, test_w2, test_w3, test_w4]
    
    train_reg = torch.Tensor(data["train"]["y_return ratio"]).float()
    train_cls = torch.Tensor(data["train"]["y_up_or_down"]).float()
    test_y = data["test"]["y_return ratio"]
    test_cls = data["test"]["y_up_or_down"]
    test_shape = test_y.shape[0]
    
    ks_list = [5, 10, 20]
    
    # Load baseline model for comparison
    baseline_mrr, baseline_model_path = load_last_baseline_model(model_save_dir, mode)
    
    if baseline_mrr is not None:
        print(f"\n📊 Baseline Model Found:")
        print(f"   Path: {os.path.basename(baseline_model_path)}")
        print(f"   MRR@10: {baseline_mrr:.4f}")
        if mode == 'finetune':
            print(f"   ⚠️  Fine-tuning mode: Model will only be saved if it beats baseline MRR@10")
        else:
            print(f"   ℹ️  Training mode: Will save model if it beats current baseline")
    else:
        print(f"\n📊 No baseline model found. Will save first successful model.")
        baseline_mrr = 0
    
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
    
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    
    optimizer = optim.Adam(model.parameters(), weight_decay=l2, lr=lr)
    reg_loss_func = nn.L1Loss(reduction="none")
    cls_loss_func = nn.BCELoss(reduction="none")
    
    best_results_MRR = None
    best_top_stocks = None
    global_best_MRR = 0
    best_model_state = None
    best_model_object = None
    
    r_loss = torch.tensor([]).float().to(device)
    c_loss = torch.tensor([]).float().to(device)
    ra_loss = torch.tensor([]).float().to(device)
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # Training loop
        for week in range(num_weeks):
            model.train()
            batch_x1 = train_w1[week].to(device)
            batch_x2 = train_w2[week].to(device)
            batch_x3 = train_w3[week].to(device)
            batch_x4 = train_w4[week].to(device)
            
            batch_weekly = [batch_x1, batch_x2, batch_x3, batch_x4][-agg_week_num:]
            batch_reg_y = train_reg[week].view(-1, 1).to(device)
            batch_cls_y = train_cls[week].view(-1, 1).to(device)
            
            reg_out, cls_out = model(batch_weekly)
            reg_out, cls_out = reg_out.view(-1, 1), cls_out.view(-1, 1)
            
            reg_loss = reg_loss_func(reg_out, batch_reg_y)
            cls_loss = cls_loss_func(cls_out, batch_cls_y)
            rank_loss = torch.relu(
                -(reg_out.view(-1, 1) * reg_out.view(1, -1))
                * (batch_reg_y.view(-1, 1) * batch_reg_y.view(1, -1))
            )
            
            c_loss = torch.cat((c_loss, cls_loss.view(-1, 1)))
            r_loss = torch.cat((r_loss, reg_loss.view(-1, 1)))
            ra_loss = torch.cat((ra_loss, rank_loss.view(-1, 1)))
            
            if (week + 1) % 1 == 0:
                cls_loss_mean = beta * torch.mean(c_loss)
                reg_loss_mean = alpha * torch.mean(r_loss)
                rank_loss_sum = gamma * torch.sum(ra_loss)
                loss = reg_loss_mean + rank_loss_sum + cls_loss_mean
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                r_loss = torch.tensor([]).float().to(device)
                c_loss = torch.tensor([]).float().to(device)
                ra_loss = torch.tensor([]).float().to(device)
                
                if (week + 1) % 44 == 0:
                    print(f"Epoch {epoch + 1} - Reg Loss: {reg_loss_mean:.4f}, "
                          f"Cls Loss: {cls_loss_mean:.4f}, Rank Loss: {rank_loss_sum:.4f}")
        
        # Evaluation
        model.eval()
        print(f"Evaluating at epoch {epoch + 1}...")
        
        daily_results = []
        all_top_stocks_info = {k: [] for k in ks_list}
        
        for day in range(test_shape):
            batch_x1 = test_w1[day].unsqueeze(0)
            batch_x2 = test_w2[day].unsqueeze(0)
            batch_x3 = test_w3[day].unsqueeze(0)
            batch_x4 = test_w4[day].unsqueeze(0)
            
            batch_weekly = [batch_x1, batch_x2, batch_x3, batch_x4][-agg_week_num:]
            
            with torch.no_grad():
                reg_pred, cls_pred = model(batch_weekly)
                reg_pred = reg_pred.cpu().numpy()
                cls_pred = cls_pred.cpu().numpy()
            
            actual_reg = test_y[day]
            actual_cls = test_cls[day]
            
            day_results = {}
            
            for k in ks_list:
                top_k_indices = np.argsort(reg_pred)[-k:][::-1]
                
                mrr = calculate_daily_mrr(actual_reg, reg_pred, k)
                precision = calculate_daily_precision(actual_reg, reg_pred, k)
                irr = calculate_daily_irr(actual_reg, reg_pred, k)
                
                day_results[f"MRR_k{k}"] = mrr
                day_results[f"Precision_k{k}"] = precision
                day_results[f"IRR_k{k}"] = irr
                
                # Store top stocks info
                top_stocks_info = []
                for idx in top_k_indices:
                    stock_info = {
                        "company": company_names[idx] if idx < len(company_names) else f"Stock_{idx}",
                        "pred_return": reg_pred[idx],
                        "actual_return": actual_reg[idx],
                        "pred_direction": cls_pred[idx],
                        "actual_direction": actual_cls[idx],
                    }
                    top_stocks_info.append(stock_info)
                all_top_stocks_info[k].append(top_stocks_info)
            
            day_mae = np.mean(np.abs(actual_reg - reg_pred))
            day_acc = calculate_daily_accuracy(actual_cls, cls_pred)
            
            day_results["MAE"] = day_mae
            day_results["Accuracy"] = day_acc
            day_results["day"] = day
            
            daily_results.append(day_results)
        
        # Calculate final results
        final_results = []
        for k in ks_list:
            avg_mrr = np.mean([day[f"MRR_k{k}"] for day in daily_results])
            avg_precision = np.mean([day[f"Precision_k{k}"] for day in daily_results])
            
            final_results.append([
                np.mean([day["MAE"] for day in daily_results]),
                np.mean([day["Accuracy"] for day in daily_results]),
                avg_mrr,
                avg_precision,
            ])
        
        print("Results per k:")
        for i, k in enumerate(ks_list):
            result = final_results[i]
            print(f"k={k}: MAE={result[0]:.4f}, ACC={result[1]:.4f}, "
                  f"MRR={result[2]:.4f}, Precision={result[3]:.4f}")
        
        # Save best model
        current_mrr = final_results[1][2]  # k=10 as main metric
        
        # Check if current model beats baseline
        if current_mrr > global_best_MRR:
            global_best_MRR = current_mrr
            best_results_MRR = final_results
            best_top_stocks = all_top_stocks_info
            best_model_object = copy.deepcopy(model)
            
            # Only save if beats baseline (for finetune) or is better than previous epochs
            should_save = False
            if mode == 'finetune':
                if baseline_mrr is not None and current_mrr > baseline_mrr:
                    should_save = True
                    print(f"🎯 Fine-tune improvement! MRR@10: {baseline_mrr:.4f} → {current_mrr:.4f} (+{current_mrr - baseline_mrr:.4f})")
                elif baseline_mrr is None:
                    should_save = True
                    print(f"🏆 New baseline model with MRR@10: {current_mrr:.4f}")
            else:  # train mode
                should_save = True
                if baseline_mrr is not None and current_mrr > baseline_mrr:
                    print(f"🎯 Training improvement! MRR@10: {baseline_mrr:.4f} → {current_mrr:.4f} (+{current_mrr - baseline_mrr:.4f})")
                else:
                    print(f"🏆 New best MRR: {global_best_MRR:.4f} at epoch {epoch + 1}")
            
            if should_save:
                best_model_state = {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "model_name": model_name,
                        "input_dim": input_dim,
                        "time_step": time_step,
                        "hidden_dim": hidden_dim,
                        "agg_week_num": agg_week_num,
                        "use_gru": use_gru,
                        "num_sectors": num_sectors,
                        "max_stocks": max_stocks,
                        "device": str(device),
                    },
                    "edges": {
                        "inner_edge": inner_edge.cpu().numpy(),
                        "inner10_edge": inner10_edge.cpu().numpy(),
                        "inner1Sec_edge": inner1Sec_edge.cpu().numpy(),
                        "outer_edge": outer_edge.cpu().numpy(),
                    },
                    "training_args": {
                        "lr": lr,
                        "l2": l2,
                        "alpha": alpha,
                        "beta": beta,
                        "gamma": gamma,
                    },
                    "performance": final_results,
                    "epoch": epoch + 1,
                    "best_MRR": global_best_MRR,
                    "company_names": company_names,
                    "mode": mode,
                    "baseline_mrr": baseline_mrr,
                }
                
                # Update baseline for next comparison
                baseline_mrr = global_best_MRR
    
    # Save the final best model
    if best_model_state is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        model_filename = f"best_model_{model_name}_{mode}_{timestamp}.pth"
        model_save_path = os.path.join(model_save_dir, model_filename)
        
        torch.save(best_model_state, model_save_path)
        print(f"\n✅ Best model saved to: {model_save_path}")
        print(f"   - Model: {model_name}")
        print(f"   - Mode: {mode.upper()}")
        print(f"   - Best MRR@10: {global_best_MRR:.4f}")
        print(f"   - Epoch: {best_model_state['epoch']}")
        if baseline_mrr is not None and baseline_mrr > 0:
            improvement = global_best_MRR - best_model_state.get('baseline_mrr', 0)
            if improvement > 0:
                print(f"   - Improvement: +{improvement:.4f} over baseline")
    else:
        print(f"\n⚠️  No model saved - did not beat baseline MRR@10: {baseline_mrr:.4f}")
    
    return best_model_object, best_results_MRR, best_top_stocks, test_data, test_y, test_cls


if __name__ == "__main__":
    """
    Main execution block for training script.
    
    Usage:
        # Training mode (default)
        python train.py --model CAT --epochs 50
        python train.py --model CAT --epochs 50 --mode train
        
        # Fine-tuning mode
        python train.py --model CAT --epochs 50 --mode finetune
        
        # With analysis control
        python train.py --model CAT --epochs 50 --no_analysis
        python train.py --model CAT --epochs 50 --analysis_level basic
        python train.py --model CAT --epochs 50 --mode finetune --analysis_level full
    """
    start_time = time.time()
    
    # Parse arguments first to get mode
    args = parse_basic_args()
    
    # Get mode from args (default: 'train')
    mode = getattr(args, 'mode', 'train')
    
    # Setup paths with mode
    script_dir, project_root, data_dir, raw_data_dir, processed_data_dir, model_save_dir, results_dir, config_dir = setup_paths(mode)
    
    # Check if logging should be disabled
    disable_logging = getattr(args, 'no_analysis', False)
    
    # Setup logging only if not disabled
    log_file = None
    original_stdout = None
    
    if not disable_logging:
        log_file, original_stdout = setup_training_logger(project_root, mode=mode)
        print("📝 Logging enabled - outputs will be saved to file")
    else:
        print("📝 Logging disabled - no log file will be created")
    
    try:
        # Configure analysis (customize here)
        analysis_config = AnalysisConfig(level='full')
        
        # Check for command-line override
        if hasattr(args, 'no_analysis') and args.no_analysis:
            analysis_config = AnalysisConfig(enabled=False)
        elif hasattr(args, 'analysis_level'):
            analysis_config = AnalysisConfig(level=args.analysis_level)
        
        print("=" * 100)
        print("NetWeaver MODEL TRAINING")
        print("=" * 100)
        print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Mode: {mode.upper()} 🎯")
        print(f"Device: {args.device}")
        print(f"Model: {args.model}")
        print(f"Epochs: {args.epochs}")
        print(f"Logging: {'Disabled ⏭️' if disable_logging else 'Enabled ✅'}")
        print(f"Raw Data Directory: {raw_data_dir}")
        print(f"Processed Data Directory: {processed_data_dir}")
        print(f"Results Directory: {results_dir}")
        print("=" * 100)
        
        analysis_config.print_config()
        
        print("\n📂 Loading training data...")
        data_dict = load_training_data(processed_data_dir, raw_data_dir, config_dir, mode=mode)
        print(f"✅ Data loaded successfully from {mode} mode")
        print(f"   - Training samples: {data_dict['data']['train']['x1'].shape[0]}")
        print(f"   - Test samples: {data_dict['data']['test']['x1'].shape[0]}")
        print(f"   - Number of stocks: {len(data_dict['company_names'])}")
        
        print("\n🚀 Starting training process...")
        best_model, best_results_MRR, best_top_stocks, test_data, test_y, test_cls = train(
            args, data_dict, args.device, model_save_dir, mode=mode
        )
        
        elapsed_time = time.time() - start_time
        print(f"\n⏱️  Training completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        
        # Print training summary
        if best_results_MRR is not None:
            print("\n" + "="*100)
            print("TRAINING SUMMARY")
            print("="*100)
            print(f"Best Model Performance (MRR@10): {best_results_MRR[1][2]:.4f}")
            print("\nDetailed Results:")
            print(f"{'k':<5} {'MAE':<10} {'Accuracy':<12} {'MRR':<10} {'Precision':<10}")
            print("-" * 50)
            for i, k in enumerate([5, 10, 20]):
                result = best_results_MRR[i]
                print(f"{k:<5} {result[0]:<10.4f} {result[1]:<12.4f} {result[2]:<10.4f} {result[3]:<10.4f}")
        
        # Run analysis based on configuration
        analysis_results = run_analysis_if_enabled(
            config=analysis_config,
            model=best_model,
            test_data=test_data,
            test_y=test_y,
            test_cls=test_cls,
            company_names=data_dict["company_names"],
            sp500_df=data_dict["groups_df"],
            device=args.device,
            best_top_stocks=best_top_stocks
        )
        
        total_time = time.time() - start_time
        print(f"\n{'='*100}")
        print(f"⏱️  Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*100)
        print("✅ TRAINING AND ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*100)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user (Ctrl+C)")
        print("Cleaning up...")
        
    except Exception as e:
        print(f"\n{'='*100}")
        print("❌ ERROR DURING TRAINING")
        print("="*100)
        print(f"Error: {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        print("="*100)
        
    finally:
        # Restore original stdout and close log file only if logging was enabled
        if not disable_logging and log_file is not None and original_stdout is not None:
            restore_logger(log_file, original_stdout)
            print(f"\n📝 Training log saved successfully!")
            print(f"   Check the log file for complete training details.")
        elif disable_logging:
            print(f"\n⏭️  No log file created (logging was disabled)")