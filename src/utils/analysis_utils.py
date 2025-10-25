"""
NetWeaver Results Analysis Module

This module provides comprehensive analysis tools for model performance evaluation,
including daily top-k stock analysis, sector-wise analysis, and complete performance
metrics for all stocks and all test days.

Main Components:
- Daily top-k stock analysis
- Stock-wise and sector-wise performance metrics
- Direction accuracy and return prediction analysis
- Comprehensive visualization and reporting

Usage:
    from utils.analysis_utils import run_complete_analysis
    
    results = run_complete_analysis(
        model=model,
        test_data=test_data,
        test_y=test_y,
        test_cls=test_cls,
        company_names=company_names,
        sp500_df=sp500_df,
        device=device,
        best_top_stocks=best_top_stocks,
        ks_list=[5, 10, 20]
    )
"""

import numpy as np
import torch
from collections import Counter
from pathlib import Path


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def compute_stock_stats(stock):
    """
    Calculate direction and prediction correctness for a stock.
    
    Args:
        stock (dict): Dictionary containing stock prediction and actual values
        
    Returns:
        tuple: (pred_direction, actual_direction, pred_return_dir, actual_return_dir, 
                direction_correct, cls_correct)
    """
    pred_direction = "↑" if stock["pred_direction"] > 0.5 else "↓"
    actual_direction = "↑" if stock["actual_direction"] > 0 else "↓"
    pred_return_dir = "↑" if stock["pred_return"] > 0 else "↓"
    actual_return_dir = "↑" if stock["actual_return"] > 0 else "↓"
    direction_correct = (stock["pred_return"] > 0) == (stock["actual_return"] > 0)
    cls_correct = pred_direction == actual_direction
    return pred_direction, actual_direction, pred_return_dir, actual_return_dir, direction_correct, cls_correct


def print_stock(rank, stock, stats):
    """
    Print details of a single stock.
    
    Args:
        rank (int): Stock rank
        stock (dict): Stock information
        stats (tuple): Statistics computed from compute_stock_stats
    """
    pred_direction, actual_direction, pred_return_dir, actual_return_dir, direction_correct, cls_correct = stats
    print(
        f"{rank:>2}. {stock['company']:<8} "
        f"Pred Ret: {stock['pred_return']:>7.4f} ({pred_return_dir}) "
        f"Real Ret: {stock['actual_return']:>7.4f} ({actual_return_dir}) "
        f"| Pred Dir: {pred_direction} Real Dir: {actual_direction} "
        f"| Ret Match: {'✓' if direction_correct else '✗'} Dir Match: {'✓' if cls_correct else '✗'}"
    )


def compute_accuracy(pred, actual, threshold=0):
    """
    Calculate direction/class accuracy.
    
    Args:
        pred (np.ndarray): Predicted values
        actual (np.ndarray): Actual values
        threshold (float): Threshold for binary classification
        
    Returns:
        np.ndarray: Boolean array of correct predictions
    """
    return (pred > threshold) == (actual > threshold)


def compute_metrics(pred_returns, actual_returns, pred_cls, actual_cls):
    """
    Calculate overall metrics for a stock or day.
    
    Args:
        pred_returns (np.ndarray): Predicted returns
        actual_returns (np.ndarray): Actual returns
        pred_cls (np.ndarray): Predicted classifications
        actual_cls (np.ndarray): Actual classifications
    
    Returns:
        tuple: (return_dir_acc, cls_acc, mae)
    """
    return_dir_acc = np.mean(compute_accuracy(pred_returns, actual_returns))
    cls_acc = np.mean(compute_accuracy(pred_cls, actual_cls, threshold=0.5))
    mae = np.mean(np.abs(pred_returns - actual_returns))
    return return_dir_acc, cls_acc, mae


# ============================================================================
# DAILY TOP-K ANALYSIS
# ============================================================================

def print_daily_top_stocks_analysis(
    all_top_stocks_info,
    ks_list,
    num_days_to_show=5,
    sp500_df=None,
    test_y=None,
    test_cls=None,
):
    """
    Perform daily and overall Top-k stock analysis.
    
    Args:
        all_top_stocks_info (dict): Dictionary of top stocks for each k value
        ks_list (list): List of k values (e.g., [5, 10, 20])
        num_days_to_show (int): Number of first/last days to display
        sp500_df (DataFrame): DataFrame containing company-sector mapping
        test_y (np.ndarray): Actual returns
        test_cls (np.ndarray): Actual directions
    """
    print("\n" + "=" * 100)
    print("DAILY TOP STOCKS ANALYSIS")
    print("=" * 100)

    for k in ks_list:
        print(f"\n{'='*90}")
        print(f"Top-{k} Analysis")
        print(f"{'='*90}")
        total_days = len(all_top_stocks_info[k])

        # Function to print specific days
        def print_days(day_indices, label):
            print(f"\n🔸 {label} {len(day_indices)} DAYS:")
            for day_idx in day_indices:
                print(f"\n{'─'*90}")
                print(f"Day {day_idx + 1} - Top {k} Stocks:")
                print(f"{'─'*90}")
                for rank, stock in enumerate(all_top_stocks_info[k][day_idx], 1):
                    stats = compute_stock_stats(stock)
                    print_stock(rank, stock, stats)

        # Display first few days
        first_days = range(min(num_days_to_show, total_days))
        print_days(first_days, "FIRST")

        # Display last few days
        if total_days > num_days_to_show:
            last_days = range(max(0, total_days - num_days_to_show), total_days)
            print_days(last_days, "LAST")

        # Collect overall Top-k statistics
        stock_stats = {}
        sector_stats = {}
        total_return_accuracy = 0
        total_direction_accuracy = 0
        total_samples = 0

        for day_stocks in all_top_stocks_info[k]:
            for stock in day_stocks:
                company = stock["company"]
                _, _, _, _, return_correct, direction_correct = compute_stock_stats(stock)

                total_return_accuracy += return_correct
                total_direction_accuracy += direction_correct
                total_samples += 1

                # Stock statistics
                if company not in stock_stats:
                    stock_stats[company] = {"total": 0, "return_correct": 0, "cls_correct": 0}
                stock_stats[company]["total"] += 1
                stock_stats[company]["return_correct"] += return_correct
                stock_stats[company]["cls_correct"] += direction_correct

                # Sector statistics
                if sp500_df is not None and not sp500_df.empty:
                    sector_row = sp500_df[sp500_df["name"] == company]
                    if not sector_row.empty:
                        sector = sector_row.iloc[0]["group_equalized"]
                        if sector not in sector_stats:
                            sector_stats[sector] = {"total": 0, "return_correct": 0, "cls_correct": 0}
                        sector_stats[sector]["total"] += 1
                        sector_stats[sector]["return_correct"] += return_correct
                        sector_stats[sector]["cls_correct"] += direction_correct

        # Display overall statistics
        print(f"\n{'='*90}")
        print(f"📊 OVERALL STATISTICS (Top-{k})")
        print(f"{'='*90}")
        print(f"  Return Direction Accuracy: {(total_return_accuracy / total_samples) * 100:.2f}%")
        print(f"  Classification Accuracy: {(total_direction_accuracy / total_samples) * 100:.2f}%")
        print(f"  Total Predictions: {total_samples}")

        # Stock statistics
        print(f"\n{'─'*90}")
        print(f"📈 STOCK-WISE ACCURACY (Top-{k} selections)")
        print(f"{'─'*90}")
        print(f"{'Company':<10} | {'Frequency':>9} | {'Return Acc':>10} | {'Cls Acc':>7} | Total Selections")
        print(f"{'─'*90}")
        sorted_stocks = sorted(stock_stats.items(), key=lambda x: x[1]["total"], reverse=True)
        for company, stats in sorted_stocks[:15]:
            frequency_pct = (stats["total"] / total_days) * 100
            return_acc_pct = (stats["return_correct"] / stats["total"]) * 100
            cls_acc_pct = (stats["cls_correct"] / stats["total"]) * 100
            print(f"{company:<10} | {frequency_pct:>8.1f}% | {return_acc_pct:>9.1f}% | {cls_acc_pct:>6.1f}% | {stats['total']:>4d}/{total_days}")

        # Sector statistics
        if sector_stats:
            print(f"\n{'─'*90}")
            print(f"🏭 SECTOR-WISE ACCURACY (Top-{k} selections)")
            print(f"{'─'*90}")
            print(f"{'Sector':<15} | {'Frequency':>9} | {'Return Acc':>10} | {'Cls Acc':>7} | Total Selections")
            print(f"{'─'*90}")
            sorted_sectors = sorted(sector_stats.items(), key=lambda x: x[1]["total"], reverse=True)
            for sector, stats in sorted_sectors:
                frequency_pct = (stats["total"] / total_samples) * 100
                return_acc_pct = (stats["return_correct"] / stats["total"]) * 100
                cls_acc_pct = (stats["cls_correct"] / stats["total"]) * 100
                print(f"{sector:<15} | {frequency_pct:>8.1f}% | {return_acc_pct:>9.1f}% | {cls_acc_pct:>6.1f}% | {stats['total']:>4d}")

        # Most frequently selected companies
        print(f"\n{'─'*90}")
        print(f"🔝 Most Frequently Selected Stocks (Top-{k})")
        print(f"{'─'*90}")
        company_counts = Counter([stock["company"] for day_stocks in all_top_stocks_info[k] for stock in day_stocks])
        for company, count in company_counts.most_common(10):
            percentage = (count / total_days) * 100
            print(f"  {company:<10}: {count:>3}/{total_days} days ({percentage:>5.1f}%)")

    # Analysis of all days and stocks
    if test_y is not None and test_cls is not None:
        print("\n" + "=" * 100)
        print("🌟 COMPREHENSIVE ALL-STOCKS ALL-DAYS DISTRIBUTION")
        print("=" * 100)

        all_returns = np.array(test_y).flatten()
        all_cls = np.array(test_cls).flatten()

        print(f"\n{'─'*90}")
        print(f"Real Returns Distribution:")
        print(f"{'─'*90}")
        print(f"  Positive Returns: {np.sum(all_returns>0):>6} ({np.sum(all_returns>0)/len(all_returns)*100:>5.1f}%)")
        print(f"  Negative Returns: {np.sum(all_returns<0):>6} ({np.sum(all_returns<0)/len(all_returns)*100:>5.1f}%)")
        print(f"  Zero Returns:     {np.sum(all_returns==0):>6} ({np.sum(all_returns==0)/len(all_returns)*100:>5.1f}%)")
        print(f"  Mean Return:      {np.mean(all_returns):>12.6f}")
        print(f"  Std Return:       {np.std(all_returns):>12.6f}")
        print(f"  Min Return:       {np.min(all_returns):>12.6f}")
        print(f"  Max Return:       {np.max(all_returns):>12.6f}")

        print(f"\n{'─'*90}")
        print(f"Real Direction Distribution:")
        print(f"{'─'*90}")
        print(f"  Up Movements:   {np.sum(all_cls>0):>6} ({np.sum(all_cls>0)/len(all_cls)*100:>5.1f}%)")
        print(f"  Down Movements: {np.sum(all_cls<=0):>6} ({np.sum(all_cls<=0)/len(all_cls)*100:>5.1f}%)")


# ============================================================================
# COMPLETE ALL-STOCKS ALL-DAYS ANALYSIS
# ============================================================================

def analyze_all_stocks_all_days(
    model, test_data, test_y, test_cls, company_names=None, sp500_df=None, device=None
):
    """
    Comprehensive analysis of model performance for all stocks on all test days.
    
    Args:
        model: Trained PyTorch model
        test_data (list): List of test tensors [w1, w2, w3, w4]
        test_y (np.ndarray): Actual returns
        test_cls (np.ndarray): Actual directions
        company_names (list): List of company names
        sp500_df (DataFrame): DataFrame with sector information
        device: PyTorch device
        
    Returns:
        tuple: (stock_performance, sector_performance, daily_performance)
    """
    print("\n" + "=" * 100)
    print("🌟 COMPLETE ALL-STOCKS ALL-DAYS PERFORMANCE ANALYSIS")
    print("=" * 100)

    model.eval()
    test_w1, test_w2, test_w3, test_w4 = test_data
    num_days, num_stocks = test_y.shape

    all_reg_predictions = []
    all_cls_predictions = []

    # Step 1: Prediction
    print("\n🔄 Running predictions for all test days...")
    with torch.no_grad():
        for day in range(num_days):
            batch_weekly = [
                test_w[day].unsqueeze(0) 
                for test_w in [test_w1, test_w2, test_w3, test_w4]
            ][-3:]
            reg_pred, cls_pred = model(batch_weekly)
            all_reg_predictions.append(reg_pred.cpu().numpy())
            all_cls_predictions.append(cls_pred.cpu().numpy())

    all_reg_predictions = np.array(all_reg_predictions)
    all_cls_predictions = np.array(all_cls_predictions)
    actual_returns = np.array(test_y)
    actual_directions = np.array(test_cls)

    print(f"✅ Predictions completed: {all_reg_predictions.shape}")

    # Step 2: Overall statistics
    return_dir_acc, cls_acc, mae = compute_metrics(
        all_reg_predictions, actual_returns, 
        all_cls_predictions, actual_directions
    )
    
    print(f"\n{'='*90}")
    print(f"📊 OVERALL PERFORMANCE METRICS")
    print(f"{'='*90}")
    print(f"  Return Direction Accuracy: {return_dir_acc * 100:>6.2f}%")
    print(f"  Classification Accuracy:   {cls_acc * 100:>6.2f}%")
    print(f"  Mean Absolute Error (MAE): {mae:>12.6f}")
    print(f"  Total Predictions:         {num_days * num_stocks:>12,}")

    # Step 3: Daily performance
    daily_performance = []
    for day in range(num_days):
        day_metrics = compute_metrics(
            all_reg_predictions[day, :],
            actual_returns[day, :],
            all_cls_predictions[day, :],
            actual_directions[day, :],
        )
        daily_performance.append({
            "day": day + 1,
            "return_acc": day_metrics[0],
            "cls_acc": day_metrics[1],
            "mae": day_metrics[2],
            "avg_actual_return": np.mean(actual_returns[day, :]),
            "avg_pred_return": np.mean(all_reg_predictions[day, :]),
        })

    # Best and worst days
    for label, best in [("TOP 10 BEST DAYS", True), ("TOP 10 WORST DAYS", False)]:
        sorted_days = sorted(daily_performance, key=lambda x: x["return_acc"], reverse=best)[:10]
        print(f"\n{'─'*90}")
        print(f"📅 {label} (Return Direction Accuracy)")
        print(f"{'─'*90}")
        print(f"{'Rank':<5} {'Day':<5} | {'Return Acc':>11} | {'Cls Acc':>9} | {'MAE':>10} | {'Avg Actual':>11}")
        print(f"{'─'*90}")
        for i, d in enumerate(sorted_days, 1):
            print(f"{i:>4}. Day {d['day']:>3} | {d['return_acc']*100:>9.1f}% | "
                  f"{d['cls_acc']*100:>7.1f}% | {d['mae']:>10.5f} | {d['avg_actual_return']:>11.5f}")

    # Step 4: Stock-by-stock analysis
    stock_performance = []
    for stock_idx in range(num_stocks):
        company = company_names[stock_idx] if company_names and stock_idx < len(company_names) else f"Stock_{stock_idx}"
        return_dir_acc, cls_acc, stock_mae = compute_metrics(
            all_reg_predictions[:, stock_idx],
            actual_returns[:, stock_idx],
            all_cls_predictions[:, stock_idx],
            actual_directions[:, stock_idx],
        )
        
        # Find best and worst day for this stock
        daily_accuracies = [
            compute_accuracy(all_reg_predictions[day, stock_idx], actual_returns[day, stock_idx]) 
            for day in range(num_days)
        ]
        best_day = np.argmax(daily_accuracies) + 1
        worst_day = np.argmin(daily_accuracies) + 1
        
        sector = "Unknown"
        if sp500_df is not None and not sp500_df.empty:
            sector_row = sp500_df[sp500_df["name"] == company]
            if not sector_row.empty:
                sector = sector_row.iloc[0]["group_equalized"]

        stock_performance.append({
            "company": company,
            "return_dir_acc": return_dir_acc,
            "cls_acc": cls_acc,
            "mae": stock_mae,
            "avg_pred": np.mean(all_reg_predictions[:, stock_idx]),
            "avg_actual": np.mean(actual_returns[:, stock_idx]),
            "best_day": best_day,
            "worst_day": worst_day,
            "sector": sector
        })

    print(f"\n{'='*90}")
    print(f"📈 INDIVIDUAL STOCK PERFORMANCE")
    print(f"{'='*90}")
    print(f"{'Company':<10} | {'Return Acc':>10} | {'Cls Acc':>8} | {'MAE':>10} | {'Avg Pred':>9} | {'Avg Actual':>11} | {'Best':>4} | {'Worst':>5} | {'Sector':<15}")
    print(f"{'─'*90}")
    for s in sorted(stock_performance, key=lambda x: x["return_dir_acc"], reverse=True):
        print(f"{s['company']:<10} | {s['return_dir_acc']*100:>9.1f}% | {s['cls_acc']*100:>7.1f}% | "
              f"{s['mae']:>10.5f} | {s['avg_pred']:>9.5f} | {s['avg_actual']:>11.5f} | "
              f"{s['best_day']:>4} | {s['worst_day']:>5} | {s['sector']:<15}")

    # Step 5: Sector analysis
    sector_performance = {}
    if sp500_df is not None and not sp500_df.empty:
        for s in stock_performance:
            sector = s["sector"]
            if sector not in sector_performance:
                sector_performance[sector] = {
                    "return_dir_accs": [], 
                    "cls_accs": [], 
                    "maes": [], 
                    "count": 0
                }
            sector_performance[sector]["return_dir_accs"].append(s["return_dir_acc"])
            sector_performance[sector]["cls_accs"].append(s["cls_acc"])
            sector_performance[sector]["maes"].append(s["mae"])
            sector_performance[sector]["count"] += 1

        print(f"\n{'='*90}")
        print(f"🏭 SECTOR-WISE PERFORMANCE")
        print(f"{'='*90}")
        print(f"{'Sector':<20} | {'Count':>5} | {'Return Acc':>11} | {'Cls Acc':>9} | {'MAE':>10}")
        print(f"{'─'*90}")
        sorted_sectors = sorted(
            sector_performance.items(), 
            key=lambda x: np.mean(x[1]["return_dir_accs"]), 
            reverse=True
        )
        for sector, stats in sorted_sectors:
            print(f"{sector:<20} | {stats['count']:>5} | "
                  f"{np.mean(stats['return_dir_accs'])*100:>9.1f}% | "
                  f"{np.mean(stats['cls_accs'])*100:>7.1f}% | "
                  f"{np.mean(stats['maes']):>10.5f}")

    # Step 6: Real returns distribution
    all_returns_flat = actual_returns.flatten()
    print(f"\n{'='*90}")
    print(f"💹 REAL RETURNS DISTRIBUTION")
    print(f"{'='*90}")
    positive_returns = np.sum(all_returns_flat > 0)
    negative_returns = np.sum(all_returns_flat < 0)
    zero_returns = np.sum(all_returns_flat == 0)
    total_returns = len(all_returns_flat)
    print(f"  Positive: {positive_returns:>6} ({positive_returns/total_returns*100:>5.1f}%)")
    print(f"  Negative: {negative_returns:>6} ({negative_returns/total_returns*100:>5.1f}%)")
    print(f"  Zero:     {zero_returns:>6} ({zero_returns/total_returns*100:>5.1f}%)")
    print(f"  Mean:     {np.mean(all_returns_flat):>12.6f}")
    print(f"  Std:      {np.std(all_returns_flat):>12.6f}")
    print(f"  Min:      {np.min(all_returns_flat):>12.6f}")
    print(f"  Max:      {np.max(all_returns_flat):>12.6f}")

    return stock_performance, sector_performance, daily_performance


# ============================================================================
# FINAL ANALYSIS SUMMARY
# ============================================================================

def run_complete_analysis(
    model, test_data, test_y, test_cls, 
    company_names, sp500_df, device, 
    best_top_stocks=None, ks_list=[5, 10, 20]
):
    """
    Execute complete analysis - combining daily and overall analysis.
    
    Args:
        model: Trained model
        test_data: Test dataset
        test_y: Actual returns
        test_cls: Actual directions
        company_names: List of company names
        sp500_df: Sector information DataFrame
        device: PyTorch device
        best_top_stocks: Daily top-k stocks information (optional)
        ks_list: List of k values for top-k analysis
        
    Returns:
        tuple: (stock_performance, sector_performance, daily_performance) or None
    """
    # Check if model is actually a model object or a dictionary
    if isinstance(model, dict):
        print("⚠️  Received model dictionary instead of model object. Skipping analysis.")
        return

    if model is None:
        print("⚠️  No model provided. Skipping analysis.")
        return

    # Daily top-k analysis
    if best_top_stocks:
        print_daily_top_stocks_analysis(
            best_top_stocks,
            ks_list,
            num_days_to_show=5,
            sp500_df=sp500_df,
            test_y=test_y,
            test_cls=test_cls,
        )

    # Complete all-stocks analysis
    stock_perf, sector_perf, daily_perf = analyze_all_stocks_all_days(
        model, test_data, test_y, test_cls, company_names, sp500_df, device
    )

    # Final summary
    print("\n" + "=" * 100)
    print("🎯 FINAL ANALYSIS SUMMARY")
    print("=" * 100)

    if stock_perf:
        return_accs = [s["return_dir_acc"] for s in stock_perf]
        cls_accs = [s["cls_acc"] for s in stock_perf]

        print(f"\n📊 Model Performance Summary:")
        print(f"  Average Return Direction Accuracy: {np.mean(return_accs) * 100:>6.2f}%")
        print(f"  Average Classification Accuracy:   {np.mean(cls_accs) * 100:>6.2f}%")
        print(f"  Stocks with >60% Return Accuracy:  {sum(1 for acc in return_accs if acc > 0.6):>4} / {len(return_accs)}")
        print(f"  Stocks with >70% Return Accuracy:  {sum(1 for acc in return_accs if acc > 0.7):>4} / {len(return_accs)}")

        if sector_perf:
            print(f"  Number of Sectors:                 {len(sector_perf):>6}")
            best_sector = max(sector_perf.items(), key=lambda x: np.mean(x[1]["return_dir_accs"]))
            worst_sector = min(sector_perf.items(), key=lambda x: np.mean(x[1]["return_dir_accs"]))

            print(f"  Best Performing Sector:  {best_sector[0]:<15} ({np.mean(best_sector[1]['return_dir_accs']) * 100:.1f}%)")
            print(f"  Worst Performing Sector: {worst_sector[0]:<15} ({np.mean(worst_sector[1]['return_dir_accs']) * 100:.1f}%)")

    if daily_perf:
        print(f"  Total Test Days:                   {len(daily_perf):>6}")
        daily_return_accs = [d["return_acc"] for d in daily_perf]
        print(f"  Best Daily Return Accuracy:        {max(daily_return_accs) * 100:>6.1f}%")
        print(f"  Worst Daily Return Accuracy:       {min(daily_return_accs) * 100:>6.1f}%")

    return stock_perf, sector_perf, daily_perf


# Export public functions
__all__ = [
    'compute_stock_stats',
    'print_stock',
    'compute_accuracy',
    'compute_metrics',
    'print_daily_top_stocks_analysis',
    'analyze_all_stocks_all_days',
    'run_complete_analysis',
]