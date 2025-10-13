"""
Complete data processing pipeline for FinGAT stock prediction model.

This pipeline orchestrates the entire data preparation process:
- CUDA/CPU configuration detection and setup
- Stock category file creation with real sector information
- Stock data download/update from Yahoo Finance
- Graph edge file creation for GAT architecture
- Feature engineering and data preprocessing
- Train/test split generation with sliding windows
- Pickle file creation for model training

Usage:
    python data_pipeline.py              # Interactive data update
    python data_pipeline.py -f           # Force update all data
    python data_pipeline.py --force-update  # Force update all data
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
from utils.data_utils import (
    create_Stock_category_file,
    download_real_sp500_data,
    verify_files,
    get_reference_stock,
    fix_device_config,
    update_data_with_options,
    clean_old_pickle_files,
    get_sector_info,
)

# Use relative path that works on both Windows and Linux
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_dir = os.path.join(project_root, "data", "raw")
processed_dir = os.path.join(project_root, "data", "processed")

# Create data directories if they don't exist
os.makedirs(data_dir, exist_ok=True)
os.makedirs(processed_dir, exist_ok=True)
print(f"Using raw data directory: {data_dir}")
print(f"Using processed data directory: {processed_dir}")


def run_pipeline(force_data_update=False):
    """
    Execute the complete data processing pipeline.
    
    Performs the complete setup process:
    1. Detects and configures CUDA/CPU device
    2. Creates Stock_category.csv with sector information
    3. Downloads/updates stock data from Yahoo Finance
    4. Creates graph edge files for GAT architecture
    5. Processes data and creates model_data.pickle
    
    Args:
        force_data_update (bool): If True, forces update of all stock data
        
    Returns:
        bool: True if pipeline completed successfully
    """
    print("=== Complete FinGAT Data Processing Pipeline ===\n")

    # Step 1: Check CUDA availability and configure device
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"✅ CUDA available with {device_count} device(s)")
        if device_count == 1:
            print("⚠️ Only cuda:0 available, will update parse_arg.py")
            fix_device_config(use_cpu=False)  # Use cuda:0
        else:
            print(
                f"✅ Multiple CUDA devices available: cuda:0 to cuda:{device_count - 1}"
            )
    else:
        print("⚠️ CUDA not available, will set device to CPU")
        fix_device_config(use_cpu=True)

    # Step 2: Create Stock_category.csv with real sector information
    print("\nCreating data/raw/Stock_category.csv with real sector data...")
    create_Stock_category_file()

    # Step 3: Download/Update real stock data
    print("\n=== Stock Data Management ===")
    if force_data_update:
        print("Force updating all stock data...")
        success = download_real_sp500_data(force_update=True, min_age_days=0)
        if success:
            clean_old_pickle_files()
    else:
        # Interactive data update options
        success = update_data_with_options()

    if not success:
        print("❌ Real data download failed. Exiting...")
        return False

    # Step 4: Create edge files for graph structure
    print("\nCreating graph edge files...")
    num_sectors, stocks_per_sector, max_stocks, min_stocks = get_sector_info()
    print(f"Number of sectors: {num_sectors}")
    print(f"Stocks per sector: {stocks_per_sector}")
    print(f"Maximum stocks in a sector: {max_stocks}")
    print(f"Minimum stocks in a sector: {min_stocks}")
    create_graph_edges(num_sectors, max_stocks)

    # Step 5: Run data processing to create the pickle file
    print("\nRunning data preprocessing to create model_data.pickle...")
    try:
        process_data_and_create_pickle()
        print("✅ Successfully created model_data.pickle")
    except Exception as e:
        print(f"❌ Error creating pickle file: {e}")
        return False

    print("\n=== Pipeline Complete! ===")
    print("\n📁 Files created:")
    print("  ✅ Stock_category.csv")
    print("  ✅ SP500_dataset/ (100 stock CSV files)")
    print("  ✅ full_inner_edge.npy")
    print("  ✅ edge_10.npy")
    print("  ✅ inner1Sec_edge.npy")
    print("  ✅ outer_edge.npy")
    print("  ✅ data/processed/model_data.pickle")

    print("\n🚀 Next step: Run python train.py")

    # Verify files exist
    verification_passed = verify_files()
    return verification_passed


def create_graph_edges(num_sectors, stocks_per_sector):
    """
    Create edge files for graph structure used in GAT architecture.
    
    Generates four types of edge files:
    - full_inner_edge.npy: All within-sector connections (bidirectional)
    - edge_10.npy: Subset of inner edges (50% of full_inner_edge)
    - inner1Sec_edge.npy: Small graph for single sector pooling
    - outer_edge.npy: Between-sector connections (bidirectional)
    
    Args:
        num_sectors (int): Total number of sectors
        stocks_per_sector (int): Number of stocks per sector
    """
    # full_inner_edge.npy - within sector connections
    inner_edges = []

    for sector in range(num_sectors):
        sector_start = sector * stocks_per_sector
        for i in range(stocks_per_sector):
            for j in range(i + 1, stocks_per_sector):
                stock_i = sector_start + i
                stock_j = sector_start + j
                inner_edges.append([stock_i, stock_j])
                inner_edges.append([stock_j, stock_i])  # Bidirectional

    inner_edges_array = np.array(inner_edges)
    np.save(os.path.join(data_dir, "full_inner_edge.npy"), inner_edges_array)
    print(f"  ✅ data/raw/full_inner_edge.npy ({len(inner_edges_array)} edges)")

    # edge_10.npy - subset of inner edges (50%)
    edge_10_array = inner_edges_array[: len(inner_edges_array) // 2]
    np.save(os.path.join(data_dir, "edge_10.npy"), edge_10_array)
    print(f"  ✅ data/raw/edge_10.npy ({len(edge_10_array)} edges)")

    # inner1Sec_edge.npy - small graph for pooling
    inner_edge21Sec = []
    for i in range(stocks_per_sector):
        for j in range(i + 1, stocks_per_sector):
            inner_edge21Sec.append([i, j])
            inner_edge21Sec.append([j, i])

    inner1Sec_edge = np.array(inner_edge21Sec)
    np.save(os.path.join(data_dir, "inner1Sec_edge.npy"), inner1Sec_edge)
    print(f"  ✅ data/raw/inner1Sec_edge.npy ({len(inner1Sec_edge)} edges)")

    # outer_edge.npy - between sector connections
    outer_edges = []
    for i in range(num_sectors):
        for j in range(i + 1, num_sectors):
            outer_edges.append([i, j])
            outer_edges.append([j, i])  # Bidirectional

    outer_edges_array = np.array(outer_edges)
    np.save(os.path.join(data_dir, "outer_edge.npy"), outer_edges_array)
    print(f"  ✅ data/raw/outer_edge.npy ({len(outer_edges_array)} edges)")


def process_data_and_create_pickle():
    """
    Process stock data and create pickle file for model training.
    
    This function performs:
    1. Loads stock price data and aligns dates across all stocks
    2. Computes features: normalized close, return ratio, moving averages
    3. Creates one-hot encoded sector labels
    4. Generates train/test splits (20%/80%)
    5. Creates sliding window sequences (4 weeks)
    6. Saves processed data to data/processed/model_data.pickle
    
    The pickle file contains:
    - train: Dictionary with x1-x4 (weekly sequences) and y labels
    - test: Dictionary with x1-x4 (weekly sequences) and y labels
    
    Data shapes:
    - x1-x4: (samples, num_stocks, 7 days, num_features)
    - y_return_ratio: (samples, num_stocks)
    - y_up_or_down: (samples, num_stocks)
    
    Raises:
        ValueError: If insufficient stock data is available
    """
    print("  Loading stock data...")

    # Load Stock_category.csv
    SP500_name = pd.read_csv(os.path.join(data_dir, "Stock_category.csv"))

    # Load stock price data
    SP500_stock = {}
    dataset_dir = os.path.join(data_dir, "SP500_dataset")
    
    for target in SP500_name["company"]:
        file_path = os.path.join(dataset_dir, f"{target}.csv")
        if not os.path.exists(file_path):
            print(f"  ⚠️ Skipping {target} - CSV file not found")
            continue

        da = {}
        da["category"] = SP500_name[SP500_name.company == target]["category"].iloc[0]
        da["stock_price"] = pd.read_csv(file_path)
        SP500_stock[target] = da

    if len(SP500_stock) < 80:
        raise ValueError(
            f"Not enough stock data available. Found only {len(SP500_stock)} stocks with data. Need at least 80."
        )
    
    # Find reference stock (stock with shortest data length)
    reference_stock = get_reference_stock()

    # Align all stocks to have same dates (use reference stock)
    need_day = np.array(SP500_stock[reference_stock]["stock_price"]["Date"])
    for target in list(SP500_stock.keys()):
        try:
            SP500_stock[target]["stock_price"] = SP500_stock[target]["stock_price"][
                SP500_stock[target]["stock_price"]["Date"].isin(need_day)
            ].reset_index(drop=True)

            if len(SP500_stock[target]["stock_price"]) < 100:
                print(f"  ⚠️ Removing {target} - insufficient data after date alignment")
                del SP500_stock[target]
                continue

            SP500_stock[target]["stock_price"].index = SP500_stock[target][
                "stock_price"
            ]["Date"]
        except Exception as e:
            print(f"  ⚠️ Error processing {target}: {e} - will skip this stock")
            del SP500_stock[target]

    if len(SP500_stock) < 80:
        raise ValueError(
            f"Not enough stocks after date alignment. Only {len(SP500_stock)} stocks have sufficient data."
        )

    print(f"  Successfully loaded {len(SP500_stock)} stocks with valid data")
    print("  Computing features...")

    # Normalize stock prices using StandardScaler
    normalize_scalar = {}
    for target in SP500_stock.keys():
        scaler = StandardScaler()
        nor_data = scaler.fit_transform(
            np.array(SP500_stock[target]["stock_price"]["Close"]).reshape(-1, 1)
        ).ravel()
        SP500_stock[target]["stock_price"]["nor_close"] = nor_data
        normalize_scalar[target] = scaler

    # Calculate return ratio: (price_t - price_t-1) / price_t-1
    for target in SP500_stock.keys():
        return_tratio = []
        data = np.array(SP500_stock[target]["stock_price"]["Close"])
        for i in range(len(data)):
            if i == 0:
                return_tratio.append(0)
            else:
                return_tratio.append((data[i] - data[i - 1]) / data[i - 1])
        SP500_stock[target]["stock_price"]["return ratio"] = return_tratio
    
    # Feature: relative price differences (open/close/high/low vs close)
    for target in SP500_stock.keys():
        function = lambda x, y: (x / y) - 1
        data = SP500_stock[target]["stock_price"]
        data["c_open"] = list(map(function, data["Open"], data["Close"]))
        data["c_high"] = list(map(function, data["High"], data["Close"]))
        data["c_low"] = list(map(function, data["Low"], data["Close"]))

    # Moving averages (5, 10, 15, 20, 25, 30 days)
    for target in SP500_stock.keys():
        data = SP500_stock[target]["stock_price"]["Close"]
        for i in [5, 10, 15, 20, 25, 30]:
            q = []
            for day in range(len(data)):
                if day >= i - 1:
                    q.append(
                        (np.mean(data.iloc[day - i + 1 : day + 1]) / data.iloc[day]) - 1
                    )
                if day < i - 1:
                    q.append(0)
            SP500_stock[target]["stock_price"]["%s-days" % (i)] = q

    # Category labels (one-hot encoding)
    for target in SP500_stock.keys():
        for label in SP500_name["category"].unique():
            cate = SP500_stock[target]["category"]
            if label != cate:
                SP500_stock[target]["stock_price"]["label_%s" % (label)] = 0
            if label == cate:
                SP500_stock[target]["stock_price"]["label_%s" % (label)] = 1

    # Extract features (exclude first 30 days for moving average warmup)
    features = {}
    for target in SP500_stock.keys():
        features[target] = (
            SP500_stock[target]["stock_price"].iloc[30:, 7:].reset_index(drop=True)
        )

    # Create binary labels: 1 if return >= 0, else 0
    Y_buy_or_not = {}
    for target in SP500_stock.keys():
        Y_buy_or_not[target] = (features[target]["return ratio"] >= 0) * 1

    print("  Creating train/test splits...")

    # Training & Testing split (20% train, 80% test)
    train_size = 0.2
    test_size = 0.8
    days = len(features[reference_stock])
    train_day = int(days * train_size)

    # Split data
    train_data = {}
    test_data = {}
    train_Y_buy_or_not = {}
    test_Y_buy_or_not = {}

    for i in SP500_stock.keys():
        train_data[i] = features[i].iloc[:train_day, :]
        train_Y_buy_or_not[i] = Y_buy_or_not[i][:train_day]
        test_data[i] = features[i].iloc[train_day:, :]
        test_Y_buy_or_not[i] = Y_buy_or_not[i][train_day:]

    # Create sliding window sequences
    def create_sliding_windows(week):
        """
        Generate sliding window sequences for training and testing.
        
        Creates 4 weeks of overlapping 7-day sequences for each sample.
        Each week is offset by 1 day from the previous week.
        
        Args:
            week (int): Number of weeks (currently fixed at 4)
            
        Returns:
            dict: Contains 'train' and 'test' dictionaries with sequences
        """
        max_weeks = 4

        # Prepare training data
        train = {}
        train_samples = len(train_data[reference_stock]) - 7 - (max_weeks - 2) - 1
        if train_samples <= 0:
            raise ValueError(
                f"Not enough training data. Need at least {7 + max_weeks} days"
            )

        # Generate sequences for each week
        for w in range(max_weeks):
            train_x = []
            for tr_ind in range(train_samples):
                tr = []
                for target in SP500_stock.keys():
                    data = train_data[target]
                    tr.append(data.iloc[tr_ind + w : tr_ind + w + 7, :].values)
                train_x.append(tr)
            train["x%s" % (w + 1)] = np.array(train_x)

        # Generate labels (predict day after last week)
        train_y1, train_y2 = [], []
        for tr_ind in range(train_samples):
            tr_y1, tr_y2 = [], []
            for target in SP500_stock.keys():
                data = train_data[target]
                tr_y1.append(data["return ratio"].iloc[tr_ind + (max_weeks - 1) + 7])
                tr_y2.append(
                    train_Y_buy_or_not[target].iloc[tr_ind + (max_weeks - 1) + 7]
                )
            train_y1.append(tr_y1)
            train_y2.append(tr_y2)
        train["y_return ratio"] = np.array(train_y1)
        train["y_up_or_down"] = np.array(train_y2)

        # Prepare testing data (same structure as training)
        test = {}
        test_samples = len(test_data[reference_stock]) - 7 - (max_weeks - 2) - 1
        if test_samples <= 0:
            raise ValueError(
                f"Not enough test data. Need at least {7 + max_weeks} days"
            )

        for w in range(max_weeks):
            test_x = []
            for te_ind in range(test_samples):
                te = []
                for target in SP500_stock.keys():
                    data = test_data[target]
                    te.append(data.iloc[te_ind + w : te_ind + w + 7, :].values)
                test_x.append(te)
            test["x%s" % (w + 1)] = np.array(test_x)

        test_y1, test_y2 = [], []
        for te_ind in range(test_samples):
            te_y1, te_y2 = [], []
            for target in SP500_stock.keys():
                data = test_data[target]
                te_y1.append(data["return ratio"].iloc[te_ind + (max_weeks - 1) + 7])
                te_y2.append(
                    test_Y_buy_or_not[target].iloc[te_ind + (max_weeks - 1) + 7]
                )
            test_y1.append(te_y1)
            test_y2.append(te_y2)
        test["y_return ratio"] = np.array(test_y1)
        test["y_up_or_down"] = np.array(test_y2)

        data = {"train": train, "test": test}
        return data

    print("  Generating sliding windows...")
    final_data = create_sliding_windows(4)

    print("  Saving pickle file...")
    with open(os.path.join(processed_dir, "model_data.pickle"), "wb") as f:
        pickle.dump(final_data, f)

    # Print data shapes for verification
    print("  Data shapes:")
    print(f"    Train samples: {final_data['train']['x1'].shape[0]}")
    print(f"    Test samples: {final_data['test']['x1'].shape[0]}")
    print(f"    Companies: {final_data['train']['x1'].shape[1]}")
    print(f"    Features: {final_data['train']['x1'].shape[3]}")

    # Verify all 4 weeks are present
    print("  Available weeks:")
    for week_num in range(1, 5):
        week_key = f"x{week_num}"
        if week_key in final_data["train"]:
            print(f"    OK {week_key}: {final_data['train'][week_key].shape}")
        else:
            print(f"    MISSING {week_key}")


def main():
    """
    Main entry point for the data pipeline script.
    
    Parses command line arguments and executes the pipeline.
    """
    print("Usage:")
    print("  python data_pipeline.py          # Interactive data update")
    print("  python data_pipeline.py -f       # Force update all data")
    print("  python data_pipeline.py --force-update  # Force update all data")
    print()

    force_update = False
    if len(sys.argv) > 1:
        if "--force-update" in sys.argv or "-f" in sys.argv:
            force_update = True

    success = run_pipeline(force_data_update=force_update)

    if success:
        print("\n" + "=" * 60)
        print("DATA PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nRun: python train.py")
    else:
        print("\n" + "=" * 60)
        print("PIPELINE FAILED")
        print("=" * 60)
        print("Pipeline could not be completed due to missing or invalid files.")


if __name__ == "__main__":
    main()