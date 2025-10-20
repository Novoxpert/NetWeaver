"""
Complete data processing pipeline for FinGAT stock prediction model with API.

This pipeline orchestrates the entire data preparation process:
- CUDA/CPU configuration detection and setup
- Load stock information from equal_groups_40.csv
- Fetch stock data with embeddings from custom API
- Graph edge file creation for GAT architecture
- Feature engineering and data preprocessing
- Train/test split generation with sliding windows
- Pickle file creation for model training

Usage:
    python data_pipeline.py --start 2020-01-01 --end 2025-10-20
    python data_pipeline.py --start 2020-01-01 --end 2025-10-20 --force-update
    python data_pipeline.py --start 2020-01-01 --end 2025-10-20 --no-force-update
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
import argparse
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
import torch

# Import API client
from api.api_client import get_data_for_date_range, load_stock_categories

# Use relative path that works on both Windows and Linux
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_dir = os.path.join(project_root, "data", "raw")
processed_dir = os.path.join(project_root, "data", "processed")
config_dir = os.path.join(project_root, "config")

# Create data directories if they don't exist
os.makedirs(data_dir, exist_ok=True)
os.makedirs(processed_dir, exist_ok=True)
print(f"Using raw data directory: {data_dir}")
print(f"Using processed data directory: {processed_dir}")


def fix_device_config(use_cpu=False):
    """Fix device configuration in parse_arg.py."""
    try:
        parse_arg_path = os.path.join(script_dir, "parse_arg.py")
        with open(parse_arg_path, "r", encoding="utf-8") as f:
            content = f.read()

        if use_cpu:
            content = content.replace('default="cuda:1"', 'default="cpu"')
            content = content.replace('default="cuda:0"', 'default="cpu"')
            print("  Updated parse.arg.py: device -> cpu")
        else:
            content = content.replace('default="cuda:1"', 'default="cuda:0"')
            content = content.replace('default="cpu"', 'default="cuda:0"')
            print("  Updated parse.arg.py: device -> cuda:0")

        with open(parse_arg_path, "w", encoding="utf-8") as f:
            f.write(content)

    except Exception as e:
        print(f"  Could not update parse.arg.py: {e}")


def create_Stock_category_file():
    """
    Create Stock_category.csv from equal_groups_40.csv.
    This converts the format to match the expected structure.
    """
    try:
        # Load equal_groups_40.csv
        equal_groups_path = os.path.join(config_dir, "equal_groups_40.csv")
        if not os.path.exists(equal_groups_path):
            print(f"❌ Error: {equal_groups_path} not found!")
            return False
        
        df = pd.read_csv(equal_groups_path)
        
        # Create Stock_category.csv with format: company, category
        stock_category = pd.DataFrame({
            'company': df['symbol'],
            'category': df['group_equalized']
        })
        
        output_path = os.path.join(data_dir, "Stock_category.csv")
        stock_category.to_csv(output_path, index=False)
        print(f"✅ Created {output_path} with {len(stock_category)} stocks")
        return True
        
    except Exception as e:
        print(f"❌ Error creating Stock_category.csv: {e}")
        return False


def fetch_data_from_api(start_date, end_date, force_update=True):
    """
    Fetch stock data with embeddings from custom API.
    
    Args:
        start_date (str): Start date in format YYYY-MM-DD
        end_date (str): End date in format YYYY-MM-DD
        force_update (bool): If True, fetch even if data exists
        
    Returns:
        bool: True if successful
    """
    print("\n=== Fetching Data from API ===")
    print(f"Date range: {start_date} to {end_date}")
    
    # Check if data already exists
    dataset_dir = os.path.join(data_dir, "stock_data")
    if os.path.exists(dataset_dir) and not force_update:
        csv_files = [f for f in os.listdir(dataset_dir) if f.endswith('.csv')]
        if len(csv_files) > 0:
            print(f"Found {len(csv_files)} existing data files")
            print("Use --force-update to force update")
            return True
    
    # Fetch from API
    try:
        df, names, sectors = get_data_for_date_range(
            start_date=start_date,
            end_date=end_date,
            output_dir=dataset_dir
        )
        
        if df is None or len(df) == 0:
            print("❌ No data received from API")
            return False
        
        print(f"✅ Successfully fetched {len(df)} records for {df['symbol'].nunique()} stocks")
        return True
        
    except Exception as e:
        print(f"❌ Error fetching from API: {e}")
        return False


def get_sector_info():
    """
    Read sector information from equal_groups_40.csv.
    
    Returns:
        tuple: (num_sectors, stocks_per_sector, max_stocks, min_stocks)
    """
    try:
        equal_groups_path = os.path.join(config_dir, "equal_groups_40.csv")
        df = pd.read_csv(equal_groups_path)
        
        num_sectors = df["group_equalized"].nunique()
        stocks_per_sector = df.groupby("group_equalized")["symbol"].count().to_dict()
        max_stocks = max(stocks_per_sector.values())
        min_stocks = min(stocks_per_sector.values())
        
        return num_sectors, stocks_per_sector, max_stocks, min_stocks
    except Exception as e:
        print(f"Error reading sector info: {e}")
        return 8, {}, 5, 5


def create_graph_edges(num_sectors, max_stocks):
    """Create edge files for graph structure used in GAT architecture."""
    stocks_per_sector = max_stocks
    
    # full_inner_edge.npy - within sector connections
    inner_edges = []
    for sector in range(num_sectors):
        sector_start = sector * stocks_per_sector
        for i in range(stocks_per_sector):
            for j in range(i + 1, stocks_per_sector):
                stock_i = sector_start + i
                stock_j = sector_start + j
                inner_edges.append([stock_i, stock_j])
                inner_edges.append([stock_j, stock_i])

    inner_edges_array = np.array(inner_edges)
    np.save(os.path.join(data_dir, "full_inner_edge.npy"), inner_edges_array)
    print(f"  ✅ full_inner_edge.npy ({len(inner_edges_array)} edges)")

    # edge_10.npy - subset of inner edges (50%)
    edge_10_array = inner_edges_array[: len(inner_edges_array) // 2]
    np.save(os.path.join(data_dir, "edge_10.npy"), edge_10_array)
    print(f"  ✅ edge_10.npy ({len(edge_10_array)} edges)")

    # inner1Sec_edge.npy - small graph for pooling
    inner_edge21Sec = []
    for i in range(stocks_per_sector):
        for j in range(i + 1, stocks_per_sector):
            inner_edge21Sec.append([i, j])
            inner_edge21Sec.append([j, i])

    inner1Sec_edge = np.array(inner_edge21Sec)
    np.save(os.path.join(data_dir, "inner1Sec_edge.npy"), inner1Sec_edge)
    print(f"  ✅ inner1Sec_edge.npy ({len(inner1Sec_edge)} edges)")

    # outer_edge.npy - between sector connections
    outer_edges = []
    for i in range(num_sectors):
        for j in range(i + 1, num_sectors):
            outer_edges.append([i, j])
            outer_edges.append([j, i])

    outer_edges_array = np.array(outer_edges)
    np.save(os.path.join(data_dir, "outer_edge.npy"), outer_edges_array)
    print(f"  ✅ outer_edge.npy ({len(outer_edges_array)} edges)")


def process_data_and_create_pickle():
    """
    Process stock data with embeddings and create pickle file for model training.
    
    Now includes:
    - Date, Open, High, Low, Close, Volume (OHLCV)
    - Fused embedding (64 dimensions)
    - All previous features (normalized close, return ratio, moving averages, etc.)
    """
    print("  Loading stock data from API...")

    # Load Stock_category.csv
    SP500_name = pd.read_csv(os.path.join(data_dir, "Stock_category.csv"))
    
    # Load stock data with embeddings
    SP500_stock = {}
    dataset_dir = os.path.join(data_dir, "stock_data")
    
    for target in SP500_name["company"]:
        file_path = os.path.join(dataset_dir, f"{target.replace(':', '_')}.csv")
        if not os.path.exists(file_path):
            print(f"  ⚠️ Skipping {target} - CSV file not found")
            continue

        try:
            da = {}
            da["category"] = SP500_name[SP500_name.company == target]["category"].iloc[0]
            stock_df = pd.read_csv(file_path)
            
            # Check if required columns exist
            if 'Date' not in stock_df.columns or 'Close' not in stock_df.columns:
                print(f"  ⚠️ Skipping {target} - Missing required columns")
                continue
            
            da["stock_price"] = stock_df
            SP500_stock[target] = da
        except Exception as e:
            print(f"  ⚠️ Error loading {target}: {e}")
            continue

    if len(SP500_stock) < 10:
        raise ValueError(
            f"Not enough stock data available. Found only {len(SP500_stock)} stocks. Need at least 10."
        )
    
    # Find reference stock (stock with shortest data length)
    min_length = float('inf')
    reference_stock = None
    for target, data in SP500_stock.items():
        length = len(data["stock_price"])
        if length < min_length:
            min_length = length
            reference_stock = target
    
    print(f"  Reference stock: {reference_stock} ({min_length} records)")

    # Align all stocks to have same dates
    need_day = np.array(SP500_stock[reference_stock]["stock_price"]["Date"])
    for target in list(SP500_stock.keys()):
        try:
            SP500_stock[target]["stock_price"] = SP500_stock[target]["stock_price"][
                SP500_stock[target]["stock_price"]["Date"].isin(need_day)
            ].reset_index(drop=True)

            if len(SP500_stock[target]["stock_price"]) < 30:
                print(f"  ⚠️ Removing {target} - insufficient data after alignment")
                del SP500_stock[target]
                continue

            SP500_stock[target]["stock_price"].index = SP500_stock[target]["stock_price"]["Date"]
        except Exception as e:
            print(f"  ⚠️ Error processing {target}: {e}")
            del SP500_stock[target]

    if len(SP500_stock) < 10:
        raise ValueError(
            f"Not enough stocks after alignment. Only {len(SP500_stock)} stocks remain."
        )

    print(f"  Successfully loaded {len(SP500_stock)} stocks with valid data")
    print("  Computing features...")

    # Normalize stock prices
    normalize_scalar = {}
    for target in SP500_stock.keys():
        scaler = StandardScaler()
        nor_data = scaler.fit_transform(
            np.array(SP500_stock[target]["stock_price"]["Close"]).reshape(-1, 1)
        ).ravel()
        SP500_stock[target]["stock_price"]["nor_close"] = nor_data
        normalize_scalar[target] = scaler

    # Calculate return ratio
    for target in SP500_stock.keys():
        return_ratio = []
        data = np.array(SP500_stock[target]["stock_price"]["Close"])
        for i in range(len(data)):
            if i == 0:
                return_ratio.append(0)
            else:
                prev = data[i - 1]
                if prev == 0 or np.isnan(prev):
                    return_ratio.append(0)
                else:
                    return_ratio.append((data[i] - prev) / prev)
        SP500_stock[target]["stock_price"]["return ratio"] = return_ratio
    
    # Relative price differences (if Open/High/Low available)
    for target in SP500_stock.keys():
        data = SP500_stock[target]["stock_price"]
        if 'Open' in data.columns:
            mask = (data['Close'] != 0) & (~data['Close'].isna())
            data.loc[mask, "c_open"] = (data.loc[mask, "Open"] / data.loc[mask, "Close"]) - 1
            data["c_open"] = data["c_open"].fillna(0)
        else:
            data["c_open"] = 0
            
        if 'High' in data.columns:
            mask = (data['Close'] != 0) & (~data['Close'].isna())
            data.loc[mask, "c_high"] = (data.loc[mask, "High"] / data.loc[mask, "Close"]) - 1
            data["c_high"] = data["c_high"].fillna(0)
        else:
            data["c_high"] = 0
            
        if 'Low' in data.columns:
            mask = (data['Close'] != 0) & (~data['Close'].isna())
            data.loc[mask, "c_low"] = (data.loc[mask, "Low"] / data.loc[mask, "Close"]) - 1
            data["c_low"] = data["c_low"].fillna(0)
        else:
            data["c_low"] = 0

    # Moving averages
    for target in SP500_stock.keys():
        data = np.array(SP500_stock[target]["stock_price"]["Close"])
        for i in [5, 10, 15, 20, 25, 30]:
            q = []
            for day in range(len(data)):
                if day >= i - 1:
                    slice_data = data[day - i + 1 : day + 1]
                    mean = np.mean(slice_data)
                    curr = data[day]
                    if curr == 0 or np.isnan(curr) or np.isnan(mean):
                        q.append(0)
                    else:
                        q.append((mean / curr) - 1)
                else:
                    q.append(0)
            SP500_stock[target]["stock_price"][f"{i}-days"] = q

    # Category labels (one-hot encoding)
    for target in SP500_stock.keys():
        for label in SP500_name["category"].unique():
            cate = SP500_stock[target]["category"]
            SP500_stock[target]["stock_price"][f"label_{label}"] = 1 if label == cate else 0

    # Extract features (skip first 30 days for moving average warmup)
    features = {}
    for target in SP500_stock.keys():
        # Select numeric columns only (skip Date and non-numeric)
        numeric_cols = SP500_stock[target]["stock_price"].select_dtypes(include=[np.number]).columns
        features[target] = SP500_stock[target]["stock_price"][numeric_cols].iloc[30:].reset_index(drop=True)

    # Create binary labels
    Y_buy_or_not = {}
    for target in SP500_stock.keys():
        Y_buy_or_not[target] = (features[target]["return ratio"] >= 0) * 1

    print("  Creating train/test splits...")

    # Training & Testing split (20% train, 80% test)
    train_size = 0.2
    days = len(features[reference_stock])
    
    print("days = features")
    # ,features["NASDAQ:AAPL"] )
    if "NASDAQ:AAPL" in features:
        aapl_features_path = os.path.join(processed_dir, "NASDAQ_AAPL_features.txt")
        features["NASDAQ:AAPL"].to_csv(aapl_features_path, sep='\t', index=False)
        print(f"  ✅ Saved NASDAQ:AAPL features to {aapl_features_path}")
    else:
        print("  ⚠️ NASDAQ:AAPL not found in features")
    train_day = int(days * train_size)

    train_data = {}
    test_data = {}
    train_Y_buy_or_not = {}
    test_Y_buy_or_not = {}

    for i in SP500_stock.keys():
        train_data[i] = features[i].iloc[:train_day, :]
        train_Y_buy_or_not[i] = Y_buy_or_not[i][:train_day]
        test_data[i] = features[i].iloc[train_day:, :]
        test_Y_buy_or_not[i] = Y_buy_or_not[i][train_day:]

    # Create sliding windows
    def create_sliding_windows(week):
        max_weeks = 4
        train = {}
        train_samples = len(train_data[reference_stock]) - 7 - (max_weeks - 2) - 1
        
        if train_samples <= 0:
            raise ValueError(f"Not enough training data. Need at least {7 + max_weeks} days")

        for w in range(max_weeks):
            train_x = []
            for tr_ind in range(train_samples):
                tr = []
                for target in SP500_stock.keys():
                    data = train_data[target]
                    tr.append(data.iloc[tr_ind + w : tr_ind + w + 7, :].values)
                train_x.append(tr)
            train[f"x{w + 1}"] = np.array(train_x)

        train_y1, train_y2 = [], []
        for tr_ind in range(train_samples):
            tr_y1, tr_y2 = [], []
            for target in SP500_stock.keys():
                data = train_data[target]
                tr_y1.append(data["return ratio"].iloc[tr_ind + (max_weeks - 1) + 7])
                tr_y2.append(train_Y_buy_or_not[target].iloc[tr_ind + (max_weeks - 1) + 7])
            train_y1.append(tr_y1)
            train_y2.append(tr_y2)
        train["y_return ratio"] = np.array(train_y1)
        train["y_up_or_down"] = np.array(train_y2)

        test = {}
        test_samples = len(test_data[reference_stock]) - 7 - (max_weeks - 2) - 1
        
        if test_samples <= 0:
            raise ValueError(f"Not enough test data. Need at least {7 + max_weeks} days")

        for w in range(max_weeks):
            test_x = []
            for te_ind in range(test_samples):
                te = []
                for target in SP500_stock.keys():
                    data = test_data[target]
                    te.append(data.iloc[te_ind + w : te_ind + w + 7, :].values)
                test_x.append(te)
            test[f"x{w + 1}"] = np.array(test_x)

        test_y1, test_y2 = [], []
        for te_ind in range(test_samples):
            te_y1, te_y2 = [], []
            for target in SP500_stock.keys():
                data = test_data[target]
                te_y1.append(data["return ratio"].iloc[te_ind + (max_weeks - 1) + 7])
                te_y2.append(test_Y_buy_or_not[target].iloc[te_ind + (max_weeks - 1) + 7])
            test_y1.append(te_y1)
            test_y2.append(te_y2)
        test["y_return ratio"] = np.array(test_y1)
        test["y_up_or_down"] = np.array(test_y2)

        return {"train": train, "test": test}

    print("  Generating sliding windows...")
    final_data = create_sliding_windows(4)

    print("  Saving pickle file...")
    with open(os.path.join(processed_dir, "model_data.pickle"), "wb") as f:
        pickle.dump(final_data, f)

    print("  Data shapes:")
    print(f"    Train samples: {final_data['train']['x1'].shape[0]}")
    print(f"    Test samples: {final_data['test']['x1'].shape[0]}")
    print(f"    Companies: {final_data['train']['x1'].shape[1]}")
    print(f"    Features: {final_data['train']['x1'].shape[3]}")


def run_pipeline(start_date, end_date, force_data_update=True):
    """Execute the complete data processing pipeline."""
    print("=== Complete FinGAT Data Processing Pipeline (API Version) ===\n")

    # Step 1: Check CUDA availability
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"✅ CUDA available with {device_count} device(s)")
        if device_count == 1:
            print("⚠️ Only cuda:0 available, will update parse.arg.py")
            fix_device_config(use_cpu=False)
        else:
            print(f"✅ Multiple CUDA devices: cuda:0 to cuda:{device_count - 1}")
    else:
        print("⚠️ CUDA not available, will set device to CPU")
        fix_device_config(use_cpu=True)

    # Step 2: Create Stock_category.csv from equal_groups_40.csv
    print("\nCreating Stock_category.csv from equal_groups_40.csv...")
    if not create_Stock_category_file():
        print("❌ Failed to create Stock_category.csv")
        return False

    # Step 3: Fetch data from API
    success = fetch_data_from_api(
        start_date=start_date,
        end_date=end_date,
        force_update=force_data_update
    )
    
    if not success:
        print("❌ Data fetch failed. Exiting...")
        return False

    # Step 4: Create edge files
    print("\nCreating graph edge files...")
    num_sectors, stocks_per_sector, max_stocks, min_stocks = get_sector_info()
    print(f"Number of sectors: {num_sectors}")
    print(f"Maximum stocks in a sector: {max_stocks}")
    create_graph_edges(num_sectors, max_stocks)

    # Step 5: Process data and create pickle
    print("\nRunning data preprocessing...")
    try:
        process_data_and_create_pickle()
        print("✅ Successfully created model_data.pickle")
    except Exception as e:
        print(f"❌ Error creating pickle file: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n=== Pipeline Complete! ===")
    print("\n📁 Files created:")
    print("  ✅ Stock_category.csv")
    print("  ✅ stock_data/ (CSV files with embeddings)")
    print("  ✅ full_inner_edge.npy")
    print("  ✅ edge_10.npy")
    print("  ✅ inner1Sec_edge.npy")
    print("  ✅ outer_edge.npy")
    print("  ✅ data/processed/model_data.pickle")
    print("\n🚀 Next step: Run python train.py")

    return True


def main():
    """Main entry point for the data pipeline script."""
    parser = argparse.ArgumentParser(
        description='FinGAT Data Processing Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_pipeline.py --start 2020-01-01 --end 2025-10-20
  python data_pipeline.py --start 2020-01-01 --end 2025-10-20 --force-update
  python data_pipeline.py --start 2020-01-01 --end 2025-10-20 --no-force-update
        """
    )
    
    parser.add_argument(
        '--start', '-s',
        type=str,
        required=True,
        help='Start date (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end', '-e',
        type=str,
        required=True,
        help='End date (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--force-update', '-f',
        action='store_true',
        default=True,
        help='Force update all data even if exists (default: True)'
    )
    
    parser.add_argument(
        '--no-force-update',
        action='store_false',
        dest='force_update',
        help='Do not force update data if exists'
    )
    
    args = parser.parse_args()
    
    # Validate dates
    try:
        start_dt = datetime.strptime(args.start, "%Y-%m-%d")
        end_dt = datetime.strptime(args.end, "%Y-%m-%d")
        
        if start_dt >= end_dt:
            print("❌ Error: Start date must be before end date")
            sys.exit(1)
            
    except ValueError as e:
        print(f"❌ Error: Invalid date format. Use YYYY-MM-DD")
        sys.exit(1)
    
    print(f"Date range: {args.start} to {args.end}")
    print(f"Force update: {args.force_update}\n")
    
    success = run_pipeline(
        start_date=args.start,
        end_date=args.end,
        force_data_update=args.force_update
    )

    if success:
        print("\n" + "=" * 60)
        print("DATA PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nRun: python train.py")
    else:
        print("\n" + "=" * 60)
        print("PIPELINE FAILED")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()