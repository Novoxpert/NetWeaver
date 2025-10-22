"""
Complete data processing pipeline for NetWeaver stock prediction model with API.

This pipeline orchestrates the entire data preparation process:
- CUDA/CPU configuration detection and setup
- Load stock information from equal_groups_40.csv
- Fetch stock data with embeddings from custom API
- Graph edge file creation for GAT architecture
- Feature engineering and data preprocessing
- Train/test split generation with sliding windows
- Pickle file creation for model training

Modes:
    - train: Training mode (data/raw/train, data/processed/train)
    - finetune: Fine-tuning mode (data/raw/finetune, data/processed/finetune)
    - predict: Prediction mode (data/raw/predict, data/processed/predict)

Usage:
    # Training mode (default)
    python src/data_pipeline.py --start "2025-10-20 05:33:00" --end "2025-10-20 09:30:00"
    python src/data_pipeline.py --mode train --start "2025-10-20 05:33:00" --end "2025-10-20 09:30:00"
    
    # Fine-tuning mode
    python src/data_pipeline.py --mode finetune --start "2025-10-20 05:33:00" --end "2025-10-20 09:30:00"
    
    # Prediction mode (for last 1 hour)
    python src/data_pipeline.py --mode predict --start "2025-10-20 05:33:00" --end "2025-10-20 06:33:00"
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
import argparse
import shutil
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
import torch

# Import API client
from api.api_client import get_data_for_date_range

# Use relative path that works on both Windows and Linux
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
config_dir = os.path.join(project_root, "config")

# Valid modes
VALID_MODES = ['train', 'finetune', 'predict']


def get_mode_directories(mode='train'):
    """
    Get data directories based on mode.
    
    Args:
        mode (str): One of 'train', 'finetune', 'predict'
        
    Returns:
        tuple: (data_dir, processed_dir, stock_data_dir)
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode: {mode}. Must be one of {VALID_MODES}")
    
    data_dir = os.path.join(project_root, "data", "raw", mode)
    processed_dir = os.path.join(project_root, "data", "processed", mode)
    stock_data_dir = os.path.join(data_dir, "stock_data")
    
    return data_dir, processed_dir, stock_data_dir


def clean_predict_directory(stock_data_dir):
    """
    Clean predict directory before fetching new data.
    
    Args:
        stock_data_dir (str): Path to stock_data directory
    """
    if os.path.exists(stock_data_dir):
        print(f"  Cleaning directory: {stock_data_dir}")
        try:
            shutil.rmtree(stock_data_dir)
            print("  ✓ Directory cleaned successfully")
        except Exception as e:
            print(f"  Warning: Could not clean directory: {e}")
    
    # Recreate the directory
    os.makedirs(stock_data_dir, exist_ok=True)


def fix_device_config(use_cpu=False):
    """Fix device configuration in parse_arg.py."""
    try:
        parse_arg_path = os.path.join(script_dir, "parse_arg.py")
        with open(parse_arg_path, "r", encoding="utf-8") as f:
            content = f.read()

        if use_cpu:
            content = content.replace('default="cuda:1"', 'default="cpu"')
            content = content.replace('default="cuda:0"', 'default="cpu"')
            print("  Updated parse_arg.py: device -> cpu")
        else:
            content = content.replace('default="cuda:1"', 'default="cuda:0"')
            content = content.replace('default="cpu"', 'default="cuda:0"')
            print("  Updated parse_arg.py: device -> cuda:0")

        with open(parse_arg_path, "w", encoding="utf-8") as f:
            f.write(content)

    except Exception as e:
        print(f"  Could not update parse_arg.py: {e}")


def parse_datetime_arg(date_str):
    """
    Parse datetime argument with flexible format support.
    
    Supports:
    - "2025-10-20 05:33:00" (with time)
    - "2025-10-20 05:33:00+00:00" (with timezone)
    - "2025-10-20" (date only, defaults to 00:00:00)
    """
    formats = [
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d"
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    
    raise ValueError(
        f"Invalid date format: {date_str}. "
        f"Use one of: YYYY-MM-DD HH:MM:SS, YYYY-MM-DD HH:MM:SS+HH:MM, or YYYY-MM-DD"
    )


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


def fetch_data_from_api(start_date, end_date, stock_data_dir, mode='train', force_update=True):
    """
    Fetch stock data with embeddings from custom API.
    
    Args:
        start_date (datetime): Start datetime
        end_date (datetime): End datetime
        stock_data_dir (str): Directory to save stock data
        mode (str): Mode of operation ('train', 'finetune', 'predict')
        force_update (bool): If True, fetch even if data exists
        
    Returns:
        bool: True if successful
    """
    print(f"\n=== Fetching Data from API (Mode: {mode}) ===")
    print(f"Date range: {start_date} to {end_date}")
    print(f"Output directory: {stock_data_dir}")
    
    # For predict mode, always clean the directory first
    if mode == 'predict':
        print("\n  [Predict Mode] Cleaning old prediction data...")
        clean_predict_directory(stock_data_dir)
        force_update = True  # Always force update in predict mode
    
    # Check if data already exists (skip for predict mode)
    if mode != 'predict' and os.path.exists(stock_data_dir) and not force_update:
        csv_files = [f for f in os.listdir(stock_data_dir) if f.endswith('.csv')]
        if len(csv_files) > 0:
            print(f"Found {len(csv_files)} existing data files")
            print("Use --force-update to force update")
            return True
    
    # Ensure directory exists
    os.makedirs(stock_data_dir, exist_ok=True)
    
    # Format dates as ISO 8601 strings for API
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()
    
    # Fetch from API
    try:
        df, names, sectors = get_data_for_date_range(
            start_date=start_str,
            end_date=end_str,
            output_dir=stock_data_dir
        )
        
        if df is None or len(df) == 0:
            print("No data received from API")
            return False
        
        print(f"Successfully fetched {len(df)} records for {df['symbol'].nunique()} stocks")
        return True
        
    except Exception as e:
        print(f"Error fetching from API: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_graph_edges(data_dir, num_sectors, max_stocks):
    """Create edge files for graph structure used in GAT architecture."""
    stocks_per_sector = max_stocks
    
    print(f"  Creating graph edges in: {data_dir}")
    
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
    print(f"  ✓ full_inner_edge.npy ({len(inner_edges_array)} edges)")

    # edge_10.npy - subset of inner edges (50%)
    edge_10_array = inner_edges_array[: len(inner_edges_array) // 2]
    np.save(os.path.join(data_dir, "edge_10.npy"), edge_10_array)
    print(f"  ✓ edge_10.npy ({len(edge_10_array)} edges)")

    # inner1Sec_edge.npy - small graph for pooling
    inner_edge21Sec = []
    for i in range(stocks_per_sector):
        for j in range(i + 1, stocks_per_sector):
            inner_edge21Sec.append([i, j])
            inner_edge21Sec.append([j, i])

    inner1Sec_edge = np.array(inner_edge21Sec)
    np.save(os.path.join(data_dir, "inner1Sec_edge.npy"), inner1Sec_edge)
    print(f"  ✓ inner1Sec_edge.npy ({len(inner1Sec_edge)} edges)")

    # outer_edge.npy - between sector connections
    outer_edges = []
    for i in range(num_sectors):
        for j in range(i + 1, num_sectors):
            outer_edges.append([i, j])
            outer_edges.append([j, i])

    outer_edges_array = np.array(outer_edges)
    np.save(os.path.join(data_dir, "outer_edge.npy"), outer_edges_array)
    print(f"  ✓ outer_edge.npy ({len(outer_edges_array)} edges)")



def process_data_and_create_pickle(stock_data_dir, processed_dir, mode='train'):
    """
    Process stock data with embeddings and create a pickle file for model training or prediction.

    Changes for mode='predict':
    - Save the latest and earliest timestamps in metadata
    - Save pickle creation time
    - Save overall dataset info
    """
    print("  Loading stock data from API...")

    # Load equal_groups_40.csv for category mapping
    equal_groups_path = os.path.join(config_dir, "equal_groups_40.csv")
    SP500_name = pd.read_csv(equal_groups_path)
    
    # Load stock data with embeddings
    SP500_stock = {}
    last_dates = []  # To store the latest date for each stock
    
    for target in SP500_name["symbol"]:
        file_path = os.path.join(stock_data_dir, f"{target.replace(':', '_')}.csv")
        if not os.path.exists(file_path):
            print(f"  Warning: Skipping {target} - CSV file not found")
            continue

        try:
            da = {}
            category_row = SP500_name[SP500_name.symbol == target]
            if len(category_row) == 0:
                print(f"  Warning: Skipping {target} - Not found in equal_groups_40.csv")
                continue
                
            da["category"] = category_row["group_equalized"].iloc[0]
            stock_df = pd.read_csv(file_path)
            
            # Check if required columns exist
            if 'Date' not in stock_df.columns or 'Close' not in stock_df.columns:
                print(f"  Warning: Skipping {target} - Missing required columns")
                continue
            
            # Store the latest date for this stock
            if len(stock_df) > 0:
                last_date_str = stock_df['Date'].iloc[-1]
                try:
                    # Convert to datetime for consistent formatting
                    last_date = pd.to_datetime(last_date_str)
                    last_dates.append(last_date)
                except Exception as e:
                    print(f"  Warning: Could not parse date for {target}: {e}")
            
            da["stock_price"] = stock_df
            SP500_stock[target] = da
        except Exception as e:
            print(f"  Warning: Error loading {target}: {e}")
            continue

    min_stocks_required = 10 if mode != 'predict' else 5
    if len(SP500_stock) < min_stocks_required:
        raise ValueError(
            f"Not enough stock data available. Found only {len(SP500_stock)} stocks. "
            f"Need at least {min_stocks_required} for {mode} mode."
        )
    
    # Compute the overall data time range
    last_data_timestamp = None
    first_data_timestamp = None
    if len(last_dates) > 0:
        last_data_timestamp = max(last_dates)
        first_data_timestamp = min(last_dates)
        print(f"  Data time range: {first_data_timestamp} to {last_data_timestamp}")
    
    # Find reference stock (the stock with the most records)
    max_length = 0
    reference_stock = None
    for target, data in SP500_stock.items():
        length = len(data["stock_price"])
        if length > max_length:
            max_length = length
            reference_stock = target
    
    print(f"  Reference stock: {reference_stock} ({max_length} records)")

    # Align all stocks to have same dates
    need_day = np.array(SP500_stock[reference_stock]["stock_price"]["Date"])
    for target in list(SP500_stock.keys()):
        try:
            SP500_stock[target]["stock_price"] = SP500_stock[target]["stock_price"][
                SP500_stock[target]["stock_price"]["Date"].isin(need_day)
            ].reset_index(drop=True)

            min_records = 30 if mode != 'predict' else 10
            if len(SP500_stock[target]["stock_price"]) < min_records:
                print(f"  Warning: Removing {target} - insufficient data after alignment")
                del SP500_stock[target]
                continue

            SP500_stock[target]["stock_price"].index = SP500_stock[target]["stock_price"]["Date"]
        except Exception as e:
            print(f"  Warning: Error processing {target}: {e}")
            if target in SP500_stock:
                del SP500_stock[target]

    if len(SP500_stock) < min_stocks_required:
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
    
    # Relative price differences
    for target in SP500_stock.keys():
        data = SP500_stock[target]["stock_price"]
        
        for col, name in [('Open', 'c_open'), ('High', 'c_high'), ('Low', 'c_low')]:
            if col in data.columns:
                mask = (data['Close'] != 0) & (~data['Close'].isna())
                data.loc[mask, name] = (data.loc[mask, col] / data.loc[mask, "Close"]) - 1
                data[name] = data[name].fillna(0)
            else:
                data[name] = 0

    # Moving averages
    for target in SP500_stock.keys():
        data = np.array(SP500_stock[target]["stock_price"]["Close"])
        for window in [5, 10, 15, 20, 25, 30]:
            q = []
            for day in range(len(data)):
                if day >= window - 1:
                    slice_data = data[day - window + 1 : day + 1]
                    mean = np.mean(slice_data)
                    curr = data[day]
                    if curr == 0 or np.isnan(curr) or np.isnan(mean):
                        q.append(0)
                    else:
                        q.append((mean / curr) - 1)
                else:
                    q.append(0)
            SP500_stock[target]["stock_price"][f"{window}-days"] = q

    # Category labels (one-hot encoding)
    for target in SP500_stock.keys():
        for label in SP500_name["group_equalized"].unique():
            cate = SP500_stock[target]["category"]
            SP500_stock[target]["stock_price"][f"label_{label}"] = 1 if label == cate else 0

    # Extract features (skip initial days for moving average warmup)
    
    skip_days = 30 if mode != 'predict' else min(10, max_length // 2)
    features = {}
    for target in SP500_stock.keys():
        numeric_cols = SP500_stock[target]["stock_price"].select_dtypes(include=[np.number]).columns
        features[target] = SP500_stock[target]["stock_price"][numeric_cols].iloc[skip_days:].reset_index(drop=True)

    # Create binary labels
    Y_buy_or_not = {}
    for target in SP500_stock.keys():
        Y_buy_or_not[target] = (features[target]["return ratio"] >= 0) * 1

    # Handle prediction mode
    if mode == 'predict':
        print(f"  [Predict Mode] Saving features for prediction...")
        
        current_time = datetime.now()
        
        predict_data = {
            'features': features,
            'Y_buy_or_not': Y_buy_or_not,
            'normalize_scalar': normalize_scalar,
            'stock_symbols': list(SP500_stock.keys()),
            'mode': 'predict',
            
            # Metadata
            'metadata': {
                'last_data_timestamp': last_data_timestamp.isoformat() if last_data_timestamp else None,
                'first_data_timestamp': first_data_timestamp.isoformat() if first_data_timestamp else None,
                'created_at': current_time.isoformat(),
                'total_records': len(features[reference_stock]),
                'total_companies': len(SP500_stock),
                'total_features': len(features[reference_stock].columns),
                'reference_stock': reference_stock,
                'data_timestamps': {
                    'last': last_data_timestamp.strftime('%Y-%m-%d %H:%M:%S') if last_data_timestamp else 'N/A',
                    'first': first_data_timestamp.strftime('%Y-%m-%d %H:%M:%S') if first_data_timestamp else 'N/A',
                    'created': current_time.strftime('%Y-%m-%d %H:%M:%S')
                }
            }
        }
        
        os.makedirs(processed_dir, exist_ok=True)
        with open(os.path.join(processed_dir, "predict_data.pickle"), "wb") as f:
            pickle.dump(predict_data, f)
        
        print(f"  ✓ Saved predict_data.pickle")
        print(f"    Last data timestamp: {predict_data['metadata']['data_timestamps']['last']}")
        print(f"    First data timestamp: {predict_data['metadata']['data_timestamps']['first']}")
        print(f"    Created at: {predict_data['metadata']['data_timestamps']['created']}")
        print(f"    Total samples: {predict_data['metadata']['total_records']}")
        print(f"    Companies: {predict_data['metadata']['total_companies']}")
        print(f"    Features: {predict_data['metadata']['total_features']}")
        
        return True

    # Training & Testing split (20% train, 80% test)
    print("  Creating train/test splits...")
    train_size = 0.2
    days = len(features[reference_stock])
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
    
    print(f"  Train samples: {len(train_data[reference_stock])}")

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
    os.makedirs(processed_dir, exist_ok=True)
    with open(os.path.join(processed_dir, "model_data.pickle"), "wb") as f:
        pickle.dump(final_data, f)

    print("  Data shapes:")
    print(f"    Train samples: {final_data['train']['x1'].shape[0]}")
    print(f"    Test samples: {final_data['test']['x1'].shape[0]}")
    print(f"    Companies: {final_data['train']['x1'].shape[1]}")
    print(f"    Features: {final_data['train']['x1'].shape[3]}")


def run_pipeline(start_date, end_date, mode='train', force_data_update=True):
    """Execute the complete data processing pipeline."""
    print(f"=== NetWeaver Data Processing Pipeline (Mode: {mode.upper()}) ===\n")

    # Get mode-specific directories
    data_dir, processed_dir, stock_data_dir = get_mode_directories(mode)
    
    print(f"Mode: {mode}")
    print(f"Raw data directory: {data_dir}")
    print(f"Processed data directory: {processed_dir}")
    print(f"Stock data directory: {stock_data_dir}\n")
    
    # Create directories
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(stock_data_dir, exist_ok=True)

    # Step 1: Check CUDA availability
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"✓ CUDA available with {device_count} device(s)")
        if device_count == 1:
            print("Note: Only cuda:0 available")
            fix_device_config(use_cpu=False)
        else:
            print(f"✓ Multiple CUDA devices: cuda:0 to cuda:{device_count - 1}")
    else:
        print("Note: CUDA not available, will set device to CPU")
        fix_device_config(use_cpu=True)

    # Step 2: Fetch data from API
    success = fetch_data_from_api(
        start_date=start_date,
        end_date=end_date,
        stock_data_dir=stock_data_dir,
        mode=mode,
        force_update=force_data_update
    )
    
    if not success:
        print("Error: Data fetch failed. Exiting...")
        return False

    # Step 3: Create edge files (skip for predict mode as it uses existing edges)
    if mode != 'predict':
        print("\nCreating graph edge files...")
        num_sectors, stocks_per_sector, max_stocks, min_stocks = get_sector_info()
        print(f"Number of sectors: {num_sectors}")
        print(f"Maximum stocks in a sector: {max_stocks}")
        create_graph_edges(data_dir, num_sectors, max_stocks)
    else:
        print("\n[Predict Mode] Skipping edge file creation (using existing edges)")

    # Step 4: Process data and create pickle
    print(f"\nRunning data preprocessing for {mode} mode...")
    try:
        process_data_and_create_pickle(stock_data_dir, processed_dir, mode)
        
        if mode == 'predict':
            print("✓ Successfully created predict_data.pickle")
        else:
            print("✓ Successfully created model_data.pickle")
    except Exception as e:
        print(f"Error creating pickle file: {e}")
        import traceback
        traceback.print_exc()
        return False

    print(f"\n=== Pipeline Complete ({mode.upper()} mode)! ===")
    print("\nFiles created:")
    print(f"  ✓ {stock_data_dir}/ (CSV files with embeddings)")
    
    if mode != 'predict':
        print(f"  ✓ {data_dir}/full_inner_edge.npy")
        print(f"  ✓ {data_dir}/edge_10.npy")
        print(f"  ✓ {data_dir}/inner1Sec_edge.npy")
        print(f"  ✓ {data_dir}/outer_edge.npy")
        print(f"  ✓ {processed_dir}/model_data.pickle")
        print(f"\nNext step: python train.py --mode {mode}")
    else:
        print(f"  ✓ {processed_dir}/predict_data.pickle")
        print(f"\nNext step: python predict.py")

    return True


def main():
    """Main entry point for the data pipeline script."""
    parser = argparse.ArgumentParser(
        description='NetWeaver Data Processing Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Training mode (default)
  python src/data_pipeline.py --start "2025-10-20 05:33:00" --end "2025-10-20 09:30:00"
  python src/data_pipeline.py --mode train --start "2025-10-20" --end "2025-10-21"
  
  # Fine-tuning mode
  python src/data_pipeline.py --mode finetune --start "2025-10-20" --end "2025-10-21"
  
  # Prediction mode (for last 1 hour)
  python src/data_pipeline.py --mode predict --start "2025-10-20 05:33:00" --end "2025-10-20 06:33:00"
        """
    )
    
    parser.add_argument(
        '--mode', '-m',
        type=str,
        default='train',
        choices=VALID_MODES,
        help=f'Processing mode: {", ".join(VALID_MODES)} (default: train)'
    )
    
    parser.add_argument(
        '--start', '-s',
        type=str,
        required=True,
        help='Start datetime (YYYY-MM-DD HH:MM:SS or YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end', '-e',
        type=str,
        required=True,
        help='End datetime (YYYY-MM-DD HH:MM:SS or YYYY-MM-DD)'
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
    
    # Validate mode
    if args.mode not in VALID_MODES:
        print(f"Error: Invalid mode '{args.mode}'. Must be one of {VALID_MODES}")
        sys.exit(1)
    
    # Parse dates with flexible format
    try:
        start_dt = parse_datetime_arg(args.start)
        end_dt = parse_datetime_arg(args.end)
        
        if start_dt >= end_dt:
            print("Error: Start date must be before end date")
            sys.exit(1)
            
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print(f"Mode: {args.mode}")
    print(f"Date range: {start_dt} to {end_dt}")
    print(f"Force update: {args.force_update}\n")
    
    success = run_pipeline(
        start_date=start_dt,
        end_date=end_dt,
        mode=args.mode,
        force_data_update=args.force_update
    )

    if success:
        print("\n" + "=" * 60)
        print(f"DATA PIPELINE COMPLETED SUCCESSFULLY ({args.mode.upper()} MODE)!")
        print("=" * 60)
        
        if args.mode == 'predict':
            print("\nRun: python predict.py")
        else:
            print(f"\nRun: python train.py --mode {args.mode}")
    else:
        print("\n" + "=" * 60)
        print("PIPELINE FAILED")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()