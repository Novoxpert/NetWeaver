"""
Data management utilities for NetWeaver stock prediction model.

This module provides utility functions for:
- Reading stock information from equal_groups_40.csv
- Downloading and updating stock data from Yahoo Finance
- Verifying data integrity and freshness
- Managing pickle files and data preprocessing
- Device configuration for CUDA/CPU

All functions handle cross-platform file paths (Windows/Linux).
"""

import pandas as pd
import os
from pathlib import Path

# Get project paths using pathlib
SCRIPT_DIR = Path(__file__).resolve().parent  # NetWeaver/src/utils
SRC_DIR = SCRIPT_DIR.parent  # NetWeaver/src
PROJECT_ROOT = SRC_DIR.parent  # NetWeaver
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Create directories if they don't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

# Path to equal_groups_40.csv
STOCK_INFO_PATH = CONFIG_DIR / "equal_groups_40.csv"


def load_stock_info():
    """
    Load stock information from equal_groups_40.csv.
    
    Returns:
        pd.DataFrame: DataFrame with columns: symbol, name, group_equalized
        
    Raises:
        FileNotFoundError: If equal_groups_40.csv is not found
    """
    if not STOCK_INFO_PATH.exists():
        raise FileNotFoundError(
            f"Stock info file not found: {STOCK_INFO_PATH}\n"
            "Please ensure config/equal_groups_40.csv exists."
        )
    
    df = pd.read_csv(STOCK_INFO_PATH)
    print(f"Loaded {len(df)} stocks from equal_groups_40.csv")
    return df


def get_stock_symbols():
    """
    Get list of all stock symbols from equal_groups_40.csv.
    
    Returns:
        list: List of stock symbols (e.g., ['NASDAQ:AAPL', 'NASDAQ:MSFT', ...])
    """
    df = load_stock_info()
    return df['symbol'].tolist()


def get_stock_name(symbol):
    """
    Get company name for a given symbol.
    
    Args:
        symbol (str): Stock symbol (e.g., 'NASDAQ:AAPL')
        
    Returns:
        str: Company name or 'Unknown' if not found
    """
    df = load_stock_info()
    match = df[df['symbol'] == symbol]
    if len(match) > 0:
        return match.iloc[0]['name']
    return 'Unknown'


def get_stock_sector(symbol):
    """
    Get sector for a given symbol.
    
    Args:
        symbol (str): Stock symbol (e.g., 'NASDAQ:AAPL')
        
    Returns:
        str: Sector name or 'Unknown' if not found
    """
    df = load_stock_info()
    match = df[df['symbol'] == symbol]
    if len(match) > 0:
        return match.iloc[0]['group_equalized']
    return 'Unknown'


def create_symbol_mappings():
    """
    Create mappings for symbols to names and sectors.
    
    Returns:
        tuple: (symbol_to_name, symbol_to_sector) dictionaries
    """
    df = load_stock_info()
    
    symbol_to_name = {}
    symbol_to_sector = {}
    
    for _, row in df.iterrows():
        symbol = row['symbol']
        symbol_to_name[symbol] = row['name']
        symbol_to_sector[symbol] = row['group_equalized']
    
    return symbol_to_name, symbol_to_sector


def get_sector_info():
    """
    Read sector information from equal_groups_40.csv.
    
    Returns:
        tuple: (num_sectors, stocks_per_sector, max_stocks, min_stocks)
    """
    df = load_stock_info()
    
    num_sectors = df["group_equalized"].nunique()
    stocks_per_sector = df.groupby("group_equalized")["symbol"].count().to_dict()
    max_stocks = max(stocks_per_sector.values())
    min_stocks = min(stocks_per_sector.values())
    
    return num_sectors, stocks_per_sector, max_stocks, min_stocks


def fix_device_config(use_cpu=False):
    """
    Fix device configuration in parse_arg.py.
    
    Args:
        use_cpu (bool): If True, set device to 'cpu', otherwise to 'cuda:0'
    """
    try:
        parse_arg_path = SRC_DIR / "parse_arg.py"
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


# def get_data_directories(mode='train'):
#     """
#     Get data directories for a specific mode.
    
#     Args:
#         mode (str): One of 'train', 'finetune', 'predict'
        
#     Returns:
#         tuple: (raw_data_dir, processed_data_dir, stock_data_dir)
#     """
#     raw_data_dir = PROJECT_ROOT / "data" / "raw" / mode
#     processed_data_dir = PROJECT_ROOT / "data" / "processed" / mode
#     stock_data_dir = raw_data_dir / "stock_data"
    
#     return str(raw_data_dir), str(processed_data_dir), str(stock_data_dir)


# def get_results_directory(mode='train'):
#     """
#     Get results directory for a specific mode.
    
#     Args:
#         mode (str): One of 'train', 'finetune', 'predict'
        
#     Returns:
#         str: Path to results directory
#     """
#     results_dir = PROJECT_ROOT / "results" / mode
#     results_dir.mkdir(parents=True, exist_ok=True)
#     return str(results_dir)


# def get_model_save_directory():
#     """
#     Get directory for saving trained models.
    
#     Returns:
#         str: Path to model save directory
#     """
#     model_dir = PROJECT_ROOT / "results" / "saved_models"
#     model_dir.mkdir(parents=True, exist_ok=True)
#     return str(model_dir)


# Export commonly used paths
__all__ = [
    'load_stock_info',
    'get_stock_symbols',
    'get_stock_name',
    'get_stock_sector',
    'create_symbol_mappings',
    'get_sector_info',
    'fix_device_config',
    # 'get_data_directories',
    # 'get_results_directory',
    # 'get_model_save_directory',
    'SCRIPT_DIR',
    'SRC_DIR',
    'PROJECT_ROOT',
    'CONFIG_DIR',
    'DATA_DIR',
    'STOCK_INFO_PATH',
]