"""
Simple API client for fetching fused embeddings from custom API.
Location: NetWeaver/src/api/api_client.py
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import os
import json
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
src_path = os.path.join(project_root, "src")

if src_path not in sys.path:
    sys.path.append(src_path)
try:
    from NetWeaver.src.utils.data_utils import clean_predict_directory
except ImportError:
    try:
        from utils.data_utils import clean_predict_directory
    except ImportError as e:
        print(f"Error: Could not import data_utils: {e}")
        print(f"Make sure you're running from Code directory with: python -m NetWeaver.src.data_pipeline")
        sys.exit(1)

def get_config_path():
    """Get config path relative to this file."""
    # فایل api_client.py در NetWeaver/src/api قرار دارد
    script_dir = os.path.dirname(os.path.abspath(__file__))  # NetWeaver/src/api
    src_dir = os.path.dirname(script_dir)                     # NetWeaver/src
    project_root = os.path.dirname(src_dir)                   # NetWeaver
    config_path = os.path.join(project_root, "config", "config.json")
    return config_path


# Load configuration
config_path = get_config_path()

if not os.path.exists(config_path):
    raise FileNotFoundError(
        f"Config file not found: {config_path}\n"
        f"Please ensure config.json exists in NetWeaver/config/ directory"
    )

with open(config_path, 'r') as f:
    config = json.load(f)

API_BASE_URL = config['api']['base_url']
API_ENDPOINT = config['api']['endpoint']
API_TIMEOUT = config['api']['timeout']
API_URL = API_BASE_URL + API_ENDPOINT


def convert_to_api_format(dt: datetime) -> str:
    """
    Convert datetime to API format (space-separated, no T).
    
    Args:
        dt: datetime object
    
    Returns:
        String in format "YYYY-MM-DD HH:MM:SS"
    """
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def fetch_embeddings(start_date: str, end_date: str) -> Optional[Dict]:
    """
    Fetch fused embeddings from API for given date range.
    
    Args:
        start_date: Start datetime as string or datetime object
        end_date: End datetime as string or datetime object
    
    Returns:
        Dictionary with raw API response, or None on error
    """
    # Convert datetime objects to strings if needed
    if isinstance(start_date, datetime):
        start_date = convert_to_api_format(start_date)
    if isinstance(end_date, datetime):
        end_date = convert_to_api_format(end_date)
    
    # Remove T from ISO format if present
    start_date = start_date.replace("T", " ").split("+")[0].split("Z")[0].strip()
    end_date = end_date.replace("T", " ").split("+")[0].split("Z")[0].strip()
    
    params = {
        "start_date": start_date,
        "end_date": end_date
    }
    
    try:
        print(f"Fetching data from {start_date} to {end_date}...")
        print(f"API URL: {API_URL}")
        response = requests.get(API_URL, params=params, timeout=API_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        
        if 'data' in data:
            count = len(data.get('data', []))
            print(f"Received {count} records")
        return data
    except requests.exceptions.RequestException as e:
        print(f"API Error: {e}")
        return None
    except Exception as e:
        print(f"Error processing API response: {e}")
        return None


def process_api_data(api_response: Optional[Dict]) -> Optional[pd.DataFrame]:
    """
    Convert API response to pandas DataFrame.
    
    Args:
        api_response: Raw API response
    
    Returns:
        DataFrame with columns: date, symbol, Open, High, Low, Close, Volume, embedding_*
        Returns None if no data available
    """
    if not api_response or 'data' not in api_response:
        print("Warning: No data in API response")
        return None
    
    if len(api_response['data']) == 0:
        print("Warning: API returned 0 records")
        return None
    
    records = []
    for item in api_response['data']:
        records.append({
            'date': item.get('date'),
            'symbol': item.get('symbol'),
            'fused_embedding': item.get('fused_embedding', []),
            'open': float(item.get('open', 0)),
            'high': float(item.get('high', 0)),
            'low': float(item.get('low', 0)),
            'close': float(item.get('close', 0)),
            'volume': float(item.get('volume', 0))
        })
    
    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    
    return df


def get_unique_symbols(df: pd.DataFrame) -> List[str]:
    """Extract unique symbols from dataframe."""
    return df['symbol'].unique().tolist()


def load_stock_categories(config_csv_path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Load stock categories from equal_groups_40.csv.
    
    Args:
        config_csv_path: Path to equal_groups_40.csv
    
    Returns:
        Tuple of (symbol_to_name, symbol_to_sector) dictionaries
    """
    try:
        df = pd.read_csv(config_csv_path)
        
        symbol_to_name = {}
        symbol_to_sector = {}
        
        for _, row in df.iterrows():
            symbol = row['symbol']
            name = row.get('name', symbol)
            sector = row.get('group_equalized', 'Unknown')
            
            symbol_to_name[symbol] = name
            symbol_to_sector[symbol] = sector
        
        print(f"Loaded {len(symbol_to_name)} stock categories")
        return symbol_to_name, symbol_to_sector
        
    except Exception as e:
        print(f"Warning: Could not load stock categories: {e}")
        return {}, {}


def create_symbol_info_mapping(symbols: List[str], config_csv_path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Create mapping of symbols to names and sectors.
    
    Args:
        symbols: List of symbols from API
        config_csv_path: Path to equal_groups_40.csv
    
    Returns:
        Tuple of (symbol_to_name, symbol_to_sector) dictionaries
    """
    symbol_to_name, symbol_to_sector = load_stock_categories(config_csv_path)
    
    filtered_names = {}
    filtered_sectors = {}
    
    for symbol in symbols:
        if symbol in symbol_to_name:
            filtered_names[symbol] = symbol_to_name[symbol]
            filtered_sectors[symbol] = symbol_to_sector[symbol]
        else:
            filtered_names[symbol] = symbol
            filtered_sectors[symbol] = "Unknown"
    
    return filtered_names, filtered_sectors


def save_api_data_to_csv(df: pd.DataFrame, output_dir: str):
    """
    Save API data as CSV files per symbol, expanding fused_embedding into columns.
    
    Args:
        df: DataFrame from process_api_data
        output_dir: Output directory path
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for symbol in df['symbol'].unique():
        symbol_data = df[df['symbol'] == symbol].copy()
        symbol_data = symbol_data.sort_values('date').reset_index(drop=True)
        
        # Extract embeddings (assume all rows have same embedding dimension)
        embedding_list = symbol_data['fused_embedding'].tolist()
        if len(embedding_list) > 0 and len(embedding_list[0]) > 0:
            embedding_dim = len(embedding_list[0])
            embedding_array = np.array([e if isinstance(e, (list, np.ndarray)) else [] 
                                       for e in embedding_list])
            
            # Handle variable length embeddings
            if embedding_array.size > 0:
                embedding_df = pd.DataFrame(
                    embedding_array,
                    columns=[f'embedding_{i}' for i in range(embedding_dim)]
                )
            else:
                embedding_df = pd.DataFrame()
        else:
            embedding_df = pd.DataFrame()
        
        # Create output DataFrame with OHLCV
        output_df = pd.DataFrame({
            'Date': symbol_data['date'].dt.strftime('%Y-%m-%d %H:%M:%S'),
            'Open': symbol_data['open'].values,
            'High': symbol_data['high'].values,
            'Low': symbol_data['low'].values,
            'Close': symbol_data['close'].values,
            'Volume': symbol_data['volume'].values
        })
        
        # Concatenate embeddings
        if len(embedding_df) > 0:
            output_df = pd.concat([output_df, embedding_df], axis=1)
        
        # Save to CSV
        filename = symbol.replace(':', '_') + '.csv'
        filepath = os.path.join(output_dir, filename)
        
        output_df.to_csv(filepath, index=False)
        print(f"Saved: {filename} ({len(output_df)} records, {embedding_dim if 'embedding_dim' in locals() else 0} embedding dims)")
def get_data_for_date_range(start_date: str, end_date: str, 
                            output_dir: Optional[str] = None,
                            mode: str = 'train') -> Tuple[Optional[pd.DataFrame], Optional[Dict], Optional[Dict]]:
    """
    Main function: Fetch and process data for given date range.
    
    Args:
        start_date: Start date string (ISO format: "2025-10-20T05:33:00")
        end_date: End date string (ISO format: "2025-10-20T09:30:00")
        output_dir: Optional directory to save CSV files
    
    Returns:
        Tuple of (processed_dataframe, symbol_to_name_mapping, symbol_to_sector_mapping)
        or (None, None, None) on failure
    """
    api_data = fetch_embeddings(start_date, end_date)
    if not api_data:
        return None, None, None
    
    df = process_api_data(api_data)
    if df is None or len(df) == 0:
        return None, None, None
    
    # Build config CSV path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(src_dir)
    config_csv_path = os.path.join(project_root, "config", "equal_groups_40.csv")
    
    if os.path.exists(config_csv_path):
        config_df = pd.read_csv(config_csv_path)
        valid_symbols = config_df['symbol'].tolist()
        
        print(f"Total symbols from API: {df['symbol'].nunique()}")
        df = df[df['symbol'].isin(valid_symbols)]
        print(f"Filtered to {df['symbol'].nunique()} valid symbols from config")
    else:
        print(f"Warning: Config CSV not found at {config_csv_path}")
        return df, {}, {}

    # Clean directory if train mode
    if output_dir and mode == 'train':
        print("\n  [Train Mode] Cleaning old training data...")
        clean_predict_directory(output_dir)

    symbols = get_unique_symbols(df)
    names, sectors = create_symbol_info_mapping(symbols, config_csv_path)
    
    print(f"Processed {len(symbols)} unique symbols")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")

    if output_dir:
        save_api_data_to_csv(df, output_dir)
    
    return df, names, sectors

# ============================================================================
# HELPER FUNCTION FOR OTHER MODULES
# ============================================================================

def get_equal_groups_path():
    """
    Get path to equal_groups_40.csv for use by other modules.
    This is useful when other scripts need to access the config file.
    
    Returns:
        str: Full path to equal_groups_40.csv
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))  # NetWeaver/src/api
    src_dir = os.path.dirname(script_dir)                     # NetWeaver/src
    project_root = os.path.dirname(src_dir)                   # NetWeaver
    return os.path.join(project_root, "config", "equal_groups_40.csv")