"""
Simple API client for fetching fused embeddings from custom API.
Location: src/api/api_client.py
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import os
import json

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), "..", "..", "config", "config.json")
with open(config_path, 'r') as f:
    config = json.load(f)

API_BASE_URL = config['api']['base_url']
API_ENDPOINT = config['api']['endpoint']
API_TIMEOUT = config['api']['timeout']
API_URL = API_BASE_URL + API_ENDPOINT

# Load stock categories from equal_groups_40.csv
STOCK_CATEGORIES_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "equal_groups_40.csv")


def load_stock_categories() -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Load stock categories from equal_groups_40.csv.
    
    Returns:
        Tuple of (symbol_to_name, symbol_to_sector) dictionaries
    """
    try:
        df = pd.read_csv(STOCK_CATEGORIES_PATH)
        
        # Create dictionaries
        symbol_to_name = {}
        symbol_to_sector = {}
        
        for _, row in df.iterrows():
            symbol = row['symbol']
            name = row['name']
            sector = row['group_equalized']
            
            symbol_to_name[symbol] = name
            symbol_to_sector[symbol] = sector
        
        print(f"Loaded {len(symbol_to_name)} stock categories from equal_groups_40.csv")
        return symbol_to_name, symbol_to_sector
        
    except Exception as e:
        print(f"Warning: Could not load stock categories: {e}")
        return {}, {}


def fetch_embeddings(start_date: datetime, end_date: datetime) -> Dict:
    """
    Fetch fused embeddings from API for given date range.
    
    Args:
        start_date: Start datetime
        end_date: End datetime
    
    Returns:
        Dictionary with raw API response
    """
    params = {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat()
    }
    
    try:
        print(f"Fetching data from {start_date} to {end_date}...")
        print(f"API URL: {API_URL}")
        response = requests.get(API_URL, params=params, timeout=API_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        print(f"Received {data.get('count', 0)} records")
        return data
    except requests.exceptions.RequestException as e:
        print(f"API Error: {e}")
        return None


def process_api_data(api_response: Dict) -> pd.DataFrame:
    """
    Convert API response to pandas DataFrame.
    
    Args:
        api_response: Raw API response
    
    Returns:
        DataFrame with columns: date, symbol, fused_embedding (as list), open, high, low, close, volume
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
            'date': item['date'],
            'symbol': item['symbol'],
            'fused_embedding': item['fused_embedding'],  # Keep as list for expansion later
            'open': item.get('open', 0),
            'high': item.get('high', 0),
            'low': item.get('low', 0),
            'close': item.get('close', 0),
            'volume': item.get('volume', 0)
        })
    
    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    
    return df


def get_unique_symbols(df: pd.DataFrame) -> List[str]:
    """
    Extract unique symbols from dataframe.
    
    Args:
        df: DataFrame from process_api_data
    
    Returns:
        List of unique symbols
    """
    return df['symbol'].unique().tolist()


def create_symbol_info_mapping(symbols: List[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Create mapping of symbols to names and sectors from equal_groups_40.csv.
    
    Args:
        symbols: List of symbols from API
    
    Returns:
        Tuple of (symbol_to_name, symbol_to_sector) dictionaries
    """
    # Load from CSV
    symbol_to_name, symbol_to_sector = load_stock_categories()
    
    # Filter for only symbols present in API response
    filtered_names = {}
    filtered_sectors = {}
    
    for symbol in symbols:
        if symbol in symbol_to_name:
            filtered_names[symbol] = symbol_to_name[symbol]
            filtered_sectors[symbol] = symbol_to_sector[symbol]
        else:
            # Fallback for unknown symbols
            filtered_names[symbol] = symbol
            filtered_sectors[symbol] = "Unknown"
    
    return filtered_names, filtered_sectors


def save_api_data_to_csv(df: pd.DataFrame, output_dir: str):
    """
    Save API data as CSV files per symbol, expanding fused_embedding into 64 columns.
    
    Args:
        df: DataFrame from process_api_data
        output_dir: Output directory path
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for symbol in df['symbol'].unique():
        symbol_data = df[df['symbol'] == symbol].copy()
        symbol_data = symbol_data.sort_values('date').reset_index(drop=True)
        
        # Expand fused_embedding into separate columns (assuming 64 dimensions)
        embedding_df = pd.DataFrame(symbol_data['fused_embedding'].tolist(), 
                                    columns=[f'embedding_{i}' for i in range(len(symbol_data['fused_embedding'].iloc[0]))])
        
        # Create output DataFrame with Date, OHLCV, and embedding columns
        output_df = pd.DataFrame({
            'Date': symbol_data['date'].dt.strftime('%Y-%m-%d %H:%M:%S'),
            'Open': symbol_data['open'],
            'High': symbol_data['high'],
            'Low': symbol_data['low'],
            'Close': symbol_data['close'],
            'Volume': symbol_data['volume']
        })
        
        # Concatenate embedding columns
        output_df = pd.concat([output_df, embedding_df], axis=1)
        
        # Create filename from symbol (replace : with _)
        filename = symbol.replace(':', '_') + '.csv'
        filepath = os.path.join(output_dir, filename)
        
        output_df.to_csv(filepath, index=False)
        print(f"Saved: {filename} ({len(output_df)} records)")


def fetch_embeddings_by_stock(stock: str) -> Dict:
    """
    Fetch fused embeddings for a specific stock.
    
    Args:
        stock: Stock symbol (e.g., "NASDAQ:AAPL")
    
    Returns:
        Dictionary with raw API response
    """
    params = {
        "stocks": stock
    }
    
    try:
        print(f"Fetching data for stock: {stock}")
        response = requests.get(API_URL, params=params, timeout=API_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        print(f"Received {data.get('count', 0)} records")
        return data
    except requests.exceptions.RequestException as e:
        print(f"API Error: {e}")
        return None


def get_data_for_stocks(stocks: List[str], output_dir: str = None) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, str]]:
    """
    Fetch and process data for specific stocks.
    
    Args:
        stocks: List of stock symbols (e.g., ["NASDAQ:AAPL", "NASDAQ:MSFT"])
        output_dir: Optional directory to save CSV files
    
    Returns:
        Tuple of (processed_dataframe, symbol_to_name_mapping, symbol_to_sector_mapping)
    """
    # Fetch from API
    api_data = None
    combined_data = {'data': []}
    for stock in stocks:
        data = fetch_embeddings_by_stock(stock)
        if data and 'data' in data:
            combined_data['data'].extend(data['data'])
    api_data = combined_data

    # Process data
    df = process_api_data(api_data)
    if df is None or len(df) == 0:
        print("No data returned from API")
        return None, None, None
    
    # Create name and sector mappings
    symbols = get_unique_symbols(df)
    names, sectors = create_symbol_info_mapping(symbols)
    
    print(f"Processed {len(symbols)} unique symbols")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Save CSVs if output_dir provided
    if output_dir:
        save_api_data_to_csv(df, output_dir)
    
    return df, names, sectors


def get_data_for_date_range(start_date: str, end_date: str, 
                            output_dir: str = None) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, str]]:
    """
    Main function: Fetch and process data for given date range.
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        output_dir: Optional directory to save CSV files
    
    Returns:
        Tuple of (processed_dataframe, symbol_to_name_mapping, symbol_to_sector_mapping)
    """
    # Parse dates
    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)
    
    # Fetch from API
    api_data = fetch_embeddings(start, end)
    if not api_data:
        return None, None, None
    
    # Process data
    df = process_api_data(api_data)
    if df is None or len(df) == 0:
        print("No data returned from API")
        return None, None, None
    
    # Create name and sector mappings
    symbols = get_unique_symbols(df)
    names, sectors = create_symbol_info_mapping(symbols)
    
    print(f"Processed {len(symbols)} unique symbols")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Save CSVs if output_dir provided
    if output_dir:
        save_api_data_to_csv(df, output_dir)
    
    return df, names, sectors