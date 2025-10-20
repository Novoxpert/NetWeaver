"""
API module for NetWeaver stock prediction model.
Location: src/api/__init__.py
"""

from .api_client import (
    fetch_embeddings,
    process_api_data,
    get_unique_symbols,
    load_stock_categories,
    create_symbol_info_mapping,
    save_api_data_to_csv,
    get_data_for_date_range
)

__all__ = [
    'fetch_embeddings',
    'process_api_data',
    'get_unique_symbols',
    'load_stock_categories',
    'create_symbol_info_mapping',
    'save_api_data_to_csv',
    'get_data_for_date_range'
]