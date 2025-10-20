"""
Test API with a specific stock.
Location: test_api_stocks.py (در ریشه پروژه)

اجرا:
    python test_api_stocks.py
"""

import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(project_root, 'src'))

from api.api_client import get_data_for_stocks



def test_api_with_stock():
    """Test API with a specific stock."""
    
    print("=" * 50)
    print("API Stock Test")
    print("=" * 50)
    
    # Test with one stock at a time
    test_stocks = [
        "NASDAQ:AAPL",
        "NASDAQ:MSFT", 
        "BINANCE:BTCUSDT"
    ]
    
    for stock in test_stocks:
        print(f"\n{'='*50}")
        print(f"Testing: {stock}")
        print('='*50)
        
        try:
            df, names, sectors = get_data_for_stocks([stock])

            
            if df is None:
                print(f"❌ No data returned for {stock}")
                continue
            
            print(f"\n✅ Success!")
            print(f"  Symbol: {stock}")
            print(f" Name: {names.get(stock, 'Unknown')}")
            print(f" Sector: {sectors.get(stock, 'Unknown')}")
            print(f"  Total records: {len(df)}")
            
            print(f"\n  First record:")
            first = df.iloc[0]
            print(f"    Date: {first['date']}")
            print(f"    Open: {first['open']}")
            print(f"    High: {first['high']}")
            print(f"    Low: {first['low']}")
            print(f"    Close: {first['close']}")
            print(f"    Volume: {first['volume']}")
            print(f"    Embedding dims: {len(first['fused_embedding'])}")
            
            print(f"\n  Last record:")
            last = df.iloc[-1]
            print(f"    Date: {last['date']}")
            print(f"    Close: {last['close']}")
            
        except Exception as e:
            print(f"❌ ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    return True


if __name__ == "__main__":
    test_api_with_stock()
    exit(0)