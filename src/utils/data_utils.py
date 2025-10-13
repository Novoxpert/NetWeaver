"""
Data management utilities for FinGAT stock prediction model.

This module provides utility functions for:
- Creating stock category files with sector information
- Downloading and updating S&P 500 stock data from Yahoo Finance
- Verifying data integrity and freshness
- Managing pickle files and data preprocessing
- Device configuration for CUDA/CPU

All functions handle cross-platform file paths (Windows/Linux).
"""

import pandas as pd
import os
from datetime import datetime, timedelta
import yfinance as yf
import pickle

# Use relative path that works on both Windows and Linux
# Adjusted for utils folder location
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))  # Go up two levels
data_dir = os.path.join(project_root, "data", "raw")
src_dir = os.path.join(project_root, "src")

# Create data directory if it doesn't exist
os.makedirs(data_dir, exist_ok=True)


def create_Stock_category_file():
    """
    Create Stock_category.csv file with real S&P 500 sector information.
    
    This function creates a CSV file mapping 100 stock symbols to their
    respective sectors (Technology, Health Care, Financials, etc.).
    
    Returns:
        bool: True if file creation was successful
    """
    # Dictionary of companies and their real S&P 500 sectors
    company_sectors = {
        "AAPL": "Technology",
        "MSFT": "Technology",
        "GOOGL": "Technology",
        "META": "Technology",
        "NVDA": "Technology",
        "AVGO": "Technology",
        "TXN": "Technology",
        "QCOM": "Technology",
        "ACN": "Technology",
        "AMD": "Technology",
        "INTC": "Technology",
        "ORCL": "Technology",
        "ADI": "Technology",
        "NOW": "Technology",
        "MU": "Technology",
        "CRM": "Technology",
        "INTU": "Technology",
        "IBM": "Technology",
        "NFLX": "Technology",
        "PYPL": "Technology",
        "UNH": "Health Care",
        "JNJ": "Health Care",
        "PFE": "Health Care",
        "ABBV": "Health Care",
        "LLY": "Health Care",
        "TMO": "Health Care",
        "ABT": "Health Care",
        "MRK": "Health Care",
        "BMY": "Health Care",
        "MDT": "Health Care",
        "AMGN": "Health Care",
        "GILD": "Health Care",
        "VRTX": "Health Care",
        "CVS": "Health Care",
        "ISRG": "Health Care",
        "ZTS": "Health Care",
        "DHR": "Health Care",
        "CI": "Health Care",
        "MRNA": "Health Care",
        "BSX": "Health Care",
        "BRK-B": "Financials",
        "V": "Financials",
        "JPM": "Financials",
        "MA": "Financials",
        "BAC": "Financials",
        "GS": "Financials",
        "AXP": "Financials",
        "WFC": "Financials",
        "SPGI": "Financials",
        "MMC": "Financials",
        "CB": "Financials",
        "AON": "Financials",
        "COF": "Financials",
        "USB": "Financials",
        "PNC": "Financials",
        "FIS": "Financials",
        "ADP": "Financials",
        "TFC": "Financials",
        "CME": "Financials",
        "ICE": "Financials",
        "AMZN": "Consumer Discretionary",
        "TSLA": "Consumer Discretionary",
        "HD": "Consumer Discretionary",
        "LOW": "Consumer Discretionary",
        "NKE": "Consumer Discretionary",
        "BKNG": "Consumer Discretionary",
        "SBUX": "Consumer Discretionary",
        "TJX": "Consumer Discretionary",
        "CMG": "Consumer Discretionary",
        "GM": "Consumer Discretionary",
        "F": "Consumer Discretionary",
        "MCD": "Consumer Discretionary",
        "YUM": "Consumer Discretionary",
        "ORLY": "Consumer Discretionary",
        "AZO": "Consumer Discretionary",
        "EBAY": "Consumer Discretionary",
        "DLTR": "Consumer Discretionary",
        "DG": "Consumer Discretionary",
        "ROST": "Consumer Discretionary",
        "TGT": "Consumer Discretionary",
        "WMT": "Consumer Staples",
        "COST": "Consumer Staples",
        "PG": "Consumer Staples",
        "KO": "Consumer Staples",
        "PEP": "Consumer Staples",
        "CL": "Consumer Staples",
        "MDLZ": "Consumer Staples",
        "PM": "Consumer Staples",
        "MO": "Consumer Staples",
        "KHC": "Consumer Staples",
        "GIS": "Consumer Staples",
        "K": "Consumer Staples",
        "HSY": "Consumer Staples",
        "CPB": "Consumer Staples",
        "CAG": "Consumer Staples",
        "SJM": "Consumer Staples",
        "CLX": "Consumer Staples",
        "CHD": "Consumer Staples",
        "KMB": "Consumer Staples",
        "TSN": "Consumer Staples",
    }

    # Create DataFrame
    companies = list(company_sectors.keys())
    categories = [company_sectors[comp] for comp in companies]

    df = pd.DataFrame({"company": companies, "category": categories})

    # Save file
    df.to_csv(os.path.join(data_dir, "Stock_category.csv"), index=False)

    print(f"Created Stock_category.csv with {len(companies)} companies")
    print("Real sector distribution:")
    sector_counts = df["category"].value_counts()
    for sector, count in sector_counts.items():
        print(f"   {sector}: {count}")

    return True


def check_data_freshness(symbol, min_age_days=1):
    """
    Check if stock data is up-to-date.
    
    Args:
        symbol (str): Stock symbol to check
        min_age_days (int): Maximum age in days before data is considered stale
        
    Returns:
        tuple: (is_fresh: bool, status_message: str)
    """
    file_path = os.path.join(data_dir, "SP500_dataset", f"{symbol}.csv")

    if not os.path.exists(file_path):
        return False, "File not found"

    try:
        # Read the last date available in the file
        df = pd.read_csv(file_path)
        if len(df) == 0:
            return False, "Empty file"

        last_date_str = df["Date"].iloc[-1]
        last_date = datetime.strptime(last_date_str, "%Y-%m-%d")

        # Calculate time difference
        days_old = (datetime.now() - last_date).days

        if days_old <= min_age_days:
            return True, f"Fresh data (last update: {days_old} days ago)"
        else:
            return False, f"Stale data (last update: {days_old} days ago)"

    except Exception as e:
        return False, f"Error reading file: {e}"


def download_real_sp500_data(force_update=False, min_age_days=1):
    """
    Download real S&P 500 data from Yahoo Finance with update capability.
    
    This function downloads 2 years of historical stock data for all companies
    listed in Stock_category.csv. It can skip fresh data or force update all files.
    
    Args:
        force_update (bool): If True, update all files regardless of freshness
        min_age_days (int): Minimum age in days before data is considered stale
        
    Returns:
        bool: True if at least 80 stocks were successfully processed
    """
    # Read company list from CSV file
    try:
        sp500_df = pd.read_csv(os.path.join(data_dir, "Stock_category.csv"))
        companies = sp500_df["company"].tolist()
    except:
        print("Could not read data/raw/Stock_category.csv")
        return False

    # Date range: last 2 years for sufficient data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)

    print(
        f"Downloading/Updating data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
    )
    print(f"Total companies: {len(companies)}")
    print(f"Force update: {force_update}")
    print(f"Minimum age threshold: {min_age_days} days")

    # Create directory
    dataset_dir = os.path.join(data_dir, "SP500_dataset")
    os.makedirs(dataset_dir, exist_ok=True)

    successful_downloads = 0
    updated_files = 0
    skipped_files = 0
    failed_downloads = []
    new_files_created = 0

    for i, symbol in enumerate(companies):
        try:
            if i % 10 == 0:
                print(f"Progress: {i + 1}/{len(companies)} - Processing {symbol}...")

            file_path = os.path.join(dataset_dir, f"{symbol}.csv")
            file_exists = os.path.exists(file_path)

            # If file doesn't exist, create new one
            if not file_exists:
                print(
                    f"   Creating new file for {symbol}: File not found, downloading 2 years of data"
                )
                need_download = True
                is_new_file = True
            else:
                # Check data freshness for existing files
                is_fresh, status = check_data_freshness(symbol, min_age_days)
                is_new_file = False

                if is_fresh and not force_update:
                    print(f"   Skipping {symbol}: {status}")
                    skipped_files += 1
                    successful_downloads += 1
                    continue
                else:
                    print(f"   Updating {symbol}: {status}")
                    need_download = True

            if need_download:
                # Download data from Yahoo Finance
                ticker = yf.Ticker(symbol)

                # For new files, download complete 2 years
                # For existing files, continue from last date
                if is_new_file:
                    download_start = start_date
                else:
                    # For existing files, start 30 days before to have overlap
                    try:
                        existing_df = pd.read_csv(file_path)
                        if len(existing_df) > 0:
                            last_date_str = existing_df["Date"].iloc[-1]
                            last_date = datetime.strptime(last_date_str, "%Y-%m-%d")
                            download_start = last_date - timedelta(days=30)
                        else:
                            download_start = start_date
                    except:
                        download_start = start_date

                data = ticker.history(
                    start=download_start.strftime("%Y-%m-%d"),
                    end=end_date.strftime("%Y-%m-%d"),
                    interval="1d",
                    auto_adjust=True,
                    prepost=False,
                )

                if len(data) == 0:
                    print(
                        f"   No data found for {symbol} - possibly delisted or invalid symbol"
                    )
                    failed_downloads.append(symbol)
                    continue

                # Remove holidays and incomplete data
                data = data.dropna()

                # Format columns according to original code
                data = data.reset_index()

                # Add Adj Close if not present
                if "Adj Close" not in data.columns:
                    data["Adj Close"] = data["Close"]

                # Format date
                data["Date"] = data["Date"].dt.strftime("%Y-%m-%d")

                # Select required columns and round prices
                final_data = pd.DataFrame(
                    {
                        "Date": data["Date"],
                        "Open": data["Open"].round(2),
                        "High": data["High"].round(2),
                        "Low": data["Low"].round(2),
                        "Close": data["Close"].round(2),
                        "Adj Close": data["Adj Close"].round(2),
                        "Volume": data["Volume"].astype(int),
                    }
                )

                # For existing files, merge with old data
                if not is_new_file and file_exists:
                    try:
                        existing_df = pd.read_csv(file_path)
                        # Combine old and new data and remove duplicates
                        combined_df = pd.concat(
                            [existing_df, final_data], ignore_index=True
                        )
                        # Remove duplicates based on date
                        combined_df = combined_df.drop_duplicates(
                            subset=["Date"], keep="last"
                        )
                        # Sort by date
                        combined_df["Date"] = pd.to_datetime(combined_df["Date"])
                        combined_df = combined_df.sort_values("Date")
                        combined_df["Date"] = combined_df["Date"].dt.strftime(
                            "%Y-%m-%d"
                        )
                        final_data = combined_df
                        print(
                            f"   Merged with existing data: {len(final_data)} total records"
                        )
                    except Exception as e:
                        print(f"   Warning: Could not merge with existing data: {e}")
                        print(f"   Using new data only: {len(final_data)} records")

                # Save file
                final_data.to_csv(file_path, index=False)

                successful_downloads += 1
                if is_new_file:
                    new_files_created += 1
                    print(f"   ✅ Created new file with {len(final_data)} records")
                else:
                    updated_files += 1
                    print(
                        f"   ✅ Updated existing file with {len(final_data)} total records"
                    )

        except Exception as e:
            print(f"   Error downloading {symbol}: {e}")
            failed_downloads.append(symbol)

    print(f"\nDownload Summary:")
    print(f"   Successfully processed: {successful_downloads}")
    print(f"   New files created: {new_files_created}")
    print(f"   Updated files: {updated_files}")
    print(f"   Skipped (fresh): {skipped_files}")
    print(f"   Failed: {len(failed_downloads)}")

    if failed_downloads:
        print(f"   Failed symbols: {', '.join(failed_downloads[:10])}")
        if len(failed_downloads) > 10:
            print(f"   ... and {len(failed_downloads) - 10} more")

    # Main condition: Are enough files processed?
    if successful_downloads < 80:
        print(f"\nError: Insufficient processed files ({successful_downloads})")
        print("   At least 80 stocks must be processed successfully to proceed.")
        print("   Please check your internet connection and try again.")
        return False

    # Warning if many downloads failed
    if (updated_files > 0 or new_files_created > 0) and len(failed_downloads) > 20:
        print(f"\nWarning: Many downloads failed ({len(failed_downloads)})")
        print("   But enough files were processed to proceed.")

    print(f"\nData processing completed successfully!")
    print(f"Total processed files: {successful_downloads}")

    # Status-specific messages
    if new_files_created > 0:
        print(f"Created {new_files_created} new stock data files.")
    if updated_files > 0:
        print(f"Updated {updated_files} files with fresh data.")
    if updated_files == 0 and new_files_created == 0 and skipped_files > 0:
        print(
            "All data files are up-to-date (likely due to market closure or weekend)."
        )

    return True


def clean_old_pickle_files():
    """
    Remove old pickle files to force regeneration.
    
    This should be called after updating stock data to ensure
    the model uses the latest data.
    
    Returns:
        bool: True if any files were removed
    """
    pickle_files = [
        os.path.join(data_dir, "model_data.pickle"),
    ]

    removed_count = 0
    for file_path in pickle_files:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"   Removed old pickle file: {file_path}")
                removed_count += 1
            except Exception as e:
                print(f"   Warning: Could not remove {file_path}: {e}")

    if removed_count > 0:
        print(f"   Cleaned {removed_count} old pickle files")

    return removed_count > 0


def verify_files():
    """
    Verify that all required files exist and are valid.
    
    Checks for:
    - Stock_category.csv
    - Edge files (full_inner_edge.npy, etc.)
    - Pickle file with correct structure (located in data/processed)
    - SP500_dataset directory with at least 80 CSV files
    
    Returns:
        bool: True if all files are present and valid
    """
    print("\nVerification:")
    processed_dir = os.path.join(os.path.dirname(data_dir), "processed")
    
    required_files = [
        ("Stock_category.csv", data_dir),
        ("full_inner_edge.npy", data_dir),
        ("edge_10.npy", data_dir),
        ("inner1Sec_edge.npy", data_dir),
        ("outer_edge.npy", data_dir),
        ("model_data.pickle", processed_dir),
    ]

    all_good = True
    for filename, file_dir in required_files:
        file_path = os.path.join(file_dir, filename)
        if os.path.exists(file_path):
            if filename.endswith(".pickle"):
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                print(f"  ✅ {filename} ({size_mb:.1f} MB)")

                # Verify pickle file content
                try:
                    with open(file_path, "rb") as f:
                        data = pickle.load(f)
                    if "train" in data and "test" in data:
                        print(f"     Train samples: {data['train']['x1'].shape[0]}")
                        print(f"     Test samples: {data['test']['x1'].shape[0]}")

                        # Check number of weeks
                        weeks_found = []
                        for week_num in range(1, 5):
                            week_key = f"x{week_num}"
                            if week_key in data["train"]:
                                weeks_found.append(week_key)

                        if len(weeks_found) == 3 or len(weeks_found) == 4:
                            print(f"     ✅ weeks available: {', '.join(weeks_found)}")
                        else:
                            print(
                                f"     Expected 3 or 4 weeks, found {len(weeks_found)}: {', '.join(weeks_found)}"
                            )
                            all_good = False

                    else:
                        print(f"     Invalid pickle structure")
                        all_good = False
                except Exception as e:
                    print(f"     Cannot read pickle file: {e}")
                    all_good = False
            else:
                print(f"  ✅ {filename}")
        else:
            print(f"  ❌ {filename} - Missing!")
            all_good = False

    # Check SP500_dataset
    dataset_dir = os.path.join(data_dir, "SP500_dataset")
    if os.path.exists(dataset_dir):
        csv_files = len([f for f in os.listdir(dataset_dir) if f.endswith(".csv")])
        print(f"  ✅ SP500_dataset/ ({csv_files} CSV files)")
        if csv_files < 80:
            print(f"     Expected at least 80 CSV files, found only {csv_files}")
            all_good = False
    else:
        print(f"  ❌ SP500_dataset/ - Missing!")
        all_good = False

    if all_good:
        print("\n✅ Setup successful! You can now run train.py!")
    else:
        print("\n❌ Some files are missing or invalid. Please check the errors above.")

    return all_good


def get_reference_stock():
    """
    Find reference stock based on shortest data length.
    
    Returns the first available stock from a priority list of stocks
    with historically shorter data lengths, or falls back to the first
    available stock in the dataset.
    
    Returns:
        str: Stock symbol to use as reference
        
    Raises:
        FileNotFoundError: If no stock data files are found
    """
    try:
        # Read category file
        sp500_df = pd.read_csv(os.path.join(data_dir, "Stock_category.csv"))
        companies = sp500_df["company"].tolist()

        # Priority stocks with shortest data length
        priority_stocks = ["REGN", "WFC", "MS"]

        # Try priority stocks first
        for stock in priority_stocks:
            stock_file = os.path.join(data_dir, "SP500_dataset", f"{stock}.csv")
            if stock in companies and os.path.exists(stock_file):
                print(f"  Using {stock} as reference stock (shortest length priority)")
                return stock

        # If none of priority_stocks exist, use first available
        for company in companies:
            company_file = os.path.join(data_dir, "SP500_dataset", f"{company}.csv")
            if os.path.exists(company_file):
                print(
                    f"  Using {company} as reference stock (fallback first available)"
                )
                return company

        # If no files found
        print(f"  No CSV files found in SP500_dataset!")
        raise FileNotFoundError("No stock data available for reference")

    except Exception as e:
        print(f"  Error finding reference stock: {e}")
        raise


def fix_device_config(use_cpu=False):
    """
    Fix device configuration in parse_arg.py.
    
    Updates the default device setting based on CUDA availability.
    
    Args:
        use_cpu (bool): If True, set device to 'cpu', otherwise to 'cuda:0'
    """
    try:
        parse_arg_path = os.path.join(src_dir, "parse_arg.py")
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


def update_data_with_options():
    """
    Main function for updating data with different options.
    
    Provides an interactive menu for users to choose between:
    1. Update only stale data (older than 1 day)
    2. Force update all data
    3. Skip data update
    
    Returns:
        bool: True if update was successful or skipped
    """
    print("=== Data Update Options ===")
    print("1. Update only stale data (older than 1 day)")
    print("2. Force update all data")
    print("3. Skip data update")

    while True:
        choice = input("\nChoose option (1-3): ").strip()

        if choice == "1":
            print("\nUpdating stale data...")
            success = download_real_sp500_data(force_update=False, min_age_days=1)
            if success:
                clean_old_pickle_files()
            return success

        elif choice == "2":
            print("\nForce updating all data...")
            success = download_real_sp500_data(force_update=True, min_age_days=0)
            if success:
                clean_old_pickle_files()
            return success

        elif choice == "3":
            print("\nSkipping data update...")
            return True

        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


def get_sector_info():
    """
    Read sector information from Stock_category.csv.
    
    Returns:
        tuple: (num_sectors, stocks_per_sector, max_stocks, min_stocks)
            - num_sectors (int): Total number of unique sectors
            - stocks_per_sector (dict): Number of stocks per sector
            - max_stocks (int): Maximum stocks in any sector
            - min_stocks (int): Minimum stocks in any sector
    """
    df = pd.read_csv(os.path.join(data_dir, "Stock_category.csv"))

    # Total number of sectors
    num_sectors = df["category"].nunique()

    # Number of stocks per sector (as dictionary)
    stocks_per_sector = df.groupby("category")["company"].count().to_dict()

    # Get max and min stock counts
    max_stocks = max(stocks_per_sector.values())
    min_stocks = min(stocks_per_sector.values())

    return num_sectors, stocks_per_sector, max_stocks, min_stocks