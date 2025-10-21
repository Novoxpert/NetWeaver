"""
NetWeaver Training Service
Microservice for training the model with data from the past month.

Usage:
    python services/netweaver_train_service.py --latest_month 2
    python services/netweaver_train_service.py --latest_month 1
"""

import subprocess
import sys
import argparse
from datetime import datetime, timedelta
from pathlib import Path


def run_command(cmd, description):
    """Run a command and display its output"""
    print(f"\n{'='*80}")
    print(f"▶️  {description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            text=True,
            capture_output=False
        )
        print(f"\n✅ {description} - Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} - Failed")
        print(f"Error code: {e.returncode}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='NetWeaver model training service with data from the past month'
    )
    parser.add_argument(
        '--latest_month',
        type=int,
        default=1,
        help='Number of past months to fetch data for (default: 1)'
    )
    
    args = parser.parse_args()
    
    # Calculate start and end dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30 * args.latest_month)
    
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    print("="*80)
    print("🚀 NetWeaver Training Service")
    print("="*80)
    print(f"📅 Time Range: Last {args.latest_month} month(s)")
    print(f"📅 From: {start_str}")
    print(f"📅 To: {end_str}")
    print("="*80)
    
    # Step 1: Fetch and process data
    pipeline_cmd = [
        sys.executable,
        "src/data_pipeline.py",
        "--start", start_str,
        "--end", end_str,
        "--force-update"
    ]
    
    success = run_command(pipeline_cmd, "Step 1: Fetch and process data")
    
    if not success:
        print("\n❌ Data retrieval failed. Stopping service.")
        sys.exit(1)
    
    # Step 2: Train the model
    train_cmd = [
        sys.executable,
        "src/train.py"
    ]
    
    success = run_command(train_cmd, "Step 2: Train the model")
    
    if not success:
        print("\n❌ Model training failed.")
        sys.exit(1)
    
    # Successfully finished
    print("\n" + "="*80)
    print("✅ Training service completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
