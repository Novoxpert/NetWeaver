"""
NetWeaver Prediction Service
Microservice for prediction with recent hours data

Usage:
    python src/services/netweaver_prediction_service.py
    python src/services/netweaver_prediction_service.py --latest_hours 6
    python src/services/netweaver_prediction_service.py --latest_hours 12 --future_steps 10
    python src/services/netweaver_prediction_service.py --latest_hours 6 --future_steps 5 --no_timestamp
"""

import subprocess
import sys
import argparse
from datetime import datetime, timedelta
from pathlib import Path


def run_command(cmd, description):
    """Execute command and display output"""
    print(f"\n{'='*80}")
    print(f"▶️  {description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        subprocess.run(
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
        description='NetWeaver prediction service with recent hours data'
    )
    parser.add_argument(
        '--latest_hours',
        type=int,
        default=6,
        help='Number of past hours to fetch data (default: 6)'
    )
    parser.add_argument(
        '--future_steps',
        type=int,
        default=None,
        help='Number of steps ahead to predict (e.g., 5=15min, 10=30min)'
    )
    parser.add_argument(
        '--no_timestamp',
        action='store_true',
        help='Save output files with fixed names (no timestamp suffix)'
    )

    args = parser.parse_args()
    
    # Calculate time range
    end_date = datetime.now()
    start_date = end_date - timedelta(hours=args.latest_hours)
    
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    print("="*80)
    print("🔮 NetWeaver Prediction Service")
    print("="*80)
    print(f"⏰ Time range: Last {args.latest_hours} hours")
    print(f"📅 From: {start_str}")
    print(f"📅 To: {end_str}")
    print(f"📈 Future Steps: {args.future_steps if args.future_steps else 'Latest available'}")
    print(f"🗂️ Timestamp in filenames: {'Disabled' if args.no_timestamp else 'Enabled'}")
    print("="*80)
    
    # Step 1: Fetch and process data
    pipeline_cmd = [
        sys.executable,
        "src/data_pipeline.py",
        "--mode", "predict",
        "--start", start_str,
        "--end", end_str,
        "--force-update"
    ]
    
    success = run_command(pipeline_cmd, "Step 1: Fetch and process data")
    if not success:
        print("\n❌ Error in data fetching. Service stopped.")
        sys.exit(1)
    
    # Step 2: Run prediction
    predict_cmd = [
        sys.executable,
        "src/predict.py"
    ]
    
    # اضافه کردن آرگومان‌ها به predict.py
    if args.future_steps is not None:
        predict_cmd.extend(["--future_steps", str(args.future_steps)])
    
    if args.no_timestamp:
        predict_cmd.append("--no_timestamp")
    
    success = run_command(predict_cmd, "Step 2: Run prediction")
    if not success:
        print("\n❌ Error in prediction.")
        sys.exit(1)
    
    # Success
    print("\n" + "="*80)
    print("✅ Prediction service completed successfully!")
    print(f"📊 Results saved in results/predict")
    print("="*80)


if __name__ == "__main__":
    main()
