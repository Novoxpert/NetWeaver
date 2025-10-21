"""
NetWeaver Prediction Service
Microservice for prediction with recent hours data

Usage:
    python src/services/netweaver_prediction_service.py
    python src/services/netweaver_prediction_service.py --latest_hours 6
    python src/services/netweaver_prediction_service.py --latest_hours 12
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
        description='NetWeaver prediction service with recent hours data'
    )
    parser.add_argument(
        '--latest_hours',
        type=int,
        default=6,
        help='Number of past hours to fetch data (default: 6)'
    )
    
    args = parser.parse_args()
    
    # Calculate start and end datetime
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
    print("="*80)
    
    # Step 1: Fetch and process data for prediction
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