"""
NetWeaver Fine-tuning Service
Microservice for fine-tuning the model with data from the past few hours.

Usage:
    python services/netweaver_finetune_service.py --latest_hours 5
    python services/netweaver_finetune_service.py --latest_hours 2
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
        description='NetWeaver model fine-tuning service using recent data'
    )
    parser.add_argument(
        '--latest_hours',
        type=int,
        default=5,
        help='Number of past hours to fetch data for (default: 5)'
    )
    
    args = parser.parse_args()
    
    # Calculate start and end times
    end_date = datetime.now()
    start_date = end_date - timedelta(hours=args.latest_hours)
    
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    print("="*80)
    print("🔧 NetWeaver Fine-tuning Service")
    print("="*80)
    print(f"⏰ Time range: Last {args.latest_hours} hour(s)")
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
    
    # Step 2: Fine-tune the model
    finetune_cmd = [
        sys.executable,
        "src/train.py",
        "--mode", "finetune"
    ]
    
    success = run_command(finetune_cmd, "Step 2: Fine-tune the model")
    
    if not success:
        print("\n❌ Fine-tuning failed.")
        sys.exit(1)
    
    # Successfully finished
    print("\n" + "="*80)
    print("✅ Fine-tuning service completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
