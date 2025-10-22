"""
NetWeaver Fine-tuning Service
Microservice for fine-tuning the model with data from the past few hours.

Usage:
    python services/netweaver_finetune_service.py --latest_hours 5
    python services/netweaver_finetune_service.py --latest_hours 2
    python services/netweaver_finetune_service.py --latest_hours 5 --no_analysis
    python services/netweaver_finetune_service.py --latest_hours 2 --analysis_level basic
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
    parser.add_argument(
        '--no_analysis',
        action='store_true',
        help='Skip performance analysis after training'
    )
    parser.add_argument(
        '--analysis_level',
        type=str,
        choices=['basic', 'full'],
        help='Level of analysis to perform (basic or full)'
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
    if args.no_analysis:
        print("📊 Analysis: Disabled")
    elif args.analysis_level:
        print(f"📊 Analysis: {args.analysis_level.capitalize()}")
    else:
        print("📊 Analysis: Default (Full)")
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
    
    # Add analysis arguments
    if args.no_analysis:
        finetune_cmd.append("--no_analysis")
    elif args.analysis_level:
        finetune_cmd.extend(["--analysis_level", args.analysis_level])
    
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