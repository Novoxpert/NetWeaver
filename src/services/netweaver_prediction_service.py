"""
NetWeaver Prediction Service
Microservice for prediction with recent hours data or custom time range

Usage (from Code directory):
    cd C:\Project\FinGAT\Code
    
    # Default: Last 6 hours
    python -m NetWeaver.src.services.netweaver_prediction_service
    
    # Custom hours
    python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12
    
    # Custom time range (UTC)
    python -m NetWeaver.src.services.netweaver_prediction_service --start_time "2025-11-20 10:00:00" --end_time "2025-11-20 22:00:00"
    
    # With future steps
    python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --future_steps 10
    
    # Without timestamp in output files
    python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --no_timestamp
    
    # Full detailed output
    python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12 --future_steps 5 --save_details
    
    # Use specific model
    python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --model_path path/to/model.pth
"""

import subprocess
import sys
import argparse
from datetime import datetime, timedelta
from pathlib import Path

# ============================================================================  
# PATH SETUP
# ============================================================================  

SCRIPT_DIR = Path(__file__).resolve().parent  # NetWeaver/src/services
SRC_DIR = SCRIPT_DIR.parent  # NetWeaver/src
PROJECT_ROOT = SRC_DIR.parent  # NetWeaver
CODE_ROOT = PROJECT_ROOT.parent  # Code

print(f"📂 Service Path Configuration:")
print(f"   Script directory: {SCRIPT_DIR}")
print(f"   Src directory: {SRC_DIR}")
print(f"   Project root (NetWeaver): {PROJECT_ROOT}")
print(f"   Code directory: {CODE_ROOT}")

# ============================================================================  
# COMMAND RUNNER
# ============================================================================  

def run_command(cmd, description, cwd=None):
    """Execute command and display output."""
    print(f"\n{'='*80}")
    print(f"▶️  {description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}")
    if cwd:
        print(f"Working directory: {cwd}")
    print()
    
    try:
        subprocess.run(cmd, check=True, text=True, capture_output=False, cwd=cwd)
        print(f"\n✅ {description} - Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} - Failed")
        print(f"Error code: {e.returncode}")
        return False
    except Exception as e:
        print(f"\n❌ {description} - Exception occurred")
        print(f"Error: {str(e)}")
        return False


# ============================================================================  
# DATE/TIME VALIDATION
# ============================================================================  

def parse_time_string(time_str, param_name):
    """Parse and validate time string in format 'YYYY-MM-DD HH:MM:SS'."""
    try:
        dt = datetime.strptime(time_str.strip(), "%Y-%m-%d %H:%M:%S")
        return dt
    except ValueError:
        raise ValueError(
            f"Invalid format for {param_name}: '{time_str}'\n"
            f"Expected format: 'YYYY-MM-DD HH:MM:SS' (e.g., '2025-11-20 10:00:00')"
        )


def validate_time_range(start_dt, end_dt):
    """Validate start and end time relationship."""
    if start_dt >= end_dt:
        raise ValueError(
            f"Start time must be before end time!\n"
            f"  Start: {start_dt}\n"
            f"  End: {end_dt}"
        )
    
    duration = end_dt - start_dt
    duration_hours = duration.total_seconds() / 3600
    
    if duration_hours < 1:
        raise ValueError(
            f"Time range too short: {duration_hours:.2f} hours\n"
            f"Minimum recommended: 1 hour"
        )
    
    if duration_hours > 168:  # 7 days
        print(f"⚠️  Warning: Very long time range ({duration_hours:.1f} hours / {duration_hours/24:.1f} days)")
        print(f"   This may take a long time to process.")
    
    return duration_hours


# ============================================================================  
# MAIN SERVICE
# ============================================================================  

def main():
    parser = argparse.ArgumentParser(
        description='NetWeaver prediction service with recent hours data or custom time range',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (run from Code directory):
  # Using latest hours (default)
  python -m NetWeaver.src.services.netweaver_prediction_service
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12
  
  # Using custom time range (UTC)
  python -m NetWeaver.src.services.netweaver_prediction_service --start_time "2025-11-20 10:00:00" --end_time "2025-11-20 22:00:00"
  python -m NetWeaver.src.services.netweaver_prediction_service --start_time "2025-11-20 10:00:00" --end_time "2025-11-20 22:00:00" --future_steps 10
  
  # Other options
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --future_steps 10
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --no_timestamp
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12 --save_details

Time Mode Options:
  1. Use --latest_hours: Fetch data from the last N hours (default: 6)
  2. Use --start_time and --end_time: Specify exact UTC time range
  
  Note: If both are provided, --start_time and --end_time take priority.

Arguments:
  --latest_hours INT      Number of past hours to fetch data (default: 6)
  --start_time STR        UTC start time: "YYYY-MM-DD HH:MM:SS"
  --end_time STR          UTC end time: "YYYY-MM-DD HH:MM:SS"
  --future_steps INT      Steps ahead to predict (each step = 3 minutes)
  --model_path PATH       Path to specific model file (optional)
  --device STR            Device to use: cuda:0 or cpu (default: auto-detect)
  --save_details          Save all predictions to JSON and CSV
  --no_timestamp          Save files without timestamp suffix
        """
    )
    
    # Time range options
    parser.add_argument('--latest_hours', type=int, default=6,
                        help='Number of past hours to fetch data (default: 6)')
    parser.add_argument('--start_time', type=str, default=None,
                        help='UTC start time format: "YYYY-MM-DD HH:MM:SS"')
    parser.add_argument('--end_time', type=str, default=None,
                        help='UTC end time format: "YYYY-MM-DD HH:MM:SS"')
    
    # Prediction options
    parser.add_argument('--future_steps', type=int, default=None,
                        help='Number of steps ahead to predict (each step = 3 minutes)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to specific model file (optional)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (default: auto-detect cuda:0 or cpu)')
    parser.add_argument('--save_details', action='store_true',
                        help='Save all predictions to JSON and CSV')
    parser.add_argument('--no_timestamp', action='store_true',
                        help='Save output files with fixed names (no timestamp suffix)')

    args = parser.parse_args()
    
    # ========================================================================
    # DETERMINE TIME RANGE
    # ========================================================================
    
    use_custom_time = (args.start_time is not None or args.end_time is not None)
    
    if use_custom_time:
        # Custom time range mode
        if args.start_time is None or args.end_time is None:
            print("❌ Error: Both --start_time and --end_time must be provided together")
            print("   Example: --start_time '2025-11-20 10:00:00' --end_time '2025-11-20 22:00:00'")
            sys.exit(1)
        
        try:
            start_date = parse_time_string(args.start_time, "--start_time")
            end_date = parse_time_string(args.end_time, "--end_time")
            duration_hours = validate_time_range(start_date, end_date)
            time_mode = "Custom Time Range"
        except ValueError as e:
            print(f"❌ Error: {e}")
            sys.exit(1)
    else:
        # Latest hours mode
        if args.latest_hours <= 0:
            print(f"❌ Error: --latest_hours must be positive (got: {args.latest_hours})")
            sys.exit(1)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(hours=args.latest_hours)
        duration_hours = args.latest_hours
        time_mode = f"Latest {args.latest_hours} Hours"
    
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    # ========================================================================
    # DISPLAY SERVICE INFO
    # ========================================================================
    
    print("\n" + "="*80)
    print("🔮 NetWeaver Prediction Service")
    print("="*80)
    print(f"⏰ Time Mode: {time_mode}")
    print(f"📅 From: {start_str}")
    print(f"📅 To: {end_str}")
    print(f"⏱️  Duration: {duration_hours:.2f} hours ({duration_hours/24:.2f} days)")
    
    if use_custom_time:
        now = datetime.now()
        if end_date > now:
            print(f"⚠️  Note: End time is in the future ({(end_date - now).total_seconds()/60:.1f} minutes ahead)")
    
    if args.future_steps is not None:
        minutes_ahead = args.future_steps * 3
        print(f"📈 Future Steps: {args.future_steps} ({minutes_ahead} minutes ahead)")
    else:
        print(f"📈 Future Steps: Latest available")
    
    if args.model_path:
        print(f"🤖 Model: {args.model_path}")
    else:
        print(f"🤖 Model: Latest trained model")
    
    if args.device:
        print(f"💻 Device: {args.device}")
    else:
        print(f"💻 Device: Auto-detect")
    
    print(f"💾 Save Details: {'Yes ✅' if args.save_details else 'No (Top 20 only)'}")
    print(f"🗂️  Timestamp in filenames: {'Disabled ⏭️' if args.no_timestamp else 'Enabled ✅'}")
    print("="*80)
    
    # ========================================================================
    # STEP 1: FETCH AND PROCESS DATA
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("STEP 1: Data Pipeline - Fetching Data")
    print(f"{'='*80}")
    
    pipeline_cmd = [
        sys.executable,
        "-m",
        "NetWeaver.src.data_pipeline",
        "--mode", "predict",
        "--start", start_str,
        "--end", end_str,
        "--force-update"
    ]
    
    success = run_command(pipeline_cmd, "Step 1: Fetch and process prediction data", cwd=str(CODE_ROOT))
    if not success:
        print("\n❌ Data fetching failed. Service stopped.")
        print("   Check API credentials, network connection, and date range.")
        sys.exit(1)
    
    # ========================================================================
    # STEP 2: RUN PREDICTION
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("STEP 2: Model Prediction")
    print(f"{'='*80}")
    
    predict_cmd = [sys.executable, "-m", "NetWeaver.src.predict"]
    
    if args.future_steps is not None:
        predict_cmd.extend(["--future_steps", str(args.future_steps)])
    if args.model_path:
        predict_cmd.extend(["--model_path", args.model_path])
    if args.device:
        predict_cmd.extend(["--device", args.device])
    if args.save_details:
        predict_cmd.append("--save_details")
    if args.no_timestamp:
        predict_cmd.append("--no_timestamp")
    
    success = run_command(predict_cmd, "Step 2: Run prediction", cwd=str(CODE_ROOT))
    if not success:
        print("\n❌ Prediction failed. Check model file, processed data, and GPU memory if using CUDA.")
        sys.exit(1)
    
    # ========================================================================
    # SUCCESS SUMMARY
    # ========================================================================
    
    print("\n" + "="*80)
    print("✅ PREDICTION SERVICE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"📊 Results saved in: {PROJECT_ROOT / 'results' / 'predict'}")
    print(f"⏰ Time Mode: {time_mode}")
    print(f"📅 Data range: {start_str} to {end_str}")
    print(f"⏱️  Duration: {duration_hours:.2f} hours")
    if args.future_steps is not None:
        minutes_ahead = args.future_steps * 3
        print(f"📈 Prediction: {args.future_steps} steps ahead ({minutes_ahead} minutes)")
    else:
        print(f"📈 Prediction: Latest available")
    print("="*80)
    
    print(f"\n💡 Next Steps:")
    print(f"   1. Review predictions in: {PROJECT_ROOT / 'results' / 'predict'}")
    print(f"   2. Check Top 20 stocks in CSV file")
    print(f"   3. Use predictions for trading decisions")
    if not args.save_details:
        print(f"   4. Re-run with --save_details for complete analysis")
    print()


if __name__ == "__main__":
    main()