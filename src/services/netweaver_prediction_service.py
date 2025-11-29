"""
NetWeaver Prediction Service
Microservice for prediction with recent hours data

Usage (from Code directory):
    cd C:\Project\FinGAT\Code
    
    # Default: Last 6 hours, latest prediction
    python -m NetWeaver.src.services.netweaver_prediction_service
    
    # Custom hours
    python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12
    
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
# MAIN SERVICE
# ============================================================================  

def main():
    parser = argparse.ArgumentParser(
        description='NetWeaver prediction service with recent hours data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (run from Code directory):
  python -m NetWeaver.src.services.netweaver_prediction_service
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --future_steps 10
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 6 --no_timestamp
  python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12 --save_details
  python -m NetWeaver.src.services.netweaver_prediction_service --model_path path/to/model.pth

Arguments:
  --latest_hours INT      Number of past hours to fetch data (default: 6)
  --future_steps INT      Steps ahead to predict (each step = 3 minutes)
                         If not specified, uses latest available prediction
  --model_path PATH       Path to specific model file (optional)
  --device STR           Device to use: cuda:0 or cpu (default: auto-detect)
  --save_details         Save all predictions to JSON and CSV
  --no_timestamp         Save files without timestamp suffix
        """
    )
    
    parser.add_argument('--latest_hours', type=int, default=6,
                        help='Number of past hours to fetch data (default: 6)')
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
    
    end_date = datetime.now()
    start_date = end_date - timedelta(hours=args.latest_hours)
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    print("\n" + "="*80)
    print("🔮 NetWeaver Prediction Service")
    print("="*80)
    print(f"⏰ Time range: Last {args.latest_hours} hours")
    print(f"📅 From: {start_str}")
    print(f"📅 To: {end_str}")
    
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
    
    # Step 1: Fetch and process prediction data
    print(f"\n{'='*80}")
    print("STEP 1: Data Pipeline - Fetching Recent Data")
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
    
    # Step 2: Run prediction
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
    
    print("\n" + "="*80)
    print("✅ PREDICTION SERVICE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"📊 Results saved in: {PROJECT_ROOT / 'results' / 'predict'}")
    print(f"⏰ Data range: {start_str} to {end_str}")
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
