"""
NetWeaver Training Service
Microservice for training the model with data from the past month(s).

Usage (from Code directory):
    cd C:\Project\FinGAT\Code
    
    # Train with last 1 month
    python -m NetWeaver.src.services.netweaver_train_service --latest_month 1
    
    # Train with last 2 months
    python -m NetWeaver.src.services.netweaver_train_service --latest_month 2
    
    # Without analysis
    python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --no_analysis
    
    # With basic analysis only
    python -m NetWeaver.src.services.netweaver_train_service --latest_month 2 --analysis_level basic
    
    # Custom epochs and model
    python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --epochs 30 --model CAT
"""

import subprocess
import sys
import argparse
from datetime import datetime, timedelta
from pathlib import Path

# ============================================================================
# PATH SETUP
# ============================================================================

# Get project paths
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
    """Run a command and display its output."""
    print(f"\n{'='*80}")
    print(f"▶️  {description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}")
    if cwd:
        print(f"Working directory: {cwd}")
    print()
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            text=True,
            capture_output=False,
            cwd=cwd
        )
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
        description='NetWeaver model training service with data from the past month(s)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (run from Code directory):
  # Train with last 1 month of data
  python -m NetWeaver.src.services.netweaver_train_service --latest_month 1
  
  # Train with last 2 months
  python -m NetWeaver.src.services.netweaver_train_service --latest_month 2
  
  # Without analysis (faster)
  python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --no_analysis
  
  # With basic analysis only
  python -m NetWeaver.src.services.netweaver_train_service --latest_month 2 --analysis_level basic
  
  # Custom epochs
  python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --epochs 30
  
  # Custom model and device
  python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --model CAT --device cuda:0

Arguments:
  --latest_month INT      Number of past months to fetch data (default: 1)
  --epochs INT            Number of training epochs (default: 20)
  --model STR             Model type: CG, CAT, or CPool (default: CAT)
  --device STR            Device to use: cuda:0 or cpu (default: auto-detect)
  --no_analysis           Skip performance analysis after training
  --analysis_level STR    Level of analysis: basic, medium, or full (default: full)
        """
    )
    
    parser.add_argument(
        '--latest_month',
        type=int,
        default=1,
        help='Number of past months to fetch data for (default: 1)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=20,
        help='Number of training epochs (default: 20)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='CAT',
        choices=['CG', 'CAT', 'CPool'],
        help='Model type: CG, CAT, or CPool (default: CAT)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (default: auto-detect cuda:0 or cpu)'
    )
    parser.add_argument(
        '--no_analysis',
        action='store_true',
        help='Skip performance analysis after training'
    )
    parser.add_argument(
        '--analysis_level',
        type=str,
        choices=['basic', 'medium', 'full'],
        default=None,
        help='Level of analysis to perform (basic, medium, or full)'
    )
    
    args = parser.parse_args()
    
    # Calculate start and end dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30 * args.latest_month)
    
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    print("\n" + "="*80)
    print("🚀 NetWeaver Training Service")
    print("="*80)
    print(f"📅 Time Range: Last {args.latest_month} month(s)")
    print(f"📅 From: {start_str}")
    print(f"📅 To: {end_str}")
    print(f"🎯 Model: {args.model}")
    print(f"🔄 Epochs: {args.epochs}")
    
    if args.device:
        print(f"💻 Device: {args.device}")
    else:
        print(f"💻 Device: Auto-detect")
    
    if args.no_analysis:
        print("📊 Analysis: Disabled ⏭️")
    elif args.analysis_level:
        print(f"📊 Analysis: {args.analysis_level.capitalize()} ✅")
    else:
        print("📊 Analysis: Default (Full) ✅")
    print("="*80)
    
    # Step 1: Fetch and process data for training
    print(f"\n{'='*80}")
    print("STEP 1: Data Pipeline - Fetching Historical Data")
    print(f"{'='*80}")
    
    pipeline_cmd = [
        sys.executable,
        "-m",
        "NetWeaver.src.data_pipeline",
        "--mode", "train",
        "--start", start_str,
        "--end", end_str,
        "--force-update"
    ]
    
    success = run_command(
        pipeline_cmd,
        "Step 1: Fetch and process training data",
        cwd=str(CODE_ROOT)
    )
    
    if not success:
        print("\n❌ Data retrieval failed. Stopping service.")
        print("   Please check:")
        print("   1. API credentials are configured")
        print("   2. Network connection is available")
        print("   3. Date range is valid")
        print("   4. Sufficient disk space for data storage")
        sys.exit(1)
    
    # Step 2: Train the model
    print(f"\n{'='*80}")
    print("STEP 2: Model Training")
    print(f"{'='*80}")
    
    train_cmd = [
        sys.executable,
        "-m",
        "NetWeaver.src.train",
        "--mode", "train",
        "--model", args.model,
        "--epochs", str(args.epochs)
    ]
    
    # Add device argument if specified
    if args.device:
        train_cmd.extend(["--device", args.device])
    
    # Add analysis arguments
    if args.no_analysis:
        train_cmd.append("--no_analysis")
    elif args.analysis_level:
        train_cmd.extend(["--analysis_level", args.analysis_level])
    
    success = run_command(
        train_cmd,
        "Step 2: Train the model",
        cwd=str(CODE_ROOT)
    )
    
    if not success:
        print("\n❌ Model training failed.")
        print("   Please check:")
        print("   1. Training data was processed correctly")
        print("   2. GPU memory is sufficient (if using CUDA)")
        print("   3. Sufficient disk space for model checkpoints")
        sys.exit(1)
    
    # Successfully finished
    print("\n" + "="*80)
    print("✅ TRAINING SERVICE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"📊 Model trained with data from: {start_str} to {end_str}")
    print(f"🎯 Model type: {args.model}")
    print(f"🔄 Epochs: {args.epochs}")
    print(f"📁 Model saved in: {PROJECT_ROOT / 'results' / 'saved_models'}")
    print(f"📈 Training logs in: {PROJECT_ROOT / 'results' / 'train'}")
    print("="*80)
    
    # Optional: Show next steps
    print(f"\n💡 Next Steps:")
    print(f"   1. Review training logs in: {PROJECT_ROOT / 'results' / 'train'}")
    print(f"   2. Evaluate model performance metrics")
    print(f"   3. Run predictions with trained model:")
    print(f"      python -m NetWeaver.src.predict")
    print(f"   4. Consider fine-tuning with recent data:")
    print(f"      python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5")
    print()


if __name__ == "__main__":
    main()