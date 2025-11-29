"""
NetWeaver Fine-tuning Service
Microservice for fine-tuning the model with recent hours data.

Usage (from Code directory):
    cd C:\Project\FinGAT\Code
    
    # Fine-tune with last 5 hours
    python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5
    
    # Fine-tune with last 2 hours
    python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 2
    
    # Without analysis
    python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5 --no_analysis
    
    # With basic analysis only
    python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 2 --analysis_level basic
    
    # Custom epochs
    python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5 --epochs 10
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
    """Run a command and display its output."""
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
        description='NetWeaver model fine-tuning service using recent data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (run from Code directory):
  python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5
  python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 2
  python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5 --no_analysis
  python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 2 --analysis_level basic
  python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5 --epochs 10
  python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 3 --model CAT --device cuda:0

Arguments:
  --latest_hours INT      Number of past hours to fetch data (default: 5)
  --epochs INT            Number of training epochs (default: 20)
  --model STR             Model type: CG, CAT, or CPool (default: CAT)
  --device STR            Device to use: cuda:0 or cpu (default: auto-detect)
  --no_analysis           Skip performance analysis after training
  --analysis_level STR    Level of analysis: basic, medium, or full (default: full)
        """
    )
    
    parser.add_argument('--latest_hours', type=int, default=5,
                        help='Number of past hours to fetch data for (default: 5)')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs (default: 20)')
    parser.add_argument('--model', type=str, default='CAT', choices=['CG', 'CAT', 'CPool'],
                        help='Model type: CG, CAT, or CPool (default: CAT)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (default: auto-detect cuda:0 or cpu)')
    parser.add_argument('--no_analysis', action='store_true',
                        help='Skip performance analysis after training')
    parser.add_argument('--analysis_level', type=str, choices=['basic', 'medium', 'full'], default=None,
                        help='Level of analysis to perform (basic, medium, or full)')

    args = parser.parse_args()
    
    # Calculate start and end times
    end_date = datetime.now()
    start_date = end_date - timedelta(hours=args.latest_hours)
    start_str = start_date.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_date.strftime("%Y-%m-%d %H:%M:%S")
    
    print("\n" + "="*80)
    print("🔧 NetWeaver Fine-tuning Service")
    print("="*80)
    print(f"⏰ Time range: Last {args.latest_hours} hour(s)")
    print(f"📅 From: {start_str}")
    print(f"📅 To: {end_str}")
    print(f"🎯 Model: {args.model}")
    print(f"🔄 Epochs: {args.epochs}")
    print(f"💻 Device: {args.device if args.device else 'Auto-detect'}")
    print(f"📊 Analysis: {'Disabled ⏭️' if args.no_analysis else args.analysis_level.capitalize() if args.analysis_level else 'Default (Full) ✅'}")
    print("="*80)
    
    # Step 1: Fetch and process data for fine-tuning
    print(f"\n{'='*80}")
    print("STEP 1: Data Pipeline - Fetching Recent Data")
    print(f"{'='*80}")
    
    pipeline_cmd = [
        sys.executable,
        "-m",
        "NetWeaver.src.data_pipeline",
        "--mode", "finetune",
        "--start", start_str,
        "--end", end_str,
        "--force-update"
    ]
    
    success = run_command(pipeline_cmd, "Step 1: Fetch and process fine-tuning data", cwd=str(CODE_ROOT))
    if not success:
        print("\n❌ Data retrieval failed. Stopping service.")
        print("   Check API credentials, network connection, and date range.")
        sys.exit(1)
    
    # Step 2: Fine-tune the model
    print(f"\n{'='*80}")
    print("STEP 2: Model Fine-tuning")
    print(f"{'='*80}")
    
    finetune_cmd = [
        sys.executable,
        "-m",
        "NetWeaver.src.train",
        "--mode", "finetune",
        "--model", args.model,
        "--epochs", str(args.epochs)
    ]
    
    if args.device:
        finetune_cmd.extend(["--device", args.device])
    if args.no_analysis:
        finetune_cmd.append("--no_analysis")
    elif args.analysis_level:
        finetune_cmd.extend(["--analysis_level", args.analysis_level])
    
    success = run_command(finetune_cmd, "Step 2: Fine-tune the model", cwd=str(CODE_ROOT))
    if not success:
        print("\n❌ Fine-tuning failed.")
        print("   Check processed data, base model, and GPU memory if using CUDA.")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("✅ FINE-TUNING SERVICE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"📊 Model fine-tuned with data from: {start_str} to {end_str}")
    print(f"🎯 Model type: {args.model}")
    print(f"🔄 Epochs: {args.epochs}")
    print(f"📁 Results saved in: {PROJECT_ROOT / 'results' / 'saved_models'}")
    print("="*80)
    
    print(f"\n💡 Next Steps:")
    print(f"   1. Review training logs in: {PROJECT_ROOT / 'results' / 'finetune'}")
    print(f"   2. Run predictions with fine-tuned model: python -m NetWeaver.src.predict")
    print(f"   3. Compare with baseline model performance")
    print()


if __name__ == "__main__":
    main()
