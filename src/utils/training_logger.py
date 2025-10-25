"""
Training Logger Module - Console and file output logging

Handles dual output (console + file) for training sessions with automatic
log file management and project path resolution.
"""

import os
import sys
from datetime import datetime
from pathlib import Path


class TeeLogger:
    """Write output to both console and file simultaneously."""
    
    def __init__(self, *files):
        self.files = files
    
    def write(self, text):
        for f in self.files:
            f.write(text)
            f.flush()
    
    def flush(self):
        for f in self.files:
            f.flush()


def setup_training_logger(project_root=None, mode='train'):
    """
    Configure dual console and file logging for training.
    
    Args:
        project_root (str or Path, optional): Project root directory.
            If None, auto-detects from script location.
        mode (str): Training mode - 'train', 'finetune', or 'predict' (default: 'train')
        
    Returns:
        tuple: (log_file, original_stdout)
        
    Example:
        log_file, original_stdout = setup_training_logger(mode='train')
        try:
            # Your training code here
            print("This goes to both console and file")
        finally:
            restore_logger(log_file, original_stdout)
    """
    # Auto-detect project root if not provided
    if project_root is None:
        script_dir = Path(__file__).resolve().parent  # NetWeaver/src/utils
        project_root = script_dir.parent.parent  # NetWeaver
    else:
        project_root = Path(project_root)
    
    # Create results directory based on mode
    results_dir = project_root / "results" / mode
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = results_dir / f"training_log_{timestamp}.txt"
    
    # Open log file and setup dual output
    log_file = open(log_filename, "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = TeeLogger(original_stdout, log_file)
    
    # Print header to both console and file
    print("=" * 100)
    print(f"Training Log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    print(f"Log file: {log_filename}")
    print(f"Mode: {mode.upper()}")
    print(f"Project root: {project_root}")
    print("=" * 100)
    print()
    
    return log_file, original_stdout


def restore_logger(log_file, original_stdout):
    """
    Restore stdout to original and close log file.
    
    Args:
        log_file: File object to close
        original_stdout: Original stdout object to restore
        
    Example:
        restore_logger(log_file, original_stdout)
    """
    if log_file is not None and not log_file.closed:
        # Write footer before closing
        print()
        print("=" * 100)
        print(f"Log closed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 100)
        
        sys.stdout = original_stdout
        log_file.close()
        print("✅ Training log saved successfully.")


def create_simple_logger(project_root=None, mode='train', filename_prefix='log'):
    """
    Create a simple file logger without dual output.
    
    Args:
        project_root (str or Path, optional): Project root directory
        mode (str): Training mode
        filename_prefix (str): Prefix for log filename
        
    Returns:
        Path: Path to created log file
    """
    if project_root is None:
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent.parent
    else:
        project_root = Path(project_root)
    
    results_dir = project_root / "results" / mode
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = results_dir / f"{filename_prefix}_{timestamp}.txt"
    
    return log_filename


def get_log_directory(project_root=None, mode='train'):
    """
    Get the log directory for a specific mode.
    
    Args:
        project_root (str or Path, optional): Project root directory
        mode (str): Training mode
        
    Returns:
        Path: Path to log directory
    """
    if project_root is None:
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent.parent
    else:
        project_root = Path(project_root)
    
    log_dir = project_root / "results" / mode
    log_dir.mkdir(parents=True, exist_ok=True)
    
    return log_dir


# Export public functions
__all__ = [
    'TeeLogger',
    'setup_training_logger',
    'restore_logger',
    'create_simple_logger',
    'get_log_directory',
]