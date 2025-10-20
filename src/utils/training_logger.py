"""
Training Logger Module - Console and file output logging
"""

import os
import sys
from datetime import datetime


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
        project_root (str, optional): Project root directory
        mode (str): Training mode - 'train' or 'finetune' (default: 'train')
        
    Returns:
        tuple: (log_file, original_stdout)
    """
    if project_root is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(script_dir))
    
    # Create results directory based on mode
    results_dir = os.path.join(project_root, "results", mode)
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(results_dir, f"training_log_{timestamp}.txt")
    
    log_file = open(log_filename, "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = TeeLogger(original_stdout, log_file)
    
    print(f"Training log: {log_filename}")
    print(f"Mode: {mode.upper()}")
    
    return log_file, original_stdout


def restore_logger(log_file, original_stdout):
    """Restore stdout and close log file."""
    sys.stdout = original_stdout
    log_file.close()
    print("Training log saved.")