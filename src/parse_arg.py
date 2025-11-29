# parse_arg.py

import argparse

def parse_args():
    """Parse command line arguments for GAT training and analysis."""
    parser = argparse.ArgumentParser(description="Run GAT.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--channel_size", type=int, default=16, help="Number of channels")
    parser.add_argument("--dim", type=int, default=16, help="Embedding size")
    parser.add_argument("--l2", type=float, default=0, help="L2 regularization for embeddings")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--alpha", type=float, default=0.01, help="Weight for ranking loss")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--no_analysis", action="store_true", 
                        help="Skip analysis and disable logging")
    parser.add_argument("--analysis_level", type=str, choices=["none", "basic", "medium", "full"],
                        help="Level of analysis to perform")
    
    return parser.parse_args()


def parse_basic_args():
    """Parse basic command line arguments for GAT training."""
    parser = argparse.ArgumentParser(description="Run GAT.")
    parser.add_argument("--data", type=str, default="model_data.pickle", help="Path to input data")
    parser.add_argument("--model", type=str, default="CAT", 
                        help="Model type to train, choose from [CG, CAT, CPool]")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--dual_attention", type=bool, default=False, 
                        help="Apply separate attention for classification and regression")
    parser.add_argument("--dim", type=int, default=16, help="Embedding size")
    parser.add_argument("--l2", type=float, default=0, help="L2 regularization for embeddings")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--alpha", type=float, default=1, help="Weight for MAE loss")
    parser.add_argument("--beta", type=float, default=1, help="Weight for classification loss")
    parser.add_argument("--gamma", type=float, default=1, help="Weight for ranking loss")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--use_gru", type=bool, default=False, help="Whether to use GRU")
    parser.add_argument("--week_num", type=int, default=3, help="Number of weeks for input sequence")
    parser.add_argument("--weight", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "finetune"],
                        help="Training mode: train or finetune (default: train)")
    parser.add_argument("--no_analysis", action="store_true", 
                        help="Skip analysis and disable logging")
    parser.add_argument("--analysis_level", type=str, choices=["none", "basic", "medium", "full"],
                        help="Level of analysis to perform")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(args.epochs)
