"""
CHANAKYA Model Training Entrypoint
"""

import sys
from pathlib import Path

# Add project root to python path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.forecasting.train import run_training

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train CHANAKYA-DCF ML Model")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--data-path", type=str, default=None, help="Path to dataset JSON")
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint path")
    args = parser.parse_args()

    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_path=args.data_path,
        output_model_path=args.output,
    )
