"""Train the model and print real evaluation metrics.

Usage: python scripts/train.py [data.csv]   (default: data/sample.csv;
use data/real.csv after running scripts/prepare_data.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.model import train

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data" / "sample.csv"
    metrics = train(data_path)
    print(f"Dataset: {metrics['dataset_size']} rows "
          f"(train={metrics['train_size']}, test={metrics['test_size']})")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(metrics["report"])
