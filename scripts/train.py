"""Train the model on data/sample.csv and print real evaluation metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.model import train

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    metrics = train(root / "data" / "sample.csv")
    print(f"Dataset: {metrics['dataset_size']} rows "
          f"(train={metrics['train_size']}, test={metrics['test_size']})")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(metrics["report"])
