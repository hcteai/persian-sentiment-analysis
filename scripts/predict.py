"""Predict sentiment for a sentence: python scripts/predict.py "متن" """
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.model import load_model, predict

if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "این فیلم فوق‌العاده بود"
    print(predict(load_model(), text))
