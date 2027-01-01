"""Download DeepSentiPers (SentiPers) and write clean data/real.csv.

Usage: python scripts/prepare_data.py
The raw dataset is not committed to this repo; only this script is.
Source: https://github.com/JoyeBright/DeepSentiPers (7,419 Persian
sentences with human polarity labels from -2 to +2).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.data import DEEPSENTIPERS_ORIGINAL_URL, clean_real_data

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw = pd.read_csv(DEEPSENTIPERS_ORIGINAL_URL, header=None, encoding="utf-8")
    clean = clean_real_data(raw)
    out_path = root / "data" / "real.csv"
    clean.to_csv(out_path, index=False)
    print(f"Raw rows: {len(raw)} -> clean rows: {len(clean)}")
    print(clean["label"].value_counts().to_string())
    print(f"Wrote {out_path} (gitignored; dataset is not redistributed)")
