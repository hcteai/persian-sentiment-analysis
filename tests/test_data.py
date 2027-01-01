import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.data import clean_real_data, polarity_to_label


def test_polarity_mapping():
    assert polarity_to_label(-2) == "negative"
    assert polarity_to_label(-1) == "negative"
    assert polarity_to_label(0) == "neutral"
    assert polarity_to_label(1) == "positive"
    assert polarity_to_label(2) == "positive"


def test_clean_drops_empty_and_duplicates():
    raw = pd.DataFrame({
        "sentence": ["عالی بود", "عالی بود", "", "بد بود", "معمولی است"],
        "polarity": [2, 2, 1, -2, 0],
    })
    clean = clean_real_data(raw)
    assert list(clean["label"]) == ["positive", "negative", "neutral"]
    assert len(clean) == 3


def test_headerless_frame_is_inferred():
    # DeepSentiPers CSVs have no header: text column + numeric polarity.
    raw = pd.DataFrame([["این محصول فوق‌العاده است", 2],
                        ["اصلاً راضی نیستم", -1],
                        ["یک محصول معمولی", 0]])
    clean = clean_real_data(raw)
    assert list(clean["label"]) == ["positive", "negative", "neutral"]
