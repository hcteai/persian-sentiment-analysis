import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.model import LABELS, build_pipeline, predict

TEXTS = ["عالی بود خیلی دوست داشتم", "فوق‌العاده و بی‌نظیر", "بد بود متنفرم",
         "افتضاح و خسته‌کننده", "امروز هوا ابری است", "کتاب روی میز است"]
Y = ["positive", "positive", "negative", "negative", "neutral", "neutral"]


def test_predict_returns_label_and_scores():
    model = build_pipeline().fit(TEXTS, Y)
    result = predict(model, "عالی بود")
    assert result["label"] in LABELS
    assert set(result["scores"]) == set(model.classes_)
    assert abs(sum(result["scores"].values()) - 1.0) < 0.01
