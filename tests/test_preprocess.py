import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_sentiment.preprocess import normalize


def test_arabic_chars_normalized():
    assert normalize("يك كتاب") == "یک کتاب"


def test_punctuation_removed():
    assert normalize("سلام! چطوری؟") == "سلام چطوری"


def test_zwnj_kept():
    assert "\u200c" in normalize("می‌خواهم بروم")


def test_empty_and_non_string():
    assert normalize("") == ""
    assert normalize(None) == ""
