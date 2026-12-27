"""Persian text normalization for sentiment analysis."""
import re

_CHAR_MAP = str.maketrans({
    "ي": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا",
    "ٱ": "ا", "ۀ": "ه", "ؤ": "و", "ئ": "ی",
})
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0640]")
_PUNCT = re.compile(r"[^\w\s\u200c]", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Normalize Persian/Arabic characters, strip punctuation and extra spaces.

    Keeps the zero-width non-joiner (نیم‌فاصله) so compound words stay intact.
    """
    if not isinstance(text, str):
        return ""
    text = text.translate(_CHAR_MAP)
    text = _DIACRITICS.sub("", text)
    text = _PUNCT.sub(" ", text)
    text = text.replace("\u200c", "\u200c")  # keep ZWNJ
    return _SPACES.sub(" ", text).strip()
