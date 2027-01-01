"""Prepare real labeled data (DeepSentiPers / SentiPers) for training.

The source corpus labels each Persian sentence with a polarity score from
-2 (very negative) to +2 (very positive). This project predicts three
classes, so scores are mapped: negative scores -> "negative", 0 ->
"neutral", positive scores -> "positive". The dataset itself is not
redistributed in this repo; `scripts/prepare_data.py` downloads it and
writes the cleaned `data/real.csv` locally (gitignored).
"""
import pandas as pd

# Pinned to a specific commit so the download is reproducible.
# The balanced (augmented) split is used: it roughly doubles the scarce
# negative examples (536 -> 1,007 after cleaning) versus original.csv.
DEEPSENTIPERS_ORIGINAL_URL = (
    "https://raw.githubusercontent.com/JoyeBright/DeepSentiPers/"
    "b0bbc5fa470fabf500dc0af6dddb454247749f7c/Dataset/balanced.csv"
)

_TEXT_HINTS = ("text", "sentence", "comment", "review", "content")
_LABEL_HINTS = ("label", "polarity", "score", "sentiment", "class", "rate")


def polarity_to_label(score: float) -> str:
    """Map a -2..+2 polarity score to one of the project's three labels."""
    if score < 0:
        return "negative"
    if score > 0:
        return "positive"
    return "neutral"


def _pick_column(df: pd.DataFrame, hints: tuple[str, ...], kind: str):
    """Pick a column by name hint, else infer it from the data itself.

    DeepSentiPers CSVs have no header row, so inference matters: the
    label column is the (mostly) numeric one, the text column is the
    one holding the longest strings.
    """
    for col in df.columns:
        if any(hint in str(col).strip().lower() for hint in hints):
            return col
    if kind == "label":
        for col in df.columns:
            if pd.to_numeric(df[col], errors="coerce").notna().mean() > 0.9:
                return col
    else:
        lengths = {
            col: df[col].astype(str).str.len().mean() for col in df.columns
        }
        return max(lengths, key=lengths.get)
    raise ValueError(f"Could not find a {kind} column in {list(df.columns)}.")


def clean_real_data(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a raw DeepSentiPers frame into clean `text,label` rows.

    Drops empty texts and exact duplicates, and maps numeric polarity
    scores to the three project labels. Already-textual labels
    (positive/negative/neutral) pass through unchanged.
    """
    text_col = _pick_column(df, _TEXT_HINTS, "text")
    label_col = _pick_column(df, _LABEL_HINTS, "label")

    out = pd.DataFrame({"text": df[text_col].astype(str).str.strip()})
    numeric = pd.to_numeric(df[label_col], errors="coerce")
    if numeric.notna().mean() > 0.9:
        out["label"] = numeric.map(
            lambda s: polarity_to_label(s) if pd.notna(s) else None
        )
    else:
        out["label"] = df[label_col].astype(str).str.strip().str.lower()

    out = out[out["text"].str.len() > 0]
    out = out[out["label"].isin(["negative", "neutral", "positive"])]
    out = out.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return out
