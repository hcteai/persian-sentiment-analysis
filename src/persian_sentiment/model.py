"""Train, save, load and predict with a TF-IDF + Logistic Regression model."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import normalize

LABELS = ["negative", "neutral", "positive"]
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "sentiment_model.joblib"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, alpha=0.1, class_weight="balanced")),
    ])


def train(data_path: str | Path, model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Train on a CSV with `text,label` columns; return real evaluation metrics."""
    df = pd.read_csv(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )
    model = build_pipeline()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {
        "dataset_size": int(len(df)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "report": classification_report(y_test, pred, zero_division=0),
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return metrics


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    return joblib.load(model_path)


def predict(model: Pipeline, text: str) -> dict:
    label = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    scores = {cls: round(float(p), 4) for cls, p in zip(model.classes_, proba)}
    return {"label": str(label), "scores": scores}
