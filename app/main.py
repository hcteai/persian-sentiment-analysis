"""FastAPI service for Persian sentiment analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI
from pydantic import BaseModel

from persian_sentiment.model import load_model, predict

app = FastAPI(title="Persian Sentiment Analysis", version="0.1.0")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


class PredictRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_sentiment(req: PredictRequest):
    return predict(get_model(), req.text)
