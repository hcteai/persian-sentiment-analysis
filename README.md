# Persian Sentiment Analysis 💙

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

An end-to-end machine learning project that classifies Persian text into
**positive**, **negative**, or **neutral** sentiment — from Persian text
normalization and model training to a served FastAPI endpoint, tests, Docker,
and CI.

## Architecture

- **Preprocessing** (`src/persian_sentiment/preprocess.py`): unifies Arabic/Persian characters (ي→ی, ك→ک), strips diacritics and punctuation, and preserves the zero-width non-joiner (نیم‌فاصله) so compound words stay intact.
- **Model** (`src/persian_sentiment/model.py`): scikit-learn pipeline of TF-IDF (1–2 grams) + Logistic Regression, saved/loaded with joblib.
- **API** (`app/main.py`): FastAPI service with `/health` and `/predict`.

## Data

`data/sample.csv` contains **120 hand-written, labeled Persian sentences**
(40 positive / 40 negative / 40 neutral). This is a small **educational sample
dataset** so the pipeline runs out of the box — it is not a benchmark.
Replace it with a real labeled CSV with the same `text,label` columns and
retrain; no code changes needed.

## Results (on the sample data)

Trained on 90 sentences, evaluated on a held-out stratified test set of 30:

| Metric | Value |
| :--- | :--- |
| Accuracy | **0.667** |
| Macro F1 | 0.66 |

These numbers reflect the tiny sample dataset, not production performance.
A larger real dataset is the first item on the roadmap.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py
python scripts/predict.py "این فیلم فوق‌العاده بود"
uvicorn app.main:app --reload
```

## Docker

```bash
docker build -t persian-sentiment .
docker run -p 8000:8000 persian-sentiment
```

## Tests

```bash
pytest -q
```

## Roadmap

- [ ] Replace the sample data with a larger real Persian sentiment dataset
- [ ] Compare TF-IDF baseline with a fine-tuned Persian transformer (e.g. ParsBERT)
- [ ] Hyperparameter tuning with cross-validation
- [ ] Model versioning and experiment tracking
- [ ] Simple web UI for live predictions

---
By [Hasti (@hcteai)](https://github.com/hcteai) 💙
