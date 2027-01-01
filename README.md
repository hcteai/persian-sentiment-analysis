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

```
Persian text ──► normalize ──► TF-IDF (1–2 grams) ──► Logistic Regression ──► label + scores
                     ▲                                        │
              ی/ک unification,                          saved with joblib,
              punctuation removal,                      served by FastAPI
              ZWNJ (نیم‌فاصله) preserved
```

- **Preprocessing** (`src/persian_sentiment/preprocess.py`): unifies Arabic/Persian
  characters (ي→ی, ك→ک), strips diacritics and punctuation, and preserves the
  zero-width non-joiner so compound words stay intact.
- **Model** (`src/persian_sentiment/model.py`): scikit-learn pipeline of
  TF-IDF + Logistic Regression, saved/loaded with joblib.
- **API** (`app/main.py`): FastAPI service with `/health` and `/predict`.

## Data

`data/sample.csv` contains **120 hand-written, labeled Persian sentences**
(40 positive / 40 negative / 40 neutral). This is a small **educational sample
dataset** so the pipeline runs out of the box — it is not a benchmark.
For real data, the project uses
[DeepSentiPers](https://github.com/JoyeBright/DeepSentiPers) (the SentiPers
corpus: 7,419 Persian sentences with human polarity labels from -2 to +2,
mapped here to negative / neutral / positive). The dataset is not
redistributed in this repo; download and clean it locally with:

```bash
python scripts/prepare_data.py        # writes data/real.csv (gitignored)
python scripts/train.py data/real.csv # train + evaluate on real data
```

## Results

### Real data (DeepSentiPers)

Downloaded with `scripts/prepare_data.py` from the balanced (augmented)
DeepSentiPers split: 7,023 raw rows, 6,342 clean rows after dropping empty
and duplicate texts (3,496 positive / 1,839 neutral / 1,007 negative). The
balanced split roughly doubles the scarce negative examples versus the
original split (536 -> 1,007), which raised accuracy from 0.703 to 0.727 and
macro F1 from 0.61 to 0.68 on held-out data. Trained on 4,756 sentences,
evaluated on a held-out stratified test set of 1,586, with
`class_weight="balanced"` for the remaining imbalance:

| Metric | Value |
| :--- | :--- |
| Accuracy | **0.727** |
| Macro F1 | 0.68 |

```
              precision    recall  f1-score   support
    negative       0.55      0.58      0.57       252
     neutral       0.68      0.64      0.66       460
    positive       0.80      0.81      0.81       874
```

Negative recall improved from 0.34 to 0.58. Note the balanced split is
augmented, so these numbers are not directly comparable to a purely
human-written test set; a Persian transformer is the next step.

### Sample data

On the 120-sentence educational sample (90 train / 30 test), accuracy is
0.667 with macro F1 0.66. That number only shows the pipeline runs.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/train.py                                  # train + evaluate
python scripts/predict.py "این فیلم فوق‌العاده بود"        # predict one sentence
uvicorn app.main:app --reload                            # serve the API
```

```bash
curl -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "از این محصول خیلی راضی هستم"}'
# {"label": "positive", "scores": {"negative": 0.07, "neutral": 0.03, "positive": 0.89}}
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

## Project structure

```
├── app/main.py                      # FastAPI service
├── data/sample.csv                  # 120 labeled sample sentences
├── scripts/
│   ├── prepare_data.py              # download + clean DeepSentiPers
│   ├── train.py                     # train + print real metrics
│   └── predict.py                   # CLI prediction
├── src/persian_sentiment/
│   ├── preprocess.py                # Persian normalization
│   ├── data.py                      # real-data cleaning + label mapping
│   └── model.py                     # pipeline, train/save/load/predict
├── tests/                           # preprocessing, prediction, API tests
├── Dockerfile
└── .github/workflows/ci.yml         # pytest on every push
```

## Roadmap

- [x] Replace the sample data with a larger real Persian sentiment dataset (DeepSentiPers)
- [ ] Compare TF-IDF baseline with a fine-tuned Persian transformer (e.g. ParsBERT)
- [ ] Hyperparameter tuning with cross-validation
- [ ] Model versioning and experiment tracking
- [ ] Simple web UI for live predictions

---

By [Hasti (@hcteai)](https://github.com/hcteai) 💙
