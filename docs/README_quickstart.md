# AI Iris Predictor — Quick Start Guide

## Prerequisites

- Python 3.10+
- pip

---

## 1. Create virtual environment & install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Train the model

Trains a Random Forest classifier with cross-validation and saves the model, metadata, and evaluation report to `models/`.

```bash
python src/train.py
```

**Output files:**
| File | Description |
|------|-------------|
| `models/model.joblib` | Trained model |
| `models/model_metadata.json` | Accuracy, feature importances, training date |
| `models/evaluation_report.txt` | Full classification report & confusion matrix |

## 3. Run the app

```bash
uvicorn src.main:app --reload
```

## 4. Open in browser

- **Web UI**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **API Docs (Swagger)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/predict` | Predict species from JSON input |
| `GET`  | `/api/health` | Health check |
| `GET`  | `/api/model-info` | Model metadata & accuracy |

### Example API call

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

**Response:**
```json
{
  "species": "Setosa",
  "confidence": 0.9867,
  "probabilities": {
    "Setosa": 0.9867,
    "Versicolor": 0.0133,
    "Virginica": 0.0
  },
  "inputs": {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }
}
```

---

## Docker

```bash
cd deploy
docker build -t iris-predictor -f Dockerfile ..
docker run -p 8000:8000 iris-predictor
```
