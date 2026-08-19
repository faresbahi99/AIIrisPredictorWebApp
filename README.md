# 🌸 AI Iris Predictor WebApp

A modern, production-ready Machine Learning web application built with **FastAPI**, **Scikit-Learn**, and **Jinja2** to classify Iris flower species in real time based on their measurements.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-F7931E?logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Features

- **🌸 Interactive Web UI**: Modern, responsive interface with confidence score progress bars and species guide cards.
- **⚡ RESTful API**: High-performance JSON API endpoints (`/api/predict`, `/api/health`, `/api/model-info`).
- **📖 Auto-generated API Docs**: Interactive Swagger documentation available at `/docs`.
- **🌲 Random Forest Classifier**: High-accuracy multi-class model with 5-fold cross-validation and feature importance analysis.
- **🐳 Docker Ready**: Containerized deployment with Dockerfile included.

---

## 🗂️ Project Structure

```text
├── deploy/
│   └── Dockerfile              # Container deployment file
├── docs/
│   └── README_quickstart.md    # Quickstart guide
├── models/
│   ├── model.joblib            # Trained Random Forest model
│   ├── model_metadata.json     # Accuracy and training metadata
│   └── evaluation_report.txt   # Classification report & confusion matrix
├── src/
│   ├── static/
│   │   └── style.css           # Modern web styles
│   ├── templates/
│   │   └── index.html          # Jinja2 HTML UI template
│   ├── main.py                 # FastAPI application (Web UI + REST API)
│   └── train.py                # Model training script
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/faresbahi99/AIIrisPredictorWebApp.git
cd AIIrisPredictorWebApp
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Model
```bash
python src/train.py
```

### 5. Run the Application
```bash
uvicorn src.main:app --reload
```

---

## 🌐 Accessing the App

- **Web Interface**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Alternative ReDoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 🧪 Example Test Inputs

| Species | Sepal Length | Sepal Width | Petal Length | Petal Width |
|---|---|---|---|---|
| **Iris Setosa** | `5.1 cm` | `3.5 cm` | `1.4 cm` | `0.2 cm` |
| **Iris Versicolor** | `5.9 cm` | `2.8 cm` | `4.2 cm` | `1.3 cm` |
| **Iris Virginica** | `6.5 cm` | `3.0 cm` | `5.5 cm` | `1.8 cm` |

---

## 📡 REST API Example

### Predict Endpoint (`POST /api/predict`)

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

**Response:**
```json
{
  "species": "Setosa",
  "confidence": 1.0,
  "probabilities": {
    "Setosa": 1.0,
    "Versicolor": 0.0,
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

## 🐳 Docker Deployment

```bash
cd deploy
docker build -t iris-predictor -f Dockerfile ..
docker run -d -p 8000:8000 iris-predictor
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
