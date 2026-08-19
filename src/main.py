"""
AI Iris Predictor WebApp — FastAPI Application
Provides both HTML UI and REST API for Iris species prediction.
"""

import logging
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Paths — resolved relative to this file so the app works from any CWD
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # src/
PROJECT_DIR = BASE_DIR.parent                        # project root
MODEL_PATH = PROJECT_DIR / "models" / "model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("iris-app")

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------
model = None
model_metadata: dict = {}


def _load_model():
    """Load the trained model and its metadata from disk."""
    global model, model_metadata
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            logger.info("Model loaded from %s", MODEL_PATH)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            model = None
    else:
        logger.warning("Model file not found at %s", MODEL_PATH)
        model = None

    if METADATA_PATH.exists():
        import json
        try:
            model_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            logger.info("Model metadata loaded — accuracy=%.4f", model_metadata.get("accuracy", 0))
        except Exception as exc:
            logger.error("Failed to load metadata: %s", exc)
            model_metadata = {}
    else:
        model_metadata = {}


# ---------------------------------------------------------------------------
# Lifespan (replaces deprecated @app.on_event)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    _load_model()
    yield
    logger.info("Application shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Iris Predictor",
    description="Predict Iris flower species from sepal/petal measurements.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
FEATURE_RANGES = {
    "sepal_length": (3.0, 9.0),
    "sepal_width": (1.5, 5.0),
    "petal_length": (0.5, 7.5),
    "petal_width": (0.05, 3.0),
}


class PredictRequest(BaseModel):
    """Input features for prediction with sensible validation."""
    sepal_length: float = Field(..., ge=0.1, le=15.0, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=0.1, le=10.0, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0.1, le=10.0, description="Petal length in cm")
    petal_width: float = Field(..., ge=0.05, le=5.0, description="Petal width in cm")


class PredictResponse(BaseModel):
    species: str
    confidence: float
    probabilities: dict[str, float]
    inputs: dict[str, float]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _predict(features: list[float]) -> dict:
    """Run inference and return structured result."""
    if model is None:
        raise ValueError("Model not loaded. Train first via /train or `python src/train.py`.")

    arr = np.array(features).reshape(1, -1)

    # Get probabilities if the model supports it
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(arr)[0]
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        prob_dict = {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)}
    else:
        pred_idx = int(model.predict(arr)[0])
        confidence = 1.0
        prob_dict = {name: (1.0 if i == pred_idx else 0.0) for i, name in enumerate(CLASS_NAMES)}

    return {
        "species": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "probabilities": prob_dict,
    }


# ===================================================================
# HTML Routes
# ===================================================================

@app.get("/", summary="Home page")
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": None,
            "model_loaded": model is not None,
            "model_metadata": model_metadata,
        },
    )


@app.post("/predict", summary="Predict from form")
def predict_form(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...),
):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    inputs = dict(zip(["sepal_length", "sepal_width", "petal_length", "petal_width"], features))

    try:
        result = _predict(features)
    except ValueError as exc:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": None,
                "error": str(exc),
                "inputs": inputs,
                "model_loaded": model is not None,
                "model_metadata": model_metadata,
            },
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": None,
                "error": f"Prediction error: {exc}",
                "inputs": inputs,
                "model_loaded": model is not None,
                "model_metadata": model_metadata,
            },
        )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": result["species"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "inputs": inputs,
            "model_loaded": model is not None,
            "model_metadata": model_metadata,
        },
    )


@app.get("/train", summary="Trigger model training")
def train_endpoint():
    """Run training script safely (no shell injection)."""
    try:
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "train.py")],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(PROJECT_DIR),
        )
        logger.info("Training stdout: %s", result.stdout)
        if result.returncode != 0:
            logger.error("Training failed: %s", result.stderr)
    except subprocess.TimeoutExpired:
        logger.error("Training timed out")
    except Exception as exc:
        logger.exception("Training error: %s", exc)

    # Reload model after training
    _load_model()
    return RedirectResponse(url="/", status_code=303)


# ===================================================================
# REST API Routes
# ===================================================================

@app.post("/api/predict", response_model=PredictResponse, summary="Predict via JSON API")
def api_predict(data: PredictRequest):
    """Predict Iris species from JSON payload. Returns probabilities."""
    features = [data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]
    inputs = data.model_dump()

    try:
        result = _predict(features)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("API prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    return PredictResponse(
        species=result["species"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        inputs=inputs,
    )


@app.get("/api/health", summary="Health check")
def api_health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/api/model-info", summary="Model information")
def api_model_info():
    if not model_metadata:
        raise HTTPException(status_code=404, detail="No model metadata available.")
    return model_metadata
