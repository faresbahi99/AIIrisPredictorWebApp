"""
AI Iris Predictor — Model Training Script
Trains a Random Forest on the Iris dataset with cross-validation,
saves the model, metadata, and evaluation reports.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent   # project root
MODELS_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPORT_PATH = MODELS_DIR / "evaluation_report.txt"

CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("iris-train")


def main():
    logger.info("=" * 60)
    logger.info("Starting Iris model training")
    logger.info("=" * 60)

    # ---- Load data --------------------------------------------------------
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = list(iris.feature_names)
    logger.info("Dataset loaded — %d samples, %d features", X.shape[0], X.shape[1])

    # ---- Train / test split -----------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    logger.info("Split — train=%d, test=%d", len(X_train), len(X_test))

    # ---- Cross-validation -------------------------------------------------
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")
    logger.info(
        "5-Fold CV accuracy: %.4f ± %.4f  (min=%.4f, max=%.4f)",
        cv_scores.mean(), cv_scores.std(), cv_scores.min(), cv_scores.max(),
    )

    # ---- Final training ---------------------------------------------------
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    logger.info("Test accuracy: %.4f", test_accuracy)

    # ---- Feature importances ----------------------------------------------
    importances = clf.feature_importances_
    feat_imp = sorted(
        zip(feature_names, importances.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )
    logger.info("Feature importances:")
    for fname, imp in feat_imp:
        logger.info("  %-20s %.4f", fname, imp)

    # ---- Classification report & confusion matrix -------------------------
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES)
    cm = confusion_matrix(y_test, y_pred)
    logger.info("\nClassification Report:\n%s", report)
    logger.info("Confusion Matrix:\n%s", cm)

    # ---- Save model -------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    # ---- Save evaluation report -------------------------------------------
    report_text = (
        f"Iris Model Evaluation Report\n"
        f"{'=' * 40}\n"
        f"Date: {datetime.now(timezone.utc).isoformat()}\n\n"
        f"Cross-Validation (5-Fold):\n"
        f"  Mean accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n"
        f"  Fold scores: {', '.join(f'{s:.4f}' for s in cv_scores)}\n\n"
        f"Test Set Evaluation:\n"
        f"  Accuracy: {test_accuracy:.4f}\n\n"
        f"Classification Report:\n{report}\n"
        f"Confusion Matrix:\n{cm}\n\n"
        f"Feature Importances:\n"
    )
    for fname, imp in feat_imp:
        report_text += f"  {fname:<25s} {imp:.4f}\n"

    REPORT_PATH.write_text(report_text, encoding="utf-8")
    logger.info("Evaluation report saved to %s", REPORT_PATH)

    # ---- Save metadata (consumed by the web app) --------------------------
    metadata = {
        "version": "2.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "RandomForestClassifier",
        "n_estimators": 200,
        "test_accuracy": round(test_accuracy, 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        "feature_names": feature_names,
        "feature_importances": {fname: round(imp, 4) for fname, imp in feat_imp},
        "class_names": CLASS_NAMES,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Model metadata saved to %s", METADATA_PATH)
    logger.info("Training complete ✓")


if __name__ == "__main__":
    main()
