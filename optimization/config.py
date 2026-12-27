"""Paths, seeds, and the evaluation protocol used by every new experiment."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed_dataset.csv"
RESULTS_DIR = ROOT / "results" / "optimization"
MODELS_DIR = ROOT / "models" / "optimization"
# Models trained on full comments by train_full_text.py. The demo uses these.
DEMO_MODELS_DIR = ROOT / "models" / "full_text"
DEMO_RESULTS_DIR = ROOT / "results" / "full_text"
HITL_DB_PATH = ROOT / "data" / "hitl_feedback.sqlite"
SPLIT_PATH = RESULTS_DIR / "frozen_split.json"
LEGACY_MODEL_PATH = ROOT / "XGBoost_ADHD.pkl"
LEGACY_VECTORIZER_PATH = ROOT / "TFIDF.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
N_FOLDS = 5

# thesis_t1.py TF-IDF block and XGBClassifier defaults.
BASELINE_XGB_PARAMS = {
    "max_features": 10000,
    "ngram_high": 2,
    "min_df": 3,
    "max_df": 0.90,
    "sublinear_tf": False,
    "learning_rate": 0.05,
    "max_depth": 6,
    "n_estimators": 300,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "min_child_weight": 1,
    "gamma": 0.0,
}

BASELINE_LOGISTIC_PARAMS = {
    "max_features": 10000,
    "ngram_high": 2,
    "min_df": 3,
    "max_df": 0.90,
    "sublinear_tf": False,
    "C": 1.0,
    "l1_ratio": 0.0,
    "class_weight": "none",
}

BASELINE_RF_PARAMS = {
    "max_features": 10000,
    "ngram_high": 2,
    "min_df": 3,
    "max_df": 0.90,
    "sublinear_tf": False,
    "n_estimators": 300,
    "max_depth": 24,
    "min_samples_leaf": 1,
    "max_features_tree": "sqrt",
    "ccp_alpha": 0.0,
}

TRANSFORMER_MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
}

MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "distilbert": "DistilBERT",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "ensemble": "Ensemble",
}

PROTOCOL = {
    "test_fraction": TEST_SIZE,
    "validation_fraction": VAL_SIZE,
    "cv_folds": N_FOLDS,
    "cv_type": "stratified",
    "positive_class": "ADHD (1)",
    "rules": [
        "The test split is scored once. It is excluded from vectorizer fitting, hyperparameter search, early stopping, and feedback training.",
        "The validation split is used only for early stopping and for selecting transformer trials. It is excluded from feedback training.",
        "Stratified 5-fold cross-validation runs on the training split. The vectorizer is fit on each training fold only.",
        "Classical Optuna maximizes mean fold F1 on that same training split.",
        "A user disagreement is stored as a suggestion. It becomes a training label only after a researcher approves an explicit label.",
        "The deployed classical model is chosen by cross-validation F1, not by the test score.",
    ],
}


def admin_password() -> str:
    return os.environ.get("ADHD_ADMIN_PASSWORD", "researcher")


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "versions").mkdir(parents=True, exist_ok=True)
    HITL_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
