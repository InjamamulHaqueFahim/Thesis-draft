"""Score one comment with the saved models and explain the main model's score with SHAP and LIME."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from optimization.classical import positive_proba
from optimization.config import DEMO_MODELS_DIR, LEGACY_MODEL_PATH, LEGACY_VECTORIZER_PATH, MODEL_NAMES
from optimization.preprocess import clean_full_text, clean_natural_text, preprocess_text

_TREE_EXPLAINERS: dict[str, object] = {}
_CLEANERS = {"full": clean_full_text, "natural": clean_natural_text}
# Smaller contributions would be shown as 0.000.
_VISIBLE = 0.0005


def load_screening_bundle(models_dir: Path | None = None):
    models_dir = Path(models_dir) if models_dir is not None else DEMO_MODELS_DIR
    active = models_dir / "active_classical.joblib"
    if active.exists():
        bundle = joblib.load(active)
        bundle.setdefault("protocol", "frozen_split_v1")
        return bundle
    if LEGACY_MODEL_PATH.exists() and LEGACY_VECTORIZER_PATH.exists():
        return {
            "vectorizer": joblib.load(LEGACY_VECTORIZER_PATH),
            "model": joblib.load(LEGACY_MODEL_PATH),
            "model_name": "xgboost",
            "params": None,
            "version": "legacy-xgboost",
            "protocol": "pretrained_artifact_unknown_split",
        }
    raise FileNotFoundError("No screening model found. Run: .venv\\Scripts\\python train_full_text.py deploy")


def predict_screening(bundle, raw_text: str) -> dict:
    processed = preprocess_text(raw_text)
    text_mode = bundle.get("text_mode", "processed")
    model_text = _CLEANERS.get(text_mode, preprocess_text)(raw_text) or processed
    # Full comments keep every word, so three words are enough. The older cleaning removes most short words first.
    long_enough = len(model_text.split()) >= 3 if text_mode == "full" else len(processed.split()) >= 2
    if not long_enough:
        raise ValueError("Enter a longer comment. After cleaning there are not enough words to score.")
    proba = float(positive_proba(bundle["model"], bundle["vectorizer"].transform([model_text]))[0])
    label = int(proba >= 0.5)
    return {
        "processed_text": processed,
        "model_text": model_text,
        "text_mode": text_mode,
        "predicted_label": label,
        "label_name": "ADHD" if label == 1 else "Control",
        "confidence": float(proba if label == 1 else 1.0 - proba),
        "proba_adhd": proba,
        "probabilities": {"Control": float(1.0 - proba), "ADHD": proba},
        "model_version": bundle.get("version", "unknown"),
        "model_name": bundle.get("model_name", "unknown"),
        "protocol": bundle.get("protocol", ""),
    }


def _flatten_shap(values) -> np.ndarray:
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    array = np.asarray(values)
    if array.ndim == 3:
        array = array[:, :, 1]
    return array.reshape(array.shape[0], -1)[0]


def _format_feature_name(name: str) -> str:
    text = str(name)
    if text.startswith("word__"):
        return text[6:]
    if text.startswith("char__"):
        return f"char:{text[6:]}"
    return text


def _top_contributions(names, values, limit: int = 8) -> list[dict]:
    order = np.argsort(np.abs(values))[::-1]
    rows = []
    for index in order:
        weight = float(values[index])
        if abs(weight) < _VISIBLE:
            break
        rows.append({"token": _format_feature_name(names[index]), "weight": weight})
        if len(rows) >= limit:
            break
    return rows


def _explain_xgboost(model, names, row) -> list[dict]:
    """Exact SHAP values from XGBoost itself.

    XGBoost treats absent words as missing. A dense array would turn them into zeros, and the explanation would then
    describe a different prediction from the one shown. Absent words also move the score, so they are summed in one line.
    """
    from xgboost import DMatrix

    values = model.get_booster().predict(DMatrix(row), pred_contribs=True)[0][:-1]
    present = np.zeros(len(values), dtype=bool)
    present[row.indices] = True
    rows = _top_contributions(names[present], values[present])
    absent = float(values[~present].sum())
    if abs(absent) >= 0.05:
        rows.append({"token": "all words that are not in this comment", "weight": absent, "summary": True})
    return rows


def explain_shap(bundle, model_text: str) -> list[dict]:
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    row = vectorizer.transform([model_text])
    names = np.asarray(vectorizer.get_feature_names_out())
    kind = type(model).__name__
    if kind == "LogisticRegression":
        values = model.coef_.ravel() * row.toarray().ravel()
        return _top_contributions(names, values)
    if kind == "XGBClassifier":
        return _explain_xgboost(model, names, row)
    import shap

    key = str(bundle.get("version", id(model)))
    if key not in _TREE_EXPLAINERS:
        _TREE_EXPLAINERS[key] = shap.TreeExplainer(model)
    values = _flatten_shap(_TREE_EXPLAINERS[key].shap_values(row.toarray()))
    return _top_contributions(names, values)


def explain_lime(bundle, raw_text: str) -> list[dict]:
    from lime.lime_text import LimeTextExplainer

    # A fixed seed gives the same comment the same explanation every time.
    explainer = LimeTextExplainer(class_names=["Control", "ADHD"], random_state=42)
    cleaner = _CLEANERS.get(bundle.get("text_mode"), preprocess_text)

    def predict(texts):
        cleaned = [cleaner(text) for text in texts]
        return bundle["model"].predict_proba(bundle["vectorizer"].transform(cleaned))

    explanation = explainer.explain_instance(
        raw_text,
        predict,
        num_features=8,
        num_samples=500,
        labels=(1,),
    )
    weights = explanation.as_list(label=1)
    return [{"token": str(token), "weight": float(weight)} for token, weight in weights if abs(weight) >= _VISIBLE]


def add_bar_widths(items: list[dict], full_bar_at_least: float) -> list[dict]:
    """Scale the bars to the largest weight. Weights below `full_bar_at_least` never fill the bar, so tiny effects look tiny."""
    peak = max([full_bar_at_least, *(abs(item["weight"]) for item in items)])
    for item in items:
        item["width"] = round(100.0 * abs(item["weight"]) / peak, 1)
        item["direction"] = "positive" if item["weight"] >= 0 else "negative"
    return items


@lru_cache(maxsize=1)
def load_all_models(models_dir: str) -> dict:
    """Every model trained on full comments. Loaded once, because the transformers take a while."""
    folder = Path(models_dir)
    models = {}
    for name in ("logistic", "random_forest", "xgboost"):
        if (folder / f"{name}.joblib").exists():
            models[name] = joblib.load(folder / f"{name}.joblib")
    transformers = [name for name in ("distilbert", "bert", "roberta") if (folder / name / "meta.json").exists()]
    if transformers:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        for name in transformers:
            meta = json.loads((folder / name / "meta.json").read_text(encoding="utf-8"))
            model = AutoModelForSequenceClassification.from_pretrained(folder / name).eval()
            models[name] = (AutoTokenizer.from_pretrained(folder / name), model, int(meta["max_length"]))
    return models


def score_all_models(raw_text: str, main: dict, models_dir: Path, results_dir: Path) -> list[dict]:
    """Score a comment with all six models and the ensemble, next to each model's test accuracy.

    `main` is the result of predict_screening. It replaces the saved score of that model, which may have been retrained.
    """
    text = clean_full_text(raw_text)
    scores = {}
    for name, model in load_all_models(str(models_dir)).items():
        if isinstance(model, tuple):
            import torch

            tokenizer, network, max_length = model
            with torch.no_grad():
                logits = network(**tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")).logits
            scores[name] = float(torch.softmax(logits, dim=1)[0, 1])
        else:
            scores[name] = float(model.predict_proba([text])[0, 1])
    if main["model_name"] in scores:
        scores[main["model_name"]] = main["proba_adhd"]

    summary_path = Path(results_dir) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    weights = summary.get("ensemble", {}).get("weights", {})
    if weights and set(weights) <= set(scores):
        scores["ensemble"] = sum(weight * scores[name] for name, weight in weights.items())
    return [
        {
            "name": MODEL_NAMES[name],
            "proba_adhd": proba,
            "predicted_label": int(proba >= 0.5),
            "test_accuracy": summary.get("test", {}).get(name, {}).get("accuracy"),
        }
        for name, proba in scores.items()
    ]
