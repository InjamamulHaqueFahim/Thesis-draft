"""Refit the deployed classical model on the training split plus approved feedback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from optimization.classical import evaluate_split, fit_classical, prepare_for_save
from optimization.config import (
    DATA_PATH,
    HITL_DB_PATH,
    MODELS_DIR,
    RESULTS_DIR,
    SPLIT_PATH,
)
from optimization.data import file_sha256, heldout_hashes, load_labeled_frame, slice_frame
from optimization.hitl_db import (
    approved_training_rows,
    list_versions,
    mark_feedback_used,
    record_version,
)
from optimization.plots import plot_before_after, plot_confusion
from optimization.preprocess import clean_full_text, clean_natural_text


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def retrain_from_approved(
    data_path: Path = DATA_PATH,
    split_path: Path = SPLIT_PATH,
    db_path: Path = HITL_DB_PATH,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Train on the original training rows plus approved labels. Validation and test stay fixed."""
    if not split_path.exists():
        raise RuntimeError("Frozen split not found. Run py -3 run_experiments.py before retraining.")
    split = _read_json(split_path)
    if split.get("data_sha256") != file_sha256(data_path):
        raise RuntimeError("Frozen split does not match the current labeled dataset.")

    active_path = models_dir / "active_classical.joblib"
    if not active_path.exists():
        raise RuntimeError("No deployed classical model. Run py -3 run_experiments.py first.")
    bundle = joblib.load(active_path)
    if not isinstance(bundle.get("params"), dict):
        raise RuntimeError(
            "The active model is the original pickle and its training split is unknown. "
            "Run py -3 run_experiments.py so retraining uses the frozen split."
        )

    frame = load_labeled_frame(data_path)
    text_mode = bundle.get("text_mode", "processed")
    column = {"full": "full_text", "natural": "natural_text"}.get(text_mode, "processed_text")
    train_texts, train_labels = slice_frame(frame, split["train_indices"], column=column)
    val_texts, val_labels = slice_frame(frame, split["val_indices"], column=column)
    test_texts, test_labels = slice_frame(frame, split["test_indices"], column=column)
    blocked = heldout_hashes(data_path, split_path)

    before = evaluate_split(bundle["vectorizer"], bundle["model"], test_texts, test_labels)
    approved = approved_training_rows(db_path, blocked)
    rows = approved["rows"]
    if not rows:
        raise RuntimeError(
            "No approved feedback can be added. Pending or rejected submissions are excluded, "
            "and approved text that matches the validation or test split is excluded."
        )

    pool = {text: int(label) for text, label in zip(train_texts, train_labels)}
    for row in rows:
        if text_mode == "full":
            txt = clean_full_text(row["raw_text"]) or row["processed_text"]
        elif text_mode == "natural":
            txt = clean_natural_text(row.get("raw_text") or row["processed_text"]) or row["processed_text"]
        else:
            txt = row["processed_text"]
        pool[txt] = int(row["label"])
    pooled_texts = list(pool.keys())
    pooled_labels = list(pool.values())

    model_name = bundle["model_name"]
    use_early_stop = bundle.get("early_stopping", model_name == "xgboost")
    vectorizer, estimator = fit_classical(
        pooled_texts,
        pooled_labels,
        model_name,
        bundle["params"],
        early_stop_texts=val_texts if use_early_stop else None,
        early_stop_labels=val_labels if use_early_stop else None,
        early_stopping=use_early_stop,
    )
    after = evaluate_split(vectorizer, estimator, test_texts, test_labels)
    prepare_for_save(estimator)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"hitl-{model_name}-{stamp}"
    version_dir = models_dir / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = version_dir / "approved_feedback.csv"
    pd.DataFrame(rows).to_csv(dataset_path, index=False)

    new_bundle = {
        "vectorizer": vectorizer,
        "model": estimator,
        "model_name": model_name,
        "params": bundle["params"],
        "version": version,
        "protocol": "frozen_split_v1",
        "text_mode": text_mode,
        "early_stopping": use_early_stop,
        "parent_version": bundle.get("version"),
        "n_feedback_samples": len(rows),
        "n_training_rows": len(pooled_texts),
    }
    artifact = version_dir / "model.joblib"
    joblib.dump(new_bundle, artifact)
    joblib.dump(new_bundle, active_path)

    record_version(
        version=version,
        model_name=model_name,
        artifact_path=str(artifact),
        parent_version=bundle.get("version"),
        feedback_dataset=str(dataset_path),
        n_feedback_samples=len(rows),
        metrics_before=json.dumps(before),
        metrics_after=json.dumps(after),
        db_path=db_path,
    )
    mark_feedback_used([row["feedback_id"] for row in rows], version, db_path)

    results_dir.mkdir(parents=True, exist_ok=True)
    plot_before_after(before, after, results_dir / f"{version}_comparison.png", "Held-out test before and after approved feedback")
    plot_confusion(before["confusion_matrix"], results_dir / f"{version}_cm_before.png", f"{version} before")
    plot_confusion(after["confusion_matrix"], results_dir / f"{version}_cm_after.png", f"{version} after")

    history_path = results_dir / "hitl_history.json"
    history = _read_json(history_path) if history_path.exists() else []
    entry = {
        "version": version,
        "parent_version": bundle.get("version"),
        "model_name": model_name,
        "n_feedback_samples": len(rows),
        "n_skipped_blocked": len(approved["skipped_blocked"]),
        "n_training_rows": len(pooled_texts),
        "metrics_before": before,
        "metrics_after": after,
        "created_at": stamp,
    }
    history.append(entry)
    _write_json(history_path, history)
    _write_json(
        models_dir / "registry.json",
        {
            "active_classical": str(active_path),
            "version": version,
            "model_name": model_name,
            "role": "hitl",
            "selection_metric": "approved_feedback_retrain",
        },
    )
    entry["versions"] = list_versions(db_path)
    return entry
