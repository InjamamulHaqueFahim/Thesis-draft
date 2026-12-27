"""Fine-tune the existing Hugging Face sequence classifiers with early stopping."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from optimization.config import RANDOM_STATE, TRANSFORMER_MODELS
from optimization.metrics import binary_metrics, summarize_folds

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DROPOUT_FIELDS = (
    "hidden_dropout_prob",
    "attention_probs_dropout_prob",
    "dropout",
    "attention_dropout",
    "seq_classif_dropout",
    "classifier_dropout",
)


def suggest_transformer_params(trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1.2e-5, 4.5e-5, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16]),
        "epochs": trial.suggest_int("epochs", 3, 5),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.08),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.04, 0.12),
        "max_length": trial.suggest_categorical("max_length", [160, 192, 224]),
        "dropout": trial.suggest_categorical("dropout", [0.1, 0.2]),
        "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.05]),
        "lr_scheduler_type": trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine"]),
    }


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _set_dropout(model, dropout: float) -> None:
    for field in DROPOUT_FIELDS:
        if hasattr(model.config, field):
            setattr(model.config, field, float(dropout))
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = float(dropout)


def _metrics_from_logits(logits, labels) -> dict:
    if isinstance(logits, tuple):
        logits = logits[0]
    proba = _softmax(np.asarray(logits))[:, 1]
    return binary_metrics(labels, proba)


def predict_proba_texts(model_dir: Path, texts, max_length: int, batch_size: int = 32) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    texts = list(texts)
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [str(text) for text in texts[start : start + batch_size]]
            encoded = tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    proba = np.concatenate(probabilities) if probabilities else np.array([])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return proba


def score_texts(model_dir: Path, texts, labels, max_length: int, batch_size: int = 32) -> dict:
    proba = predict_proba_texts(model_dir, texts, max_length=max_length, batch_size=batch_size)
    return binary_metrics(labels, proba)


def train_transformer(
    train_texts,
    train_labels,
    eval_texts,
    eval_labels,
    model_key: str,
    params: dict,
    output_dir: Path,
    seed: int = RANDOM_STATE,
    metric: str = "accuracy",
) -> dict:
    """Fine-tune one transformer. The eval split is used for early stopping and is not the test split."""
    from datasets import Dataset

    set_seeds(seed)
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = TRANSFORMER_MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "Control", 1: "ADHD"},
        label2id={"Control": 0, "ADHD": 1},
    )
    _set_dropout(model, float(params.get("dropout", 0.1)))
    max_length = int(params["max_length"])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_dict(
        {"text": [str(text) for text in train_texts], "labels": [int(y) for y in train_labels]}
    ).map(tokenize, batched=True)
    eval_ds = Dataset.from_dict(
        {"text": [str(text) for text in eval_texts], "labels": [int(y) for y in eval_labels]}
    ).map(tokenize, batched=True)

    def compute_metrics(eval_pred):
        scores = _metrics_from_logits(eval_pred.predictions, eval_pred.label_ids)
        return {name: scores[name] for name in ("accuracy", "precision", "recall", "f1", "roc_auc")}

    use_cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=float(params["learning_rate"]),
        per_device_train_batch_size=int(params["batch_size"]),
        per_device_eval_batch_size=32,
        num_train_epochs=int(params["epochs"]),
        weight_decay=float(params["weight_decay"]),
        warmup_ratio=float(params["warmup_ratio"]),
        lr_scheduler_type=params.get("lr_scheduler_type", "linear"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        greater_is_better=True,
        label_smoothing_factor=float(params.get("label_smoothing", 0.0)),
        save_total_limit=1,
        seed=seed,
        fp16=use_cuda,
        dataloader_num_workers=0,
        report_to="none",
        logging_strategy="epoch",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    prediction = trainer.predict(eval_ds)
    metrics = _metrics_from_logits(prediction.predictions, prediction.label_ids)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    for checkpoint in output_dir.glob("checkpoint-*"):
        shutil.rmtree(checkpoint, ignore_errors=True)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def cross_validate_transformer(
    texts,
    labels,
    model_key: str,
    params: dict,
    work_dir: Path,
    n_folds: int = 5,
    seed: int = RANDOM_STATE,
    metric: str = "accuracy",
) -> dict:
    """5-fold evaluation. Early stopping uses an inner slice, never the fold's held-out rows."""
    texts = np.asarray(texts)
    labels = np.asarray(labels).astype(int)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for fold, (train_idx, eval_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        inner_train, inner_stop = train_test_split(
            train_idx,
            test_size=0.15,
            stratify=labels[train_idx],
            random_state=seed + fold,
        )
        fold_dir = Path(work_dir) / f"fold_{fold}"
        train_transformer(
            texts[inner_train],
            labels[inner_train],
            texts[inner_stop],
            labels[inner_stop],
            model_key,
            params,
            fold_dir,
            seed=seed + fold,
            metric=metric,
        )
        metrics = score_texts(
            fold_dir,
            texts[eval_idx],
            labels[eval_idx],
            max_length=int(params["max_length"]),
        )
        shutil.rmtree(fold_dir, ignore_errors=True)
        metrics["fold"] = fold
        folds.append(metrics)
        print(
            f"  {model_key} fold {fold}/{n_folds} acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}",
            flush=True,
        )
    summary = summarize_folds(folds)
    summary["model_name"] = model_key
    summary["params"] = params
    return summary


def optimize_transformer(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    model_key: str,
    n_trials: int,
    work_dir: Path,
    storage_path: Path,
    seed: int = RANDOM_STATE,
) -> dict:
    """Optuna on the training split, scored and early-stopped on the validation split."""
    import optuna
    import pandas as pd

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage_path = Path(storage_path)
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    if storage_path.exists():
        storage_path.unlink()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    def objective(trial) -> float:
        params = suggest_transformer_params(trial)
        metrics = train_transformer(
            train_texts,
            train_labels,
            val_texts,
            val_labels,
            model_key,
            params,
            work_dir / f"trial_{trial.number}",
            seed=seed,
        )
        shutil.rmtree(work_dir / f"trial_{trial.number}", ignore_errors=True)
        trial.set_user_attr("metrics", {name: metrics[name] for name in ("accuracy", "precision", "recall", "f1", "roc_auc")})
        print(
            f"  {model_key} trial {trial.number} val_f1={metrics['f1']:.4f} val_auc={metrics['roc_auc']:.4f}",
            flush=True,
        )
        return float(metrics["f1"])

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{model_key}_val_f1",
        storage="sqlite:///" + storage_path.resolve().as_posix(),
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, catch=(Exception,), show_progress_bar=False)
    completed = [trial for trial in study.trials if trial.value is not None]
    if not completed:
        raise RuntimeError(f"All transformer trials failed for {model_key}")
    best = study.best_trial
    history = pd.DataFrame(
        [
            {"model": model_key, "trial": trial.number, "state": trial.state.name, "value_f1": trial.value, **trial.params}
            for trial in study.trials
        ]
    )
    return {
        "model_name": model_key,
        "best_value": float(best.value),
        "best_params": dict(best.params),
        "best_validation_metrics": best.user_attrs.get("metrics", {}),
        "n_trials": n_trials,
        "n_completed": len(completed),
        "history": history,
    }
