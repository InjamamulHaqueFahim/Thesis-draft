"""Optuna searches for the existing classical models."""

from __future__ import annotations

from pathlib import Path

import optuna
import pandas as pd

from optimization.classical import cross_validate

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    params = {
        "max_features": trial.suggest_categorical("max_features", [8000, 14000, 20000]),
        "ngram_high": trial.suggest_categorical("ngram_high", [1, 2, 3] if model_name == "logistic" else [1, 2]),
        "min_df": trial.suggest_categorical("min_df", [2, 3, 5]),
        "max_df": 0.92,
        "sublinear_tf": trial.suggest_categorical("sublinear_tf", [False, True]),
    }
    if model_name == "logistic":
        use_char = trial.suggest_categorical("use_char", [False, True])
        params.update(
            use_char=use_char,
            char_max_features=trial.suggest_categorical("char_max_features", [10000, 15000]) if use_char else 10000,
            C=trial.suggest_float("C", 0.05, 25.0, log=True),
            l1_ratio=trial.suggest_float("l1_ratio", 0.0, 0.4),
            class_weight=trial.suggest_categorical("class_weight", ["none", "balanced"]),
        )
    elif model_name == "random_forest":
        params.update(
            use_char=False,
            n_estimators=trial.suggest_int("n_estimators", 200, 400, step=50),
            max_depth=trial.suggest_int("max_depth", 10, 32),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            max_features_tree=trial.suggest_categorical("max_features_tree", ["sqrt", "log2"]),
            ccp_alpha=trial.suggest_float("ccp_alpha", 0.0, 0.004),
        )
    elif model_name == "xgboost":
        params.update(
            use_char=False,
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            n_estimators=trial.suggest_int("n_estimators", 250, 550, step=50),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-6, 1.0, log=True),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 8),
            gamma=trial.suggest_float("gamma", 0.0, 3.0),
        )
    else:
        raise ValueError(model_name)
    return params


def optimize_model(
    texts,
    labels,
    model_name: str,
    n_trials: int,
    n_folds: int,
    storage_path: Path,
    seed: int = 42,
    metric: str = "accuracy",
) -> dict:
    """Search hyperparameters. Maximizes mean stratified-fold `metric` (accuracy or f1)."""
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    if storage_path.exists():
        storage_path.unlink()

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        summary = cross_validate(
            texts,
            labels,
            model_name,
            params,
            n_folds=n_folds,
            seed=seed,
            early_stopping=(model_name == "xgboost"),
        )
        trial.set_user_attr(
            "metrics",
            {name: summary[name] for name in ("accuracy", "precision", "recall", "f1", "roc_auc")},
        )
        trial.set_user_attr("folds", summary["folds"])
        return float(summary[metric]["mean"])

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{model_name}_{metric}",
        storage="sqlite:///" + storage_path.resolve().as_posix(),
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, catch=(Exception,), show_progress_bar=False)
    completed = [trial for trial in study.trials if trial.value is not None]
    if not completed:
        raise RuntimeError(f"All Optuna trials failed for {model_name}")

    rows = []
    for trial in study.trials:
        metrics = trial.user_attrs.get("metrics", {})
        row = {
            "model": model_name,
            "trial": trial.number,
            "state": trial.state.name,
            "value": trial.value,
            "value_f1": metrics.get("f1", {}).get("mean"),
            "value_accuracy": metrics.get("accuracy", {}).get("mean"),
        }
        row.update(trial.params)
        rows.append(row)
    best = study.best_trial
    best_params = dict(best.params)
    best_params.setdefault("max_df", 0.90)
    if best_params.get("use_char"):
        best_params.setdefault("char_max_features", 12000 if model_name == "xgboost" else 15000)
    return {
        "model_name": model_name,
        "metric": metric,
        "best_value": float(best.value),
        "best_params": best_params,
        "best_metrics": best.user_attrs.get("metrics", {}),
        "folds": best.user_attrs.get("folds", []),
        "best_folds": best.user_attrs.get("folds", []),
        "n_trials": n_trials,
        "n_completed": len(completed),
        "history": pd.DataFrame(rows),
    }
