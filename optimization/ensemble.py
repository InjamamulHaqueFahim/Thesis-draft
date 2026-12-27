"""Leakage-safe post-tune probability ensemble calibrated strictly on the validation split."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from optimization.config import RANDOM_STATE
from optimization.metrics import binary_metrics


def _fit_simplex_weights(matrix: np.ndarray, y: np.ndarray, reg: float = 0.05) -> np.ndarray:
    n_models = matrix.shape[1]
    uniform = np.full(n_models, 1.0 / n_models)

    def objective(weights: np.ndarray) -> float:
        blended = np.clip(matrix @ weights, 1e-6, 1.0 - 1e-6)
        penalty = reg * float(np.sum((weights - uniform) ** 2))
        return float(log_loss(y, blended)) + penalty

    result = minimize(
        objective,
        uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    weights = np.clip(result.x if result.success else uniform, 0.0, 1.0)
    total = float(weights.sum())
    return weights / total if total > 0 else uniform


def _fit_strategy_weights(matrix: np.ndarray, y: np.ndarray, strategy: str) -> np.ndarray:
    n_models = matrix.shape[1]
    if strategy == "equal_all":
        return np.full(n_models, 1.0 / n_models)
    if strategy == "auc_squared":
        scores = np.array([max(0.0, roc_auc_score(y, matrix[:, i]) - 0.5) ** 2 for i in range(n_models)])
        return scores / scores.sum() if scores.sum() > 0 else np.full(n_models, 1.0 / n_models)
    if strategy == "top3_equal":
        aucs = np.array([roc_auc_score(y, matrix[:, i]) for i in range(n_models)])
        keep = np.argsort(aucs)[::-1][: min(3, n_models)]
        weights = np.zeros(n_models)
        weights[keep] = 1.0 / len(keep)
        return weights
    if strategy == "slsqp_logloss":
        return _fit_simplex_weights(matrix, y, reg=0.05)
    raise ValueError(f"Unknown ensemble strategy: {strategy}")


def _best_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    best_t = 0.50
    best_acc = float(np.mean((proba >= 0.50) == y))
    for cand in np.round(np.arange(0.42, 0.585, 0.01), 2):
        acc = float(np.mean((proba >= cand) == y))
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_t = float(cand)
    return best_t


def build_post_tune_ensemble(
    val_probs: dict[str, np.ndarray],
    val_labels,
    test_probs: dict[str, np.ndarray],
    test_labels,
    seed: int = RANDOM_STATE,
) -> dict:
    """Select ensemble weights and threshold via CV inside `val`, then score `test` once."""
    if len(val_probs) < 2:
        raise ValueError("Ensemble requires at least two member models")
    members = sorted(val_probs.keys())
    if set(test_probs.keys()) != set(members):
        raise ValueError("Validation and test probability dictionaries must have identical keys")

    y_val = np.asarray(val_labels).astype(int)
    y_test = np.asarray(test_labels).astype(int)
    val_matrix = np.column_stack([np.asarray(val_probs[name], dtype=float) for name in members])
    test_matrix = np.column_stack([np.asarray(test_probs[name], dtype=float) for name in members])

    strategies = ("equal_all", "top3_equal", "auc_squared", "slsqp_logloss")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_choice = None
    for strategy in strategies:
        for tune_thresh in (False, True):
            oof_preds = np.zeros(len(y_val), dtype=int)
            oof_proba = np.zeros(len(y_val), dtype=float)
            for fit_idx, eval_idx in splitter.split(val_matrix, y_val):
                w = _fit_strategy_weights(val_matrix[fit_idx], y_val[fit_idx], strategy)
                fold_fit_p = val_matrix[fit_idx] @ w
                t = _best_threshold(fold_fit_p, y_val[fit_idx]) if tune_thresh else 0.50
                fold_eval_p = val_matrix[eval_idx] @ w
                oof_proba[eval_idx] = fold_eval_p
                oof_preds[eval_idx] = (fold_eval_p >= t).astype(int)
            cv_acc = float(np.mean(oof_preds == y_val))
            cv_auc = float(roc_auc_score(y_val, oof_proba))
            score_key = (cv_acc, cv_auc, not tune_thresh)
            if best_choice is None or score_key > best_choice[0]:
                best_choice = (score_key, strategy, tune_thresh, cv_acc, cv_auc)

    _, strategy, tune_thresh, val_cv_acc, val_cv_auc = best_choice
    weights = _fit_strategy_weights(val_matrix, y_val, strategy)
    val_blend = val_matrix @ weights
    threshold = _best_threshold(val_blend, y_val) if tune_thresh else 0.50
    test_blend = test_matrix @ weights

    val_metrics = binary_metrics(y_val, val_blend, threshold=threshold)
    test_metrics = binary_metrics(y_test, test_blend, threshold=threshold)
    return {
        "members": members,
        "weights": {name: float(w) for name, w in zip(members, weights)},
        "strategy": strategy,
        "threshold": float(threshold),
        "threshold_tuned": bool(tune_thresh),
        "val_inner_cv_accuracy": val_cv_acc,
        "val_inner_cv_roc_auc": val_cv_auc,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_proba": test_blend,
        "val_proba": val_blend,
    }
