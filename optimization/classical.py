"""TF-IDF models with vectorizers fit only on the rows passed as training text."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion
from xgboost import XGBClassifier
from xgboost.callback import EarlyStopping

from optimization.config import RANDOM_STATE
from optimization.metrics import binary_metrics, summarize_folds


def phrase_counter(ngram_high: int, min_df: int) -> CountVectorizer:
    """Records only whether a word or phrase occurs. Used by the full-comment models.

    The default pattern drops one-letter words, which makes "I have ADHD" look the same as "people have ADHD".
    """
    return CountVectorizer(
        ngram_range=(1, ngram_high), min_df=min_df, binary=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32
    )


def _vectorizer(params: dict):
    if params.get("binary"):
        return phrase_counter(int(params["ngram_high"]), int(params["min_df"]))
    word = TfidfVectorizer(
        max_features=int(params.get("max_features", 10000)),
        ngram_range=(1, int(params.get("ngram_high", 2))),
        min_df=int(params.get("min_df", 3)),
        max_df=float(params.get("max_df", 0.90)),
        sublinear_tf=bool(params.get("sublinear_tf", False)),
        dtype=np.float32,
    )
    if not params.get("use_char", False):
        return word
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, int(params.get("char_ngram_high", 5))),
        max_features=int(params.get("char_max_features", 15000)),
        min_df=max(2, int(params.get("min_df", 3))),
        max_df=float(params.get("max_df", 0.90)),
        sublinear_tf=bool(params.get("sublinear_tf", True)),
        dtype=np.float32,
    )
    return FeatureUnion([("word", word), ("char", char)])


def fit_vectorizer(texts, params: dict):
    """Fit TF-IDF on `texts` only. Fall back to a looser document frequency if the vocab is empty."""
    attempts = [
        params,
        {**params, "use_char": False, "min_df": 1, "max_df": 1.0},
    ]
    last_error = None
    for attempt in attempts:
        vectorizer = _vectorizer(attempt)
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError as exc:
            last_error = exc
            continue
        if matrix.shape[1] > 0:
            return vectorizer, matrix
    raise RuntimeError(f"TF-IDF produced no features: {last_error}")


def make_estimator(model_name: str, params: dict, early_stopping: bool):
    seed = RANDOM_STATE
    if model_name == "logistic":
        l1_ratio = float(params.get("l1_ratio", 0.0))
        weight = params.get("class_weight", "none")
        return LogisticRegression(
            C=float(params.get("C", 1.0)),
            l1_ratio=l1_ratio,
            solver="saga",
            class_weight=None if weight in (None, "none") else weight,
            max_iter=4000,
            random_state=seed,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=int(params.get("max_depth", 24)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features_tree", "sqrt"),
            ccp_alpha=float(params.get("ccp_alpha", 0.0)),
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "xgboost":
        callbacks = []
        if early_stopping:
            callbacks.append(EarlyStopping(rounds=30, save_best=True))
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 6)),
            n_estimators=int(params.get("n_estimators", 300)),
            subsample=float(params.get("subsample", 1.0)),
            colsample_bytree=float(params.get("colsample_bytree", 1.0)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            reg_alpha=float(params.get("reg_alpha", 0.0)),
            min_child_weight=float(params.get("min_child_weight", 1)),
            gamma=float(params.get("gamma", 0.0)),
            tree_method="hist",
            random_state=seed,
            # XGBoost rounds slightly differently with another thread count, which changes the model a little.
            n_jobs=int(params.get("n_jobs", -1)),
            verbosity=0,
            callbacks=callbacks,
        )
    raise ValueError(f"Unknown model {model_name}")


def positive_proba(model, matrix) -> np.ndarray:
    proba = model.predict_proba(matrix)
    if proba.ndim == 1:
        return proba
    classes = list(getattr(model, "classes_", [0, 1]))
    index = classes.index(1) if 1 in classes else 1
    return proba[:, index]


def normalize_params(params: dict) -> dict:
    cleaned = dict(params)
    cleaned.setdefault("max_df", 0.90)
    if "sublinear_tf" in cleaned:
        cleaned["sublinear_tf"] = bool(cleaned["sublinear_tf"])
    if "use_char" in cleaned:
        cleaned["use_char"] = bool(cleaned["use_char"])
    return cleaned


def prepare_for_save(estimator):
    """Drop live training callbacks so the fitted estimator can be serialized."""
    if hasattr(estimator, "callbacks"):
        try:
            estimator.set_params(callbacks=[])
        except Exception:
            estimator.callbacks = []
    return estimator


def fit_classical(
    train_texts,
    train_labels,
    model_name: str,
    params: dict,
    early_stop_texts=None,
    early_stop_labels=None,
    early_stopping: bool = False,
):
    """Fit a vectorizer on train_texts and an estimator. Early-stop texts are transformed only."""
    params = normalize_params(params)
    vectorizer, matrix = fit_vectorizer(train_texts, params)
    use_es = (
        early_stopping
        and model_name == "xgboost"
        and early_stop_texts is not None
        and len(early_stop_texts) > 0
    )
    estimator = make_estimator(model_name, params, early_stopping=use_es)
    if use_es:
        eval_matrix = vectorizer.transform(early_stop_texts)
        estimator.fit(
            matrix,
            np.asarray(train_labels).astype(int),
            eval_set=[(eval_matrix, np.asarray(early_stop_labels).astype(int))],
            verbose=False,
        )
    else:
        estimator.fit(matrix, np.asarray(train_labels).astype(int))
    return vectorizer, estimator


def _carve_early_stop(texts, labels, seed: int):
    indices = np.arange(len(labels))
    fit_idx, es_idx = train_test_split(
        indices,
        test_size=0.15,
        stratify=labels,
        random_state=seed,
    )
    return texts[fit_idx], labels[fit_idx], texts[es_idx], labels[es_idx]


def cross_validate(
    texts,
    labels,
    model_name: str,
    params: dict,
    n_folds: int = 5,
    seed: int = RANDOM_STATE,
    early_stopping: bool = False,
) -> dict:
    """Stratified K-fold. Preprocessing is fit inside each training fold."""
    texts = np.asarray(texts)
    labels = np.asarray(labels).astype(int)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for fold, (train_idx, eval_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        train_texts = texts[train_idx]
        train_labels = labels[train_idx]
        early_texts = early_labels = None
        if early_stopping and model_name == "xgboost" and len(train_labels) >= 40:
            train_texts, train_labels, early_texts, early_labels = _carve_early_stop(
                train_texts, train_labels, seed + fold
            )
        vectorizer, estimator = fit_classical(
            train_texts,
            train_labels,
            model_name,
            params,
            early_stop_texts=early_texts,
            early_stop_labels=early_labels,
            early_stopping=early_stopping,
        )
        proba = positive_proba(estimator, vectorizer.transform(texts[eval_idx]))
        metrics = binary_metrics(labels[eval_idx], proba)
        metrics["fold"] = fold
        folds.append(metrics)
        print(
            f"  {model_name} fold {fold}/{n_folds} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}",
            flush=True,
        )
    summary = summarize_folds(folds)
    summary["model_name"] = model_name
    summary["early_stopping"] = bool(early_stopping and model_name == "xgboost")
    return summary


def evaluate_split(vectorizer, estimator, texts, labels) -> dict:
    proba = positive_proba(estimator, vectorizer.transform(texts))
    return binary_metrics(labels, proba)
