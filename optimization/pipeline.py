"""Run leakage-safe tuning, post-tune ensembling, and write the comparison report."""

from __future__ import annotations

import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import optuna
import pandas as pd

from optimization.classical import (
    cross_validate,
    evaluate_split,
    fit_classical,
    normalize_params,
    positive_proba,
    prepare_for_save,
)
from optimization.config import (
    BASELINE_LOGISTIC_PARAMS,
    BASELINE_RF_PARAMS,
    BASELINE_XGB_PARAMS,
    DATA_PATH,
    MODELS_DIR,
    PROTOCOL,
    RANDOM_STATE,
    RESULTS_DIR,
    ensure_dirs,
)
from optimization.data import load_frozen_split, load_labeled_frame, slice_frame
from optimization.ensemble import build_post_tune_ensemble
from optimization.optuna_search import optimize_model
from optimization.plots import plot_confusion, plot_cv_errorbars, plot_grouped_metrics, plot_optuna_history
from optimization.transformer_tune import (
    cross_validate_transformer,
    predict_proba_texts,
    score_texts,
    suggest_transformer_params,
    train_transformer,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASELINES = {
    "logistic": BASELINE_LOGISTIC_PARAMS,
    "random_forest": BASELINE_RF_PARAMS,
    "xgboost": BASELINE_XGB_PARAMS,
}


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _public_cv(summary: dict) -> dict:
    return {
        "model_name": summary.get("model_name"),
        "n_folds": summary.get("n_folds"),
        "early_stopping": summary.get("early_stopping", False),
        "accuracy": summary["accuracy"],
        "precision": summary["precision"],
        "recall": summary["recall"],
        "f1": summary["f1"],
        "roc_auc": summary["roc_auc"],
        "folds": [
            {key: fold[key] for key in ("fold", "accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix")}
            for fold in summary.get("folds", [])
        ],
    }


def _save_bundle(
    path: Path,
    vectorizer,
    estimator,
    model_name: str,
    params: dict,
    version: str,
    role: str,
    text_mode: str = "natural",
) -> dict:
    prepare_for_save(estimator)
    bundle = {
        "vectorizer": vectorizer,
        "model": estimator,
        "model_name": model_name,
        "params": normalize_params(params),
        "version": version,
        "protocol": "frozen_split_v1",
        "role": role,
        "text_mode": text_mode,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def _load_parts():
    frame = load_labeled_frame(DATA_PATH)
    split = load_frozen_split(DATA_PATH)
    parts = {
        name: slice_frame(frame, split[f"{name}_indices"], column="natural_text")
        for name in ("train", "val", "test")
    }
    return frame, split, parts


def run_classical(
    folds: int,
    lr_trials: int,
    rf_trials: int,
    xgb_trials: int,
    metric: str = "accuracy",
) -> dict:
    ensure_dirs()
    _, split, parts = _load_parts()
    train_texts, train_labels = parts["train"]
    val_texts, val_labels = parts["val"]
    test_texts, test_labels = parts["test"]
    trial_plan = {"logistic": lr_trials, "random_forest": rf_trials, "xgboost": xgb_trials}

    print("Stratified cross-validation of the thesis baseline hyperparameters", flush=True)
    baseline_cv = {}
    for name, params in BASELINES.items():
        print(f"Baseline {name}", flush=True)
        baseline_cv[name] = cross_validate(
            train_texts,
            train_labels,
            name,
            params,
            n_folds=folds,
            early_stopping=False,
        )

    tuned = {}
    for name, n_trials in trial_plan.items():
        print(f"Optuna {name}: {n_trials} trials x {folds} folds ({metric})", flush=True)
        result = optimize_model(
            train_texts,
            train_labels,
            name,
            n_trials=n_trials,
            n_folds=folds,
            storage_path=RESULTS_DIR / f"optuna_{name}.db",
            metric=metric,
        )
        result["history"].to_csv(RESULTS_DIR / f"optuna_{name}_trials.csv", index=False)
        plot_optuna_history(
            result["history"],
            RESULTS_DIR / f"optuna_{name}_history.png",
            f"Optuna search — {name} ({metric})",
        )
        tuned[name] = result
        _write_json(
            RESULTS_DIR / f"best_params_{name}.json",
            {
                "params": result["best_params"],
                "metric": metric,
                "cv_score_mean": result["best_value"],
                "cv_f1_mean": result["best_metrics"]["f1"]["mean"],
                "metrics": result["best_metrics"],
            },
        )

    best_name = max(tuned, key=lambda name: (tuned[name]["best_value"], tuned[name]["best_metrics"]["f1"]["mean"]))
    baseline_score = float(baseline_cv["xgboost"][metric]["mean"])
    if tuned[best_name]["best_value"] >= baseline_score:
        deployed_name = best_name
        deployed_role = "tuned"
    else:
        deployed_name = "xgboost"
        deployed_role = "baseline"

    print(
        f"Selected {deployed_role} {deployed_name} using training-split CV {metric} "
        f"(tuned best {tuned[best_name]['best_value']:.4f}, baseline XGBoost {baseline_score:.4f})",
        flush=True,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fitted = {}
    specs = [("baseline_xgboost", "xgboost", BASELINE_XGB_PARAMS, False)]
    for name in tuned:
        specs.append((f"tuned_{name}", name, tuned[name]["best_params"], name == "xgboost"))
    for key, model_name, params, use_es in specs:
        print(f"Refit {key} on the training split", flush=True)
        vectorizer, estimator = fit_classical(
            train_texts,
            train_labels,
            model_name,
            params,
            early_stop_texts=val_texts if use_es else None,
            early_stop_labels=val_labels if use_es else None,
            early_stopping=use_es,
        )
        fitted[key] = (vectorizer, estimator, model_name, params)
        if key.startswith("tuned_"):
            _save_bundle(
                MODELS_DIR / f"{key}.joblib",
                vectorizer,
                estimator,
                model_name,
                params,
                f"{key}-{stamp}",
                "tuned",
            )

    heldout = {}
    for key, (vectorizer, estimator, _, _) in fitted.items():
        heldout[key] = evaluate_split(vectorizer, estimator, test_texts, test_labels)
        plot_confusion(
            heldout[key]["confusion_matrix"],
            RESULTS_DIR / f"cm_{key}.png",
            f"Test confusion matrix — {key}",
        )

    deployed_key = "baseline_xgboost" if deployed_role == "baseline" else f"tuned_{deployed_name}"
    vectorizer, estimator, model_name, params = fitted[deployed_key]
    version = f"{deployed_role}-{model_name}-{stamp}"
    _save_bundle(
        MODELS_DIR / "versions" / version / "model.joblib",
        vectorizer,
        estimator,
        model_name,
        params,
        version,
        deployed_role,
    )
    _save_bundle(
        MODELS_DIR / "active_classical.joblib",
        vectorizer,
        estimator,
        model_name,
        params,
        version,
        deployed_role,
    )
    _write_json(
        MODELS_DIR / "registry.json",
        {
            "active_classical": str(MODELS_DIR / "active_classical.joblib"),
            "version": version,
            "model_name": model_name,
            "role": deployed_role,
            "selection_metric": f"stratified_cv_{metric}_on_training_split",
        },
    )

    summary = {
        "created_at": stamp,
        "protocol": PROTOCOL,
        "selection_metric": metric,
        "split_sizes": {name: int(len(parts[name][1])) for name in parts},
        "class_counts": {
            name: {
                "0": int((parts[name][1] == 0).sum()),
                "1": int((parts[name][1] == 1).sum()),
            }
            for name in parts
        },
        "baseline_cv": {name: _public_cv(summary) for name, summary in baseline_cv.items()},
        "tuned_cv": {
            name: {
                "params": result["best_params"],
                "n_trials": result["n_trials"],
                "n_completed": result["n_completed"],
                "metrics": result["best_metrics"],
                "folds": result["folds"],
            }
            for name, result in tuned.items()
        },
        "deployed": {
            "key": deployed_key,
            "role": deployed_role,
            "model_name": model_name,
            "version": version,
            "cv_metric": metric,
            "cv_score": tuned[best_name]["best_value"] if deployed_role == "tuned" else baseline_score,
            "cv_f1": tuned[best_name]["best_metrics"]["f1"]["mean"] if deployed_role == "tuned" else float(baseline_cv["xgboost"]["f1"]["mean"]),
            "reason": f"Highest stratified CV {metric} on the training split. The test split was not used to choose it.",
        },
        "heldout_test": heldout,
        "data_sha256": split["data_sha256"],
    }
    _write_json(RESULTS_DIR / "classical_summary.json", summary)
    _write_tables(summary)
    return summary


def run_single_transformer(
    model_key: str,
    n_trials: int,
    folds: int,
    metric: str = "accuracy",
    run_cv: bool = True,
) -> dict:
    ensure_dirs()
    _, _, parts = _load_parts()
    train_texts, train_labels = parts["train"]
    val_texts, val_labels = parts["val"]
    test_texts, test_labels = parts["test"]
    trial_root = RESULTS_DIR / f"transformer_trials_{model_key}"
    if trial_root.exists():
        shutil.rmtree(trial_root)
    trial_root.mkdir(parents=True, exist_ok=True)
    storage = RESULTS_DIR / f"optuna_{model_key}.db"
    if storage.exists():
        storage.unlink()

    def objective(trial: optuna.Trial) -> float:
        params = suggest_transformer_params(trial)
        trial_dir = trial_root / f"trial_{trial.number}"
        metrics = train_transformer(
            train_texts,
            train_labels,
            val_texts,
            val_labels,
            model_key,
            params,
            trial_dir,
            metric=metric,
        )
        trial.set_user_attr("metrics", {key: metrics[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")})
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(
            f"  {model_key} trial {trial.number} val_acc={metrics['accuracy']:.4f} "
            f"val_f1={metrics['f1']:.4f} val_auc={metrics['roc_auc']:.4f}",
            flush=True,
        )
        return float(metrics[metric])

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{model_key}_val_{metric}",
        storage="sqlite:///" + storage.resolve().as_posix(),
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    print(f"Optuna {model_key}: {n_trials} trials ({metric})", flush=True)
    study.optimize(objective, n_trials=n_trials, catch=(Exception,), show_progress_bar=False)
    completed = [trial for trial in study.trials if trial.value is not None]
    if not completed:
        raise RuntimeError(f"All {model_key} trials failed")

    history = pd.DataFrame(
        [
            {
                "model": model_key,
                "trial": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "value_f1": trial.user_attrs.get("metrics", {}).get("f1"),
                "value_accuracy": trial.user_attrs.get("metrics", {}).get("accuracy"),
                **trial.params,
            }
            for trial in study.trials
        ]
    )
    history.to_csv(RESULTS_DIR / f"optuna_{model_key}_trials.csv", index=False)
    plot_optuna_history(history, RESULTS_DIR / f"optuna_{model_key}_history.png", f"Optuna search — {model_key} ({metric})")

    best_params = dict(study.best_trial.params)
    model_dir = MODELS_DIR / "transformers" / model_key
    print(f"Refit best {model_key} and save to {model_dir}", flush=True)
    val_metrics = train_transformer(
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        model_key,
        best_params,
        model_dir,
        metric=metric,
    )
    test_metrics = score_texts(model_dir, test_texts, test_labels, max_length=int(best_params["max_length"]))
    plot_confusion(
        test_metrics["confusion_matrix"],
        RESULTS_DIR / f"cm_tuned_{model_key}.png",
        f"Test confusion matrix — {model_key}",
    )

    cv_summary = None
    if run_cv:
        print(f"Stratified {folds}-fold {model_key} on the training split", flush=True)
        cv_root = RESULTS_DIR / f"transformer_cv_{model_key}"
        if cv_root.exists():
            shutil.rmtree(cv_root, ignore_errors=True)
        cv_summary = cross_validate_transformer(
            train_texts,
            train_labels,
            model_key,
            best_params,
            work_dir=cv_root,
            n_folds=folds,
            metric=metric,
        )
        shutil.rmtree(cv_root, ignore_errors=True)

    payload = {
        "model_key": model_key,
        "model_dir": str(model_dir),
        "text_mode": "natural",
        "params": best_params,
        "max_length": int(best_params["max_length"]),
        "n_trials": n_trials,
        "n_completed": len(completed),
        "selection_metric": metric,
        "validation_metrics": {key: val_metrics[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix")},
        "test_metrics": test_metrics,
        "cv": _public_cv(cv_summary) if cv_summary is not None else None,
    }
    _write_json(RESULTS_DIR / f"{model_key}_summary.json", payload)
    _write_json(model_dir / "meta.json", payload)
    _write_json(RESULTS_DIR / f"best_params_{model_key}.json", best_params)
    shutil.rmtree(trial_root, ignore_errors=True)
    return payload


def run_transformers(
    model_keys: list[str],
    n_trials: int,
    folds: int,
    metric: str = "accuracy",
) -> tuple[list[dict], dict]:
    """Tune all requested transformers, run 5-fold CV on the best validation model, and deploy it."""
    results = []
    for key in model_keys:
        res = run_single_transformer(key, n_trials=n_trials, folds=folds, metric=metric, run_cv=False)
        results.append(res)

    best = max(
        results,
        key=lambda item: (
            item["validation_metrics"][metric],
            item["validation_metrics"]["roc_auc"],
            item["validation_metrics"]["f1"],
        ),
    )
    best_key = best["model_key"]
    print(
        f"Best transformer on validation ({metric}): {best_key} "
        f"(val acc={best['validation_metrics']['accuracy']:.4f}, f1={best['validation_metrics']['f1']:.4f}, "
        f"auc={best['validation_metrics']['roc_auc']:.4f})",
        flush=True,
    )

    # Run 5-fold CV on the winning transformer for the training-split CV table & chart.
    _, _, parts = _load_parts()
    train_texts, train_labels = parts["train"]
    print(f"Stratified {folds}-fold CV for winning transformer {best_key}", flush=True)
    cv_root = RESULTS_DIR / f"transformer_cv_{best_key}"
    if cv_root.exists():
        shutil.rmtree(cv_root, ignore_errors=True)
    cv_summary = cross_validate_transformer(
        train_texts,
        train_labels,
        best_key,
        best["params"],
        work_dir=cv_root,
        n_folds=folds,
        metric=metric,
    )
    shutil.rmtree(cv_root, ignore_errors=True)
    best["cv"] = _public_cv(cv_summary)
    _write_json(RESULTS_DIR / f"{best_key}_summary.json", best)
    _write_json(Path(best["model_dir"]) / "meta.json", best)

    # Deploy winning transformer to models/optimization/transformer for serving.py
    deployed_dir = MODELS_DIR / "transformer"
    if deployed_dir.exists():
        shutil.rmtree(deployed_dir)
    shutil.copytree(Path(best["model_dir"]), deployed_dir)
    return results, best


def run_ensemble() -> dict:
    """Build a leakage-safe post-tune probability ensemble on val and score test once."""
    ensure_dirs()
    frame = load_labeled_frame(DATA_PATH)
    split = load_frozen_split(DATA_PATH)
    val_idx = split["val_indices"]
    test_idx = split["test_indices"]
    val_proc, val_labels = slice_frame(frame, val_idx, column="processed_text")
    test_proc, test_labels = slice_frame(frame, test_idx, column="processed_text")
    val_nat, _ = slice_frame(frame, val_idx, column="natural_text")
    test_nat, _ = slice_frame(frame, test_idx, column="natural_text")

    val_probs = {}
    test_probs = {}

    for key in ("tuned_logistic", "tuned_random_forest", "tuned_xgboost"):
        bundle_path = MODELS_DIR / f"{key}.joblib"
        if bundle_path.exists():
            bundle = joblib.load(bundle_path)
            is_nat = bundle.get("text_mode") == "natural"
            vt, tt = (val_nat, test_nat) if is_nat else (val_proc, test_proc)
            val_probs[key] = positive_proba(bundle["model"], bundle["vectorizer"].transform(vt))
            test_probs[key] = positive_proba(bundle["model"], bundle["vectorizer"].transform(tt))

    transformers_root = MODELS_DIR / "transformers"
    if transformers_root.exists():
        for model_dir in sorted(transformers_root.iterdir()):
            meta_path = model_dir / "meta.json"
            if (model_dir / "config.json").exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                max_len = int(meta.get("max_length", 160))
                is_nat = meta.get("text_mode") == "natural"
                vt, tt = (val_nat, test_nat) if is_nat else (val_proc, test_proc)
                name = f"tuned_{model_dir.name}"
                val_probs[name] = predict_proba_texts(model_dir, vt, max_length=max_len)
                test_probs[name] = predict_proba_texts(model_dir, tt, max_length=max_len)

    if len(val_probs) < 2:
        raise RuntimeError(f"Need at least 2 tuned models for post-tune ensemble; found {list(val_probs.keys())}")

    ens = build_post_tune_ensemble(val_probs, val_labels, test_probs, test_labels, seed=RANDOM_STATE)
    plot_confusion(
        ens["test_metrics"]["confusion_matrix"],
        RESULTS_DIR / "cm_post_tune_ensemble.png",
        "Test confusion matrix — post_tune_ensemble",
    )
    payload = {
        "model": "post_tune_ensemble",
        "members": ens["members"],
        "weights": ens["weights"],
        "strategy": ens["strategy"],
        "threshold": ens["threshold"],
        "threshold_tuned": ens["threshold_tuned"],
        "val_inner_cv_accuracy": ens["val_inner_cv_accuracy"],
        "val_inner_cv_roc_auc": ens["val_inner_cv_roc_auc"],
        "validation_metrics": ens["validation_metrics"],
        "test_metrics": ens["test_metrics"],
    }
    _write_json(RESULTS_DIR / "ensemble_summary.json", payload)
    _write_json(MODELS_DIR / "ensemble_meta.json", payload)
    print(
        f"Post-tune ensemble ({ens['strategy']}, thresh={ens['threshold']:.2f}): "
        f"val acc={ens['validation_metrics']['accuracy']:.4f} -> "
        f"test acc={ens['test_metrics']['accuracy']:.4f} f1={ens['test_metrics']['f1']:.4f} "
        f"auc={ens['test_metrics']['roc_auc']:.4f}",
        flush=True,
    )
    return payload


def _write_tables(
    summary: dict,
    transformers: list[dict] | None = None,
    ensemble: dict | None = None,
) -> None:
    cv_rows = []
    for name, block in summary["baseline_cv"].items():
        row = {"model": f"baseline_{name}", "kind": "baseline"}
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            row[f"{metric}_mean"] = block[metric]["mean"]
            row[f"{metric}_std"] = block[metric]["std"]
        cv_rows.append(row)
    for name, block in summary["tuned_cv"].items():
        row = {"model": f"tuned_{name}", "kind": "tuned"}
        metrics = block.get("metrics") or {}
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            stats = metrics.get(metric, {})
            row[f"{metric}_mean"] = stats.get("mean")
            row[f"{metric}_std"] = stats.get("std")
        cv_rows.append(row)
    for tr in (transformers or []):
        if tr.get("cv"):
            row = {"model": f"tuned_{tr['model_key']}", "kind": "transformer"}
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
                row[f"{metric}_mean"] = tr["cv"][metric]["mean"]
                row[f"{metric}_std"] = tr["cv"][metric]["std"]
            cv_rows.append(row)
    pd.DataFrame(cv_rows).to_csv(RESULTS_DIR / "cv_summary.csv", index=False)

    held_rows = []
    for name, metrics in summary["heldout_test"].items():
        held_rows.append({"model": name, **{key: metrics[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")}})
    for tr in (transformers or []):
        if tr.get("test_metrics"):
            metrics = tr["test_metrics"]
            held_rows.append(
                {
                    "model": f"tuned_{tr['model_key']}",
                    **{key: metrics[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                }
            )
    if ensemble and ensemble.get("test_metrics"):
        metrics = ensemble["test_metrics"]
        held_rows.append(
            {
                "model": "post_tune_ensemble",
                **{key: metrics[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")},
            }
        )
    pd.DataFrame(held_rows).to_csv(RESULTS_DIR / "heldout_comparison.csv", index=False)

    chart_rows = [
        {"model": row["model"], **{key: row[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")}}
        for row in held_rows
    ]
    plot_grouped_metrics(
        chart_rows,
        RESULTS_DIR / "heldout_comparison.png",
        "Held-out test: baseline, tuned models, and post-tune ensemble",
    )
    focus_names = {"baseline_xgboost", summary["deployed"]["key"], "post_tune_ensemble"}
    focus = [
        row
        for row in chart_rows
        if row["model"] in focus_names
        or row["model"].startswith("tuned_distil")
        or row["model"].startswith("tuned_bert")
        or row["model"].startswith("tuned_roberta")
    ]
    if len(focus) >= 2:
        plot_grouped_metrics(
            focus,
            RESULTS_DIR / "baseline_vs_optimized.png",
            "Baseline XGBoost vs tuned models and post-tune ensemble",
        )

    cv_chart = []
    for row in cv_rows:
        if row["accuracy_mean"] is None:
            continue
        cv_chart.append(
            {
                "model": row["model"],
                **{
                    metric: {"mean": row[f"{metric}_mean"], "std": row[f"{metric}_std"]}
                    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
                },
            }
        )
    plot_cv_errorbars(
        cv_chart,
        RESULTS_DIR / "cv_mean_std.png",
        "Stratified 5-fold mean and standard deviation on the training split",
    )


def _load_existing_transformers() -> tuple[list[dict], dict | None]:
    items = []
    for key in ("distilbert", "bert", "roberta"):
        path = RESULTS_DIR / f"{key}_summary.json"
        if path.exists():
            items.append(json.loads(path.read_text(encoding="utf-8")))
    best = None
    if items:
        with_cv = [item for item in items if item.get("cv")]
        best = with_cv[0] if with_cv else max(
            items,
            key=lambda item: (item["validation_metrics"]["accuracy"], item["validation_metrics"]["roc_auc"]),
        )
    return items, best


def run_experiments(
    folds: int,
    lr_trials: int,
    rf_trials: int,
    xgb_trials: int,
    transformer_models: list[str],
    transformer_trials: int,
    skip_transformer: bool,
    stage: str,
    metric: str = "accuracy",
) -> dict:
    ensure_dirs()
    summary_path = RESULTS_DIR / "classical_summary.json"
    if stage in {"all", "classical"}:
        classical = run_classical(folds, lr_trials, rf_trials, xgb_trials, metric=metric)
    else:
        if not summary_path.exists():
            raise RuntimeError("classical_summary.json is missing. Run the classical stage first.")
        classical = json.loads(summary_path.read_text(encoding="utf-8"))

    transformers_list: list[dict] = []
    best_transformer: dict | None = None
    transformer_error = None
    if not skip_transformer and stage in {"all", "transformer"}:
        try:
            transformers_list, best_transformer = run_transformers(
                transformer_models,
                transformer_trials,
                folds,
                metric=metric,
            )
        except Exception as exc:
            transformer_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            _write_json(RESULTS_DIR / "transformer_error.json", {"error": transformer_error})
    else:
        transformers_list, best_transformer = _load_existing_transformers()

    ensemble = None
    ensemble_error = None
    if stage in {"all", "ensemble"}:
        try:
            ensemble = run_ensemble()
        except Exception as exc:
            ensemble_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
    elif (RESULTS_DIR / "ensemble_summary.json").exists():
        ensemble = json.loads((RESULTS_DIR / "ensemble_summary.json").read_text(encoding="utf-8"))

    report = {
        "protocol": PROTOCOL,
        "selection_metric": metric,
        "classical": {
            "deployed": classical["deployed"],
            "heldout_test": classical["heldout_test"],
            "baseline_cv": classical["baseline_cv"],
            "tuned_cv": classical["tuned_cv"],
        },
        "transformer": best_transformer,
        "transformers": transformers_list,
        "ensemble": ensemble,
        "transformer_error": transformer_error,
        "ensemble_error": ensemble_error,
        "previously_reported_metrics_not_used": _historical_metrics(),
    }
    _write_json(RESULTS_DIR / "experiment_summary.json", report)
    _write_tables(classical, transformers_list, ensemble)
    _sync_results_root(report)
    print("Experiment report written to", RESULTS_DIR, flush=True)
    return report


def _sync_results_root(report: dict) -> None:
    """Mirror the latest frozen-split optimization metrics and charts into top-level results/ and models_info/."""
    root_res = RESULTS_DIR.parent
    models_info = root_res.parent / "models_info"
    models_info.mkdir(parents=True, exist_ok=True)

    held_csv = RESULTS_DIR / "heldout_comparison.csv"
    if held_csv.exists():
        df = pd.read_csv(held_csv)
        cmp_df = df.rename(columns={"model": "Model"})
        cmp_df.to_csv(root_res / "model_comparison.csv", index=False)

        display_map = {
            "baseline_xgboost": "Baseline XGBoost",
            "tuned_logistic": "Tuned Logistic (Word+Char)",
            "tuned_random_forest": "Tuned Random Forest",
            "tuned_xgboost": "Tuned XGBoost",
            "tuned_distilbert": "Tuned DistilBERT",
            "tuned_bert": "Tuned BERT",
            "tuned_roberta": "Tuned RoBERTa",
            "post_tune_ensemble": "Post-Tune Ensemble",
        }
        final_df = pd.DataFrame(
            {
                "Model": df["model"].map(lambda m: display_map.get(str(m), str(m))),
                "Accuracy": df["accuracy"].astype(float).round(4),
                "Precision": df["precision"].astype(float).round(4),
                "Recall": df["recall"].astype(float).round(4),
                "F1-score": df["f1"].astype(float).round(4),
                "ROC-AUC": df["roc_auc"].astype(float).round(4),
            }
        )
        final_df.to_csv(root_res / "final_metrics_comparison.csv", index=False)

    for fname in (
        "heldout_comparison.csv",
        "cv_summary.csv",
        "experiment_summary.json",
        "heldout_comparison.png",
        "cv_mean_std.png",
        "baseline_vs_optimized.png",
    ):
        src = RESULTS_DIR / fname
        if src.exists():
            shutil.copy2(src, root_res / fname)

    if (RESULTS_DIR / "cm_post_tune_ensemble.png").exists():
        shutil.copy2(RESULTS_DIR / "cm_post_tune_ensemble.png", root_res / "cm_ensemble.png")

    ens = report.get("ensemble")
    if ens and ens.get("test_metrics"):
        tm = ens["test_metrics"]
        ens_payload = {
            "accuracy": tm["accuracy"],
            "precision": tm["precision"],
            "recall": tm["recall"],
            "f1": tm["f1"],
            "roc_auc": tm["roc_auc"],
            "members": ens.get("members", []),
            "weights": ens.get("weights", {}),
            "strategy": ens.get("strategy", ""),
            "threshold": ens.get("threshold", 0.5),
            "validation_accuracy": ens.get("validation_metrics", {}).get("accuracy"),
        }
        _write_json(root_res / "ensemble_metrics.json", ens_payload)
        _write_json(models_info / "ensemble_metrics.json", ens_payload)

    xgb_metrics = report.get("classical", {}).get("heldout_test", {}).get("tuned_xgboost")
    if xgb_metrics:
        xgb_payload = {k: xgb_metrics[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        _write_json(root_res / "xgboost_metrics.json", xgb_payload)
        _write_json(models_info / "xgboost_metrics.json", xgb_payload)
        if (RESULTS_DIR / "best_params_xgboost.json").exists():
            bp = json.loads((RESULTS_DIR / "best_params_xgboost.json").read_text(encoding="utf-8"))
            _write_json(root_res / "xgboost_best_params.json", bp.get("params", {}))

    for tr in report.get("transformers") or []:
        key = tr.get("model_key")
        tm = tr.get("test_metrics")
        if not key or not tm:
            continue
        target = root_res / f"{key}_metrics.json"
        existing = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
        existing["metrics"] = {k: tm[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        existing["hp"] = tr.get("params", {})
        _write_json(target, existing)
        _write_json(models_info / f"{key}_metrics.json", existing)


def _historical_metrics() -> list[dict]:
    path = RESULTS_DIR.parent / "historical_metrics_comparison.csv"
    if not path.exists():
        path = RESULTS_DIR.parent / "final_metrics_comparison.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    frame["note"] = "Earlier reported run. Not recomputed on the frozen split and not used as the optimized result."
    return frame.to_dict(orient="records")
