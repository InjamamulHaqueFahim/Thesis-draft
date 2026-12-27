"""Check the v4.0 labels for shortcuts, then score models on them with 5-fold cross-validation.

    python evaluate_labels_v4.py                          classical models, no GPU needed (about 1 minute)
    python evaluate_labels_v4.py --transformer roberta    one transformer: roberta, bert or distilbert (needs a GPU)

Models and settings are the tuned ones already in results/optimization, so only the labels differ from v3.0.
Whole calendar months stay in one fold, so somebody posting several times in a month is never in both
training and test data. Results are added to results/labels_v4/summary.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_labels_v4 import shortcut_features
from optimization.classical import fit_classical, positive_proba
from optimization.data import load_labeled_frame
from optimization.metrics import binary_metrics
from optimization.preprocess import _NATURAL_LEAK_RE

# The v3.0 model was saved with another scikit-learn version. It still reproduces its reported test scores exactly.
warnings.filterwarnings("ignore", message=".*unpickle estimator.*")

ROOT = Path(__file__).resolve().parent
TUNED = ROOT / "results" / "optimization"
OUT = ROOT / "results" / "labels_v4"
SEED = 42
OLD_MODELS = "old v3 models tested on v4"


def load_v4() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "labels_v4.csv", keep_default_na=False)


def folds(frame: pd.DataFrame):
    return GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(frame, frame["label"], frame["month"])


def summarize(labels, proba) -> dict:
    scores = binary_metrics(labels, proba)
    margin = 1.96 * np.sqrt(scores["accuracy"] * (1 - scores["accuracy"]) / scores["n"])
    return {**{k: round(scores[k], 4) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}, "margin_95": round(float(margin), 4), "n": scores["n"]}


def score_shortcuts(frame: pd.DataFrame, features: np.ndarray) -> dict:
    labels, proba = frame["label"].to_numpy(), np.zeros(len(frame))
    for train, test in folds(frame):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(features[train], labels[train])
        proba[test] = model.predict_proba(features[test])[:, 1]
    return summarize(labels, proba)


def score_classical(frame: pd.DataFrame, name: str) -> dict:
    params = json.loads((TUNED / f"best_params_{name}.json").read_text(encoding="utf-8"))["params"]
    texts, labels, proba = frame["text"].to_numpy(), frame["label"].to_numpy(), np.zeros(len(frame))
    for train, test in folds(frame):
        vectorizer, model = fit_classical(texts[train], labels[train], name, params)
        proba[test] = positive_proba(model, vectorizer.transform(texts[test]))
    return summarize(labels, proba)


def score_transformer(frame: pd.DataFrame, key: str) -> dict:
    from optimization.transformer_tune import predict_proba_texts, train_transformer

    params = json.loads((TUNED / f"best_params_{key}.json").read_text(encoding="utf-8"))
    texts, labels, proba = frame["text"].to_numpy(), frame["label"].to_numpy(), np.zeros(len(frame))
    months = frame["month"].to_numpy()
    for number, (rest, test) in enumerate(folds(frame), start=1):
        split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED + number)
        fit, stop = next(split.split(rest, labels[rest], months[rest]))
        folder = OUT / f"_{key}_fold_{number}"
        train_transformer(texts[rest[fit]], labels[rest[fit]], texts[rest[stop]], labels[rest[stop]], key, params, folder, seed=SEED + number)
        proba[test] = predict_proba_texts(folder, texts[test], max_length=int(params["max_length"]))
        shutil.rmtree(folder, ignore_errors=True)
        print(f"  {key} fold {number}/5: {summarize(labels[test], proba[test])}", flush=True)
    frame[["source_id", "label"]].assign(proba_adhd=proba).to_csv(OUT / f"preds_{key}.csv", index=False)
    return summarize(labels, proba)


def check_v3() -> dict:
    """The same kind of shortcut checks on the old labels, for comparison."""
    frame = load_labeled_frame()
    labels = frame["label"].to_numpy()
    deleted = frame["text_raw"].astype(str).str.contains(_NATURAL_LEAK_RE).to_numpy().astype(float)
    words = np.log(frame["natural_text"].str.split().str.len().to_numpy())[:, None]
    length = LogisticRegression().fit(words, labels).predict_proba(words)[:, 1]
    return {"rule: something was removed, so ADHD": summarize(labels, deleted), "text length only": summarize(labels, length)}


def old_demo_model_on_v4(frame: pd.DataFrame) -> dict:
    """The model the demo uses now, on people who told us whether they have ADHD (comments it was trained on are skipped)."""
    seen = set(pd.read_csv(ROOT / "data" / "final_labeled_adhd_dataset.csv", usecols=["source_id"])["source_id"])
    fresh = frame[~frame["source_id"].isin(seen)]
    bundle = joblib.load(ROOT / "models" / "optimization" / "active_classical.joblib")
    return summarize(fresh["label"], positive_proba(bundle["model"], bundle["vectorizer"].transform(fresh["text"])))


def old_transformer_on_v4(frame: pd.DataFrame, key: str) -> dict:
    from optimization.transformer_tune import predict_proba_texts

    folder = ROOT / "models" / "optimization" / "transformers" / key
    max_length = int(json.loads((folder / "meta.json").read_text(encoding="utf-8"))["max_length"])
    return summarize(frame["label"], predict_proba_texts(folder, frame["text"].tolist(), max_length=max_length))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transformer", choices=["roberta", "bert", "distilbert"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    frame = load_v4()

    if args.transformer:
        summary.setdefault(OLD_MODELS, {})[f"{args.transformer} (v3)"] = old_transformer_on_v4(frame, args.transformer)
        summary.setdefault("v4 models", {})[args.transformer] = score_transformer(frame, args.transformer)
    else:
        features = shortcut_features(frame)
        names = ("logistic", "random_forest", "xgboost")
        scores = joblib.Parallel(n_jobs=3)(joblib.delayed(score_classical)(frame, name) for name in names)
        summary["v3 shortcuts"] = check_v3()
        summary["v4 shortcuts"] = {
            "rule: something was removed, so ADHD": summarize(frame["label"], (frame["n_removed"] > 0).astype(float)),
            "text length only": score_shortcuts(frame, features[:, :1]),
            "all shortcuts together": score_shortcuts(frame, features),
        }
        summary.setdefault("v4 models", {}).update(dict(zip(names, scores)))
        summary.setdefault(OLD_MODELS, {})["demo model, tuned logistic (v3)"] = old_demo_model_on_v4(frame)

    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for group, rows in summary.items():
        print(f"\n{group}")
        for name, row in rows.items():
            print(f"  {name:40s} accuracy {row['accuracy']:.1%} (+/- {row['margin_95']:.1%})   F1 {row['f1']:.3f}   AUC {row['roc_auc']:.3f}   n={row['n']}")


if __name__ == "__main__":
    main()
