"""Train every model on the FULL comments, with the original v3.0 labels and the original frozen split.

    .venv\\Scripts\\python train_full_text.py classical     about 3 minutes
    .venv\\Scripts\\python train_full_text.py distilbert    about 75 minutes on a laptop, a few minutes on a GPU
    .venv\\Scripts\\python train_full_text.py bert          about 130 minutes on a laptop
    .venv\\Scripts\\python train_full_text.py roberta       about 130 minutes on a laptop
    .venv\\Scripts\\python train_full_text.py report        builds the ensemble and scores the test set
    .venv\\Scripts\\python train_full_text.py deploy        puts the new models into the demo app

The earlier experiments deleted words such as "ADHD" and "Adderall" before training. These runs keep them.
Read docs/FULL_TEXT_RESULTS.md for what the resulting accuracy does and does not mean.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from optimization.classical import phrase_counter
from optimization.config import DEMO_MODELS_DIR, DEMO_RESULTS_DIR, MODEL_NAMES, RANDOM_STATE, TRANSFORMER_MODELS
from optimization.data import load_frozen_split, load_labeled_frame
from optimization.ensemble import build_post_tune_ensemble
from optimization.metrics import METRIC_NAMES, binary_metrics, summarize_folds
from optimization.plots import plot_confusion, plot_grouped_metrics
from optimization.preprocess import clean_full_text

RESULTS = DEMO_RESULTS_DIR
MODELS = DEMO_MODELS_DIR
CLASSICAL = ("logistic", "random_forest", "xgboost")
TRANSFORMERS = ("distilbert", "bert", "roberta")
NAMES = MODEL_NAMES

MAX_LENGTH = 256
# Stage 2 continues from the best stage 1 weights with twice as many updates per epoch.
# After every epoch the weights are saved only if validation accuracy improved.
STAGES = (
    {"epochs": 3, "batch_size": 16, "learning_rate": 3e-5},
    {"epochs": 2, "batch_size": 8, "learning_rate": 3e-5},
)
# The word embeddings and the lowest layers stay fixed, which makes training on a laptop CPU practical.
FROZEN_LAYERS = {"distilbert": 0, "bert": 4, "roberta": 4}


def load_parts() -> dict:
    frame = load_labeled_frame()
    split = load_frozen_split()
    texts = frame["text_raw"].map(clean_full_text).to_numpy()
    labels = frame["label"].to_numpy()
    return {part: (texts[split[f"{part}_indices"]], labels[split[f"{part}_indices"]]) for part in ("train", "val", "test")}


def save_probabilities(name: str, val, test) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS / f"probabilities_{name}.npz", val=np.asarray(val, dtype=float), test=np.asarray(test, dtype=float))


def classical_pipeline(name: str):
    """Settings chosen by 5-fold cross-validation on the training split. Features record whether a word or phrase occurs."""
    words = phrase_counter(ngram_high=3, min_df=3)
    if name == "logistic":
        return make_pipeline(words, LogisticRegression(C=0.7, l1_ratio=1, solver="liblinear", max_iter=3000, random_state=RANDOM_STATE))
    if name == "random_forest":
        forest = RandomForestClassifier(300, max_features=0.5, criterion="entropy", n_jobs=6, random_state=RANDOM_STATE)
        return make_pipeline(words, SelectKBest(chi2, k=1000), forest)
    boosting = XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.1, subsample=0.85, colsample_bytree=0.6,
        tree_method="hist", n_jobs=6, verbosity=0, random_state=RANDOM_STATE,
    )
    return make_pipeline(words, boosting)


def train_classical() -> None:
    parts = load_parts()
    texts, labels = parts["train"]
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    cross_validation = {}
    for name in CLASSICAL:
        folds = []
        for fit, held in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(texts, labels):
            model = classical_pipeline(name).fit(texts[fit], labels[fit])
            folds.append(binary_metrics(labels[held], model.predict_proba(texts[held])[:, 1]))
        cross_validation[name] = {key: summarize_folds(folds)[key] for key in METRIC_NAMES}
        model = classical_pipeline(name).fit(texts, labels)
        joblib.dump(model, MODELS / f"{name}.joblib")
        save_probabilities(name, *(model.predict_proba(parts[part][0])[:, 1] for part in ("val", "test")))
        accuracy = cross_validation[name]["accuracy"]
        print(f"{NAMES[name]}: cross-validation accuracy {accuracy['mean']:.4f} +/- {accuracy['std']:.4f}", flush=True)
    (RESULTS / "cross_validation.json").write_text(json.dumps(cross_validation, indent=2), encoding="utf-8")


def predict_transformer(model, tokenizer, texts) -> np.ndarray:
    import torch

    device = next(model.parameters()).device
    ids = tokenizer([str(text) for text in texts], truncation=True, max_length=MAX_LENGTH)["input_ids"]
    order = np.argsort([len(row) for row in ids])
    proba = np.zeros(len(ids))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(order), 32):
            rows = order[start : start + 32]
            batch = tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt").to(device)
            proba[rows] = torch.softmax(model(**batch).logits, dim=1)[:, 1].cpu().numpy()
    return proba


def train_transformer(key: str, first_stage: int = 1) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    if os.name == "nt":  # Below-normal priority keeps the PC usable during a long run.
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = load_parts()
    texts, labels = parts["train"]
    folder = MODELS / key
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODELS[key])
    ids = tokenizer([str(text) for text in texts], truncation=True, max_length=MAX_LENGTH)["input_ids"]
    lengths = np.array([len(row) for row in ids])
    best = -1.0
    if first_stage > 1:
        best = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["validation_metrics"]["accuracy"]

    for stage in range(first_stage, len(STAGES) + 1):
        epochs, batch_size, learning_rate = (STAGES[stage - 1][name] for name in ("epochs", "batch_size", "learning_rate"))
        torch.manual_seed(RANDOM_STATE + stage - 1)
        rng = np.random.default_rng(RANDOM_STATE + stage - 1)
        model = AutoModelForSequenceClassification.from_pretrained(
            TRANSFORMER_MODELS[key] if stage == 1 else folder,
            num_labels=2, id2label={0: "Control", 1: "ADHD"}, label2id={"Control": 0, "ADHD": 1},
        ).to(device)
        base = model.base_model
        layers = base.transformer.layer if key == "distilbert" else base.encoder.layer
        for module in [base.embeddings, *layers[: FROZEN_LAYERS[key]]]:
            for parameter in module.parameters():
                parameter.requires_grad = False
        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for name, p in trainable if not name.endswith(no_decay)], "weight_decay": 0.01},
                {"params": [p for name, p in trainable if name.endswith(no_decay)], "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )
        steps = epochs * int(np.ceil(len(ids) / batch_size))
        schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
        print(f"{NAMES[key]} stage {stage} on {device}: {len(ids)} comments, {steps} steps", flush=True)

        step, started = 0, time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            # Comments of similar length share a batch, so little time is spent on padding.
            shuffled = rng.permutation(len(ids))
            pools = [shuffled[i : i + batch_size * 30] for i in range(0, len(ids), batch_size * 30)]
            pools = [pool[np.argsort(lengths[pool])] for pool in pools]
            batches = [pool[i : i + batch_size] for pool in pools for i in range(0, len(pool), batch_size)]
            for index in rng.permutation(len(batches)):
                rows = batches[index]
                batch = tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt").to(device)
                loss = model(**batch, labels=torch.tensor(labels[rows]).to(device)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                step += 1
                if step % 50 == 0:
                    spent = (time.time() - started) / 60
                    print(f"  step {step}/{steps}  loss {loss.item():.3f}  {spent:.0f} min, about {spent / step * (steps - step):.0f} left", flush=True)
            scores = binary_metrics(parts["val"][1], predict_transformer(model, tokenizer, parts["val"][0]))
            better = scores["accuracy"] > best
            print(f"  epoch {epoch}: validation accuracy {scores['accuracy']:.4f}, AUC {scores['roc_auc']:.4f}{' (saved)' if better else ''}", flush=True)
            if better:
                best = scores["accuracy"]
                model.save_pretrained(folder)
                tokenizer.save_pretrained(folder)
                meta = {
                    "model_key": key, "text_mode": "full", "max_length": MAX_LENGTH, "frozen_layers": FROZEN_LAYERS[key],
                    "stages": list(STAGES[:stage]), "best_epoch": f"stage {stage}, epoch {epoch}",
                    "validation_metrics": {name: scores[name] for name in METRIC_NAMES},
                }
                (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        del model, optimizer

    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device)
    save_probabilities(key, *(predict_transformer(model, tokenizer, parts[part][0]) for part in ("val", "test")))
    print(f"{NAMES[key]}: finished, best validation accuracy {best:.4f}", flush=True)


def report() -> None:
    parts = load_parts()
    names = [name for name in (*CLASSICAL, *TRANSFORMERS) if (RESULTS / f"probabilities_{name}.npz").exists()]
    saved = {name: np.load(RESULTS / f"probabilities_{name}.npz") for name in names}
    val_labels, test_labels = parts["val"][1], parts["test"][1]
    ensemble = build_post_tune_ensemble(
        {name: saved[name]["val"] for name in names}, val_labels, {name: saved[name]["test"] for name in names}, test_labels
    )
    validation = {name: binary_metrics(val_labels, saved[name]["val"]) for name in names} | {"ensemble": ensemble["validation_metrics"]}
    test = {name: binary_metrics(test_labels, saved[name]["test"]) for name in names} | {"ensemble": ensemble["test_metrics"]}
    summary = {
        "data": "v3.0 labels, original frozen split, full comments (no words deleted)",
        "cross_validation_on_training_split": json.loads((RESULTS / "cross_validation.json").read_text(encoding="utf-8")),
        "ensemble": {key: ensemble[key] for key in ("weights", "strategy", "threshold")},
        "validation": validation,
        "test": test,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [{"model": NAMES[name], **{key: round(scores[key], 4) for key in METRIC_NAMES}} for name, scores in test.items()]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    plot_grouped_metrics(rows, RESULTS / "model_comparison.png", "Test set results, full comments (labeling criteria v3.0)")
    for name, scores in test.items():
        plot_confusion(scores["confusion_matrix"], RESULTS / f"cm_{name}.png", f"Test confusion matrix: {NAMES[name]}")
    print(table.to_string(index=False))


def deploy() -> None:
    """Make XGBoost the demo's main model. It had the best cross-validation accuracy, and each score can be explained."""
    vectorizer, model = joblib.load(MODELS / "xgboost.joblib")
    version = f"full-text-xgboost-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    bundle = {
        "vectorizer": vectorizer,
        "model": model,
        "model_name": "xgboost",
        # The same settings as classical_pipeline("xgboost"), so retraining in the demo repeats this recipe.
        "params": {
            "binary": True, "ngram_high": 3, "min_df": 3, "n_estimators": 500, "max_depth": 3, "learning_rate": 0.1,
            "subsample": 0.85, "colsample_bytree": 0.6, "n_jobs": 6,
        },
        "early_stopping": False,
        "version": version,
        "protocol": "frozen_split_v1",
        "role": "full_text",
        "text_mode": "full",
    }
    joblib.dump(bundle, MODELS / "active_classical.joblib")
    registry = {
        "active_classical": "active_classical.joblib",
        "version": version,
        "model_name": "xgboost",
        "role": "full_text",
        "selection_metric": "stratified_cv_accuracy_on_training_split",
    }
    (MODELS / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"The demo now uses {version}")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) in (2, 3) else ""
    if task == "classical":
        train_classical()
    elif task in TRANSFORMERS:
        train_transformer(task, first_stage=int(sys.argv[2]) if len(sys.argv) == 3 else 1)
    elif task == "report":
        report()
    elif task == "deploy":
        deploy()
    else:
        sys.exit(__doc__)
