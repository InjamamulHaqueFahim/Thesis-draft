"""Protocol tests: split isolation, unapproved feedback, and the screening flow."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app import create_app
from optimization.classical import cross_validate, evaluate_split, fit_classical, prepare_for_save
from optimization.data import comment_fingerprint, heldout_hashes, load_labeled_frame, make_split, save_frozen_split, text_sha256
from optimization.ensemble import build_post_tune_ensemble
from optimization.hitl_db import add_feedback, add_prediction, approved_training_rows, review_feedback
from optimization.hitl_retrain import retrain_from_approved
from optimization.metrics import binary_metrics
from optimization.preprocess import clean_full_text, clean_natural_text, preprocess_text
from optimization.serving import explain_shap, predict_screening, score_all_models


class MetricTests(unittest.TestCase):
    def test_perfect_scores(self):
        scores = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["f1"], 1.0)
        self.assertEqual(scores["roc_auc"], 1.0)
        self.assertEqual(scores["confusion_matrix"], [[2, 0], [0, 2]])


class PreprocessTests(unittest.TestCase):
    def test_removes_url_and_leakage_terms(self):
        cleaned = preprocess_text("I have ADHD!!! See https://example.com and my doctor.")
        self.assertNotIn("adhd", cleaned)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("doctor", cleaned)

    def test_clean_natural_text_strips_meds_and_keeps_negations(self):
        cleaned = clean_natural_text("I have ADHD, I cannot focus without Adderall or Concerta! https://example.com")
        lower = cleaned.lower()
        self.assertNotIn("adhd", lower)
        self.assertNotIn("adderall", lower)
        self.assertNotIn("concerta", lower)
        self.assertNotIn("http", lower)
        self.assertIn("cannot", lower)


class SplitTests(unittest.TestCase):
    def test_stratified_parts_are_disjoint(self):
        labels = np.array([0, 1] * 100)
        parts = make_split(labels)
        self.assertEqual(len(set(parts["train"]) & set(parts["val"]) & set(parts["test"])), 0)
        self.assertEqual(len(set(parts["train"]) & set(parts["val"])), 0)
        self.assertEqual(len(set(parts["train"]) & set(parts["test"])), 0)
        self.assertEqual(len(set(parts["val"]) & set(parts["test"])), 0)
        self.assertEqual(sum(len(part) for part in parts.values()), 200)
        self.assertAlmostEqual(len(parts["test"]) / 200, 0.15, delta=0.02)
        for part in parts.values():
            share = labels[part].mean()
            self.assertAlmostEqual(share, 0.5, delta=0.05)


class LeakageTests(unittest.TestCase):
    def test_vectorizer_does_not_see_eval_or_early_stop_text(self):
        train = np.array(["alpha focus task"] * 12 + ["beta calm sleep"] * 12)
        labels = np.array([1] * 12 + [0] * 12)
        early = np.array(["earlystopword focus", "earlystopword calm"])
        early_labels = np.array([1, 0])
        params = {
            "max_features": 500,
            "ngram_high": 1,
            "min_df": 1,
            "max_df": 1.0,
            "sublinear_tf": False,
            "learning_rate": 0.1,
            "max_depth": 2,
            "n_estimators": 15,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "min_child_weight": 1,
            "gamma": 0.0,
        }
        vectorizer, estimator = fit_classical(
            train,
            labels,
            "xgboost",
            params,
            early_stop_texts=early,
            early_stop_labels=early_labels,
            early_stopping=True,
        )
        vocab = set(vectorizer.get_feature_names_out())
        self.assertIn("focus", vocab)
        self.assertNotIn("earlystopword", vocab)
        self.assertNotIn("testonlytoken", vocab)
        prepare_for_save(estimator)
        scores = evaluate_split(vectorizer, estimator, np.array(["focus task", "calm sleep"]), np.array([1, 0]))
        self.assertIn("f1", scores)

    def test_cross_validation_runs_inside_folds(self):
        texts = np.array([f"focus task number{i}" for i in range(20)] + [f"calm sleep number{i}" for i in range(20)])
        labels = np.array([1] * 20 + [0] * 20)
        summary = cross_validate(
            texts,
            labels,
            "logistic",
            {
                "max_features": 200,
                "ngram_high": 1,
                "min_df": 1,
                "max_df": 1.0,
                "sublinear_tf": False,
                "C": 1.0,
                "l1_ratio": 0.0,
                "class_weight": "none",
            },
            n_folds=2,
        )
        self.assertEqual(summary["n_folds"], 2)
        self.assertGreaterEqual(summary["f1"]["mean"], 0.0)


class FeedbackGateTests(unittest.TestCase):
    def test_disagreement_is_not_a_training_label_until_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "hitl.sqlite"
            prediction_id = add_prediction(
                "I disagree with this",
                "disagree focus",
                text_sha256("disagree focus"),
                1,
                0.7,
                0.7,
                "test",
                False,
                db,
            )
            feedback_id = add_feedback(prediction_id, "disagree", 0, "wrong class", db)
            self.assertEqual(approved_training_rows(db, set())["rows"], [])
            with self.assertRaises(ValueError):
                review_feedback(feedback_id, "approved", None, "", db)
            review_feedback(feedback_id, "approved", 0, "confirmed control", db)
            rows = approved_training_rows(db, set())["rows"]
            self.assertEqual(rows[0]["label"], 0)
            blocked = approved_training_rows(db, {text_sha256("disagree focus")})
            self.assertEqual(blocked["rows"], [])
            self.assertEqual(len(blocked["skipped_blocked"]), 1)

    def test_rejected_feedback_is_excluded_from_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "hitl.sqlite"
            prediction_id = add_prediction(
                "Rejected sample",
                "rejected sample",
                text_sha256("rejected sample"),
                1,
                0.8,
                0.8,
                "test",
                False,
                db,
            )
            feedback_id = add_feedback(prediction_id, "disagree", 0, "not reliable", db)
            review_feedback(feedback_id, "rejected", 0, "low quality", db)
            self.assertEqual(approved_training_rows(db, set())["rows"], [])


class RetrainIsolationTests(unittest.TestCase):
    def test_retrain_excludes_validation_and_test_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for index in range(40):
                label = index % 2
                token = "focus task" if label == 1 else "calm sleep"
                rows.append({"processed_text": f"{token} row{index}", "label": label})
            rows[4]["processed_text"] = "valonlytoken calm sleep"
            rows[5]["processed_text"] = "valonlytoken focus task"
            rows[36]["processed_text"] = "testonlytoken calm sleep"
            rows[37]["processed_text"] = "testonlytoken focus task"
            frame = pd.DataFrame(rows)
            data_path = root / "data.csv"
            frame.to_csv(data_path, index=False)
            loaded = load_labeled_frame(data_path)
            split_path = root / "split.json"
            payload = save_frozen_split(loaded, data_path, split_path)
            # Force a known split so the unique tokens sit in val and test.
            payload["train_indices"] = [i for i in range(40) if i not in {4, 5, 36, 37}]
            payload["val_indices"] = [4, 5]
            payload["test_indices"] = [36, 37]
            payload["val_text_sha256"] = [text_sha256(loaded.at[i, "processed_text"]) for i in payload["val_indices"]]
            payload["test_text_sha256"] = [text_sha256(loaded.at[i, "processed_text"]) for i in payload["test_indices"]]
            # The helper already checked coverage, so replace the file after the check.
            split_path.write_text(json.dumps(payload), encoding="utf-8")

            train_idx = payload["train_indices"]
            params = {
                "max_features": 500,
                "ngram_high": 1,
                "min_df": 1,
                "max_df": 1.0,
                "sublinear_tf": False,
                "C": 1.0,
                "l1_ratio": 0.0,
                "class_weight": "none",
            }
            vectorizer, estimator = fit_classical(
                loaded.iloc[train_idx]["processed_text"],
                loaded.iloc[train_idx]["label"].to_numpy(),
                "logistic",
                params,
            )
            models = root / "models"
            models.mkdir()
            bundle = {
                "vectorizer": vectorizer,
                "model": estimator,
                "model_name": "logistic",
                "params": params,
                "version": "unit-baseline",
                "protocol": "frozen_split_v1",
            }
            joblib.dump(bundle, models / "active_classical.joblib")
            db = root / "hitl.sqlite"
            pending_id = add_prediction("pendingonly focus", "pendingonly focus", text_sha256("pendingonly focus"), 0, 0.6, 0.4, "unit-baseline", False, db)
            add_feedback(pending_id, "disagree", 1, "unreviewed", db)
            with self.assertRaises(RuntimeError):
                retrain_from_approved(
                    data_path=data_path,
                    split_path=split_path,
                    db_path=db,
                    models_dir=models,
                    results_dir=root / "results",
                )

            approved_text = "approvedextra focus task"
            blocked_val_text = loaded.at[4, "processed_text"]
            blocked_test_text = loaded.at[36, "processed_text"]
            approved_id = add_prediction(approved_text, approved_text, text_sha256(approved_text), 0, 0.6, 0.4, "unit-baseline", False, db)
            blocked_val_id = add_prediction(blocked_val_text, blocked_val_text, text_sha256(blocked_val_text), 0, 0.6, 0.4, "unit-baseline", True, db)
            blocked_test_id = add_prediction(blocked_test_text, blocked_test_text, text_sha256(blocked_test_text), 0, 0.6, 0.4, "unit-baseline", True, db)
            review_feedback(add_feedback(approved_id, "disagree", 1, "", db), "approved", 1, "ok", db)
            review_feedback(add_feedback(blocked_val_id, "disagree", 1, "", db), "approved", 1, "overlaps val", db)
            review_feedback(add_feedback(blocked_test_id, "disagree", 1, "", db), "approved", 1, "overlaps test", db)

            result = retrain_from_approved(
                data_path=data_path,
                split_path=split_path,
                db_path=db,
                models_dir=models,
                results_dir=root / "results",
            )
            retrained = joblib.load(models / "active_classical.joblib")
            vocab = set(retrained["vectorizer"].get_feature_names_out())
            self.assertIn("approvedextra", vocab)
            self.assertNotIn("pendingonly", vocab)
            self.assertNotIn("testonlytoken", vocab)
            self.assertNotIn("valonlytoken", vocab)
            self.assertEqual(result["n_feedback_samples"], 1)
            self.assertEqual(result["n_skipped_blocked"], 2)
            self.assertIn("f1", result["metrics_before"])
            self.assertIn("f1", result["metrics_after"])


class AppFlowTests(unittest.TestCase):
    def test_screen_feedback_and_admin_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = {
                "max_features": 200,
                "ngram_high": 1,
                "min_df": 1,
                "max_df": 1.0,
                "sublinear_tf": False,
                "C": 1.0,
                "l1_ratio": 0.0,
                "class_weight": "none",
            }
            texts = ["focus task forget"] * 8 + ["calm sleep rest"] * 8
            labels = [1] * 8 + [0] * 8
            vectorizer, estimator = fit_classical(texts, labels, "logistic", params)
            bundle = {
                "vectorizer": vectorizer,
                "model": estimator,
                "model_name": "logistic",
                "params": params,
                "version": "app-test",
                "protocol": "frozen_split_v1",
            }
            app = create_app(
                {
                    "TESTING": True,
                    "HITL_DB": str(root / "hitl.sqlite"),
                    "SPLIT_PATH": str(root / "split.json"),
                    "DATA_PATH": str(root / "data.csv"),
                    "MODELS_DIR": str(root / "models"),
                    "RESULTS_DIR": str(root / "results"),
                    "BUNDLE": bundle,
                    "DISABLE_TRANSFORMER": True,
                    "BLOCKED_HASHES": [],
                    "SECRET_KEY": "test",
                }
            )
            client = app.test_client()
            page = client.post("/screen", data={"text": "I cannot focus on the task and I forget everything."})
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"SHAP", page.data)
            self.assertIn(b"LIME", page.data)
            saved = client.post(
                "/feedback",
                data={
                    "prediction_id": "1",
                    "agreement": "disagree",
                    "suggested_label": "0",
                    "comment": "This reads as control.",
                },
            )
            self.assertEqual(saved.status_code, 200)
            self.assertIn(b"waiting for a researcher", saved.data)
            denied = client.get("/admin")
            self.assertEqual(denied.status_code, 302)
            client.post("/admin/login", data={"password": "researcher"})
            dashboard = client.get("/admin")
            self.assertIn(b"Pending", dashboard.data)
            reviewed = client.post(
                "/admin/feedback/1",
                data={"decision": "approved", "training_label": "0", "note": "agreed"},
            )
            self.assertEqual(reviewed.status_code, 302)
            rows = approved_training_rows(root / "hitl.sqlite", set())["rows"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], 0)
            retrain_page = client.post("/admin/retrain", follow_redirects=True)
            self.assertEqual(retrain_page.status_code, 200)
            self.assertIn(b"Frozen split not found", retrain_page.data)


class EnsembleAndCharTests(unittest.TestCase):
    def test_word_plus_char_vectorizer_and_shap(self):
        texts = ["focus task forget"] * 8 + ["calm sleep rest"] * 8
        labels = [1] * 8 + [0] * 8
        params = {
            "max_features": 200,
            "ngram_high": 2,
            "min_df": 1,
            "max_df": 1.0,
            "sublinear_tf": True,
            "use_char": True,
            "char_max_features": 300,
            "C": 1.0,
            "l1_ratio": 0.0,
            "class_weight": "none",
        }
        vectorizer, estimator = fit_classical(texts, labels, "logistic", params)
        vocab = set(vectorizer.get_feature_names_out())
        self.assertFalse(any("unseentoken" in name for name in vocab))
        rows = explain_shap({"vectorizer": vectorizer, "model": estimator, "version": "char-test"}, "focus task")
        self.assertTrue(len(rows) > 0)
        self.assertFalse(any(row["token"].startswith("word__") for row in rows))

    def test_post_tune_ensemble_fits_weights_on_val_only(self):
        rng = np.random.default_rng(7)
        y_val = np.array([0, 1] * 25)
        y_test = np.array([0, 1] * 25)
        val_probs = {
            "strong": np.clip(y_val * 0.75 + 0.12 + rng.normal(0, 0.05, len(y_val)), 0.01, 0.99),
            "weak": np.clip(0.5 + rng.normal(0, 0.15, len(y_val)), 0.01, 0.99),
        }
        test_probs = {
            "strong": np.clip(y_test * 0.75 + 0.12 + rng.normal(0, 0.05, len(y_test)), 0.01, 0.99),
            "weak": np.clip(0.5 + rng.normal(0, 0.15, len(y_test)), 0.01, 0.99),
        }
        result = build_post_tune_ensemble(val_probs, y_val, test_probs, y_test)
        self.assertAlmostEqual(sum(result["weights"].values()), 1.0, places=5)
        self.assertGreaterEqual(result["test_metrics"]["accuracy"], 0.9)


FULL_TEXT_PARAMS = {
    "binary": True,
    "ngram_high": 3,
    "min_df": 1,
    "n_estimators": 20,
    "max_depth": 2,
    "learning_rate": 0.3,
    "n_jobs": 1,
}
# Only the speaker differs between the classes.
FULL_TEXTS = ["I have ADHD today", "I have ADHD now"] * 10 + ["they have ADHD today", "we have ADHD now", "you have ADHD today", "you have ADHD now"] * 5
FULL_LABELS = [1] * 20 + [0] * 20


class FullTextTests(unittest.TestCase):
    """The models trained on full comments, which the demo uses."""

    @classmethod
    def setUpClass(cls):
        vectorizer, model = fit_classical(FULL_TEXTS, FULL_LABELS, "xgboost", FULL_TEXT_PARAMS)
        cls.bundle = {"vectorizer": vectorizer, "model": model, "model_name": "xgboost", "text_mode": "full", "version": "full-test"}

    def test_cleaning_keeps_every_word(self):
        cleaned = clean_full_text("I have ADHD &amp; take <b>Adderall</b>. https://example.com")
        self.assertEqual(cleaned, "I have ADHD & take Adderall .")

    def test_first_person_is_told_apart_from_other_people(self):
        self.assertIn("i have adhd", self.bundle["vectorizer"].get_feature_names_out())
        self.assertEqual(predict_screening(self.bundle, "I have ADHD.")["predicted_label"], 1)
        self.assertEqual(predict_screening(self.bundle, "They have ADHD.")["predicted_label"], 0)

    def test_xgboost_explanation_adds_up_to_the_score(self):
        from xgboost import DMatrix

        text = "I have ADHD"
        row = self.bundle["vectorizer"].transform([text])
        booster = self.bundle["model"].get_booster()
        start = booster.predict(DMatrix(row), pred_contribs=True)[0][-1]
        total = booster.predict(DMatrix(row), output_margin=True)[0]
        explained = sum(item["weight"] for item in explain_shap(self.bundle, text))
        self.assertAlmostEqual(start + explained, total, delta=0.06)

    def test_edited_copy_of_a_test_comment_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, split = Path(tmp) / "data.csv", Path(tmp) / "split.json"
            raw = [f"Comment number {i}, about my Adderall!" for i in range(40)]
            # The stored processed_text differs from anything the demo can rebuild, as in the real dataset.
            pd.DataFrame({"text_raw": raw, "processed_text": [f"stored{i}" for i in range(40)], "label": [0, 1] * 20}).to_csv(data, index=False)
            payload = save_frozen_split(load_labeled_frame(data), data, split)
            hashes = heldout_hashes(data, split)
            held, trained = raw[payload["test_indices"][0]], raw[payload["train_indices"][0]]
            self.assertIn(comment_fingerprint("  " + held.upper().replace(",", "")), hashes)
            self.assertNotIn(comment_fingerprint(trained), hashes)

    def test_table_of_all_models_uses_the_deployed_score_and_the_ensemble_weights(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            joblib.dump(make_pipeline(self.bundle["vectorizer"], self.bundle["model"]), folder / "xgboost.joblib")
            logistic = make_pipeline(self.bundle["vectorizer"], LogisticRegression()).fit(FULL_TEXTS, FULL_LABELS)
            joblib.dump(logistic, folder / "logistic.joblib")
            summary = {"ensemble": {"weights": {"xgboost": 0.25, "logistic": 0.75}}, "test": {"xgboost": {"accuracy": 0.9}}}
            (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            text = "I have ADHD"
            main = {**predict_screening(self.bundle, text), "proba_adhd": 0.2}
            rows = {row["name"]: row for row in score_all_models(text, main, folder, folder)}
            self.assertEqual(rows["XGBoost"]["proba_adhd"], 0.2)
            self.assertEqual(rows["XGBoost"]["test_accuracy"], 0.9)
            expected = 0.25 * 0.2 + 0.75 * logistic.predict_proba([text])[0, 1]
            self.assertAlmostEqual(rows["Ensemble"]["proba_adhd"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
