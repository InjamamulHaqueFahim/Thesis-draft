"""Local screening app with researcher-reviewed feedback."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for

from optimization.config import (
    DATA_PATH,
    DEMO_MODELS_DIR,
    DEMO_RESULTS_DIR,
    HITL_DB_PATH,
    MODEL_NAMES,
    SPLIT_PATH,
    admin_password,
    ensure_dirs,
)
from optimization.data import comment_fingerprint, heldout_hashes, text_sha256
from optimization.hitl_db import (
    add_feedback,
    add_prediction,
    feedback_counts,
    init_db,
    list_feedback,
    list_versions,
    review_feedback,
)
from optimization.hitl_retrain import retrain_from_approved
from optimization.serving import (
    add_bar_widths,
    explain_lime,
    explain_shap,
    load_screening_bundle,
    predict_screening,
    score_all_models,
)

# The models judge the comment, not the person who wrote it, and the wording on every page should say so.
LABELS = {0: "Not ADHD-related", 1: "ADHD-related"}


def create_app(extra_config: dict | None = None) -> Flask:
    ensure_dirs()
    app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent / "templates"))
    app.config.update(
        SECRET_KEY="adhd-thesis-local-demo",
        HITL_DB=str(HITL_DB_PATH),
        SPLIT_PATH=str(SPLIT_PATH),
        DATA_PATH=str(DATA_PATH),
        MODELS_DIR=str(DEMO_MODELS_DIR),
        RESULTS_DIR=str(DEMO_RESULTS_DIR),
        MAX_CONTENT_LENGTH=1_000_000,
    )
    if extra_config:
        app.config.update(extra_config)
    init_db(Path(app.config["HITL_DB"]))

    def db_path() -> Path:
        return Path(app.config["HITL_DB"])

    def bundle():
        if app.config.get("BUNDLE") is not None:
            return app.config["BUNDLE"]
        return load_screening_bundle(Path(app.config["MODELS_DIR"]))

    def blocked_hashes() -> set[str]:
        if "BLOCKED_HASHES" in app.config:
            return set(app.config["BLOCKED_HASHES"])
        return heldout_hashes(Path(app.config["DATA_PATH"]), Path(app.config["SPLIT_PATH"]))

    def admin_required() -> bool:
        return bool(session.get("admin"))

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/screen")
    def screen():
        raw_text = (request.form.get("text") or "").strip()
        if len(raw_text) > 4000:
            flash("Please keep the comment under 4000 characters.")
            return redirect(url_for("index"))
        try:
            current = bundle()
            prediction = predict_screening(current, raw_text)
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("index"))
        except FileNotFoundError as exc:
            flash(str(exc))
            return redirect(url_for("index"))

        digest = text_sha256(prediction["processed_text"])
        blocked = bool({digest, comment_fingerprint(raw_text)} & blocked_hashes())
        prediction_id = add_prediction(
            raw_text=raw_text,
            processed_text=prediction["processed_text"],
            processed_sha256=digest,
            predicted_label=prediction["predicted_label"],
            confidence=prediction["confidence"],
            proba_adhd=prediction["proba_adhd"],
            model_version=prediction["model_version"],
            blocked_from_training=blocked,
            db_path=db_path(),
        )
        shap_rows = lime_rows = None  # None means the explanation failed. An empty list means no word matters.
        try:
            shap_rows = add_bar_widths(explain_shap(current, prediction["model_text"]), full_bar_at_least=0.5)  # log-odds
        except Exception as exc:
            app.logger.warning("SHAP explanation failed: %s", exc)
        try:
            lime_rows = add_bar_widths(explain_lime(current, raw_text), full_bar_at_least=0.05)  # probability
        except Exception as exc:
            app.logger.warning("LIME explanation failed: %s", exc)
        all_models = []
        if not app.config.get("DISABLE_TRANSFORMER"):
            try:
                all_models = score_all_models(
                    raw_text, prediction, Path(app.config["MODELS_DIR"]), Path(app.config["RESULTS_DIR"])
                )
            except Exception as exc:
                app.logger.warning("Scoring with all models failed: %s", exc)
        return render_template(
            "result.html",
            raw_text=raw_text,
            prediction=prediction,
            prediction_id=prediction_id,
            blocked=blocked,
            shap_rows=shap_rows,
            lime_rows=lime_rows,
            all_models=all_models,
            labels=LABELS,
            model_names=MODEL_NAMES,
        )

    @app.post("/feedback")
    def feedback():
        agreement = request.form.get("agreement")
        comment = (request.form.get("comment") or "").strip()[:2000]
        suggested = request.form.get("suggested_label")
        try:
            prediction_id = int(request.form.get("prediction_id", ""))
        except ValueError:
            flash("The prediction could not be found.")
            return redirect(url_for("index"))
        if agreement not in {"agree", "disagree"}:
            flash("Choose whether you agree or disagree with the prediction.")
            return redirect(url_for("index"))
        suggested_label = None
        if suggested in {"0", "1"}:
            suggested_label = int(suggested)
        elif agreement == "agree":
            flash("Choose the label you are confirming.")
            return redirect(url_for("index"))
        try:
            add_feedback(prediction_id, agreement, suggested_label, comment, db_path())
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("index"))
        return render_template("thanks.html", agreement=agreement)

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        if request.method == "POST":
            if request.form.get("password") == admin_password():
                session["admin"] = True
                return redirect(url_for("admin"))
            flash("Incorrect researcher password.")
        return render_template("admin_login.html")

    @app.get("/admin/logout")
    def admin_logout():
        session.clear()
        return redirect(url_for("index"))

    @app.get("/admin")
    def admin():
        if not admin_required():
            return redirect(url_for("admin_login"))
        history_path = Path(app.config["RESULTS_DIR"]) / "hitl_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        summary_path = Path(app.config["RESULTS_DIR"]) / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        registry_path = Path(app.config["MODELS_DIR"]) / "registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
        return render_template(
            "admin.html",
            rows=list_feedback(db_path()),
            counts=feedback_counts(db_path()),
            versions=list_versions(db_path()),
            history=history,
            summary=summary,
            registry=registry,
            labels=LABELS,
            model_names=MODEL_NAMES,
        )

    @app.post("/admin/feedback/<int:feedback_id>")
    def admin_review(feedback_id: int):
        if not admin_required():
            return redirect(url_for("admin_login"))
        decision = request.form.get("decision")
        note = (request.form.get("note") or "").strip()[:1000]
        label_raw = request.form.get("training_label")
        label = int(label_raw) if label_raw in {"0", "1"} else None
        try:
            review_feedback(feedback_id, decision, label, note, db_path())
            flash("Review saved. The sample is not used for training until this approval, and only on the next retrain.")
        except ValueError as exc:
            flash(str(exc))
        return redirect(url_for("admin"))

    @app.post("/admin/retrain")
    def admin_retrain():
        if not admin_required():
            return redirect(url_for("admin_login"))
        try:
            result = retrain_from_approved(
                data_path=Path(app.config["DATA_PATH"]),
                split_path=Path(app.config["SPLIT_PATH"]),
                db_path=db_path(),
                models_dir=Path(app.config["MODELS_DIR"]),
                results_dir=Path(app.config["RESULTS_DIR"]),
            )
            before, after = result["metrics_before"]["accuracy"], result["metrics_after"]["accuracy"]
            msg = (
                f"Retrained {result['version']} with {result['n_feedback_samples']} approved comment(s). "
                f"Test accuracy {before:.1%} -> {after:.1%}."
            )
            if result.get("n_skipped_blocked"):
                msg += f" Skipped {result['n_skipped_blocked']} blocked val/test sample(s)."
            flash(msg)
        except RuntimeError as exc:
            flash(str(exc))
        return redirect(url_for("admin"))

    @app.get("/admin/export.csv")
    def admin_export():
        if not admin_required():
            return redirect(url_for("admin_login"))
        rows = list_feedback(db_path(), limit=100000)
        buffer = io.StringIO()
        fieldnames = [
            "id",
            "status",
            "agreement",
            "user_suggested_label",
            "training_label",
            "predicted_label",
            "comment",
            "reviewer_note",
            "blocked_from_training",
            "model_version",
            "raw_text",
            "processed_text",
        ]
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return send_file(
            io.BytesIO(buffer.getvalue().encode("utf-8")),
            mimetype="text/csv",
            as_attachment=True,
            download_name="hitl_feedback.csv",
        )

    @app.get("/artifacts/<path:name>")
    def artifacts(name: str):
        if not admin_required():
            return redirect(url_for("admin_login"))
        root = Path(app.config["RESULTS_DIR"]).resolve()
        path = (root / name).resolve()
        if path.suffix.lower() not in {".png", ".csv", ".json"} or root not in path.parents:
            return ("Not found", 404)
        if not path.exists():
            return ("Not found", 404)
        return send_file(path)

    return app


def warm_up(app: Flask) -> None:
    """Load every model before the first visitor, so the first comment is as fast as the others."""
    try:
        bundle = load_screening_bundle(Path(app.config["MODELS_DIR"]))
        sample = "I am checking that every model is ready."
        score_all_models(sample, predict_screening(bundle, sample), Path(app.config["MODELS_DIR"]), Path(app.config["RESULTS_DIR"]))
        explain_lime(bundle, sample)
        heldout_hashes(Path(app.config["DATA_PATH"]), Path(app.config["SPLIT_PATH"]))
    except Exception as exc:
        app.logger.warning("Some models could not be loaded: %s", exc)


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print("Loading the models. This takes 15 to 60 seconds...", flush=True)
    warm_up(app)
    print(f"\nReady. Open http://127.0.0.1:{port} in your browser.")
    print(f"Researcher dashboard: http://127.0.0.1:{port}/admin")
    print("Dashboard password: the ADHD_ADMIN_PASSWORD environment variable, or 'researcher'.")
    print("Close this window to stop the demo.\n", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
