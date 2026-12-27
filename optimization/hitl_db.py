"""SQLite store for predictions and researcher-reviewed feedback."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from optimization.config import HITL_DB_PATH
from optimization.data import comment_fingerprint


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def connect(db_path: Path | None = None):
    path = Path(db_path) if db_path is not None else HITL_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                raw_text TEXT NOT NULL,
                processed_text TEXT NOT NULL,
                processed_sha256 TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                confidence REAL NOT NULL,
                proba_adhd REAL NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                blocked_from_training INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY,
                prediction_id INTEGER NOT NULL UNIQUE,
                agreement TEXT NOT NULL CHECK(agreement IN ('agree', 'disagree')),
                user_suggested_label INTEGER,
                comment TEXT,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'approved', 'rejected')),
                training_label INTEGER,
                reviewer_note TEXT,
                reviewed_at TEXT,
                created_at TEXT NOT NULL,
                last_used_version TEXT,
                FOREIGN KEY(prediction_id) REFERENCES predictions(id)
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                version TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                parent_version TEXT,
                feedback_dataset TEXT,
                n_feedback_samples INTEGER NOT NULL DEFAULT 0,
                metrics_before TEXT NOT NULL,
                metrics_after TEXT NOT NULL,
                created_at TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0
            );
            """
        )


def add_prediction(
    raw_text: str,
    processed_text: str,
    processed_sha256: str,
    predicted_label: int,
    confidence: float,
    proba_adhd: float,
    model_version: str,
    blocked_from_training: bool,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                raw_text, processed_text, processed_sha256, predicted_label,
                confidence, proba_adhd, model_version, created_at, blocked_from_training
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                raw_text,
                processed_text,
                processed_sha256,
                int(predicted_label),
                float(confidence),
                float(proba_adhd),
                model_version,
                utc_now(),
                int(blocked_from_training),
            ),
        )
        return int(cursor.lastrowid)


def add_feedback(
    prediction_id: int,
    agreement: str,
    user_suggested_label: int | None,
    comment: str,
    db_path: Path | None = None,
) -> int:
    """Store a suggestion. Status stays pending until a researcher reviews it."""
    if agreement not in {"agree", "disagree"}:
        raise ValueError("agreement must be agree or disagree")
    init_db(db_path)
    with connect(db_path) as conn:
        existing = conn.execute(
            "SELECT id, status FROM feedback WHERE prediction_id = ?",
            (prediction_id,),
        ).fetchone()
        if existing and existing["status"] != "pending":
            raise ValueError("This prediction has already been reviewed")
        if existing:
            conn.execute(
                """
                UPDATE feedback
                SET agreement = ?, user_suggested_label = ?, comment = ?, created_at = ?
                WHERE id = ?
                """,
                (agreement, user_suggested_label, comment, utc_now(), existing["id"]),
            )
            return int(existing["id"])
        cursor = conn.execute(
            """
            INSERT INTO feedback (
                prediction_id, agreement, user_suggested_label, comment, status, created_at
            ) VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (prediction_id, agreement, user_suggested_label, comment, utc_now()),
        )
        return int(cursor.lastrowid)


def review_feedback(
    feedback_id: int,
    decision: str,
    training_label: int | None,
    reviewer_note: str,
    db_path: Path | None = None,
) -> None:
    """Approve only with an explicit label. Rejection clears any training label."""
    if decision not in {"approved", "rejected"}:
        raise ValueError("decision must be approved or rejected")
    if decision == "approved" and training_label not in (0, 1):
        raise ValueError("Approval requires an explicit Control (0) or ADHD (1) label")
    label = int(training_label) if decision == "approved" else None
    with connect(db_path) as conn:
        updated = conn.execute(
            """
            UPDATE feedback
            SET status = ?, training_label = ?, reviewer_note = ?, reviewed_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (decision, label, reviewer_note, utc_now(), feedback_id),
        )
        if updated.rowcount != 1:
            raise ValueError("Feedback is missing or already reviewed")


def list_feedback(db_path: Path | None = None, limit: int = 200) -> list[dict]:
    init_db(db_path)
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.*, p.raw_text, p.processed_text, p.processed_sha256,
                   p.predicted_label, p.confidence, p.model_version, p.blocked_from_training
            FROM feedback f
            JOIN predictions p ON p.id = f.prediction_id
            ORDER BY f.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def feedback_counts(db_path: Path | None = None) -> dict:
    init_db(db_path)
    with connect(db_path) as conn:
        rows = conn.execute("SELECT status, COUNT(*) AS n FROM feedback GROUP BY status").fetchall()
    counts = {"pending": 0, "approved": 0, "rejected": 0}
    for row in rows:
        counts[row["status"]] = int(row["n"])
    return counts


def approved_training_rows(db_path: Path | None, blocked_hashes: set[str]) -> dict:
    """Return approved labels that do not collide with validation or test text."""
    init_db(db_path)
    used = []
    skipped = []
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.id AS feedback_id, f.training_label, p.raw_text, p.processed_text, p.processed_sha256
            FROM feedback f
            JOIN predictions p ON p.id = f.prediction_id
            WHERE f.status = 'approved' AND f.training_label IS NOT NULL
            ORDER BY f.id
            """
        ).fetchall()
    for row in rows:
        record = {
            "feedback_id": int(row["feedback_id"]),
            "raw_text": row["raw_text"],
            "processed_text": row["processed_text"],
            "label": int(row["training_label"]),
        }
        if row["processed_sha256"] in blocked_hashes or comment_fingerprint(row["raw_text"]) in blocked_hashes:
            skipped.append(record)
            continue
        used.append(record)
    # Later approvals override earlier ones for the same comment.
    deduped = {comment_fingerprint(row["raw_text"]): row for row in used}
    return {"rows": list(deduped.values()), "skipped_blocked": skipped}


def mark_feedback_used(feedback_ids: list[int], version: str, db_path: Path | None = None) -> None:
    if not feedback_ids:
        return
    with connect(db_path) as conn:
        conn.executemany(
            "UPDATE feedback SET last_used_version = ? WHERE id = ?",
            [(version, feedback_id) for feedback_id in feedback_ids],
        )


def record_version(
    version: str,
    model_name: str,
    artifact_path: str,
    parent_version: str | None,
    feedback_dataset: str,
    n_feedback_samples: int,
    metrics_before: str,
    metrics_after: str,
    db_path: Path | None = None,
) -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("UPDATE model_versions SET is_active = 0")
        conn.execute(
            """
            INSERT INTO model_versions (
                version, model_name, artifact_path, parent_version, feedback_dataset,
                n_feedback_samples, metrics_before, metrics_after, created_at, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                version,
                model_name,
                artifact_path,
                parent_version,
                feedback_dataset,
                n_feedback_samples,
                metrics_before,
                metrics_after,
                utc_now(),
            ),
        )


def list_versions(db_path: Path | None = None) -> list[dict]:
    init_db(db_path)
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM model_versions ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]
