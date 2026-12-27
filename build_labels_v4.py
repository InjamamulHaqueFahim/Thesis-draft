"""Build the v4.0 dataset from the raw r/ADHD files. Rules: optimization/labeling.py

Example (about 90 seconds):
    python build_labels_v4.py --comments "D:/data/ADHD-comment.csv" --posts "D:/data/ADHD.csv"

Writes data/labels_v4.csv, data/labels_v4_report.json and data/labels_v4_check.csv.
The v3.0 files are not touched.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from optimization.labeling import CRITERIA_VERSION, label_text

ROOT = Path(__file__).resolve().parent
SEED = 42
MIN_WORDS = 10
COLUMNS = ["body", "id", "created_utc"]
# Two quick passes over millions of rows: a cheap keyword check, then the patterns. label_text() makes the real decision.
MENTIONS = r"(?i)ad/?hd|a\.d\.h\.d|(?-i:\bADD\b)|\bhave add\b|\bdont have add\b|neuro-?typical|(?-i:\bNT\b)"
CANDIDATE = (
    r"(?i)\bi(?:['’]ve| have)\b[^.!?\n]*\b(?:ad/?hd|add|a\.d\.h\.d)\b"
    r"|\bi\b[^.!?\n]*\b(?:don['’]?t|not)\b[^.!?\n]*\b(?:ad/?hd|add|a\.d\.h\.d)\b"
    r"|\bnon[- ]?ad(?:hd|d)\b|\bneuro-?typical\b|(?-i:\bNT\b)|\b(?:without|not have) (?:adhd|add)\b"
    r"|\bi (?:do not|don['’]?t)(?: have it\b| ?[.,!)]|$)"
)


def _filter(batch: pa.RecordBatch) -> pa.RecordBatch:
    for pattern in (MENTIONS, CANDIDATE):
        batch = batch.filter(pc.fill_null(pc.match_substring_regex(batch.column("body"), pattern), False))
    return batch


def read_comments(path: Path) -> tuple[pd.DataFrame, int]:
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=1 << 25),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(include_columns=COLUMNS, column_types={c: pa.string() for c in COLUMNS}),
    )
    total, kept = 0, []
    with ThreadPoolExecutor(4) as pool:
        jobs = []
        for batch in reader:
            total += batch.num_rows
            jobs.append(pool.submit(_filter, batch))
        kept = [job.result() for job in jobs]
    return pa.Table.from_batches(kept).to_pandas().assign(kind="comment"), total


def read_posts(path: Path) -> tuple[pd.DataFrame, int]:
    # The posts file has stray carriage returns inside fields, so only "\n" may end a row.
    frame = pd.read_csv(
        path, usecols=["title", "selftext", "id", "created_utc"], dtype=str, keep_default_na=False,
        lineterminator="\n", on_bad_lines="skip",
    )
    frame = frame[frame["created_utc"].str.fullmatch(r"\d{9,11}(\.0)?") & ~frame["selftext"].isin(["", "[removed]", "[deleted]"])]
    frame = frame.assign(body=frame["title"].str.rstrip() + ".\n" + frame["selftext"])[COLUMNS]
    batch = pa.RecordBatch.from_pandas(frame, preserve_index=False)
    return _filter(batch).to_pandas().assign(kind="post"), len(frame)


def _label(row: tuple) -> dict | None:
    result = label_text(row[0])
    return None if result is None else {"source_id": row[1], "created_utc": row[2], "kind": row[3], **result}


def shortcut_features(frame: pd.DataFrame) -> np.ndarray:
    """Things that could give the class away without any ADHD language: length, sentences removed, pronouns."""
    words = frame["text"].str.split().str.len()

    def rate(pattern: str) -> np.ndarray:
        return (frame["text"].str.count(pattern, flags=re.I) / words).to_numpy()

    return np.column_stack(
        [
            np.log(words),
            frame["n_removed"],
            frame["n_removed"] / frame["n_sentences"],
            rate(r"\b(?:i|i'\w+|me|my|mine|myself)\b"),
            rate(r"\b(?:you|your|you're)\b"),
            rate(r"\b(?:they|them|their)\b"),
            rate(r"\b(?:we|us|our)\b"),
        ]
    )


def match_classes(frame: pd.DataFrame, window: int = 2, at_least: int = 60) -> pd.DataFrame:
    """Give every Control text one ADHD text of the same type, from about the same month, with the same shortcut score."""
    features = shortcut_features(frame)
    labels = frame["label"].to_numpy()
    score = (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        .fit(features, labels)
        .decision_function(features)
    )
    length = StandardScaler().fit_transform(features[:, :1])[:, 0]
    month = pd.PeriodIndex(frame["month"], freq="M").astype("int64").to_numpy()
    kind = frame["kind"].to_numpy()
    free = labels == 1
    keep = []
    for control in np.random.default_rng(SEED).permutation(np.flatnonzero(labels == 0)):
        pool = np.flatnonzero(free & (kind == kind[control]))
        gap = np.abs(month[pool] - month[control])
        pool = pool[gap <= max(window, np.sort(gap)[min(at_least, len(gap) - 1)])]
        best = pool[np.argmin(np.abs(score[pool] - score[control]) + 0.25 * np.abs(length[pool] - length[control]))]
        free[best] = False
        keep += [control, best]
    return frame.iloc[keep]


def _simple(text: pd.Series) -> pd.Series:
    return text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comments", type=Path, required=True, help="ADHD-comment.csv (body, id, created_utc)")
    parser.add_argument("--posts", type=Path, required=True, help="ADHD.csv (title, selftext, id, created_utc)")
    args = parser.parse_args()
    started = time.time()

    comments, n_comments = read_comments(args.comments)
    posts, n_posts = read_posts(args.posts)
    candidates = pd.concat([comments, posts]).drop_duplicates("id").sort_values("id")
    print(f"Read {n_comments:,} comments and {n_posts:,} posts; {len(candidates):,} candidates ({time.time() - started:.0f}s)", flush=True)

    rows = candidates[["body", "id", "created_utc", "kind"]].itertuples(index=False, name=None)
    with Pool() as pool:
        frame = pd.DataFrame([r for r in pool.imap(_label, rows, chunksize=200) if r])
    stated = frame["label"].value_counts().to_dict()

    # Repeated text usually means one person posting the same thing several times.
    frame["words"] = frame["text"].str.split().str.len()
    frame = frame[frame["words"] >= MIN_WORDS]
    frame = frame[~_simple(frame["text"]).duplicated()]
    said = _simple(frame["statement"])
    frame = frame[~(said.duplicated() & (said.str.split().str.len() >= 10))]
    frame["month"] = pd.to_datetime(frame["created_utc"].astype(float), unit="s").dt.strftime("%Y-%m")
    usable = frame["label"].value_counts().to_dict()

    data = match_classes(frame.reset_index(drop=True)).sort_values("source_id").reset_index(drop=True)
    data["criteria_version"] = CRITERIA_VERSION
    columns = ["source_id", "text", "label", "label_rule", "statement", "kind", "month", "words", "n_sentences", "n_removed", "criteria_version"]
    out = ROOT / "data"
    data[columns].to_csv(out / "labels_v4.csv", index=False)

    # A sheet for two people to confirm the labels by reading the statement.
    check = data.groupby("label", group_keys=False).sample(100, random_state=SEED).sample(frac=1, random_state=SEED)
    check = check[["source_id", "statement"]].assign(reader_1_has_adhd_yes_no="", reader_2_has_adhd_yes_no="")
    check.to_csv(out / "labels_v4_check.csv", index=False)

    report = {
        "criteria_version": CRITERIA_VERSION,
        "source": "r/ADHD comments and posts",
        "rows_read": {"comments": n_comments, "posts": n_posts},
        "clear_self_statements": {"adhd": stated.get(1, 0), "control": stated.get(0, 0)},
        "usable_after_removing_sentences": {"adhd": usable.get(1, 0), "control": usable.get(0, 0)},
        "final": {
            "adhd": int((data["label"] == 1).sum()),
            "control": int((data["label"] == 0).sum()),
            "by_rule": data["label_rule"].value_counts().to_dict(),
            "by_type": data["kind"].value_counts().to_dict(),
            "first_month": data["month"].min(),
            "last_month": data["month"].max(),
            "median_words": float(data["words"].median()),
        },
        "min_words": MIN_WORDS,
        "seed": SEED,
    }
    (out / "labels_v4_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote data/labels_v4.csv ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
