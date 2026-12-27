"""Load the labeled dataset and create the frozen train, validation, and test split."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from optimization.config import (
    DATA_PATH,
    RANDOM_STATE,
    SPLIT_PATH,
    TEST_SIZE,
    VAL_SIZE,
    ensure_dirs,
)
from optimization.preprocess import clean_full_text, clean_natural_text


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def comment_fingerprint(raw_text: str) -> str:
    """Hash of a comment that ignores case, spacing and punctuation."""
    return text_sha256(re.sub(r"\W+", " ", clean_full_text(str(raw_text).lower())).strip())


def load_labeled_frame(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DATA_PATH
    frame = pd.read_csv(path)
    if "processed_text" not in frame.columns or "label" not in frame.columns:
        raise ValueError(f"{path} must contain processed_text and label columns")
    frame = frame.dropna(subset=["processed_text", "label"]).copy()
    frame["processed_text"] = frame["processed_text"].astype(str).str.strip()
    frame = frame[frame["processed_text"].str.len() > 0]
    frame["label"] = frame["label"].astype(int)
    if set(frame["label"].unique()) - {0, 1}:
        raise ValueError("Labels must be binary 0 (Control) and 1 (ADHD)")
    if "text_raw" in frame.columns:
        natural = frame["text_raw"].map(clean_natural_text)
        frame["natural_text"] = np.where(natural.str.len() > 0, natural, frame["processed_text"])
        frame["full_text"] = frame["text_raw"].map(clean_full_text)
    else:
        frame["natural_text"] = frame["processed_text"]
        frame["full_text"] = frame["processed_text"]
    return frame.reset_index(drop=True)


def make_split(
    labels: np.ndarray,
    seed: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
) -> dict[str, np.ndarray]:
    """Stratified 70/15/15 split when test_size and val_size are both 0.15."""
    indices = np.arange(len(labels))
    trainval, test = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        trainval,
        test_size=relative_val,
        stratify=labels[trainval],
        random_state=seed,
    )
    parts = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    seen = set()
    for name, idx in parts.items():
        if len(set(labels[idx])) < 2:
            raise RuntimeError(f"{name} split is missing a class")
        overlap = seen.intersection(idx.tolist())
        if overlap:
            raise RuntimeError(f"Split overlap detected in {name}")
        seen.update(idx.tolist())
    if len(seen) != len(labels):
        raise RuntimeError("Split does not cover every row")
    return parts


def save_frozen_split(frame: pd.DataFrame, data_path: Path, split_path: Path = SPLIT_PATH) -> dict:
    ensure_dirs()
    parts = make_split(frame["label"].to_numpy())
    payload = {
        "data_path": str(data_path),
        "data_sha256": file_sha256(data_path),
        "seed": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "n_rows": int(len(frame)),
        "train_indices": [int(i) for i in parts["train"]],
        "val_indices": [int(i) for i in parts["val"]],
        "test_indices": [int(i) for i in parts["test"]],
        "val_text_sha256": [text_sha256(frame.at[i, "processed_text"]) for i in parts["val"]],
        "test_text_sha256": [text_sha256(frame.at[i, "processed_text"]) for i in parts["test"]],
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_frozen_split(data_path: Path = DATA_PATH, split_path: Path = SPLIT_PATH) -> dict:
    """Reuse the frozen split when the dataset file is unchanged. Create it once."""
    if not split_path.exists():
        frame = load_labeled_frame(data_path)
        return save_frozen_split(frame, data_path, split_path)
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    current = file_sha256(data_path)
    if payload.get("data_sha256") != current:
        raise RuntimeError(
            "The labeled dataset changed after the frozen split was created. "
            f"Delete {split_path} only if you intend to start a new experiment."
        )
    return payload


def slice_frame(frame: pd.DataFrame, indices: list[int], column: str = "processed_text") -> tuple[np.ndarray, np.ndarray]:
    part = frame.iloc[list(indices)]
    col = column if column in part.columns else "processed_text"
    texts = part[col].to_numpy()
    labels = part["label"].to_numpy().astype(int)
    return texts, labels


@lru_cache(maxsize=2)
def heldout_hashes(data_path: Path, split_path: Path) -> frozenset[str]:
    """Hashes of every validation and test comment. Text that matches one must never be used for training.

    The split file holds hashes of the stored processed_text, which cannot be rebuilt exactly from a typed comment.
    Fingerprints of the original comments are therefore added.
    """
    if not Path(split_path).exists():
        return frozenset()
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    hashes = set(split.get("val_text_sha256", [])) | set(split.get("test_text_sha256", []))
    if Path(data_path).exists():
        frame = load_labeled_frame(data_path)
        column = "text_raw" if "text_raw" in frame.columns else "processed_text"
        rows = split["val_indices"] + split["test_indices"]
        hashes |= {comment_fingerprint(text) for text in frame[column].iloc[rows]}
    return frozenset(hashes)
