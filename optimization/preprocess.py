"""Clean raw comments the same way the labeled processed_text column was built."""

from __future__ import annotations

import html
import re
import string

LEAKAGE_PHRASES = (
    "attention deficit",
    "mental illness",
    "mental disorder",
    "hyperactivity",
    "psychiatrist",
    "psychologist",
    "diagnosed",
    "diagnosis",
    "adhd",
    "doctor",
)

NATURAL_LEAKAGE_TERMS = (
    "attention deficit",
    "mental illness",
    "mental disorder",
    "hyperactivity",
    "psychiatrist",
    "psychologist",
    "diagnosed",
    "diagnosis",
    "adhd",
    "adderall",
    "adderol",
    "addy",
    "ritalin",
    "concerta",
    "vyvanse",
    "strattera",
    "dexedrine",
    "methylphenidate",
    "amphetamine",
)

_NATURAL_LEAK_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in NATURAL_LEAKAGE_TERMS) + r")\b",
    re.IGNORECASE,
)

try:
    import contractions

    def _expand(text: str) -> str:
        return contractions.fix(text)

except Exception:  # pragma: no cover - optional dependency

    def _expand(text: str) -> str:
        return text


def _stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        return set(ENGLISH_STOP_WORDS)


STOPWORDS = _stopwords()


def preprocess_text(text: str) -> str:
    """Lowercase, strip markup and leakage phrases, drop stopwords."""
    if text is None:
        return ""
    cleaned = _expand(html.unescape(str(text)))
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = re.sub(r"http\S+|www\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"\d+", " ", cleaned)
    cleaned = cleaned.translate(str.maketrans("", "", string.punctuation))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    for phrase in LEAKAGE_PHRASES:
        cleaned = cleaned.replace(phrase, " ")
    tokens = [tok for tok in cleaned.split() if tok not in STOPWORDS and len(tok) > 1]
    return re.sub(r"\s+", " ", " ".join(tokens)).strip()


def clean_natural_text(text: str) -> str:
    """Strip markup, URLs, mentions, and ADHD/medication leakage terms while keeping natural grammar."""
    if text is None:
        return ""
    cleaned = _expand(html.unescape(str(text)))
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = re.sub(r"http\S+|www\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)
    cleaned = _NATURAL_LEAK_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_full_text(text: str) -> str:
    """Strip markup, URLs and mentions only. Keeps every word, including ADHD and medicine names."""
    if text is None:
        return ""
    cleaned = _expand(html.unescape(str(text)))
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = re.sub(r"http\S+|www\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()
