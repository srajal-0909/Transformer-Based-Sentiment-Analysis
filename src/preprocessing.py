import html
import re
from typing import Iterable

import numpy as np

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """
    Normalize raw social/review text for BERT tokenization while preserving
    sentiment-bearing words, punctuation, and emphasis.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    text = html.unescape(text)
    text = URL_RE.sub("http", text)
    text = MENTION_RE.sub("@user", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = REPEAT_CHAR_RE.sub(r"\1\1\1", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def preprocess_corpus(texts: Iterable[str]) -> list[str]:
    """Apply clean_text across an iterable of raw strings."""
    return [clean_text(t) for t in texts]


def compute_tokenization_stats(
    texts: list[str],
    tokenizer,
    max_length: int,
) -> dict[str, float]:
    """
    Inspect token length distribution, truncation rate, and unknown-token rate
    on preprocessed texts before training.
    """
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )
    lengths = np.array([len(ids) for ids in encoded["input_ids"]], dtype=int)
    unk_id = tokenizer.unk_token_id
    total_tokens = int(lengths.sum())
    unk_count = (
        sum(ids.count(unk_id) for ids in encoded["input_ids"])
        if unk_id is not None
        else 0
    )

    return {
        "num_samples": int(len(lengths)),
        "mean_tokens": round(float(lengths.mean()), 2),
        "p95_tokens": round(float(np.percentile(lengths, 95)), 2),
        "max_tokens": int(lengths.max()),
        "truncation_rate_pct": round(float(100.0 * np.mean(lengths > max_length)), 3),
        "unk_rate_pct": round(float(100.0 * unk_count / max(1, total_tokens)), 4),
    }
