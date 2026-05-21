"""Text cleaning utilities for customer feedback."""

from __future__ import annotations

import re


_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_REPEATED_PUNCTUATION_RE = re.compile(r"([!?.,])\1+")


def clean_review_text(text: str) -> str:
    """Clean a single review text.

    The function keeps the cleaning conservative. It avoids aggressive stemming or
    lemmatisation because those choices should be tested in notebooks first.

    Args:
        text: Raw review text.

    Returns:
        Cleaned review text.

    Raises:
        TypeError: If text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    cleaned = text.strip().lower()
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _REPEATED_PUNCTUATION_RE.sub(r"\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)

    return cleaned.strip()
