"""Utility helpers for the multi-LLM framework."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, List, Sequence


_STOPWORDS = {
    "about",
    "after",
    "also",
    "because",
    "before",
    "being",
    "between",
    "from",
    "have",
    "into",
    "over",
    "that",
    "their",
    "there",
    "these",
    "they",
    "using",
    "until",
    "which",
    "while",
    "with",
    "would",
    "could",
    "should",
    "this",
    "will",
    "your",
    "through",
    "those",
    "where",
    "whenever",
    "within",
    "without",
    "under",
    "upon",
    "most",
    "more",
    "much",
    "many",
    "some",
    "such",
    "than",
    "then",
    "ever",
    "even",
    "when",
    "what",
    "each",
    "once",
    "like",
    "just",
    "were",
    "been",
    "also",
    "into",
    "onto",
    "otherwise",
}


def unique_preserve_order(items: Sequence[str]) -> List[str]:
    """Return unique items while preserving their original order."""

    seen = set()
    ordered: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def normalize_whitespace(text: str) -> str:
    """Collapse duplicate whitespace for cleaner rendering."""

    return re.sub(r"\s+", " ", text).strip()


def extract_keywords(text: str, limit: int = 6) -> List[str]:
    """Extract simple keyword candidates from text."""

    tokens = re.findall(r"[A-Za-z0-9\-]+", text.lower())
    filtered = [token for token in tokens if len(token) > 3 and token not in _STOPWORDS]
    if not filtered:
        return []
    counts = Counter(filtered)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    keywords = [word for word, _ in ranked[:limit]]
    return keywords


def join_with_and(items: Iterable[str]) -> str:
    """Return an English list string joined with commas and a final 'and'."""

    items_list = [item for item in items if item]
    if not items_list:
        return ""
    if len(items_list) == 1:
        return items_list[0]
    if len(items_list) == 2:
        return f"{items_list[0]} and {items_list[1]}"
    return ", ".join(items_list[:-1]) + f", and {items_list[-1]}"
