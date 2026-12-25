"""Recall-first span merging and subword BIO probability decoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from edge_pii_shield.schemas import EntitySpan, hash_text
from edge_pii_shield.taxonomy import get_default_taxonomy

# Multi-word entity types where two adjacent spans separated only by inline spaces/tabs
# should be coalesced into one contiguous span when source_text is available.
DEFAULT_ADJACENT_WHITESPACE_LABELS: frozenset[str] = frozenset(
    {"PERSON", "ADDRESS", "ORG", "MEDICAL"}
)


def _overlaps(a: EntitySpan, b: EntitySpan) -> bool:
    return a.start < b.end and b.start < a.end


def _is_inline_whitespace(gap: str) -> bool:
    return bool(gap) and all(ch in {" ", "\t"} for ch in gap)


def _combined_hash(
    prev: EntitySpan,
    curr: EntitySpan,
    new_start: int,
    new_end: int,
    source_text: str | None,
) -> str:
    if source_text is not None:
        return hash_text(source_text[new_start:new_end])
    if new_start == prev.start and new_end == prev.end:
        return prev.text_hash
    if new_start == curr.start and new_end == curr.end:
        return curr.text_hash
    return hash_text(f"{prev.text_hash}:{curr.text_hash}")


def merge_overlapping_spans(
    spans: Sequence[EntitySpan],
    *,
    priority_map: Mapping[str, int] | None = None,
    source_text: str | None = None,
    merge_adjacent: bool = True,
    adjacent_whitespace_labels: frozenset[str] = DEFAULT_ADJACENT_WHITESPACE_LABELS,
) -> list[EntitySpan]:
    """Merge overlapping and eligible adjacent spans using recall-first resolution.

    Resolution strategy:
    1. Cross-label conflicts are resolved first by sorting candidates by
       ``(priority desc, score desc, length desc, start asc, label asc)`` and
       rejecting any candidate that overlaps an accepted span of a *different* label.
       Same-label overlaps remain eligible to coalesce.
    2. Accepted spans are sorted by position and merged whenever two consecutive
       spans share the same label and overlap, directly touch (``curr.start == prev.end``),
       or (when ``source_text`` is supplied) are separated strictly by spaces/tabs
       for multi-word entity types (``PERSON``, ``ADDRESS``, ``ORG``, ``MEDICAL``).
    """
    if not spans:
        return []

    priorities = (
        priority_map if priority_map is not None else get_default_taxonomy().priority_map
    )

    ranked = sorted(
        spans,
        key=lambda s: (
            -priorities.get(s.label, 0),
            -s.score,
            -(s.end - s.start),
            s.start,
            s.label,
        ),
    )

    accepted: list[EntitySpan] = []
    for candidate in ranked:
        has_cross_label_conflict = any(
            existing.label != candidate.label and _overlaps(existing, candidate)
            for existing in accepted
        )
        if not has_cross_label_conflict:
            accepted.append(candidate)

    accepted.sort(key=lambda s: (s.start, s.end, s.label))

    merged: list[EntitySpan] = []
    for curr in accepted:
        if not merged:
            merged.append(curr)
            continue

        prev = merged[-1]
        can_merge = prev.label == curr.label and (
            curr.start < prev.end
            or (
                merge_adjacent
                and (
                    curr.start == prev.end
                    or (
                        source_text is not None
                        and curr.label in adjacent_whitespace_labels
                        and _is_inline_whitespace(source_text[prev.end : curr.start])
                    )
                )
            )
        )

        if not can_merge:
            merged.append(curr)
            continue

        new_start = prev.start
        new_end = max(prev.end, curr.end)
        new_score = max(prev.score, curr.score)
        new_source = prev.source if prev.score >= curr.score else curr.source
        new_hash = _combined_hash(prev, curr, new_start, new_end, source_text)

        merged[-1] = EntitySpan(
            start=new_start,
            end=new_end,
            label=prev.label,
            score=new_score,
            source=new_source,
            text_hash=new_hash,
        )

    return merged


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _parse_bio_tag(tag: str) -> tuple[str, str | None]:
    if tag == "O" or not tag:
        return ("O", None)
    if tag.startswith("B-") and len(tag) > 2:
        return ("B", tag[2:])
    if tag.startswith("I-") and len(tag) > 2:
        return ("I", tag[2:])
    raise ValueError(f"Unsupported BIO tag format: '{tag}'.")


def _trim_whitespace_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def bio_logits_to_spans(
    text: str,
    offset_mapping: Sequence[tuple[int, int]],
    probs: np.ndarray | Sequence[Sequence[float]],
    id2label: Mapping[int, str],
    threshold: float = 0.35,
    *,
    source: str = "onnx",
    is_logits: bool = False,
) -> list[EntitySpan]:
    """Convert subword BIO probabilities into character-level ``EntitySpan`` objects.

    Uses a recall-first decoding rule: for each non-special subword token, selects the
    highest-probability non-``O`` BIO tag and activates it whenever its probability is
    at least ``threshold`` (even if ``O`` has higher probability). Orphan ``I-`` tags
    are promoted to span starts so entities missed on their first subword are still
    recovered. Leading and trailing whitespace inside token offsets is trimmed.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")

    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D probs array, got shape {matrix.shape}.")
    if matrix.shape[0] != len(offset_mapping):
        raise ValueError(
            f"Sequence length mismatch: probs has {matrix.shape[0]} rows "
            f"but offset_mapping has {len(offset_mapping)} entries."
        )
    if matrix.shape[1] != len(id2label):
        raise ValueError(
            f"Label dimension mismatch: probs has {matrix.shape[1]} columns "
            f"but id2label has {len(id2label)} entries."
        )

    if len(offset_mapping) == 0 or not text:
        return []

    if is_logits:
        matrix = _softmax_rows(matrix)

    parsed_tags: list[tuple[str, str | None]] = []
    non_o_indices: list[int] = []
    for idx in range(len(id2label)):
        if idx not in id2label:
            raise ValueError(f"Missing label index {idx} in id2label mapping.")
        prefix, entity = _parse_bio_tag(id2label[idx])
        parsed_tags.append((prefix, entity))
        if prefix != "O":
            non_o_indices.append(idx)

    if not non_o_indices:
        return []

    non_o_arr = np.asarray(non_o_indices, dtype=np.intp)
    spans: list[EntitySpan] = []

    active_label: str | None = None
    active_start: int = 0
    active_end: int = 0
    active_scores: list[float] = []

    text_len = len(text)

    def flush() -> None:
        nonlocal active_label, active_start, active_end, active_scores
        if active_label is None:
            return
        start, end = _trim_whitespace_bounds(text, active_start, active_end)
        if end > start:
            mean_score = float(np.mean(active_scores))
            clamped_score = min(1.0, max(0.0, mean_score))
            spans.append(
                EntitySpan(
                    start=start,
                    end=end,
                    label=active_label,
                    score=clamped_score,
                    source=source,
                    text_hash=hash_text(text[start:end]),
                )
            )
        active_label = None
        active_start = 0
        active_end = 0
        active_scores = []

    for row_idx, (raw_start, raw_end) in enumerate(offset_mapping):
        tok_start = int(raw_start)
        tok_end = min(int(raw_end), text_len)

        # Special tokens (e.g., [CLS], [SEP], [PAD]) carry (0, 0) offsets and close active spans.
        if tok_end <= tok_start or tok_start < 0 or tok_start >= text_len:
            flush()
            continue

        row_non_o = matrix[row_idx, non_o_arr]
        local_best = int(np.argmax(row_non_o))
        best_prob = float(row_non_o[local_best])
        if best_prob < threshold:
            flush()
            continue

        best_idx = non_o_indices[local_best]
        prefix, entity = parsed_tags[best_idx]
        assert entity is not None

        if prefix == "I" and active_label == entity:
            active_end = max(active_end, tok_end)
            active_scores.append(best_prob)
        else:
            flush()
            active_label = entity
            active_start = tok_start
            active_end = tok_end
            active_scores = [best_prob]

    flush()
    spans.sort(key=lambda s: (s.start, s.end, s.label))
    return spans
