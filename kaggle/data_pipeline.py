"""Unified dataset adapters, BIO alignment, and leak-free grouped splitting.

This module has zero top-level PyTorch/transformers/datasets imports so all parsing,
alignment, and split logic can be verified in the lightweight local ``.venv``.
"""

from __future__ import annotations

import ast
import json
import logging
import random
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure local repository imports work when invoked as `python kaggle/<script>.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from edge_pii_shield.schemas import EntitySpan, hash_text  # noqa: E402
from edge_pii_shield.spans import merge_overlapping_spans  # noqa: E402
from edge_pii_shield.taxonomy import Taxonomy, get_default_taxonomy  # noqa: E402

logger = logging.getLogger(__name__)

_WS_COLLAPSE_RE = re.compile(r"\s+")

# Dataset-specific compound label names normalized *before* delegating to
# ``Taxonomy.normalize_label`` so Taxonomy remains the single canonical authority.
_DATASET_LABEL_HINTS: dict[str, str] = {
    "CREDIT_DEBIT_CARD": "CREDIT_CARD",
    "BANK_ROUTING_NUMBER": "ROUTING_NUMBER",
    "ACCOUNT_NUMBER": "ACCOUNT_NUM",
    "BANK_ACCOUNT_NUMBER": "BANK_ACCOUNT",
    "HEALTH_PLAN_BENEFICIARY_NUMBER": "HEALTH_PLAN",
    "PERSON_NAME": "FULL_NAME",
    "ORGANIZATION_NAME": "ORGANIZATION",
    "MEDICAL_DIAGNOSIS": "DIAGNOSIS",
    "PRESCRIPTION": "MEDICATION",
    "CREDITCARD": "CREDIT_CARD",
    "DRIVERSLICENSENUMBER": "DRIVER_LICENSE_NUMBER",
    "DRIVER_LICENSENUMBER": "DRIVER_LICENSE_NUMBER",
    "PASSPORTNUM": "PASSPORT_NUMBER",
    "SOCIALSECURITYNUMBER": "SSN",
    "PHONE_NUM_MOBILE": "MOBILE",
    "TELEPHONE_NUMBER": "PHONE_NUMBER",
    "POSTALCODE": "POSTAL_CODE",
    "STREET_ADDR": "STREET_ADDRESS",
    "HOME_ADDR": "HOME_ADDRESS",
    "SECRET_TOKEN": "ACCESS_TOKEN",
    "PRIVATEKEY": "PRIVATE_KEY",
    "AUTHKEY": "API_KEY",
}

_NEMOTRON_TEXT_KEYS = ("text", "source_text", "document", "content", "input", "prompt")
_NEMOTRON_ANN_KEYS = (
    "spans",
    "entities",
    "privacy_mask",
    "annotations",
    "labels",
    "pii_entities",
    "pii_spans",
)
_START_KEYS = ("start", "start_idx", "begin", "char_start", "start_offset")
_END_KEYS = ("end", "end_idx", "stop", "char_end", "end_offset")
_LABEL_KEYS = ("label", "entity_type", "type", "category", "tag", "pii_type", "entity")
_SPAN_TEXT_KEYS = ("text", "value", "entity_text", "span_text", "substring")
_GROUP_KEYS = ("split_group", "template_id", "group_id", "document_id")


@dataclass(frozen=True)
class UnifiedRecord:
    """Canonical internal PII training/evaluation record."""

    text: str
    spans: list[tuple[int, int, str]]
    source: str
    split_group: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "spans": [[start, end, label] for start, end, label in self.spans],
            "source": self.source,
            "split_group": self.split_group,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UnifiedRecord:
        spans = [
            (int(start), int(end), str(label))
            for start, end, label in data.get("spans", [])
        ]
        return cls(
            text=str(data["text"]),
            spans=spans,
            source=str(data["source"]),
            split_group=str(data["split_group"]),
        )


def _trim_span_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _normalize_group_key(text: str, row: Mapping[str, Any], prefix: str) -> str:
    for key in _GROUP_KEYS:
        val = row.get(key)
        if val is not None and str(val).strip():
            return f"{prefix}:{str(val).strip()}"
    normalized_text = _WS_COLLAPSE_RE.sub(" ", text.strip().lower())
    return f"{prefix}:{hash_text(normalized_text, length=16)}"


def _normalize_external_label(raw_label: str, taxonomy: Taxonomy) -> str | None:
    canon = taxonomy.normalize_label(raw_label)
    if canon is not None:
        return canon
    lookup = re.sub(r"[\s\-]+", "_", raw_label.strip()).upper()
    hint = _DATASET_LABEL_HINTS.get(lookup)
    if hint is not None:
        return taxonomy.normalize_label(hint)
    return None


def _parse_annotation_list(raw_annotations: Any) -> list[Any] | None:
    if raw_annotations is None:
        return []
    if isinstance(raw_annotations, list):
        return raw_annotations
    if isinstance(raw_annotations, tuple):
        return list(raw_annotations)
    if isinstance(raw_annotations, str):
        stripped = raw_annotations.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, list) else None
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(stripped)
                return parsed if isinstance(parsed, list) else None
            except (ValueError, SyntaxError):
                return None
    return None


def _extract_first(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        return int(value.strip())
    return None


def _build_clean_spans(
    text: str,
    raw_items: Sequence[Any],
    taxonomy: Taxonomy,
    *,
    source: str,
    use_resilient_keys: bool,
) -> list[tuple[int, int, str]]:
    text_len = len(text)
    candidates: list[EntitySpan] = []

    for item in raw_items:
        if not isinstance(item, Mapping):
            continue

        if use_resilient_keys:
            raw_start = _extract_first(item, _START_KEYS)
            raw_end = _extract_first(item, _END_KEYS)
            raw_label = _extract_first(item, _LABEL_KEYS)
            expected_text = _extract_first(item, _SPAN_TEXT_KEYS)
        else:
            raw_start = item.get("start")
            raw_end = item.get("end")
            raw_label = item.get("label")
            expected_text = item.get("value")

        if not isinstance(raw_label, str) or not raw_label.strip():
            continue
        canon_label = _normalize_external_label(raw_label, taxonomy)
        if canon_label is None:
            continue

        start = _safe_int(raw_start)
        end = _safe_int(raw_end)
        if start is None or end is None:
            continue
        if start < 0 or end <= start or end > text_len:
            continue

        # Validate optional span text when provided to guard against misaligned datasets.
        if isinstance(expected_text, str) and expected_text.strip():
            slice_norm = _WS_COLLAPSE_RE.sub(" ", text[start:end].strip()).lower()
            expected_norm = _WS_COLLAPSE_RE.sub(" ", expected_text.strip()).lower()
            if slice_norm != expected_norm:
                continue

        trimmed_start, trimmed_end = _trim_span_bounds(text, start, end)
        if trimmed_end <= trimmed_start:
            continue

        span_text = text[trimmed_start:trimmed_end]
        candidates.append(
            EntitySpan(
                start=trimmed_start,
                end=trimmed_end,
                label=canon_label,
                score=1.0,
                source=source,
                text_hash=hash_text(span_text),
            )
        )

    merged = merge_overlapping_spans(
        candidates,
        priority_map=taxonomy.priority_map,
        source_text=text,
    )
    return [(s.start, s.end, s.label) for s in merged]


def adapt_ai4privacy_record(
    row: Mapping[str, Any],
    taxonomy: Taxonomy | None = None,
    *,
    allowed_languages: Sequence[str] | None = None,
    split_group_prefix: str = "ai4privacy",
) -> UnifiedRecord | None:
    """Adapt one ``ai4privacy/pii-masking-300k`` row into a ``UnifiedRecord``."""
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()

    if allowed_languages:
        raw_lang = row.get("language") or row.get("lang")
        if isinstance(raw_lang, str) and raw_lang.strip():
            allowed = {lang.strip().lower() for lang in allowed_languages}
            if raw_lang.strip().lower() not in allowed:
                return None

    text = row.get("source_text")
    if not isinstance(text, str) or not text.strip():
        return None

    raw_mask = _parse_annotation_list(row.get("privacy_mask"))
    if raw_mask is None:
        return None

    spans = _build_clean_spans(
        text,
        raw_mask,
        tax,
        source="ai4privacy",
        use_resilient_keys=False,
    )
    split_group = _normalize_group_key(text, row, split_group_prefix)
    return UnifiedRecord(
        text=text,
        spans=spans,
        source="ai4privacy",
        split_group=split_group,
    )


def adapt_nemotron_record(
    row: Mapping[str, Any],
    taxonomy: Taxonomy | None = None,
    *,
    split_group_prefix: str = "nemotron_pii",
) -> UnifiedRecord | None:
    """Adapt one ``nvidia/Nemotron-PII`` row with resilient schema detection."""
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()

    text = _extract_first(row, _NEMOTRON_TEXT_KEYS)
    if not isinstance(text, str) or not text.strip():
        return None

    raw_ann_field = _extract_first(row, _NEMOTRON_ANN_KEYS)
    raw_anns = _parse_annotation_list(raw_ann_field)
    if raw_anns is None:
        return None

    spans = _build_clean_spans(
        text,
        raw_anns,
        tax,
        source="nemotron_pii",
        use_resilient_keys=True,
    )
    split_group = _normalize_group_key(text, row, split_group_prefix)
    return UnifiedRecord(
        text=text,
        spans=spans,
        source="nemotron_pii",
        split_group=split_group,
    )


def load_hf_records(
    dataset_name: str,
    *,
    adapter: str,
    split: str = "train",
    max_samples: int | None = None,
    languages: Sequence[str] | None = None,
    taxonomy: Taxonomy | None = None,
    seed: int = 42,
    required: bool = False,
) -> list[UnifiedRecord]:
    """Lazily load and adapt records from a Hugging Face dataset.

    Gracefully returns ``[]`` for optional datasets that are gated, unreachable,
    or use an unexpected schema variant.
    """
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    if adapter not in {"ai4privacy", "nemotron_pii"}:
        raise ValueError(f"Unknown dataset adapter: '{adapter}'.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        if required:
            raise RuntimeError(
                "The 'datasets' package is required to load Hugging Face datasets. "
                "Run inside Kaggle or install the optional [train] extras remotely."
            ) from exc
        logger.warning("Skipping '%s': datasets package not installed.", dataset_name)
        return []

    try:
        ds = load_dataset(dataset_name, split=split, streaming=False)
    except Exception as exc:
        if required:
            raise RuntimeError(f"Failed to load required dataset '{dataset_name}': {exc}") from exc
        logger.warning(
            "Gracefully skipping optional dataset '%s' (gated/unavailable/schema error): %s",
            dataset_name,
            exc,
        )
        return []

    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)

    records: list[UnifiedRecord] = []
    skipped = 0
    for idx in indices:
        if max_samples is not None and len(records) >= max_samples:
            break
        row = ds[idx]
        if adapter == "ai4privacy":
            rec = adapt_ai4privacy_record(row, tax, allowed_languages=languages)
        else:
            rec = adapt_nemotron_record(row, tax)
        if rec is None:
            skipped += 1
            continue
        records.append(rec)

    logger.info(
        "Loaded %d records from %s (adapter=%s, skipped=%d).",
        len(records),
        dataset_name,
        adapter,
        skipped,
    )
    return records


def _extract_windows_from_tokenizer(
    text: str,
    tokenizer: Any,
    *,
    max_length: int,
    doc_stride: int,
) -> list[dict[str, Any]]:
    """Tokenize text into sliding windows using either HF fast or Rust ``tokenizers``."""
    # Case 1: Hugging Face PreTrainedTokenizerFast (or compatible mock callable)
    if callable(tokenizer):
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            stride=doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )
        input_ids_batch = encoded["input_ids"]
        if not input_ids_batch:
            return []
        # Normalize single-sequence outputs to list-of-windows shape.
        if isinstance(input_ids_batch[0], int):
            input_ids_batch = [input_ids_batch]
            attention_batch = [encoded["attention_mask"]]
            offset_batch = [encoded["offset_mapping"]]
            type_ids_batch = (
                [encoded["token_type_ids"]] if "token_type_ids" in encoded else None
            )
            special_mask_batch = (
                [encoded["special_tokens_mask"]] if "special_tokens_mask" in encoded else None
            )
        else:
            attention_batch = encoded["attention_mask"]
            offset_batch = encoded["offset_mapping"]
            type_ids_batch = encoded.get("token_type_ids")
            special_mask_batch = encoded.get("special_tokens_mask")

        windows: list[dict[str, Any]] = []
        for win_idx in range(len(input_ids_batch)):
            window: dict[str, Any] = {
                "input_ids": [int(x) for x in input_ids_batch[win_idx]],
                "attention_mask": [int(x) for x in attention_batch[win_idx]],
                "offset_mapping": [(int(s), int(e)) for s, e in offset_batch[win_idx]],
            }
            if type_ids_batch is not None:
                window["token_type_ids"] = [int(x) for x in type_ids_batch[win_idx]]
            if special_mask_batch is not None:
                window["special_tokens_mask"] = [int(x) for x in special_mask_batch[win_idx]]
            windows.append(window)
        return windows

    # Case 2: Rust `tokenizers.Tokenizer` (used locally without transformers)
    if hasattr(tokenizer, "encode") and hasattr(tokenizer, "enable_truncation"):
        prev_trunc = getattr(tokenizer, "truncation", None)
        try:
            tokenizer.enable_truncation(max_length=max_length, stride=doc_stride)
            encoding = tokenizer.encode(text, add_special_tokens=True)
        finally:
            if prev_trunc is None:
                tokenizer.no_truncation()
            else:
                tokenizer.enable_truncation(
                    max_length=prev_trunc["max_length"],
                    stride=prev_trunc["stride"],
                    strategy=prev_trunc["strategy"],
                    direction=prev_trunc["direction"],
                )

        encodings = [encoding, *list(encoding.overflowing)]
        windows = []
        for enc in encodings:
            window = {
                "input_ids": [int(x) for x in enc.ids],
                "attention_mask": [int(x) for x in enc.attention_mask],
                "offset_mapping": [(int(s), int(e)) for s, e in enc.offsets],
                "token_type_ids": [int(x) for x in enc.type_ids],
                "special_tokens_mask": [int(x) for x in enc.special_tokens_mask],
            }
            windows.append(window)
        return windows

    raise TypeError(
        "tokenizer must be a callable HF fast tokenizer (supporting return_offsets_mapping) "
        "or a legacy tokenizers 0.x Tokenizer exposing enable_truncation and encoding.offsets."
    )


def align_spans_to_tokens(
    text: str,
    spans: Sequence[tuple[int, int, str]],
    tokenizer: Any,
    label2id: Mapping[str, int],
    *,
    max_length: int = 512,
    doc_stride: int = 64,
    outside_label: str = "O",
    ignore_index: int = -100,
) -> list[dict[str, Any]]:
    """Convert character spans into sliding-window BIO token label sequences.

    Special tokens (``(0, 0)`` offsets or ``special_tokens_mask == 1``) receive
    ``ignore_index`` (default ``-100``). Leading/trailing whitespace inside subword
    offsets (common in SentencePiece/DeBERTa-v3) is trimmed solely for span overlap
    matching while preserving exact raw ``offset_mapping`` values in the output.
    """
    if max_length < 4:
        raise ValueError(f"max_length must be >= 4, got {max_length}.")
    if doc_stride < 0 or doc_stride >= max_length:
        raise ValueError(
            f"doc_stride ({doc_stride}) must be in [0, max_length) ({max_length})."
        )
    if outside_label not in label2id:
        raise KeyError(f"outside_label '{outside_label}' missing from label2id.")

    outside_id = int(label2id[outside_label])
    text_len = len(text)

    clean_spans = sorted(
        (
            (int(start), int(end), str(label))
            for start, end, label in spans
            if 0 <= int(start) < int(end) <= text_len
        ),
        key=lambda s: (s[0], s[1], s[2]),
    )

    windows = _extract_windows_from_tokenizer(
        text,
        tokenizer,
        max_length=max_length,
        doc_stride=doc_stride,
    )

    aligned: list[dict[str, Any]] = []
    for win_idx, window in enumerate(windows):
        offsets: list[tuple[int, int]] = window["offset_mapping"]
        special_mask: list[int] | None = window.pop("special_tokens_mask", None)
        labels: list[int] = []
        prev_span_idx: int | None = None

        for tok_idx, (raw_start, raw_end) in enumerate(offsets):
            is_special = bool(special_mask[tok_idx]) if special_mask is not None else False
            tok_start = int(raw_start)
            tok_end = min(int(raw_end), text_len)

            if is_special or tok_end <= tok_start or tok_start < 0 or tok_start >= text_len:
                labels.append(ignore_index)
                prev_span_idx = None
                continue

            eff_start, eff_end = _trim_span_bounds(text, tok_start, tok_end)
            if eff_end <= eff_start:
                # Whitespace-only token: keep entity continuity if strictly inside a span.
                inside_idx: int | None = None
                for s_idx, (s_start, s_end, _s_label) in enumerate(clean_spans):
                    if s_start < tok_start and tok_end < s_end:
                        inside_idx = s_idx
                        break
                if inside_idx is not None and inside_idx == prev_span_idx:
                    s_label = clean_spans[inside_idx][2]
                    i_key = f"I-{s_label}"
                    fallback_id = label2id.get(f"B-{s_label}", outside_id)
                    labels.append(int(label2id.get(i_key, fallback_id)))
                else:
                    labels.append(outside_id)
                    prev_span_idx = None
                continue

            best_span_idx: int | None = None
            best_overlap = 0
            for s_idx, (s_start, s_end, _s_label) in enumerate(clean_spans):
                if s_end <= eff_start:
                    continue
                if s_start >= eff_end:
                    break
                overlap = min(eff_end, s_end) - max(eff_start, s_start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_span_idx = s_idx

            if best_span_idx is None:
                labels.append(outside_id)
                prev_span_idx = None
                continue

            _s_start, _s_end, s_label = clean_spans[best_span_idx]
            prefix = "B" if best_span_idx != prev_span_idx else "I"
            tag = f"{prefix}-{s_label}"
            if tag not in label2id:
                labels.append(outside_id)
                prev_span_idx = None
            else:
                labels.append(int(label2id[tag]))
                prev_span_idx = best_span_idx

        window["labels"] = labels
        window["window_index"] = win_idx
        aligned.append(window)

    return aligned


def split_records_by_group(
    records: Sequence[UnifiedRecord],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[UnifiedRecord], list[UnifiedRecord], list[UnifiedRecord]]:
    """Deterministically split records into train/val/test without ``split_group`` leakage."""
    if train_ratio < 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios must be non-negative.")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}.")

    if not records:
        return [], [], []

    groups: dict[str, list[UnifiedRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.split_group].append(rec)

    group_keys = sorted(groups.keys())
    random.Random(seed).shuffle(group_keys)
    n_groups = len(group_keys)

    if n_groups >= 3:
        n_val = max(1, round(n_groups * val_ratio)) if val_ratio > 0 else 0
        n_test = max(1, round(n_groups * test_ratio)) if test_ratio > 0 else 0
        if n_val + n_test >= n_groups:
            n_val = 1 if val_ratio > 0 else 0
            n_test = 1 if test_ratio > 0 else 0
        n_train = n_groups - n_val - n_test
    else:
        n_train = round(n_groups * train_ratio)
        n_val = round(n_groups * val_ratio)
        n_test = n_groups - n_train - n_val
        if n_test < 0:
            n_val = max(0, n_val + n_test)
            n_test = 0

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train : n_train + n_val])
    test_keys = set(group_keys[n_train + n_val :])

    train_recs: list[UnifiedRecord] = []
    val_recs: list[UnifiedRecord] = []
    test_recs: list[UnifiedRecord] = []

    for key in group_keys:
        if key in train_keys:
            train_recs.extend(groups[key])
        elif key in val_keys:
            val_recs.extend(groups[key])
        elif key in test_keys:
            test_recs.extend(groups[key])

    return train_recs, val_recs, test_recs


def find_split_leakage(
    train_records: Iterable[UnifiedRecord],
    val_records: Iterable[UnifiedRecord],
    test_records: Iterable[UnifiedRecord],
) -> dict[str, set[str]]:
    """Return overlapping ``split_group`` keys across train/val/test pairs."""
    train_g = {r.split_group for r in train_records}
    val_g = {r.split_group for r in val_records}
    test_g = {r.split_group for r in test_records}
    return {
        "train_val": train_g & val_g,
        "train_test": train_g & test_g,
        "val_test": val_g & test_g,
    }


def assert_no_split_leakage(
    train_records: Iterable[UnifiedRecord],
    val_records: Iterable[UnifiedRecord],
    test_records: Iterable[UnifiedRecord],
) -> None:
    """Raise ``ValueError`` if any ``split_group`` appears in more than one split."""
    overlaps = find_split_leakage(train_records, val_records, test_records)
    non_empty = {k: sorted(v)[:5] for k, v in overlaps.items() if v}
    if non_empty:
        raise ValueError(f"Detected split_group leakage across splits: {non_empty}")
