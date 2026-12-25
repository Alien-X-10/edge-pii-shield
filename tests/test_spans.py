"""Unit tests for span merging and subword BIO probability alignment."""

from __future__ import annotations

import numpy as np
import pytest

from edge_pii_shield.schemas import EntitySpan, hash_text
from edge_pii_shield.spans import bio_logits_to_spans, merge_overlapping_spans
from edge_pii_shield.taxonomy import get_default_taxonomy


def _span(
    text: str,
    start: int,
    end: int,
    label: str,
    score: float = 0.9,
    source: str = "test",
) -> EntitySpan:
    return EntitySpan(
        start=start,
        end=end,
        label=label,
        score=score,
        source=source,
        text_hash=hash_text(text[start:end]),
    )


def test_merge_overlapping_same_label() -> None:
    text = "Alice Marie Smith visited today."
    s1 = _span(text, 0, 11, "PERSON", score=0.82, source="onnx")
    s2 = _span(text, 6, 17, "PERSON", score=0.91, source="onnx")

    merged = merge_overlapping_spans([s2, s1], source_text=text)
    assert len(merged) == 1
    assert (merged[0].start, merged[0].end) == (0, 17)
    assert merged[0].score == pytest.approx(0.91)
    assert merged[0].text_hash == hash_text("Alice Marie Smith")


def test_merge_adjacent_respects_entity_type() -> None:
    # Multi-word PERSON spans separated by a single space coalesce.
    person_text = "Alice Smith"
    p1 = _span(person_text, 0, 5, "PERSON")
    p2 = _span(person_text, 6, 11, "PERSON")
    merged_person = merge_overlapping_spans([p1, p2], source_text=person_text)
    assert len(merged_person) == 1
    assert (merged_person[0].start, merged_person[0].end) == (0, 11)

    # Newline-separated PERSON spans stay distinct.
    multiline_text = "Alice\nBob"
    m1 = _span(multiline_text, 0, 5, "PERSON")
    m2 = _span(multiline_text, 6, 9, "PERSON")
    merged_multiline = merge_overlapping_spans([m1, m2], source_text=multiline_text)
    assert len(merged_multiline) == 2

    # Space-separated EMAIL spans stay distinct.
    email_text = "a@example.com b@example.com"
    e1 = _span(email_text, 0, 13, "EMAIL")
    e2 = _span(email_text, 14, 27, "EMAIL")
    merged_emails = merge_overlapping_spans([e1, e2], source_text=email_text)
    assert len(merged_emails) == 2

    # Without source_text, only directly touching spans merge.
    no_src_merged = merge_overlapping_spans([p1, p2])
    assert len(no_src_merged) == 2


def test_merge_cross_label_priority_and_counterexample() -> None:
    text = "Alice alice@example.com"
    person_alice = _span(text, 0, 5, "PERSON", score=0.90, source="onnx")
    false_person_email = _span(text, 6, 23, "PERSON", score=0.95, source="onnx")
    true_email = _span(text, 6, 23, "EMAIL", score=0.98, source="regex")

    # Cross-label resolution must drop only the conflicting PERSON span,
    # keeping both PERSON("Alice") and EMAIL("alice@example.com").
    merged = merge_overlapping_spans(
        [person_alice, false_person_email, true_email],
        source_text=text,
    )
    assert [(s.label, s.start, s.end) for s in merged] == [
        ("PERSON", 0, 5),
        ("EMAIL", 6, 23),
    ]


def test_merge_equal_priority_tie_breaks_by_score_then_length() -> None:
    text = "Example Corp International"
    short_low = _span(text, 0, 12, "ORG", score=0.60)
    short_high = _span(text, 0, 12, "ORG", score=0.90)
    merged = merge_overlapping_spans([short_low, short_high], source_text=text)
    assert len(merged) == 1
    assert merged[0].score == pytest.approx(0.90)

    # Custom equal priority: higher score beats lower score across different labels.
    s_a = _span(text, 0, 12, "ORG", score=0.70)
    s_b = _span(text, 0, 12, "PERSON", score=0.85)
    tie_merged = merge_overlapping_spans(
        [s_a, s_b],
        priority_map={"ORG": 50, "PERSON": 50},
        source_text=text,
    )
    assert len(tie_merged) == 1
    assert tie_merged[0].label == "PERSON"


def test_bio_logits_to_spans_subwords_and_recall_threshold() -> None:
    taxonomy = get_default_taxonomy()
    id2label = taxonomy.id2label
    label2id = taxonomy.label2id
    num_labels = len(id2label)

    # Text: "Mail alice@example.com now"
    text = "Mail alice@example.com now"
    # Simulated subword offsets with [CLS]/(0,0), leading space, subwords, and [SEP]/(0,0).
    offsets = [
        (0, 0),    # [CLS]
        (0, 4),    # "Mail"
        (4, 10),   # " alice" (leading space should be trimmed!)
        (10, 18),  # "@example"
        (18, 22),  # ".com"
        (22, 26),  # " now"
        (0, 0),    # [SEP]
    ]

    probs = np.zeros((len(offsets), num_labels), dtype=np.float64)
    probs[:, label2id["O"]] = 1.0

    # Recall-first check: O=0.60, B-EMAIL=0.40 fires at threshold=0.35, not at 0.45.
    probs[2, label2id["O"]] = 0.60
    probs[2, label2id["B-EMAIL"]] = 0.40
    probs[3, label2id["O"]] = 0.10
    probs[3, label2id["I-EMAIL"]] = 0.90
    probs[4, label2id["O"]] = 0.05
    probs[4, label2id["I-EMAIL"]] = 0.95

    spans_recall = bio_logits_to_spans(text, offsets, probs, id2label, threshold=0.35)
    assert len(spans_recall) == 1
    span = spans_recall[0]
    assert span.label == "EMAIL"
    assert text[span.start : span.end] == "alice@example.com"
    assert span.text_hash == hash_text("alice@example.com")
    assert span.score == pytest.approx((0.40 + 0.90 + 0.95) / 3.0)

    # With higher threshold (0.45), first subword falls below threshold and orphan I-EMAIL
    # still recovers "@example.com" (recall-first orphan I- promotion).
    spans_strict = bio_logits_to_spans(text, offsets, probs, id2label, threshold=0.45)
    assert len(spans_strict) == 1
    assert text[spans_strict[0].start : spans_strict[0].end] == "@example.com"


def test_bio_logits_to_spans_consecutive_b_and_special_boundary() -> None:
    taxonomy = get_default_taxonomy()
    id2label = taxonomy.id2label
    label2id = taxonomy.label2id

    text = "Alice Bob"
    offsets = [(0, 5), (6, 9)]
    probs = np.zeros((2, len(id2label)), dtype=np.float64)
    probs[0, label2id["B-PERSON"]] = 0.95
    probs[1, label2id["B-PERSON"]] = 0.92

    spans = bio_logits_to_spans(text, offsets, probs, id2label, threshold=0.35)
    assert [text[s.start : s.end] for s in spans] == ["Alice", "Bob"]

    # Special (0, 0) token between tokens closes the active entity span.
    sep_offsets = [(0, 5), (0, 0), (6, 9)]
    sep_probs = np.zeros((3, len(id2label)), dtype=np.float64)
    sep_probs[0, label2id["B-PERSON"]] = 0.9
    sep_probs[1, label2id["O"]] = 1.0
    sep_probs[2, label2id["I-PERSON"]] = 0.9
    sep_spans = bio_logits_to_spans(text, sep_offsets, sep_probs, id2label, threshold=0.35)
    assert [text[s.start : s.end] for s in sep_spans] == ["Alice", "Bob"]


def test_bio_logits_to_spans_logits_mode_and_validation() -> None:
    id2label = {0: "O", 1: "B-PERSON", 2: "I-PERSON"}
    text = "Alice"
    logits = np.array([[0.0, 5.0, -2.0]])
    spans = bio_logits_to_spans(
        text, [(0, 5)], logits, id2label, threshold=0.5, is_logits=True
    )
    assert len(spans) == 1
    assert spans[0].label == "PERSON"
    assert spans[0].score > 0.99

    with pytest.raises(ValueError, match="threshold"):
        bio_logits_to_spans(text, [(0, 5)], np.array([[1.0, 0.0, 0.0]]), id2label, threshold=1.2)

    with pytest.raises(ValueError, match="Sequence length mismatch"):
        bio_logits_to_spans(text, [(0, 5)], np.zeros((2, 3)), id2label)

    with pytest.raises(ValueError, match="Label dimension mismatch"):
        bio_logits_to_spans(text, [(0, 5)], np.zeros((1, 4)), id2label)
