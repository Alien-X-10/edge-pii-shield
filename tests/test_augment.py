"""Unit tests for deterministic synthetic noisy-chat, hard negatives, and noise injection."""

from __future__ import annotations

import random

from kaggle.augment import (
    build_noisy_stress_split,
    build_synthetic_datasets,
    generate_hard_negative_records,
    generate_noisy_chat_records,
    inject_char_noise,
)

from edge_pii_shield.detectors import RegexBaselineDetector
from edge_pii_shield.taxonomy import get_default_taxonomy


def test_noisy_chat_generator_determinism_coverage_and_span_validity() -> None:
    taxonomy = get_default_taxonomy()
    recs_a = generate_noisy_chat_records(240, seed=42)
    recs_b = generate_noisy_chat_records(240, seed=42)

    assert len(recs_a) == 240
    assert recs_a == recs_b

    seen_labels: set[str] = set()
    for rec in recs_a:
        assert rec.source == "synthetic_noisy_chat"
        assert rec.split_group.startswith("synth_chat:")
        assert rec.text.strip()

        prev_end = 0
        for start, end, label in sorted(rec.spans, key=lambda s: (s[0], s[1])):
            assert 0 <= start < end <= len(rec.text)
            assert start >= prev_end
            assert label in taxonomy.entities
            span_text = rec.text[start:end]
            assert span_text == span_text.strip()
            assert span_text
            seen_labels.add(label)
            prev_end = end

    # Every canonical entity type across all 9 labels must appear in synthetic chats.
    assert seen_labels == set(taxonomy.entity_names)

    # Confirm Hinglish/Indian context markers appear.
    combined_lower = " ".join(r.text.lower() for r in recs_a)
    assert "bhai" in combined_lower
    assert "pan" in combined_lower
    assert "ifsc" in combined_lower
    assert "+91" in combined_lower or "90000" in combined_lower


def test_hard_negatives_have_no_spans_and_zero_regex_false_positives() -> None:
    neg_a = generate_hard_negative_records(320, seed=42)
    neg_b = generate_hard_negative_records(320, seed=42)
    assert len(neg_a) == 320
    assert neg_a == neg_b

    detector = RegexBaselineDetector()
    for rec in neg_a:
        assert rec.source == "synthetic_hard_negative"
        assert rec.split_group.startswith("synth_hn:")
        assert rec.spans == []
        # Ground-truth hard negatives must not accidentally embed regex-detectable PII.
        assert detector.detect(rec.text) == [], f"Unexpected regex hit on: {rec.text}"

    combined = " ".join(r.text for r in neg_a)
    assert "v2.14.3" in combined
    assert "ORD-2026-" in combined
    assert "2026-12-25" in combined


def test_inject_char_noise_and_noisy_stress_split_preserve_span_integrity() -> None:
    base_records = generate_noisy_chat_records(60, seed=7)
    rng = random.Random(99)

    for rec in base_records:
        noisy = inject_char_noise(
            rec,
            rng=rng,
            case_prob=1.0,
            whitespace_prob=1.0,
            typo_prob=1.0,
        )
        assert noisy.split_group == rec.split_group
        assert len(noisy.spans) == len(rec.spans)

        for (gs, ge, gl), (ns, ne, nl) in zip(rec.spans, noisy.spans, strict=True):
            assert gl == nl
            assert 0 <= ns < ne <= len(noisy.text)
            # No typos or whitespace edits inside spans: text matches case-insensitively.
            assert noisy.text[ns:ne].lower() == rec.text[gs:ge].lower()

    stress_a = build_noisy_stress_split(base_records, seed=123)
    stress_b = build_noisy_stress_split(base_records, seed=123)
    assert stress_a == stress_b
    assert all(r.source.endswith("_noisy_stress") for r in stress_a)
    assert [r.split_group for r in stress_a] == [r.split_group for r in base_records]

    combined = build_synthetic_datasets(num_noisy_chat=24, num_hard_negatives=16, seed=42)
    assert len(combined) == 40
