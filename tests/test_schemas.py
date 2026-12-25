"""Unit tests for core Pydantic schemas and AuditEvent privacy invariants."""

from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from edge_pii_shield.schemas import (
    AuditEvent,
    EntitySpan,
    RedactionResult,
    RehydrationResult,
    hash_text,
)


def test_hash_text_is_truncated_sha256() -> None:
    digest = hash_text("alice@example.com")
    full_sha = hashlib.sha256(b"alice@example.com").hexdigest()
    assert len(digest) == 16
    assert digest == full_sha[:16]

    assert len(hash_text("sample", length=12)) == 12
    with pytest.raises(ValueError):
        hash_text("sample", length=4)
    with pytest.raises(ValueError):
        hash_text("sample", length=64)


def test_entity_span_validation() -> None:
    span = EntitySpan(
        start=0,
        end=5,
        label="person",
        score=0.92,
        source="regex_baseline",
        text_hash=hash_text("Alice"),
    )
    assert span.label == "PERSON"

    with pytest.raises(ValidationError):
        EntitySpan(
            start=5,
            end=5,
            label="PERSON",
            score=0.9,
            source="regex_baseline",
            text_hash=hash_text("Alice"),
        )

    with pytest.raises(ValidationError):
        EntitySpan(
            start=0,
            end=5,
            label="PERSON",
            score=1.5,
            source="regex_baseline",
            text_hash=hash_text("Alice"),
        )

    with pytest.raises(ValidationError):
        EntitySpan(
            start=0,
            end=5,
            label="PERSON",
            score=0.9,
            source="regex_baseline",
            text_hash="Alice",  # plaintext must be rejected
        )


def test_audit_event_privacy_invariants() -> None:
    sample_hash = hash_text("alice@example.com")
    event = AuditEvent(
        session_id="sess-1",
        event_type="redact",
        entity_count=1,
        entity_type_counts={"EMAIL": 1},
        entity_hashes=[sample_hash],
        sources=["regex_baseline"],
        latency_ms=1.25,
    )
    payload = event.model_dump_json()
    assert "alice@example.com" not in payload
    assert sample_hash in payload

    # Extra plaintext fields must be strictly forbidden.
    with pytest.raises(ValidationError):
        AuditEvent(
            session_id="sess-1",
            event_type="redact",
            entity_count=1,
            entity_type_counts={"EMAIL": 1},
            entity_hashes=[sample_hash],
            latency_ms=1.0,
            raw_text="alice@example.com",  # type: ignore[call-arg]
        )

    # Raw plaintext inside entity_hashes must fail validation.
    with pytest.raises(ValidationError):
        AuditEvent(
            session_id="sess-1",
            event_type="redact",
            entity_count=1,
            entity_type_counts={"EMAIL": 1},
            entity_hashes=["alice@example.com"],
            latency_ms=1.0,
        )

    # Full untruncated 64-char SHA-256 digest must fail truncation invariant.
    full_sha = hashlib.sha256(b"alice@example.com").hexdigest()
    with pytest.raises(ValidationError):
        AuditEvent(
            session_id="sess-1",
            event_type="redact",
            entity_count=1,
            entity_type_counts={"EMAIL": 1},
            entity_hashes=[full_sha],
            latency_ms=1.0,
        )

    # Non-uppercase entity key must fail validation.
    with pytest.raises(ValidationError):
        AuditEvent(
            session_id="sess-1",
            event_type="redact",
            entity_count=1,
            entity_type_counts={"alice@example.com": 1},
            entity_hashes=[sample_hash],
            latency_ms=1.0,
        )

    # Count mismatch must fail validation.
    with pytest.raises(ValidationError):
        AuditEvent(
            session_id="sess-1",
            event_type="redact",
            entity_count=2,
            entity_type_counts={"EMAIL": 1},
            entity_hashes=[sample_hash],
            latency_ms=1.0,
        )


def test_result_models() -> None:
    redaction = RedactionResult(
        redacted_text="Hello [PERSON_1]",
        session_id="sess-1",
        spans=[],
        latency_ms=0.5,
    )
    assert redaction.audit_event is None

    rehydration = RehydrationResult(
        text="Hello Alice",
        session_id="sess-1",
        restored_count=1,
    )
    assert rehydration.unresolved_tokens == []
