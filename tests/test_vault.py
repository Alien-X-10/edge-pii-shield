"""Unit tests for the thread-safe TTL reversible TokenVault."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from edge_pii_shield.schemas import EntitySpan, hash_text
from edge_pii_shield.vault import TokenVault


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_consistent_normalized_placeholders_and_secret_case_sensitivity() -> None:
    vault = TokenVault()
    sid = "session-a"

    assert vault.get_or_create_token(sid, "PERSON", "Alice Smith") == "[PERSON_1]"
    assert vault.get_or_create_token(sid, "PERSON", "  alice   smith ") == "[PERSON_1]"
    assert vault.get_or_create_token(sid, "PERSON", "Bob Jones") == "[PERSON_2]"

    assert vault.get_or_create_token(sid, "EMAIL", "Alice@Example.com") == "[EMAIL_1]"
    assert vault.get_or_create_token(sid, "EMAIL", "alice@example.com") == "[EMAIL_1]"

    assert vault.get_or_create_token(sid, "FINANCIAL", "4111-1111-1111-1111") == "[FINANCIAL_1]"
    assert vault.get_or_create_token(sid, "FINANCIAL", "4111 1111 1111 1111") == "[FINANCIAL_1]"

    assert vault.get_or_create_token(sid, "PHONE", "+91 90000 12345") == "[PHONE_1]"
    assert vault.get_or_create_token(sid, "PHONE", "+91-90000-12345") == "[PHONE_1]"

    # SECRET_KEY normalization must remain case-sensitive.
    assert vault.get_or_create_token(sid, "SECRET_KEY", "AbC123") == "[SECRET_KEY_1]"
    assert vault.get_or_create_token(sid, "SECRET_KEY", "abc123") == "[SECRET_KEY_2]"


def test_session_isolation() -> None:
    vault = TokenVault()
    assert vault.get_or_create_token("s1", "PERSON", "Alice") == "[PERSON_1]"
    assert vault.get_or_create_token("s2", "PERSON", "Bob") == "[PERSON_1]"

    assert vault.rehydrate("Hi [PERSON_1]", "s1").text == "Hi Alice"
    assert vault.rehydrate("Hi [PERSON_1]", "s2").text == "Hi Bob"
    assert vault.rehydrate("Hi [PERSON_1]", "s3").unresolved_tokens == ["[PERSON_1]"]


def test_ttl_expiration_with_fake_clock() -> None:
    clock = _FakeClock()
    vault = TokenVault(ttl_seconds=30.0, clock=clock)

    token = vault.get_or_create_token("sess-ttl", "EMAIL", "alice@example.com")
    assert token == "[EMAIL_1]"
    assert vault.active_session_count() == 1

    clock.advance(29.0)
    assert vault.rehydrate("To [EMAIL_1]", "sess-ttl").text == "To alice@example.com"

    clock.advance(1.0)  # now == expires_at
    assert vault.purge_expired() == 1
    assert vault.active_session_count() == 0

    result = vault.rehydrate("To [EMAIL_1]", "sess-ttl")
    assert result.text == "To [EMAIL_1]"
    assert result.restored_count == 0
    assert result.unresolved_tokens == ["[EMAIL_1]"]


def test_rehydrate_no_partial_match_or_double_expansion() -> None:
    vault = TokenVault()
    sid = "sess-edge"

    # Allocate 12 people so [PERSON_1] and [PERSON_10]/[PERSON_11]/[PERSON_12] coexist.
    for i in range(1, 13):
        assert vault.get_or_create_token(sid, "PERSON", f"Person{i}") == f"[PERSON_{i}]"

    # Single-pass substitution must distinguish [PERSON_1] from [PERSON_10], [PERSON_11].
    res = vault.rehydrate("[PERSON_1] [PERSON_10] [PERSON_11] [PERSON_99]", sid)
    assert res.text == "Person1 Person10 Person11 [PERSON_99]"
    assert res.restored_count == 3
    assert res.unresolved_tokens == ["[PERSON_99]"]

    # Cascading / double-expansion safety: value containing another placeholder token.
    sid2 = "sess-cascade"
    t1 = vault.get_or_create_token(sid2, "PERSON", "[EMAIL_1]")
    t2 = vault.get_or_create_token(sid2, "EMAIL", "alice@example.com")
    assert (t1, t2) == ("[PERSON_1]", "[EMAIL_1]")

    cascade_res = vault.rehydrate(f"User={t1} Mail={t2}", sid2)
    assert cascade_res.text == "User=[EMAIL_1] Mail=alice@example.com"
    assert cascade_res.restored_count == 2


def test_redact_spans_rejects_overlap_and_validates_session_id() -> None:
    vault = TokenVault()
    text = "Alice Smith"
    overlapping = [
        EntitySpan(
            start=0,
            end=8,
            label="PERSON",
            score=0.9,
            source="t",
            text_hash=hash_text("Alice Sm"),
        ),
        EntitySpan(
            start=6,
            end=11,
            label="PERSON",
            score=0.9,
            source="t",
            text_hash=hash_text("Smith"),
        ),
    ]
    with pytest.raises(ValueError, match="Overlapping spans"):
        vault.redact_spans(text, overlapping, "s1")

    with pytest.raises(ValueError, match="session_id"):
        vault.get_or_create_token("   ", "PERSON", "Alice")


def test_thread_safety_under_concurrency() -> None:
    vault = TokenVault()
    sid = "sess-concurrent"

    def worker(idx: int) -> str:
        return vault.get_or_create_token(sid, "EMAIL", f"user{idx % 5}@example.com")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(200)))

    assert len(set(results)) == 5
    assert vault.session_token_count(sid) == 5
