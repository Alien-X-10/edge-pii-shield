"""End-to-end tests for the PrivacyFirewall pipeline."""

from __future__ import annotations

from edge_pii_shield.detectors.base import PIIDetector
from edge_pii_shield.pipeline import PrivacyFirewall
from edge_pii_shield.schemas import AuditEvent, EntitySpan, hash_text


class _StubNERDetector(PIIDetector):
    """Stub detector simulating neural NER outputs (including an overlapping mistake)."""

    name = "stub_ner"

    def detect(self, text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        for target, label, score in (
            ("Alice Verma", "PERSON", 0.94),
            ("migraine", "MEDICAL", 0.88),
            # Deliberate false PERSON overlapping a real EMAIL to test merge priority.
            ("alice@example.com", "PERSON", 0.99),
        ):
            idx = text.find(target)
            if idx != -1:
                spans.append(
                    EntitySpan(
                        start=idx,
                        end=idx + len(target),
                        label=label,
                        score=score,
                        source=self.name,
                        text_hash=hash_text(target),
                    )
                )
        return spans


def test_firewall_end_to_end_round_trip_and_audit_privacy() -> None:
    events: list[AuditEvent] = []
    firewall = PrivacyFirewall(audit_sink=events.append)

    fake_key = "sk-" + "test-" + "SyntheticFirewallKey01234567"
    raw_text = (
        "Contact alice@example.com or +91 90000 12345. "
        "Repeat email: Alice@Example.com. "
        "PAN ABCPK1234F, card 4111-1111-1111-1111, IP 192.0.2.15, "
        f"key {fake_key}."
    )

    redaction = firewall.redact(raw_text, session_id="sess-e2e")
    assert redaction.redacted_text == (
        "Contact [EMAIL_1] or [PHONE_1]. "
        "Repeat email: [EMAIL_1]. "
        "PAN [GOV_ID_1], card [FINANCIAL_1], IP [ADDRESS_1], "
        "key [SECRET_KEY_1]."
    )
    assert redaction.audit_event is not None
    assert redaction.latency_ms >= 0.0
    assert redaction.audit_event.entity_count == 7
    assert redaction.audit_event.entity_type_counts == {
        "ADDRESS": 1,
        "EMAIL": 2,
        "FINANCIAL": 1,
        "GOV_ID": 1,
        "PHONE": 1,
        "SECRET_KEY": 1,
    }

    # Audit payload must NEVER contain raw plaintext PII.
    audit_json = redaction.audit_event.model_dump_json()
    for sensitive in (
        "alice@example.com",
        "Alice@Example.com",
        "90000 12345",
        "ABCPK1234F",
        "4111-1111-1111-1111",
        "192.0.2.15",
        fake_key,
    ):
        assert sensitive not in audit_json

    rehydrated = firewall.rehydrate(redaction.redacted_text, session_id="sess-e2e")
    assert rehydrated.restored_count == 7
    assert rehydrated.unresolved_tokens == []
    # Repeated email normalized to first-seen surface form ("alice@example.com").
    assert rehydrated.text == (
        "Contact alice@example.com or +91 90000 12345. "
        "Repeat email: alice@example.com. "
        "PAN ABCPK1234F, card 4111-1111-1111-1111, IP 192.0.2.15, "
        f"key {fake_key}."
    )

    assert [e.event_type for e in events] == ["redact", "rehydrate"]


def test_firewall_multi_detector_merge_priority() -> None:
    from edge_pii_shield.detectors import RegexBaselineDetector

    firewall = PrivacyFirewall(detectors=[RegexBaselineDetector(), _StubNERDetector()])
    text = "Patient Alice Verma (alice@example.com) reports migraine."

    result = firewall.redact(text, session_id="sess-multi")
    assert result.redacted_text == "Patient [PERSON_1] ([EMAIL_1]) reports [MEDICAL_1]."
    assert result.audit_event is not None
    assert result.audit_event.sources == ["regex_baseline", "stub_ner"]

    rehydrated = firewall.rehydrate(result.redacted_text, session_id="sess-multi")
    assert rehydrated.text == text


def test_firewall_empty_and_clean_text() -> None:
    firewall = PrivacyFirewall()
    empty = firewall.redact("", session_id="sess-clean")
    assert empty.redacted_text == ""
    assert empty.spans == []
    assert empty.audit_event is not None
    assert empty.audit_event.entity_count == 0

    clean = firewall.redact("No personal details appear here.", session_id="sess-clean")
    assert clean.redacted_text == "No personal details appear here."
    assert clean.spans == []
