"""Unit tests for the deterministic RegexBaselineDetector (synthetic data only)."""

from __future__ import annotations

from edge_pii_shield.detectors import RegexBaselineDetector, luhn_check


def _labels_and_texts(text: str) -> list[tuple[str, str]]:
    detector = RegexBaselineDetector()
    spans = detector.detect(text)
    # Verify invariants: sorted, non-overlapping, valid source.
    for prev, curr in zip(spans, spans[1:], strict=False):
        assert prev.end <= curr.start
    for span in spans:
        assert span.source == "regex_baseline"
    return [(s.label, text[s.start : s.end]) for s in spans]


def test_emails_detected_and_trailing_period_excluded() -> None:
    text = "Write to alice.smith+test@sub.example.com. Ignore bad@.example.com and a@b.c."
    assert _labels_and_texts(text) == [("EMAIL", "alice.smith+test@sub.example.com")]


def test_indian_and_international_phones() -> None:
    text = (
        "IN: +91 90000 12345, plain 9000012345, US: +1 (555) 234-5678, "
        "local 555-234-5678, UK: +44 20 7946 0958. Date 2026-12-25."
    )
    results = _labels_and_texts(text)
    assert results == [
        ("PHONE", "+91 90000 12345"),
        ("PHONE", "9000012345"),
        ("PHONE", "+1 (555) 234-5678"),
        ("PHONE", "555-234-5678"),
        ("PHONE", "+44 20 7946 0958"),
    ]


def test_luhn_payment_cards_only() -> None:
    # Standard synthetic test card formats.
    assert luhn_check("4111 1111 1111 1111") is True
    assert luhn_check("4242-4242-4242-4242") is True
    assert luhn_check("4111 1111 1111 1112") is False
    assert luhn_check("0000 0000 0000 0000") is False

    text = "Valid 4111-1111-1111-1111 and 4242424242424242, invalid 4111-1111-1111-1112."
    assert _labels_and_texts(text) == [
        ("FINANCIAL", "4111-1111-1111-1111"),
        ("FINANCIAL", "4242424242424242"),
    ]


def test_structured_tax_and_financial_codes() -> None:
    text = "PAN: ABCPK1234F, IFSC: TEST0000123, SSN: 123-45-6789, invalid SSN: 000-12-3456."
    assert _labels_and_texts(text) == [
        ("GOV_ID", "ABCPK1234F"),
        ("FINANCIAL", "TEST0000123"),
        ("GOV_ID", "123-45-6789"),
    ]


def test_ipv4_addresses() -> None:
    text = "Host 192.0.2.42 and 10.20.30.40. Ignore 10.0.0.999 and 1.2.3.4.5."
    assert _labels_and_texts(text) == [
        ("ADDRESS", "192.0.2.42"),
        ("ADDRESS", "10.20.30.40"),
    ]


def test_secrets_api_keys_jwt_bearer_and_pem() -> None:
    # Build synthetic secret-shaped strings from fragments.
    fake_api_key = "sk-" + "test-" + "ExampleFakeKey0123456789abcd"
    fake_jwt = (
        "eyJhbGciOiJIUzI1NiJ9"
        + "."
        + "eyJzdWIiOiJmYWtlLXVzZXIifQ"
        + "."
        + "fakesignature12345"
    )
    fake_aws = "AKIA" + "EXAMPLE000000000"
    fake_gh = "ghp_" + "ExampleFakeToken0123456789"
    fake_pem = "-----BEGIN " + "PRIVATE KEY-----"
    fake_bearer = "tok_" + "fake_bearer_credential_0123456789"

    text = (
        f"k={fake_api_key} jwt={fake_jwt} aws={fake_aws} gh={fake_gh} "
        f"Authorization: Bearer {fake_bearer} {fake_pem}"
    )
    results = _labels_and_texts(text)
    assert results == [
        ("SECRET_KEY", fake_api_key),
        ("SECRET_KEY", fake_jwt),
        ("SECRET_KEY", fake_aws),
        ("SECRET_KEY", fake_gh),
        ("SECRET_KEY", fake_bearer),
        ("SECRET_KEY", fake_pem),
    ]
