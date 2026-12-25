"""Deterministic regex and checksum-based baseline PII detector."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from edge_pii_shield.detectors.base import PIIDetector
from edge_pii_shield.schemas import EntitySpan, hash_text
from edge_pii_shield.spans import merge_overlapping_spans


def luhn_check(raw: str) -> bool:
    """Validate a payment card candidate using the Luhn checksum algorithm."""
    digits = raw.replace(" ", "").replace("-", "")
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    # Reject trivial uniform placeholders like "0000000000000000".
    if len(set(digits)) == 1:
        return False

    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = ord(ch) - 48
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _is_valid_e164_phone(raw: str) -> bool:
    digit_count = sum(1 for ch in raw if ch.isdigit())
    return 7 <= digit_count <= 15


@dataclass(frozen=True)
class _Rule:
    label: str
    pattern: re.Pattern[str]
    score: float
    group: int = 0
    validator: Callable[[str], bool] | None = None


_RULES: tuple[_Rule, ...] = (
    # Emails (stops cleanly before trailing sentence punctuation)
    _Rule(
        label="EMAIL",
        pattern=re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+"
            r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
            r"[A-Za-z]{2,24}\b"
        ),
        score=0.98,
    ),
    # Payment cards validated with Luhn checksum
    _Rule(
        label="FINANCIAL",
        pattern=re.compile(
            r"(?<![\dA-Za-z])"
            r"(?:\d{4}(?:[ -]\d{4}){3}(?:[ -]\d{1,3})?"
            r"|\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,3}"
            r"|\d{4}[ -]\d{6}[ -]\d{4,5}"
            r"|\d{13,19})"
            r"(?![\dA-Za-z])"
        ),
        score=0.97,
        validator=luhn_check,
    ),
    # Indian mobile numbers (e.g., "+91 90000 00000", "09000000000", "9000000000")
    _Rule(
        label="PHONE",
        pattern=re.compile(
            r"(?<![\dA-Za-z+])"
            r"(?:\+91[\s.-]?|0091[\s.-]?|0)?"
            r"(?:[6-9]\d{9}|[6-9]\d{4}[\s.-]\d{5}|[6-9]\d{2}[\s.-]\d{3}[\s.-]\d{4})"
            r"(?![\dA-Za-z])"
        ),
        score=0.90,
    ),
    # International E.164-style numbers (mandatory leading '+')
    _Rule(
        label="PHONE",
        pattern=re.compile(
            r"(?<![\dA-Za-z+])"
            r"\+(?:[1-9]\d{0,2}[\s.-]?)(?:\(?\d{1,5}\)?[\s.-]?){1,5}\d{2,4}"
            r"(?![\dA-Za-z])"
        ),
        score=0.92,
        validator=_is_valid_e164_phone,
    ),
    # Formatted 10-digit North American / generic phone numbers
    _Rule(
        label="PHONE",
        pattern=re.compile(
            r"(?<![\dA-Za-z+-])"
            r"(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
            r"(?![\dA-Za-z-])"
        ),
        score=0.88,
    ),
    # Indian PAN tax identifier (e.g., synthetic format "AAAAA0000A")
    _Rule(
        label="GOV_ID",
        pattern=re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])"),
        score=0.95,
    ),
    # Indian IFSC bank branch code (e.g., synthetic format "ABCD0000001")
    _Rule(
        label="FINANCIAL",
        pattern=re.compile(r"(?<![A-Za-z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Za-z0-9])"),
        score=0.95,
    ),
    # Hyphenated US SSN (excludes invalid area/group/serial zeros)
    _Rule(
        label="GOV_ID",
        pattern=re.compile(
            r"(?<![\dA-Za-z-])"
            r"(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}"
            r"(?![\dA-Za-z-])"
        ),
        score=0.93,
    ),
    # IPv4 network addresses (strict 0-255 octets; stops before trailing sentence period)
    _Rule(
        label="ADDRESS",
        pattern=re.compile(
            r"(?<![\dA-Za-z])(?<!\d\.)"
            r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"(?![\dA-Za-z])(?!\.\d)"
        ),
        score=0.85,
    ),
    # JWT tokens
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
            r"(?![A-Za-z0-9_-])"
        ),
        score=0.99,
    ),
    # Provider-prefixed API keys (synthetic formats matching common key prefixes)
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}"
            r"(?![A-Za-z0-9_-])"
        ),
        score=0.99,
    ),
    # Cloud access key ID pattern (e.g., synthetic prefix + 16 alphanumeric chars)
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"),
        score=0.99,
    ),
    # Code-hosting PAT token prefixes
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_])"
            r"(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})"
            r"(?![A-Za-z0-9_])"
        ),
        score=0.99,
    ),
    # Generic cloud/API key prefix
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{30,}(?![A-Za-z0-9_-])"),
        score=0.99,
    ),
    # Payment gateway prefixed live/test keys
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_])(?:pk|sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}(?![A-Za-z0-9_])"
        ),
        score=0.99,
    ),
    # Messaging workspace token prefixes
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[0-9A-Za-z-]{16,}(?![A-Za-z0-9_-])"),
        score=0.99,
    ),
    # PEM private key header or block
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----)?"
        ),
        score=0.99,
    ),
    # HTTP Authorization Bearer credential value
    _Rule(
        label="SECRET_KEY",
        pattern=re.compile(r"\bBearer[ \t]+([A-Za-z0-9._~+/=-]{20,})"),
        score=0.96,
        group=1,
    ),
)


class RegexBaselineDetector(PIIDetector):
    """Deterministic baseline detector used for hybrid recall and benchmarking."""

    name: str = "regex_baseline"

    def detect(self, text: str) -> list[EntitySpan]:
        if not text:
            return []

        candidates: list[EntitySpan] = []
        for rule in _RULES:
            for match in rule.pattern.finditer(text):
                start, end = match.span(rule.group)
                if end <= start:
                    continue
                matched_text = text[start:end]
                if rule.validator is not None and not rule.validator(matched_text):
                    continue
                candidates.append(
                    EntitySpan(
                        start=start,
                        end=end,
                        label=rule.label,
                        score=rule.score,
                        source=self.name,
                        text_hash=hash_text(matched_text),
                    )
                )

        return merge_overlapping_spans(candidates, source_text=text)
