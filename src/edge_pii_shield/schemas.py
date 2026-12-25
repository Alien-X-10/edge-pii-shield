"""Core Pydantic data models and privacy-safe hashing utilities."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_HASH_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")
_TRUNCATED_HASH_RE = re.compile(r"^[0-9a-f]{8,32}$")
_LABEL_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def hash_text(value: str, *, length: int = 16) -> str:
    """Return a truncated lowercase SHA-256 hex digest for privacy-safe auditing."""
    if not (8 <= length <= 32):
        raise ValueError("Truncated hash length must be between 8 and 32 hex characters.")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


class EntitySpan(BaseModel):
    """A detected character-level PII span within an input text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    label: str
    score: float = Field(ge=0.0, le=1.0)
    source: str
    text_hash: str

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not _LABEL_RE.match(normalized):
            raise ValueError(f"Invalid canonical entity label: '{value}'.")
        return normalized

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Span source must be non-empty.")
        return stripped

    @field_validator("text_hash")
    @classmethod
    def _validate_text_hash(cls, value: str) -> str:
        if not _HASH_HEX_RE.match(value):
            raise ValueError("text_hash must be a lowercase SHA-256 hex digest (8-64 chars).")
        return value

    @model_validator(mode="after")
    def _validate_bounds(self) -> EntitySpan:
        if self.end <= self.start:
            raise ValueError(
                f"Span end ({self.end}) must be strictly greater than start ({self.start})."
            )
        return self


class AuditEvent(BaseModel):
    """Privacy-safe audit record that strictly forbids raw plaintext PII."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    session_id: str
    event_type: Literal["redact", "rehydrate"] = "redact"
    entity_count: int = Field(ge=0)
    entity_type_counts: dict[str, int] = Field(default_factory=dict)
    entity_hashes: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("session_id must be non-empty.")
        return value

    @field_validator("entity_type_counts")
    @classmethod
    def _validate_entity_type_counts(cls, value: dict[str, int]) -> dict[str, int]:
        for label, count in value.items():
            if not _LABEL_RE.match(label):
                raise ValueError(f"Invalid entity type key in AuditEvent: '{label}'.")
            if count < 0:
                raise ValueError(f"Entity count for '{label}' must be non-negative.")
        return value

    @field_validator("entity_hashes")
    @classmethod
    def _validate_entity_hashes(cls, value: list[str]) -> list[str]:
        for item in value:
            if not _TRUNCATED_HASH_RE.match(item):
                raise ValueError(
                    "AuditEvent entity_hashes must contain truncated SHA-256 hex digests "
                    "(8-32 lowercase hex characters)."
                )
        return value

    @model_validator(mode="after")
    def _validate_counts(self) -> AuditEvent:
        if self.entity_type_counts:
            total = sum(self.entity_type_counts.values())
            if total != self.entity_count:
                raise ValueError(
                    f"entity_count ({self.entity_count}) must equal sum of "
                    f"entity_type_counts ({total})."
                )
        elif self.event_type == "redact" and self.entity_count != 0:
            raise ValueError(
                "Redact AuditEvent with non-zero entity_count must include entity_type_counts."
            )
        return self


class RedactionResult(BaseModel):
    """Result returned by PrivacyFirewall.redact()."""

    model_config = ConfigDict(extra="forbid")

    redacted_text: str
    session_id: str
    spans: list[EntitySpan]
    latency_ms: float = Field(ge=0.0)
    audit_event: AuditEvent | None = None


class RehydrationResult(BaseModel):
    """Result returned by TokenVault.rehydrate() and PrivacyFirewall.rehydrate()."""

    model_config = ConfigDict(extra="forbid")

    text: str
    session_id: str
    restored_count: int = Field(ge=0)
    unresolved_tokens: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0, default=0.0)
