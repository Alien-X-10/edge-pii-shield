"""Thread-safe, session-scoped reversible token vault with TTL expiration."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from edge_pii_shield.schemas import EntitySpan, RehydrationResult
from edge_pii_shield.taxonomy import get_default_taxonomy

_WHITESPACE_RE = re.compile(r"\s+")
_PHONE_STRIP_RE = re.compile(r"[\s\-\(\)\.]")
_ID_STRIP_RE = re.compile(r"[\s\-]+")


def _build_token_pattern() -> re.Pattern[str]:
    names = "|".join(re.escape(name) for name in get_default_taxonomy().entity_names)
    return re.compile(rf"\[(?:{names})_[1-9][0-9]*\]")


_DEFAULT_TOKEN_RE = _build_token_pattern()


def normalize_entity_value(label: str, value: str) -> str:
    """Normalize an entity surface form for session-level deduplication.

    Normalization is entity-aware so equivalent mentions reuse the same placeholder
    while case-sensitive credentials remain distinct.
    """
    canon = label.strip().upper()
    stripped = value.strip()

    if canon == "SECRET_KEY":
        return stripped
    if canon == "EMAIL":
        return stripped.casefold()
    if canon == "PHONE":
        return _PHONE_STRIP_RE.sub("", stripped)
    if canon in {"GOV_ID", "FINANCIAL"}:
        return _ID_STRIP_RE.sub("", stripped).upper()
    return _WHITESPACE_RE.sub(" ", stripped).casefold()


@dataclass
class _SessionState:
    expires_at: float
    value_to_token: dict[tuple[str, str], str] = field(default_factory=dict)
    token_to_value: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)


class TokenVault:
    """Thread-safe, TTL-expiring vault mapping PII values to session placeholders."""

    def __init__(
        self,
        ttl_seconds: float = 3600.0,
        *,
        clock: Callable[[], float] | None = None,
        entity_labels: Sequence[str] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}.")
        self._ttl_seconds = float(ttl_seconds)
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}

        if entity_labels is None:
            self._token_re = _DEFAULT_TOKEN_RE
        else:
            escaped = "|".join(re.escape(lbl.strip().upper()) for lbl in entity_labels)
            self._token_re = re.compile(rf"\[(?:{escaped})_[1-9][0-9]*\]")

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if not session_id or not session_id.strip():
            raise ValueError("session_id must be non-empty.")

    def _purge_expired_locked(self, now: float) -> int:
        expired_ids = [
            sid for sid, state in self._sessions.items() if now >= state.expires_at
        ]
        for sid in expired_ids:
            del self._sessions[sid]
        return len(expired_ids)

    def _get_or_create_session_locked(self, session_id: str, now: float) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState(expires_at=now + self._ttl_seconds)
            self._sessions[session_id] = state
        return state

    def purge_expired(self) -> int:
        """Delete all expired sessions and return the number purged."""
        with self._lock:
            return self._purge_expired_locked(self._clock())

    def clear_session(self, session_id: str) -> bool:
        """Remove a specific session from the vault. Returns True if it existed."""
        self._validate_session_id(session_id)
        with self._lock:
            self._purge_expired_locked(self._clock())
            return self._sessions.pop(session_id, None) is not None

    def active_session_count(self) -> int:
        """Return the number of currently active (non-expired) sessions."""
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._sessions)

    def session_token_count(self, session_id: str) -> int:
        """Return the number of stored placeholders for an active session."""
        self._validate_session_id(session_id)
        with self._lock:
            self._purge_expired_locked(self._clock())
            state = self._sessions.get(session_id)
            return len(state.token_to_value) if state is not None else 0

    def get_or_create_token(self, session_id: str, label: str, value: str) -> str:
        """Return the existing placeholder for a normalized entity or allocate a new one."""
        self._validate_session_id(session_id)
        canon_label = label.strip().upper()
        if not canon_label:
            raise ValueError("Entity label must be non-empty.")

        norm_key = (canon_label, normalize_entity_value(canon_label, value))

        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            state = self._get_or_create_session_locked(session_id, now)

            existing = state.value_to_token.get(norm_key)
            if existing is not None:
                return existing

            next_idx = state.counters.get(canon_label, 0) + 1
            state.counters[canon_label] = next_idx
            token = f"[{canon_label}_{next_idx}]"

            state.value_to_token[norm_key] = token
            state.token_to_value[token] = value
            return token

    def redact_spans(
        self,
        text: str,
        spans: Sequence[EntitySpan],
        session_id: str,
    ) -> str:
        """Replace non-overlapping entity spans in ``text`` with session placeholders."""
        self._validate_session_id(session_id)
        if not spans:
            return text

        ordered = sorted(spans, key=lambda s: (s.start, s.end))
        text_len = len(text)

        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            state = self._get_or_create_session_locked(session_id, now)

            parts: list[str] = []
            cursor = 0
            for span in ordered:
                if span.end > text_len:
                    raise ValueError(
                        f"Span [{span.start}, {span.end}) exceeds text length {text_len}."
                    )
                if span.start < cursor:
                    raise ValueError(
                        f"Overlapping spans passed to redact_spans at offset {span.start} "
                        f"(cursor at {cursor}). Merge spans first."
                    )

                raw_value = text[span.start : span.end]
                norm_key = (span.label, normalize_entity_value(span.label, raw_value))
                token = state.value_to_token.get(norm_key)
                if token is None:
                    next_idx = state.counters.get(span.label, 0) + 1
                    state.counters[span.label] = next_idx
                    token = f"[{span.label}_{next_idx}]"
                    state.value_to_token[norm_key] = token
                    state.token_to_value[token] = raw_value

                parts.append(text[cursor : span.start])
                parts.append(token)
                cursor = span.end

            parts.append(text[cursor:])
            return "".join(parts)

    def rehydrate(self, text: str, session_id: str) -> RehydrationResult:
        """Restore placeholders in a single left-to-right pass to prevent corruption.

        Single-pass regex matching guarantees:
        - Partial matches (e.g. ``[PERSON_1]`` inside ``[PERSON_10]``) never collide.
        - Restored values containing placeholder-like strings are never re-expanded.
        - Unknown or expired placeholders remain intact and are reported in ``unresolved_tokens``.
        """
        self._validate_session_id(session_id)
        t0 = time.perf_counter()

        with self._lock:
            self._purge_expired_locked(self._clock())
            state = self._sessions.get(session_id)
            token_map = dict(state.token_to_value) if state is not None else {}

        restored_count = 0
        unresolved: list[str] = []

        def _replace(match: re.Match[str]) -> str:
            nonlocal restored_count
            token = match.group(0)
            original = token_map.get(token)
            if original is None:
                if token not in unresolved:
                    unresolved.append(token)
                return token
            restored_count += 1
            return original

        restored_text = self._token_re.sub(_replace, text)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return RehydrationResult(
            text=restored_text,
            session_id=session_id,
            restored_count=restored_count,
            unresolved_tokens=unresolved,
            latency_ms=latency_ms,
        )
