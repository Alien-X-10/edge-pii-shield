"""End-to-end Reversible Edge Privacy Firewall pipeline."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from edge_pii_shield.detectors.base import PIIDetector
from edge_pii_shield.detectors.onnx_detector import REQUIRED_BUNDLE_FILES, ONNXPIIDetector
from edge_pii_shield.detectors.regex_baseline import RegexBaselineDetector
from edge_pii_shield.schemas import (
    AuditEvent,
    EntitySpan,
    RedactionResult,
    RehydrationResult,
)
from edge_pii_shield.spans import merge_overlapping_spans
from edge_pii_shield.taxonomy import Taxonomy, get_default_taxonomy
from edge_pii_shield.vault import TokenVault

logger = logging.getLogger(__name__)

DEFAULT_BUNDLE_DIR = Path(__file__).resolve().parents[2] / "models" / "export_bundle"


class PrivacyFirewall:
    """Orchestrates detectors, span merging, reversible vaulting, and audit events."""

    def __init__(
        self,
        detectors: Sequence[PIIDetector] | None = None,
        vault: TokenVault | None = None,
        taxonomy: Taxonomy | None = None,
        audit_sink: Callable[[AuditEvent], None] | None = None,
        *,
        mode: str | None = None,
        model_info: dict[str, Any] | None = None,
    ) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else get_default_taxonomy()
        self.detectors: tuple[PIIDetector, ...] = (
            tuple(detectors) if detectors is not None else (RegexBaselineDetector(),)
        )
        self.vault = (
            vault
            if vault is not None
            else TokenVault(entity_labels=self.taxonomy.entity_names)
        )
        self.audit_sink = audit_sink

        if mode is not None:
            self.mode = mode
        else:
            has_onnx = any(isinstance(det, ONNXPIIDetector) for det in self.detectors)
            has_regex = any(isinstance(det, RegexBaselineDetector) for det in self.detectors)
            if has_onnx and has_regex:
                self.mode = "hybrid_onnx_regex"
            elif has_onnx:
                self.mode = "onnx_only"
            else:
                self.mode = "regex_fallback"

        if model_info is not None:
            self.model_info: dict[str, Any] | None = dict(model_info)
        else:
            onnx_det = next(
                (det for det in self.detectors if isinstance(det, ONNXPIIDetector)),
                None,
            )
            self.model_info = onnx_det.metadata() if onnx_det is not None else None

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path | str | None = None,
        enable_regex_guard: bool = True,
        vault_ttl_seconds: float = 1800.0,
        *,
        intra_op_num_threads: int = 0,
        threshold: float | None = None,
        taxonomy: Taxonomy | None = None,
        audit_sink: Callable[[AuditEvent], None] | None = None,
        warmup: bool = True,
    ) -> PrivacyFirewall:
        """Build a hybrid ONNX + Regex firewall when bundle artifacts exist, else fall back.

        Falls back gracefully to ``[RegexBaselineDetector]`` (``mode="regex_fallback"``)
        when ``model_int8.onnx``, ``tokenizer.json``, or ``inference_config.json`` is not
        yet present in ``bundle_dir`` (default: ``models/export_bundle``).
        """
        tax = taxonomy if taxonomy is not None else get_default_taxonomy()
        vault = TokenVault(ttl_seconds=vault_ttl_seconds, entity_labels=tax.entity_names)
        resolved_dir = Path(bundle_dir) if bundle_dir is not None else DEFAULT_BUNDLE_DIR

        missing_files = [
            fname for fname in REQUIRED_BUNDLE_FILES if not (resolved_dir / fname).is_file()
        ]
        if missing_files:
            logger.info(
                "ONNX bundle incomplete at %s (missing: %s); falling back to regex_fallback mode.",
                resolved_dir,
                ", ".join(missing_files),
            )
            return cls(
                detectors=[RegexBaselineDetector()],
                vault=vault,
                taxonomy=tax,
                audit_sink=audit_sink,
                mode="regex_fallback",
                model_info={
                    "status": "fallback",
                    "bundle_dir": str(resolved_dir),
                    "missing_files": missing_files,
                },
            )

        onnx_detector = ONNXPIIDetector(
            resolved_dir,
            threshold=threshold,
            intra_op_num_threads=intra_op_num_threads,
            taxonomy=tax,
        )
        if warmup:
            warmup_ms = onnx_detector.warmup()
            logger.info(
                "Loaded INT8 ONNX detector (%s, %.2f MB) and warmed up in %.2f ms.",
                onnx_detector.model_name,
                onnx_detector.metadata()["file_size_mb"],
                warmup_ms,
            )

        detectors: list[PIIDetector] = [onnx_detector]
        mode = "onnx_only"
        if enable_regex_guard:
            detectors.append(RegexBaselineDetector())
            mode = "hybrid_onnx_regex"

        return cls(
            detectors=detectors,
            vault=vault,
            taxonomy=tax,
            audit_sink=audit_sink,
            mode=mode,
            model_info=onnx_detector.metadata(),
        )

    def active_session_count(self) -> int:
        """Return the number of active (non-expired) sessions in the vault."""
        return self.vault.active_session_count()

    def redact(self, text: str, session_id: str) -> RedactionResult:
        """Detect PII spans, merge overlaps, redact via vault, and emit audit metadata."""
        t0 = time.perf_counter()

        raw_spans: list[EntitySpan] = []
        for detector in self.detectors:
            raw_spans.extend(detector.detect(text))

        merged_spans = merge_overlapping_spans(
            raw_spans,
            priority_map=self.taxonomy.priority_map,
            source_text=text,
        )

        redacted_text = self.vault.redact_spans(text, merged_spans, session_id=session_id)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        type_counts = dict(sorted(Counter(span.label for span in merged_spans).items()))
        audit_event = AuditEvent(
            session_id=session_id,
            event_type="redact",
            entity_count=len(merged_spans),
            entity_type_counts=type_counts,
            entity_hashes=[span.text_hash for span in merged_spans],
            sources=sorted({span.source for span in merged_spans}),
            latency_ms=latency_ms,
        )

        if self.audit_sink is not None:
            self.audit_sink(audit_event)

        return RedactionResult(
            redacted_text=redacted_text,
            session_id=session_id,
            spans=merged_spans,
            latency_ms=latency_ms,
            audit_event=audit_event,
        )

    def rehydrate(self, text: str, session_id: str) -> RehydrationResult:
        """Safely restore session placeholders and emit a privacy-safe audit event."""
        result = self.vault.rehydrate(text, session_id=session_id)

        if self.audit_sink is not None:
            audit_event = AuditEvent(
                session_id=session_id,
                event_type="rehydrate",
                entity_count=result.restored_count,
                entity_type_counts={},
                entity_hashes=[],
                sources=["vault"],
                latency_ms=result.latency_ms,
            )
            self.audit_sink(audit_event)

        return result
