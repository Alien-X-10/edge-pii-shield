"""edge-pii-shield: Zero-cost, local-first Reversible Edge Privacy Firewall."""

from edge_pii_shield.detectors import ONNXPIIDetector, PIIDetector, RegexBaselineDetector
from edge_pii_shield.pipeline import PrivacyFirewall
from edge_pii_shield.schemas import (
    AuditEvent,
    EntitySpan,
    RedactionResult,
    RehydrationResult,
    hash_text,
)
from edge_pii_shield.spans import bio_logits_to_spans, merge_overlapping_spans
from edge_pii_shield.taxonomy import (
    EntitySpec,
    SensitivityTier,
    Taxonomy,
    get_default_taxonomy,
    load_taxonomy,
)
from edge_pii_shield.vault import TokenVault

__all__ = [
    "AuditEvent",
    "EntitySpan",
    "EntitySpec",
    "ONNXPIIDetector",
    "PIIDetector",
    "PrivacyFirewall",
    "RedactionResult",
    "RegexBaselineDetector",
    "RehydrationResult",
    "SensitivityTier",
    "Taxonomy",
    "TokenVault",
    "bio_logits_to_spans",
    "get_default_taxonomy",
    "hash_text",
    "load_taxonomy",
    "merge_overlapping_spans",
]
