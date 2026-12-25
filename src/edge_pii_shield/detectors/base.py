"""Abstract interface for PII detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

from edge_pii_shield.schemas import EntitySpan


class PIIDetector(ABC):
    """Base interface implemented by deterministic and neural PII detectors."""

    name: str = "detector"

    @abstractmethod
    def detect(self, text: str) -> list[EntitySpan]:
        """Detect PII spans within ``text`` and return character-level EntitySpan objects."""
