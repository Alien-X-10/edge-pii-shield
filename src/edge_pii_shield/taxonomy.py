"""Canonical PII taxonomy, BIO mappings, and external label normalization."""

from __future__ import annotations

import re
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_LABELS_PATH = Path(__file__).resolve().parents[2] / "configs" / "labels.yaml"

_SEPARATOR_RE = re.compile(r"[\s\-]+")
_BIO_PREFIX_RE = re.compile(r"^([BIULSE])[-_](.+)$")


class SensitivityTier(StrEnum):
    """RedactionBench-style entity sensitivity tier."""

    MANDATORY = "MANDATORY"
    CONTEXTUAL = "CONTEXTUAL"


class EntitySpec(BaseModel):
    """Metadata specification for a canonical PII entity type."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    tier: SensitivityTier
    priority: int = Field(ge=0)
    description: str = ""
    aliases: tuple[str, ...] = ()


def _normalize_key(raw: str) -> str:
    """Normalize a label token for case- and separator-insensitive lookup."""
    return _SEPARATOR_RE.sub("_", raw.strip()).upper()


class Taxonomy:
    """Loaded canonical BIO taxonomy with deterministic ID mappings and aliases."""

    def __init__(
        self,
        *,
        version: int,
        outside_label: str,
        entities: list[EntitySpec],
    ) -> None:
        if not entities:
            raise ValueError("Taxonomy must define at least one entity type.")

        self.version = version
        self.outside_label = outside_label.strip().upper()

        entity_map: dict[str, EntitySpec] = {}
        alias_map: dict[str, str] = {}
        bio_labels: list[str] = [self.outside_label]

        for spec in entities:
            canon = _normalize_key(spec.name)
            if canon == self.outside_label:
                raise ValueError(f"Entity name cannot match outside label '{self.outside_label}'.")
            if canon in entity_map:
                raise ValueError(f"Duplicate canonical entity name: '{canon}'.")

            normalized_spec = spec.model_copy(
                update={
                    "name": canon,
                    "aliases": tuple(_normalize_key(alias) for alias in spec.aliases),
                }
            )
            entity_map[canon] = normalized_spec

            if canon in alias_map and alias_map[canon] != canon:
                raise ValueError(
                    f"Canonical entity '{canon}' conflicts with alias for '{alias_map[canon]}'."
                )
            alias_map[canon] = canon

            for alias in normalized_spec.aliases:
                if not alias or alias == self.outside_label:
                    raise ValueError(
                        f"Invalid alias '{alias}' for entity '{canon}'."
                    )
                existing = alias_map.get(alias)
                if existing is not None and existing != canon:
                    raise ValueError(
                        f"Conflicting alias '{alias}' mapped to both '{existing}' and '{canon}'."
                    )
                alias_map[alias] = canon

            bio_labels.append(f"B-{canon}")
            bio_labels.append(f"I-{canon}")

        self.entities: dict[str, EntitySpec] = entity_map
        self.entity_names: tuple[str, ...] = tuple(entity_map.keys())
        self.alias_map: dict[str, str] = alias_map
        self.bio_labels: tuple[str, ...] = tuple(bio_labels)
        self.label2id: dict[str, int] = {label: idx for idx, label in enumerate(self.bio_labels)}
        self.id2label: dict[int, str] = {idx: label for idx, label in enumerate(self.bio_labels)}

    @property
    def priority_map(self) -> dict[str, int]:
        """Return mapping from canonical entity name to merge priority."""
        return {name: spec.priority for name, spec in self.entities.items()}

    def normalize_label(self, raw_label: str) -> str | None:
        """Normalize an external dataset label (with or without BIO/BILOU prefix).

        Returns the canonical entity name, or ``None`` for ``O`` / unknown labels.
        """
        key = _normalize_key(raw_label)
        if not key or key == self.outside_label:
            return None

        # Check full normalized key first so aliases like "E_MAIL" are not stripped.
        direct = self.alias_map.get(key)
        if direct is not None:
            return direct

        match = _BIO_PREFIX_RE.match(key)
        if match:
            inner = match.group(2)
            if inner == self.outside_label:
                return None
            return self.alias_map.get(inner)

        return None

    def normalize_bio_label(self, raw_bio_label: str) -> str:
        """Normalize an external BIO/BILOU/IOBES tag to canonical BIO form.

        ``U-`` / ``S-`` map to ``B-``; ``L-`` / ``E-`` map to ``I-``; unmapped tags map to ``O``.
        """
        key = _normalize_key(raw_bio_label)
        if not key or key == self.outside_label:
            return self.outside_label

        # Check full key first so unprefixed aliases such as "E_MAIL" become "B-EMAIL".
        direct = self.alias_map.get(key)
        if direct is not None:
            return f"B-{direct}"

        match = _BIO_PREFIX_RE.match(key)
        if match:
            raw_prefix, inner = match.group(1), match.group(2)
            canon = self.alias_map.get(inner)
            if canon is None:
                return self.outside_label
            bio_prefix = "B" if raw_prefix in {"B", "U", "S"} else "I"
            return f"{bio_prefix}-{canon}"

        return self.outside_label

    def get_spec(self, label: str) -> EntitySpec:
        """Return the EntitySpec for a canonical entity name or known alias."""
        canon = self.normalize_label(label)
        if canon is None:
            raise KeyError(f"Unknown canonical entity label: '{label}'.")
        return self.entities[canon]

    def get_priority(self, label: str, *, default: int | None = None) -> int:
        """Return merge priority for an entity label (higher wins)."""
        canon = self.normalize_label(label)
        if canon is None:
            if default is not None:
                return default
            raise KeyError(f"Unknown canonical entity label: '{label}'.")
        return self.entities[canon].priority

    def get_tier(self, label: str) -> SensitivityTier:
        """Return sensitivity tier (MANDATORY vs CONTEXTUAL) for an entity label."""
        return self.get_spec(label).tier

    def is_mandatory(self, label: str) -> bool:
        """Return True if the entity belongs to the MANDATORY sensitivity tier."""
        return self.get_tier(label) == SensitivityTier.MANDATORY


def load_taxonomy(config_path: Path | str | None = None) -> Taxonomy:
    """Load canonical PII taxonomy from a YAML configuration file."""
    path = Path(config_path) if config_path is not None else DEFAULT_LABELS_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at root of taxonomy config: {path}")

    version = int(raw.get("version", 1))
    outside_label = str(raw.get("outside_label", "O"))
    raw_entities = raw.get("entities")
    if not isinstance(raw_entities, list):
        raise ValueError(f"Expected 'entities' list in taxonomy config: {path}")

    specs = [EntitySpec.model_validate(item) for item in raw_entities]
    return Taxonomy(version=version, outside_label=outside_label, entities=specs)


@lru_cache(maxsize=1)
def get_default_taxonomy() -> Taxonomy:
    """Return the cached default repository taxonomy from ``configs/labels.yaml``."""
    return load_taxonomy(DEFAULT_LABELS_PATH)
