"""Unit tests for the canonical PII taxonomy and BIO label utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from edge_pii_shield.taxonomy import (
    SensitivityTier,
    get_default_taxonomy,
    load_taxonomy,
)

EXPECTED_ENTITIES = (
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "GOV_ID",
    "FINANCIAL",
    "MEDICAL",
    "ORG",
    "SECRET_KEY",
)


def test_default_taxonomy_contains_all_canonical_entities() -> None:
    taxonomy = get_default_taxonomy()
    assert taxonomy.entity_names == EXPECTED_ENTITIES
    assert taxonomy.outside_label == "O"

    # Deterministic BIO mappings: 1 outside label + 9 * 2 (B/I) = 19
    assert len(taxonomy.bio_labels) == 19
    assert taxonomy.label2id["O"] == 0
    assert taxonomy.id2label[0] == "O"
    assert len(taxonomy.label2id) == len(taxonomy.id2label) == 19

    for idx, label in taxonomy.id2label.items():
        assert taxonomy.label2id[label] == idx

    for entity in EXPECTED_ENTITIES:
        b_id = taxonomy.label2id[f"B-{entity}"]
        i_id = taxonomy.label2id[f"I-{entity}"]
        assert i_id == b_id + 1


def test_sensitivity_tiers_and_priorities() -> None:
    taxonomy = get_default_taxonomy()

    assert taxonomy.get_tier("SECRET_KEY") == SensitivityTier.MANDATORY
    assert taxonomy.is_mandatory("GOV_ID") is True
    assert taxonomy.is_mandatory("FINANCIAL") is True
    assert taxonomy.is_mandatory("EMAIL") is True
    assert taxonomy.is_mandatory("PHONE") is True
    assert taxonomy.is_mandatory("MEDICAL") is True

    assert taxonomy.get_tier("PERSON") == SensitivityTier.CONTEXTUAL
    assert taxonomy.get_tier("ADDRESS") == SensitivityTier.CONTEXTUAL
    assert taxonomy.get_tier("ORG") == SensitivityTier.CONTEXTUAL
    assert taxonomy.is_mandatory("ORG") is False

    # Priority ordering invariants for conflict resolution
    assert taxonomy.get_priority("SECRET_KEY") > taxonomy.get_priority("GOV_ID")
    assert taxonomy.get_priority("GOV_ID") > taxonomy.get_priority("FINANCIAL")
    assert taxonomy.get_priority("FINANCIAL") > taxonomy.get_priority("EMAIL")
    assert taxonomy.get_priority("EMAIL") > taxonomy.get_priority("PHONE")
    assert taxonomy.get_priority("PERSON") > taxonomy.get_priority("ORG")


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("PERSON", "PERSON"),
        ("B-PER", "PERSON"),
        ("I-FIRST_NAME", "PERSON"),
        ("firstname", "PERSON"),
        ("E_MAIL", "EMAIL"),
        ("B-email-address", "EMAIL"),
        ("phone_number", "PHONE"),
        ("L-MOBILE", "PHONE"),
        ("U-CITY", "ADDRESS"),
        ("IPV4", "ADDRESS"),
        ("S-SSN", "GOV_ID"),
        ("pan_number", "GOV_ID"),
        ("I-CREDITCARDNUMBER", "FINANCIAL"),
        ("ifsc_code", "FINANCIAL"),
        ("MRN", "MEDICAL"),
        ("company-name", "ORG"),
        ("E-API_KEY", "SECRET_KEY"),
        ("bearer token", "SECRET_KEY"),
        ("O", None),
        ("UNKNOWN_TAG", None),
        ("", None),
    ],
)
def test_normalize_label(raw_label: str, expected: str | None) -> None:
    taxonomy = get_default_taxonomy()
    assert taxonomy.normalize_label(raw_label) == expected


@pytest.mark.parametrize(
    ("raw_bio", "expected"),
    [
        ("O", "O"),
        ("", "O"),
        ("B-PER", "B-PERSON"),
        ("I-LAST_NAME", "I-PERSON"),
        ("U-EMAIL_ADDRESS", "B-EMAIL"),
        ("S-PHONE_NUMBER", "B-PHONE"),
        ("L-COMPANYNAME", "I-ORG"),
        ("E-API_KEY", "I-SECRET_KEY"),
        ("E_MAIL", "B-EMAIL"),
        ("B-UNKNOWN", "O"),
    ],
)
def test_normalize_bio_label(raw_bio: str, expected: str) -> None:
    taxonomy = get_default_taxonomy()
    assert taxonomy.normalize_bio_label(raw_bio) == expected


def test_unknown_priority_handling() -> None:
    taxonomy = get_default_taxonomy()
    assert taxonomy.get_priority("NON_EXISTENT", default=0) == 0
    with pytest.raises(KeyError):
        taxonomy.get_priority("NON_EXISTENT")


def test_conflicting_alias_raises(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad_labels.yaml"
    bad_config.write_text(
        """
version: 1
outside_label: O
entities:
  - name: PERSON
    tier: CONTEXTUAL
    priority: 50
    aliases: [DUP_ALIAS]
  - name: ORG
    tier: CONTEXTUAL
    priority: 40
    aliases: [DUP_ALIAS]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting alias"):
        load_taxonomy(bad_config)
