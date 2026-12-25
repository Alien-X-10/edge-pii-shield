"""Unit tests for Phase 2 data adapters, BIO alignment, splitting, config, and notebook."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from kaggle.data_pipeline import (
    UnifiedRecord,
    adapt_ai4privacy_record,
    adapt_nemotron_record,
    align_spans_to_tokens,
    assert_no_split_leakage,
    find_split_leakage,
    load_hf_records,
    split_records_by_group,
)
from kaggle.train_t4 import build_class_weights, load_train_config
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from edge_pii_shield.taxonomy import get_default_taxonomy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mock_sliding_tokenizer() -> Any:
    """Deterministic HF-style callable tokenizer returning offsets and sliding windows."""

    def _tokenize(
        text: str,
        *,
        truncation: bool = True,
        max_length: int = 8,
        stride: int = 2,
        return_overflowing_tokens: bool = True,
        return_offsets_mapping: bool = True,
        padding: bool = False,
    ) -> dict[str, Any]:
        del truncation, padding
        token_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        content_len = max_length - 2  # reserve [CLS] and [SEP]
        step = max(1, content_len - stride)

        windows_ids: list[list[int]] = []
        windows_mask: list[list[int]] = []
        windows_offsets: list[list[tuple[int, int]]] = []

        start_idx = 0
        while True:
            chunk = token_spans[start_idx : start_idx + content_len]
            offsets = [(0, 0), *chunk, (0, 0)]
            ids = [101, *[idx + 1000 for idx in range(len(chunk))], 102]
            mask = [1] * len(ids)
            windows_ids.append(ids)
            windows_mask.append(mask)
            windows_offsets.append(offsets)
            if not return_overflowing_tokens or start_idx + content_len >= len(token_spans):
                break
            start_idx += step

        out: dict[str, Any] = {
            "input_ids": windows_ids,
            "attention_mask": windows_mask,
        }
        if return_offsets_mapping:
            out["offset_mapping"] = windows_offsets
        return out

    return _tokenize


def _make_legacy_tokenizers_0x() -> Any:
    """Duck-typed legacy tokenizers 0.x Tokenizer supporting offsets & overflowing windows."""

    class _LegacyTokenizer:
        def __init__(self) -> None:
            self.truncation: dict[str, Any] | None = None

        def enable_truncation(
            self,
            max_length: int,
            stride: int = 0,
            strategy: str = "longest_first",
            direction: str = "right",
        ) -> None:
            self.truncation = {
                "max_length": max_length,
                "stride": stride,
                "strategy": strategy,
                "direction": direction,
            }

        def no_truncation(self) -> None:
            self.truncation = None

        def encode(self, text: str, add_special_tokens: bool = True) -> Any:
            del add_special_tokens
            assert self.truncation is not None
            max_len = int(self.truncation["max_length"])
            stride = int(self.truncation["stride"])
            content_len = max_len - 2
            step = max(1, content_len - stride)
            token_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

            encodings = []
            idx = 0
            while True:
                chunk = token_spans[idx : idx + content_len]
                offsets = [(0, 0), *chunk, (0, 0)]
                encodings.append(
                    SimpleNamespace(
                        ids=[1, *[k + 10 for k in range(len(chunk))], 2],
                        attention_mask=[1] * len(offsets),
                        offsets=offsets,
                        type_ids=[0] * len(offsets),
                        special_tokens_mask=[1, *([0] * len(chunk)), 1],
                        overflowing=[],
                    )
                )
                if idx + content_len >= len(token_spans):
                    break
                idx += step

            primary = encodings[0]
            primary.overflowing = encodings[1:]
            return primary

    return _LegacyTokenizer()


def test_adapt_ai4privacy_record_normalizes_merges_and_drops_invalid() -> None:
    text = "Alice Smith emailed alice@example.com about order 99."
    alice_start = text.index("Alice")
    alice_end = alice_start + len("Alice")
    smith_start = text.index("Smith")
    smith_end = smith_start + len("Smith")
    email_start = text.index("alice@example.com")
    email_end = email_start + len("alice@example.com")

    row = {
        "source_text": text,
        "language": "en",
        "privacy_mask": [
            {"start": alice_start, "end": alice_end, "label": "FIRSTNAME"},
            {"start": smith_start, "end": smith_end, "label": "LASTNAME"},
            {"start": email_start - 1, "end": email_end + 1, "label": "EMAIL_ADDRESS"},
            # Conflicting lower-priority label over the email span must lose to EMAIL.
            {"start": email_start, "end": email_end, "label": "COMPANYNAME"},
            # Unknown / unmapped label dropped.
            {"start": 44, "end": 49, "label": "UNKNOWN_CUSTOM_TYPE"},
            # Out-of-bounds and reversed spans dropped safely.
            {"start": -1, "end": 4, "label": "PERSON"},
            {"start": 10, "end": 5, "label": "PERSON"},
            {"start": 0, "end": 999, "label": "PERSON"},
        ],
    }

    rec = adapt_ai4privacy_record(row, allowed_languages=["en"])
    assert rec is not None
    assert rec.source == "ai4privacy"
    assert rec.split_group.startswith("ai4privacy:")
    assert [(text[s:e], label) for s, e, label in rec.spans] == [
        ("Alice Smith", "PERSON"),
        ("alice@example.com", "EMAIL"),
    ]

    # Language filter rejects non-matching rows cleanly.
    assert adapt_ai4privacy_record({**row, "language": "de"}, allowed_languages=["en"]) is None

    # JSON-serialized privacy_mask is parsed gracefully.
    json_row = {
        "source_text": text,
        "privacy_mask": json.dumps(
            [{"start": email_start, "end": email_end, "label": "EMAIL"}]
        ),
    }
    rec_json = adapt_ai4privacy_record(json_row)
    assert rec_json is not None
    assert rec_json.spans == [(email_start, email_end, "EMAIL")]


def test_adapt_nemotron_record_resilient_schemas_and_mismatch_guard() -> None:
    text = "Patient Rohan Nair card 4111-1111-1111-1111 api sk-test-FakeKey000111222333"
    name_s = text.index("Rohan Nair")
    card_s = text.index("4111-1111-1111-1111")
    key_s = text.index("sk-test-FakeKey000111222333")

    # Alternate Nemotron-style field names + Python literal string annotations.
    annotations_repr = str(
        [
            {
                "start_idx": name_s,
                "end_idx": name_s + len("Rohan Nair"),
                "entity_type": "person_name",
                "entity_text": "Rohan Nair",
            },
            {
                "char_start": card_s,
                "char_end": card_s + len("4111-1111-1111-1111"),
                "category": "credit_debit_card",
                "value": "4111-1111-1111-1111",
            },
            {
                "begin": key_s,
                "stop": key_s + len("sk-test-FakeKey000111222333"),
                "tag": "API_KEY",
                "text": "WRONG_TEXT_MISMATCH",
            },
            {
                "start": key_s,
                "end": key_s + len("sk-test-FakeKey000111222333"),
                "label": "DATE_OF_BIRTH",
            },
        ]
    )

    row = {"document": text, "entities": annotations_repr, "document_id": "doc-42"}
    rec = adapt_nemotron_record(row)
    assert rec is not None
    assert rec.source == "nemotron_pii"
    assert rec.split_group == "nemotron_pii:doc-42"
    # Mismatched span text and unmapped DATE_OF_BIRTH must both be dropped safely.
    assert [(text[s:e], label) for s, e, label in rec.spans] == [
        ("Rohan Nair", "PERSON"),
        ("4111-1111-1111-1111", "FINANCIAL"),
    ]


def test_load_hf_records_optional_graceful_fallback() -> None:
    # Since datasets is not installed in the lightweight local .venv, optional loads
    # must gracefully return [] while required loads raise RuntimeError.
    assert load_hf_records("nvidia/Nemotron-PII", adapter="nemotron_pii", required=False) == []
    with pytest.raises(RuntimeError, match="datasets"):
        load_hf_records("ai4privacy/pii-masking-300k", adapter="ai4privacy", required=True)


def test_align_spans_to_tokens_sliding_window_and_special_tokens() -> None:
    taxonomy = get_default_taxonomy()
    text = "alpha beta Alice Marie Smith gamma delta epsilon zeta eta"
    span_start = text.index("Alice Marie Smith")
    span_end = span_start + len("Alice Marie Smith")
    spans = [(span_start, span_end, "PERSON")]

    tok = _make_mock_sliding_tokenizer()
    windows = align_spans_to_tokens(
        text,
        spans,
        tok,
        taxonomy.label2id,
        max_length=7,   # 5 content tokens + [CLS] + [SEP]
        doc_stride=2,
    )
    assert len(windows) >= 2

    # First window covers: alpha, beta, Alice, Marie, Smith
    w0 = windows[0]
    assert w0["labels"][0] == -100
    assert w0["labels"][-1] == -100
    w0_tags = [taxonomy.id2label[lbl] if lbl != -100 else "IGN" for lbl in w0["labels"]]
    assert w0_tags == ["IGN", "O", "O", "B-PERSON", "I-PERSON", "I-PERSON", "IGN"]

    # Second window overlaps by stride=2: starts at Marie, Smith, gamma, delta, epsilon
    w1 = windows[1]
    w1_tags = [taxonomy.id2label[lbl] if lbl != -100 else "IGN" for lbl in w1["labels"]]
    assert w1_tags == ["IGN", "B-PERSON", "I-PERSON", "O", "O", "O", "IGN"]
    assert len(w1["offset_mapping"]) == len(w1["labels"]) == len(w1["input_ids"])


def test_align_spans_to_tokens_leading_space_and_rust_tokenizer() -> None:
    taxonomy = get_default_taxonomy()
    text = "Mail alice@example.com now"
    email_s = text.index("alice@example.com")
    email_e = email_s + len("alice@example.com")

    # Simulate SentencePiece/DeBERTa-v3 offsets with leading whitespace inside tokens.
    def _sp_tok(raw: str, **_kwargs: Any) -> dict[str, Any]:
        del raw
        return {
            "input_ids": [[1, 10, 11, 12, 2]],
            "attention_mask": [[1, 1, 1, 1, 1]],
            "offset_mapping": [[(0, 0), (0, 4), (4, 22), (22, 26), (0, 0)]],
        }

    sp_windows = align_spans_to_tokens(
        text,
        [(email_s, email_e, "EMAIL")],
        _sp_tok,
        taxonomy.label2id,
        max_length=16,
        doc_stride=4,
    )
    assert len(sp_windows) == 1
    assert sp_windows[0]["labels"] == [
        -100,
        taxonomy.label2id["O"],
        taxonomy.label2id["B-EMAIL"],
        taxonomy.label2id["O"],
        -100,
    ]
    # Exact raw offset_mapping must be preserved untouched.
    assert sp_windows[0]["offset_mapping"][2] == (4, 22)

    # Also verify legacy tokenizers 0.x interface (restores prior truncation state).
    legacy_tok = _make_legacy_tokenizers_0x()
    rust_text = "Contact Meera Iyer today please thanks"
    p_s = rust_text.index("Meera Iyer")
    rust_windows = align_spans_to_tokens(
        rust_text,
        [(p_s, p_s + len("Meera Iyer"), "PERSON")],
        legacy_tok,
        taxonomy.label2id,
        max_length=6,   # 4 content tokens + [CLS] + [SEP]
        doc_stride=1,
    )
    assert legacy_tok.truncation is None
    assert len(rust_windows) == 2
    tags_w0 = [
        taxonomy.id2label[lbl] if lbl != -100 else "IGN"
        for lbl in rust_windows[0]["labels"]
    ]
    assert tags_w0 == ["IGN", "O", "B-PERSON", "I-PERSON", "O", "IGN"]

    # Confirm tokenizers 1.x CompiledTokenizer (no offsets) raises an explicit TypeError.
    tok_v1 = Tokenizer(WordLevel(vocab={"[UNK]": 0, "Contact": 1}, unk_token="[UNK]"))
    tok_v1.pre_tokenizer = Whitespace()
    if hasattr(tok_v1, "compile"):
        compiled_like: Any = tok_v1.compile()
    else:
        # On tokenizers < 1.0 (pinned for local inference), Tokenizer exposes offsets directly;
        # use a minimal stub matching CompiledTokenizer's lack of offset/truncation APIs.
        class _CompiledTokenizerStub:
            def encode(self, _text: str) -> Any:
                return None

        compiled_like = _CompiledTokenizerStub()

    with pytest.raises(TypeError, match="return_offsets_mapping"):
        align_spans_to_tokens(
            "Contact",
            [],
            compiled_like,
            taxonomy.label2id,
            max_length=8,
            doc_stride=2,
        )


def test_split_records_by_group_prevents_leakage() -> None:
    records = [
        UnifiedRecord(text=f"doc {g}-{i}", spans=[], source="test", split_group=f"grp_{g}")
        for g in range(10)
        for i in range(3)
    ]
    train_a, val_a, test_a = split_records_by_group(records, seed=42)
    train_b, val_b, test_b = split_records_by_group(list(reversed(records)), seed=42)

    assert len(train_a) + len(val_a) + len(test_a) == 30
    assert_no_split_leakage(train_a, val_a, test_a)
    assert {r.split_group for r in train_a} == {r.split_group for r in train_b}
    assert {r.split_group for r in val_a} == {r.split_group for r in val_b}
    assert {r.split_group for r in test_a} == {r.split_group for r in test_b}

    # Verify leakage detector catches an intentional overlap.
    leaks = find_split_leakage(train_a, [train_a[0]], test_a)
    assert train_a[0].split_group in leaks["train_val"]

    with pytest.raises(ValueError, match="leakage"):
        assert_no_split_leakage(train_a, [train_a[0]], test_a)

    with pytest.raises(ValueError, match="sum to 1.0"):
        split_records_by_group(records, train_ratio=0.7, val_ratio=0.1, test_ratio=0.1)


def test_train_t4_yaml_config_and_class_weights() -> None:
    cfg_path = REPO_ROOT / "configs" / "train_t4.yaml"
    raw_text = cfg_path.read_text(encoding="utf-8")
    assert "microsoft/mdeberta-v3-base" in raw_text
    assert "answerdotai/ModernBERT-base" in raw_text
    assert "attn_implementation: eager" in raw_text

    cfg = load_train_config(cfg_path)
    assert cfg["model"]["backbone"] == "microsoft/deberta-v3-small"
    assert cfg["tokenization"]["max_length"] == 512
    assert cfg["tokenization"]["doc_stride"] == 64

    train_cfg = cfg["training"]
    assert train_cfg["fp16"] is True
    assert train_cfg["bf16"] is False
    assert train_cfg["per_device_train_batch_size"] == 16
    assert train_cfg["gradient_accumulation_steps"] == 2
    assert isinstance(train_cfg["learning_rate"], float)
    assert train_cfg["learning_rate"] == pytest.approx(3e-5)
    assert train_cfg["num_train_epochs"] == 3
    assert train_cfg["warmup_ratio"] == pytest.approx(0.1)
    assert train_cfg["weight_decay"] == pytest.approx(0.01)
    assert train_cfg["seed"] == 42

    loss_cfg = cfg["loss_weights"]
    assert loss_cfg["outside"] == pytest.approx(1.0)
    assert loss_cfg["contextual"] == pytest.approx(2.0)
    assert loss_cfg["mandatory"] == pytest.approx(3.5)

    # Confirm YAML round-trip matches build_class_weights against configs/labels.yaml.
    taxonomy = get_default_taxonomy()
    weights = build_class_weights(taxonomy, yaml.safe_load(raw_text)["loss_weights"])
    assert len(weights) == len(taxonomy.id2label) == 19
    assert weights[taxonomy.label2id["O"]] == pytest.approx(1.0)
    for entity in taxonomy.entity_names:
        expected = 3.5 if taxonomy.is_mandatory(entity) else 2.0
        assert weights[taxonomy.label2id[f"B-{entity}"]] == pytest.approx(expected)
        assert weights[taxonomy.label2id[f"I-{entity}"]] == pytest.approx(expected)


def test_kaggle_notebook_json_structure_valid() -> None:
    nb_path = REPO_ROOT / "kaggle" / "edge_pii_shield_t4.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 4

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4

    all_source = "\n".join("".join(cell["source"]) for cell in code_cells)
    assert "nvidia-smi" in all_source
    assert "optimum[onnxruntime]" in all_source
    assert "--dry-run" in all_source
    assert "kaggle/train_t4.py" in all_source
    assert "edge_pii_shield_bundle" in all_source
    assert "format_benchmark_markdown" in all_source
