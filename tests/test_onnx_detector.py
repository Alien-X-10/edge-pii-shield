"""Unit tests for ONNXPIIDetector and PrivacyFirewall.from_bundle (no PyTorch required)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from edge_pii_shield.detectors.onnx_detector import ONNXPIIDetector
from edge_pii_shield.pipeline import PrivacyFirewall
from edge_pii_shield.taxonomy import get_default_taxonomy


@dataclass
class _FakeIO:
    name: str


class _FakeInferenceSession:
    """Lightweight mock InferenceSession returning deterministic BIO logits per token ID."""

    def __init__(
        self,
        *,
        include_token_type_ids: bool,
        id_to_tag: dict[int, str],
        label2id: dict[str, int],
        num_labels: int,
    ) -> None:
        self._inputs = [_FakeIO("input_ids"), _FakeIO("attention_mask")]
        if include_token_type_ids:
            self._inputs.append(_FakeIO("token_type_ids"))
        self._outputs = [_FakeIO("logits")]
        self._id_to_tag = id_to_tag
        self._label2id = label2id
        self._num_labels = num_labels
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[_FakeIO]:
        return self._inputs

    def get_outputs(self) -> list[_FakeIO]:
        return self._outputs

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert output_names == ["logits"]
        self.calls.append({k: v.copy() for k, v in feed.items()})
        input_ids = feed["input_ids"][0]
        logits = np.full((1, len(input_ids), self._num_labels), -4.0, dtype=np.float32)
        logits[0, :, self._label2id["O"]] = 4.0
        for pos, tok_id in enumerate(input_ids.tolist()):
            tag = self._id_to_tag.get(tok_id)
            if tag is not None:
                logits[0, pos, self._label2id["O"]] = -2.0
                logits[0, pos, self._label2id[tag]] = 6.0
        return [logits]


def _create_bundle(
    bundle_dir: Path,
    *,
    vocab_words: list[str],
    max_length: int = 8,
    doc_stride: int = 2,
    threshold: float = 0.35,
    backbone: str = "microsoft/deberta-v3-small",
) -> tuple[dict[str, int], dict[int, str]]:
    taxonomy = get_default_taxonomy()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    vocab: dict[str, int] = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}
    for word in vocab_words:
        if word not in vocab:
            vocab[word] = len(vocab)

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tok.save(str(bundle_dir / "tokenizer.json"))

    # Dummy placeholder bytes (mock InferenceSession intercepts loading).
    (bundle_dir / "model_int8.onnx").write_bytes(b"mock-int8-onnx-bytes" * 64)

    config = {
        "backbone": backbone,
        "max_length": max_length,
        "doc_stride": doc_stride,
        "threshold": threshold,
        "onnx_filename": "model_int8.onnx",
        "id2label": {str(k): v for k, v in taxonomy.id2label.items()},
        "label2id": dict(taxonomy.label2id),
    }
    (bundle_dir / "inference_config.json").write_text(json.dumps(config), encoding="utf-8")
    return vocab, taxonomy.id2label


def test_onnx_detector_sliding_windows_offsets_and_token_type_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    taxonomy = get_default_taxonomy()
    words = [
        "hello", "team", "please", "update", "Alice", "Verma",
        "about", "her", "migraine", "follow", "up", "today",
    ]
    vocab, _ = _create_bundle(tmp_path, vocab_words=words, max_length=8, doc_stride=3)
    fake_session = _FakeInferenceSession(
        include_token_type_ids=True,
        id_to_tag={
            vocab["Alice"]: "B-PERSON",
            vocab["Verma"]: "I-PERSON",
            vocab["migraine"]: "B-MEDICAL",
        },
        label2id=taxonomy.label2id,
        num_labels=len(taxonomy.id2label),
    )

    captured_kwargs: dict[str, Any] = {}

    def _mock_session_factory(
        model_path: str,
        sess_options: ort.SessionOptions | None = None,
        providers: list[str] | None = None,
    ) -> _FakeInferenceSession:
        captured_kwargs["model_path"] = model_path
        captured_kwargs["sess_options"] = sess_options
        captured_kwargs["providers"] = providers
        return fake_session

    monkeypatch.setattr(ort, "InferenceSession", _mock_session_factory)

    detector = ONNXPIIDetector(tmp_path, intra_op_num_threads=2)
    assert captured_kwargs["providers"] == ["CPUExecutionProvider"]
    assert captured_kwargs["sess_options"] is not None
    assert (
        captured_kwargs["sess_options"].graph_optimization_level
        == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    assert captured_kwargs["sess_options"].intra_op_num_threads == 2

    text = "hello team please update Alice Verma about her migraine follow up today"
    spans = detector.detect(text)

    # Multiple overlapping windows must have been processed.
    assert len(fake_session.calls) >= 2
    assert all("token_type_ids" in call for call in fake_session.calls)

    # Cross-window overlaps merge cleanly into exact character spans.
    assert [(s.label, text[s.start : s.end]) for s in spans] == [
        ("PERSON", "Alice Verma"),
        ("MEDICAL", "migraine"),
    ]
    assert all(s.source == "onnx_int8" for s in spans)

    warmup_ms = detector.warmup()
    assert warmup_ms >= 0.0

    meta = detector.metadata()
    assert meta["model_name"] == "microsoft/deberta-v3-small"
    assert meta["threshold"] == 0.35
    assert meta["max_length"] == 8
    assert meta["has_token_type_ids"] is True
    assert meta["providers"] == ["CPUExecutionProvider"]
    assert isinstance(meta["file_size_mb"], float)


def test_onnx_detector_omits_token_type_ids_for_modernbert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    taxonomy = get_default_taxonomy()
    words = ["patient", "Bob", "reported", "fever"]
    vocab, _ = _create_bundle(
        tmp_path,
        vocab_words=words,
        max_length=16,
        doc_stride=4,
        backbone="answerdotai/ModernBERT-base",
    )
    fake_session = _FakeInferenceSession(
        include_token_type_ids=False,
        id_to_tag={vocab["Bob"]: "B-PERSON", vocab["fever"]: "B-MEDICAL"},
        label2id=taxonomy.label2id,
        num_labels=len(taxonomy.id2label),
    )

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: fake_session)

    detector = ONNXPIIDetector(tmp_path)
    spans = detector.detect("patient Bob reported fever")
    assert len(fake_session.calls) == 1
    assert "token_type_ids" not in fake_session.calls[0]
    assert [(s.label, s.start, s.end) for s in spans] == [
        ("PERSON", 8, 11),
        ("MEDICAL", 21, 26),
    ]
    assert detector.metadata()["has_token_type_ids"] is False


def test_firewall_from_bundle_fallback_and_hybrid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing bundle gracefully falls back to RegexBaselineDetector.
    empty_dir = tmp_path / "missing_bundle"
    fallback_fw = PrivacyFirewall.from_bundle(empty_dir, enable_regex_guard=True)
    assert fallback_fw.mode == "regex_fallback"
    assert len(fallback_fw.detectors) == 1
    assert fallback_fw.model_info is not None
    assert fallback_fw.model_info["status"] == "fallback"

    red = fallback_fw.redact("Email demo@example.com now.", session_id="s-fb")
    assert red.redacted_text == "Email [EMAIL_1] now."

    # 2. Complete bundle loads ONNXPIIDetector + RegexBaselineDetector in hybrid mode.
    taxonomy = get_default_taxonomy()
    bundle_dir = tmp_path / "ready_bundle"
    vocab, _ = _create_bundle(
        bundle_dir,
        vocab_words=["Alice", "Verma", "uses", "demo@example.com"],
        max_length=16,
        doc_stride=4,
    )
    fake_session = _FakeInferenceSession(
        include_token_type_ids=True,
        id_to_tag={
            vocab["Alice"]: "B-PERSON",
            vocab["Verma"]: "I-PERSON",
            # Deliberately wrong lower-priority PERSON tag over EMAIL to confirm merge priority.
            vocab["demo@example.com"]: "B-PERSON",
        },
        label2id=taxonomy.label2id,
        num_labels=len(taxonomy.id2label),
    )
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: fake_session)

    hybrid_fw = PrivacyFirewall.from_bundle(
        bundle_dir,
        enable_regex_guard=True,
        vault_ttl_seconds=600.0,
    )
    assert hybrid_fw.mode == "hybrid_onnx_regex"
    assert len(hybrid_fw.detectors) == 2
    assert hybrid_fw.model_info is not None
    assert hybrid_fw.model_info["model_name"] == "microsoft/deberta-v3-small"

    hybrid_red = hybrid_fw.redact("Alice Verma uses demo@example.com", session_id="s-hyb")
    assert hybrid_red.redacted_text == "[PERSON_1] uses [EMAIL_1]"
    rehydrated = hybrid_fw.rehydrate(hybrid_red.redacted_text, session_id="s-hyb")
    assert rehydrated.text == "Alice Verma uses demo@example.com"

    # 3. enable_regex_guard=False runs ONNX-only mode.
    onnx_only_fw = PrivacyFirewall.from_bundle(bundle_dir, enable_regex_guard=False)
    assert onnx_only_fw.mode == "onnx_only"
    assert len(onnx_only_fw.detectors) == 1
