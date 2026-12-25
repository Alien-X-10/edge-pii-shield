"""Standalone CPU INT8 ONNX Runtime PII detector (zero transformers dependency)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from edge_pii_shield.detectors.base import PIIDetector
from edge_pii_shield.schemas import EntitySpan
from edge_pii_shield.spans import bio_logits_to_spans, merge_overlapping_spans
from edge_pii_shield.taxonomy import Taxonomy, get_default_taxonomy

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "model_int8.onnx",
    "tokenizer.json",
    "inference_config.json",
)


def _normalize_id2label(raw: dict[Any, Any]) -> dict[int, str]:
    id2label = {int(k): str(v) for k, v in raw.items()}
    if not id2label:
        raise ValueError("inference_config.json contains an empty 'id2label' mapping.")
    return id2label


class ONNXPIIDetector(PIIDetector):
    """Local CPU INT8 ONNX token-classification detector with sliding-window decoding.

    Loads a Kaggle export bundle directory containing ``model_int8.onnx`` (or the
    ``onnx_filename`` specified in ``inference_config.json``), standalone Rust
    ``tokenizer.json``, and ``inference_config.json`` without importing PyTorch or
    ``transformers``.
    """

    name: str = "onnx_int8"

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        threshold: float | None = None,
        intra_op_num_threads: int = 0,
        doc_stride: int | None = None,
        taxonomy: Taxonomy | None = None,
    ) -> None:
        if intra_op_num_threads < 0:
            raise ValueError(
                f"intra_op_num_threads must be >= 0 (0 = auto), got {intra_op_num_threads}."
            )

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.bundle_dir = Path(bundle_dir)
        if not self.bundle_dir.is_dir():
            raise FileNotFoundError(f"ONNX export bundle directory not found: {self.bundle_dir}")

        self.config_path = self.bundle_dir / "inference_config.json"
        self.tokenizer_path = self.bundle_dir / "tokenizer.json"
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Missing inference_config.json in {self.bundle_dir}")
        if not self.tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {self.bundle_dir}")

        with self.config_path.open("r", encoding="utf-8") as fh:
            config = json.load(fh)
        if not isinstance(config, dict):
            raise ValueError(f"Expected JSON object in {self.config_path}")

        onnx_filename = str(config.get("onnx_filename", "model_int8.onnx"))
        self.onnx_path = self.bundle_dir / onnx_filename
        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"Missing ONNX model '{onnx_filename}' in {self.bundle_dir}"
            )

        self.config: dict[str, Any] = config
        self.taxonomy = taxonomy if taxonomy is not None else get_default_taxonomy()
        self.model_name = str(
            config.get("backbone") or config.get("model_name") or self.onnx_path.stem
        )
        self.max_length = int(config.get("max_length", 512))
        self.doc_stride = int(
            config.get("doc_stride", 64) if doc_stride is None else doc_stride
        )
        if self.max_length < 4:
            raise ValueError(f"max_length must be >= 4, got {self.max_length}.")
        if not (0 <= self.doc_stride < self.max_length):
            raise ValueError(
                f"doc_stride must satisfy 0 <= doc_stride < max_length ({self.max_length}), "
                f"got {self.doc_stride}."
            )

        resolved_threshold = (
            float(config.get("threshold", 0.35)) if threshold is None else float(threshold)
        )
        if not (0.0 <= resolved_threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {resolved_threshold}.")
        self.threshold = resolved_threshold

        if "id2label" in config:
            self.id2label = _normalize_id2label(config["id2label"])
        else:
            self.id2label = dict(self.taxonomy.id2label)

        self.intra_op_num_threads = int(intra_op_num_threads)

        # Standalone Rust tokenizer (< 1.0 preserves offsets, overflowing, special_tokens_mask).
        tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=self.max_length, stride=self.doc_stride)
        self._tokenizer = tokenizer

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.intra_op_num_threads > 0:
            sess_options.intra_op_num_threads = self.intra_op_num_threads

        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names: tuple[str, ...] = tuple(
            inp.name for inp in self._session.get_inputs()
        )
        output_names = tuple(out.name for out in self._session.get_outputs())
        if not output_names:
            raise ValueError(f"ONNX model {self.onnx_path} exposes no outputs.")
        self._output_name = "logits" if "logits" in output_names else output_names[0]
        self._uses_token_type_ids = "token_type_ids" in self._input_names
        self._file_size_mb = round(self.onnx_path.stat().st_size / (1024 * 1024), 4)

    def _encode_windows(self, text: str) -> list[Any]:
        encoding = self._tokenizer.encode(text, add_special_tokens=True)
        return [encoding, *encoding.overflowing]

    @staticmethod
    def _extract_offsets(window: Any) -> list[tuple[int, int]]:
        raw_offsets = window.offsets
        special_mask = window.special_tokens_mask
        offsets: list[tuple[int, int]] = []
        for idx, (start, end) in enumerate(raw_offsets):
            is_special = bool(special_mask[idx]) if idx < len(special_mask) else False
            if is_special:
                offsets.append((0, 0))
            else:
                offsets.append((int(start), int(end)))
        return offsets

    def _build_feed(self, window: Any) -> dict[str, np.ndarray]:
        ids = window.ids
        seq_len = len(ids)
        feed: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feed["input_ids"] = np.asarray([ids], dtype=np.int64)
        if "attention_mask" in self._input_names:
            attn = window.attention_mask if window.attention_mask else [1] * seq_len
            feed["attention_mask"] = np.asarray([attn], dtype=np.int64)
        if self._uses_token_type_ids:
            type_ids = window.type_ids if window.type_ids else [0] * seq_len
            feed["token_type_ids"] = np.asarray([type_ids], dtype=np.int64)
        return feed

    def detect(self, text: str) -> list[EntitySpan]:
        """Run sliding-window CPU INT8 ONNX inference and merge overlapping detections."""
        if not text:
            return []

        windows = self._encode_windows(text)
        candidates: list[EntitySpan] = []

        for window in windows:
            if not window.ids:
                continue
            offsets = self._extract_offsets(window)
            feed = self._build_feed(window)
            raw_logits = np.asarray(
                self._session.run([self._output_name], feed)[0],
                dtype=np.float32,
            )
            if raw_logits.ndim == 3:
                logits = raw_logits[0]
            elif raw_logits.ndim == 2:
                logits = raw_logits
            else:
                raise ValueError(
                    f"Expected ONNX logits of shape (1, seq_len, num_labels) or "
                    f"(seq_len, num_labels), got {raw_logits.shape}."
                )

            window_spans = bio_logits_to_spans(
                text,
                offsets,
                logits,
                self.id2label,
                threshold=self.threshold,
                source=self.name,
                is_logits=True,
            )
            candidates.extend(window_spans)

        return merge_overlapping_spans(
            candidates,
            priority_map=self.taxonomy.priority_map,
            source_text=text,
        )

    def warmup(self, text: str = "Warmup sample request for edge-pii-shield.") -> float:
        """Execute one inference pass to eliminate cold-start latency spikes."""
        t0 = time.perf_counter()
        self.detect(text)
        return (time.perf_counter() - t0) * 1000.0

    def metadata(self) -> dict[str, Any]:
        """Return lightweight runtime and artifact metadata for health/benchmark views."""
        return {
            "model_name": self.model_name,
            "onnx_filename": self.onnx_path.name,
            "file_size_mb": round(self._file_size_mb, 2),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "doc_stride": self.doc_stride,
            "num_labels": len(self.id2label),
            "has_token_type_ids": self._uses_token_type_ids,
            "input_names": list(self._input_names),
            "providers": ["CPUExecutionProvider"],
            "intra_op_num_threads": self.intra_op_num_threads,
            "bundle_dir": str(self.bundle_dir),
        }
