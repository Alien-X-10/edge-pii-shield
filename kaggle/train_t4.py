"""End-to-end Kaggle T4 GPU training, calibration, benchmark, and INT8 ONNX export.

Usage on Kaggle T4:
    python kaggle/train_t4.py --config configs/train_t4.yaml --output-dir artifacts/export_bundle
    python kaggle/train_t4.py --config configs/train_t4.yaml --output-dir /tmp/dry --dry-run

All heavy ML libraries (torch, transformers, onnxruntime.quantization) are imported
lazily inside execution functions so pure-Python helpers and CLI ``--help`` work
inside the lightweight local ``.venv``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from edge_pii_shield.schemas import EntitySpan  # noqa: E402
from edge_pii_shield.spans import bio_logits_to_spans, merge_overlapping_spans  # noqa: E402
from edge_pii_shield.taxonomy import (  # noqa: E402
    SensitivityTier,
    Taxonomy,
    load_taxonomy,
)
from kaggle.augment import build_noisy_stress_split, build_synthetic_datasets  # noqa: E402
from kaggle.data_pipeline import (  # noqa: E402
    UnifiedRecord,
    align_spans_to_tokens,
    assert_no_split_leakage,
    load_hf_records,
    split_records_by_group,
)
from kaggle.evaluate import (  # noqa: E402
    evaluate_regex_baseline,
    evaluate_span_predictions,
    format_benchmark_markdown,
    plot_entity_recall_comparison,
    plot_threshold_pr_curve,
    save_eval_report,
    sweep_recall_threshold,
)

logger = logging.getLogger("edge_pii_shield.train_t4")


def load_train_config(config_path: Path | str) -> dict[str, Any]:
    """Load and lightly validate the YAML training configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in training config: {path}")
    for key in ("model", "tokenization", "training", "loss_weights", "calibration", "export"):
        if key not in raw:
            raise ValueError(f"Missing required section '{key}' in {path}")
    return raw


def build_class_weights(taxonomy: Taxonomy, loss_weights: Mapping[str, Any]) -> list[float]:
    """Build per-label CrossEntropyLoss weights tied to ``configs/labels.yaml`` tiers."""
    outside_w = float(loss_weights.get("outside", 1.0))
    contextual_w = float(loss_weights.get("contextual", 2.0))
    mandatory_w = float(loss_weights.get("mandatory", 3.5))

    weights: list[float] = []
    for idx in range(len(taxonomy.id2label)):
        bio_tag = taxonomy.id2label[idx]
        if bio_tag == taxonomy.outside_label:
            weights.append(outside_w)
            continue
        canon = taxonomy.normalize_label(bio_tag)
        if canon is None:
            weights.append(outside_w)
        elif taxonomy.get_tier(canon) == SensitivityTier.MANDATORY:
            weights.append(mandatory_w)
        else:
            weights.append(contextual_w)
    return weights


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _decode_record_windows(
    records: Sequence[UnifiedRecord],
    record_windows: Sequence[Sequence[tuple[list[tuple[int, int]], np.ndarray]]],
    id2label: Mapping[int, str],
    threshold: float,
    taxonomy: Taxonomy,
    *,
    source: str,
) -> list[list[EntitySpan]]:
    """Decode and merge sliding-window probability matrices into per-record spans."""
    decoded_all: list[list[EntitySpan]] = []
    for rec, windows in zip(records, record_windows, strict=True):
        candidates: list[EntitySpan] = []
        for offsets, probs in windows:
            candidates.extend(
                bio_logits_to_spans(
                    rec.text,
                    offsets,
                    probs,
                    id2label,
                    threshold=threshold,
                    source=source,
                    is_logits=False,
                )
            )
        merged = merge_overlapping_spans(
            candidates,
            priority_map=taxonomy.priority_map,
            source_text=rec.text,
        )
        decoded_all.append(merged)
    return decoded_all


def _stratified_dry_run_cap(
    records: Sequence[UnifiedRecord],
    max_total: int,
    seed: int,
) -> list[UnifiedRecord]:
    """Subsample records while keeping every source represented in dry-run mode."""
    if len(records) <= max_total:
        return list(records)
    rng = np.random.default_rng(seed)
    by_source: dict[str, list[UnifiedRecord]] = {}
    for rec in records:
        by_source.setdefault(rec.source, []).append(rec)
    sources = sorted(by_source.keys())
    per_source = max(1, max_total // len(sources))
    selected: list[UnifiedRecord] = []
    remainder: list[UnifiedRecord] = []
    for src in sources:
        bucket = list(by_source[src])
        perm = rng.permutation(len(bucket))
        bucket = [bucket[i] for i in perm]
        selected.extend(bucket[:per_source])
        remainder.extend(bucket[per_source:])
    if len(selected) < max_total and remainder:
        needed = max_total - len(selected)
        perm = rng.permutation(len(remainder))
        selected.extend(remainder[i] for i in perm[:needed])
    return selected[:max_total]


def _build_datasets_and_splits(
    config: Mapping[str, Any],
    taxonomy: Taxonomy,
    *,
    dry_run: bool,
    skip_hf_datasets: bool,
    max_train_samples: int | None,
) -> tuple[
    list[UnifiedRecord],
    list[UnifiedRecord],
    list[UnifiedRecord],
    list[UnifiedRecord],
    dict[str, int],
]:
    ds_cfg = config.get("datasets", {})
    split_cfg = config.get("split", {})
    seed = int(split_cfg.get("seed", config["training"].get("seed", 42)))
    default_cap = int(ds_cfg.get("max_samples_per_dataset", 45000))

    all_records: list[UnifiedRecord] = []
    source_counts: dict[str, int] = {}

    if not skip_hf_datasets:
        for src in ds_cfg.get("hf_sources", []):
            name = str(src["name"])
            adapter = str(src["adapter"])
            split = str(src.get("split", "train"))
            cap = int(src.get("max_samples", default_cap))
            if dry_run:
                cap = min(cap, 200)
            languages = src.get("languages")
            required = bool(src.get("required", False)) and not dry_run
            loaded = load_hf_records(
                name,
                adapter=adapter,
                split=split,
                max_samples=cap,
                languages=languages,
                taxonomy=taxonomy,
                seed=seed,
                required=required,
            )
            source_counts[name] = len(loaded)
            all_records.extend(loaded)

    synth_cfg = ds_cfg.get("synthetic", {})
    n_chat = int(synth_cfg.get("num_noisy_chat", 2500))
    n_hn = int(synth_cfg.get("num_hard_negatives", 1000))
    if dry_run:
        n_chat = min(n_chat, 120)
        n_hn = min(n_hn, 60)

    synth_records = build_synthetic_datasets(
        num_noisy_chat=n_chat,
        num_hard_negatives=n_hn,
        seed=seed,
    )
    source_counts["synthetic_noisy_chat"] = n_chat
    source_counts["synthetic_hard_negative"] = n_hn
    all_records.extend(synth_records)

    if not all_records:
        raise RuntimeError("No training records available after loading datasets.")

    train_recs, val_recs, test_recs = split_records_by_group(
        all_records,
        train_ratio=float(split_cfg.get("train_ratio", 0.8)),
        val_ratio=float(split_cfg.get("val_ratio", 0.1)),
        test_ratio=float(split_cfg.get("test_ratio", 0.1)),
        seed=seed,
    )
    assert_no_split_leakage(train_recs, val_recs, test_recs)

    if dry_run:
        train_recs = _stratified_dry_run_cap(train_recs, 140, seed)
        val_recs = _stratified_dry_run_cap(val_recs, 30, seed + 1)
        test_recs = _stratified_dry_run_cap(test_recs, 30, seed + 2)
    elif max_train_samples is not None:
        train_recs = _stratified_dry_run_cap(train_recs, max_train_samples, seed)

    noisy_stress_recs = build_noisy_stress_split(
        test_recs,
        seed=seed + 1,
        case_prob=float(synth_cfg.get("noisy_stress_case_prob", 0.35)),
        whitespace_prob=float(synth_cfg.get("noisy_stress_whitespace_prob", 0.25)),
        typo_prob=float(synth_cfg.get("noisy_stress_typo_prob", 0.12)),
    )

    logger.info(
        "Split sizes -> train=%d, val=%d, test=%d, noisy_stress=%d",
        len(train_recs),
        len(val_recs),
        len(test_recs),
        len(noisy_stress_recs),
    )
    return train_recs, val_recs, test_recs, noisy_stress_recs, source_counts


def _tokenize_split(
    records: Sequence[UnifiedRecord],
    tokenizer: Any,
    label2id: Mapping[str, int],
    *,
    max_length: int,
    doc_stride: int,
    outside_label: str,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Align records to BIO sliding windows and keep record-to-window indices."""
    flat_windows: list[dict[str, Any]] = []
    rec_to_win_indices: list[list[int]] = []

    for rec in records:
        aligned = align_spans_to_tokens(
            rec.text,
            rec.spans,
            tokenizer,
            label2id,
            max_length=max_length,
            doc_stride=doc_stride,
            outside_label=outside_label,
        )
        win_indices: list[int] = []
        for win in aligned:
            win_indices.append(len(flat_windows))
            flat_windows.append(win)
        rec_to_win_indices.append(win_indices)

    return flat_windows, rec_to_win_indices


def _save_fast_tokenizer_json(tokenizer: Any, output_path: Path) -> None:
    """Persist standalone Rust ``tokenizer.json`` for transformers-free local inference."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "save"):
        backend.save(str(output_path))
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tokenizer.save_pretrained(tmpdir)
        src = Path(tmpdir) / "tokenizer.json"
        if not src.exists():
            raise RuntimeError(
                "Tokenizer did not produce tokenizer.json; ensure a fast tokenizer is used."
            )
        shutil.copy2(src, output_path)


def _model_accepts_token_type_ids(model: Any, sample_window: Mapping[str, Any]) -> bool:
    if "token_type_ids" not in sample_window:
        return False
    params = inspect.signature(model.forward).parameters
    return "token_type_ids" in params


def _predict_pytorch_windows(
    model: Any,
    windows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    use_token_type_ids: bool,
    use_fp16: bool,
    pad_token_id: int,
) -> tuple[list[np.ndarray], float]:
    """Run batched PyTorch inference and return unpadded probability arrays per window."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    probs_out: list[np.ndarray] = []
    start_time = time.perf_counter()

    with torch.no_grad():
        for offset in range(0, len(windows), batch_size):
            batch = windows[offset : offset + batch_size]
            max_len = max(len(w["input_ids"]) for w in batch)
            bsz = len(batch)

            input_ids = np.full((bsz, max_len), pad_token_id, dtype=np.int64)
            attn_mask = np.zeros((bsz, max_len), dtype=np.int64)
            type_ids = np.zeros((bsz, max_len), dtype=np.int64) if use_token_type_ids else None

            lengths: list[int] = []
            for row_idx, win in enumerate(batch):
                seq_len = len(win["input_ids"])
                lengths.append(seq_len)
                input_ids[row_idx, :seq_len] = win["input_ids"]
                attn_mask[row_idx, :seq_len] = win["attention_mask"]
                if type_ids is not None:
                    type_ids[row_idx, :seq_len] = win["token_type_ids"]

            kwargs: dict[str, Any] = {
                "input_ids": torch.tensor(input_ids, device=device),
                "attention_mask": torch.tensor(attn_mask, device=device),
            }
            if type_ids is not None:
                kwargs["token_type_ids"] = torch.tensor(type_ids, device=device)

            if use_fp16 and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**kwargs).logits
            else:
                logits = model(**kwargs).logits

            probs_np = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for row_idx, seq_len in enumerate(lengths):
                probs_out.append(probs_np[row_idx, :seq_len, :])

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return probs_out, elapsed_ms


def _predict_onnx_windows(
    onnx_path: Path,
    windows: Sequence[Mapping[str, Any]],
    *,
    use_token_type_ids: bool,
) -> tuple[list[np.ndarray], list[float]]:
    """Run CPU ONNX Runtime inference per window and measure latency."""
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}
    probs_out: list[np.ndarray] = []
    window_latencies_ms: list[float] = []

    for win in windows:
        feed: dict[str, np.ndarray] = {
            "input_ids": np.asarray([win["input_ids"]], dtype=np.int64),
            "attention_mask": np.asarray([win["attention_mask"]], dtype=np.int64),
        }
        if use_token_type_ids and "token_type_ids" in input_names:
            feed["token_type_ids"] = np.asarray([win["token_type_ids"]], dtype=np.int64)
        t0 = time.perf_counter()
        logits = session.run(["logits"], feed)[0][0]
        window_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_out.append(_softmax_rows(np.asarray(logits, dtype=np.float64)))

    return probs_out, window_latencies_ms


def _group_probs_by_record(
    flat_windows: Sequence[Mapping[str, Any]],
    flat_probs: Sequence[np.ndarray],
    rec_to_win_indices: Sequence[Sequence[int]],
) -> list[list[tuple[list[tuple[int, int]], np.ndarray]]]:
    grouped: list[list[tuple[list[tuple[int, int]], np.ndarray]]] = []
    for indices in rec_to_win_indices:
        grouped.append([(flat_windows[i]["offset_mapping"], flat_probs[i]) for i in indices])
    return grouped


def _export_fp32_and_quantize_int8(
    model: Any,
    output_dir: Path,
    *,
    opset_version: int,
    quantize_op_types: Sequence[str],
    onnx_int8_filename: str,
    use_token_type_ids: bool,
) -> tuple[Path, list[str], dict[str, float]]:
    """Export best checkpoint to FP32 ONNX (opset 14+) and dynamically quantize to INT8."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_cpu = model.to("cpu").float().eval()

    seq_len = 32
    dummy_input_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_attention_mask = torch.ones((1, seq_len), dtype=torch.long)

    input_names = ["input_ids", "attention_mask"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size", 1: "sequence_length"},
    }

    if use_token_type_ids:
        dummy_token_type_ids = torch.zeros((1, seq_len), dtype=torch.long)
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}
        dummy_args: tuple[Any, ...] = (
            dummy_input_ids,
            dummy_attention_mask,
            dummy_token_type_ids,
        )
    else:
        dummy_args = (dummy_input_ids, dummy_attention_mask)

    class _LogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module, has_type_ids: bool) -> None:
            super().__init__()
            self.inner = inner
            self.has_type_ids = has_type_ids

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self.has_type_ids and token_type_ids is not None:
                return self.inner(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).logits
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits

    wrapper = _LogitsWrapper(model_cpu, use_token_type_ids).eval()
    fp32_path = output_dir / "model_fp32.onnx"
    int8_path = output_dir / onnx_int8_filename

    export_kwargs: dict[str, Any] = {
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    logger.info("Exporting FP32 ONNX (opset=%d) -> %s", opset_version, fp32_path)
    torch.onnx.export(wrapper, dummy_args, str(fp32_path), **export_kwargs)

    logger.info(
        "Running dynamic INT8 quantization (op_types=%s) -> %s",
        list(quantize_op_types),
        int8_path,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=list(quantize_op_types),
        weight_type=QuantType.QInt8,
    )

    size_stats = {
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
    }
    logger.info(
        "ONNX size: FP32=%.2f MB -> INT8=%.2f MB",
        size_stats["fp32_mb"],
        size_stats["int8_mb"],
    )

    # Keep the exported bundle compact by removing the intermediate FP32 graph.
    fp32_path.unlink(missing_ok=True)
    return int8_path, input_names, size_stats


def _make_torch_dataset(windows: Sequence[Mapping[str, Any]], use_token_type_ids: bool) -> Any:
    import torch

    class _TokenDataset(torch.utils.data.Dataset):
        def __init__(self, items: Sequence[Mapping[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            win = self.items[idx]
            sample: dict[str, Any] = {
                "input_ids": win["input_ids"],
                "attention_mask": win["attention_mask"],
                "labels": win["labels"],
            }
            if use_token_type_ids and "token_type_ids" in win:
                sample["token_type_ids"] = win["token_type_ids"]
            return sample

    return _TokenDataset(windows)


def _compute_token_tier_metrics(
    eval_pred: Any,
    taxonomy: Taxonomy,
) -> dict[str, float]:
    """Compute validation token-level MANDATORY/CONTEXTUAL recall & F1 for checkpointing."""
    logits, label_ids = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    mask = label_ids != -100
    y_true = label_ids[mask]
    y_pred = preds[mask]

    mandatory_ids = {
        idx
        for idx, tag in taxonomy.id2label.items()
        if tag != taxonomy.outside_label
        and (canon := taxonomy.normalize_label(tag)) is not None
        and taxonomy.get_tier(canon) == SensitivityTier.MANDATORY
    }
    contextual_ids = {
        idx
        for idx, tag in taxonomy.id2label.items()
        if tag != taxonomy.outside_label
        and (canon := taxonomy.normalize_label(tag)) is not None
        and taxonomy.get_tier(canon) == SensitivityTier.CONTEXTUAL
    }

    def _tier_rf(ids: set[int]) -> tuple[float, float]:
        true_pos = 0
        false_pos = 0
        false_neg = 0
        for yt, yp in zip(y_true.tolist(), y_pred.tolist(), strict=True):
            t_in = yt in ids
            p_in = yp in ids
            if t_in and p_in and yt == yp:
                true_pos += 1
            elif t_in and p_in:
                false_neg += 1
                false_pos += 1
            elif t_in:
                false_neg += 1
            elif p_in:
                false_pos += 1
        if true_pos == 0:
            return 0.0, 0.0
        prec = true_pos / (true_pos + false_pos)
        rec = true_pos / (true_pos + false_neg)
        f1 = 2.0 * prec * rec / (prec + rec)
        return rec, f1

    mand_r, mand_f1 = _tier_rf(mandatory_ids)
    ctx_r, ctx_f1 = _tier_rf(contextual_ids)
    selection_score = (0.60 * mand_r) + (0.40 * mand_f1)
    return {
        "mandatory_recall": round(mand_r, 6),
        "mandatory_f1": round(mand_f1, 6),
        "contextual_recall": round(ctx_r, 6),
        "contextual_f1": round(ctx_f1, 6),
        "selection_score": round(selection_score, 6),
    }


def _train_and_export(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    config = load_train_config(args.config)
    labels_path = Path(config.get("labels_config", "configs/labels.yaml"))
    if not labels_path.is_absolute():
        labels_path = _REPO_ROOT / labels_path
    taxonomy = load_taxonomy(labels_path)

    model_cfg = config["model"]
    tok_cfg = config["tokenization"]
    train_cfg = config["training"]
    loss_cfg = config["loss_weights"]
    cal_cfg = config["calibration"]
    exp_cfg = config["export"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_recs, val_recs, test_recs, noisy_stress_recs, source_counts = (
        _build_datasets_and_splits(
            config,
            taxonomy,
            dry_run=args.dry_run,
            skip_hf_datasets=args.skip_hf_datasets,
            max_train_samples=args.max_train_samples,
        )
    )

    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    backbone = str(model_cfg["backbone"])
    attn_impl = model_cfg.get("attn_implementation")
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    max_length = int(tok_cfg.get("max_length", 512))
    doc_stride = int(tok_cfg.get("doc_stride", 64))

    logger.info("Loading tokenizer and model: %s", backbone)
    tokenizer = AutoTokenizer.from_pretrained(
        backbone,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(f"Expected a fast tokenizer for '{backbone}'.")

    model_kwargs: dict[str, Any] = {
        "num_labels": len(taxonomy.id2label),
        "id2label": taxonomy.id2label,
        "label2id": taxonomy.label2id,
        "trust_remote_code": trust_remote_code,
    }
    if attn_impl:
        model_kwargs["attn_implementation"] = str(attn_impl)

    model = AutoModelForTokenClassification.from_pretrained(backbone, **model_kwargs)

    train_windows, _ = _tokenize_split(
        train_recs,
        tokenizer,
        taxonomy.label2id,
        max_length=max_length,
        doc_stride=doc_stride,
        outside_label=taxonomy.outside_label,
    )
    val_windows, val_rec_to_win = _tokenize_split(
        val_recs,
        tokenizer,
        taxonomy.label2id,
        max_length=max_length,
        doc_stride=doc_stride,
        outside_label=taxonomy.outside_label,
    )
    test_windows, test_rec_to_win = _tokenize_split(
        test_recs,
        tokenizer,
        taxonomy.label2id,
        max_length=max_length,
        doc_stride=doc_stride,
        outside_label=taxonomy.outside_label,
    )
    noisy_windows, noisy_rec_to_win = _tokenize_split(
        noisy_stress_recs,
        tokenizer,
        taxonomy.label2id,
        max_length=max_length,
        doc_stride=doc_stride,
        outside_label=taxonomy.outside_label,
    )

    use_token_type_ids = _model_accepts_token_type_ids(model, train_windows[0])
    class_weights = build_class_weights(taxonomy, loss_cfg)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

    class SensitivityWeightedTrainer(Trainer):
        """HF Trainer applying tier-weighted CrossEntropyLoss in FP32 for stability."""

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ) -> Any:
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            num_labels = logits.size(-1)
            loss = torch.nn.functional.cross_entropy(
                logits.float().view(-1, num_labels),
                labels.view(-1),
                weight=weight_tensor.to(device=logits.device, dtype=torch.float32),
                ignore_index=-100,
            )
            return (loss, outputs) if return_outputs else loss

    cuda_available = torch.cuda.is_available()
    use_fp16 = bool(train_cfg.get("fp16", True)) and cuda_available
    if bool(train_cfg.get("fp16", True)) and not cuda_available:
        logger.warning("CUDA not detected; disabling fp16 for CPU execution.")

    num_epochs = 1 if args.dry_run else float(train_cfg.get("num_train_epochs", 3))
    eval_batch_size = int(train_cfg.get("per_device_eval_batch_size", 32))
    train_batch_size = int(train_cfg.get("per_device_train_batch_size", 16))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 2))

    with tempfile.TemporaryDirectory() as ckpt_dir:
        t_args_kwargs: dict[str, Any] = {
            "output_dir": ckpt_dir,
            "fp16": use_fp16,
            "bf16": False,
            "per_device_train_batch_size": train_batch_size,
            "per_device_eval_batch_size": eval_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": float(train_cfg.get("learning_rate", 3e-5)),
            "num_train_epochs": num_epochs,
            "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
            "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
            "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
            "logging_steps": 10 if args.dry_run else int(train_cfg.get("logging_steps", 50)),
            "save_strategy": str(train_cfg.get("save_strategy", "epoch")),
            "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
            "load_best_model_at_end": True,
            "metric_for_best_model": "selection_score",
            "greater_is_better": True,
            "report_to": "none",
            "seed": seed,
            "dataloader_num_workers": 0 if args.dry_run else int(
                train_cfg.get("dataloader_num_workers", 2)
            ),
        }

        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        eval_strategy_val = str(train_cfg.get("eval_strategy", "epoch"))
        if "eval_strategy" in ta_params:
            t_args_kwargs["eval_strategy"] = eval_strategy_val
        else:
            t_args_kwargs["evaluation_strategy"] = eval_strategy_val

        warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
        if "warmup_ratio" in ta_params:
            t_args_kwargs["warmup_ratio"] = warmup_ratio
        else:
            total_steps = max(
                1,
                int(
                    np.ceil(
                        len(train_windows) / max(1, train_batch_size * grad_accum)
                    )
                    * num_epochs
                ),
            )
            t_args_kwargs["warmup_steps"] = max(1, int(total_steps * warmup_ratio))

        training_args = TrainingArguments(**t_args_kwargs)
        data_collator = DataCollatorForTokenClassification(
            tokenizer=tokenizer,
            pad_to_multiple_of=8 if use_fp16 else None,
        )

        trainer = SensitivityWeightedTrainer(
            model=model,
            args=training_args,
            train_dataset=_make_torch_dataset(train_windows, use_token_type_ids),
            eval_dataset=_make_torch_dataset(val_windows, use_token_type_ids),
            data_collator=data_collator,
            compute_metrics=lambda ep: _compute_token_tier_metrics(ep, taxonomy),
        )

        logger.info(
            "Starting training: windows(train=%d, val=%d), epochs=%s, fp16=%s, weights=%s",
            len(train_windows),
            len(val_windows),
            num_epochs,
            use_fp16,
            loss_cfg,
        )
        trainer.train()
        best_model = trainer.model

        # Step 1: Validation inference & recall-first threshold calibration.
        pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
        val_probs, _ = _predict_pytorch_windows(
            best_model,
            val_windows,
            batch_size=eval_batch_size,
            use_token_type_ids=use_token_type_ids,
            use_fp16=use_fp16,
            pad_token_id=pad_id,
        )
        val_grouped = _group_probs_by_record(val_windows, val_probs, val_rec_to_win)
        val_sweep_input = [
            {
                "text": rec.text,
                "gold_spans": rec.spans,
                "source": rec.source,
                "split_group": rec.split_group,
                "windows": [
                    {"offset_mapping": offsets, "probs": probs}
                    for offsets, probs in win_list
                ],
            }
            for rec, win_list in zip(val_recs, val_grouped, strict=True)
        ]

        sweep_result = sweep_recall_threshold(
            val_sweep_input,
            target_mandatory_recall=float(cal_cfg.get("target_mandatory_recall", 0.97)),
            min_threshold=float(cal_cfg.get("threshold_min", 0.15)),
            max_threshold=float(cal_cfg.get("threshold_max", 0.65)),
            step=float(cal_cfg.get("threshold_step", 0.05)),
            taxonomy=taxonomy,
            match_mode=str(cal_cfg.get("match_mode", "overlap")),
        )
        best_threshold = float(sweep_result["best_threshold"])
        logger.info(
            "Calibrated threshold: %.2f (target_met=%s)",
            best_threshold,
            sweep_result["target_met"],
        )

        # Step 2: Evaluate PyTorch FP16 on test and noisy_stress splits.
        test_fp16_probs, test_fp16_ms = _predict_pytorch_windows(
            best_model,
            test_windows,
            batch_size=eval_batch_size,
            use_token_type_ids=use_token_type_ids,
            use_fp16=use_fp16,
            pad_token_id=pad_id,
        )
        noisy_fp16_probs, noisy_fp16_ms = _predict_pytorch_windows(
            best_model,
            noisy_windows,
            batch_size=eval_batch_size,
            use_token_type_ids=use_token_type_ids,
            use_fp16=use_fp16,
            pad_token_id=pad_id,
        )

        test_fp16_spans = _decode_record_windows(
            test_recs,
            _group_probs_by_record(test_windows, test_fp16_probs, test_rec_to_win),
            taxonomy.id2label,
            best_threshold,
            taxonomy,
            source="pytorch_fp16",
        )
        noisy_fp16_spans = _decode_record_windows(
            noisy_stress_recs,
            _group_probs_by_record(noisy_windows, noisy_fp16_probs, noisy_rec_to_win),
            taxonomy.id2label,
            best_threshold,
            taxonomy,
            source="pytorch_fp16",
        )

        test_fp16_metrics = evaluate_span_predictions(
            test_recs,
            test_fp16_spans,
            taxonomy=taxonomy,
            mode_name="neural_fp16",
            latencies_ms=[test_fp16_ms / max(1, len(test_recs))],
        )
        noisy_fp16_metrics = evaluate_span_predictions(
            noisy_stress_recs,
            noisy_fp16_spans,
            taxonomy=taxonomy,
            mode_name="neural_fp16",
            latencies_ms=[noisy_fp16_ms / max(1, len(noisy_stress_recs))],
        )

        # Step 3: Export FP32 ONNX (opset 14+) and dynamically quantize to INT8.
        onnx_int8_path, input_names, size_stats = _export_fp32_and_quantize_int8(
            best_model,
            output_dir,
            opset_version=int(exp_cfg.get("opset_version", 14)),
            quantize_op_types=exp_cfg.get("quantize_op_types", ["MatMul", "Gemm"]),
            onnx_int8_filename=str(exp_cfg.get("onnx_int8_filename", "model_int8.onnx")),
            use_token_type_ids=use_token_type_ids,
        )

    # Step 4: Evaluate INT8 ONNX on CPU across test and noisy_stress splits.
    test_int8_probs, test_int8_win_ms = _predict_onnx_windows(
        onnx_int8_path,
        test_windows,
        use_token_type_ids=use_token_type_ids,
    )
    noisy_int8_probs, noisy_int8_win_ms = _predict_onnx_windows(
        onnx_int8_path,
        noisy_windows,
        use_token_type_ids=use_token_type_ids,
    )

    test_int8_rec_ms = [sum(test_int8_win_ms[i] for i in idxs) for idxs in test_rec_to_win]
    noisy_int8_rec_ms = [sum(noisy_int8_win_ms[i] for i in idxs) for idxs in noisy_rec_to_win]

    test_int8_spans = _decode_record_windows(
        test_recs,
        _group_probs_by_record(test_windows, test_int8_probs, test_rec_to_win),
        taxonomy.id2label,
        best_threshold,
        taxonomy,
        source="onnx_int8",
    )
    noisy_int8_spans = _decode_record_windows(
        noisy_stress_recs,
        _group_probs_by_record(noisy_windows, noisy_int8_probs, noisy_rec_to_win),
        taxonomy.id2label,
        best_threshold,
        taxonomy,
        source="onnx_int8",
    )

    test_int8_metrics = evaluate_span_predictions(
        test_recs,
        test_int8_spans,
        taxonomy=taxonomy,
        mode_name="neural_int8",
        latencies_ms=test_int8_rec_ms,
    )
    noisy_int8_metrics = evaluate_span_predictions(
        noisy_stress_recs,
        noisy_int8_spans,
        taxonomy=taxonomy,
        mode_name="neural_int8",
        latencies_ms=noisy_int8_rec_ms,
    )

    # Step 5: RegexBaselineDetector apples-to-apples benchmark.
    test_regex_metrics = evaluate_regex_baseline(test_recs, taxonomy=taxonomy)
    noisy_regex_metrics = evaluate_regex_baseline(noisy_stress_recs, taxonomy=taxonomy)

    test_drop = (
        test_fp16_metrics["tiers"]["MANDATORY"]["overlap"]["recall"]
        - test_int8_metrics["tiers"]["MANDATORY"]["overlap"]["recall"]
    )
    noisy_drop = (
        noisy_fp16_metrics["tiers"]["MANDATORY"]["overlap"]["recall"]
        - noisy_int8_metrics["tiers"]["MANDATORY"]["overlap"]["recall"]
    )
    max_drop = float(exp_cfg.get("max_acceptable_recall_drop", 0.02))
    if test_drop > max_drop or noisy_drop > max_drop:
        logger.warning(
            "INT8 quantization MANDATORY recall drop exceeded %.4f "
            "(test=%.4f, noisy_stress=%.4f).",
            max_drop,
            test_drop,
            noisy_drop,
        )
    else:
        logger.info(
            "INT8 quantization check passed (test_drop=%.4f, noisy_drop=%.4f).",
            test_drop,
            noisy_drop,
        )

    # Step 6: Save standalone Rust tokenizer.json and inference_config.json.
    tokenizer_json_path = output_dir / "tokenizer.json"
    _save_fast_tokenizer_json(tokenizer, tokenizer_json_path)

    inference_config = {
        "backbone": backbone,
        "max_length": max_length,
        "doc_stride": doc_stride,
        "threshold": best_threshold,
        "target_mandatory_recall": sweep_result["target_mandatory_recall"],
        "target_met": sweep_result["target_met"],
        "taxonomy_version": taxonomy.version,
        "outside_label": taxonomy.outside_label,
        "id2label": {str(k): v for k, v in taxonomy.id2label.items()},
        "label2id": dict(taxonomy.label2id),
        "input_names": input_names,
        "has_token_type_ids": use_token_type_ids,
        "onnx_filename": onnx_int8_path.name,
        "opset_version": int(exp_cfg.get("opset_version", 14)),
        "quantization": {
            "mode": "dynamic",
            "weight_type": "QInt8",
            "op_types_to_quantize": list(exp_cfg.get("quantize_op_types", ["MatMul", "Gemm"])),
            **size_stats,
        },
    }
    with (output_dir / "inference_config.json").open("w", encoding="utf-8") as fh:
        json.dump(inference_config, fh, indent=2, ensure_ascii=False)

    # Step 7: Save evaluation report and plots.
    eval_report: dict[str, Any] = {
        "backbone": backbone,
        "dry_run": bool(args.dry_run),
        "threshold": best_threshold,
        "target_mandatory_recall": sweep_result["target_mandatory_recall"],
        "target_met": sweep_result["target_met"],
        "dataset_sources": source_counts,
        "split_sizes": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
            "noisy_stress": len(noisy_stress_recs),
        },
        "loss_weights": dict(loss_cfg),
        "onnx_sizes": size_stats,
        "quantization_check": {
            "max_acceptable_recall_drop": max_drop,
            "test_mandatory_recall_drop": round(float(test_drop), 6),
            "noisy_mandatory_recall_drop": round(float(noisy_drop), 6),
        },
        "threshold_sweep": {
            "best_threshold": sweep_result["best_threshold"],
            "target_met": sweep_result["target_met"],
            "match_mode": sweep_result["match_mode"],
            "curve": sweep_result["curve"],
        },
        "splits": {
            "test": {
                "regex_baseline": test_regex_metrics,
                "neural_fp16": test_fp16_metrics,
                "neural_int8": test_int8_metrics,
            },
            "noisy_stress": {
                "regex_baseline": noisy_regex_metrics,
                "neural_fp16": noisy_fp16_metrics,
                "neural_int8": noisy_int8_metrics,
            },
        },
    }

    report_path = save_eval_report(eval_report, output_dir / "eval_report.json")
    plot_threshold_pr_curve(sweep_result, output_dir / "threshold_pr_curve.png")
    plot_entity_recall_comparison(
        {
            "Regex Baseline": test_regex_metrics,
            "Neural FP16": test_fp16_metrics,
            "Neural INT8": test_int8_metrics,
        },
        output_dir / "entity_recall_comparison.png",
        match_type="overlap",
    )

    print("\n" + format_benchmark_markdown(eval_report) + "\n")
    logger.info("Export bundle written to %s (report=%s)", output_dir, report_path)
    return eval_report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train edge-pii-shield token classifier on Kaggle T4 and export INT8 ONNX."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_t4.yaml",
        help="Path to YAML training config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/export_bundle",
        help="Directory where export_bundle artifacts are written.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast 1-epoch sanity check (~200 samples) verifying training + ONNX export.",
    )
    parser.add_argument(
        "--skip-hf-datasets",
        action="store_true",
        help="Skip downloading HF datasets and run purely on synthetic records.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap on training records after group splitting.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    _train_and_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
