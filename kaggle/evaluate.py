"""Pure-Python/NumPy RedactionBench-style evaluation and threshold calibration.

Usable locally in the lightweight ``.venv`` with zero PyTorch dependency.
Matplotlib plots are imported lazily inside plotting helpers.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from edge_pii_shield.detectors.regex_baseline import RegexBaselineDetector  # noqa: E402
from edge_pii_shield.schemas import EntitySpan  # noqa: E402
from edge_pii_shield.spans import bio_logits_to_spans, merge_overlapping_spans  # noqa: E402
from edge_pii_shield.taxonomy import (  # noqa: E402
    SensitivityTier,
    Taxonomy,
    get_default_taxonomy,
)
from kaggle.data_pipeline import UnifiedRecord  # noqa: E402

logger = logging.getLogger(__name__)

SpanTuple = tuple[int, int, str]


def _normalize_span_tuple(item: EntitySpan | SpanTuple) -> SpanTuple:
    if isinstance(item, EntitySpan):
        return (item.start, item.end, item.label)
    start, end, label = item
    return (int(start), int(end), str(label).strip().upper())


def _safe_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "predicted": tp + fp,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _match_exact_by_label(
    gold_spans: Sequence[tuple[int, int]],
    pred_spans: Sequence[tuple[int, int]],
) -> tuple[int, int, int]:
    gold_set = set(gold_spans)
    pred_set = set(pred_spans)
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    return tp, fp, fn


def _match_overlap_by_label(
    gold_spans: Sequence[tuple[int, int]],
    pred_spans: Sequence[tuple[int, int]],
) -> tuple[int, int, int]:
    """Greedy highest-IoU 1-to-1 overlap matching for a single label in one record."""
    if not gold_spans or not pred_spans:
        return 0, len(pred_spans), len(gold_spans)

    pairs: list[tuple[float, int, int, int]] = []
    for g_idx, (gs, ge) in enumerate(gold_spans):
        for p_idx, (ps, pe) in enumerate(pred_spans):
            inter = min(ge, pe) - max(gs, ps)
            if inter > 0:
                union = (ge - gs) + (pe - ps) - inter
                iou = inter / union if union > 0 else 0.0
                pairs.append((iou, inter, g_idx, p_idx))

    pairs.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    tp = 0
    for _iou, _inter, g_idx, p_idx in pairs:
        if g_idx in matched_g or p_idx in matched_p:
            continue
        matched_g.add(g_idx)
        matched_p.add(p_idx)
        tp += 1

    fp = len(pred_spans) - tp
    fn = len(gold_spans) - tp
    return tp, fp, fn


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def evaluate_span_predictions(
    records: Sequence[UnifiedRecord],
    predicted_spans_by_record: Sequence[Sequence[EntitySpan | SpanTuple]],
    *,
    taxonomy: Taxonomy | None = None,
    mode_name: str = "model",
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute exact & overlap Precision/Recall/F1 with tier and per-entity breakdowns."""
    if len(records) != len(predicted_spans_by_record):
        raise ValueError(
            f"Record count mismatch: got {len(records)} records and "
            f"{len(predicted_spans_by_record)} prediction lists."
        )

    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    entity_names = tax.entity_names

    exact_counts: dict[str, list[int]] = {label: [0, 0, 0] for label in entity_names}
    overlap_counts: dict[str, list[int]] = {label: [0, 0, 0] for label in entity_names}

    hard_neg_total = 0
    hard_neg_fp_records = 0

    for rec, raw_preds in zip(records, predicted_spans_by_record, strict=True):
        gold_norm = [_normalize_span_tuple(s) for s in rec.spans]
        pred_norm = [_normalize_span_tuple(s) for s in raw_preds]

        if not gold_norm:
            hard_neg_total += 1
            if pred_norm:
                hard_neg_fp_records += 1

        gold_by_label: dict[str, list[tuple[int, int]]] = {label: [] for label in entity_names}
        pred_by_label: dict[str, list[tuple[int, int]]] = {label: [] for label in entity_names}

        for s, e, label in gold_norm:
            canon = tax.normalize_label(label)
            if canon in gold_by_label:
                gold_by_label[canon].append((s, e))

        for s, e, label in pred_norm:
            canon = tax.normalize_label(label)
            if canon in pred_by_label:
                pred_by_label[canon].append((s, e))

        for label in entity_names:
            g_list = gold_by_label[label]
            p_list = pred_by_label[label]

            etp, efp, efn = _match_exact_by_label(g_list, p_list)
            exact_counts[label][0] += etp
            exact_counts[label][1] += efp
            exact_counts[label][2] += efn

            otp, ofp, ofn = _match_overlap_by_label(g_list, p_list)
            overlap_counts[label][0] += otp
            overlap_counts[label][1] += ofp
            overlap_counts[label][2] += ofn

    per_entity: dict[str, dict[str, Any]] = {}
    for label in entity_names:
        per_entity[label] = {
            "tier": tax.get_tier(label).value,
            "exact": _safe_prf(*exact_counts[label]),
            "overlap": _safe_prf(*overlap_counts[label]),
        }

    tiers: dict[str, dict[str, Any]] = {}
    for tier in (SensitivityTier.MANDATORY, SensitivityTier.CONTEXTUAL):
        tier_labels = [label for label in entity_names if tax.get_tier(label) == tier]
        e_tp = sum(exact_counts[label][0] for label in tier_labels)
        e_fp = sum(exact_counts[label][1] for label in tier_labels)
        e_fn = sum(exact_counts[label][2] for label in tier_labels)
        o_tp = sum(overlap_counts[label][0] for label in tier_labels)
        o_fp = sum(overlap_counts[label][1] for label in tier_labels)
        o_fn = sum(overlap_counts[label][2] for label in tier_labels)
        tiers[tier.value] = {
            "entities": tier_labels,
            "exact": _safe_prf(e_tp, e_fp, e_fn),
            "overlap": _safe_prf(o_tp, o_fp, o_fn),
        }

    def _summarize_overall(counts: dict[str, list[int]], match_key: str) -> dict[str, Any]:
        tot_tp = sum(counts[label][0] for label in entity_names)
        tot_fp = sum(counts[label][1] for label in entity_names)
        tot_fn = sum(counts[label][2] for label in entity_names)
        active = [
            per_entity[label][match_key]
            for label in entity_names
            if per_entity[label][match_key]["support"] > 0
        ]
        if active:
            macro_p = float(np.mean([m["precision"] for m in active]))
            macro_r = float(np.mean([m["recall"] for m in active]))
            macro_f1 = float(np.mean([m["f1"] for m in active]))
        else:
            macro_p = macro_r = macro_f1 = 0.0
        return {
            "micro": _safe_prf(tot_tp, tot_fp, tot_fn),
            "macro": {
                "active_entities": len(active),
                "precision": round(macro_p, 6),
                "recall": round(macro_r, 6),
                "f1": round(macro_f1, 6),
            },
        }

    result: dict[str, Any] = {
        "mode": mode_name,
        "num_records": len(records),
        "exact": _summarize_overall(exact_counts, "exact"),
        "overlap": _summarize_overall(overlap_counts, "overlap"),
        "tiers": tiers,
        "per_entity": per_entity,
        "hard_negatives": {
            "total": hard_neg_total,
            "false_positive_records": hard_neg_fp_records,
            "fpr": round(
                hard_neg_fp_records / hard_neg_total if hard_neg_total > 0 else 0.0,
                6,
            ),
        },
    }

    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        result["latency_ms"] = {
            "avg": round(float(np.mean(arr)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
        }

    return result


def evaluate_regex_baseline(
    records: Sequence[UnifiedRecord],
    *,
    detector: RegexBaselineDetector | None = None,
    taxonomy: Taxonomy | None = None,
) -> dict[str, Any]:
    """Benchmark Phase 1's ``RegexBaselineDetector`` on the exact same records."""
    baseline = detector if detector is not None else RegexBaselineDetector()
    preds: list[list[EntitySpan]] = []
    latencies: list[float] = []

    for rec in records:
        t0 = time.perf_counter()
        spans = baseline.detect(rec.text)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds.append(spans)

    return evaluate_span_predictions(
        records,
        preds,
        taxonomy=taxonomy,
        mode_name=baseline.name,
        latencies_ms=latencies,
    )


def _prepare_sweep_entry(
    entry: Mapping[str, Any],
    default_id2label: Mapping[int, str],
) -> tuple[UnifiedRecord, list[tuple[list[tuple[int, int]], np.ndarray]], Mapping[int, str]]:
    text = str(entry["text"])
    gold_spans = [_normalize_span_tuple(s) for s in entry.get("gold_spans", entry.get("spans", []))]
    record = UnifiedRecord(
        text=text,
        spans=gold_spans,
        source=str(entry.get("source", "val")),
        split_group=str(entry.get("split_group", "val")),
    )
    raw_id2label = entry.get("id2label", default_id2label)
    id2label = {int(k): str(v) for k, v in raw_id2label.items()}

    raw_windows = entry.get("windows")
    if raw_windows is None:
        raw_windows = [entry]

    prepared_windows: list[tuple[list[tuple[int, int]], np.ndarray]] = []
    for win in raw_windows:
        offsets = [(int(s), int(e)) for s, e in win["offset_mapping"]]
        if "probs" in win and win["probs"] is not None:
            mat = np.asarray(win["probs"], dtype=np.float64)
            if bool(win.get("is_logits", False)):
                mat = _softmax_rows(mat)
        elif "logits" in win and win["logits"] is not None:
            mat = _softmax_rows(np.asarray(win["logits"], dtype=np.float64))
        else:
            raise ValueError("Each prediction window must provide 'probs' or 'logits'.")
        prepared_windows.append((offsets, mat))

    return record, prepared_windows, id2label


def sweep_recall_threshold(
    val_predictions: Sequence[Mapping[str, Any]],
    *,
    target_mandatory_recall: float = 0.97,
    min_threshold: float = 0.15,
    max_threshold: float = 0.65,
    step: float = 0.05,
    taxonomy: Taxonomy | None = None,
    id2label: Mapping[int, str] | None = None,
    match_mode: str = "overlap",
    apply_merge: bool = True,
) -> dict[str, Any]:
    """Sweep ``bio_logits_to_spans`` thresholds to maximize F1 subject to MANDATORY recall.

    If no threshold achieves ``target_mandatory_recall``, selects the threshold
    that maximizes ``MANDATORY`` recall (breaking ties by overall micro F1).
    """
    if match_mode not in {"overlap", "exact"}:
        raise ValueError(f"match_mode must be 'overlap' or 'exact', got '{match_mode}'.")
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}.")
    if not (0.0 <= min_threshold <= max_threshold <= 1.0):
        raise ValueError(
            f"Invalid threshold range [{min_threshold}, {max_threshold}]."
        )

    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    default_id2label = id2label if id2label is not None else tax.id2label
    prepared = [_prepare_sweep_entry(entry, default_id2label) for entry in val_predictions]
    records = [item[0] for item in prepared]

    thresholds = [
        round(float(val), 4)
        for val in np.arange(min_threshold, max_threshold + (step * 0.25), step)
        if val <= max_threshold + 1e-6
    ]

    curve: list[dict[str, Any]] = []
    evals_by_threshold: dict[float, dict[str, Any]] = {}

    for threshold in thresholds:
        preds_by_rec: list[list[EntitySpan]] = []
        for record, windows, win_id2label in prepared:
            win_spans: list[EntitySpan] = []
            for offsets, probs in windows:
                decoded = bio_logits_to_spans(
                    record.text,
                    offsets,
                    probs,
                    win_id2label,
                    threshold=threshold,
                    is_logits=False,
                )
                win_spans.extend(decoded)
            if apply_merge:
                win_spans = merge_overlapping_spans(
                    win_spans,
                    priority_map=tax.priority_map,
                    source_text=record.text,
                )
            preds_by_rec.append(win_spans)

        metrics = evaluate_span_predictions(
            records,
            preds_by_rec,
            taxonomy=tax,
            mode_name=f"neural_t{threshold:.2f}",
        )
        evals_by_threshold[threshold] = metrics

        mand_m = metrics["tiers"]["MANDATORY"][match_mode]
        ctx_m = metrics["tiers"]["CONTEXTUAL"][match_mode]
        ov_m = metrics["overlap"]["micro"]
        ex_m = metrics["exact"]["micro"]

        curve.append(
            {
                "threshold": threshold,
                "mandatory_precision": mand_m["precision"],
                "mandatory_recall": mand_m["recall"],
                "mandatory_f1": mand_m["f1"],
                "contextual_precision": ctx_m["precision"],
                "contextual_recall": ctx_m["recall"],
                "contextual_f1": ctx_m["f1"],
                "overlap_micro_precision": ov_m["precision"],
                "overlap_micro_recall": ov_m["recall"],
                "overlap_micro_f1": ov_m["f1"],
                "exact_micro_precision": ex_m["precision"],
                "exact_micro_recall": ex_m["recall"],
                "exact_micro_f1": ex_m["f1"],
            }
        )

    qualifying = [
        row for row in curve if row["mandatory_recall"] >= target_mandatory_recall
    ]
    if qualifying:
        target_met = True
        best_row = max(
            qualifying,
            key=lambda row: (
                row[f"{match_mode}_micro_f1"],
                row["mandatory_f1"],
                row["mandatory_recall"],
                row["threshold"],
            ),
        )
    else:
        target_met = False
        best_row = max(
            curve,
            key=lambda row: (
                row["mandatory_recall"],
                row[f"{match_mode}_micro_f1"],
                row["mandatory_f1"],
                row["threshold"],
            ),
        )

    best_t = float(best_row["threshold"])
    return {
        "best_threshold": best_t,
        "target_mandatory_recall": float(target_mandatory_recall),
        "target_met": target_met,
        "match_mode": match_mode,
        "best_metrics": evals_by_threshold[best_t],
        "curve": curve,
    }


def save_eval_report(report: Mapping[str, Any], output_path: Path | str) -> Path:
    """Write a structured evaluation report to disk as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    return path


def format_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Format Regex vs. FP16 vs. INT8 evaluation results as a Markdown table."""
    lines: list[str] = [
        "### edge-pii-shield Benchmark Report",
        "",
        f"- **Backbone:** `{report.get('backbone', 'unknown')}`",
        f"- **Calibrated Threshold:** `{report.get('threshold', 'n/a')}` "
        f"(target MANDATORY recall: `{report.get('target_mandatory_recall', 'n/a')}`, "
        f"met: `{report.get('target_met', 'n/a')}`)",
        "",
        "| Split | Model | Micro P (ov) | Micro R (ov) | Micro F1 (ov) | "
        "Exact F1 | MANDATORY R | MANDATORY F1 | CONTEXTUAL F1 | HN FPR | Avg ms |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    splits = report.get("splits", {})
    for split_name, models in splits.items():
        if not isinstance(models, Mapping):
            continue
        for model_name, m in models.items():
            ov = m["overlap"]["micro"]
            ex = m["exact"]["micro"]
            mand = m["tiers"]["MANDATORY"]["overlap"]
            ctx = m["tiers"]["CONTEXTUAL"]["overlap"]
            hn_fpr = m.get("hard_negatives", {}).get("fpr", 0.0)
            avg_ms = m.get("latency_ms", {}).get("avg", None)
            avg_str = f"{avg_ms:.2f}" if isinstance(avg_ms, (int, float)) else "n/a"
            lines.append(
                f"| `{split_name}` | `{model_name}` | "
                f"{ov['precision']:.4f} | {ov['recall']:.4f} | {ov['f1']:.4f} | "
                f"{ex['f1']:.4f} | {mand['recall']:.4f} | {mand['f1']:.4f} | "
                f"{ctx['f1']:.4f} | {hn_fpr:.4f} | {avg_str} |"
            )

    quant = report.get("quantization_check")
    if isinstance(quant, Mapping):
        lines.extend(
            [
                "",
                "**Quantization Check (FP16 vs. INT8 ONNX):**",
                f"- Test MANDATORY recall drop: "
                f"`{quant.get('test_mandatory_recall_drop', 0.0):.4f}`",
                f"- Noisy-stress MANDATORY recall drop: "
                f"`{quant.get('noisy_mandatory_recall_drop', 0.0):.4f}`",
            ]
        )
    return "\n".join(lines)


def plot_threshold_pr_curve(
    sweep_result: Mapping[str, Any],
    output_path: Path | str,
) -> Path | None:
    """Plot threshold sweep curves (lazy matplotlib import)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping threshold_pr_curve plot.")
        return None

    curve = sweep_result.get("curve", [])
    if not curve:
        return None

    thresholds = [row["threshold"] for row in curve]
    mand_r = [row["mandatory_recall"] for row in curve]
    mand_f1 = [row["mandatory_f1"] for row in curve]
    ov_p = [row["overlap_micro_precision"] for row in curve]
    ov_r = [row["overlap_micro_recall"] for row in curve]
    ov_f1 = [row["overlap_micro_f1"] for row in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)

    ax1.plot(thresholds, mand_r, marker="o", label="MANDATORY Recall")
    ax1.plot(thresholds, mand_f1, marker="s", label="MANDATORY F1")
    ax1.plot(thresholds, ov_f1, marker="^", label="Overall Micro F1 (overlap)")
    target = sweep_result.get("target_mandatory_recall")
    if isinstance(target, (int, float)):
        ax1.axhline(
            target,
            color="crimson",
            linestyle="--",
            linewidth=1.2,
            label=f"Target {target:.2f}",
        )
    best_t = sweep_result.get("best_threshold")
    if isinstance(best_t, (int, float)):
        ax1.axvline(
            best_t,
            color="seagreen",
            linestyle=":",
            linewidth=1.4,
            label=f"Best t={best_t:.2f}",
        )
    ax1.set_title("Threshold Sweep (Recall vs. F1)")
    ax1.set_xlabel("Decoding Threshold")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8)

    ax2.plot(ov_r, ov_p, marker="o", color="steelblue")
    for t, r_val, p_val in zip(thresholds, ov_r, ov_p, strict=True):
        ax2.annotate(
            f"{t:.2f}",
            (r_val, p_val),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
        )
    ax2.set_title("Precision-Recall Curve (Overlap Micro)")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0.0, 1.05)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_entity_recall_comparison(
    evaluations: Mapping[str, Mapping[str, Any]],
    output_path: Path | str,
    *,
    match_type: str = "overlap",
) -> Path | None:
    """Plot grouped per-entity recall bars across models (lazy matplotlib import)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping entity_recall_comparison plot.")
        return None

    if not evaluations:
        return None

    first_eval = next(iter(evaluations.values()))
    entities = list(first_eval.get("per_entity", {}).keys())
    if not entities:
        return None

    model_names = list(evaluations.keys())
    x = np.arange(len(entities), dtype=np.float64)
    width = 0.8 / max(1, len(model_names))

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=140)
    for idx, model_name in enumerate(model_names):
        eval_data = evaluations[model_name]
        recalls = [
            eval_data["per_entity"][label][match_type]["recall"]
            for label in entities
        ]
        offset = (idx - (len(model_names) - 1) / 2.0) * width
        ax.bar(x + offset, recalls, width=width, label=model_name)

    ax.set_title(f"Per-Entity Recall Comparison ({match_type.title()} Match)")
    ax.set_ylabel("Recall")
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(entities, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
