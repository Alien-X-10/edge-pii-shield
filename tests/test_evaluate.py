"""Unit tests for span evaluation, regex baseline benchmark, and threshold sweep."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from kaggle.data_pipeline import UnifiedRecord
from kaggle.evaluate import (
    evaluate_regex_baseline,
    evaluate_span_predictions,
    format_benchmark_markdown,
    plot_entity_recall_comparison,
    plot_threshold_pr_curve,
    save_eval_report,
    sweep_recall_threshold,
)

from edge_pii_shield.taxonomy import get_default_taxonomy


def test_evaluate_span_predictions_exact_overlap_tiers_and_macro() -> None:
    taxonomy = get_default_taxonomy()
    records = [
        UnifiedRecord(
            text="Alice Smith email alice@example.com",
            spans=[(0, 11, "PERSON"), (18, 35, "EMAIL")],
            source="test",
            split_group="g1",
        ),
        UnifiedRecord(
            text="Order ORD-1002 shipped v2.14.3",
            spans=[],
            source="hard_neg",
            split_group="g2",
        ),
    ]
    preds = [
        # PERSON is partial overlap ("Alice"), EMAIL is exact match + one duplicate overlap
        # candidate ("alice@") that must NOT double-count TP.
        [(0, 5, "PERSON"), (18, 35, "EMAIL"), (18, 24, "EMAIL")],
        # Hard negative false positive (1 ORG span emitted).
        [(0, 5, "ORG")],
    ]

    metrics = evaluate_span_predictions(records, preds, taxonomy=taxonomy, mode_name="demo")
    assert metrics["mode"] == "demo"
    assert set(metrics["per_entity"].keys()) == set(taxonomy.entity_names)
    assert len(metrics["per_entity"]) == 9

    # Exact: EMAIL TP=1, FP=1, FN=0; PERSON TP=0, FP=1, FN=1; ORG TP=0, FP=1, FN=0
    assert metrics["per_entity"]["EMAIL"]["exact"]["tp"] == 1
    assert metrics["per_entity"]["EMAIL"]["exact"]["fp"] == 1
    assert metrics["per_entity"]["PERSON"]["exact"]["tp"] == 0
    assert metrics["per_entity"]["PERSON"]["exact"]["fn"] == 1
    assert metrics["exact"]["micro"]["tp"] == 1
    assert metrics["exact"]["micro"]["fp"] == 3
    assert metrics["exact"]["micro"]["fn"] == 1

    # Overlap: EMAIL TP=1 (no double-count!), FP=1, FN=0; PERSON TP=1, FP=0, FN=0
    assert metrics["per_entity"]["EMAIL"]["overlap"]["tp"] == 1
    assert metrics["per_entity"]["EMAIL"]["overlap"]["fp"] == 1
    assert metrics["per_entity"]["PERSON"]["overlap"]["recall"] == pytest.approx(1.0)
    assert metrics["overlap"]["micro"]["tp"] == 2
    assert metrics["overlap"]["micro"]["fp"] == 2
    assert metrics["overlap"]["micro"]["fn"] == 0

    # Tier breakdown: MANDATORY contains EMAIL (recall=1.0 overlap, 1.0 exact)
    assert metrics["tiers"]["MANDATORY"]["overlap"]["recall"] == pytest.approx(1.0)
    assert metrics["tiers"]["CONTEXTUAL"]["overlap"]["recall"] == pytest.approx(1.0)
    assert metrics["tiers"]["CONTEXTUAL"]["exact"]["recall"] == pytest.approx(0.0)

    # Hard negative FPR: 1 of 1 empty-gold records triggered a false positive.
    assert metrics["hard_negatives"]["total"] == 1
    assert metrics["hard_negatives"]["false_positive_records"] == 1
    assert metrics["hard_negatives"]["fpr"] == pytest.approx(1.0)


def test_evaluate_regex_baseline_runs_phase1_detector() -> None:
    text = "Contact alice@example.com or +91 90000 12345; card 4111-1111-1111-1111."
    records = [
        UnifiedRecord(
            text=text,
            spans=[
                (text.index("alice@example.com"), text.index("alice@example.com") + 17, "EMAIL"),
                (text.index("+91 90000 12345"), text.index("+91 90000 12345") + 15, "PHONE"),
                (
                    text.index("4111-1111-1111-1111"),
                    text.index("4111-1111-1111-1111") + 19,
                    "FINANCIAL",
                ),
            ],
            source="test",
            split_group="g1",
        ),
        UnifiedRecord(
            text="Release v2.14.3 deployed on 2026-12-25.",
            spans=[],
            source="hard_neg",
            split_group="g2",
        ),
    ]

    report = evaluate_regex_baseline(records)
    assert report["mode"] == "regex_baseline"
    assert report["tiers"]["MANDATORY"]["exact"]["recall"] == pytest.approx(1.0)
    assert report["tiers"]["MANDATORY"]["exact"]["f1"] == pytest.approx(1.0)
    assert report["hard_negatives"]["fpr"] == pytest.approx(0.0)
    assert report["latency_ms"]["avg"] >= 0.0


def test_sweep_recall_threshold_selects_highest_f1_meeting_floor() -> None:
    taxonomy = get_default_taxonomy()
    label2id = taxonomy.label2id
    n_labels = len(label2id)

    text = "mail alice@example.com order 12345"
    email_s = text.index("alice@example.com")
    email_e = email_s + len("alice@example.com")
    ord_s = text.index("12345")
    ord_e = ord_s + len("12345")

    probs = np.zeros((3, n_labels), dtype=np.float64)
    # Token 0 ("mail"): always O
    probs[0, label2id["O"]] = 1.0
    # Token 1 (EMAIL): probability 0.48 -> active for threshold <= 0.45
    probs[1, label2id["O"]] = 0.52
    probs[1, label2id["B-EMAIL"]] = 0.48
    # Token 2 ("12345"): false-positive GOV_ID probability 0.30 -> active for threshold <= 0.30
    probs[2, label2id["O"]] = 0.70
    probs[2, label2id["B-GOV_ID"]] = 0.30

    val_preds = [
        {
            "text": text,
            "gold_spans": [(email_s, email_e, "EMAIL")],
            "offset_mapping": [(0, 4), (email_s, email_e), (ord_s, ord_e)],
            "probs": probs,
        }
    ]

    result = sweep_recall_threshold(val_preds, target_mandatory_recall=0.97, taxonomy=taxonomy)
    curve_thresholds = [row["threshold"] for row in result["curve"]]
    assert curve_thresholds == [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
    assert result["target_met"] is True
    # 0.35, 0.40, 0.45 all achieve MANDATORY recall=1.0 and F1=1.0 (dropping the 0.30 FP);
    # tie-breaker picks the highest threshold (0.45) to keep precision strongest.
    assert result["best_threshold"] == pytest.approx(0.45)


def test_sweep_recall_threshold_fallback_and_multi_window_logits() -> None:
    taxonomy = get_default_taxonomy()
    label2id = taxonomy.label2id
    n_labels = len(label2id)

    text = "first@example.com second@example.com"
    s1, e1 = 0, len("first@example.com")
    s2 = text.index("second@example.com")
    e2 = s2 + len("second@example.com")

    # Window 1 logits favor B-EMAIL slightly (prob ~0.219 via softmax -> hit only at <= 0.20).
    logits_w1 = np.full((1, n_labels), -3.0, dtype=np.float64)
    logits_w1[0, label2id["O"]] = 1.0
    logits_w1[0, label2id["B-EMAIL"]] = 0.0  # exp(0)/(exp(1.0)+exp(0)+17*exp(-3)) ≈ 0.219

    # Window 2 logits strongly favor O (second email missed -> target 0.97 unreachable).
    logits_w2 = np.zeros((1, n_labels), dtype=np.float64)
    logits_w2[0, label2id["O"]] = 10.0

    val_preds = [
        {
            "text": text,
            "gold_spans": [(s1, e1, "EMAIL"), (s2, e2, "EMAIL")],
            "windows": [
                {"offset_mapping": [(s1, e1)], "logits": logits_w1},
                {"offset_mapping": [(s2, e2)], "logits": logits_w2},
            ],
        }
    ]

    result = sweep_recall_threshold(val_preds, target_mandatory_recall=0.97, taxonomy=taxonomy)
    assert result["target_met"] is False
    # Max achievable MANDATORY recall is 0.5 at threshold <= 0.20 (tie-broken to 0.20).
    assert result["best_threshold"] == pytest.approx(0.20)
    assert result["best_metrics"]["tiers"]["MANDATORY"]["overlap"]["recall"] == pytest.approx(0.5)


def test_save_report_markdown_and_optional_plots(tmp_path: Path) -> None:
    text = "alice@example.com"
    rec = UnifiedRecord(text=text, spans=[(0, len(text), "EMAIL")], source="t", split_group="g1")
    reg = evaluate_regex_baseline([rec])
    report = {
        "backbone": "microsoft/deberta-v3-small",
        "threshold": 0.35,
        "target_mandatory_recall": 0.97,
        "target_met": True,
        "splits": {"test": {"regex_baseline": reg}},
        "quantization_check": {
            "test_mandatory_recall_drop": 0.0,
            "noisy_mandatory_recall_drop": 0.0,
        },
    }
    report_path = save_eval_report(report, tmp_path / "eval_report.json")
    assert report_path.exists()

    md = format_benchmark_markdown(report)
    assert "microsoft/deberta-v3-small" in md
    assert "regex_baseline" in md

    # Plotting helpers must gracefully return None (if matplotlib absent) or write PNG.
    p1 = plot_threshold_pr_curve(
        {"curve": [], "target_mandatory_recall": 0.97, "best_threshold": 0.35},
        tmp_path / "pr.png",
    )
    p2 = plot_entity_recall_comparison({"Regex": reg}, tmp_path / "ent.png")
    assert p1 is None or p1.exists()
    assert p2 is None or p2.exists()
