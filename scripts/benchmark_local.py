"""Local CPU latency and RAM benchmark suite for edge-pii-shield.

Usage:
    python scripts/benchmark_local.py --bundle-dir models/export_bundle --runs 50
    python scripts/benchmark_local.py --bundle-dir models/export_bundle --runs 50 \
        --output artifacts/local_cpu_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from edge_pii_shield.detectors.onnx_detector import REQUIRED_BUNDLE_FILES, ONNXPIIDetector
from edge_pii_shield.detectors.regex_baseline import RegexBaselineDetector
from edge_pii_shield.pipeline import PrivacyFirewall

_FAKE_KEY = "sk-test-" + "BenchmarkSyntheticKey00001111"

SHORT_TEXT = (
    "Email demo-user@example.com or call +91 90000 12345 about card 4111-1111-1111-1111."
)

MEDIUM_TEXT = (
    "Escalation ticket #4821 opened by Alex Placeholder for Jane Doe at Example Corp. "
    "Primary contact email is jane.doe@example.com and secondary phone is +91 90000 54321. "
    "Billing flagged card 4111-1111-1111-1111, IFSC ABCD0000001, and PAN ABCPK1234F "
    "during checkout from IPv4 address 192.0.2.42 near 221B Test Street, Example City. "
    f"Engineering also asked to rotate synthetic key {_FAKE_KEY} right away."
)


def _build_long_text(target_chars: int = 1800) -> str:
    paragraphs = [
        MEDIUM_TEXT,
        (
            "Follow-up log: service=billing-worker version=v2.14.3 returned HTTP 502 from "
            "upstream node 198.51.100.19 while retrying invoice sync for Rahul Sample "
            "(rahul.sample@example.com, (555) 010-2040). Request metadata matched zero "
            "unexpected exceptions after timeout adjustment."
        ),
        (
            "Compliance note: synthetic SSN 123-45-6789 and patient follow-up reference "
            "for mild migraine were included in the escalated support thread. Please keep "
            "all raw identifiers strictly on-device and transmit only session placeholders."
        ),
    ]
    chunks: list[str] = []
    idx = 0
    while len("\n\n".join(chunks)) < target_chars:
        chunks.append(paragraphs[idx % len(paragraphs)])
        idx += 1
    combined = "\n\n".join(chunks)
    if len(combined) > target_chars:
        # Trim cleanly at the nearest word boundary near target_chars.
        cut = combined.rfind(" ", 0, target_chars)
        combined = combined[: cut if cut > target_chars - 80 else target_chars]
    return combined


LONG_TEXT = _build_long_text(1800)


def build_benchmark_inputs() -> dict[str, str]:
    """Return strictly synthetic Short, Medium, and Long benchmark payloads."""
    return {
        "short": SHORT_TEXT,
        "medium": MEDIUM_TEXT,
        "long": LONG_TEXT,
    }


def _rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def _benchmark_callable(
    fn: Callable[[str], Any],
    text: str,
    *,
    runs: int,
    warmup: int,
) -> dict[str, float]:
    for _ in range(warmup):
        fn(text)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(text)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50, p95, p99 = (float(x) for x in np.percentile(arr, [50, 95, 99]))
    throughput = (1000.0 / mean_ms) if mean_ms > 0 else 0.0
    return {
        "chars": float(len(text)),
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
        "docs_per_sec": round(throughput, 2),
        "rss_mb": _rss_mb(),
    }


def _bundle_ready(bundle_dir: Path) -> bool:
    return all((bundle_dir / name).is_file() for name in REQUIRED_BUNDLE_FILES)


def run_benchmark(
    *,
    bundle_dir: Path | str = "models/export_bundle",
    runs: int = 50,
    warmup: int = 3,
    intra_op_num_threads: int = 0,
) -> dict[str, Any]:
    """Benchmark Regex, optional INT8 ONNX, and Hybrid pipelines on local CPU."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}.")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")

    resolved_bundle = Path(bundle_dir)
    inputs = build_benchmark_inputs()
    baseline_rss_mb = _rss_mb()

    results: dict[str, dict[str, dict[str, float]]] = {}
    regex_detector = RegexBaselineDetector()
    results["regex_baseline"] = {
        size: _benchmark_callable(regex_detector.detect, text, runs=runs, warmup=warmup)
        for size, text in inputs.items()
    }

    onnx_loaded = False
    model_info: dict[str, Any] | None = None
    if _bundle_ready(resolved_bundle):
        onnx_detector = ONNXPIIDetector(
            resolved_bundle,
            intra_op_num_threads=intra_op_num_threads,
        )
        onnx_detector.warmup()
        onnx_loaded = True
        model_info = onnx_detector.metadata()

        results["onnx_int8"] = {
            size: _benchmark_callable(onnx_detector.detect, text, runs=runs, warmup=warmup)
            for size, text in inputs.items()
        }

        hybrid_fw = PrivacyFirewall(
            detectors=[onnx_detector, regex_detector],
            mode="hybrid_onnx_regex",
            model_info=model_info,
        )
        results["hybrid_onnx_regex"] = {
            size: _benchmark_callable(
                lambda payload, fw=hybrid_fw: fw.redact(payload, session_id="bench"),
                text,
                runs=runs,
                warmup=warmup,
            )
            for size, text in inputs.items()
        }

    return {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "config": {
            "bundle_dir": str(resolved_bundle),
            "runs": runs,
            "warmup": warmup,
            "intra_op_num_threads": intra_op_num_threads,
        },
        "onnx_loaded": onnx_loaded,
        "model_info": model_info,
        "baseline_rss_mb": baseline_rss_mb,
        "input_lengths": {name: len(text) for name, text in inputs.items()},
        "results": results,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    """Format local CPU benchmark metrics as a clean Markdown table."""
    lines = [
        "### edge-pii-shield Local CPU Latency & RAM Benchmark",
        "",
        f"- **Runs / Input:** `{report['config']['runs']}` "
        f"(warmup: `{report['config']['warmup']}`)",
        f"- **ONNX Bundle Loaded:** `{report['onnx_loaded']}` "
        f"(`{report['config']['bundle_dir']}`)",
        f"- **Baseline RSS:** `{report['baseline_rss_mb']:.2f} MB`",
    ]
    model_info = report.get("model_info")
    if isinstance(model_info, dict):
        lines.append(
            f"- **Model:** `{model_info.get('model_name')}` "
            f"(`{model_info.get('file_size_mb')} MB`, "
            f"threshold=`{model_info.get('threshold')}`, "
            f"max_length=`{model_info.get('max_length')}`)"
        )
    else:
        lines.append(
            "- **Note:** ONNX bundle not found; benchmarked `regex_baseline` only. "
            "Drop Kaggle export files into `models/export_bundle/` to benchmark "
            "`onnx_int8` and `hybrid_onnx_regex`."
        )

    lines.extend(
        [
            "",
            "| Pipeline | Input | Chars | P50 (ms) | P95 (ms) | P99 (ms) "
            "| Throughput (docs/s) | RSS (MB) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for pipeline_name, buckets in report["results"].items():
        for bucket_name, stats in buckets.items():
            lines.append(
                f"| `{pipeline_name}` | `{bucket_name}` | {int(stats['chars'])} | "
                f"{stats['p50_ms']:.3f} | {stats['p95_ms']:.3f} | {stats['p99_ms']:.3f} | "
                f"{stats['docs_per_sec']:.2f} | {stats['rss_mb']:.2f} |"
            )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local CPU latency and RAM for edge-pii-shield detectors."
    )
    parser.add_argument(
        "--bundle-dir",
        type=str,
        default="models/export_bundle",
        help="Path to Kaggle export bundle directory (default: models/export_bundle).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=50,
        help="Number of timed iterations per input bucket (default: 50).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Warmup iterations before timing (default: 3).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="ONNX Runtime intra_op_num_threads (0 = auto, default: 0).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output JSON path (e.g., artifacts/local_cpu_benchmark.json).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(
        bundle_dir=args.bundle_dir,
        runs=args.runs,
        warmup=args.warmup,
        intra_op_num_threads=args.threads,
    )
    print(format_markdown_table(report))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
