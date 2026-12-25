"""Smoke tests for scripts/benchmark_local.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.benchmark_local import (
    build_benchmark_inputs,
    format_markdown_table,
    main,
    run_benchmark,
)


def test_benchmark_local_regex_mode_and_cli(tmp_path: Path) -> None:
    inputs = build_benchmark_inputs()
    assert set(inputs.keys()) == {"short", "medium", "long"}
    assert len(inputs["short"]) < len(inputs["medium"]) < len(inputs["long"])
    assert len(inputs["long"]) >= 1600

    report = run_benchmark(
        bundle_dir=tmp_path / "missing_bundle",
        runs=3,
        warmup=1,
    )
    assert report["onnx_loaded"] is False
    assert "regex_baseline" in report["results"]
    assert "onnx_int8" not in report["results"]
    for bucket in ("short", "medium", "long"):
        stats = report["results"]["regex_baseline"][bucket]
        assert stats["p50_ms"] >= 0.0
        assert stats["p95_ms"] >= stats["p50_ms"]
        assert stats["p99_ms"] >= stats["p95_ms"]
        assert stats["docs_per_sec"] > 0.0
        assert stats["rss_mb"] > 0.0

    md = format_markdown_table(report)
    assert "| Pipeline | Input | Chars | P50 (ms) | P95 (ms) | P99 (ms) |" in md
    assert "`regex_baseline`" in md

    out_json = tmp_path / "artifacts" / "local_cpu_benchmark.json"
    exit_code = main(
        [
            "--bundle-dir",
            str(tmp_path / "missing_bundle"),
            "--runs",
            "3",
            "--warmup",
            "1",
            "--output",
            str(out_json),
        ]
    )
    assert exit_code == 0
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["onnx_loaded"] is False
    assert loaded["config"]["runs"] == 3
