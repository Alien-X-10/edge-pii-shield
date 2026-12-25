# edge-pii-shield

A zero-cost, local-first **Reversible Edge Privacy Firewall** that detects PII on CPU, replaces entities with consistent session-scoped placeholders (`[PERSON_1]`, `[EMAIL_1]`, `[FINANCIAL_1]`, `[SECRET_KEY_1]`), emits strictly privacy-safe SHA-256 audit metadata, forwards only sanitized payloads to cloud or local LLMs, and safely rehydrates responses on-device.

## Architecture (Phases 1–3)

```text
+------------------------------------------------------------------------------+
|                        LOCAL DEVICE (CPU-Only, 12 GB RAM)                    |
|                                                                              |
|  User / OpenAI SDK / Live Demo UI (GET /)                                    |
|            |                                                                 |
|            v                                                                 |
|  +------------------------------------------------------------------------+  |
|  |         FastAPI Reversible Privacy Proxy (edge-pii-serve)              |  |
|  |  /v1/redact   /v1/rehydrate   /v1/proxy/chat   /v1/chat/completions    |  |
|  |                                                                        |  |
|  |  1. PrivacyFirewall.from_bundle("models/export_bundle")                |  |
|  |     - hybrid_onnx_regex : ONNXPIIDetector (INT8 CPU) + RegexBaseline   |  |
|  |     - regex_fallback    : RegexBaselineDetector (if bundle absent)     |  |
|  |  2. Recall-first Span Merger (configs/labels.yaml priorities)          |  |
|  |  3. Thread-safe TTL TokenVault (consistent [ENTITY_N] placeholders)    |  |
|  |  4. Bounded AuditRingBuffer (GET /v1/audit — SHA-256 hashes ONLY)      |  |
|  +-------------------------------+----------------------------------------+  |
+----------------------------------|-------------------------------------------+
                                   |
           Wire Boundary (ONLY [ENTITY_N] tokens — ZERO raw PII)
                                   |
                                   v
          +---------------------------------------------------+
          |  Mock Cloud LLM (default, zero-cost, local)       |
          |  OR OpenAI-compatible UPSTREAM_BASE_URL + API_KEY |
          +------------------------+--------------------------+
                                   |
                Reply referencing [ENTITY_N] placeholders
                                   v
                  Local TokenVault.rehydrate() -> User
```

- **Phase 1 — Core Privacy Engine:** Canonical BIO taxonomy (`configs/labels.yaml`), Pydantic privacy-safe schemas, recall-first span merging, thread-safe TTL `TokenVault`, and deterministic `RegexBaselineDetector`.
- **Phase 2 — Remote Kaggle T4 Training & Export (`kaggle/`):** Fine-tunes `microsoft/deberta-v3-small` with tier-weighted loss, calibrates recall-first decoding threshold (`0.65`), benchmarks FP16 vs. INT8 ONNX vs. Regex, and exports `model_int8.onnx` + `tokenizer.json` + `inference_config.json`.
- **Phase 3 — Local CPU Runtime, Proxy & Live Demo UI:** Standalone `ONNXPIIDetector` (zero `transformers` / PyTorch dependency, `tokenizers<1.0`), `PrivacyFirewall.from_bundle()`, FastAPI reversible proxy + OpenAI-compatible `/v1/chat/completions`, zero-build dark-mode Demo UI (`GET /`), and CPU latency/RAM benchmark suite.

## Version 2 Evaluation Results (`microsoft/deberta-v3-small`)

Metrics below are read directly from `models/export_bundle/eval_report.json` (gitignored locally alongside model weights).

- **Training Sources:** `ai4privacy/pii-masking-300k` (`29,908`), `nvidia/Nemotron-PII` (`25,000`), `synthetic_noisy_chat` (`2,500`), `synthetic_hard_negative` (`1,000`)
- **Group-Isolated Splits:** `train=47,047`, `val=5,701`, `test=5,660`, `noisy_stress=5,660` (`1,088` hard-negative records)
- **Tier Loss Weights:** `outside=1.0`, `contextual=2.0`, `mandatory=3.5`
- **Calibrated Threshold:** `0.65` (target `MANDATORY` overlap recall `0.97`, `target_met=true`)
- **Dynamic INT8 ONNX Size (`MatMul`, `Gemm`):** `539.59 MB` (FP32) → **`445.28 MB`** (INT8)

### Clean `test` Split (`5,660` records)

| Model | MANDATORY R (ov) | MANDATORY R (exact) | MANDATORY P (ov) | CONTEXTUAL R (ov) | Micro F1 (ov) | Micro F1 (exact) | Hard-Neg FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `regex_baseline` | 0.4859 | 0.4717 | 0.7574 | 0.0508 | 0.3292 | 0.3210 | 0.1011 (`110/1088`) |
| `neural_fp16` | 0.9866 | 0.9763 | 0.9441 | 0.9864 | 0.9698 | 0.9610 | 0.0726 (`79/1088`) |
| `neural_int8` | **0.9733** | 0.9479 | **0.9505** | 0.9544 | **0.9633** | 0.9389 | **0.0432** (`47/1088`) |

### `noisy_stress` Split (`5,660` records — casing, whitespace & typo perturbations)

| Model | MANDATORY R (ov) | MANDATORY R (exact) | MANDATORY P (ov) | CONTEXTUAL R (ov) | Micro F1 (ov) | Micro F1 (exact) | Hard-Neg FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `regex_baseline` | 0.4851 | 0.4709 | 0.7635 | 0.0508 | 0.3293 | 0.3210 | 0.1011 (`110/1088`) |
| `neural_fp16` | 0.9835 | 0.9676 | 0.9310 | 0.9725 | 0.9432 | 0.9283 | 0.1406 (`153/1088`) |
| `neural_int8` | 0.9571 | 0.9202 | **0.9370** | 0.9007 | 0.9252 | 0.8842 | **0.0809** (`88/1088`) |

- **Quantization Recall Drop (FP16 → INT8, `max_acceptable_recall_drop=0.02`):**
  - Clean `test`: **`1.34%`** (`0.013353`) — within budget.
  - `noisy_stress`: **`2.64%`** (`0.026421`) — exceeds `2.0%` budget (see [Known Limitations & Next Steps](#known-limitations--next-steps)).

### Evaluation Plots

![Threshold Precision-Recall Curve](artifacts/threshold_pr_curve.png)

![Per-Entity Recall Comparison](artifacts/entity_recall_comparison.png)

## Local Laptop CPU Benchmark (`--threads 2`)

Measured locally on CPU-only hardware using `artifacts/local_cpu_benchmark.json` (`Windows-11-10.0.22631-SP0`, Python `3.14.7`, `2` physical / `4` logical cores, `11.84 GB` RAM, `50` timed runs, `3` warmup runs, baseline RSS `66.92 MB`). Setting `EDGE_PII_INTRA_OP_THREADS=2` matches the laptop's 2 physical cores and avoids thread-oversubscription spikes seen at default (`0`/auto) and `4` threads.

| Pipeline | Input | Chars | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (docs/s) | RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `regex_baseline` | `short` | 83 | 0.253 | 0.611 | 0.916 | 3211.96 | 68.41 |
| `regex_baseline` | `medium` | 424 | 0.716 | 1.084 | 3.014 | 1210.29 | 68.41 |
| `regex_baseline` | `long` | 1789 | 3.669 | 10.326 | 16.645 | 209.77 | 68.43 |
| `onnx_int8` | `short` | 83 | 51.792 | 86.678 | 98.150 | 17.82 | 619.06 |
| `onnx_int8` | `medium` | 424 | 244.864 | 644.282 | 1101.728 | 3.16 | 623.88 |
| `onnx_int8` | `long` | 1789 | 945.257 | 2397.899 | 3324.396 | 0.87 | 676.31 |
| `hybrid_onnx_regex` | `short` | 83 | 37.830 | 80.140 | 86.051 | 22.38 | 676.36 |
| `hybrid_onnx_regex` | `medium` | 424 | 148.714 | 504.517 | 636.789 | 4.71 | 676.36 |
| `hybrid_onnx_regex` | `long` | 1789 | 1407.700 | 3862.560 | 4338.432 | 0.58 | 676.37 |

*(Startup idle RSS with `hybrid_onnx_regex` loaded on FastAPI `/health` is `~508 MB`, well inside a 12 GB RAM budget.)*

## Known Limitations & Next Steps

1. **`noisy_stress` Quantization Recall Drop (`2.64%`):** Dynamic INT8 drops `MANDATORY` overlap recall by `0.026421` (`0.9835 → 0.9571`), exceeding the `2.0%` budget under synthetic casing/whitespace/typo noise. Per-entity overlap recall drops on `noisy_stress` are concentrated on **`MEDICAL`** (`MANDATORY`: `0.9551 → 0.8639`, `-9.12%`) and **`ORG`** (`CONTEXTUAL`: `0.9870 → 0.8135`, `-17.35%`), followed by `FINANCIAL` (`-6.15%`). *Next step:* evaluate static INT8 PTQ with a representative calibration split or quantization-aware training (QAT), plus heavier noisy augmentation for `MEDICAL` and `ORG`.
2. **Unquantized DeBERTa Embedding Table (`445.28 MB` on disk):** Dynamic INT8 currently quantizes only `MatMul` and `Gemm` ops (`539.59 MB → 445.28 MB`), leaving DeBERTa-v3's 128k-token embedding matrix in FP32 and pushing runtime RSS to `~508–676 MB`. *Next step:* apply INT8 embedding/weight quantization or benchmark a compact-vocabulary backbone (e.g., ModernBERT or DistilBERT-class) to reduce footprint toward `<150 MB`.
3. **Minor Address Splitting & Trailing Punctuation:** On synthetic multi-part addresses (e.g., `221B Test Street, Example City`), the token classifier can split spans around words like `"Example"` and occasionally absorb adjacent trailing commas/punctuation. *Next step:* add a lightweight boundary/punctuation cleanup pass after `merge_overlapping_spans` and broaden multi-clause postal address templates.

## Local Environment Rule

> Do **not** install PyTorch, CUDA, `transformers`, `datasets`, or any `[train]` packages in the local `.venv`. Keep `tokenizers>=0.19,<1.0` pinned so standalone `Tokenizer.from_file()` preserves `offsets`, `overflowing`, and `special_tokens_mask`. All training/export libraries live under `[train]` in `pyproject.toml`.

## Quickstart & Verification

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
ruff check src tests scripts
```

All **84 pytest tests** pass (`84 passed`, covering taxonomy, schemas, span merging, session vault, regex baseline, data alignment, evaluation, mock-session ONNX sliding-window inference, FastAPI proxy/audit leak checks, and benchmark CLI smoke tests).

## Launch the Local Privacy Proxy & Live Demo UI

Recommended launch command (pinned to 2 physical CPU threads):

```powershell
$env:EDGE_PII_INTRA_OP_THREADS = "2"; .\.venv\Scripts\edge-pii-serve.exe
```

Open `http://127.0.0.1:8000/` in your browser. Out of the box (if `models/export_bundle/` is empty), the server gracefully falls back to **`regex_fallback`** mode with a built-in zero-cost **Mock Cloud LLM**. Once `model_int8.onnx`, `tokenizer.json`, and `inference_config.json` are placed in `models/export_bundle/`, restarting switches automatically to **`hybrid_onnx_regex`**.

*(Note: launch with `edge-pii-serve` or `uvicorn edge_pii_shield.api.app:app` rather than `python -m edge_pii_shield.api.app` to avoid Python's harmless `runpy` pre-import `RuntimeWarning`.)*

### Optional Live OpenAI-Compatible Upstream

```powershell
$env:UPSTREAM_BASE_URL = "https://api.openai.com/v1"
$env:UPSTREAM_API_KEY  = "your-api-key"
$env:UPSTREAM_MODEL    = "gpt-4o-mini"
$env:EDGE_PII_INTRA_OP_THREADS = "2"; .\.venv\Scripts\edge-pii-serve.exe
```

### Re-run the Local CPU Benchmark

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_local.py --bundle-dir models/export_bundle --threads 2 --output artifacts/local_cpu_benchmark.json
```

## Project Layout

```text
artifacts/
  local_cpu_benchmark.json     # Saved 2-thread local CPU benchmark metrics
  threshold_pr_curve.png       # Tracked Kaggle threshold sweep & PR curve plot
  entity_recall_comparison.png # Tracked per-entity recall comparison plot
configs/
  labels.yaml                  # Canonical BIO PII taxonomy, tiers, priorities, and aliases
  train_t4.yaml                # Kaggle T4 training, loss weighting, calibration & export config
kaggle/                        # Remote Kaggle training and INT8 ONNX export pipeline
models/
  export_bundle/               # Local drop-in INT8 ONNX bundle (gitignored)
scripts/
  benchmark_local.py           # Local CPU P50/P95/P99 latency, throughput & RSS benchmark
src/edge_pii_shield/
  taxonomy.py                  # Taxonomy loader, BIO mappings, and label normalization
  schemas.py                   # Pydantic schemas & SHA-256 truncation helper
  spans.py                     # Recall-first span merging and BIO-to-span alignment
  vault.py                     # Thread-safe TTL session TokenVault and safe rehydration
  pipeline.py                  # PrivacyFirewall orchestrator & from_bundle() factory
  detectors/
    base.py                    # Abstract PIIDetector interface
    regex_baseline.py          # Deterministic regex & checksum detector
    onnx_detector.py           # Standalone CPU INT8 ONNX Runtime detector (tokenizers < 1.0)
  api/
    app.py                     # FastAPI reversible proxy, OpenAI gateway & AuditRingBuffer
  ui/
    index.html                 # Zero-build dark-mode live Demo UI (served at GET /)
tests/                         # Pytest unit & integration test suite (84 tests)
```
