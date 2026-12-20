# 05 LLM Eval Harness (`eval05`)

High-accuracy, **4-stage cascaded LLM evaluation engine** engineered in Python 3.14 (`uv`-managed) to outperform naive single-judge harnesses (Promptfoo, DeepEval, Ragas baselines) by a **statistically verified >= +5.0% evaluator accuracy** against human ground truth.

## Architecture

1. **Stage 3A — Deterministic Gate (`eval05.graders.deterministic`)**
   - Zero-variance checks run first and **short-circuit on failure** (making 0 LLM judge calls):
     - **JSON Schema** validation (`jsonschema` Draft 2020-12)
     - **Regex / Policy** required & forbidden pattern enforcement
     - **Citation Trace Verification** checking `[span:<id>]` references against `Retrieve` / `ToolCall` trace spans
     - **Fuel-Capped WebAssembly Sandbox** (`wasmtime` with `consume_fuel=True`, cleanly trapping infinite loops)
2. **Stage 3B — Atomic Binary Rubrics (`eval05.graders.rubric`, `configs/rubrics/`)**
   - Versioned YAML rubrics decomposing quality into independent, observable `PASS`/`FAIL` criteria (no holistic 1–10 scores), cryptographically hashed via `blake3`.
3. **Stage 3C — Cross-Family Debiased Jury / PoLL (`eval05.graders.jury`)**
   - Fans out concurrently across `>= 3` disjoint `ModelFamily` values (`OpenAI`, `Anthropic`, `Gemini`, `Llama`, `Qwen`, `Mistral`, `DeepSeek`).
   - **Strict Lineage Isolation:** automatically excludes any judge matching the generator's `ModelFamily` *before* any provider call.
   - **Dual-Order Position-Swap Debiasing:** runs both `(A,B)` and `(B,A)` orderings and flags inconsistent position flips.
4. **Stage 3D — Calibrated Fusion & Human Escalation (`eval05.stats.calibration`)**
   - Combines 6 deterministic & jury signals via fitted L2-regularized logistic/Platt calibration (`scikit-learn` + `numpy`) with BLAKE3-hashed weights.
   - Routes borderline scores (`0.40 <= p_hat <= 0.60`), split jury votes, or position flips to the `needs_human_review` escalation queue (`eval05 tui`).
5. **Span-Native Reproducibility, Caching & Analytics**
   - OpenTelemetry-aligned `TraceSpan` trees (`Retrieve`, `ToolCall`, `LlmCall`, `FinalOutput`).
   - Immutable `RunManifest` locking `dataset_sha`, `rubric_sha`, model specs, judge versions, and `calibration_weights_sha`.
   - `blake3` content-addressed embedded SQLite WAL cache (`eval05.cache`) for fast, deterministic replay.
   - Embedded **DuckDB + Parquet** run store and SQL regression differ (`eval05.store`).
6. **Statistical Proof Gate (`eval05 ablate`)**
   - Exact binomial / Edwards continuity-corrected **McNemar's test** (`p < 0.01`)
   - Deterministic **10,000-resample paired bootstrap** 95% CI on `Delta Acc = Acc(M4) - Acc(B0)`
   - **Cohen's kappa** against human gold labels and 10-bin **Expected Calibration Error (ECE)**
   - Exits with code `1` if `Delta Acc < 0.05`, `CI_95_low < 0.05`, or `p >= 0.01`.

## Verified 500-Case Offline Benchmark (`B0` vs `M4`)

Reproduced offline via `uv run python benchmarks/run_500_case_ablation.py`:

| Metric | B0 (Single Judge) | M4 (4-Stage Cascade) | Delta / Proof |
| :--- | ---: | ---: | :--- |
| **Accuracy vs Human** | `0.7620` | `0.9420` | **`+0.1800`** (gate `>= +0.05`) |
| **Cohen's kappa** | `0.5187` | `0.8836` | **`+0.3649`** |
| **10-bin ECE** | `0.1673` | `0.0867` | **`-0.0806`** |
| **10,000x Paired Bootstrap 95% CI** | — | — | **`[+0.1380, +0.2220]`** (low `>= +0.05`) |
| **McNemar's Test** | `b = 19` | `c = 109` | **`chi2 = 61.883, p = 3.645e-15`** (`< 0.01`) |
| **CI Proof Gate** | — | — | **PASSED (exit code 0)** |

## Quickstart

```bash
# Install dependencies into .venv
uv sync

# Run full lint, strict static type check, and test suite
uv run ruff check src tests benchmarks
uv run mypy --strict src benchmarks
uv run pytest -v

# Run 500-case offline calibration + B0 vs M4 benchmark
uv run python benchmarks/run_500_case_ablation.py

# Verify CI proof gate via CLI
uv run eval05 ablate --b0-run bench-b0-500 --m4-run bench-m4-500 --store benchmarks/artifacts/benchmark_500.duckdb

# Run SQL regression diff
uv run eval05 diff --base bench-b0-500 --candidate bench-m4-500 --store benchmarks/artifacts/benchmark_500.duckdb

# Inspect Stage 3D human-escalation queue interactively
uv run eval05 tui --store benchmarks/artifacts/benchmark_500.duckdb --run-id bench-m4-500
```
