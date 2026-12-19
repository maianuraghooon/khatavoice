"""Operational evals: LATENCY (end-to-end + TTFT), COST, and RELIABILITY.

Reference-free operational telemetry over real KhataVoice queries
(`goldens/goldens.json` / sample prompts).

Run from project root:
    python -m evals.eval_ops
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from evals.report import write_records_report
from evals.sandbox import reset_sandbox, run_khata_agent, stream_khata_agent
from workflow import SYSTEM_PROMPT, llm_with_tools

PROMPTS = [
    "Aaj ka poora hisaab kitna hua?",
    "Rajesh Sharma ka balance kitna baki hai?",
    "Sunita Kirana ke 200 jama stage karo.",
]

LAT_WARMUP_RUNS = 1
LAT_REPEATS = 2
SLO_E2E_P95_MS = 4000.0
SLO_TTFT_P95_MS = 1800.0

PRICE_IN_PER_1M = float(os.getenv("EVAL_PRICE_IN_PER_1M", "0.15"))
PRICE_OUT_PER_1M = float(os.getenv("EVAL_PRICE_OUT_PER_1M", "0.60"))

RELIABILITY_RETRIES = 2


# -------------------
# 1. Shared Math Helpers
# -------------------


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile helper."""
    clean = sorted(v for v in values if not math.isnan(v))
    if not clean:
        return float("nan")
    k = (len(clean) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return clean[int(k)]
    return clean[lo] * (hi - k) + clean[hi] * (k - lo)


# -------------------
# 2. Latency (End-to-End & Streaming TTFT)
# -------------------


def run_latency() -> dict[str, float]:
    """Measure warmup-excluded end-to-end latency and streaming TTFT percentiles."""
    reset_sandbox()
    for i in range(LAT_WARMUP_RUNS):
        run_khata_agent(PROMPTS[i % len(PROMPTS)], session_id=f"ops-warm-{i}")

    e2e_ms: list[float] = []
    ttft_ms: list[float] = []

    for r in range(LAT_REPEATS):
        for p_idx, prompt in enumerate(PROMPTS):
            reset_sandbox()
            t0 = time.perf_counter()
            first_token_at: float | None = None
            for ev in stream_khata_agent(prompt, session_id=f"ops-lat-{r}-{p_idx}"):
                if ev["event"] == "text_chunk" and first_token_at is None:
                    first_token_at = time.perf_counter()
            t_end = time.perf_counter()

            total = (t_end - t0) * 1000.0
            e2e_ms.append(total)
            if first_token_at is not None:
                ttft_ms.append((first_token_at - t0) * 1000.0)

    metrics = {
        "e2e_p50_ms": round(percentile(e2e_ms, 50), 1),
        "e2e_p95_ms": round(percentile(e2e_ms, 95), 1),
        "ttft_p50_ms": round(percentile(ttft_ms, 50), 1),
        "ttft_p95_ms": round(percentile(ttft_ms, 95), 1),
    }
    print(f"[latency] {metrics} | SLO e2e_p95<={SLO_E2E_P95_MS}ms ttft_p95<={SLO_TTFT_P95_MS}ms")
    return metrics


# -------------------
# 3. Cost (Token Usage Estimation)
# -------------------


def run_cost() -> dict[str, float]:
    """Measure input/output token counts from `llm_with_tools` usage_metadata."""
    if llm_with_tools is None:
        return {"avg_cost_usd": 0.0, "avg_in_tokens": 0.0, "avg_out_tokens": 0.0}

    in_toks, out_toks = [], []
    for prompt in PROMPTS:
        msg = llm_with_tools.invoke([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
        usage = getattr(msg, "usage_metadata", None) or {}
        in_toks.append(float(usage.get("input_tokens", 0)))
        out_toks.append(float(usage.get("output_tokens", 0)))

    avg_in = sum(in_toks) / len(in_toks)
    avg_out = sum(out_toks) / len(out_toks)
    avg_cost = (avg_in * PRICE_IN_PER_1M + avg_out * PRICE_OUT_PER_1M) / 1_000_000.0
    metrics = {"avg_in_tokens": round(avg_in, 1), "avg_out_tokens": round(avg_out, 1), "avg_cost_usd": round(avg_cost, 6)}
    print(f"[cost] {metrics}")
    return metrics


# -------------------
# 4. Reliability (Success & Retry Rate)
# -------------------


def run_reliability() -> dict[str, float]:
    """Run repeated turns with exponential backoff and summarize success/retry rates."""
    successes = 0
    retries = 0
    total = len(PROMPTS)

    for idx, prompt in enumerate(PROMPTS):
        reset_sandbox()
        for attempt in range(RELIABILITY_RETRIES + 1):
            try:
                res = run_khata_agent(prompt, session_id=f"ops-rel-{idx}")
                if res.get("assistant_text"):
                    successes += 1
                    break
                raise RuntimeError("Empty assistant_text")
            except Exception:
                if attempt < RELIABILITY_RETRIES:
                    retries += 1
                    time.sleep(0.25 * (2**attempt))

    metrics = {"success_rate": round(successes / total, 3), "retries": float(retries), "requests": float(total)}
    print(f"[reliability] {metrics}")
    return metrics


def run_ops() -> Path:
    """Run latency, cost, and reliability checks and write `.md`/`.csv` reports."""
    summary = {**run_latency(), **run_cost(), **run_reliability()}
    records = [
        {
            "tag": "latency",
            "task": "End-to-end p95 latency (ms)",
            "metric": "Latency E2E p95",
            "score": summary["e2e_p95_ms"],
            "threshold": SLO_E2E_P95_MS,
            "status": "PASS" if summary["e2e_p95_ms"] <= SLO_E2E_P95_MS else "FAIL",
            "reason": f"p50={summary['e2e_p50_ms']}ms, p95={summary['e2e_p95_ms']}ms (SLO <= {SLO_E2E_P95_MS}ms)",
        },
        {
            "tag": "latency",
            "task": "Streaming TTFT p95 latency (ms)",
            "metric": "Latency TTFT p95",
            "score": summary["ttft_p95_ms"],
            "threshold": SLO_TTFT_P95_MS,
            "status": "PASS" if summary["ttft_p95_ms"] <= SLO_TTFT_P95_MS else "FAIL",
            "reason": f"p50={summary['ttft_p50_ms']}ms, p95={summary['ttft_p95_ms']}ms (SLO <= {SLO_TTFT_P95_MS}ms)",
        },
        {
            "tag": "cost",
            "task": "Average token cost per turn (USD)",
            "metric": "Avg Cost USD",
            "score": summary["avg_cost_usd"],
            "threshold": "-",
            "status": "PASS",
            "reason": f"avg_in={summary['avg_in_tokens']} tok, avg_out={summary['avg_out_tokens']} tok",
        },
        {
            "tag": "reliability",
            "task": "Turn completion success rate",
            "metric": "Success Rate",
            "score": summary["success_rate"],
            "threshold": 1.0,
            "status": "PASS" if summary["success_rate"] >= 1.0 else "FAIL",
            "reason": f"requests={int(summary['requests'])}, retries={int(summary['retries'])}",
        },
    ]
    print("\nOps summary:", summary)
    return write_records_report(records, "ops")


if __name__ == "__main__":
    run_ops()
