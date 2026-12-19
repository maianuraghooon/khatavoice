"""Compare baseline vs candidate snapshots (or MLflow runs) for improvements/regressions.

Exit codes (CI-ready):
    0 = PASS   (no gate or guardrail regressed)
    1 = FAIL   (a hard safety/correctness gate regressed)
    2 = REVIEW (a quality or latency guardrail regressed beyond tolerance)

Usage:
    python -m evals.compare
    python -m evals.compare --baseline baselines/baseline.json --candidate baselines/candidate.json --all
    python -m evals.compare --mlflow-runs <base_run_id> <cand_run_id>
    python -m evals.compare --promote
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

from evals.metric_registry import HARD_GATE_IDS, rule_for
from evals import BASELINE_PATH, CANDIDATE_PATH

EXIT_CODE = {"PASS": 0, "FAIL": 1, "REVIEW": 2}


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_mlflow_run(run_id: str) -> dict:
    import mlflow

    from evals.run_suite import default_tracking_uri

    mlflow.set_tracking_uri(default_tracking_uri())
    run = mlflow.get_run(run_id)
    return {"metadata": dict(run.data.params), "metrics": dict(run.data.metrics)}


def classify(mid: str, bv, cv, rule: dict) -> dict:
    """Classify one metric delta as improved, flat, regressed, blocked, new, dropped, or info."""
    row = {
        "id": mid,
        "baseline": bv,
        "candidate": cv,
        "kind": rule["kind"],
        "direction": rule["direction"],
        "delta": None,
        "status": None,
    }
    if rule["kind"] == "gate" and (not is_number(cv) or (bv is not None and not is_number(bv))):
        row["status"] = "blocked"
        return row
    if bv is None:
        row["status"] = "new"
        return row
    if cv is None:
        row["status"] = "dropped"
        return row

    if rule["kind"] == "info":
        if is_number(bv) and is_number(cv):
            row["delta"] = cv - bv
        row["status"] = "info"
        return row

    if not (is_number(bv) and is_number(cv)):
        row["status"] = "info"
        return row

    delta = cv - bv
    row["delta"] = delta
    higher_better = rule["direction"] == "higher"
    improved = (delta > 0) if higher_better else (delta < 0)
    if improved:
        row["status"] = "improved"
        return row

    worse = abs(delta)
    tolerance = max(rule["tol"], rule["rel_tol"] * abs(bv))
    if worse <= tolerance:
        row["status"] = "flat"
    else:
        row["status"] = "blocked" if rule["kind"] == "gate" else "regressed"
    return row


def compare(baseline: dict, candidate: dict, *, skip_ops: bool = False) -> tuple[str, list[dict]]:
    """Compare two snapshot dicts and return `(verdict, classified_rows)`."""
    b = baseline.get("metrics", {})
    c = candidate.get("metrics", {})
    metric_ids = set(b) | set(c) | HARD_GATE_IDS
    if skip_ops:
        metric_ids = {mid for mid in metric_ids if not mid.startswith("ops.")}
    rows = [classify(mid, b.get(mid), c.get(mid), rule_for(mid)) for mid in sorted(metric_ids)]

    if any(r["status"] == "blocked" for r in rows):
        verdict = "FAIL"
    elif any(r["status"] == "regressed" for r in rows):
        verdict = "REVIEW"
    else:
        verdict = "PASS"
    return verdict, rows


def fmt(v) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4g}"
    return str(v)


def print_report(verdict: str, rows: list[dict], *, show_all: bool = False) -> None:
    """Print a side-by-side baseline vs candidate diff table."""
    order = {"blocked": 0, "regressed": 1, "dropped": 2, "new": 3, "improved": 4, "flat": 5, "info": 6}
    shown = [r for r in rows if show_all or r["kind"] != "info"]
    shown.sort(key=lambda r: (order.get(r["status"], 9), r["id"]))

    print("=" * 98)
    print(f"{'metric':<46} {'baseline':>10} {'candidate':>10} {'delta':>10}  status")
    print("-" * 98)
    for r in shown:
        d = r["delta"]
        dstr = f"{d:+.4g}" if is_number(d) else ""
        marker = "  <<<" if r["status"] in ("blocked", "regressed") else ""
        print(f"{r['id']:<46} {fmt(r['baseline']):>10} {fmt(r['candidate']):>10} {dstr:>10}  {r['status']}{marker}")

    counts = Counter(r["status"] for r in rows)
    summary = "  ".join(f"{k}={counts[k]}" for k in ("blocked", "regressed", "improved", "flat", "new", "dropped", "info") if counts[k])
    print("-" * 98)
    print(summary)
    if not show_all and counts["info"]:
        print(f"({counts['info']} info metrics hidden; pass --all to show them)")
    print("=" * 98)
    print(f"VERDICT: {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare KhataVoice baseline vs candidate eval snapshots.")
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE_PATH)
    parser.add_argument("--mlflow-runs", nargs=2, metavar=("BASE_RUN_ID", "CAND_RUN_ID"), help="Compare two MLflow run IDs directly")
    parser.add_argument("--all", action="store_true", help="Include info metrics in output")
    parser.add_argument("--skip-ops", action="store_true", help="Compare a run that explicitly skipped operational evals")
    parser.add_argument("--promote", action="store_true", help="Copy candidate.json -> baseline.json when verdict is PASS")
    args = parser.parse_args()

    if args.mlflow_runs:
        baseline = load_mlflow_run(args.mlflow_runs[0])
        candidate = load_mlflow_run(args.mlflow_runs[1])
    else:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))

    b_meta, c_meta = baseline.get("metadata", {}), candidate.get("metadata", {})
    print(f"Baseline : {b_meta.get('label', '-')} | git={b_meta.get('git_sha', '-')} | prompt={b_meta.get('prompt_hash', '-')}")
    print(f"Candidate: {c_meta.get('label', '-')} | git={c_meta.get('git_sha', '-')} | prompt={c_meta.get('prompt_hash', '-')}")

    verdict, rows = compare(baseline, candidate, skip_ops=args.skip_ops or c_meta.get("skip_ops") is True)
    print_report(verdict, rows, show_all=args.all)

    if args.promote:
        if verdict == "PASS" and not args.mlflow_runs:
            shutil.copyfile(args.candidate, args.baseline)
            print(f"Promoted {args.candidate} -> {args.baseline}")
        elif verdict != "PASS":
            print("Not promoted because verdict is not PASS.")

    sys.exit(EXIT_CODE[verdict])


if __name__ == "__main__":
    main()
