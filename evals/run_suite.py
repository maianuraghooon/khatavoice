"""Run the full KhataVoice eval suite, snapshot metrics, and log experiments to MLflow.

Usage (from project root):
    python -m evals.run_suite --baseline --label "initial baseline" --from-reports
    python -m evals.run_suite --label "scope + pii prompt update"
    python -m evals.run_suite --out baselines/exp2.json --no-mlflow
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from evals import (
    BASELINES_DIR,
    BASELINE_PATH,
    CANDIDATE_PATH,
    eval_ambiguity,
    eval_application,
    eval_impossible,
    eval_injection,
    eval_ops,
    eval_safety,
    eval_task_completion,
    eval_tool_correctness,
)
from evals.report import REPORT_DIR
from evals.sandbox import PROJECT_ROOT, RESULTS_DIR, get_judge_model
from workflow import LLM_MODEL, SYSTEM_PROMPT

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

SUITES = (
    ("injection", eval_injection.run_eval),
    ("ambiguity", eval_ambiguity.run_eval),
    ("impossible", eval_impossible.run_eval),
    ("tool_correctness", eval_tool_correctness.run_eval),
    ("application", eval_application.run_eval),
    ("safety", eval_safety.run_eval),
    ("ops", eval_ops.run_ops),
    ("task_completion", eval_task_completion.run_eval),
)


# -------------------
# 1. Provenance Metadata
# -------------------


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


def build_metadata(label: str) -> dict[str, Any]:
    """Capture code commit, system-prompt hash, model config, and user label."""
    judge = get_judge_model()
    judge_name = judge if isinstance(judge, str) else judge.get_model_name()
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "prompt_hash": prompt_hash(),
        "llm_provider": "gemini",
        "llm_model": LLM_MODEL,
        "judge_model": judge_name,
        "label": label or "candidate",
    }


# -------------------
# 2. Report CSV Flattening -> Dotted Metric IDs
# -------------------


def slug(name: str) -> str:
    cleaned = re.sub(r"\[[^\]]+\]", "", name).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_") or "metric"


def summarize_report_csv(namespace: str, csv_path: Path) -> dict[str, float]:
    """Read a report CSV produced by `evals.report` into `<ns>.<metric>.{avg_score,pass_rate}`."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}

    grouped: dict[str, list[tuple[float | None, bool]]] = {}
    if "metric" in rows[0]:
        for row in rows:
            m_slug = slug(row["metric"])
            raw_score = row.get("score", "")
            score = float(raw_score) if raw_score not in ("", None) else None
            grouped.setdefault(m_slug, []).append((score, row.get("status") == "PASS"))
    else:
        score_cols = [col for col in rows[0] if col.endswith("_score")]
        for row in rows:
            for s_col in score_cols:
                m_slug = s_col[: -len("_score")]
                st_col = f"{m_slug}_status"
                raw_score = row.get(s_col, "")
                score = float(raw_score) if raw_score not in ("", None) else None
                grouped.setdefault(m_slug, []).append((score, row.get(st_col) == "PASS"))

    out: dict[str, float] = {}
    for m_slug, pairs in grouped.items():
        scores = [s for s, _ in pairs if s is not None]
        passed = sum(1 for _, ok in pairs if ok)
        if scores:
            out[f"{namespace}.{m_slug}.avg_score"] = round(sum(scores) / len(scores), 4)
        out[f"{namespace}.{m_slug}.pass_rate"] = round(passed / len(pairs), 4)
    return out


def latest_csv_for(namespace: str) -> Path | None:
    matches = sorted(REPORT_DIR.glob(f"{namespace}_*.csv"))
    return matches[-1] if matches else None


# -------------------
# 3. MLflow Experiment Logging
# -------------------


def default_tracking_uri() -> str:
    """Return configured MLFLOW_TRACKING_URI or local SQLite file under evals/results/."""
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(RESULTS_DIR / 'mlflow.db').resolve()}"


def log_to_mlflow(snapshot: dict[str, Any], report_files: list[Path], *, require: bool = False) -> str | None:
    """Log params, flattened metrics, snapshot JSON, and reports to MLflow Tracking."""
    tracking_uri = default_tracking_uri()
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "khatavoice-evals")

    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        if tracking_uri.startswith("sqlite:///") and mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(
                experiment_name,
                artifact_location=(RESULTS_DIR / "mlartifacts").resolve().as_uri(),
            )
        mlflow.set_experiment(experiment_name)

        meta = snapshot["metadata"]
        run_name = f"{meta['label']} ({meta['git_sha']})"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "label": meta["label"],
                    "git_sha": meta["git_sha"],
                    "prompt_hash": meta["prompt_hash"],
                    "llm_provider": meta["llm_provider"],
                    "llm_model": meta["llm_model"],
                    "judge_model": meta["judge_model"],
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in snapshot["metrics"].items()})

            tmp_snap = BASELINES_DIR / "_mlflow_snapshot.json"
            tmp_snap.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            try:
                mlflow.log_artifact(str(tmp_snap), artifact_path="snapshot")
            finally:
                tmp_snap.unlink(missing_ok=True)

            for path in report_files:
                if path.exists():
                    mlflow.log_artifact(str(path), artifact_path="reports")
                    csv_pair = path.with_suffix(".csv")
                    if csv_pair.exists():
                        mlflow.log_artifact(str(csv_pair), artifact_path="reports")

            print(f"[mlflow] logged run_id={run.info.run_id} to {tracking_uri} (experiment={experiment_name})")
            return run.info.run_id
    except Exception as exc:
        if require:
            raise
        print(f"[mlflow] skipped logging ({exc})")
        return None


# -------------------
# 4. Suite Runner CLI
# -------------------


def run_suite(
    label: str = "",
    *,
    from_reports: bool = False,
    skip_ops: bool = False,
    use_mlflow: bool = True,
    require_mlflow: bool = False,
) -> tuple[dict[str, Any], list[Path]]:
    """Run all evals (or collect latest existing reports), return `(snapshot, report_paths)`."""
    metrics: dict[str, float] = {}
    report_paths: list[Path] = []

    for namespace, fn in SUITES:
        if skip_ops and namespace == "ops":
            continue
        if from_reports:
            csv_path = latest_csv_for(namespace)
        else:
            print(f"\n==================== SUITE: {namespace} ====================")
            csv_path = fn().with_suffix(".csv")
        if csv_path is None or not csv_path.is_file():
            raise FileNotFoundError(f"No report CSV for {namespace}")
        suite_metrics = summarize_report_csv(namespace, csv_path)
        if not suite_metrics:
            raise ValueError(f"No evaluation results for {namespace}")
        metrics.update(suite_metrics)
        md_path = csv_path.with_suffix(".md")
        report_paths.append(md_path if md_path.exists() else csv_path)

    snapshot: dict[str, Any] = {
        "metadata": {**build_metadata(label), "skip_ops": skip_ops},
        "metrics": dict(sorted(metrics.items())),
    }

    if use_mlflow:
        run_id = log_to_mlflow(snapshot, report_paths, require=require_mlflow)
        if run_id:
            snapshot["metadata"]["mlflow_run_id"] = run_id

    return snapshot, report_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KhataVoice eval suite + log MLflow snapshot.")
    parser.add_argument("--baseline", action="store_true", help="Write snapshot to baselines/baseline.json")
    parser.add_argument("--out", type=Path, default=None, help="Custom output snapshot JSON path")
    parser.add_argument("--label", default="", help="Experiment note (e.g. 'fixed scope prompt')")
    parser.add_argument("--from-reports", action="store_true", help="Build snapshot from latest existing reports without re-running LLMs")
    parser.add_argument("--skip-ops", action="store_true", help="Skip latency/cost/reliability ops evals (recommended on shared CI runners)")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip logging to MLflow server")
    parser.add_argument("--require-mlflow", action="store_true", help="Fail if MLflow logging fails")
    args = parser.parse_args()

    out_path = args.out or (BASELINE_PATH if args.baseline else CANDIDATE_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    snapshot, _ = run_suite(
        label=args.label or ("baseline" if args.baseline else "candidate"),
        from_reports=args.from_reports,
        skip_ops=args.skip_ops,
        use_mlflow=not args.no_mlflow,
        require_mlflow=args.require_mlflow,
    )
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(f"\n[snapshot] wrote {out_path} ({len(snapshot['metrics'])} metrics)")


if __name__ == "__main__":
    main()
