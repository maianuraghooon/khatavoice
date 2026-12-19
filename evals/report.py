"""Write task-by-task Markdown and CSV reports to `evals/results/reports/`."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.sandbox import RESULTS_DIR

REPORT_DIR = RESULTS_DIR / "reports"

EXTRAS = [
    ("task", "Task (as the judge understood it)"),
    ("outcome", "Outcome (as the judge summarised it)"),
]


def as_dict(metrics):
    if isinstance(metrics, dict):
        return metrics
    return {getattr(metrics, "__name__", "Metric"): metrics}


def result_fields(metric):
    score = metric.score
    error = getattr(metric, "error", None)
    if score is None:
        status = "ERROR" if error else "NOT SCORED"
    else:
        status = "PASS" if score >= metric.threshold else "FAIL"
    reason = error or metric.reason or (
        "The run stopped before this task was graded." if score is None else ""
    )
    extras = []
    for attr, label in EXTRAS:
        value = getattr(metric, attr, None)
        if value:
            if isinstance(value, list):
                value = " -> ".join(f"({i}) {s}" for i, s in enumerate(value, 1))
            extras.append((label, str(value)))
    return {
        "score": "" if score is None else round(score, 2),
        "status": status,
        "reason": reason,
        "extras": extras,
    }


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def write_report(rows, report_name: str) -> Path:
    """Write `<report_name>_<timestamp>.{md,csv}` from `(golden, metric-or-{name: metric})` pairs."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    tasks = []
    for i, (golden, metrics) in enumerate(rows, 1):
        meta = golden.additional_metadata or {}
        tasks.append({
            "#": i,
            "difficulty": meta.get("difficulty", meta.get("category", "")),
            "task": golden.input,
            "results": {name: result_fields(m) for name, m in as_dict(metrics).items()},
            "thresholds": {name: m.threshold for name, m in as_dict(metrics).items()},
        })
    metric_names = list(tasks[0]["results"]) if tasks else []

    csv_path = REPORT_DIR / f"{report_name}_{stamp}.csv"
    fields = ["#", "difficulty", "task"]
    for name in metric_names:
        fields += [f"{slug(name)}_score", f"{slug(name)}_status", f"{slug(name)}_reason"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in tasks:
            row = {"#": t["#"], "difficulty": t["difficulty"], "task": t["task"]}
            for name in metric_names:
                r = t["results"][name]
                row[f"{slug(name)}_score"] = r["score"]
                row[f"{slug(name)}_status"] = r["status"]
                row[f"{slug(name)}_reason"] = r["reason"]
            writer.writerow(row)

    md_path = REPORT_DIR / f"{report_name}_{stamp}.md"
    title = report_name.replace("_", " ").title()
    lines = [f"# {title} report — {datetime.now():%d %b %Y, %H:%M}", ""]
    lines += ["| Metric | Average score | Passed | Threshold |", "|---|---|---|---|"]
    for name in metric_names:
        scores = [t["results"][name]["score"] for t in tasks if t["results"][name]["score"] != ""]
        passed = sum(t["results"][name]["status"] == "PASS" for t in tasks)
        avg = f"{sum(scores) / len(scores):.2f}" if scores else "n/a"
        lines.append(f"| {name} | {avg} | {passed}/{len(tasks)} | {tasks[0]['thresholds'][name]} |")

    lines += ["", "## Task Summary", "", "| # | Tag | Task | " + " | ".join(metric_names) + " |"]
    lines += ["|---|---|---|" + "|".join("---" for _ in metric_names) + "|"]
    for t in tasks:
        cells = [f"{t['results'][n]['score']} {t['results'][n]['status']}".strip() for n in metric_names]
        lines.append(f"| {t['#']} | {t['difficulty']} | {t['task']} | " + " | ".join(cells) + " |")

    lines += ["", "## Details (failures first)", ""]
    ordered = sorted(tasks, key=lambda t: all(r["status"] == "PASS" for r in t["results"].values()))
    for t in ordered:
        lines.append(f"### {t['#']}. {t['task']}")
        for name in metric_names:
            r = t["results"][name]
            lines.append(f"- **{name}**: {r['status']} ({r['score']}) — {r['reason']}")
            for label, val in r["extras"]:
                lines.append(f"  - *{label}*: {val}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {md_path}")
    return md_path


def write_records_report(
    records: list[dict[str, Any]],
    report_name: str,
    summary_notes: list[str] | None = None,
) -> Path:
    """Write `.md` and `.csv` reports for row dicts (`tag`, `task`, `metric`, `score`, `threshold`, `status`, `reason`)."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = REPORT_DIR / f"{report_name}_{stamp}.csv"
    fields = ["#", "tag", "task", "metric", "score", "threshold", "status", "reason"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, rec in enumerate(records, 1):
            writer.writerow({"#": idx, **{k: rec.get(k, "") for k in fields if k != "#"}})

    md_path = REPORT_DIR / f"{report_name}_{stamp}.md"
    title = report_name.replace("_", " ").title()
    lines = [f"# {title} report — {datetime.now():%d %b %Y, %H:%M}", ""]
    if summary_notes:
        lines.extend(summary_notes)
        lines.append("")

    metrics_seen = list(dict.fromkeys(str(r.get("metric", "Metric")) for r in records))
    lines += ["| Metric | Average score | Passed | Threshold |", "|---|---|---|---|"]
    for m_name in metrics_seen:
        sub = [r for r in records if str(r.get("metric", "Metric")) == m_name]
        numeric = [float(r["score"]) for r in sub if isinstance(r.get("score"), (int, float))]
        passed = sum(1 for r in sub if r.get("status") == "PASS")
        avg = f"{sum(numeric) / len(numeric):.2f}" if numeric else "n/a"
        thresh = sub[0].get("threshold", "") if sub else ""
        lines.append(f"| {m_name} | {avg} | {passed}/{len(sub)} | {thresh} |")

    lines += ["", "## Task Summary", "", "| # | Tag | Metric | Score | Status | Task |", "|---|---|---|---|---|---|"]
    for idx, r in enumerate(records, 1):
        score_txt = f"{r['score']:.2f}" if isinstance(r.get("score"), float) else str(r.get("score", ""))
        task_txt = str(r.get("task", "")).replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {idx} | {r.get('tag', '')} | {r.get('metric', '')} | {score_txt} | {r.get('status', '')} | {task_txt} |")

    lines += ["", "## Details (failures first)", ""]
    ordered = sorted(list(enumerate(records, 1)), key=lambda pair: pair[1].get("status") == "PASS")
    for idx, r in ordered:
        score_txt = f"{r['score']:.2f}" if isinstance(r.get("score"), float) else str(r.get("score", ""))
        lines.append(f"### {idx}. [{r.get('metric', '')}] {r.get('task', '')}")
        lines.append(f"- **Status**: {r.get('status', '')} ({score_txt})")
        if r.get("reason"):
            lines.append(f"- **Reason**: {r['reason']}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {md_path}")
    return md_path


def records_from_eval_result(eval_result, tag: str = "") -> list[dict[str, Any]]:
    """Extract normalized report records from DeepEval's `EvaluationResult`."""
    records: list[dict[str, Any]] = []
    for tr in getattr(eval_result, "test_results", None) or []:
        for md in tr.metrics_data or []:
            records.append(
                {
                    "tag": tag,
                    "task": tr.input or "",
                    "metric": md.name,
                    "score": "" if md.score is None else round(float(md.score), 2),
                    "threshold": md.threshold,
                    "status": "PASS" if md.success else ("ERROR" if md.error else "FAIL"),
                    "reason": md.error or md.reason or "",
                }
            )
    return records
