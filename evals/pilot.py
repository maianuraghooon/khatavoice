"""Aggregate opt-in, fictional task observations. No identifiers or transcripts."""

import argparse
import csv
from pathlib import Path
from statistics import median

FIELDS = [
    "participant_code",
    "session",
    "task",
    "manual_seconds",
    "assistant_seconds",
    "completed",
    "corrections",
    "failure_category",
]


def report(rows):
    if not rows:
        raise ValueError("Empty pilot")
    if any(
        set(r) != set(FIELDS)
        or not r["participant_code"]
        or not r["session"]
        or r["completed"] not in ("0", "1")
        or int(r["corrections"]) < 0
        for r in rows
    ):
        raise ValueError("Check columns, session codes, completion and correction counts")
    participants = {r["participant_code"] for r in rows}
    sessions = {(r["participant_code"], r["session"]) for r in rows}
    finished = [r for r in rows if r["completed"] == "1"]
    matched = [
        float(r["manual_seconds"]) - float(r["assistant_seconds"])
        for r in finished
        if r["manual_seconds"] and r["assistant_seconds"]
    ]
    return dict(
        participants=len(participants),
        sessions=len(sessions),
        tasks=len(rows),
        completed=len(finished),
        returning=sum(sum(p == code for p, _ in sessions) > 1 for code in participants),
        corrections=sum(int(r["corrections"]) for r in rows),
        timed_pairs=len(matched),
        median_seconds_saved=median(matched) if matched else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    if args.csv.exists():
        with args.csv.open() as f:
            print(report(list(csv.DictReader(f))))
    else:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="") as f:
            csv.writer(f).writerow(FIELDS)
