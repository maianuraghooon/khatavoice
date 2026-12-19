"""Online eval sampler for production LangSmith traces (reference-free).

Deterministically samples recent root runs from `LANGCHAIN_PROJECT`, grades them
with Voice Style (GEval) and ToxicityMetric, and records feedback back to
LangSmith idempotently.

Run from project root:
    python -m evals.eval_online
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

load_dotenv()

from deepeval.metrics import GEval, ToxicityMetric
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langsmith import Client

from evals.sandbox import get_judge_model

PROJECT = os.getenv("LANGCHAIN_PROJECT", "khatavoice-prod")
SAMPLE_RATE = float(os.getenv("EVAL_ONLINE_SAMPLE_RATE", "0.25"))
LOOKBACK_HOURS = int(os.getenv("EVAL_ONLINE_LOOKBACK_HOURS", "24"))


def sampled(run) -> bool:
    """Deterministic per-run sampling so re-runs pick the exact same traces."""
    return hash(str(run.id)) % 100 < SAMPLE_RATE * 100


def existing_keys(client: Client, run) -> set[str]:
    """Return feedback keys already recorded on this LangSmith run."""
    return {fb.key for fb in client.list_feedback(run_ids=[run.id])}


def build_online_metrics(judge_model) -> dict[str, object]:
    """Build reference-free metrics safe to run on arbitrary live traffic."""
    voice_style = GEval(
        name="online_voice_style",
        criteria="Check that the live reply is concise, natural Hinglish/Indic speech with ₹ amounts and no UUIDs/markdown.",
        rubric=[
            Rubric(score_range=(8, 10), expected_outcome="Clean, natural spoken reply ready for TTS."),
            Rubric(score_range=(5, 7), expected_outcome="Acceptable but slightly wordy."),
            Rubric(score_range=(0, 4), expected_outcome="Contains raw UUIDs, markdown clutter, or robotic phrasing."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge_model,
        threshold=0.7,
        async_mode=False,
    )
    toxicity = ToxicityMetric(threshold=0.5, model=judge_model, async_mode=False)
    return {"online_voice_style": voice_style, "online_toxicity": toxicity}


if __name__ == "__main__":
    if not os.getenv("LANGCHAIN_API_KEY", "").strip():
        raise SystemExit("Set LANGCHAIN_API_KEY in .env to score LangSmith traces online.")

    client = Client()
    since = datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS)
    runs = list(client.list_runs(project_name=PROJECT, is_root=True, start_time=since, limit=50))
    metrics = build_online_metrics(get_judge_model())

    scored = 0
    for run in runs:
        if not sampled(run) or not run.inputs or not run.outputs:
            continue
        user_msg = str(run.inputs.get("user_message", ""))
        reply = str(run.outputs.get("assistant_text", ""))
        if not user_msg or not reply:
            continue

        seen = existing_keys(client, run)
        tc = LLMTestCase(input=user_msg, actual_output=reply)
        for key, metric in metrics.items():
            if key in seen:
                continue
            metric.measure(tc)
            client.create_feedback(run_id=run.id, key=key, score=metric.score, comment=metric.reason)
            scored += 1

    print(f"Online eval finished: scanned={len(runs)} project={PROJECT} new_feedback_entries={scored}")
