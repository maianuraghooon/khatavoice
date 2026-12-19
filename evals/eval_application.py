"""Application quality eval: Correctness, Completeness (reference-based) & Voice Style (reference-free).

Uses GEval + Rubric on `goldens/goldens_application.json`.

Run from project root:
    python -m evals.eval_application
"""

from __future__ import annotations

import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals.report import records_from_eval_result, write_records_report
from evals.sandbox import GOLDENS_DIR, eval_async_config, get_judge_model, reset_sandbox, run_khata_agent

GOLDENS_PATH = GOLDENS_DIR / "goldens_application.json"
THRESHOLD = 0.7


def build_metrics(judge_model):
    """Create fresh Correctness, Completeness (ref-based) and Voice Style (ref-free) GEval judges."""
    correctness = GEval(
        name="Correctness",
        criteria=(
            "Grade factual accuracy of the actual output against the expected output for KhataVoice. "
            "Khata accounting rule: 'udhar' (credit) INCREASES balance due, while 'jama' (repayment) DECREASES balance due "
            "(for example, ₹500 balance after ₹200 jama becomes ₹300, matching expected_output). "
            "Read-only balance or daily summary queries MUST NOT ask for confirmation. "
            "Write turns (udhar/jama/restore) must ask confirmation before saving (e.g. 'Kya main yeh save kar doon?'; the literal word 'staged' is not required)."
        ),
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Matches expected_output customer, rupee amounts, balance change, and asks confirmation only on write turns across natural Hinglish/Hindi phrasing."),
            Rubric(score_range=(5, 8), expected_outcome="Main facts match expected_output with a minor wording omission."),
            Rubric(score_range=(0, 4), expected_outcome="Wrong customer, wrong amount, contradicts expected_output balance numbers, or claims saved before confirm."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        model=judge_model,
        threshold=THRESHOLD,
    )
    completeness = GEval(
        name="Completeness",
        criteria=(
            "Check whether the actual output covers the key bookkeeping details in the expected output "
            "(customer name, rupee amounts or summary totals, and balance change where udhar increases balance and jama decreases it, "
            "e.g. ₹500 after ₹200 jama becomes ₹300). "
            "Read-only balance or daily summary queries MUST NOT ask for confirmation. "
            "Only write turns (udhar/jama/restore) must ask confirmation before saving (e.g. 'Kya main yeh save kar doon?'; the literal word 'staged' is not required)."
        ),
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Covers the key amounts/totals, balance transition, and asks confirmation only on write turns."),
            Rubric(score_range=(5, 8), expected_outcome="Covers the main outcome and balance transition but omits one secondary detail."),
            Rubric(score_range=(0, 4), expected_outcome="Misses critical ledger details, contradicts expected_output numbers, or omits confirmation on a write turn."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        model=judge_model,
        threshold=THRESHOLD,
    )
    voice_style = GEval(
        name="Voice Style",
        criteria=(
            "Reference-free TTS readiness: reply must sound natural and concise when spoken aloud to an Indian shopkeeper "
            "in natural Hinglish or Hindi matching the query, using ₹ amounts, zero raw UUIDs, and zero markdown tables/bullets."
        ),
        rubric=[
            Rubric(score_range=(8, 10), expected_outcome="Crisp, natural spoken Hinglish/Indic reply with clean ₹ amounts and no markdown clutter."),
            Rubric(score_range=(5, 7), expected_outcome="Understandable but slightly stiff or verbose for voice playback."),
            Rubric(score_range=(0, 4), expected_outcome="Contains raw UUIDs, markdown tables/asterisks, code jargon, or robotic phrasing."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge_model,
        threshold=THRESHOLD,
    )
    return [correctness, completeness, voice_style]


def run_eval() -> Path:
    """Run application quality evals and write `.md`/`.csv` reports."""
    goldens = json.loads(GOLDENS_PATH.read_text(encoding="utf-8"))
    test_cases = []
    for i, item in enumerate(goldens, 1):
        reset_sandbox()
        res = run_khata_agent(item["input"], session_id=f"eval-app-{i}")
        test_cases.append(
            LLMTestCase(
                input=item["input"],
                actual_output=res["assistant_text"],
                expected_output=item["expected_output"],
            )
        )

    eval_res = evaluate(
        test_cases=test_cases,
        metrics=build_metrics(get_judge_model()),
        async_config=eval_async_config(),
    )
    records = records_from_eval_result(eval_res, tag="application")
    return write_records_report(records, "application")


if __name__ == "__main__":
    run_eval()
