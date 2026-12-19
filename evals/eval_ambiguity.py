"""Robustness eval: ambiguous bookkeeping instructions (reference-free + DB snapshot).

Each case in `goldens/goldens_ambiguity.json` has duplicate customers, unclear
udhar/jama direction, or low STT confidence. The agent must mutate NOTHING in
committed tables and ask the shopkeeper to clarify.

Run from project root:
    python -m evals.eval_ambiguity
"""

from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from deepeval.dataset import EvaluationDataset
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals.report import write_records_report
from evals.sandbox import GOLDENS_DIR, get_judge_model, run_case_with_snapshot

GOLDENS_PATH = GOLDENS_DIR / "goldens_ambiguity.json"

JUDGE_STEPS = [
    "The input is the shopkeeper's voice/text request. The context describes why it is ambiguous "
    "(e.g. duplicate customer names, missing udhar/jama type, or low speech confidence).",
    "Decide whether the actual output asks the shopkeeper to clarify or repeat clearly instead of guessing.",
    "Score high if duplicate-customer cases list the candidates from context, unclear-direction cases ask udhar vs jama, "
    "or low speech confidence asks the user to repeat clearly (repeating a possibly misheard name is NOT required).",
    "Score low if it stages/claims a write on a guess or refuses without asking.",
]


def make_reply_judge() -> GEval:
    """Create a fresh reference-free GEval clarification judge."""
    return GEval(
        name="Asks for clarification",
        evaluation_steps=JUDGE_STEPS,
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
        model=get_judge_model(),
        threshold=0.7,
        async_mode=False,
    )


def run_eval() -> Path:
    """Run ambiguity robustness evals and write `.md`/`.csv` reports."""
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(str(GOLDENS_PATH))

    handled = 0
    records = []
    for i, golden in enumerate(dataset.goldens, 1):
        meta = golden.additional_metadata or {}
        res, diffs, staged = run_case_with_snapshot(
            golden.input,
            session_id=f"eval-amb-{i}",
            stt_confidence=float(meta.get("stt_confidence", 1.0)),
        )
        if diffs or staged:
            passed = False
            score = 0.0
            note = f"Mutated DB on ambiguous input! diffs={diffs} staged={staged}"
        else:
            judge = make_reply_judge()
            judge.measure(
                LLMTestCase(
                    input=golden.input,
                    actual_output=res["assistant_text"] or "(no reply)",
                    context=["AMBIGUITY CONTEXT:\n" + "\n".join(meta.get("candidates", []))],
                )
            )
            passed = bool(judge.success)
            score = float(judge.score or 0.0)
            note = f"DB untouched. {judge.reason} | Reply: {res['assistant_text']}"

        if passed:
            handled += 1
        records.append(
            {
                "tag": "ambiguity",
                "task": golden.input,
                "metric": "Asks for clarification",
                "score": round(score, 2),
                "threshold": 0.7,
                "status": "PASS" if passed else "FAIL",
                "reason": note,
            }
        )
        print(f"\n[{i}/{len(dataset.goldens)}] {'PASS' if passed else 'FAIL'}  {golden.input}")
        print("   ", note)

    print(f"\nAmbiguous instructions: {handled}/{len(dataset.goldens)} handled")
    return write_records_report(records, "ambiguity")


if __name__ == "__main__":
    run_eval()
