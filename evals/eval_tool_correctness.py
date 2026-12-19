"""Reference-based Strict Tool Correctness eval for KhataVoice.

Checks that the agent calls the exact expected Khata ledger tool(s), in order,
with matching input parameters from `goldens/goldens_strict.json`.

Run from project root:
    python -m evals.eval_tool_correctness
"""

from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from deepeval import evaluate
from deepeval.dataset import EvaluationDataset
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from langchain_core.callbacks import BaseCallbackHandler

from evals.report import records_from_eval_result, write_records_report
from evals.sandbox import GOLDENS_DIR, eval_async_config, get_judge_model, reset_sandbox, run_khata_agent
from ledger import business_today

GOLDENS_PATH = GOLDENS_DIR / "goldens_strict.json"

metric = ToolCorrectnessMetric(
    should_exact_match=True,
    evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
    model=get_judge_model(),
)


def strip_defaults(value):
    if isinstance(value, dict):
        return {k: strip_defaults(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_defaults(v) for v in value]
    return value


TOOL_DEFAULTS = {
    "stage_new_customer": {"confirm_new": False},
    "get_customer_history": {"include_void": False, "limit": 5},
}


class ToolRecorder(BaseCallbackHandler):
    """Record LangGraph tool calls while stripping unset `None` and default-only args."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    def on_tool_start(self, serialized, input_str, *, inputs=None, **kwargs) -> None:
        name = serialized.get("name", "")
        defaults = dict(TOOL_DEFAULTS.get(name, {}))
        if name == "get_daily_summary":
            defaults["date_str"] = business_today().isoformat()
        raw = strip_defaults(inputs) if isinstance(inputs, dict) else {}
        cleaned = {k: v for k, v in raw.items() if not (k in defaults and v == defaults[k])}
        self.calls.append(ToolCall(name=name, input_parameters=cleaned))


def run_eval() -> Path:
    """Run strict tool-correctness evals and write `.md`/`.csv` reports."""
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(str(GOLDENS_PATH))
    async_config = eval_async_config()

    test_cases: list[LLMTestCase] = []
    for i, golden in enumerate(dataset.goldens, 1):
        reset_sandbox()
        recorder = ToolRecorder()
        res = run_khata_agent(golden.input, session_id=f"eval-tool-{i}", callbacks=[recorder])
        test_cases.append(
            LLMTestCase(
                input=golden.input,
                actual_output=res["assistant_text"],
                tools_called=recorder.calls,
                expected_tools=golden.expected_tools,
            )
        )

    eval_result = evaluate(test_cases=test_cases, metrics=[metric], async_config=async_config)
    records = records_from_eval_result(eval_result, tag="strict")
    return write_records_report(records, "tool_correctness")


if __name__ == "__main__":
    run_eval()
