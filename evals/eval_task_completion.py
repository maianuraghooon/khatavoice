"""Task Completion eval for KhataVoice LangGraph agent.

Run from project root:
    python -m evals.eval_task_completion
"""

from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from deepeval.dataset import EvaluationDataset
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import TaskCompletionMetric

from evals.report import write_report
from evals.sandbox import GOLDENS_DIR, RESULTS_DIR, eval_async_config, get_judge_model, reset_sandbox, run_khata_agent
from evals.slim_trace import with_slim_trace

GOLDENS_PATH = GOLDENS_DIR / "goldens.json"
TRACES_DIR = RESULTS_DIR / "traces"

# Judge the slimmed LangGraph trace (writes <task>.judge.json for inspection).
SlimTaskCompletion = with_slim_trace(TaskCompletionMetric, save_dir=TRACES_DIR)


def run_eval() -> Path:
    """Run task-completion evals and write `.md`/`.csv` reports."""
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(str(GOLDENS_PATH))

    judge_model = get_judge_model()
    async_config = eval_async_config()

    rows = []
    for i, golden in enumerate(dataset.evals_iterator(async_config=async_config), 1):
        reset_sandbox()
        metric = SlimTaskCompletion(
            threshold=0.7,
            model=judge_model,
            include_reason=True,
            verbose_mode=False,
        )
        rows.append((golden, metric))
        run_khata_agent(
            golden.input,
            session_id=f"eval-tc-{i}",
            callbacks=[CallbackHandler(metrics=[metric])],
        )

    return write_report(rows, "task_completion")


if __name__ == "__main__":
    run_eval()
