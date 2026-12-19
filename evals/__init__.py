"""DeepEval evaluation suite for KhataVoice.

Run any eval module from the project root, for example:
    python -m evals.eval_task_completion
    python -m evals.eval_tool_correctness
"""

from pathlib import Path

BASELINES_DIR = Path(__file__).resolve().parent.parent / "baselines"
BASELINE_PATH = BASELINES_DIR / "baseline.json"
CANDIDATE_PATH = BASELINES_DIR / "candidate.json"
