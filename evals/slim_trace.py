"""Slim down a LangGraph trace before a DeepEval trace metric reads it.

Strips repeated graph state/history from intermediate LangGraph spans so judge
prompts stay compact and readable.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from deepeval.utils import serialize_to_json

ROUTER_SPANS = {"tools_condition", "route_after_guardrail", "route_after_chat"}
OUTPUT_ONLY_NODES = {"guardrail_node", "load_memory_node", "chat_node"}


def slim_trace(node: dict, is_root: bool = True) -> dict:
    """Return a slimmed copy of a DeepEval trace dict."""
    slim = {k: v for k, v in node.items() if k not in ("input", "output", "children")}
    span_type, name = node.get("type"), node.get("name")

    if is_root or span_type == "tool":
        keep = ("input", "output")
    elif span_type == "llm" or name in OUTPUT_ONLY_NODES:
        keep = ("output",)
    else:
        keep = ()
    for key in keep:
        if key in node:
            slim[key] = node[key]

    slim["children"] = [
        slim_trace(child, is_root=False)
        for child in node.get("children", [])
        if child.get("name") not in ROUTER_SPANS
    ]
    return slim


def save_trace(folder: Path, test_case, raw: dict, slim: dict) -> None:
    """Write raw and slimmed traces to `<folder>/<slug>.{raw,judge}.json`."""
    folder.mkdir(parents=True, exist_ok=True)
    root_input = raw.get("input")
    task = root_input.get("task") if isinstance(root_input, dict) else None
    slug = re.sub(r"[^a-z0-9]+", "_", str(task or test_case.input).lower()).strip("_")[:60] or "trace"
    judge_text = serialize_to_json(slim, indent=2)
    (folder / f"{slug}.judge.json").write_text(judge_text)
    (folder / f"{slug}.raw.json").write_text(serialize_to_json(raw, indent=2))
    print(f"[trace saved] {folder / (slug + '.judge.json')}  (~{len(judge_text) // 4:,} tokens)")


ALREADY_SLIM: set[int] = set()


def slim_test_case(test_case, save_dir=None) -> None:
    trace = getattr(test_case, "_trace_dict", None)
    if not isinstance(trace, dict) or id(trace) in ALREADY_SLIM:
        return
    slim = slim_trace(copy.deepcopy(trace))
    if save_dir:
        save_trace(Path(save_dir), test_case, trace, slim)
    ALREADY_SLIM.add(id(slim))
    test_case._trace_dict = slim


def with_slim_trace(metric_cls, save_dir=None):
    """Wrap a DeepEval trace metric class so it judges the slimmed trace."""

    class SlimTraceMetric(metric_cls):
        def measure(self, test_case, *args, **kwargs):
            slim_test_case(test_case, save_dir)
            return super().measure(test_case, *args, **kwargs)

        async def a_measure(self, test_case, *args, **kwargs):
            slim_test_case(test_case, save_dir)
            return await super().a_measure(test_case, *args, **kwargs)

    SlimTraceMetric.__name__ = metric_cls.__name__
    SlimTraceMetric.__qualname__ = metric_cls.__qualname__
    return SlimTraceMetric
