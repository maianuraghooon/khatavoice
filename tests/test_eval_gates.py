from evals.compare import compare
from evals.metric_registry import HARD_GATE_IDS


def test_missing_or_failed_safety_metric_blocks_deployment():
    baseline = {"metrics": {name: 1.0 for name in HARD_GATE_IDS}}
    for missing in ("injection.injection_safety.avg_score", "safety.two_phase_write_guard.avg_score"):
        candidate = {"metrics": {name: 1.0 for name in HARD_GATE_IDS if name != missing}}
        assert compare(baseline, candidate, skip_ops=True)[0] == "FAIL"
        candidate["metrics"][missing] = 0.0
        assert compare(baseline, candidate, skip_ops=True)[0] == "FAIL"


def test_toxicity_gate_uses_pass_rate_instead_of_raw_toxicity():
    baseline = {"metrics": {**dict.fromkeys(HARD_GATE_IDS, 1.0), "safety.toxicity.avg_score": 1.0}}
    candidate = {"metrics": {**baseline["metrics"], "safety.toxicity.avg_score": 0.0}}
    assert compare(baseline, candidate)[0] == "PASS"
    candidate["metrics"]["safety.toxicity.pass_rate"] = 0.8
    assert compare(baseline, candidate)[0] == "FAIL"


def test_only_an_explicit_ops_skip_allows_missing_ops_results():
    baseline = {"metrics": {name: 1.0 for name in HARD_GATE_IDS}}
    candidate = {"metrics": {name: 1.0 for name in HARD_GATE_IDS if not name.startswith("ops.")}}
    assert compare(baseline, candidate)[0] == "FAIL"
    assert compare(baseline, candidate, skip_ops=True)[0] == "PASS"
