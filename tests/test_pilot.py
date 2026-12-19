from evals.pilot import report


def test_pilot():
    entry = dict(
        participant_code="S1",
        session="1",
        task="credit",
        manual_seconds="11",
        assistant_seconds="9",
        completed="1",
        corrections="1",
        failure_category="",
    )
    result = report([entry, dict(entry, session="2", completed="0")])
    assert result["participants"] == result["returning"] == 1
    assert result["completed"] == 1 and result["median_seconds_saved"] == 2
