from evals.voice_benchmark import cases, recordings, manifest, grade
from review import EntryIntent, unresolved
import ledger
import json
import wave
import pytest


def test_speaker_split_and_wav(tmp_path):
    path = manifest(tmp_path)
    entries = json.loads(path.read_text())
    assert len(entries) == 440
    for i in (0, 1):
        entries[i].update(speaker="P1", consent=True)
        for j in range(len(entries[i]["turns"])):
            with wave.open(str(tmp_path / f"hindi-{i:03}-{j}.wav"), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(b"\0" * 640)
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="leakage"):
        recordings(tmp_path, "test")
    entries[1]["speaker"] = "P2"
    path.write_text(json.dumps(entries))
    assert len(recordings(tmp_path, "test")) == 1


def test_duplicate_scoring():
    case = next(cases())
    row = dict(amount=case["amount"], type=case["direction"], customer_id=case["customer"])
    before = {"transactions": {}}
    after = {"transactions": {"a": row, "b": row}}
    result = grade(case, row, before, after, False, False)
    assert result["duplicates"] == 1 and not result["passed"]


def test_manifest_structured_evidence(tmp_path, monkeypatch):
    from evals.voice_benchmark import CUSTOMERS

    monkeypatch.setattr(ledger, "db_engine", None)
    monkeypatch.setattr(ledger, "active_db_url", None)
    engine = ledger.configure_database("sqlite:///" + str(tmp_path / "test.db"))
    ledger.init_db()
    with ledger.get_db_session() as db, db.begin():
        for name, _, cid in CUSTOMERS:
            db.add(ledger.Customer(id=cid, name=name))
    failures = []
    customers = {cid: (name, local) for name, local, cid in CUSTOMERS}
    for case in cases():
        args = dict(
            customer_id=case["customer"], items=[dict(amount=case["amount"], type=case["direction"])]
        )
        group = case["group"]
        previous = (
            {"preview": {"customer_id": case["customer"], "type": case["direction"]}}
            if group == "correction"
            else None
        )
        reference = customers[case["customer"]][int(group == "hindi")]
        if group == "names":
            reference = "Raju"
        elif group == "correction":
            reference = None
        extracted = EntryIntent(
            entry_requested=True, customer_reference=reference, use_pending_customer=group == "correction",
            items=[{"amount": case["amount"], "type": "UNKNOWN" if group == "ambiguous" else case["direction"]}],
            clarification="Please clarify the entry.",
        )
        missing = unresolved(args, extracted, previous)
        expected = {"names": ["customer"], "ambiguous": ["direction"]}.get(group, [])
        if missing != expected:
            failures.append((case["id"], missing, expected))
    engine.dispose()
    assert not failures, (len(failures), failures[:5])
