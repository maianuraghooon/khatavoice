from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy import func, select

import ledger
import memory
import review
import tools
import workflow


@pytest.fixture
def customer_id(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "db_engine", None)
    monkeypatch.setattr(ledger, "active_db_url", None)
    engine = ledger.configure_database(f"sqlite:///{tmp_path / 'ledger.db'}")
    ledger.init_db()
    with ledger.get_db_session() as session, session.begin():
        customer = ledger.Customer(name="Anita")
        session.add(customer)
        session.flush()
    yield customer.id
    engine.dispose()


def stage(customer_id, amount=10):
    return ledger.propose_action_service("shop", "create_transaction", {
        "customer_id": customer_id, "type": "GIVEN", "amount": amount,
    })


def transaction_count():
    with ledger.get_db_session() as session:
        return session.scalar(select(func.count(ledger.Transaction.id)))


def test_stale_approval_never_commits_the_replacement(customer_id):
    old = stage(customer_id)
    updated = stage(customer_id, amount=20)
    assert ledger.confirm_pending_action_service("shop", old["action_id"])["status"] == "CANCELLED"
    assert transaction_count() == 0
    assert ledger.get_active_pending_action("shop")["action_id"] == updated["action_id"]


def test_simultaneous_confirmation_writes_once(customer_id):
    draft = stage(customer_id)
    ready = Barrier(2)

    def confirm():
        ready.wait(timeout=5)
        return ledger.confirm_pending_action_service("shop", draft["action_id"])

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: confirm(), range(2)))
    assert sum("new_balance" in result for result in results) == 1
    assert transaction_count() == 1


def test_drafts_and_totals_are_scoped_to_each_account(customer_id):
    primary = ledger.current_account.set("primary")
    try:
        draft = ledger.propose_action_service("shop", "create_customer_and_transactions", {
            "name": "Primary customer", "items": [{"type": "GIVEN", "amount": 20}],
        })
        other = ledger.current_account.set("other")
        try:
            assert ledger.confirm_pending_action_service("shop", draft["action_id"])["status"] == "NOT_FOUND"
        finally:
            ledger.current_account.reset(other)
        assert ledger.confirm_pending_action_service("shop", draft["action_id"])["status"] == "CONFIRMED"
        assert ledger.list_transactions_by_date_service()["total_given_udhar"] == 20
    finally:
        ledger.current_account.reset(primary)
    assert ledger.list_transactions_by_date_service()["total_count"] == 0


def resolve_call():
    return {"id": "confirm", "name": "resolve_pending_action", "args": {"decision": "confirm"}}


@pytest.fixture
def agent_turn(monkeypatch):
    store = InMemoryStore()
    monkeypatch.setattr(memory, "pg_store", store)
    graph = workflow.build_khata_graph(checkpointer=InMemorySaver(), store=store)
    monkeypatch.setattr(workflow, "khata_graph", graph)
    model = Mock()
    monkeypatch.setattr(workflow, "llm_with_tools", model)
    reviewer = Mock()
    monkeypatch.setattr(workflow, "llm", reviewer)
    wording = review.ReviewWording(
        credit="credit", repayment="repayment", note="Note", language="en-IN",
        pending_template="Entry for {customer}: {entries}. Balance {before} to {after}. Not saved yet. Save this change?",
        saved_template="Saved. {customer}'s balance is {balance}.",
    )

    def run(message, calls, draft=None, *, interpretation=None):
        model.invoke.side_effect = [AIMessage(content="", tool_calls=calls), AIMessage(content="Done.")]
        structured = reviewer.with_structured_output.return_value
        if isinstance(interpretation, Exception):
            structured.invoke.side_effect = interpretation
        else:
            structured.invoke.side_effect = None
            if interpretation is not None and "approved" in interpretation:
                structured.invoke.return_value = review.ApprovalIntent(wording=wording, **interpretation)
            elif interpretation is not None:
                structured.invoke.return_value = review.EntryIntent(
                    wording=wording, clarification="Please clarify the entry.", **interpretation,
                )
            else:
                structured.invoke.return_value = wording
        return workflow.run_agent_turn("shop", message, reviewed_action_id=draft and draft["action_id"])

    return run


def test_model_cannot_confirm_without_explicit_approval_or_a_reviewed_draft(customer_id, agent_turn):
    draft = stage(customer_id)
    agent_turn("yes but change it to 20", [resolve_call()], draft, interpretation={
        "approved": False,
    })
    agent_turn("yes", [resolve_call()])
    assert transaction_count() == 0


def test_same_batch_stage_blocks_confirm(customer_id, agent_turn):
    draft = stage(customer_id)
    stage_call = {
        "id": "stage", "name": "stage_transaction", "args": {
            "customer_id": customer_id, "items": [{"type": "GIVEN", "amount": 20}],
        },
    }
    result = agent_turn("Anita 20 credit", [resolve_call(), stage_call], draft, interpretation={
        "entry_requested": True, "customer_reference": "Anita",
        "items": [{"type": "GIVEN", "amount": 20}],
    })
    assert transaction_count() == 0
    assert result["pending_action"]["preview"]["amount"] == 20


def test_spoken_approval_commits_the_reviewed_draft(customer_id, agent_turn):
    draft = stage(customer_id)
    agent_turn("हाँ।", [resolve_call()], draft)
    assert transaction_count() == 1
    assert ledger.get_active_pending_action("shop") is None


def test_independent_reviewer_accepts_natural_approval(customer_id, agent_turn):
    draft = stage(customer_id)
    approval = {"approved": True, "approval_text": "haan bilkul"}
    agent_turn("haan bilkul", [resolve_call()], interpretation=approval)
    assert transaction_count() == 0
    agent_turn("haan bilkul", [resolve_call()], draft, interpretation=approval)
    assert transaction_count() == 1


def test_reviewer_must_quote_the_whole_approval(customer_id, agent_turn):
    draft = stage(customer_id)
    agent_turn("yes, but make it twenty", [resolve_call()], draft, interpretation={
        "approved": True, "approval_text": "yes",
    })
    assert transaction_count() == 0


def test_range_totals_include_all_matching_rows(customer_id):
    with ledger.get_db_session() as session, session.begin():
        for amount, direction, status in (
            ("8.25", "GIVEN", "ACTIVE"),
            ("3.10", "GIVEN", "ACTIVE"),
            ("1.35", "RECEIVED", "ACTIVE"),
            ("99.00", "GIVEN", "VOID"),
        ):
            session.add(ledger.Transaction(
                customer_id=customer_id, amount=amount, type=direction, status=status,
            ))
    date = ledger.business_today().isoformat()
    first_page = ledger.list_transactions_by_date_service(
        date_str=date, customer_id=customer_id, include_void=True, limit=2,
    )
    second_page = ledger.list_transactions_by_date_service(
        date_str=date, customer_id=customer_id, include_void=True, limit=2, offset=2,
    )
    assert first_page["count"] == 2
    assert first_page["total_count"] == second_page["total_count"] == 4
    assert first_page["total_given_udhar"] == second_page["total_given_udhar"] == 11.35
    assert first_page["total_received_jama"] == second_page["total_received_jama"] == 1.35
    assert {tx["id"] for tx in first_page["transactions"]}.isdisjoint(
        tx["id"] for tx in second_page["transactions"]
    )


def test_edit_uses_the_selected_transaction_and_accepts_note_only_changes(customer_id):
    first = stage(customer_id, amount=10)
    earlier = ledger.confirm_pending_action_service("shop", first["action_id"])["transaction_id"]
    newest = stage(customer_id, amount=20)
    later = ledger.confirm_pending_action_service("shop", newest["action_id"])["transaction_id"]
    draft = ledger.propose_action_service("shop", "void_transaction", {"transaction_id": later})
    ledger.confirm_pending_action_service("shop", draft["action_id"])

    change = tools.stage_update_transaction.func(
        transaction_id=earlier, session_id="shop", amount=10, note="Corrected note",
        customer_id=customer_id,
    )
    assert change["preview"]["transaction_id"] == earlier
    assert "Corrected note" in change["preview"]["summary"]
    ledger.confirm_pending_action_service("shop", change["action_id"])
    with ledger.get_db_session() as session:
        assert session.get(ledger.Transaction, earlier).note == "Corrected note"
    with pytest.raises(ValueError, match="Only ACTIVE"):
        ledger.propose_action_service("shop", "update_transaction", {"transaction_id": later, "amount": 15})


def test_compound_entry_customer_update_and_restore(customer_id):
    draft = ledger.propose_action_service("shop", "compound_transactions", {
        "customer_id": customer_id, "items": [{"type": "GIVEN", "amount": 80}, {"type": "RECEIVED", "amount": 30}],
    })
    assert draft["preview"]["new_balance"] == 50
    saved = ledger.confirm_pending_action_service("shop", draft["action_id"])
    assert saved["new_balance"] == 50 and len(saved["transaction_ids"]) == 2

    update = ledger.propose_action_service("shop", "update_customer", {"customer_id": customer_id, "notes": "Near temple"})
    assert update["preview"]["notes"] == "Near temple" and update["preview"]["new_balance"] == 50
    assert ledger.confirm_pending_action_service("shop", update["action_id"])["new_balance"] == 50

    target = saved["transaction_ids"][0]
    void = ledger.propose_action_service("shop", "void_transaction", {"transaction_id": target})
    assert void["preview"]["new_balance"] == -30
    assert ledger.confirm_pending_action_service("shop", void["action_id"])["new_balance"] == -30
    restore = ledger.propose_action_service("shop", "restore_transaction", {"transaction_id": target})
    assert restore["preview"]["new_balance"] == 50
    assert ledger.confirm_pending_action_service("shop", restore["action_id"])["new_balance"] == 50
    assert transaction_count() == 2


def test_new_customer_nickname_requires_semantic_evidence(customer_id, agent_turn):
    call = {"id": "new", "name": "stage_new_customer", "args": {"name": "Kiran", "nickname": "save"}}
    result = agent_turn("Create Kiran's account", [call], interpretation={"entry_requested": False})
    assert result["pending_action"] is None and "customer" in result["unresolved_fields"]

    call["args"]["nickname"] = "Shop 24"
    result = agent_turn("Create Kiran's account with nickname Shop 24", [call], interpretation={
        "entry_requested": False, "customer_reference": "Kiran", "nickname": "Shop 24",
    })
    assert result["pending_action"]["preview"]["nickname"] == "Shop 24"
    saved = ledger.confirm_pending_action_service("shop", result["pending_action"]["action_id"])
    assert saved["nickname"] == "Shop 24"


def test_unspoken_replacement_blocked(customer_id, agent_turn):
    draft = stage(customer_id)
    call = {"id":"stage","name":"stage_transaction","args":{
        "customer_id":customer_id,"items":[{"type":"GIVEN","amount":20}]}}
    result = agent_turn("yes", [resolve_call(), call], draft, interpretation={"entry_requested": False})
    assert transaction_count()==0
    assert result["pending_action"]["action_id"]==draft["action_id"]
    assert "amount" in result["unresolved_fields"]


def test_ask_then_stage_with_factual_speech(customer_id,agent_turn):
    call={"id":"stage","name":"stage_transaction","args":{
        "customer_id":customer_id,"items":[{"type":"GIVEN","amount":500}]}}
    result=agent_turn("Anita ke 500 kar do", [call], interpretation={
        "entry_requested": True, "customer_reference": "Anita", "items": [{"amount": 500}],
    })
    assert result["pending_action"] is None and "direction" in result["unresolved_fields"]
    result=agent_turn("udhar", [call], interpretation={
        "entry_requested": True, "customer_reference": "Anita",
        "items": [{"type": "GIVEN", "amount": 500}],
    })
    assert result["pending_action"]["preview"]["amount"]==500
    assert "Anita" in result["speech_text"] and "₹500" in result["speech_text"]
    assert "Done." not in result["speech_text"]
    assert result["read_back"]
    assert transaction_count()==0


def test_review_provider_failure_does_not_replace_a_pending_draft(customer_id, agent_turn):
    draft = stage(customer_id)
    call = {"id": "stage", "name": "stage_transaction", "args": {
        "customer_id": customer_id, "items": [{"type": "GIVEN", "amount": 20}],
    }}
    result = agent_turn("Change it to twenty", [call], draft, interpretation=TimeoutError())
    assert result["pending_action"]["action_id"] == draft["action_id"]
    assert not result["read_back"] and transaction_count() == 0


def test_confirmation_succeeds_with_factual_fallback_when_localization_fails(customer_id, agent_turn):
    draft = stage(customer_id)
    result = agent_turn("yes", [resolve_call()], draft, interpretation=TimeoutError())
    assert result["pending_action"] is None
    assert "₹10" in result["speech_text"] and transaction_count() == 1


def test_unknown_confidence_and_rate_limit(monkeypatch):
    from voice import recognition_confidence
    from guardrails import TurnLimit
    assert recognition_confidence(None) is None
    assert recognition_confidence(1.) is None
    assert recognition_confidence(.5)==.5
    monkeypatch.setenv("KHATA_TURNS_PER_MINUTE","1")
    limit=TurnLimit()
    assert limit.allow("test") and not limit.allow("test") and limit.allow("other")


def test_void_candidates_do_not_stage_an_implicit_target(customer_id):
    draft = stage(customer_id)
    target = ledger.confirm_pending_action_service("shop", draft["action_id"])["transaction_id"]
    candidates = tools.stage_void_or_restore.func("void", "shop", customer_id=customer_id)
    assert candidates["status"] == "transaction_candidates"
    assert candidates["transactions"][0]["id"] == target
    assert ledger.get_active_pending_action("shop") is None
    draft = tools.stage_void_or_restore.func("void", "shop", transaction_id=target, customer_id=customer_id)
    assert draft["preview"]["transaction_id"] == target


def test_review_requires_explicit_restore_intent(customer_id, agent_turn):
    draft = stage(customer_id)
    target = ledger.confirm_pending_action_service("shop", draft["action_id"])["transaction_id"]
    draft = ledger.propose_action_service("shop", "void_transaction", {"transaction_id": target})
    ledger.confirm_pending_action_service("shop", draft["action_id"])
    call = {"id": "restore", "name": "stage_void_or_restore", "args": {
        "action": "restore", "transaction_id": target, "customer_id": customer_id,
    }}
    result = agent_turn("Change Anita's voided entry to 20", [call], interpretation={
        "entry_requested": False, "customer_reference": "Anita", "transaction_action": "none",
    })
    assert result["pending_action"] is None and "transaction" in result["unresolved_fields"]
    result = agent_turn("Restore Anita's voided entry", [call], interpretation={
        "entry_requested": False, "customer_reference": "Anita", "transaction_action": "restore",
    })
    assert result["pending_action"]["preview"]["transaction_id"] == target


def test_native_names_and_identifying_tags(customer_id):
    with ledger.get_db_session() as session, session.begin():
        session.add_all([ledger.Customer(name="ರಾಜೇಶ್", nickname="Shop 24"),
                         ledger.Customer(name="राजेश शर्मा")])
    assert ledger.search_customers_service("Rajesh")["status"] == "multiple_matches"
    match = ledger.search_customers_service("Rajesh Shop 24")
    assert match["status"] == "single_match" and match["matches"][0]["name"] == "ರಾಜೇಶ್"
