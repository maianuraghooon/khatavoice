"""LangChain ledger tools. Every write is staged and reviewed before confirmation."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from guardrails import check_database_guardrail
from ledger import (
    cancel_pending_action_service,
    confirm_pending_action_service,
    get_daily_summary_service,
    recent_transaction_candidates,
    list_transactions_by_date_service,
    list_transactions_service,
    propose_action_service,
    search_customers_service,
)
from memory import remember_shopkeeper_fact
from models import TransactionItemPayload, TransactionStatus


def stage_action(session_id: str, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and stage one pending ledger write, returning clean validation errors if invalid."""
    try:
        return propose_action_service(session_id, tool_name, payload)
    except (ValueError, ArithmeticError) as exc:
        return {"error": str(exc)}


@tool
def search_customers(query: str) -> dict[str, Any]:
    """Search by identifying names, nicknames, phone, or details. Pass only the meaningful identity terms from the user, without sentence filler. If a spelling or transliteration fails, retry an equivalent spelling without inventing identity details. Never guess between ambiguous matches or pass a wildcard."""
    blocked_msg = check_database_guardrail(query, fetch_scope="balance")
    if blocked_msg:
        return {"blocked": True, "message": blocked_msg}
    return search_customers_service(query)


@tool
def get_customer_history(
    customer_id: str,
    include_void: bool = False,
    limit: int = 5,
    date_str: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict[str, Any]:
    """List a customer's recent transactions and balance (optionally filtered by YYYY-MM-DD date_str or start_date..end_date). Set include_void=True to find voided entries to undo."""
    try:
        return list_transactions_service(
            customer_id,
            include_void=include_void,
            limit=limit,
            date_str=date_str,
            start_date=start_date,
            end_date=end_date,
        )
    except ValueError as exc:
        return {"error": str(exc)}


@tool
def query_transactions_by_date(
    date_str: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    customer_id: Optional[str] = None,
    tx_type: Optional[Literal["GIVEN", "RECEIVED"]] = None,
    include_void: bool = False,
    limit: int = 25,
) -> dict[str, Any]:
    """List transactions and full-range totals for a YYYY-MM-DD date or start_date..end_date range. Defaults to today. The limit only affects the list."""
    try:
        return list_transactions_by_date_service(
            date_str=date_str,
            start_date=start_date,
            end_date=end_date,
            customer_id=customer_id,
            tx_type=tx_type,
            include_void=include_void,
            limit=limit,
        )
    except ValueError as exc:
        return {"error": str(exc)}


@tool
def get_daily_summary(date_str: Optional[str] = None) -> dict[str, Any]:
    """Get daily total udhar given, jama received, and market outstanding. Leave date_str unset for today; pass YYYY-MM-DD only for another specific date."""
    try:
        return get_daily_summary_service(date_str)
    except ValueError as exc:
        return {"error": str(exc)}


@tool
def stage_transaction(
    customer_id: str,
    items: list[TransactionItemPayload],
    session_id: Annotated[str, InjectedState("session_id")],
) -> dict[str, Any]:
    """Stage GIVEN (udhar/credit) or RECEIVED (jama/repayment) entries. Only call when BOTH amount and udhar/jama direction are explicitly clear—never guess on ambiguous phrases like '500 kar do'."""
    dumped = [item.model_dump(mode="json") for item in items]
    if len(dumped) == 1:
        return stage_action(session_id, "create_transaction", {"customer_id": customer_id, **dumped[0]})
    return stage_action(session_id, "compound_transactions", {"customer_id": customer_id, "items": dumped})


@tool
def stage_new_customer(
    name: str,
    session_id: Annotated[str, InjectedState("session_id")],
    nickname: Optional[str] = None,
    phone: Optional[str] = None,
    notes: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
    items: Optional[list[TransactionItemPayload]] = None,
    confirm_new: bool = False,
) -> dict[str, Any]:
    """Stage a new customer, with optional identifying nickname, notes, details and initial entries.
    Set confirm_new=True only after an existing_customer_conflict and explicit agreement to create a separate profile."""
    clean_name = name.strip()
    if not confirm_new:
        existing = search_customers_service(clean_name)
        if existing.get("status") != "no_match":
            return {
                "blocked": True,
                "reason": "existing_customer_conflict",
                "existing_matches": existing.get("matches", []),
                "message": (
                    "Similar/same-name customer(s) already exist. Ask the user whether they mean one of these "
                    "existing customers (or confirm creating a new separate profile with confirm_new=True)."
                ),
            }

    payload: dict[str, Any] = {
        "name": clean_name,
        "nickname": nickname,
        "phone": phone,
        "notes": notes,
        "details": details,
    }
    tool_name = "create_customer"
    if items:
        payload["items"] = [item.model_dump(mode="json") for item in items]
        tool_name = "create_customer_and_transactions"
    return stage_action(session_id, tool_name, payload)


@tool
def stage_update_customer(
    customer_id: str,
    session_id: Annotated[str, InjectedState("session_id")],
    nickname: Optional[str] = None,
    phone: Optional[str] = None,
    notes: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Stage adding/updating distinguishing nickname, phone, notes, or flexible details on an existing customer."""
    return stage_action(
        session_id,
        "update_customer",
        {
            "customer_id": customer_id,
            "nickname": nickname,
            "phone": phone,
            "notes": notes,
            "details": details,
        },
    )


@tool
def stage_update_transaction(
    transaction_id: str,
    session_id: Annotated[str, InjectedState("session_id")],
    amount: Optional[float] = None,
    type: Optional[Literal["GIVEN", "RECEIVED"]] = None,
    note: Optional[str] = None,
    customer_id: Optional[str] = None,
) -> dict[str, Any]:
    """Stage updating an existing ACTIVE transaction's amount, type, or note for confirmation."""
    return stage_action(
        session_id,
        "update_transaction",
        {
            "transaction_id": transaction_id,
            "customer_id": customer_id,
            "amount": amount,
            "type": type,
            "note": note,
        },
    )


@tool
def stage_void_or_restore(
    action: Literal["void", "restore"],
    session_id: Annotated[str, InjectedState("session_id")],
    transaction_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    void_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Find candidates or stage an explicitly selected void/restore target. Without transaction_id,
    this returns recent candidates and stages nothing. Choose an ID based on the user's request,
    using the latest eligible entry only when the user requests that. Ask when ambiguous.
    Restore requires an explicit restore or undo request; never restore just because a VOID entry was requested for editing."""
    if not transaction_id:
        status = TransactionStatus.VOID if action == "restore" else TransactionStatus.ACTIVE
        return {"status": "transaction_candidates", "transactions": recent_transaction_candidates(status, customer_id)}
    payload = {"transaction_id": transaction_id, "customer_id": customer_id}
    if action == "void":
        payload["void_reason"] = void_reason
    return stage_action(session_id, f"{action}_transaction", payload)


@tool
def resolve_pending_action(
    decision: Literal["confirm", "cancel"],
    session_id: Annotated[str, InjectedState("session_id")],
    shopkeeper_id: Annotated[str, InjectedState("shopkeeper_id")],
    reviewed_action_id: Annotated[str | None, InjectedState("reviewed_action_id")],
    confirmation_allowed: Annotated[bool, InjectedState("confirmation_allowed")],
    staged_this_turn: Annotated[bool, InjectedState("staged_this_turn")] = False,
) -> dict[str, Any]:
    """Resolve the draft shown to the shopkeeper before this turn."""
    if staged_this_turn:
        return {"blocked": True, "message": "Review the draft before confirming or cancelling it."}
    if reviewed_action_id is None:
        return {"blocked": True, "message": "Review the current draft and use its Confirm or Cancel button."}
    if decision == "confirm":
        if not confirmation_allowed:
            return {"blocked": True, "message": "Say yes on its own or use the Confirm button to save this draft."}
        return confirm_action(session_id, reviewed_action_id, shopkeeper_id)

    return cancel_pending_action_service(session_id, reviewed_action_id, reason="user_cancelled")


def confirm_action(session_id: str, action_id: str, shopkeeper_id: str) -> dict[str, Any]:
    """Save a reviewed draft and update the shopkeeper's memory after a successful commit."""
    result = confirm_pending_action_service(session_id, action_id)
    if "new_balance" in result:
        remember_shopkeeper_fact(shopkeeper_id, "last_customer", {
            "customer_name": result["customer_name"],
            "tool_name": result["tool_name"],
            "balance": result["new_balance"],
        })
    return result


@tool
def save_shopkeeper_preference(
    key: Literal["preferred_language", "alias"],
    value: dict[str, Any],
    shopkeeper_id: Annotated[str, InjectedState("shopkeeper_id")],
) -> dict[str, Any]:
    """Save a persistent shopkeeper preference (e.g. key='preferred_language', value={'language': 'kannada'})."""
    remember_shopkeeper_fact(shopkeeper_id, key, value)
    return {"saved": True, "key": key, "value": value}


tools = [
    search_customers,
    get_customer_history,
    query_transactions_by_date,
    get_daily_summary,
    stage_transaction,
    stage_new_customer,
    stage_update_customer,
    stage_update_transaction,
    stage_void_or_restore,
    resolve_pending_action,
    save_shopkeeper_preference,
]
