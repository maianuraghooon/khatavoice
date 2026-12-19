"""Database connection, account isolation, queries and deterministic bookkeeping."""

from __future__ import annotations

import hashlib
import os
import unicodedata
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from indic_transliteration import detect, sanscript
from sqlalchemy import case, create_engine, event, func, inspect, select, text, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, with_loader_criteria

from models import (
    AccountOwned, Base, Customer, LoginSession, PendingAction, PendingActionStatus,
    Transaction, TransactionStatus, TransactionType, utc_now, validate_mutation_payload,
)

load_dotenv()

DEFAULT_DB_URL = "sqlite:///./data/khatavoice.db"
DEFAULT_TTL_SECONDS = int(os.getenv("PENDING_ACTION_TTL_SECONDS", "300"))

db_engine: Optional[Engine] = None
active_db_url: Optional[str] = None

# Active signed-in shopkeeper account ID for the current HTTP/Voice request
current_account: ContextVar[Optional[str]] = ContextVar("current_account", default=None)


BUSINESS_TZ = timezone(timedelta(hours=5, minutes=30))


def business_today() -> date:
    """Return today's calendar date in IST (+05:30)."""
    return datetime.now(BUSINESS_TZ).date()


def thread_key(session_id: str) -> str:
    """Namespace LangGraph thread_id per signed-in shopkeeper account."""
    owner = current_account.get()
    if owner is None:
        return session_id
    return f"{owner}/{hashlib.sha256(session_id.encode()).hexdigest()}"


# 1. Account isolation

@event.listens_for(Session, "do_orm_execute")
def scope_ledger_query(execution):
    """Automatically filter every query by the signed-in account owner_id."""
    if execution.is_select or execution.is_update or execution.is_delete:
        owner = current_account.get()
        if owner is None:
            criteria = with_loader_criteria(AccountOwned, lambda row: row.owner_id.is_(None), include_aliases=True)
        else:
            criteria = with_loader_criteria(AccountOwned, lambda row: row.owner_id == owner, include_aliases=True)
        execution.statement = execution.statement.options(criteria)


@event.listens_for(Session, "before_flush")
def assign_ledger_owner(session, *_):
    """Automatically stamp owner_id on new AccountOwned rows."""
    for row in session.new:
        if isinstance(row, AccountOwned):
            row.owner_id = current_account.get()


# 2. Database connection and migrations

def get_database_url() -> str:
    raw = os.getenv("DATABASE_URL", DEFAULT_DB_URL).strip()
    if raw.startswith("postgres://"):
        raw = raw.replace("postgres://", "postgresql+psycopg://", 1)
    elif raw.startswith("postgresql://") and "+psycopg" not in raw:
        raw = raw.replace("postgresql://", "postgresql+psycopg://", 1)
    return raw


def configure_database(db_url: Optional[str] = None) -> Engine:
    """Create (or reuse) the SQLAlchemy Engine for PostgreSQL or a local SQLite DB."""
    global db_engine, active_db_url
    target_url = db_url or get_database_url()

    if db_engine is not None and active_db_url == target_url:
        return db_engine
    if db_engine is not None:
        db_engine.dispose()

    if target_url.startswith("sqlite:///"):
        db_path = target_url.replace("sqlite:///", "", 1)
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        db_engine = create_engine(target_url, connect_args={"check_same_thread": False})

        @event.listens_for(db_engine, "connect")
        def enable_sqlite_fk(dbapi_connection, _record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()
    else:
        db_engine = create_engine(target_url, pool_pre_ping=True, pool_size=5, max_overflow=5)

    active_db_url = target_url
    return db_engine


def get_engine() -> Engine:
    """Return the active SQLAlchemy Engine, configuring it lazily on first use."""
    return configure_database() if db_engine is None else db_engine


def get_db_session() -> Session:
    """Open a new SQLAlchemy Session bound to the active Engine."""
    return Session(get_engine(), autoflush=False, expire_on_commit=False)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def session_owner(digest: str) -> Optional[str]:
    """Return the account owning an active login session."""
    with get_db_session() as db:
        return db.scalar(select(LoginSession.account_id).where(
            LoginSession.digest == digest,
            LoginSession.expires_at > utc_now(),
        ))


def init_db() -> None:
    """Create tables and ensure owner_id columns exist on startup."""
    engine = get_engine()
    with engine.begin() as connection:
        inspector = inspect(connection)
        for model in (Customer, Transaction, PendingAction):
            table = model.__tablename__
            if inspector.has_table(table) and "owner_id" not in {c["name"] for c in inspector.get_columns(table)}:
                connection.execute(text(f"ALTER TABLE {table} ADD COLUMN owner_id VARCHAR(36)"))
                connection.execute(text(f"CREATE INDEX ix_{table}_owner_id ON {table} (owner_id)"))
        if inspector.has_table("customers") and "details" not in {c["name"] for c in inspector.get_columns("customers")}:
            col_type = "JSONB" if connection.dialect.name == "postgresql" else "JSON"
            connection.execute(text(f"ALTER TABLE customers ADD COLUMN details {col_type}"))
        Base.metadata.create_all(bind=connection)


def clear_all_data() -> dict[str, int]:
    """Delete current account's customers, transactions, and pending actions."""
    init_db()
    with get_db_session() as session, session.begin():
        deleted_pending = int(session.query(PendingAction).delete() or 0)
        deleted_txns = int(session.query(Transaction).delete() or 0)
        deleted_customers = int(session.query(Customer).delete() or 0)
        return {
            "deleted_pending_actions": deleted_pending,
            "deleted_transactions": deleted_txns,
            "deleted_customers": deleted_customers,
        }


def recompute_customer_balance(session: Session, customer_id: str) -> Decimal:
    """Atomically recompute customer balance strictly from ACTIVE transactions."""
    stmt = select(Customer).where(Customer.id == customer_id)
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update()

    customer = session.execute(stmt).scalar_one_or_none()
    if customer is None:
        raise ValueError(f"Customer not found: {customer_id}")

    signed_amount = case(
        (Transaction.type == TransactionType.GIVEN, Transaction.amount),
        (Transaction.type == TransactionType.RECEIVED, -Transaction.amount),
        else_=Decimal("0.00"),
    )
    raw_total = session.execute(
        select(func.coalesce(func.sum(signed_amount), Decimal("0.00"))).where(
            Transaction.customer_id == customer_id,
            Transaction.status == TransactionStatus.ACTIVE,
        )
    ).scalar_one()

    new_balance = Decimal(raw_total).quantize(Decimal("0.01"))
    customer.current_balance = new_balance
    customer.updated_at = utc_now()
    session.flush()
    return new_balance


# 3. Ledger services

def format_rupees(amount: Any) -> str:
    value = Decimal(str(amount))
    return f"₹{value:.0f}" if value == value.to_integral() else f"₹{value:.2f}"


def action_summary(tool_name: str, preview: dict[str, Any]) -> str:
    name = preview["customer_name"]
    tag = preview.get("nickname") or preview.get("notes")
    if tag:
        name += f" ({tag})"

    labels = {
        "create_customer": "New customer",
        "create_customer_and_transactions": "New customer + entry",
        "update_customer": "Customer update",
        "create_transaction": "Entry",
        "compound_transactions": "Entries",
        "update_transaction": "Update entry",
        "void_transaction": "Void entry",
        "restore_transaction": "Restore entry",
    }
    parts = [f"{labels[tool_name]}: {name}"]

    for item in preview.get("items", [preview]):
        if "amount" in item:
            direction = "credit" if item["type"] == "GIVEN" else "repayment"
            amount = format_rupees(item["amount"])
            if "old_amount" in item:
                amount = f"{format_rupees(item['old_amount'])} -> {amount}"
            detail = f"{amount} {direction}"
            if "old_note" in item:
                detail += f" (note: {item['old_note'] or 'none'} → {item['note'] or 'none'})"
            elif item.get("note"):
                detail += f" ({item['note']})"
            parts.append(detail)
    return ", ".join(parts)


def pending_message(status: str) -> str:
    messages = {
        "NOT_FOUND": "No pending entry found.",
        "CONFIRMED": "This entry has already been saved.",
        "EXPIRED": "Confirmation expired. Please repeat the entry.",
        "CANCELLED": "Entry cancelled.",
    }
    return messages[status]


def format_confirmed_reply(result: dict[str, Any]) -> str:
    if result.get("status") != "CONFIRMED" or "new_balance" not in result:
        return result.get("message", "Could not complete confirmation.")
    return f"Saved. {result['customer_name']}'s balance is {format_rupees(result['new_balance'])}."


def ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def clean_search_tokens(value: str) -> list[str]:
    """Normalize a model-extracted name or reference across writing systems."""
    text = unicodedata.normalize("NFKC", value or "")
    tokens = "".join(char if unicodedata.category(char)[0] in "LMN" else " " for char in text).split()
    normalized = []
    for token in tokens:
        scheme = detect.detect(token) if not token.isascii() else None
        if scheme in sanscript.SCHEMES and not sanscript.SCHEMES[scheme].is_roman:
            token = sanscript.transliterate(token, scheme, sanscript.ITRANS)
        normalized.append(token.casefold())
    return normalized


# One conservative similarity criterion for spelling variations, irrespective of language.
NAME_SIMILARITY = 0.80


def score_customer_match(query_tokens: list[str], customer: Any) -> tuple[float, float]:
    fields = [
        customer.name, customer.nickname, customer.notes, customer.phone,
        *(str(value) for value in (customer.details or {}).values()),
        *(customer.details or {}),
    ]
    words = {word for field in fields if field for word in clean_search_tokens(field)}
    phone = customer.phone or ""
    scores = []
    for token in query_tokens:
        if token in words or (token.isdecimal() and token in phone):
            scores.append(1.0)
        elif len(token) >= 4 and not token.isdecimal():
            score = max(
                (NAME_SIMILARITY if word.startswith(token) else SequenceMatcher(None, token, word).ratio()
                 for word in words), default=0.0,
            )
            scores.append(score)
        else:
            scores.append(0.0)
    coverage = sum(score >= NAME_SIMILARITY for score in scores) / len(scores)
    return round(sum(scores) / len(scores), 4), coverage


def format_customer_dict(cust: Any, score: float = 1.0, token_cov: float = 1.0) -> dict[str, Any]:
    return {
        "id": cust.id,
        "name": cust.name,
        "nickname": cust.nickname,
        "phone": cust.phone,
        "notes": cust.notes,
        "details": cust.details,
        "current_balance": float(Decimal(cust.current_balance).quantize(Decimal("0.01"))),
        "match_score": score,
        "matched_all_terms": token_cov == 1.0,
    }


def expire_stale_pending_actions(session: Session, session_id: str) -> None:
    session.execute(
        update(PendingAction)
        .where(
            PendingAction.session_id == session_id,
            PendingAction.status == PendingActionStatus.PENDING,
            PendingAction.expires_at <= utc_now(),
        )
        .values(status=PendingActionStatus.EXPIRED)
        .execution_options(synchronize_session=False)
    )


def search_customers_service(query: str, limit: int = 5) -> dict[str, Any]:
    query_tokens = clean_search_tokens(query)
    if not query_tokens:
        return {"status": "no_match", "count": 0, "matches": [], "query": query}

    with get_db_session() as session:
        customers = session.execute(
            select(
                Customer.id,
                Customer.name,
                Customer.nickname,
                Customer.phone,
                Customer.notes,
                Customer.details,
                Customer.current_balance,
            )
        ).all()

    scored = []
    for customer in customers:
        if query.strip() == customer.id:
            return {"status": "single_match", "count": 1, "matches": [format_customer_dict(customer)], "query": query}
        score, coverage = score_customer_match(query_tokens, customer)
        if coverage:
            scored.append((score, coverage, customer))

    scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
    complete = [item for item in scored if item[1] == 1.0]
    candidates = complete or scored
    matches = [format_customer_dict(customer, score, coverage) for score, coverage, customer in candidates[:limit]]
    if not matches:
        status = "no_match"
    elif len(complete) == 1:
        status = "single_match"
    elif len(candidates) == 1:
        status = "ambiguous_match"
    else:
        status = "multiple_matches"
    return {"status": status, "count": len(candidates), "matches": matches, "query": query}


def recent_transaction_candidates(status: TransactionStatus, customer_id: Optional[str] = None):
    """Return a bounded list of possible targets for the agent to resolve."""
    query = (select(Transaction, Customer.name).join(Customer, Customer.id == Transaction.customer_id)
             .where(Transaction.status == status))
    if customer_id:
        query = query.where(Transaction.customer_id == customer_id)
    order = Transaction.updated_at if status == TransactionStatus.VOID else Transaction.created_at
    with get_db_session() as session:
        rows = session.execute(query.order_by(order.desc(), Transaction.id).limit(5)).all()
    return [serialize_transaction(txn, name) for txn, name in rows]


def parse_iso_date(value: str) -> date:
    """Parse a YYYY-MM-DD date string strictly."""
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid date '{value}'. Use YYYY-MM-DD format.") from exc


def resolve_date_range(
    date_str: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> tuple[Optional[datetime], Optional[datetime], Optional[str], Optional[str]]:
    """Convert YYYY-MM-DD date or range strings into IST-aligned [start_dt, end_dt) UTC bounds."""
    if date_str:
        start_d = end_d = parse_iso_date(date_str)
    elif start_date or end_date:
        start_d = parse_iso_date(start_date) if start_date else parse_iso_date(end_date)  # type: ignore[arg-type]
        end_d = parse_iso_date(end_date) if end_date else business_today()
    else:
        return None, None, None, None

    if start_d > end_d:
        raise ValueError("start_date cannot be after end_date.")

    start_dt = datetime(start_d.year, start_d.month, start_d.day, tzinfo=BUSINESS_TZ).astimezone(timezone.utc)
    end_next = end_d + timedelta(days=1)
    end_dt = datetime(end_next.year, end_next.month, end_next.day, tzinfo=BUSINESS_TZ).astimezone(timezone.utc)
    return start_dt, end_dt, start_d.isoformat(), end_d.isoformat()


def serialize_transaction(row: Transaction, customer_name: Optional[str] = None) -> dict[str, Any]:
    """Serialize one Transaction row with IST calendar date and rounded rupee amount."""
    created_ist = ensure_utc(row.created_at).astimezone(BUSINESS_TZ)
    payload: dict[str, Any] = {
        "id": row.id,
        "customer_id": row.customer_id,
        "type": row.type.value,
        "amount": float(Decimal(row.amount).quantize(Decimal("0.01"))),
        "note": row.note,
        "status": row.status.value,
        "void_reason": row.void_reason,
        "date": created_ist.date().isoformat(),
        "created_at": created_ist.isoformat(),
    }
    if customer_name is not None:
        payload["customer_name"] = customer_name
    return payload


def list_transactions_service(
    customer_id: str,
    include_void: bool = False,
    limit: int = 20,
    date_str: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict[str, Any]:
    start_dt, end_dt, start_iso, end_iso = resolve_date_range(date_str, start_date, end_date)
    with get_db_session() as session:
        cust = session.execute(select(Customer).where(Customer.id == customer_id)).scalar_one_or_none()
        if cust is None:
            return {"found": False, "error": "Customer not found", "transactions": []}

        stmt = select(Transaction).where(Transaction.customer_id == customer_id)
        if not include_void:
            stmt = stmt.where(Transaction.status == TransactionStatus.ACTIVE)
        if start_dt is not None and end_dt is not None:
            stmt = stmt.where(Transaction.created_at >= start_dt, Transaction.created_at < end_dt)
        rows = session.execute(stmt.order_by(Transaction.created_at.desc()).limit(limit)).scalars().all()

        return {
            "found": True,
            "customer_id": cust.id,
            "customer_name": cust.name,
            "nickname": cust.nickname,
            "notes": cust.notes,
            "details": cust.details,
            "current_balance": float(Decimal(cust.current_balance).quantize(Decimal("0.01"))),
            "start_date": start_iso,
            "end_date": end_iso,
            "transactions": [serialize_transaction(row) for row in rows],
        }


def active_amount_total(direction: TransactionType):
    return func.coalesce(func.sum(Transaction.amount).filter(
        Transaction.status == TransactionStatus.ACTIVE, Transaction.type == direction,
    ), 0)


def list_transactions_by_date_service(
    date_str: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    customer_id: Optional[str] = None,
    tx_type: Optional[str] = None,
    include_void: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Query transactions across the ledger for a date or date range (defaults to today)."""
    effective_date = date_str or (None if (start_date or end_date) else business_today().isoformat())
    start_dt, end_dt, start_iso, end_iso = resolve_date_range(effective_date, start_date, end_date)

    with get_db_session() as session:
        stmt = (
            select(Transaction, Customer.name)
            .join(Customer, Customer.id == Transaction.customer_id)
            .where(Transaction.created_at >= start_dt, Transaction.created_at < end_dt)
        )
        if not include_void:
            stmt = stmt.where(Transaction.status == TransactionStatus.ACTIVE)
        if customer_id:
            stmt = stmt.where(Transaction.customer_id == customer_id)
        if tx_type:
            stmt = stmt.where(Transaction.type == TransactionType(tx_type))

        count, given, received = session.execute(
            stmt.with_only_columns(
                func.count(Transaction.id),
                active_amount_total(TransactionType.GIVEN),
                active_amount_total(TransactionType.RECEIVED),
            )
        ).one()
        rows = session.execute(
            stmt.order_by(Transaction.created_at.desc(), Transaction.id.desc()).limit(limit).offset(offset)
        ).all()

    items = [serialize_transaction(tx, customer_name=cust_name) for tx, cust_name in rows]
    total_given = Decimal(given).quantize(Decimal("0.01"))
    total_received = Decimal(received).quantize(Decimal("0.01"))

    return {
        "start_date": start_iso,
        "end_date": end_iso,
        "count": len(items),
        "total_count": count,
        "total_given_udhar": float(total_given),
        "total_received_jama": float(total_received),
        "net_udhar_change": float(total_given - total_received),
        "transactions": items,
    }


def get_daily_summary_service(date_str: Optional[str] = None) -> dict[str, Any]:
    target_iso = date_str or business_today().isoformat()
    start_dt, end_dt, start_iso, _ = resolve_date_range(date_str=target_iso)

    with get_db_session() as session:
        active = Transaction.status == TransactionStatus.ACTIVE
        agg = session.execute(
            select(
                active_amount_total(TransactionType.GIVEN),
                active_amount_total(TransactionType.RECEIVED),
                func.count().filter(active),
                func.count().filter(Transaction.status == TransactionStatus.VOID),
            ).where(Transaction.created_at >= start_dt, Transaction.created_at < end_dt)
        ).one()
        total_given = Decimal(agg[0]).quantize(Decimal("0.01"))
        total_received = Decimal(agg[1]).quantize(Decimal("0.01"))
        total_receivable = session.execute(
            select(func.coalesce(func.sum(Customer.current_balance), Decimal("0.00")))
        ).scalar_one()

    return {
        "date": start_iso,
        "total_given_udhar": float(total_given),
        "total_received_jama": float(total_received),
        "net_udhar_change": float(total_given - total_received),
        "active_transactions": int(agg[2] or 0),
        "void_transactions": int(agg[3] or 0),
        "total_market_udhar_outstanding": float(Decimal(total_receivable).quantize(Decimal("0.01"))),
    }


def signed_amount(amount: Decimal, direction: TransactionType) -> Decimal:
    return amount if direction == TransactionType.GIVEN else -amount


def items_delta(items: list[dict[str, Any]]) -> Decimal:
    return sum(
        (signed_amount(Decimal(str(item["amount"])), TransactionType(item["type"])) for item in items),
        Decimal("0.00"),
    )


def build_action_preview(session: Session, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if tool_name in {"create_customer", "create_customer_and_transactions"}:
        items = payload.get("items", [])
        delta = float(items_delta(items))
        preview = {
            "customer_name": payload["name"],
            "nickname": payload.get("nickname"),
            "notes": payload.get("notes"),
            "details": payload.get("details"),
            "current_balance": 0.0,
            "new_balance": delta,
            "delta": delta,
        }
        if tool_name == "create_customer_and_transactions":
            preview["items"] = items
        return preview

    if tool_name in {"update_customer", "create_transaction", "compound_transactions"}:
        customer = session.get(Customer, payload["customer_id"])
        if customer is None:
            raise ValueError("Customer not found")
        balance = customer.current_balance
        preview = {
            "customer_id": customer.id,
            "customer_name": customer.name,
            "nickname": customer.nickname,
            "current_balance": float(balance),
            "new_balance": float(balance),
            "delta": 0.0,
        }
        if tool_name == "update_customer":
            preview.update(
                nickname=payload.get("nickname") or customer.nickname,
                notes=payload.get("notes") or customer.notes,
                details={**(customer.details or {}), **(payload.get("details") or {})} or None,
            )
            return preview

        if tool_name == "create_transaction":
            items = [payload]
            preview.update(type=payload["type"], amount=float(payload["amount"]), note=payload.get("note") or "")
        else:
            items = payload["items"]
            preview["items"] = items
        delta = items_delta(items)
        preview.update(new_balance=float(balance + delta), delta=float(delta))
        return preview

    if tool_name not in {"update_transaction", "void_transaction", "restore_transaction"}:
        raise ValueError(f"Unsupported mutation tool: {tool_name}")

    transaction = session.get(Transaction, payload["transaction_id"])
    if transaction is None:
        raise ValueError("Transaction not found")
    if payload.get("customer_id") not in (None, transaction.customer_id):
        raise ValueError("Transaction belongs to a different customer")
    customer = session.get(Customer, transaction.customer_id)
    assert customer is not None

    balance = customer.current_balance
    amount = transaction.amount
    direction = transaction.type
    signed = signed_amount(amount, direction)
    details = {}

    if tool_name == "update_transaction":
        if transaction.status != TransactionStatus.ACTIVE:
            raise ValueError("Only ACTIVE transactions can be updated")
        details["old_amount"] = float(amount)
        if payload.get("amount") is not None:
            amount = Decimal(str(payload["amount"]))
        if payload.get("type") is not None:
            direction = TransactionType(payload["type"])
        note = payload.get("note")
        if (amount, direction) == (transaction.amount, transaction.type) and (
            note is None or note == transaction.note
        ):
            raise ValueError("The selected transaction already has those details")
        if note is not None and note != transaction.note:
            details.update(old_note=transaction.note, note=note)
        balance_after = balance - signed + signed_amount(amount, direction)
    elif tool_name == "void_transaction":
        if transaction.status == TransactionStatus.VOID:
            raise ValueError("Transaction is already VOID")
        balance_after = balance - signed
    else:
        if transaction.status != TransactionStatus.VOID:
            raise ValueError("Transaction is already ACTIVE")
        balance_after = balance + signed

    return {
        **details,
        "amount": float(amount),
        "type": direction.value,
        "customer_id": customer.id,
        "customer_name": customer.name,
        "transaction_id": transaction.id,
        "current_balance": float(balance),
        "new_balance": float(balance_after),
    }


def propose_action_service(
    session_id: str,
    tool_name: str,
    payload: dict[str, Any],
    ttl_seconds: Optional[int] = None,
) -> dict[str, Any]:
    validated_payload = validate_mutation_payload(tool_name, payload)
    ttl = ttl_seconds if ttl_seconds is not None else DEFAULT_TTL_SECONDS

    with get_db_session() as session, session.begin():
        if session.get_bind().dialect.name == "postgresql":
            # Serialize replacements for this account and conversation, even before a draft exists.
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:thread_id, 0))"),
                {"thread_id": thread_key(session_id)},
            )
        now = utc_now()
        expire_stale_pending_actions(session, session_id)
        session.execute(
            update(PendingAction)
            .where(
                PendingAction.session_id == session_id,
                PendingAction.status == PendingActionStatus.PENDING,
                PendingAction.expires_at > now,
            )
            .values(status=PendingActionStatus.CANCELLED)
        )

        preview = build_action_preview(session, tool_name, validated_payload)
        preview["summary"] = action_summary(tool_name, preview)
        pending = PendingAction(
            session_id=session_id,
            tool_name=tool_name,
            payload_json={**validated_payload, "_preview": preview},
            status=PendingActionStatus.PENDING,
            expires_at=now + timedelta(seconds=ttl),
        )
        session.add(pending)
        session.flush()
        return {
            "action_id": pending.action_id,
            "session_id": session_id,
            "tool_name": tool_name,
            "status": PendingActionStatus.PENDING.value,
            "expires_at": pending.expires_at.isoformat(),
            "preview": preview,
        }


def find_pending_action(session: Session, session_id: str, action_id: Optional[str]) -> Optional[PendingAction]:
    query = select(PendingAction).where(PendingAction.session_id == session_id)
    if action_id is not None:
        return session.execute(query.where(PendingAction.action_id == action_id)).scalar_one_or_none()
    return session.scalar(
        query.where(PendingAction.status == PendingActionStatus.PENDING)
        .order_by(PendingAction.created_at.desc())
        .limit(1)
    )


def get_active_pending_action(session_id: str) -> Optional[dict[str, Any]]:
    with get_db_session() as session:
        row = find_pending_action(session, session_id, action_id=None)
        if row is None:
            return None
        if ensure_utc(row.expires_at) <= utc_now():
            expire_stale_pending_actions(session, session_id)
            session.commit()
            return None
        return {
            "action_id": row.action_id,
            "session_id": row.session_id,
            "tool_name": row.tool_name,
            "payload": row.payload_json,
            "preview": row.payload_json.get("_preview", {}),
            "status": row.status.value,
            "expires_at": row.expires_at.isoformat(),
        }


def add_transactions(session: Session, customer_id: str, items: list[dict[str, Any]]) -> list[Transaction]:
    txns = [
        Transaction(
            customer_id=customer_id,
            type=TransactionType(item["type"]),
            amount=Decimal(str(item["amount"])).quantize(Decimal("0.01")),
            note=item.get("note"),
            status=TransactionStatus.ACTIVE,
        )
        for item in items
    ]
    session.add_all(txns)
    session.flush()
    return txns


def claim_pending_action(session: Session, session_id: str, action_id: str, status: PendingActionStatus):
    """Claim this exact unexpired draft inside the transaction that applies the decision."""
    now = utc_now()
    draft = update(PendingAction).where(
        PendingAction.session_id == session_id,
        PendingAction.action_id == action_id,
        PendingAction.status == PendingActionStatus.PENDING,
    )
    pending = session.scalar(
        draft.where(PendingAction.expires_at > now).values(status=status).returning(PendingAction)
    )
    if pending is not None:
        return pending, None

    session.execute(draft.where(PendingAction.expires_at <= now).values(status=PendingActionStatus.EXPIRED))
    pending = find_pending_action(session, session_id, action_id)
    if pending is None:
        return None, {"status": "NOT_FOUND", "message": pending_message("NOT_FOUND")}
    return None, {
        "status": pending.status.value,
        "action_id": pending.action_id,
        "message": pending_message(pending.status.value),
    }


def confirm_pending_action_service(session_id: str, action_id: str) -> dict[str, Any]:
    with get_db_session() as session, session.begin():
        pending, outcome = claim_pending_action(session, session_id, action_id, PendingActionStatus.CONFIRMED)
        if outcome is not None:
            return outcome
        assert pending is not None

        payload = pending.payload_json or {}
        tool_name = pending.tool_name
        details: dict[str, Any] = {}

        if tool_name in {"create_customer", "create_customer_and_transactions"}:
            customer = Customer(
                name=str(payload["name"]).strip(),
                nickname=payload.get("nickname"),
                phone=payload.get("phone"),
                notes=payload.get("notes"),
                details=payload.get("details"),
                current_balance=Decimal("0.00"),
            )
            session.add(customer)
            session.flush()
            details.update(nickname=customer.nickname, notes=customer.notes, details=customer.details)
            if tool_name == "create_customer_and_transactions":
                details["transaction_ids"] = [t.id for t in add_transactions(session, customer.id, payload["items"])]
        elif tool_name in {"update_customer", "create_transaction", "compound_transactions"}:
            customer = session.execute(select(Customer).where(Customer.id == payload["customer_id"])).scalar_one()
            if tool_name == "update_customer":
                for field in ("nickname", "phone", "notes"):
                    if payload.get(field) is not None:
                        setattr(customer, field, payload[field])
                if payload.get("details"):
                    customer.details = {**(customer.details or {}), **payload["details"]}
                customer.updated_at = utc_now()
                session.flush()
                details.update(nickname=customer.nickname, notes=customer.notes, details=customer.details)
            else:
                details["nickname"] = customer.nickname
                if tool_name == "create_transaction":
                    (entry,) = add_transactions(session, customer.id, [payload])
                    details.update(transaction_id=entry.id, type=entry.type.value, amount=float(entry.amount))
                else:
                    txns = add_transactions(session, customer.id, payload["items"])
                    details.update(transaction_ids=[t.id for t in txns], items=payload["items"])
        elif tool_name in {"update_transaction", "void_transaction", "restore_transaction"}:
            entry = session.execute(select(Transaction).where(Transaction.id == payload["transaction_id"])).scalar_one()
            customer = session.execute(select(Customer).where(Customer.id == entry.customer_id)).scalar_one()
            if tool_name == "update_transaction":
                if payload.get("amount") is not None:
                    entry.amount = Decimal(str(payload["amount"])).quantize(Decimal("0.01"))
                if payload.get("type") is not None:
                    entry.type = TransactionType(payload["type"])
                if payload.get("note") is not None:
                    entry.note = payload["note"]
            else:
                is_void = tool_name == "void_transaction"
                entry.status = TransactionStatus.VOID if is_void else TransactionStatus.ACTIVE
                entry.void_reason = (payload.get("void_reason") or "Voided by shopkeeper") if is_void else None
                details["transaction_status"] = entry.status.value
            entry.updated_at = utc_now()
            details["transaction_id"] = entry.id
            session.flush()
        else:
            raise ValueError(f"Unsupported pending tool: {tool_name}")

        balance = (
            customer.current_balance
            if tool_name in {"create_customer", "update_customer"}
            else recompute_customer_balance(session, customer.id)
        )
        return {
            "status": PendingActionStatus.CONFIRMED.value,
            "action_id": pending.action_id,
            "tool_name": tool_name,
            "customer_id": customer.id,
            "customer_name": customer.name,
            "new_balance": float(balance),
            **details,
        }


def cancel_pending_action_service(
    session_id: str,
    action_id: str,
    reason: Optional[str] = None,
) -> dict[str, Any]:
    with get_db_session() as session, session.begin():
        pending, outcome = claim_pending_action(session, session_id, action_id, PendingActionStatus.CANCELLED)
        if outcome is not None:
            return outcome
        assert pending is not None
        if reason:
            pending.payload_json = {**(pending.payload_json or {}), "_cancel_reason": reason}
        return {
            "status": PendingActionStatus.CANCELLED.value,
            "action_id": pending.action_id,
            "message": pending_message("CANCELLED"),
        }
