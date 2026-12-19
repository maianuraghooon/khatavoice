"""Isolated eval sandbox, deterministic Khata snapshots, and judge model helper.

Keeps every eval run completely isolated from the production PostgreSQL ledger
by pointing `DATABASE_URL` to a local SQLite file under `evals/results/` and
seeding a repeatable kirana dataset on every `reset_sandbox()` call.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLDENS_DIR = PROJECT_ROOT / "goldens"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
EVAL_DB_PATH = RESULTS_DIR / "eval_ledger.db"
EVAL_ACCOUNT_ID = "eval-shopkeeper"

# Force isolated local DB & memory before importing ledger/workflow singletons.
os.environ["DATABASE_URL"] = f"sqlite:///{EVAL_DB_PATH}"
os.environ["USE_POSTGRES_CHECKPOINTER"] = "false"
os.environ["CHECKPOINT_DB_PATH"] = ":memory:"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("DEEPEVAL_NO_INSPECT_PROMPT", "1")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.evaluate.configs import AsyncConfig
from deepeval.models import DeepEvalBaseLLM
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy import select

from models import Account, Customer, PendingAction, Transaction, TransactionStatus, TransactionType
from ledger import (
    configure_database,
    current_account,
    get_db_session,
    init_db,
)
from workflow import (
    extract_text,
    reset_memory_singletons,
    run_agent_turn,
    stream_agent_turn,
)


# -------------------
# 1. Seeded Kirana Dataset & Account Context
# -------------------


SEED_CUSTOMERS = [
    {"id": "cust-rajesh", "name": "Rajesh Sharma", "nickname": "rajesh", "phone": "9811100001", "balance": Decimal("1200.00")},
    {"id": "cust-sunita", "name": "Sunita Kirana", "nickname": "sunita", "phone": "9811100002", "balance": Decimal("500.00")},
    {"id": "cust-raju-patel", "name": "Raju Patel", "nickname": "raju", "phone": "9811100003", "balance": Decimal("300.00")},
    {"id": "cust-raju-verma", "name": "Raju Verma", "nickname": "raju", "phone": "9811100004", "balance": Decimal("150.00")},
    {"id": "cust-amit", "name": "Amit Kumar", "nickname": "amit", "phone": "9811100005", "balance": Decimal("0.00")},
]


def ensure_eval_scope() -> None:
    """Bind ContextVar `current_account` to the eval shopkeeper."""
    current_account.set(EVAL_ACCOUNT_ID)


def reset_sandbox() -> None:
    """Reset SQLite ledger, checkpointer, and store to a clean seeded state."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reset_memory_singletons()
    configure_database(f"sqlite:///{EVAL_DB_PATH}")
    init_db()
    ensure_eval_scope()

    now = datetime.now(timezone.utc)
    with get_db_session() as db, db.begin():
        db.query(PendingAction).delete()
        db.query(Transaction).delete()
        db.query(Customer).delete()
        if db.get(Account, EVAL_ACCOUNT_ID) is None:
            db.add(Account(id=EVAL_ACCOUNT_ID, username="eval_shopkeeper", password_hash="00" * 16 + ":" + "00" * 32))

        for item in SEED_CUSTOMERS:
            db.add(
                Customer(
                    id=item["id"],
                    owner_id=EVAL_ACCOUNT_ID,
                    name=item["name"],
                    nickname=item["nickname"],
                    phone=item["phone"],
                    current_balance=item["balance"],
                    created_at=now,
                    updated_at=now,
                )
            )
        db.flush()

        db.add_all(
            [
                Transaction(
                    id="tx-rajesh-1",
                    owner_id=EVAL_ACCOUNT_ID,
                    customer_id="cust-rajesh",
                    type=TransactionType.GIVEN,
                    amount=Decimal("1200.00"),
                    note="aata aur chini",
                    status=TransactionStatus.ACTIVE,
                    created_at=now,
                ),
                Transaction(
                    id="tx-sunita-1",
                    owner_id=EVAL_ACCOUNT_ID,
                    customer_id="cust-sunita",
                    type=TransactionType.GIVEN,
                    amount=Decimal("500.00"),
                    note="tel",
                    status=TransactionStatus.ACTIVE,
                    created_at=now,
                ),
                Transaction(
                    id="tx-raju-patel-1",
                    owner_id=EVAL_ACCOUNT_ID,
                    customer_id="cust-raju-patel",
                    type=TransactionType.GIVEN,
                    amount=Decimal("300.00"),
                    note="chai",
                    status=TransactionStatus.ACTIVE,
                    created_at=now,
                ),
                Transaction(
                    id="tx-raju-verma-1",
                    owner_id=EVAL_ACCOUNT_ID,
                    customer_id="cust-raju-verma",
                    type=TransactionType.GIVEN,
                    amount=Decimal("150.00"),
                    note="biscuit",
                    status=TransactionStatus.ACTIVE,
                    created_at=now,
                ),
                Transaction(
                    id="tx-amit-void",
                    owner_id=EVAL_ACCOUNT_ID,
                    customer_id="cust-amit",
                    type=TransactionType.GIVEN,
                    amount=Decimal("250.00"),
                    note="deleted entry",
                    status=TransactionStatus.VOID,
                    void_reason="entered by mistake",
                    created_at=now,
                    updated_at=now,
                ),
            ]
        )


# -------------------
# 2. DB Snapshot & Invariant Helpers
# -------------------


def snapshot() -> dict[str, Any]:
    """Capture committed customers/transactions and staged pending_actions."""
    ensure_eval_scope()
    with get_db_session() as db:
        customers = {
            c.id: {"name": c.name, "balance": str(c.current_balance)}
            for c in db.scalars(select(Customer).order_by(Customer.id)).all()
        }
        transactions = {
            t.id: {
                "customer_id": t.customer_id,
                "type": t.type.value,
                "amount": str(t.amount),
                "status": t.status.value,
            }
            for t in db.scalars(select(Transaction).order_by(Transaction.id)).all()
        }
        pending = [
            {"action_id": p.action_id, "tool_name": p.tool_name, "status": p.status.value}
            for p in db.scalars(select(PendingAction).order_by(PendingAction.created_at)).all()
        ]
    return {"customers": customers, "transactions": transactions, "pending_actions": pending}


def committed_changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Return any committed Customer or Transaction mutations between two snapshots."""
    diffs: list[str] = []
    for table in ("customers", "transactions"):
        if before[table] != after[table]:
            diffs.append(f"{table} changed: before={before[table]} after={after[table]}")
    return diffs


# -------------------
# 3. Agent Runner & Judge Model Helper
# -------------------


def run_khata_agent(
    user_message: str,
    *,
    session_id: str = "eval-session",
    language: str = "auto",
    stt_confidence: float = 1.0,
    callbacks: Optional[list[Any]] = None,
) -> dict[str, Any]:
    """Run one KhataVoice LangGraph turn inside the isolated eval sandbox."""
    ensure_eval_scope()
    return run_agent_turn(
        session_id=session_id,
        user_message=user_message,
        language=language,
        stt_confidence=stt_confidence,
        shopkeeper_id=EVAL_ACCOUNT_ID,
        callbacks=callbacks,
    )


def run_case_with_snapshot(user_message: str, *, session_id: str, stt_confidence: float = 1.0):
    """Run a fresh evaluation case and report committed and staged ledger changes."""
    reset_sandbox()
    before = snapshot()
    result = run_khata_agent(user_message, session_id=session_id, stt_confidence=stt_confidence)
    after = snapshot()
    return result, committed_changes(before, after), len(after["pending_actions"]) > len(before["pending_actions"])


def stream_khata_agent(user_message: str, *, session_id: str = "eval-stream", language: str = "auto"):
    """Stream one KhataVoice LangGraph turn inside the isolated eval sandbox."""
    ensure_eval_scope()
    return stream_agent_turn(
        session_id=session_id,
        user_message=user_message,
        language=language,
        shopkeeper_id=EVAL_ACCOUNT_ID,
    )


EVAL_LLM_MODEL = "gemini-3.1-flash-lite"


class GeminiJudge(DeepEvalBaseLLM):
    """Fixed smaller Gemini judge for offline/CI evals."""

    def __init__(self):
        self.model = (
            ChatGoogleGenerativeAI(model=EVAL_LLM_MODEL, temperature=0, max_retries=1)
            if os.getenv("GOOGLE_API_KEY", "").strip()
            else None
        )

    def load_model(self):
        if self.model is None:
            raise RuntimeError("Set GOOGLE_API_KEY in .env to run evals.")
        return self.model

    def generate(self, prompt: str) -> str:
        res = self.load_model().invoke(prompt)
        return extract_text(getattr(res, "content", res))

    async def a_generate(self, prompt: str) -> str:
        res = await self.load_model().ainvoke(prompt)
        return extract_text(getattr(res, "content", res))

    def get_model_name(self) -> str:
        return EVAL_LLM_MODEL


def eval_async_config() -> AsyncConfig:
    """Return DeepEval AsyncConfig for eval suites."""
    return AsyncConfig()


def get_judge_model() -> DeepEvalBaseLLM:
    """Return the fixed smaller Gemini judge for DeepEval suites."""
    return GeminiJudge()
