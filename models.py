"""SQLAlchemy models and Pydantic schemas used by the KhataVoice ledger."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, computed_field, field_validator, model_validator
from sqlalchemy import CheckConstraint, DateTime, Enum as SAEnum, ForeignKey, Index, JSON, Numeric, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

MAX_LEDGER_AMOUNT = Decimal("1000000.00")
SpeechLanguage = Literal[
    "en-IN", "hi-IN", "kn-IN", "ta-IN", "te-IN", "ml-IN", "mr-IN", "bn-IN", "gu-IN", "pa-IN", "or-IN",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


# 1. Database models

class Base(DeclarativeBase):
    pass


class TransactionType(str, enum.Enum):
    GIVEN = "GIVEN"        # Udhar: customer took credit (+balance)
    RECEIVED = "RECEIVED"  # Jama: customer paid money (-balance)


class TransactionStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    VOID = "VOID"


class PendingActionStatus(str, enum.Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    username: Mapped[str] = mapped_column(String(80), unique=True)
    password_hash: Mapped[str] = mapped_column(String(160))


class LoginSession(Base):
    __tablename__ = "login_sessions"

    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class AccountOwned:
    """Mixin adding per-account row ownership to ledger tables."""

    owner_id: Mapped[Optional[str]] = mapped_column(String(36), index=True)


class FeedbackRun(AccountOwned, Base):
    __tablename__ = "feedback_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)


class Customer(AccountOwned, Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    nickname: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, index=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    details: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"), nullable=True
    )
    current_balance: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False, default=Decimal("0.00"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    transactions: Mapped[list["Transaction"]] = relationship(
        "Transaction",
        back_populates="customer",
        cascade="all, delete-orphan",
        order_by="desc(Transaction.created_at)",
    )


class Transaction(AccountOwned, Base):
    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("amount > 0", name="ck_transactions_amount_positive"),
        Index("ix_transactions_customer_status", "customer_id", "status"),
        Index("ix_transactions_created_status", "created_at", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    customer_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    type: Mapped[TransactionType] = mapped_column(
        SAEnum(TransactionType, name="transaction_type", native_enum=False), nullable=False
    )
    amount: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[TransactionStatus] = mapped_column(
        SAEnum(TransactionStatus, name="transaction_status", native_enum=False),
        nullable=False,
        default=TransactionStatus.ACTIVE,
    )
    void_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    customer: Mapped["Customer"] = relationship("Customer", back_populates="transactions")


class PendingAction(AccountOwned, Base):
    """Two-phase confirmation staging table: writes never hit ledger until confirmed."""

    __tablename__ = "pending_actions"
    __table_args__ = (
        Index("ix_pending_actions_session_status", "session_id", "status"),
        Index("ix_pending_actions_session_status_created", "session_id", "status", "created_at"),
    )

    action_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    tool_name: Mapped[str] = mapped_column(String(80), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    status: Mapped[PendingActionStatus] = mapped_column(
        SAEnum(PendingActionStatus, name="pending_action_status", native_enum=False),
        nullable=False,
        default=PendingActionStatus.PENDING,
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


# 2. Validation schemas

def quantize_amount(val: Any) -> Optional[Decimal]:
    return Decimal(str(val)).quantize(Decimal("0.01")) if val is not None else None


def clean_details_dict(v: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not v:
        return None
    cleaned = {}
    for k, val in list(v.items())[:12]:
        key = str(k).strip()[:40]
        text_val = str(val).strip()[:160] if val is not None else ""
        if key and text_val:
            cleaned[key] = text_val
    return cleaned or None


PositiveAmount = Annotated[Decimal, BeforeValidator(quantize_amount), Field(gt=Decimal("0"), le=MAX_LEDGER_AMOUNT)]
DetailsMap = Annotated[Optional[dict[str, Any]], BeforeValidator(clean_details_dict)]


class CustomerSummarySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: Annotated[str, Field(min_length=1, max_length=120)]
    nickname: Optional[str] = None
    phone: Optional[str] = None
    notes: Optional[str] = None
    details: Optional[dict[str, Any]] = None
    current_balance: Decimal

    @computed_field
    @property
    def display_name(self) -> str:
        return f"{self.name} ({self.nickname})" if self.nickname else self.name


class ChatRequest(BaseModel):
    session_id: Annotated[str, Field(default="default-session", min_length=1, max_length=120)]
    message: Annotated[str, Field(min_length=1, max_length=1000)]
    language: str = "auto"
    stt_confidence: Annotated[float, Field(default=1.0, ge=0.0, le=1.0)]
    reviewed_action_id: Annotated[str, Field(min_length=1, max_length=36)] | None = None


class ManualEntryRequest(BaseModel):
    session_id: Annotated[str, Field(min_length=1, max_length=120)]
    tool_name: Literal["create_customer", "create_transaction", "update_transaction"]
    payload: dict[str, Any]


class ConfirmActionRequest(BaseModel):
    session_id: Annotated[str, Field(min_length=1, max_length=120)]
    action_id: Annotated[str, Field(min_length=1, max_length=36)]
    decision: Literal["confirm", "cancel"]
    language: str = "auto"


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: Annotated[str, Field(min_length=1)]
    session_id: Annotated[str, Field(default="default-session", min_length=1, max_length=120)]
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    key: Annotated[str, Field(default="user_satisfaction", min_length=1, max_length=64)]
    comment: Annotated[Optional[str], Field(default=None, max_length=500)]


class TransactionItemPayload(BaseModel):
    """Single atomic ledger item (`GIVEN` = udhar, `RECEIVED` = jama)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["GIVEN", "RECEIVED"]
    amount: PositiveAmount
    note: Annotated[Optional[str], Field(default=None, max_length=240)]


class CustomerDetailsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nickname: Annotated[Optional[str], Field(default=None, max_length=40)]
    phone: Annotated[Optional[str], Field(default=None, max_length=20)]
    notes: Annotated[Optional[str], Field(default=None, max_length=500)]
    details: DetailsMap = None

class CreateCustomerPayload(CustomerDetailsPayload):
    name: Annotated[str, Field(min_length=1, max_length=120)]

    @field_validator("name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Customer name cannot be blank")
        return cleaned

    @field_validator("nickname")
    @classmethod
    def strip_nickname(cls, value: Optional[str]) -> Optional[str]:
        return (value.strip() or None) if value is not None else None


class UpdateCustomerPayload(CustomerDetailsPayload):
    customer_id: Annotated[str, Field(min_length=1, max_length=36)]

    @model_validator(mode="after")
    def require_change(self) -> "UpdateCustomerPayload":
        if all(x is None for x in (self.nickname, self.phone, self.notes, self.details)):
            raise ValueError("UpdateCustomerPayload requires at least one field")
        return self


class CreateCustomerAndTransactionsPayload(CreateCustomerPayload):
    items: Annotated[list[TransactionItemPayload], Field(min_length=1, max_length=10)]


class CreateTransactionPayload(TransactionItemPayload):
    customer_id: Annotated[str, Field(min_length=1, max_length=36)]


class CompoundTransactionsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: Annotated[str, Field(min_length=1, max_length=36)]
    items: Annotated[list[TransactionItemPayload], Field(min_length=1, max_length=10)]


class UpdateTransactionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: Annotated[str, Field(min_length=1, max_length=36)] | None = None
    transaction_id: Annotated[str, Field(min_length=1, max_length=36)]
    amount: Optional[PositiveAmount] = None
    type: Optional[Literal["GIVEN", "RECEIVED"]] = None
    note: Annotated[Optional[str], Field(default=None, max_length=240)]

    @model_validator(mode="after")
    def require_change(self) -> "UpdateTransactionPayload":
        if self.amount is None and self.type is None and self.note is None:
            raise ValueError("UpdateTransactionPayload requires at least one field")
        return self


class VoidTransactionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: Annotated[str, Field(min_length=1, max_length=36)]
    customer_id: Annotated[str, Field(min_length=1, max_length=36)] | None = None
    void_reason: Annotated[Optional[str], Field(default=None, max_length=240)]


class RestoreTransactionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: Annotated[str, Field(min_length=1, max_length=36)]
    customer_id: Annotated[str, Field(min_length=1, max_length=36)] | None = None


MUTATION_PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "create_customer": CreateCustomerPayload,
    "create_customer_and_transactions": CreateCustomerAndTransactionsPayload,
    "update_customer": UpdateCustomerPayload,
    "create_transaction": CreateTransactionPayload,
    "compound_transactions": CompoundTransactionsPayload,
    "update_transaction": UpdateTransactionPayload,
    "void_transaction": VoidTransactionPayload,
    "restore_transaction": RestoreTransactionPayload,
}


def validate_mutation_payload(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    model_cls = MUTATION_PAYLOAD_MODELS.get(tool_name)
    if model_cls is None:
        raise ValueError(f"Unsupported mutation tool: {tool_name}")

    dumped = model_cls.model_validate(payload).model_dump(mode="json")
    if "amount" in dumped and dumped["amount"] is not None:
        dumped["amount"] = float(dumped["amount"])
    if "items" in dumped:
        for item in dumped["items"]:
            item["amount"] = float(item["amount"])
    return dumped


