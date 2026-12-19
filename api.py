"""FastAPI server for KhataVoice: Accounts, Chat Streaming & Ledger Endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from models import (
    Account,
    ChatRequest,
    ConfirmActionRequest,
    Customer,
    CustomerSummarySchema,
    FeedbackRequest,
    FeedbackRun,
    LoginSession,
    ManualEntryRequest,
    TransactionType,
)
from guardrails import turn_limit
from ledger import (
    cancel_pending_action_service,
    clear_all_data,
    current_account,
    format_confirmed_reply,
    get_active_pending_action,
    get_daily_summary_service,
    get_db_session,
    init_db,
    list_transactions_by_date_service,
    list_transactions_service,
    propose_action_service,
    session_owner,
    thread_key,
    token_digest,
    utc_now,
)

from voice import COOKIE_NAME, livekit_setup_error, router as livekit_router
from tools import confirm_action
from workflow import (
    LLM_MODEL,
    get_khata_graph,
    is_langsmith_enabled,
    new_run_id,
    reset_memory_singletons,
    stream_agent_turn,
    submit_user_feedback,
)

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = ROOT_DIR / "frontend.html"
VOICE_ART = ROOT_DIR / "assets" / "voice-orbit.webp"
VOICE_ART_URL = "/assets/voice-orbit.webp"
SESSION_TTL = 7 * 24 * 3600


# -------------------
# 1. Authentication & Tenant Middleware
# -------------------

auth_router = APIRouter(prefix="/auth")


class Credentials(BaseModel):
    """Username and password payload for account registration and login."""

    username: str = Field(min_length=3, max_length=80)
    password: SecretStr = Field(min_length=10, max_length=128)


def password_digest(password: str, salt: str) -> str:
    """Derive a salted scrypt password hash hex digest."""
    return hashlib.scrypt(
        password.encode(),
        salt=bytes.fromhex(salt),
        n=2**15,
        r=8,
        p=1,
        maxmem=64 * 1024 * 1024,
        dklen=32,
    ).hex()


def lookup_session(token: str | None) -> Optional[str]:
    """Return the owning account ID for a valid, unexpired session cookie."""
    if not token or len(token) > 128:
        return None
    return session_owner(token_digest(token))


def request_scheme(request: Request) -> str:
    """Return 'https' or 'http', respecting reverse-proxy X-Forwarded-Proto."""
    forwarded = request.headers.get("x-forwarded-proto", "")
    return forwarded.split(",")[0].strip().lower() or request.url.scheme


def issue_session(db, account: Account, request: Request, response: Response) -> dict[str, str]:
    """Create a fresh HttpOnly login session cookie and revoke any previous cookie."""
    old_cookie = request.cookies.get(COOKIE_NAME)
    if old_cookie:
        db.execute(delete(LoginSession).where(LoginSession.digest == token_digest(old_cookie)))

    token = secrets.token_urlsafe(32)
    db.add(
        LoginSession(
            digest=token_digest(token),
            account_id=account.id,
            expires_at=utc_now() + timedelta(seconds=SESSION_TTL),
        )
    )
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        secure=request_scheme(request) == "https",
        samesite="strict",
        max_age=SESSION_TTL,
    )
    return {"id": account.id, "username": account.username}


@auth_router.post("/register", status_code=201)
def register(credentials: Credentials, request: Request, response: Response):
    """Create a new shopkeeper account and sign the caller in."""
    username = credentials.username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,80}", username):
        raise HTTPException(422, "Use 3–80 letters, numbers, dots, dashes or underscores.")

    salt = secrets.token_hex(16)
    digest = password_digest(credentials.password.get_secret_value(), salt)
    try:
        with get_db_session() as db, db.begin():
            account = Account(username=username, password_hash=f"{salt}:{digest}")
            db.add(account)
            db.flush()
            return issue_session(db, account, request, response)
    except IntegrityError as exc:
        raise HTTPException(409, "That username is already taken.") from exc


@auth_router.post("/login")
def login(credentials: Credentials, request: Request, response: Response):
    """Verify credentials in constant time and issue a fresh session cookie."""
    with get_db_session() as db, db.begin():
        account = db.scalar(select(Account).where(Account.username == credentials.username.strip().lower()))
        salt, expected = account.password_hash.split(":") if account else ("00" * 16, "00" * 32)
        if not hmac.compare_digest(password_digest(credentials.password.get_secret_value(), salt), expected) or not account:
            raise HTTPException(401, "Incorrect username or password.")
        return issue_session(db, account, request, response)


@auth_router.post("/logout")
def logout(request: Request, response: Response):
    """Delete the current login session row and clear the auth cookie."""
    with get_db_session() as db, db.begin():
        db.execute(delete(LoginSession).where(LoginSession.digest == token_digest(request.cookies.get(COOKIE_NAME, ""))))
    response.delete_cookie(COOKIE_NAME)
    return {"signed_out": True}


@auth_router.get("/me")
def me():
    """Return the currently authenticated account's ID and username."""
    with get_db_session() as db:
        account = db.get(Account, current_account.get())
        return {"id": account.id, "username": account.username}


PUBLIC_PATHS = {"/", "/health", "/auth/register", "/auth/login", "/auth/logout", VOICE_ART_URL}


class WorkspaceAuth:
    """Enforce session cookies and same-origin safety on protected API routes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request = Request(scope)
        path = request.url.path.rstrip("/") or "/"

        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
            expected_origin = f"{request_scheme(request)}://{host.split(',')[0].strip()}"
            if origin and origin != expected_origin:
                return await JSONResponse({"detail": "Cross-origin request denied"}, 403)(scope, receive, send)

        if path in PUBLIC_PATHS:
            return await self.app(scope, receive, send)

        owner = await run_in_threadpool(lookup_session, request.cookies.get(COOKIE_NAME))
        if not owner:
            return await JSONResponse({"detail": "Sign in required"}, 401)(scope, receive, send)

        expected = request.headers.get("x-workspace-account")
        if expected and expected != owner:
            return await JSONResponse({"detail": "Account changed. Reload the page."}, 409)(scope, receive, send)

        if path in {"/chat/stream", "/livekit/token"} and not turn_limit.allow(owner):
            return await JSONResponse(
                {"detail": "Please wait before trying again."}, 429, headers={"Retry-After": "60"}
            )(scope, receive, send)
        context = current_account.set(owner)

        async def private_send(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"cache-control", b"private, no-store"))
            await send(message)

        try:
            await self.app(scope, receive, private_send)
        finally:
            current_account.reset(context)


# -------------------
# 2. FastAPI App, Lifespan & Health Check
# -------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize DB schema + LangGraph checkpointer on startup and manage optional LiveKit worker."""
    init_db()
    get_khata_graph()
    worker = None

    if os.getenv("LIVEKIT_AUTOSTART_WORKER", "").lower() == "true" and not livekit_setup_error():
        worker = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT_DIR / "voice.py"), "dev", "--log-level", "info"
        )
    try:
        yield
    finally:
        if worker is not None and worker.returncode is None:
            worker.terminate()
            try:
                await asyncio.wait_for(worker.wait(), timeout=8)
            except TimeoutError:
                worker.kill()
                await worker.wait()
        reset_memory_singletons()


app = FastAPI(title="KhataVoice API", version="0.1.0", lifespan=lifespan)
app.add_middleware(WorkspaceAuth)
app.include_router(auth_router)
app.include_router(livekit_router)


# human readable
@app.get("/", include_in_schema=False)
def serve_ui():
    """Serve the single-file KhataVoice frontend UI."""
    if not FRONTEND_FILE.exists():
        raise HTTPException(status_code=404, detail="frontend.html not found")
    return FileResponse(str(FRONTEND_FILE))


@app.get(VOICE_ART_URL, include_in_schema=False)
def serve_voice_art():
    return FileResponse(VOICE_ART, media_type="image/webp")


# machine readable
@app.get("/health")
def health_check():
    """Report database connectivity, LLM model, LiveKit readiness, and LangSmith status."""
    with get_db_session() as session:
        session.execute(select(Customer.id).limit(1)).all()
    voice_error = livekit_setup_error()
    return {
        "status": "ok",
        "database": "connected",
        "llm_provider": "gemini",
        "llm_model": LLM_MODEL,
        "livekit_voice": voice_error is None,
        "livekit_setup_error": voice_error,
        "langsmith_enabled": is_langsmith_enabled(),
    }


# -------------------
# 3. Chat Stream, Confirmation, Feedback & Ledger Endpoints
# -------------------


def sse_event(event: str, data: dict) -> str:
    """Format a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_chat(req: ChatRequest):
    """Yield SSE stage/token/result events from one streaming LangGraph agent turn."""
    for item in stream_agent_turn(
        session_id=req.session_id,
        user_message=req.message,
        language=req.language,
        stt_confidence=req.stt_confidence,
        reviewed_action_id=req.reviewed_action_id,
    ):
        if item["event"] == "done":
            yield sse_event("result", {**item["data"], "user_transcript": req.message, "language": req.language})
        else:
            yield sse_event(item["event"], item["data"])


@app.post("/chat/stream")
def chat_turn_stream(req: ChatRequest):
    """Stream agent status updates, text deltas, and final state over SSE."""
    return StreamingResponse(
        stream_chat(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/confirm")
def confirm_or_cancel_action(req: ConfirmActionRequest):
    """Commit or cancel a staged pending ledger action and sync LangGraph thread memory."""
    run_id = new_run_id()
    if req.decision == "confirm":
        res = confirm_action(req.session_id, req.action_id, current_account.get())
        reply = format_confirmed_reply(res)
    else:
        res = cancel_pending_action_service(req.session_id, req.action_id, reason="ui_cancel")
        reply = res.get("message", "Entry cancelled.")

    active_pending = get_active_pending_action(req.session_id)
    get_khata_graph().update_state(
        {"configurable": {"thread_id": thread_key(req.session_id)}},
        {
            "messages": [
                HumanMessage(content="Confirm" if req.decision == "confirm" else "Cancel"),
                AIMessage(content=reply),
            ],
            "pending_action": active_pending,
        },
    )

    return {
        "session_id": req.session_id,
        "run_id": run_id,
        "result": res,
        "assistant_text": reply,
        "speech_text": reply,
        "pending_action": active_pending,
    }


@app.post("/feedback")
def post_feedback(req: FeedbackRequest):
    """Record thumbs-up/fix feedback for a LangSmith run owned by this account."""
    with get_db_session() as db:
        if db.get(FeedbackRun, req.run_id) is None:
            raise HTTPException(404, "Run not found")
    entry = submit_user_feedback(
        run_id=req.run_id,
        score=req.score,
        session_id=req.session_id,
        key=req.key,
        comment=req.comment,
    )
    return {"status": "recorded", "feedback": entry}


@app.post("/manual-entry")
def stage_manual_entry(req: ManualEntryRequest):
    """Stage a pending ledger write directly from the UI manual-entry modal."""
    try:
        return propose_action_service(req.session_id, req.tool_name, req.payload)
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/customers")
def list_customers():
    """List all customers in the signed-in shopkeeper's ledger alphabetically."""
    with get_db_session() as session:
        rows = session.execute(select(Customer).order_by(Customer.name.asc())).scalars().all()
        return {"customers": [CustomerSummarySchema.model_validate(row).model_dump() for row in rows]}


@app.get("/transactions")
def list_transactions(
    date_str: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    customer_id: Optional[str] = Query(default=None),
    tx_type: Optional[TransactionType] = Query(default=None),
    include_void: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """Query ledger transactions filtered by YYYY-MM-DD date or date range (defaults to today)."""
    try:
        return list_transactions_by_date_service(
            date_str=date_str,
            start_date=start_date,
            end_date=end_date,
            customer_id=customer_id,
            tx_type=tx_type.value if tx_type else None,
            include_void=include_void,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/customers/{customer_id}/transactions")
def get_customer_transactions(
    customer_id: str,
    include_void: bool = Query(default=True),
    limit: int = Query(default=25, ge=1, le=100),
    date_str: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
):
    """Return transactions for a specific customer, optionally filtered by date or date range."""
    try:
        res = list_transactions_service(
            customer_id,
            include_void=include_void,
            limit=limit,
            date_str=date_str,
            start_date=start_date,
            end_date=end_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not res.get("found"):
        raise HTTPException(status_code=404, detail="Customer not found")
    return res


@app.get("/summary")
def daily_summary(date_str: Optional[str] = Query(default=None)):
    """Return today's (or date_str's) total udhar, jama, and overall outstanding balance."""
    try:
        return get_daily_summary_service(date_str)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/reset")
def reset_ledger_data():
    """Clear all customers, transactions, and pending actions for the signed-in account."""
    return {"status": "cleared", **clear_all_data()}


@app.get("/pending/{session_id}")
def get_pending(session_id: str):
    """Return the active pending confirmation action for a chat session, if any."""
    return {"pending_action": get_active_pending_action(session_id)}


@app.get("/history/{session_id}")
def get_thread_history(session_id: str):
    """Return persisted human/assistant messages from the LangGraph checkpoint thread."""
    state = get_khata_graph().get_state({"configurable": {"thread_id": thread_key(session_id)}})
    messages = []
    for msg in state.values.get("messages", []) if state and state.values else []:
        if msg.type not in {"human", "ai"}:
            continue
        content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
        if content.strip():
            messages.append({"role": "user" if msg.type == "human" else "assistant", "content": content})
    return {"session_id": session_id, "messages": messages}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")), reload=True)
