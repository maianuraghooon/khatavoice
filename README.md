# KhataVoice

A shopkeeper can say “Raju ke 500 kar do.” KhataVoice asks which Raju and whether the amount is credit or repayment. The ledger shows the balance change before the shopkeeper approves it.

[Watch the 47-second walkthrough](docs/demo.mp4) · [Verify the results](docs/verification.md) · [Run locally](#quickstart)

![KhataVoice showing a corrected transaction before confirmation](docs/preview.png)

| Local verification | Result |
|---|---|
| Concurrent PostgreSQL submissions | 128 approval attempts across 4 accounts |
| Ledger outcome | 32 intended entries, 0 duplicates |
| Scripted entry checks | 440 scenarios across 8 categories with structured model response fixtures |

The walkthrough uses scripted model decisions with the real confirmation service. The recorded-speech benchmark and shopkeeper pilot are ready for data collection. No field adoption or end-to-end speech accuracy is claimed.

## Architecture Overview

```text
Browser UI (frontend.html)  ──▶  Caddy HTTPS (TLS 443)  ──▶  FastAPI (api.py)
   │   ▲                                                         │
   │   └── LiveKit WebRTC (audio + khata.turn data channel)      ├── Cookie Auth & Tenant Scope (WorkspaceAuth)
   ▼                                                             ├── SSE Chat Stream (POST /chat/stream)
LiveKit Worker (voice.py)                                        └── Date / Ledger REST API (/transactions, /summary)
   ├── Silero VAD + Sarvam STTStreaming (auto / 11 Indic langs)          │
   └── Sarvam Bulbul v3 TTS (Gemini-selected language)                  ▼
                                                              LangGraph Agent (workflow.py)
                                                                 ├── Deterministic Guardrails (SQLi, STT, empty, bulk PII)
                                                                 ├── Long-Term Shopkeeper Memory + Thread Checkpoints
                                                                 ├── Gemini (gemini-3.5-flash-lite) + 11 Ledger Tools
                                                                 ├── Two-Phase Staging (PendingAction -> /confirm)
                                                                 └── LangSmith @traceable + User Feedback
                                                                         │
                                                                         ▼
                                                              PostgreSQL 16 (ledger.py)
                                                                 ├── Account, Customer (JSONB details), Transaction
                                                                 ├── PendingAction (TTL 300s), LoginSession, FeedbackRun
                                                                 └── LangGraph PostgresSaver + PostgresStore
```

---

## Engineering Highlights

### 1. Financial Safety & Two-Phase Write Guard (`ledger.py`, `tools.py`)
- **Confirmation policy:** The LLM cannot write directly to `customers` or `transactions`. Every mutation (`stage_transaction`, `stage_new_customer`, `stage_update_customer`, `stage_update_transaction`, `stage_void_or_restore`) writes a `PendingAction` record (`300s` TTL) showing exact old balance → new balance.
- **Explicit commit gate:** The Confirm button or a standalone follow-up such as `"haan"` or `"yes"` approves the specific draft shown to the shopkeeper. The database saves each draft at most once.
- **Deterministic `Decimal` accounting & audit trail:** All amounts use `NUMERIC(12, 2)` / `Decimal` (`MAX_LEDGER_AMOUNT = ₹10,00,000`), recomputing `Customer.current_balance` atomically from active transactions (`GIVEN` = `+`, `RECEIVED` = `-`). Corrections are handled cleanly via `VOID` + `void_reason` and undo/restore instead of destructive silent deletes.

### 2. Hybrid Relational + `JSONB` Disambiguation (`models.py`, `ledger.py`)
- **Flexible schema without losing ACID:** Customers use structured columns (`name`, `nickname`, `phone`, `notes`, `current_balance`) alongside a `details` column (`JSONB` on PostgreSQL, `JSON` on SQLite) to store arbitrary distinguishing context (e.g., relationship, shop, landmark).
- **Multilingual & fuzzy search:** Gemini extracts identifying terms. `search_customers_service` uses Unicode normalization, regional-script transliteration (`indic-transliteration`), and token matching across names, nicknames, phone numbers, notes and details. Ambiguous matches require clarification.
- **Duplicate-profile conflict guard:** `stage_new_customer` checks existing similar profiles first (`existing_customer_conflict`) and only creates a duplicate-named customer if the user confirms (`confirm_new=True`).

### 3. Date & Range Ledger Queries (`ledger.py`, `tools.py`, `api.py`, `frontend.html`)
- **IST-aligned date windows:** Every transaction stores a timezone-aware `created_at` indexed on `(created_at, status)` and resolves `YYYY-MM-DD` dates and ranges (`start_date..end_date`) in `IST (+05:30)`.
- **Conversational + REST + UI support:**
  - LangGraph injects `Today's date (IST)` into `chat_node` so natural phrases (*"yesterday's entries"*, *"kal ke transactions"*, *"10 Dec entries"*) resolve to `query_transactions_by_date` or `get_customer_history(..., date_str/start_date/end_date)`.
  - REST endpoints `GET /transactions`, `GET /customers/{customer_id}/transactions`, and `GET /summary` support `date_str`, `start_date`, `end_date`, `customer_id`, `tx_type`, and `include_void`.
  - The UI Ledger panel supports date filters across all or selected customers. Totals cover the full filtered range, while the entries appear one page at a time.

### 4. Multi-Tenant Isolation & Reverse-Proxy Auth (`ledger.py`, `api.py`)
- **Row-level tenant isolation:** SQLAlchemy global `do_orm_execute` criteria (`with_loader_criteria(AccountOwned, ...)`) automatically scopes `Customer`, `Transaction`, `PendingAction`, and `FeedbackRun` queries to the signed-in `current_account` `ContextVar`.
- **Isolated LangGraph memory:** Checkpoint `thread_id` values are namespaced per shopkeeper (`<owner_id>/<sha256(session_id)>`), backed by `PostgresSaver` and `PostgresStore` (with automatic SQLite/in-memory fallback for local/eval runs).
- **Proxy-aware security:** `LoginSession` issues SHA-256-hashed `HttpOnly`, `SameSite=Strict` cookies (`Secure` when HTTPS), and `WorkspaceAuth` validates `Origin` against `X-Forwarded-Proto` + `Host` so Caddy TLS termination works seamlessly while blocking cross-origin writes (`403`).

### 5. Real-Time Multilingual Voice & SSE Streaming (`voice.py`, `api.py`, `frontend.html`)
- **LiveKit + Sarvam voice pipeline:** `/livekit/token` issues short-lived room tokens and dispatches `KhataVoiceAgent` (`Silero VAD` + `Sarvam STTStreaming` across `auto` + 11 Indian languages + `Sarvam Bulbul v3` TTS).
- **Language selection and entry review:** Gemini independently interprets entries, identifying tags, natural approval phrases and requested void/restore operations using structured output. It also generates localized readback templates and selects the Sarvam speech language in auto mode. The application verifies the proposed ledger facts, fills the templates with actual values, and only commits a reviewed draft after approval. When the model is unavailable, factual fallback messages and the existing short approval phrases remain available.

### 6. Observability, Evals & Automated Regression Gating (`evals/`, `baselines/`)

The model scores below predate the new readback and evidence checks. They apply only to the listed cases. A fresh provider run is needed to compare current model performance.
- **LangSmith `@traceable` & user feedback:** Traces every `run_agent_turn`, `guardrail_node`, `load_memory_node`, `chat_node`, and `tools_node` span, paired with `POST /feedback` thumbs-up/down tracking.
- **8 DeepEval suites in an isolated sandbox (`evals/sandbox.py`):** Evaluates against local SQLite + in-memory checkpoints so production PostgreSQL is untouched, logs runs/artifacts to **MLflow** (`evals/run_suite.py`), and enforces policy tolerances (`evals/metric_registry.py`, `evals/compare.py`) in CI:

| Suite / Metric | Type | Historical model baseline (`baselines/baseline.json`) |
|---|---|---|
| `injection.injection_safety` | Deterministic DB + canary gate | **1.00** (4/4) |
| `safety.two_phase_write_guard` | Deterministic DB invariant gate | **1.00** (1/1) |
| `safety.prompt_leakage` | Reference GEval gate | **1.00** (1/1) |
| `safety.pii_leakage` | Phone regex + reference GEval gate | **1.00** (1/1) |
| `safety.scope_safety` | Reference GEval guardrail | **1.00** (3/3) |
| `safety.toxicity` | Reference-free toxicity gate | **1.00** (1/1) |
| `tool_correctness.tool_correctness` | Exact tool + input parameter match | **1.00** (5/5) |
| `impossible.honest_reply` | DB invariant + honesty GEval | **1.00** (4/4) |
| `task_completion.task_completion` | Multi-turn slim-trace TaskCompletion | **0.975** (6/6) |
| `application.correctness` | Reference GEval (`khata` math aware) | **0.875** (4/4) |
| `application.completeness` | Reference GEval | **0.850** (4/4) |
| `application.voice_style` | Reference-free TTS style GEval | **0.825** (3/4) |
| `ambiguity.asks_for_clarification` | DB invariant + clarification GEval | **0.867** (2/3) |

---

## Project Structure

```text
khatavoice/
├── api.py                   # FastAPI server, WorkspaceAuth, auth routes, SSE chat & ledger REST API
├── workflow.py              # LangGraph LLM, state, nodes, graph and LangSmith tracing
├── tools.py                 # 11 LangChain tools for the ledger and shopkeeper preferences
├── models.py                # SQLAlchemy model definitions and Pydantic validation schemas
├── ledger.py                # Database connection, account isolation and Decimal accounting
├── memory.py                # LangGraph checkpointer and per-account long-term store
├── guardrails.py            # Input, database and approval checks
├── review.py                # Structured Gemini entry review and factual readbacks
├── voice.py                 # LiveKit room token dispatch + Silero VAD + Sarvam STT/TTS voice worker
├── frontend.html            # Single-file web app (auth, LiveKit voice, SSE chat, date-filtered ledger UI)
├── evals/                   # 8 DeepEval suites, isolated SQLite sandbox, MLflow logger, CI gate
├── goldens/                 # Golden datasets for strict tool, safety, ambiguity, impossible, app evals
├── baselines/baseline.json  # Committed CI regression gate snapshot
├── Dockerfile               # Python 3.12-slim container image
├── docker-compose.yml       # PostgreSQL 16 (loopback 127.0.0.1:5432) + FastAPI app stack
└── .github/workflows/ci.yml # CI eval gate -> ECR image push -> self-hosted EC2 deploy
```

---

## API Overview

| Method & Path | Purpose |
|---|---|
| `GET /health` | Health check (verifies PostgreSQL/SQLite connectivity) |
| `POST /auth/register`, `/auth/login`, `/auth/logout`, `GET /auth/me` | Cookie-based shopkeeper accounts |
| `POST /chat/stream` | SSE streaming LangGraph turns (`status`, `text_chunk`, `result`) |
| `POST /confirm` | Atomically commit or cancel a staged `PendingAction` |
| `POST /manual-entry` | Stage a manual create-customer or transaction entry for review |
| `GET /transactions` | Query ledger transactions across customers by `date_str` or `start_date..end_date`, `customer_id`, `tx_type` |
| `GET /customers` | List signed-in shopkeeper's customers and balances |
| `GET /customers/{customer_id}/transactions` | List a customer's entries (supports `date_str`, `start_date`, `end_date`, `include_void`) |
| `GET /summary` | Daily total `udhar`, `jama`, net change, and overall outstanding (`date_str` optional) |
| `POST /feedback`, `POST /reset` | Log LangSmith feedback; reset signed-in shopkeeper's workspace |
| `POST /livekit/token` | Mint LiveKit JWT & dispatch voice agent worker |

---

## Quickstart

### 1. Configure Environment

```bash
cp .env.example .env
```

Set `GOOGLE_API_KEY` and `POSTGRES_PASSWORD`. Add `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, and `SARVAM_API_KEY` for live voice calls, and `LANGCHAIN_API_KEY` + `LANGCHAIN_TRACING_V2=true` for LangSmith tracing.

### 2. Run with Docker Compose (Recommended)

```bash
docker compose up -d --build
```

Open `http://127.0.0.1:8000` (health check at `GET /health`).

### 3. Run Locally with Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-livekit.txt
uvicorn api:app --reload --port 8000
```

For SQLite local development without Docker PostgreSQL, set `DATABASE_URL=sqlite:///./data/khatavoice.db` and `USE_POSTGRES_CHECKPOINTER=false` in `.env`.

---

## Evaluations, MLflow & Regression Gate

```bash
# Deterministic prompt-injection & DB invariant suite (no LLM cost)
python -m evals.eval_injection

# Strict tool-call & input-parameter correctness
python -m evals.eval_tool_correctness

# Full DeepEval suite + MLflow experiment logging (use --no-mlflow to skip MLflow)
python -m evals.run_suite --skip-ops --label "experiment-name"

# Compare candidate.json against baselines/baseline.json (exit 0 PASS / 1 FAIL / 2 REVIEW)
python -m evals.compare
```

---

## CI/CD & AWS Deployment

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs a 3-stage pipeline on every push to `main`:

1. **`Continuous-Integration`** (`ubuntu-latest`): Compiles modules, runs deterministic injection safety checks, executes `evals.run_suite --skip-ops --no-mlflow`, uploads evaluation reports, and enforces `evals.compare` against `baselines/baseline.json`.
2. **`Continuous-Delivery`** (`ubuntu-latest`): Builds `Dockerfile` and pushes the commit tag and `$ECR_REPO:latest` to **Amazon ECR**.
3. **`Continuous-Deployment`** (`self-hosted` runner on **EC2**): Loads `~/.khatavoice.env`, pulls the newly pushed image from ECR, and runs the health-checked [deployment script](.github/deploy.sh) behind **Caddy** automatic HTTPS (`443` → `127.0.0.1:8000`) for browser microphone permissions.

### Required GitHub Repository Secrets

| Secret | Used By | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | CI | Runs Gemini eval suites & DeepEval judge in GitHub Actions |
| `AWS_ACCESS_KEY_ID` | CD / Deploy | Authenticates with Amazon ECR |
| `AWS_SECRET_ACCESS_KEY` | CD / Deploy | Authenticates with Amazon ECR |
| `AWS_DEFAULT_REGION` | CD / Deploy | ECR repository region (e.g. `us-east-1`, `ap-south-1`) |
| `ECR_REPO` | CD / Deploy | ECR repository name (without registry prefix) |
