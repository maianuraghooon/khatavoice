#!/usr/bin/env bash
# Run from the project root. Never read deployment credentials from .env.
set -eu
export PYTHON_DOTENV_DISABLED=1
export DATABASE_URL=sqlite:///./data/dev-ledger.db
export CHECKPOINT_DB_PATH=./data/dev-checkpoints.db
export USE_POSTGRES_CHECKPOINTER=false
export LIVEKIT_AUTOSTART_WORKER=false
export LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
exec python -m uvicorn api:app --host 127.0.0.1 --port 8010
