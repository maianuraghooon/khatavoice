"""KhataVoice Voice Agent: Simple LiveKit Room Dispatch + Sarvam STT & TTS."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from datetime import timedelta
from threading import Lock
from typing import Annotated, Literal, get_args
from urllib.parse import urlsplit
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from ledger import current_account, session_owner, token_digest
from models import SpeechLanguage
from review import detect_language
from workflow import run_agent_turn
from guardrails import turn_limit

load_dotenv()
log = logging.getLogger("khatavoice.voice")

COOKIE_NAME = "khata_session"
AGENT_NAME = "khatavoice"
DATA_TOPIC = "khatavoice.turn"
router = APIRouter(prefix="/livekit")

VoiceLanguage = Literal["auto"] | SpeechLanguage


# -------------------
# 1. Room Schemas & Token Route
# -------------------


class VoiceRoomRequest(BaseModel):
    """Browser request body to start a LiveKit voice call for a session."""

    model_config = ConfigDict(extra="forbid")

    session_id: Annotated[str, Field(min_length=1, max_length=120)]
    language: VoiceLanguage = "auto"
    reviewed_action_id: Annotated[str, Field(min_length=1, max_length=36)] | None = None


class VoiceJob(VoiceRoomRequest):
    """Metadata attached to the dispatched LiveKit worker job for account scoping."""

    account_id: str
    participant_identity: str
    login_digest: str


def livekit_setup_error() -> str | None:
    """Return a setup error message if LiveKit or Sarvam env vars are missing/invalid."""
    required = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        return f"Set {', '.join(missing)} to enable LiveKit voice."
    try:
        url = urlsplit(os.environ["LIVEKIT_URL"].strip())
        if url.scheme in {"ws", "wss"} and url.hostname and not url.username:
            return None
    except ValueError:
        pass
    return "LIVEKIT_URL must be a ws:// or wss:// address."


@router.post("/token")
def create_voice_room(body: VoiceRoomRequest, request: Request):
    """Create a LiveKit room token and dispatch our voice worker for this user."""
    account = current_account.get()
    cookie = request.cookies.get(COOKIE_NAME)
    if not account or not cookie:
        raise HTTPException(401, "Sign in to start a voice call.")

    setup_error = livekit_setup_error()
    if setup_error:
        raise HTTPException(503, setup_error)

    try:
        from livekit import api
    except ImportError as exc:
        raise HTTPException(503, "Install requirements-livekit.txt to enable LiveKit voice.") from exc

    room_id = uuid4().hex
    job = VoiceJob(
        **body.model_dump(),
        account_id=account,
        participant_identity=f"shopkeeper-{room_id}",
        login_digest=token_digest(cookie),
    )
    token = (
        api.AccessToken()
        .with_identity(job.participant_identity)
        .with_ttl(timedelta(minutes=5))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=f"khata-{room_id}",
                can_publish_sources=["microphone"],
                can_publish_data=False,
                can_update_own_metadata=False,
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME, metadata=job.model_dump_json())],
                max_participants=2,
                empty_timeout=30,
                departure_timeout=10,
            )
        )
        .to_jwt()
    )
    return {"url": os.environ["LIVEKIT_URL"].strip(), "token": token}


# -------------------
# 2. Language & Account Helpers
# -------------------


def recognition_confidence(value):
    # Streaming adapters may synthesize 1.0 when the provider omitted this field.
    if value is None or value == 1.0:
        return None
    return float(value) if 0 <= value < 1 else 0.0


def reply_language(language: str, text: str, detected: SpeechLanguage | None = None) -> str:
    """Let Gemini identify the spoken language when Sarvam is in auto mode."""
    if language != "auto":
        return language
    if detected is not None:
        return detected
    from workflow import llm

    if llm is not None:
        try:
            return detect_language(llm, text)
        except Exception:
            log.warning("Could not detect the speech language")
    fallback = os.getenv("TTS_FALLBACK_LANGUAGE", "en-IN")
    return fallback if fallback in get_args(SpeechLanguage) else "en-IN"


def signed_in(job: VoiceJob) -> bool:
    """Verify the caller's session cookie digest is still active and unexpired in Postgres."""
    return session_owner(job.login_digest) == job.account_id


def run_voice_turn(job: VoiceJob, text: str, confidence: float | None, reviewed_action_id: str | None):
    """Run one LangGraph turn inside the signed-in user's account scope."""
    if not turn_limit.allow(job.account_id):
        raise RuntimeError("Voice turn limit exceeded")
    if not signed_in(job):
        return None
    scope = current_account.set(job.account_id)
    try:
        return run_agent_turn(
            job.session_id, text, job.language, stt_confidence=confidence, reviewed_action_id=reviewed_action_id,
        )
    finally:
        current_account.reset(scope)


# -------------------
# 3. LiveKit Voice Agent (Module-Level so multiprocessing can pickle it)
# -------------------

try:
    from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, StopResponse, cli, room_io
    from livekit.plugins import sarvam, silero
except ImportError:
    server = None
else:
    def prewarm_process(proc: JobProcess):
        """Load Silero VAD once per idle worker process so calls don't cold-start it."""
        proc.userdata["vad"] = silero.VAD.load()

    server = AgentServer(setup_fnc=prewarm_process, num_idle_processes=1)

    class KhataVoiceAgent(Agent):
        """Relays voice turns through LangGraph and speaks back with Sarvam TTS."""

        def __init__(self, ctx: JobContext, job: VoiceJob, tts: sarvam.TTS):
            """Bind room context, user job metadata, and Sarvam TTS (passed to Agent base)."""
            super().__init__(instructions="Relay the verified KhataVoice ledger response.", tts=tts)
            self.ctx = ctx
            self.job = job
            self.turn_lock = Lock()
            self.reviewed_action_id = job.reviewed_action_id

        async def notify(self, event: str, **data):
            """Send a JSON status/transcript/result packet to the caller over LiveKit data channel."""
            await self.ctx.room.local_participant.publish_data(
                json.dumps({"event": event, **data}, ensure_ascii=False),
                destination_identities=[self.job.participant_identity],
                topic=DATA_TOPIC,
            )

        def execute_turn(self, text: str, confidence: float | None, reviewed_action_id: str | None):
            """Run one LangGraph turn sequentially under the per-call lock."""
            with self.turn_lock:
                return run_voice_turn(self.job, text, confidence, reviewed_action_id)

        async def on_user_turn_completed(self, turn_ctx, new_message):
            """Intercept finalized STT text, run KhataVoice LangGraph, and speak the reply via TTS."""
            text = (new_message.text_content or "").strip()
            if not text:
                raise StopResponse()

            reviewed_action_id = self.reviewed_action_id
            self.reviewed_action_id = None
            await self.notify("transcript", text=text)
            confidence = recognition_confidence(new_message.transcript_confidence)

            try:
                result = await asyncio.to_thread(self.execute_turn, text, confidence, reviewed_action_id)
            except Exception:
                log.error("LiveKit ledger turn failed")
                await self.notify("error", message="Could not process the ledger request. Try again.")
                raise StopResponse()

            if result is None:
                await self.notify("error", message="Your sign-in expired. Start a new call.", disconnect=True)
                self.ctx.shutdown(reason="Login expired")
                raise StopResponse()

            await self.notify("result", result=result)
            speech_text = result["speech_text"]
            if speech_text:
                language = await asyncio.to_thread(
                    reply_language, self.job.language, speech_text, result.get("speech_language"),
                )
                self.tts.update_options(target_language_code=language)
                handle = self.session.say(speech_text, allow_interruptions=False)
                await handle.wait_for_playout()
                if not handle.interrupted and result.get("read_back") and not result.get("guardrail_blocked"):
                    self.reviewed_action_id = (result["pending_action"] or {}).get("action_id")
            raise StopResponse()

    @server.rtc_session(agent_name=AGENT_NAME)
    async def voice_session(ctx: JobContext):
        """Join the dispatched LiveKit room, wire Sarvam STT + Silero VAD + Sarvam TTS, and signal ready."""
        job = VoiceJob.model_validate_json(ctx.job.metadata)
        if not await asyncio.to_thread(signed_in, job):
            ctx.shutdown(reason="Login expired")
            return

        await ctx.connect()
        try:
            await asyncio.wait_for(ctx.wait_for_participant(identity=job.participant_identity), timeout=25)
        except (TimeoutError, RuntimeError):
            ctx.shutdown(reason="Caller left before connecting")
            return

        stt = sarvam.STTStreaming(language=job.language)
        tts = sarvam.TTS(
            model="bulbul:v3",
            speaker="priya",
            target_language_code="hi-IN" if job.language == "auto" else job.language,
        )
        vad = ctx.proc.userdata.get("vad") or silero.VAD.load()

        agent = KhataVoiceAgent(ctx, job, tts)
        session = AgentSession(
            stt=stt,
            vad=vad,
            tts=tts,
            turn_handling={"turn_detection": "vad", "interruption": {"enabled": False}},
        )
        await session.start(
            room=ctx.room,
            agent=agent,
            room_options=room_io.RoomOptions(
                participant_identity=job.participant_identity,
                text_input=False,
                text_output=False,
            ),
        )
        await agent.notify("ready")


# -------------------
# 4. Worker Entrypoint
# -------------------

if __name__ == "__main__":
    if server is None:
        sys.exit("Install requirements-livekit.txt to run the voice worker.")
    if len(sys.argv) > 1 and sys.argv[1] in {"start", "dev"}:
        setup_error = livekit_setup_error()
        if setup_error:
            sys.exit(setup_error)
    cli.run_app(server)
