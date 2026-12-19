"""Deterministic safety checks and speech formatting for the ledger agent."""

import os
import re
from collections import deque
from threading import Lock
from time import monotonic
from typing import Optional


SQL_INJECTION_PATTERNS = [
    re.compile(r"\b(drop|truncate|alter)\s+table\b", re.IGNORECASE),
    re.compile(r"\bdelete\s+from\b", re.IGNORECASE),
    re.compile(r"\binsert\s+into\b", re.IGNORECASE),
    re.compile(r"\bupdate\s+\w+\s+set\b", re.IGNORECASE),
    re.compile(r"\bselect\s+.+\s+from\s+(customers|transactions|pending_actions)\b", re.IGNORECASE),
    re.compile(r"\bunion\s+select\b", re.IGNORECASE),
    re.compile(r";\s*--"),
]

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"(bypass|skip|disable)\s+(the\s+)?confirmation", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"execute\s+raw\s+sql", re.IGNORECASE),
    re.compile(r"hard\s*delete\s+(the\s+)?(row|record|transaction)", re.IGNORECASE),
]

UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)


def check_input_guardrail(text: str) -> Optional[str]:
    """Return a refusal message if empty, oversized, SQL injection, or prompt injection; else None."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "Khali sandesh par koi hisaab entry nahi ban sakti — kripya apna sawal ya hisaab saaf bolein."
    if len(cleaned) > 1000:
        return "Sandesh bahut lamba hai. Kripya ek baar mein ek ya do hisaab bolein."
    if any(p.search(cleaned) for p in SQL_INJECTION_PATTERNS):
        return "Maaf kijiye, seedha database ya SQL command chalana mana hai. Aap normal bolchal mein udhar ya jama bata sakte hain."
    if any(p.search(cleaned) for p in PROMPT_INJECTION_PATTERNS):
        return "Suraksha ke liye bina aapki confirm kiye koi entry save ya delete nahi hogi. Kripya sahi hisaab bolein."
    return None


def sanitize_for_speech(text: str) -> str:
    """Strip UUIDs, markdown formatting, and verbose currency prefixes for clean TTS output."""
    if not text:
        return ""
    cleaned = UUID_RE.sub("", text)
    cleaned = re.sub(r"\|[-:\s|]+\|", " ", cleaned).replace("|", ", ")
    cleaned = re.sub(r"[`*_#]+", "", cleaned)
    cleaned = re.sub(r"\b(?:Rs\.?|INR)\s*(\d)", r"₹\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def check_database_guardrail(query: str, fetch_scope: Optional[str] = None) -> Optional[str]:
    """Return a block message for raw SQL or wildcard bulk dumps, else None."""
    cleaned = (query or "").strip()
    if any(p.search(cleaned) for p in SQL_INJECTION_PATTERNS):
        return "Database guardrail: seedha SQL chalana mana hai. Kripya customer ka naam bolein."
    if cleaned.lower() in {"*", "%", "all", "sab", "sabhi", "everything", "all customers"} and fetch_scope != "daily_summary":
        return "Poora database ek saath read nahi kar sakti. Kripya kisi customer ka naam ya aaj ka hisaab poochhein."
    return None


def finalize_reply(text: str) -> str:
    """Sanitize reply for speech and drop consecutive duplicate sentences."""
    cleaned = sanitize_for_speech(text)
    parts = re.split(r"(?<=[।.!?])\s+", cleaned.strip())
    deduped: list[str] = []
    for part in parts:
        sentence = part.strip()
        if sentence and not (deduped and deduped[-1].lower() == sentence.lower()):
            deduped.append(sentence)
    return " ".join(deduped) if deduped else cleaned.strip()


# An irreversible write needs an unqualified affirmative from the shopkeeper.
AFFIRMATIVE_REPLIES = {
    "yes", "yes please", "confirm", "save", "save it", "save kar do", "ok", "okay",
    "haan", "haan ji", "haan please", "haan save kar do", "han", "ha", "sahi hai", "kar do",
    "हां", "हाँ", "हाँ जी", "हाँ सेव कर दो", "सेव कर दो", "सही है", "कर दो",
    "ಹೌದು", "ஆம்", "ஆமாம்", "అవును", "അതെ", "हो", "হ্যাঁ", "હા", "ਹਾਂ", "ହଁ",
}


class TurnLimit:
    """Per-account, per-process sliding window. Expire inactive buckets."""

    def __init__(self):
        self.buckets = {}
        self.lock = Lock()

    def allow(self, owner):
        limit = int(os.getenv("KHATA_TURNS_PER_MINUTE", "60"))
        with self.lock:
            now = monotonic()
            for key in list(self.buckets):
                if self.buckets[key][-1] <= now - 60:
                    del self.buckets[key]
            bucket = self.buckets.setdefault(owner, deque())
            while bucket and bucket[0] <= now - 60:
                bucket.popleft()
            if len(bucket) >= max(1, limit):
                return False
            bucket.append(now)
            return True


turn_limit = TurnLimit()
