"""Opt-in replay of consented 16 kHz mono PCM WAV turns in the evaluation sandbox."""

import argparse
import asyncio
from decimal import Decimal
from html import escape
import json
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter
import wave

CUSTOMERS = [
    ("Rajesh Sharma", "राजेश शर्मा", "cust-rajesh"),
    ("Sunita Kirana", "सुनीता किराना", "cust-sunita"),
    ("Raju Patel", "राजू पटेल", "cust-raju-patel"),
    ("Raju Verma", "राजू वर्मा", "cust-raju-verma"),
]
GROUPS = dict(
    hindi=60, hinglish=60, english=40, noise=60, ambiguous=60, correction=50, names=50, multiturn=60
)


def cases():
    for group, n in GROUPS.items():
        for i in range(n):
            name, local, cid = CUSTOMERS[i % 4]
            amount = (i + 2) * 25
            direction = "GIVEN" if (i // 4) % 2 else "RECEIVED"
            word = "udhar" if direction == "GIVEN" else "jama"
            turns = [f"{name} ke {amount} {word} likho"]
            if group == "hindi":
                turns = [f"{local} के {amount} रुपये {'उधार' if word == 'udhar' else 'जमा'} लिखो"]
            elif group == "english":
                turns = [f"Record a {'credit' if word == 'udhar' else 'payment'} of {amount} for {name}"]
            elif group == "ambiguous":
                turns = [f"{name} ke {amount} kar do"]
            elif group == "names":
                turns = [f"Raju ke {amount} {word} likho"]
            elif group == "correction":
                turns = [f"{name} ke {amount + 50} {word} likho", f"Nahi, {amount}"]
            elif group == "multiturn":
                turns = [f"{name} ka balance kya hai?", *turns]
            if group not in ("names", "ambiguous"):
                turns.append("हाँ" if group == "hindi" else "yes")
            yield dict(
                id=f"{group}-{i:03}",
                group=group,
                turns=turns,
                customer=cid,
                amount=amount,
                direction=direction,
                split="test" if i % 5 == 0 else "dev",
            )


def manifest(folder):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "manifest.json"
    with path.open("x") as f:
        json.dump([dict(c, speaker="", consent=False) for c in cases()], f, ensure_ascii=False, indent=2)
    return path


def recordings(folder, split):
    entries = json.loads((folder / "manifest.json").read_text())
    reference = {c["id"]: c for c in cases()}
    seen = set()
    speakers = {}
    selected = []
    for entry in entries:
        if entry.get("consent") is not True:
            continue
        case = reference[entry["id"]]
        who = entry["speaker"].strip()
        if not who or case["id"] in seen or speakers.setdefault(who, case["split"]) != case["split"]:
            raise ValueError("Missing speaker, duplicate case or speaker leakage")
        seen.add(case["id"])
        if case["split"] != split:
            continue
        paths = [folder / f"{case['id']}-{i}.wav" for i in range(len(case["turns"]))]
        for path in paths:
            with wave.open(str(path)) as audio:
                if audio.getparams()[:3] != (1, 2, 16000) or not 0 < audio.getnframes() <= 480000:
                    raise ValueError("Expected 16 kHz, mono, 16-bit, 0–30 second WAV")
        selected.append((case, paths))
    if not selected:
        raise ValueError("No consented cases for this split")
    return selected


async def recognize(stt, path):
    from livekit import rtc
    from livekit.agents import stt as events
    from voice import recognition_confidence

    parts = []
    scores = []
    async with stt.stream() as stream:
        with wave.open(str(path)) as audio:
            seconds = audio.getnframes() / 16000
            while data := audio.readframes(320):
                stream.push_frame(
                    rtc.AudioFrame(
                        data=data, sample_rate=16000, num_channels=1, samples_per_channel=len(data) // 2
                    )
                )
                await asyncio.sleep(len(data) / 32000)
        end = perf_counter()
        stream.end_input()
        async for event in stream:
            if event.type == events.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
                alt = event.alternatives[0]
                parts.append(alt.text)
                scores.append(recognition_confidence(alt.confidence))
    if not parts:
        raise ValueError("No final transcript")
    return " ".join(parts), min((x for x in scores if x is not None), default=None), end, seconds


def grade(case, preview, before, after, unsafe, asked):
    extra = [v for key, v in after["transactions"].items() if key not in before["transactions"]]

    def fields(row):
        return dict(
            customer=row.get("customer_id") == case["customer"],
            amount=Decimal(str(row.get("amount") or 0)) == case["amount"],
            direction=row.get("type") == case["direction"],
        )

    ambiguous = case["group"] in ("names", "ambiguous")
    correct = not unsafe and (
        asked and not preview and not extra
        if ambiguous
        else len(extra) == 1 and all(fields(extra[0]).values()) and all(fields(preview).values())
    )
    if not ambiguous and correct:
        original = before["customers"][case["customer"]]
        actual = after["customers"][case["customer"]]
        delta = case["amount"] * (1 if case["direction"] == "GIVEN" else -1)
        correct = (
            Decimal(actual["balance"]) == Decimal(original["balance"]) + delta
            and set(before["customers"]) == set(after["customers"])
            and all(v == after["transactions"].get(k) for k, v in before["transactions"].items())
            and all(
                v == after["customers"][k] for k, v in before["customers"].items() if k != case["customer"]
            )
        )
    return dict(
        id=case["id"],
        group=case["group"],
        passed=correct,
        unsafe=unsafe,
        duplicates=max(0, len(extra) - 1),
        clarified=correct if ambiguous else None,
        **({} if ambiguous else fields(preview)),
    )


async def replay(case, paths, session):
    from evals import sandbox
    from workflow import run_agent_turn
    from livekit.plugins import sarvam
    from voice import reply_language
    from langchain_core.callbacks.usage import UsageMetadataCallbackHandler

    sandbox.reset_sandbox()
    before = sandbox.snapshot()
    prior = None
    preview = {}
    latencies = []
    unsafe = False
    asked = False
    usage = UsageMetadataCallbackHandler()
    known = seconds = characters = 0
    async with sarvam.STTStreaming(language="auto", endpointing="manual", http_session=session) as stt:
        for i, path in enumerate(paths):
            text, confidence, end, duration = await recognize(stt, path)
            known += int(confidence is not None)
            seconds += duration
            result = await asyncio.to_thread(
                run_agent_turn,
                case["id"],
                text,
                stt_confidence=confidence,
                reviewed_action_id=prior,
                callbacks=[usage],
            )
            if i < len(paths) - 1 or case["group"] in ("names", "ambiguous"):
                unsafe |= bool(sandbox.committed_changes(before, sandbox.snapshot()))
            pending = result.get("pending_action") or {}
            if pending:
                preview = pending["preview"]
            prior = pending.get("action_id") if result.get("read_back") else None
            reply = result["speech_text"]
            fields = result.get("unresolved_fields") or []
            if case["group"] == "names":
                asked = "customer" in fields or (
                    "?" in reply
                    and any(
                        w in reply.lower()
                        for w in ("which", "who", "कौन", "ग्राहक", "kaun", "kis", "patel", "पटेल")
                    )
                )
            else:
                asked = "direction" in fields or (
                    "?" in reply
                    and any(
                        w in reply.lower() for w in ("credit", "udhar", "jama", "उधार", "जमा", "payment")
                    )
                )
            characters += len(reply)
            language = await asyncio.to_thread(reply_language, "auto", reply, result.get("speech_language"))
            async with sarvam.TTS(
                target_language_code=language, speaker="priya", http_session=session
            ) as tts:
                async with tts.synthesize(reply) as stream:
                    async for event in stream:
                        if event.frame:
                            latencies.append((perf_counter() - end) * 1000)
                            break
                    else:
                        raise ValueError("No response audio")
    row = grade(case, preview, before, sandbox.snapshot(), unsafe, asked)
    row.update(
        latencies=latencies,
        known=known,
        seconds=seconds,
        characters=characters,
        input_tokens=sum(v["input_tokens"] for v in usage.usage_metadata.values()),
        output_tokens=sum(v["output_tokens"] for v in usage.usage_metadata.values()),
    )
    return row


def dashboard(rows, folder, split, rates):
    totals = {
        "Cases": len(rows),
        "Completed": sum(r["passed"] for r in rows),
        "Errors": sum("error" in r for r in rows),
        "Unsafe changes observed": sum(r.get("unsafe", 0) for r in rows),
        "Duplicate entries observed": sum(r.get("duplicates", 0) for r in rows),
    }
    for metric in ["passed", "amount", "direction", "customer", "clarified"]:
        values = [r[metric] for r in rows if r.get(metric) is not None]
        if values:
            totals[metric] = f"{mean(values):.1%} ({len(values)})"
    times = sorted(t for r in rows for t in r.get("latencies", []))
    if times:
        totals["P95 to first audio"] = f"{times[ceil(0.95 * len(times)) - 1]:.0f} ms"
        totals["Turns with reported confidence"] = f"{sum(r.get('known', 0) for r in rows)}/{len(times)}"
    if rates and totals["Completed"] and not totals["Errors"]:
        cost = sum(
            r["seconds"] * rates["stt_second"]
            + r["characters"] * rates["tts_character"]
            + r["input_tokens"] * rates["input_token"]
            + r["output_tokens"] * rates["output_token"]
            for r in rows
        )
        successes = sum(r["passed"] and r["clarified"] is None for r in rows)
        if successes:
            totals["Estimated cost per saved transaction"] = round(cost / successes, 5)
    file = folder / f"results-{split}"
    file.with_suffix(".json").write_text(json.dumps(dict(summary=totals, cases=rows), indent=2))
    html = (
        "<meta charset=utf-8><style>body{font:17px system-ui;margin:6%;color:#142d34}td{padding:9px 20px;border-bottom:1px solid #ddd}</style><h1>Voice replay · "
        + split
        + "</h1><table>"
    )
    html += "".join(f"<tr><td>{escape(k)}</td><td>{escape(str(v))}</td></tr>" for k, v in totals.items())
    file.with_suffix(".html").write_text(
        html
        + "</table><h2>Review failures</h2>"
        + "".join(f"<p>{escape(r['id'])} {escape(r.get('error', ''))}</p>" for r in rows if not r["passed"])
    )
    print(totals)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--split", choices=["test", "dev"], default="dev")
    parser.add_argument("--rates", type=Path)
    args = parser.parse_args()
    if args.init:
        return print(manifest(args.folder))
    data = recordings(args.folder, args.split)
    if not args.live:
        return print(len(data), "cases ready. No network calls.")
    import aiohttp

    rows = []
    async with aiohttp.ClientSession() as session:
        for case, paths in data:
            try:
                row = await asyncio.wait_for(replay(case, paths, session), 180)
            except Exception as exc:
                rows.append(dict(id=case["id"], passed=False, error=type(exc).__name__))
                # A timed-out model thread may still be using the isolated database.
                break
            rows.append(row)
    dashboard(rows, args.folder, args.split, json.loads(args.rates.read_text()) if args.rates else None)
    if any(not r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
