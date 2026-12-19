# Checking a spoken ledger entry

The agent proposes a tool call. A separate structured Gemini response interprets new entry requests from the conversation. The application checks that the independently extracted customer, amounts and directions match the proposed entry and the active account. Missing or conflicting fields prompt clarification. The database builds the proposed balance and the readback inserts exact facts into localized labels. A separate approval saves the draft.

## Reproduce the local checks

Run from the repository root in the project environment.

```bash
python -m pytest -q tests
python -m evals.postgres_load
```

The second command needs PostgreSQL binaries on PATH. It starts a temporary server on a private Unix socket and deletes its test cluster on exit. The measured run used 8 workers, 4 accounts, 32 distinct approval IDs and 4 simultaneous submissions per approval. It produced 32 entries and 0 duplicates. The test also tried each ID from a different account.

The 440 scripted cases exercise the evidence checks using structured model response fixtures and known proposed fields. They include 60 Hindi, 60 Hinglish, 40 English, 60 noise prompts, 60 unspecified directions, 50 corrections, 50 similar-name prompts and 60 multi-turn conversations. Noise is a recording condition. No audio is bundled. The fixture checks do not estimate model interpretation accuracy, speech recognition or field adoption.

## Record and measure speech

1. Run `python -m evals.voice_benchmark recordings --init`. This creates an empty consent manifest and never overwrites an existing one.
2. Open [the local recorder](../evals/recorder.html) in a browser with microphone access. Load the manifest, supply a pseudonymous speaker code and confirm that recording, storage and later provider processing are authorized. Use only fictional names. Use a sound effect without other voices for the noise group.
3. Save each clip in the recordings folder. Replace its manifest with the updated download before closing. Keep each speaker in a single split. Every fifth scenario is reserved for testing. The recorder stops automatically after 28 seconds.
4. Run `python -m evals.voice_benchmark recordings --split dev` for a local validation pass. WAV input must be mono, 16 kHz and signed 16-bit PCM. The validator checks the file headers, consent and speaker split.
5. With the voice dependencies and credentials configured, append `--live` only for an authorized provider run. Audio goes to Sarvam and transcripts to Gemini. Processing may incur charges. Tune against dev, then evaluate the test split once.

The live replay uses manual audio boundaries, the real graph and an isolated seeded SQLite ledger. It checks the approved amount, direction, customer, balance and duplicate writes. The dashboard times the end of the WAV through first synthesized audio. Browser networking, endpoint detection and speaker playback latency are outside that measurement. The first provider error stops the run. Check completed counts before comparing runs.

The JSON and HTML dashboard appear beside the manifest. Optional `--rates rates.json` expects prices in one currency per unit, with keys `stt_second`, `tts_character`, `input_token` and `output_token`. Use current contract rates. It excludes infrastructure, retries without usage data and unreported provider costs.

## Supervised trial

Invite 5–10 consenting shopkeepers individually. Compare the same fictional entries using their manual workflow and this assistant. Alternate which method comes first. Include an ambiguous name, a correction, a payment, and a cancelled draft. Never use these results to update real balances.

Run `python -m evals.pilot pilot/observations.csv` to create the empty template. Record one row per attempt, including failures. Use a random participant code, session code, task category, elapsed seconds, completion as 0 or 1, correction count and a short failure category. Rerun the command to aggregate paired timings, completion and repeat participation. Keep the identity key separate and agree on a deletion date. The pilot has no participants yet.

## Operational limits

- The speech adapter can substitute 1.0 when confidence is absent. The voice path treats this value as unknown. A known score below 0.78 triggers a repeat. Confirmation still requires a reviewed draft.
- Entry verification uses Gemini for number words, names and multilingual phrasing. Missing, conflicting or unavailable model results require clarification. Regional translations and interpretation accuracy need live evaluation.
- `bash evals/dev.sh` starts a separate SQLite development workspace on loopback port 8010 without loading deployment credentials. The CI deployment uses an immutable commit tag and checks database connectivity via the app. On failure it restores the prior app image if available. Database schema rollback and live provider readiness are outside the health check.
- The per-account limit is local to each process. Multiple replicas require a shared limiter. Trace input and output hiding defaults to enabled. Do not include personal data in feedback, custom metadata or logs.
