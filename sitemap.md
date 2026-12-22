# oddbeaker-stt — sitemap

## Overview

Intent-aware STT module: verbatim transcription + LLM cleanup pass that outputs what the speaker meant. Designed for embedding in BizAgent and any third-party app. **The FastAPI HTTP service (127.0.0.1:9202) is the canonical integration surface** (locked decision); the Python library import path is secondary. API contract: verbatim + cleaned + `corrections[{said, meant}]`; timestamps deferred (shape left open for span offsets). 29 tests green. Remote: `ssh://git@github.com/OddbeakerLLC/oddbeaker-stt.git` — canonical branch `main` (tracks `origin/main`).

## Structure

### src/oddbeaker_stt/stt.py
Pluggable STT backends; faster-whisper default, lazy import, per-config cached so the service loads the model once.

Functions:
- Transcript (dataclass: text, duration)
- STTBackend.transcribe(self, pcm16, sample_rate=16000) -> Transcript
- NullSTT.__init__(self, text="this is a null transcription")
- FasterWhisperSTT.__init__(self, model="base", device="cpu", ...)
- load_stt(settings) -> STTBackend
- decode_audio_file(data, target_rate=16000) -> bytes

### src/oddbeaker_stt/llm.py
Pluggable LLM backends: ollama / openai-compat / null; all expose `complete(system, user) -> str`.

Functions:
- LLMBackend.complete(self, system, user) -> str
- NullLLM.complete(self, system, user) -> str
- OllamaLLM.__init__(self, base_url, model, timeout=120.0)
- OpenAICompatLLM.__init__(self, base_url, model, api_key=None, ...)
- load_llm(settings) -> LLMBackend

### src/oddbeaker_stt/cleanup.py
Intent-cleanup prompt + JSON parse + verbatim fallback on backend error or parse failure.

Functions:
- Correction (dataclass: said, meant)
- CleanupResult (dataclass: cleaned, corrections)
- IntentCleaner.__init__(self, llm)
- IntentCleaner.clean(self, verbatim) -> CleanupResult

### src/oddbeaker_stt/turn.py
`TurnDetector` protocol + `SilenceWindowDetector` v1 default; VAD slots in here.

Functions:
- TurnDetector.feed(self, pcm16_chunk, sample_rate) / has_speech(self) / turn_ended(self) / reset(self)
- chunk_rms(pcm16_chunk) -> float
- SilenceWindowDetector.__init__(self, silence_seconds=1.2, rms_threshold=0.01)

### src/oddbeaker_stt/session.py
Streaming session using a pluggable detector.

Functions:
- Session.__init__(self, settings=None, *, detector=None, ...)
- Session.feed(self, pcm16_chunk) / turn_ended(self) / has_speech(self) / buffered_seconds(self)
- Session.finish(self, cleaner_factory=None) -> IntentResult | None
- Session.reset(self)

### src/oddbeaker_stt/core.py
One-shot API.

Functions:
- IntentResult (verbatim + cleaned + corrections + backend names)
- transcribe_bytes(pcm16, settings=None, *, sample_rate=16000) -> IntentResult
- transcribe_file(path_or_bytes, settings=None) -> IntentResult

### src/oddbeaker_stt/dictionary.py
Personal dictionary: user-learned `{said, meant}` corrections (e.g. "bus agent" → "BizAgent"), applied as a whisper hotword prompt + deterministic post-transcription replacement pass. Pure string handling, no backend imports.

Functions:
- parse_dictionary(raw) -> list[dict]
- apply_replacements(text, entries) -> tuple[str, int]
- hotword_prompt(entries, base=None) -> str

### src/oddbeaker_stt/service.py
Canonical FastAPI surface: `/health`, `/transcribe` (multipart upload, optional `replacements` form field = JSON dictionary pairs), `/sessions*` (create/feed/status/finish/delete) + CLI.

Functions:
- create_app(settings=None)
- main(argv=None) -> int

### src/oddbeaker_stt/config.py
Env-driven `Settings`.

### tests/
- test_core.py, test_service.py, test_session.py, test_turn.py, test_dictionary.py — cleanup parsing/fallbacks (incl. LLM-down fallback), null-backend e2e, HTTP contract tests (one-shot + full session flow, error codes 400/413/500), turn detection incl. custom detector injection, dictionary parse/replace/prompt + `/transcribe` replacements contract.

## Key Integrations

- STT: faster-whisper (optional extra `[stt]`), CPU int8 default.
- LLM: local Ollama at 127.0.0.1:11434 (default model qwen3.8:27b-32k) or any OpenAI-compatible endpoint.
- **oddbeaker-tts** — test audio for e2e can be synthesized via its service on 127.0.0.1:9201.
- **BizAgent** (JS/shell) integrates over HTTP only.
- Runtime dependency: `python-multipart>=0.0.9` (required by `POST /transcribe` multipart uploads).

## Active Work

- Voice dictionary (2026-12-22, hub dispatch): `/transcribe` accepts an optional `replacements` form field (JSON `[{said, meant}]` from the caller's per-user dictionary); pairs bias whisper via `initial_prompt` and are applied as an idempotent case-insensitive whole-phrase replacement pass on verbatim (pre-cleanup) and cleaned output; response gains `dictionary_applied`. Backward compatible (field omitted = unchanged). **Live :9202 service still runs the previous build — needs `systemctl --user restart oddbeaker-stt` to pick this up (operator action).**

## Known Issues

- Turn-end detection is energy-based only (no VAD model yet) — noisy environments may need webrtcvad/silero; detector protocol is ready for it.
- Linear-resample audio decode is approximate; fine for speech.
- HTTP session store is in-memory (single-process only); fine for the planned single-host deployment.
