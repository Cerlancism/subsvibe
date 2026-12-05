# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SubsVibe captures system audio and produces subtitles. The full functional spec — every stage, constant, env var, flag, endpoint and failure path — is `./docs/specifications.md`; read the relevant section before changing behaviour, and update it when behaviour changes.

```
[client]                                                      [server]                    [LLM server]
SoundCard loopback -> 32 ms chunks -> LiveVAD -> segments -> /v1/audio/transcriptions -> text -> translation -> terminal
```

Modes: `--live` (terminal subtitles, optional `--translate`), `--input <file>` (file mode, `.srt` beside the input, no LLM step), `--llm-asr` (audio to a multimodal LLM instead of the server), and server-management flags (`--health`, `--load`, `--load-aligner`, `--unload`).

## Common Commands

All scripts source `./scripts/core/venv.sh` to find the project venv and `./scripts/env.sh` for config — run from bash (Linux/macOS) or Git Bash (Windows).

```bash
scripts/setup.sh                            # one-shot: venv + PyTorch + locked deps + model download
scripts/server.sh                           # start the FastAPI transcription server
scripts/client.sh --live --translate        # capture loopback, produce live subtitles
scripts/client.sh --input audio.mp3         # file mode: transcribe -> audio.srt
scripts/dev/typecheck.sh                    # AST parse-check (run from repo root); swap to pyright per the script's comment
scripts/core/python.sh tests/run_file_transcripts.py  # batch file-mode bench: tests/data/*.json -> .srt per (backend, model), in-process
```

Tests are plain scripts (no pytest): run them with `scripts/core/python.sh tests/<file>.py` and check each file's header for what it needs.

To update locked deps after editing `requirements.in`: `pip-compile requirements.in -o requirements.txt`. PyTorch installs *before* `pip-sync` so the platform build (e.g. `torch==2.11.0+cu130`) satisfies the lock's plain `torch==2.11.0` pin.

## Environment Configuration

All env vars live in `./scripts/env.sh` (copy from `./scripts/env.example.sh`); the full reference table is in `./docs/specifications.md`.

- `TRANSCRIPT_*`: server binding, default backend, shared server limits, the client's `TRANSCRIPT_BASE_URL`.
- Per-backend settings are prefixed with the backend name (`FASTER_WHISPER_*`, `QWEN_*`, `ANIME_WHISPER_*`, `OPENROUTER_*`), including each backend's startup model `<BACKEND>_MODEL_ID` (no global model var). Defaults are constants in `./server/backends/config.py`; empty or unset keeps the default (helpers in `./utils/env.py`).
- File-mode chunk bounds per backend: `<BACKEND>_CHUNK_MAX_SECONDS` / `_CHUNK_MIN_SECONDS` / `_CHUNK_LOSSLESS_MIN_SECONDS` in `./client/chunking.py`.
- `LLM_*`: preview/default LLM route (Ollama at `127.0.0.1:11434` by default); `LLM_ASR_MODEL_ID` for `--llm-asr`.
- `LIVE_COMMIT_ASR_*`, `LIVE_PROV_ASR_*`, `LIVE_COMMIT_LLM_*`, `LIVE_ROMAJI_LLM_*`: optional hybrid-live routes (flags `--commit-backend` / `--commit-model` / `--commit-llm-model` / `--romaji-llm-model`). All unset means one route.
- `IDLE_UNLOAD_SECONDS` / `IDLE_CHECK_SECONDS`: server VRAM release. `LOOPBACK_DEVICE`: capture device override. `SUBSVIBE_NEWLINE`: line endings.

## Path Conventions (agent docs)

In this file and anything under `./.claude/`:

- **Project-root paths**: write **relative to the repo root, prefixed with `./`**, e.g. `./client/render.py` — never bare `client/render.py`, never absolute (`c:\Users\...\client\render.py`), never deep parent-relative (`../../../client/render.py`).
- **In-skill / in-folder paths** (a skill file pointing at a sibling reference under its own directory): keep the sibling-relative form, e.g. `references/streaming.md`. No `./` needed.
- **Always wrap paths in backticks** — do **not** use markdown link syntax `[./path](./path)` in agent docs (including same-folder references). The backtick form is the convention; links add noise without value here.

## Project Structure

```
./client/        # capture, live_vad, pipeline, render, history, llm, transcribe, vad (file chunker), chunking, subtitle, client (CLI)
./server/        # FastAPI server, model registry, worker (child-process models), hallucination filter + data/, backends/
./utils/         # Shared: audio_codec, backend, env, language, logging_config, romanize, subtitle, text, time
./tests/         # Mixed bench: unit tests, manual integration probes, harnesses, analyses — check each file's header
./scripts/       # Setup + run scripts; scripts/core/ shared sourced helpers; scripts/dev/ checks
./docs/          # specifications.md (full spec), comparison.md (landscape)
./references/    # Upstream reference implementations - DO NOT MODIFY
```

## Audio Format

16 kHz mono everywhere. Live capture reads 512-frame chunks (32 ms), the exact shape Silero's streaming VAD needs. The client keeps audio as float32 in memory and packs int16 WAV only for HTTP requests; the server decodes any FFmpeg-readable input to float32 mono 16 kHz.

## Key Invariants

Details and rationale for each are in `./docs/specifications.md`.

- **Commit-on-silence live pipeline** (`./client/live_vad.py`, `./client/pipeline.py`): `LiveVAD` emits provisional `SegmentEvent`s (only while ASR is idle, at least 0.1 s apart) and one final per utterance (Silero silence of `LIVE_MIN_SILENCE_MS`, an early split at a real gap past `LIVE_SPLIT_TARGET_SECONDS`, or force-flush at `LIVE_MAX_SEGMENT_SECONDS`). A webrtcvad sidecar catches quiet speech Silero misses. Live constants live in `./client/capture.py`.
- **Threads and queues**: capture, ASR, translate and romaji workers. Stale provisionals older than `LIVE_LAG_TOLERANCE_SECONDS` are dropped; **finals are sticky** and a final is never lost — a failed commit-route ASR call retries on the session backend, and a failed translation still commits the transcript.
- **History holds committed lines only**: neither the ASR prompt history (`./client/history.py`) nor the translator history ever sees provisional text.
- **Batched committed translation**: `_translate_finals` in `./client/pipeline.py` sends queued finals through one streamed `translate_entries` call (`./client/llm.py`) and commits each corrected, translated entry as it parses, paced 0.5 s apart; previews use single-utterance `translate`.
- **Rendering** (`./client/render.py`): a `rich` live region on stderr holds committed blocks plus one provisional block; committed blocks scroll into scrollback in commit order. No raw `\r`.
- **Backend named on every request**: `sync_backend_with_server` in `./client/transcribe.py` settles the session backend at start and adopts its `GET /v1/backend` profile (`max_input_seconds`, `long_form`, `entries_from`, `max_lossless_bytes`); `request_backend_fields` names it on every request, because entry assembly differs (segments for `faster-whisper`, words for the rest). `DEFAULT_BACKEND` in `./utils/backend.py` is the shared fallback.
- **Server serves every backend at once** (`./server/model.py` registry): no switch endpoint. Per-backend `_Admission` gates in `./server/server.py`; a local backend holds one resident model and switches exclusively; `openrouter` carries the model per call. Local models run in `ModelWorker` child processes (`./server/worker.py`) so unload kills the process. The server never streams.
- **Server-side hallucination filter** (`./server/hallucination_filter.py`): blanks whole-text matches against per-model silence/noise datasets in `./server/data/`.
- **File mode** (`./client/vad.py`, `./client/chunking.py`): short form cuts at the latest speech onset in Whisper-sized bounds; long form splits into the fewest equal parts under the cap and keeps each part under the server's FLAC budget. The cursor re-hears each chunk's trailing entry.
- **Model packages are server-only**: the client never imports ASR model libraries (it does use `torch` for Silero's iterator).

## Server Endpoints

`POST /v1/audio/transcriptions` (Whisper-compatible multipart, plus optional `backend` and `phrases`), `POST /v1/audio/align`, `POST /v1/model/load`, `POST /v1/aligner/load`, `POST /v1/model/unload`, `GET /v1/backend?backend=&model=`, `GET /v1/health`, `GET /v1/models`. Fields, error codes and behaviour: `./docs/specifications.md`; operator reference: `./server/README.md`.

## References & Skills

- `./references/` holds upstream reference implementations used to guide server design — **not part of SubsVibe; do not modify**.
- Use the `/transcription-ref` skill for any work on the server, `./client/transcribe.py`, API design, or model backend behaviour.
- Use the `/openai-sdk-subsvibe` skill when touching OpenAI-SDK calls in the client (transcription or LLM).
- Use the `/webrtcvad` skill when touching webrtcvad use in `./client/live_vad.py` or `./client/vad.py`.
- When writing/updating docs in `./docs/`, focus on functional spec and behaviour — no code examples.

## Project Memory

Local project memory lives under `./.claude/memory/`. Start at `./.claude/memory/MEMORY.md` — it indexes per-topic notes. Check items off in the topic file as they land, and add new index entries to `MEMORY.md` when starting a new topic.

Reference code in memory notes by **function or symbol name**, not line numbers (e.g. `_render` in `./client/render.py`, not `./client/render.py:84-120`). Line numbers rot on every edit; function names survive refactors. File-level path refs are fine.

## Platform Notes

- **macOS**: no native loopback — requires BlackHole or similar virtual audio device, named in `LOOPBACK_DEVICE`.
- **Linux**: PulseAudio must be running.
- **Windows**: native via WASAPI loopback. Use `127.0.0.1` (not `localhost`) in `TRANSCRIPT_BASE_URL` to avoid IPv6 loopback delay.
