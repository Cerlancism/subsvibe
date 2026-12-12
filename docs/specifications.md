# SubsVibe — Specification

SubsVibe captures system audio and produces subtitles: live in the terminal while audio plays, or as an `.srt` file for a recorded file. This document is the complete functional specification of the implementation: every stage, constant, environment variable, flag, protocol and failure path. It describes behaviour only and contains no code. `./docs/comparison.md` places the project among other open-source and OS-level captioning tools.

Section map:

1. Overview (this section): modes, components, data contracts, design rationale.
2. Audio capture and live voice-activity detection — `./client/capture.py`, `./client/live_vad.py`.
3. Live pipeline, renderer and ASR prompt history — `./client/pipeline.py`, `./client/render.py`, `./client/history.py`.
4. LLM translation, romanization, language and text helpers — `./client/llm.py`, `./utils/romanize.py`, `./utils/language.py`, `./utils/text.py`.
5. Client entry point, transcription transport and file mode — `./client/client.py`, `./client/transcribe.py`, `./client/vad.py`, `./client/chunking.py`, `./client/subtitle.py`, `./utils/subtitle.py`, `./utils/audio_codec.py`, `./utils/time.py`.
6. Transcription server — `./server/` and `./server/backends/`, plus `./utils/backend.py` and `./utils/env.py`.
7. Setup, scripts and configuration — `./scripts/`, `./requirements.in`, `./utils/logging_config.py`, and the full environment-variable reference.
8. Test bench — `./tests/`.
9. Platform notes and known gaps.

Where the same fact matters to several sections it is specified once, in the section that owns the code, and referred to elsewhere.

## Overview

### Modes

- **Live mode** (`--live`). The client records the system's audio output through a loopback device, finds speech with a streaming voice-activity detector (VAD), sends each speech segment to the transcription server, and renders subtitles in the terminal. Optionally it translates committed lines through an OpenAI-compatible LLM (`--translate`) and shows a romanization line for CJK sources. Live mode writes no file; the terminal scrollback is the record.
- **File mode** (`--input FILE`). The client decodes any media file FFmpeg can read, cuts it into request-sized chunks at speech onsets, transcribes chunk by chunk with a cursor that re-hears each chunk's half-heard trailing entry, and writes an `.srt` next to the input (or to `--output`). File mode has no LLM translation step.
- **LLM-ASR** (`--llm-asr`). Audio goes to the LLM endpoint (`LLM_BASE_URL`, model `LLM_ASR_MODEL_ID`) instead of the transcription server. In file mode this is a multimodal chat completion per chunk, with word timings from the server's forced aligner; in live mode it is the OpenAI audio-transcriptions endpoint on the LLM base URL.
- **Server management** (`--health`, `--load`, `--load-aligner`, `--unload`). Single steps against the server's lifecycle endpoints; `--load` doubles as a warm-up modifier for a session.

### Components

- **Client** (`./client/`): capture, VAD, chunking, the live pipeline, subtitle assembly, rendering and all LLM calls. It talks to the transcription server and the LLM server over HTTP with the `openai` SDK (plus a small standard-library JSON client for the server's management endpoints). VAD runs on the client, so only speech segments cross the network. The client never imports an ASR model package (`faster-whisper`, `qwen-asr`, `transformers`); it does import `torch`, because Silero's `VADIterator` takes tensors (the model itself runs on ONNX Runtime).
- **Transcription server** (`./server/`): a FastAPI application exposing an OpenAI-Whisper-compatible `POST /v1/audio/transcriptions` plus alignment, lifecycle and report endpoints. It is the only component that loads ASR weights. Four backends are served side by side and chosen per request: `faster-whisper` (default), `qwen`, `anime-whisper` and the remote `openrouter`.
- **LLM server** (out of scope): any OpenAI-compatible chat endpoint — Ollama by default (`http://127.0.0.1:11434/v1`), or vLLM, LM Studio, OpenAI, OpenRouter. Up to three routes can be configured for a live session: previews, committed lines, and the Japanese romaji correction.
- **Shared helpers** (`./utils/`): audio codec, backend default, env parsing, language identifiers, logging, romanization, subtitle reading, text helpers and time formatting. Both client and server import them; the client never imports from `./server/`.
- **Reference implementations** (`./references/`): upstream code consulted when designing the server; not part of SubsVibe and never modified.

### Pipelines

Live: loopback capture (32 ms chunks) → `LiveVAD` (Silero primary, webrtcvad recovery sidecar, early-split fallback) → `SegmentEvent`s → ASR worker (one HTTP request per event, entries carved from the result) → committed lines and an in-place preview → optional translate worker (batched, streamed LLM correction and translation of committed lines; single-utterance translation of previews) → optional romaji worker (Japanese) → `rich` live region on stderr.

File: PyAV decode → `CoarseChunker` (short form: latest speech onset within Whisper-sized bounds; long form: fewest equal parts under the model's cap, FLAC-budgeted) → one request per chunk → entries → `split_provisional` (commit all but the trailing entry, move the cursor back to the last committed end) → SRT normalisation and writing.

### Audio format contract

- 16 000 Hz, mono, throughout both client and server.
- Live capture reads 512-frame chunks (32 ms), the exact chunk Silero's streaming iterator requires at 16 kHz.
- In memory the client keeps float32 samples in the range −1 to 1 at every stage. Audio becomes 16-bit little-endian PCM only when a segment or chunk is packed as WAV for an HTTP request.
- The server decodes whatever it receives with PyAV to float32 mono 16 kHz, so any container FFmpeg reads is accepted. The remote backend re-encodes to FLAC (or Opus beyond the provider's body budget) before forwarding.

### Threading and queues

Live mode runs a capture thread, an ASR thread, and — when enabled — a translate thread and a romaji thread, connected by unbounded queues. The main thread only waits for shutdown. Each queue consumer drops provisional items older than `LIVE_LAG_TOLERANCE_SECONDS` (24 s) in favour of fresher ones; finals are never dropped. The server handles requests on asyncio with blocking work in a thread pool, gates each backend with its own admission limit, and runs local models in spawned child processes.

### Design rationale

- **Why SoundCard.** One API covers loopback recording on Windows (WASAPI) and Linux (PulseAudio); loopback devices appear in its microphone enumeration when loopback is included. macOS has no native loopback and needs a virtual device such as BlackHole.
- **Why VAD before ASR.** Whisper-family models hallucinate on silence and noise; sending only speech removes most of that and most of the compute, and gives clean segment boundaries for subtitle timing. The server additionally blanks known whole-text silence and noise hallucinations.
- **Commit-on-silence instead of a sliding window.** Live mode is driven by speech boundaries, not a fixed window. Each utterance is transcribed as it grows (previews) and once more when it closes (final); text that has been committed never changes. There is no redundant overlapping-window ASR, Whisper sees whole prosodic units, and end-of-speech latency is bounded by the 400 ms silence confirmation plus ASR (plus translation). Utterances longer than 16 s are force-flushed, and a 5 s early-split fallback cuts continuous talkers at real gaps before that.
- **Committed history only.** Every piece of context fed back to a model — the ASR prompt history and the translator's history — contains committed lines only. Previews never enter history, so context cannot drift on mid-sentence fragments.
- **A final is never lost.** Finals are sticky through every queue; a failed commit-route ASR call is retried on the session backend; a failed or partial translation still commits the raw transcript.
- **Server-side model ownership.** Only the server loads weights, local models live in child processes so unloading reclaims GPU memory by killing the process, and every request names its backend so the client can post-process entries for the model that produced them.


## Audio capture and live voice-activity detection

This section covers `./client/capture.py` and `./client/live_vad.py`. Together they turn system loopback audio into a stream of `SegmentEvent`s (provisional previews and immutable finals) for the live pipeline in `./client/pipeline.py`. `./client/capture.py` also holds the live constants that the pipeline reads, plus two audio helpers (`peak_normalize`, `encode_wav`) that file mode (`./client/vad.py`) uses too.

### Audio format and time base

- **Sample rate:** `LIVE_SAMPLE_RATE` = 16000 Hz, mono.
- **Chunk size:** `LIVE_VAD_CHUNK_FRAMES` = 512 samples (32 ms). Silero VAD needs exactly this size at 16 kHz. `LiveVAD.feed` raises `ValueError` on a chunk of any other length.
- **In-memory format:** float32 in the range −1.0 to 1.0 at every live stage: capture, VAD, segment PCM and the PCM carried on events. Audio becomes int16 only when `encode_wav` packs a segment into WAV for the server.
- **Time base:**
  - `LiveVAD` keeps its own absolute sample counter, `_samples_seen`. It counts from the first chunk ever fed and grows by 512 per chunk.
  - Every boundary (segment start and end, splice points, seams) is an absolute sample index on this counter. Event `start` and `end` are that index divided by 16000, so they are seconds since the first `feed`.
  - Silero's own `current_sample` is never used for time. `VADIterator.reset_states()` sets that counter back to zero, and resets happen often (see "Primary VAD state resets").
  - Boundaries from the primary VAD therefore fall on chunk granularity (about 32 ms). Boundaries from early splits, the recovery VAD and splices fall on finer offsets inside a chunk.
- **`LiveVAD.now`:** audio consumed so far, in seconds (`_samples_seen / 16000`).
- **`LIVE_CAPTURE_TICK_FRAMES`:** defined as equal to `LIVE_VAD_CHUNK_FRAMES` and documented as the recorder's pull size, but nothing reads it. The capture loop uses `LIVE_VAD_CHUNK_FRAMES` directly.

### Loopback device discovery (`get_loopback_mic`)

- `soundcard` is imported lazily, inside the function.
- **Warning suppression, by platform:**
  - Windows: every `soundcard.mediafoundation.SoundcardRuntimeWarning` is ignored.
  - macOS: the warning "macOS does not support loopback recording functionality" is ignored.
  - Linux: nothing is suppressed.
- **Device selection:**
  - The environment variable `LOOPBACK_DEVICE` is read and stripped of surrounding whitespace.
  - If it is non-empty, the device is `soundcard.get_microphone(id=<value>, include_loopback=True)`. SoundCard does the matching against its device list. Per `./scripts/env.example.sh`, the value is matched against `all_microphones(include_loopback=True)`, for example "BlackHole 2ch" on macOS.
  - If it is empty or unset, the device is `get_microphone(id=<name of soundcard.default_speaker()>, include_loopback=True)`. On Windows this is the WASAPI loopback of the default output device.
  - macOS has no native loopback, so `LOOPBACK_DEVICE` must name a virtual device such as BlackHole.
- **Logging and errors:** the chosen device is logged at INFO as "capturing loopback from: <name>". The function catches nothing, so a lookup failure is raised to the caller. `run_live` in `./client/pipeline.py` calls it once when the live session is set up, before the worker threads start.
- `LOOPBACK_DEVICE` is the only environment variable these two files read. Every other constant in this section is fixed in code and has no override.

### Capture loop (in the pipeline's capture worker)

The recording loop lives in `_capture_worker` inside `./client/pipeline.py`. It is the only thread that drives `LiveVAD`.

1. **Construction.** The worker builds `LiveVAD(audio_wall_fn=..., asr_idle=asr_idle.is_set)` on the capture thread.
   - Construction imports `torch` and `silero_vad` and loads Silero with `load_silero_vad(onnx=True)`.
   - It starts the recovery sidecar thread.
   - It stores the instance in a one-element shared list, `vad_ref`, so the ASR worker can later call `request_splice`.
2. **Recorder.** The worker opens `mic.recorder(samplerate=16000, channels=1)`.
   - The project does no resampling or downmixing of its own. It asks SoundCard for 16 kHz mono and SoundCard (with the OS audio engine) does the conversion.
   - On Windows, SoundCard's WASAPI client is initialised with the auto-convert-PCM and default-quality sample-rate-conversion stream flags.
3. **Read loop.** While the pipeline's `stop_event` is clear, the worker:
   - calls `recorder.record(numframes=512)`, which blocks until exactly 512 frames are available and buffers any surplus;
   - flattens the result to one dimension and casts it to float32;
   - feeds it to `vad.feed(chunk)`;
   - hands each returned event to the pipeline's ASR enqueue path.
   The pipeline's clock anchoring and utterance-start latching happen here too; they belong to the pipeline section.
4. **Failure and shutdown.**
   - Any exception in the loop is logged as "capture worker died - shutting down pipeline".
   - In every case, the `finally` block sets `stop_event` and calls `vad.close()`.
   - `close()` is idempotent. It sets the recovery stop flag, posts a "stop" message to wake the sidecar's blocking read, and joins the sidecar thread with a 2 s timeout. The sidecar is a daemon thread.

The CPU cost of each `feed` call is kept off the 32 ms budget on purpose (see the recovery sidecar). If capture blocks, the WASAPI loopback ring buffer overflows, and the audio clock falls permanently behind the wall clock.

### Shared live constants defined in `./client/capture.py`

| Constant | Default | Meaning / consumer |
|---|---|---|
| `LIVE_SAMPLE_RATE` | 16000 | Live sample rate (Hz). |
| `LIVE_VAD_CHUNK_FRAMES` | 512 | Samples per chunk (32 ms). |
| `LIVE_CAPTURE_TICK_FRAMES` | 512 | Unused (see above). |
| `LIVE_PROVISIONAL_MIN_INTERVAL_SECONDS` | 0.1 | Minimum spacing between provisional events (see "Provisional emission"). |
| `LIVE_MIN_SILENCE_MS` | 400 | Silero `min_silence_duration_ms`: the silence that finalises a segment. Lower values split more readily on phrase-level pauses (fillers, breaths), giving shorter, lower-latency lines. Too low cuts mid-thought before a closing particle lands. |
| `LIVE_MAX_SEGMENT_SECONDS` | 16.0 | Hard cap on an open segment. Past it the segment is force-flushed, possibly mid-word. The pipeline also treats any final whose duration is at least this value as a force-flush. |
| `LIVE_SPLIT_TARGET_SECONDS` | 5.0 | Early-split target, and also the minimum head length a split may leave. Mirrors file mode's chunk minimum (`DEFAULT_CHUNK_MIN_SECONDS` in `./client/chunking.py`). Far below it, ASR lacks context and hallucinates; far above it, one bad transcription spoils a long stretch. |
| `LIVE_SPLIT_MIN_GAP_MS` | 200 | Minimum gap between webrtcvad spans for the gap to count as a split seam. |
| `LIVE_SPLIT_QUIET_WINDOW_MS` | 20 | Window size for the energy quiet-window pass. |
| `LIVE_SPLIT_QUIET_EDGE_MARGIN` | 0.2 | Fraction of energy windows excluded from the scan at the trailing end. |
| `LIVE_SPLIT_QUIET_MIN_WINDOWS` | 3 | Minimum number of windows needed before an energy cut is tried. |
| `LIVE_SPLIT_QUIET_MAX_RATIO` | 0.5 | A window counts as a trough only if its energy is at most this fraction of the median window energy. |
| `LIVE_LAG_TOLERANCE_SECONDS` | 24.0 | Pipeline only: a queued provisional older than this is dropped for a fresher item. Also the per-call timeout for live ASR and LLM requests. |
| `LIVE_PROVISIONAL_BACKOFF_SECONDS` | 0.3 (that is, 3 × `LIVE_PROVISIONAL_MIN_INTERVAL_SECONDS`) | Pipeline only: a provisional queued longer than this for the same open segment is collapsed into the newer provisional, in both the ASR and the translate enqueue paths. Defined relative to the interval, so changing the interval keeps the policy. |
| `PEAK_NORMALIZE_MAX_DB` | 20.0 | Default gain cap of `peak_normalize`. This cap applies to every VAD pass. |
| `LIVE_ASR_PEAK_NORMALIZE_MAX_DB` | 40.0 | Gain cap the pipeline (`_transcribe_one`) uses when it normalises the assembled live segment before ASR. It is higher so quiet speech reaches the model near full scale. Segments exist only after VAD has found speech, so the noise-floor risk does not affect which audio is sent. |

### Audio helpers

#### `peak_normalize(pcm, max_db=PEAK_NORMALIZE_MAX_DB)`

Takes float32 mono PCM. Returns the normalised PCM and the gain applied in dB.

- **Empty input, or peak of zero:** the input is returned unchanged with 0 dB.
- **Gain:** the target peak is 0.99, which leaves headroom against int16 clipping after encoding. The linear gain is the smaller of `0.99 / peak` and `10^(max_db/20)`. That is at most 10× at 20 dB and 100× at 40 dB.
- **Never attenuates:** if the gain is 1.0 or less, the input is returned unchanged with 0 dB.
- **Otherwise:** the output is `pcm × gain`, clipped to ±1.0 and cast to float32. The reported gain is `20·log10(gain)`.
- **No noise-floor gate:** silence and static are boosted up to the cap too. This gives the VAD passes a consistent loudness floor. The cap is the only thing that stops noise from being amplified without bound.

#### `encode_wav(pcm_float32, sample_rate=16000)`

1. Clip the input to ±1.0.
2. Multiply by 32767 and cast to int16 (the cast truncates).
3. Write a standard mono, 16-bit WAV container at `sample_rate` using Python's `wave` module, and return the bytes.

### `SegmentEvent`

An immutable (frozen) record with these fields:

- `pcm`: float32 mono 16 kHz audio for the segment.
- `start`, `end`: seconds on the `LiveVAD` time base.
- `final`: `True` means immutable history; `False` means a preview that a later provisional or the final will replace.
- `spliceable`: default `False`. It is `True` only on a primary-driven force-flush final whose PCM was stashed for splice carryover (see "Force-flush carryover").
  - The pipeline may hold back a trailing entry for `request_splice` only when this flag is set.
  - A recovery-driven force-flush does not stash, so a splice request after it would be dropped and the held entry lost. The flag prevents this (issue #37).

How `pcm` relates to `start` and `end`:

- `start` is the segment's open sample. On a primary speech start, that sample is `SPEECH_PAD_MS` (30 ms) earlier than the first PCM sample held, unless clamped at 0. The 30 ms pad is a timestamp adjustment only; no PCM backs it.
- For finals closed by Silero or by the recovery VAD, `pcm` holds everything accumulated up to the end of the current chunk. It is not trimmed to `end`.
  - On a Silero close, `end` is 32 samples (2 ms) before the end of the current chunk.
  - On a recovery close, `end` can be earlier than the end of the current chunk.
- For early-split heads, `pcm` ends exactly at `end`.
- For provisionals, `end` is the end of the current chunk.

### `LiveVAD` construction and primary VAD parameters

The primary VAD is Silero `VADIterator` running on the ONNX model, with:

- `threshold` = `VAD_THRESHOLD` = 0.5. Speech starts when the probability is at least 0.5. Silero's own end condition is a probability below threshold − 0.15 = 0.35.
- `sampling_rate` = 16000.
- `min_silence_duration_ms` = `LIVE_MIN_SILENCE_MS` = 400.
- `speech_pad_ms` = `SPEECH_PAD_MS` = 30. Pad in samples (`_pad_samples`) = 480.

Derived sample counts:

| Quantity | Samples |
|---|---|
| Pre-roll (`PRESPEECH_PAD_SECONDS` = 1.0 s) | 16000 |
| Hard cap | 256000 |
| Provisional interval | 1600 |
| Idle reset (`PRIMARY_IDLE_RESET_SECONDS` = 1.5 s) | 24000 |
| Split target | 80000 |
| Split minimum gap | 3200 |
| Split scan interval (`SPLIT_SCAN_INTERVAL_SECONDS` = 0.5 s) | 8000 |
| Silence-ring cap (`RECOVERY_MAX_SECONDS` = 30 s) | 480000 |

Optional constructor arguments:

- `audio_wall_fn(seconds) -> str` formats audio-clock offsets in debug log lines. The default is `"{s:.2f}s"`.
- `asr_idle() -> bool` reports whether the ASR worker is free. The default always returns `True`, which gives a plain fixed-interval provisional cadence for tests and standalone use.
  - In the pipeline it is a `threading.Event`. It starts set. The ASR worker clears it while a job is transcribing and sets it again in a `finally` block.

State held:

- Open segment: start sample and a list of PCM chunks.
- Last provisional sample.
- Last split-scan sample.
- Last "fresh" sample for the idle reset.
- A lazily built webrtcvad instance for the split scan.
- The force-flush stash (PCM plus start sample).
- The splice request queue.
- The `_open_via_recovery` flag.
- The capture-side silence ring and its start sample.
- The recovery in/out queues, stop event, generation counter and sidecar thread.

### Per-chunk algorithm (`LiveVAD.feed`)

Each call takes one 512-sample float32 chunk and returns a list of zero or more events. Steps run in this order, and several steps return early.

1. **Apply a pending splice** (`_apply_pending_splice`). See "Force-flush carryover".
2. **Run Silero.** Compute `chunk_start_sample` (the current counter) and `chunk_end_sample` (counter + 512). Run the chunk through `VADIterator` with `return_seconds=False`. Advance the counter.
3. **Route the audio.**
   - If a segment is open, append the chunk to the open PCM. If recovery owns the segment, also post `("chunk", chunk_start_sample, chunk)` to the recovery sidecar.
   - If no segment is open, push the chunk onto the silence ring and post it to the sidecar.
4. **Primary start.** If Silero reports `start` and no segment is open:
   - Build pre-roll from the silence ring (see "Pre-roll").
   - Set the open start to `max(0, preroll_start − 480)`, where `preroll_start` is `chunk_start_sample − preroll_samples`. The value Silero reports is ignored.
   - Seed the open PCM with the pre-roll followed by the current chunk.
   - Set the last-provisional marker to the open start.
   - Purge silence at `chunk_end_sample` (see "Silence ring, purges and generations").
   - Return with no events.
   - A Silero `start` while a segment is already open is ignored, and processing continues.
5. **Primary end.** If Silero reports `end`, a segment is open, and the primary owns it:
   - Finalise at `chunk_end_sample + 480 − 512`, that is, the chunk end minus 32 samples. This mirrors Silero's own formula, but is measured from the current chunk rather than from Silero's first-silence sample. The segment therefore includes the roughly 400 ms of confirming silence.
   - Return the final.
   - A Silero `end` while recovery owns the segment, or while no segment is open, is ignored.
6. **No segment open.**
   - Poll the sidecar for onset hits (`_consume_recovery_hits`). An accepted hit opens a recovery-owned segment.
   - If still no segment is open and at least 24000 samples (1.5 s) have passed since the last fresh sample, call `VADIterator.reset_states()` and set the fresh sample to `chunk_end_sample`.
   - Return. Any accepted hit produces no event in this chunk.
7. **Recovery-owned segment.** Poll the sidecar for an end advisory (`_consume_recovery_end`). If one is accepted, finalise at that sample and return the final. Control then returns to the primary VAD; the segment is not re-opened.
8. **Early split** (primary-owned segments only). Run the scan if all of these hold:
   - the open length (`chunk_end_sample − open start`) is at least 80000 samples;
   - at least 8000 samples have passed since the last split scan.

   Then:
   - Record the scan position. This happens whether or not a seam is found.
   - Run `_scan_split_point`. If it returns a seam:
     - partition the open PCM at the seam (`_split_open_pcm_at`, which cuts the chunk that straddles the seam so no sample is duplicated or lost);
     - finalise the head at the seam;
     - re-open the segment at the seam with the tail as its PCM;
     - set the last-provisional marker to the seam;
     - return the final. It is not spliceable and nothing is stashed: the cut lands in a real gap and the tail is kept, so nothing needs splicing.
   - The open length counts any pre-roll and splice back-dating, because it is measured from the open start.
9. **Hard cap.** If the open length is at least 256000 samples (16 s):
   - **Primary-owned segment.**
     - If the open PCM is non-empty, stash its concatenation and the open start as the force-flush stash.
     - Finalise at `chunk_end_sample`, with `spliceable` equal to whether the stash was written.
     - Re-open at once at `chunk_end_sample` with empty PCM and the last-provisional marker at that sample. Silero is still in its triggered state, so the next chunks keep accumulating toward the next final.
   - **Recovery-owned segment.**
     - Finalise at `chunk_end_sample`. Nothing is stashed and `spliceable` is `False`.
     - Do not re-open. This prevents a loop where a quiet noise floor re-opens a segment every 16 s and keeps feeding silence to ASR. If quiet speech continues, recovery catches it on a later pass.
   - Return the final.
   - Within one chunk the early split is checked first, so a seam found on the chunk where the cap would fire wins over the cap.
10. **Provisional.** If at least 1600 samples have passed since the last-provisional marker and `asr_idle()` is true:
    - set the marker to `chunk_end_sample`;
    - emit a non-final event carrying the concatenation of all open PCM, `start` = open start and `end` = `chunk_end_sample`.

    This also applies to recovery-owned segments.

### Provisional emission (cadence)

- **The interval is a minimum spacing, not a fixed tick.** A provisional fires only when the 0.1 s interval has elapsed and ASR is idle.
  - When ASR keeps up, the cadence is the interval rounded up to whole chunks: 4 chunks, or 128 ms.
  - When ASR is slower, the marker does not advance on busy chunks. The first chunk after ASR frees up therefore emits at once, covering all audio accumulated meanwhile, from the open start up to the current chunk, at most the 16 s cap.
- **Purpose:** a slow backend never has provisionals queued on top of the one in flight.
- **First provisional:** after a primary start with pre-roll, the marker sits at the back-dated open start. The first provisional can therefore fire on the very next chunk.
- **Every provisional covers the whole open segment.** A newer provisional for the same `start` always contains an older one. The pipeline relies on this when it collapses stale provisionals.

### Pre-roll on primary start

- **Why:** Silero's threshold-crossing chunk often lands a beat after the real word onset. Without pre-roll, ASR would hear a clipped first syllable.
- **Selection:** walk the silence ring backwards, excluding its last entry, which is the threshold-crossing chunk just pushed. Prepend chunks until at least 16000 samples (1.0 s) are collected. Trim the oldest collected chunk from its front so the total is exactly 16000 samples, or less if the ring is shorter.
- **Effect on timestamps:** the open start moves back by the pre-roll length, plus the 30 ms pad (as a timestamp only).
- **No overlap with earlier audio:** the ring is purged at every VAD finding, so it holds only audio captured since the last segment closed. Pre-roll can never reach back into audio already sent to ASR.

### Silence ring, purges and generations

**Silence ring** (`_push_silence_chunk`):

- It lives on the capture thread and holds the raw chunks received while no segment is open.
- When the first chunk enters an empty ring, its start sample becomes the ring's start.
- When the total exceeds 480000 samples (30 s), whole chunks are dropped from the front, always keeping at least one, and the ring's start sample advances.
- It exists only to supply pre-roll, which needs synchronous access on the capture thread.

**Purge** (`_purge_silence(sample)`) is called at every VAD finding:

- a primary start;
- every flush: Silero end, early split, force-flush, recovery end;
- every accepted recovery hit.

A purge:

1. empties the silence ring and sets its start sample;
2. sets the last fresh sample, which counts as freshening the primary for the idle reset;
3. increments `_recovery_gen`;
4. posts `("purge", sample, gen)` to the sidecar.

**Generation guard:**

- The sidecar stamps each result it posts with the generation of the last purge it has processed.
- Capture accepts a result only if its stamp equals the current `_recovery_gen`.
- So any result decided before a VAD finding that has since happened is dropped as stale. In particular, a late hit cannot re-open a segment after a primary boundary.

### Primary VAD state resets

Silero is a stateful RNN. Sustained background (a faint noise floor, and especially music or crowd noise) conditions its hidden state and suppresses speech probabilities for anything quieter than that background. The code comments record a measurement: speech scoring about 0.74 on fresh state scored about 0.02 after 20 s of noise. `reset_states()` is called in two places, and never while a segment is open:

- **Idle refresh.**
  - Fires when no segment is open and the last fresh sample is at least 1.5 s behind the cursor. In continuous silence it therefore repeats about every 1.5 s.
  - It is not a VAD finding: it neither purges the silence ring nor bumps the generation, and the recovery accumulator keeps its window.
  - A reset can wipe a probability ramp that has not yet crossed threshold. The comments accept this: the stateless recovery pass catches such speech about 1.5 s later, so the worst case is added latency rather than a lost utterance.
- **Close of a recovery-owned segment.**
  - In `_flush`, if recovery owned the segment being finalised, the primary is reset at that boundary. Its state was conditioned by the very noise that hid the speech, and it may have been left in its triggered state while its events were ignored.
  - Fresh state at the next onset detects far better. The comments record that letting the primary pick up mid-utterance on noise-conditioned state was measured as ineffective.

The time base is unaffected by resets, because Silero's sample counter is never read.

### Recovery VAD (webrtcvad sidecar)

**Purpose and detector.** Recovery is a second-chance onset detector for quiet speech the primary missed.

- It uses webrtcvad (energy/GMM, per-frame, model-free) rather than Silero, favouring recall.
- Plain webrtcvad cannot see quiet speech because it is energy-based. Each pass therefore peak-normalises its window first, with the default 20 dB cap. The downside is that music and broadband noise read as speech more readily.
- Aggressiveness is `RECOVERY_WEBRTCVAD_AGGRESSIVENESS` = 3, the strictest. webrtcvad cannot reject music or crowd noise at any setting, but mode 3 trims the junk segments opened over singing or cheering, and real speech still passes easily. Catching speech the primary misses mainly relies on the idle refresh keeping the primary fresh, not on recovery sensitivity.

**Threading.**

- The sidecar runs on a daemon thread named "LiveVAD-recovery".
- Each pass rescans its whole accumulator, so the cost grows with window length and must stay off the capture thread.
- Capture only posts messages to the in-queue and does a non-blocking poll of the out-queue.
- Messages capture posts: `("chunk", start_sample, pcm)`, `("purge", sample, gen)`, `("open", gen, start_sample)`, `("stop", 0, None)`.
- Messages the sidecar posts: `("hit", gen, (start_sample, raw_pcm, gain_db))` and `("end", gen, end_sample)`.

**Sidecar loop**, repeated until the stop flag is set:

1. Block on the in-queue for up to `RECOVERY_PASS_INTERVAL_SECONDS` (0.5 s).
2. If a message arrived, apply it, then drain and apply every other queued message without waiting. This keeps the buffer aligned with the latest generation and mode before a pass. Otherwise a "purge, open, chunks" sequence could get an onset-mode pass run over post-open audio. A "stop" message ends the thread.
3. Skip the pass if less than 0.5 s of wall-clock time (monotonic) has passed since the last pass, or if the buffer holds fewer than `RECOVERY_MIN_SECONDS` × 16000 = 16000 samples.
4. Otherwise, record the pass time, then:
   - concatenate the buffer;
   - peak-normalise it (cap 20 dB);
   - run `webrtcvad_speech_timestamps`. An exception from the pass is logged ("recovery: VAD pass failed") and the pass is skipped.

**Message handling.**

- **purge:** clears the buffer, sets the buffer start to the given sample, adopts the given generation, and switches to watch-onset mode.
- **open:** honoured only if its generation equals the sidecar's adopted generation. It clears the buffer, sets the buffer start to the segment's onset, and switches to watch-end mode.
- **chunk:** if the buffer is empty, the buffer start becomes the chunk's start sample. The chunk is then appended.
  - Because "open" leaves the buffer empty, the first post-open chunk overwrites the onset start. The watch-end buffer therefore covers only audio captured after capture accepted the hit, not the hit's pre-roll or detected speech.
- The sidecar's buffer has no size limit of its own. The 30 s slide applies only to the capture-side silence ring. The sidecar buffer is emptied only by a purge or an open. In a long stretch with no VAD finding (idle refreshes do not purge), it keeps growing, and each 0.5 s pass rescans all of it.

**Watch-onset mode** (the default after every purge):

1. If the pass found any speech span, take the first span's start, as a local offset.
2. Back it off by 16000 samples (1.0 s) of pre-roll, clamped at the buffer start. Clamping is enough to avoid overlap, because the buffer was emptied at the last VAD finding.
3. Post a hit carrying:
   - the absolute onset, which is the buffer start plus the clamped offset;
   - the raw, un-normalised PCM from that offset to the end of the buffer;
   - the normalisation gain.

Passes continue every 0.5 s, and may post more hits, until capture's purge for the accepted hit arrives.

**Hit acceptance on capture** (`_consume_recovery_hits`, called only while no segment is open):

1. Drain the out-queue, discarding non-hit messages and any message whose generation is stale. Keep the most recent valid hit.
2. If one remains:
   - open a segment at its absolute onset, with its raw PCM as the open PCM and the last-provisional marker at the onset;
   - mark the segment recovery-owned;
   - log at debug, including the gain;
   - purge at `chunk_end_sample`, which bumps the generation;
   - post `("open", new_gen, onset)` so the sidecar switches to end-watching for this segment.

The hit's PCM runs only to the end of the sidecar buffer at the time of its pass. Chunks captured after that pass and before acceptance were pushed to the silence ring, and that ring is then purged. The code does not add them to the open PCM, so the segment's PCM can be shorter than its span from `start`, with a gap of at least one chunk just before the acceptance point.

**Watch-end mode** (while a recovery-owned segment is open):

1. Each pass takes the end of the last detected speech span as `last_speech_end`, or 0 if there is no speech in the buffer.
2. The trailing silence is the buffer length minus `last_speech_end`.
3. If the trailing silence is at least `RECOVERY_END_SILENCE_MS` (= `LIVE_MIN_SILENCE_MS` = 400 ms, 6400 samples), post `("end", gen, buffer_start + min(buffer_length, last_speech_end + 480))`. The +480 is the 30 ms pad, mirroring the primary's trailing pad.
4. Without this advisory, a recovery-owned segment could close only by force-flush. The primary never fires `end` for it, because the primary is not triggered and its events are ignored anyway.
5. Because a pass needs at least 1.0 s of buffer, an end can be reported no earlier than about 1 s of post-acceptance audio.

**End acceptance on capture** (`_consume_recovery_end`, called only while the open segment is recovery-owned):

1. Drain the out-queue, discarding non-end messages and stale generations, and keep the latest end sample.
2. Ignore it if it is at or before the open start.
3. Otherwise clamp it to `chunk_end_sample` and finalise there.
4. The `_flush` call resets the primary and clears the recovery-owned flag.
5. Its purge returns the sidecar to watch-onset mode.

**Ownership rule.** A recovery-owned segment runs on the recovery VAD alone from start to end.

- Primary start and end events are ignored while it is open.
- It is never early-split.
- It closes only on the recovery end advisory or the 16 s cap, and it is never auto re-opened.

#### `webrtcvad_speech_timestamps(window, vad, sample_rate=16000, frame_ms=30, padding_ms=300)`

Turns float32 PCM into a list of speech spans, given as local sample offsets (start and end). It is the standard py-webrtcvad "vad_collector" hysteresis, adapted to return timestamps.

- **Frames.** Frames are `RECOVERY_WEBRTCVAD_FRAME_MS` = 30 ms, 480 samples. This is the largest frame size webrtcvad accepts, so it needs the fewest calls. The PCM is clipped to ±1 and scaled to int16. A partial last frame is skipped, because `is_speech` rejects short frames.
- **Ring.** A ring of the last `padding_ms / frame_ms` verdicts holds 10 entries with the default `RECOVERY_WEBRTCVAD_PADDING_MS` = 300.
- **Opening a span.** While not triggered, a span opens when more than 90% of the full ring length is voiced. With a ring of 10 that means all 10 recent frames. The span start is back-dated to the frame at the head of the ring. The ring is then cleared.
- **Closing a span.** While triggered, each voiced frame moves `last_voiced_end` to that frame's end. The span closes when more than 90% of the ring is unvoiced, again all 10 frames. Its end is the last voiced frame, not the frame where it de-triggered, so spans do not trail about 300 ms of silence. The ring is then cleared.
- **Open span at the buffer end.** It is returned with its current last-voiced edge.
- **Consequence:** two consecutive spans are always separated by at least about 300 ms, because ten unvoiced frames are needed to close a span.

### Early-split fallback (`_scan_split_point`)

**Why it exists.** Silero finalises only after 400 ms of silence. A continuous talker who never pauses that long would be held until the 16 s hard cap, which chops mid-word. The fallback runs only on a primary-owned segment that has passed the 5 s target on a chunk where Silero did not close it. Silero's own close always takes precedence.

**Where and how often it runs.**

- It runs inline on the capture thread, because the audio is already in the open PCM.
- It is paced to one scan per 0.5 s of audio: the last-scan sample is set before each scan and moved to the boundary on every flush.
- It returns an absolute sample, or nothing. If it finds nothing, the hard cap still applies.

**Head rule.** A seam is accepted only if the finalised head, from the open start to the seam, is at least 5 s, measured as a local offset of at least 80000 samples from the first PCM sample. The earliest qualifying seam is taken, not the widest or quietest, so heads land just above the target instead of drifting toward the cap. A seam earlier than the target is ignored even if it is the cleanest pause, and a later scan retries. Only interior seams, with speech on both sides, are candidates. Trailing silence is end-of-speech and is left for Silero to finalise.

**Pass 1: gaps between webrtcvad spans.**

1. Create the webrtcvad instance on first use, at aggressiveness 3.
2. Peak-normalise the whole open PCM (20 dB cap) and run `webrtcvad_speech_timestamps`. An exception is logged ("split scan: webrtcvad pass failed") and treated as no spans.
3. For each pair of consecutive spans, in order:
   - skip the pair if the gap is under 3200 samples (200 ms);
   - take the gap's midpoint; skip it if the midpoint is under 80000;
   - otherwise, if `open_start + midpoint` lies strictly between the open start and the current chunk end, return it.

Because of the 300 ms hysteresis, every gap between returned spans is already at least about 300 ms, so the 200 ms floor does not filter anything in practice. The code comments say webrtcvad resolves gaps only from about 500 ms up; briefer dips fall through to pass 2.

**Pass 2: energy quiet-window.** This runs on the raw, un-normalised open PCM, looking for true amplitude troughs rather than VAD verdicts.

1. The window size is 320 samples (20 ms). Count the whole windows. Return nothing if there are fewer than 3.
2. Compute each window's mean absolute amplitude, and the median of these over all windows of the open segment. Return nothing if the median is 0 or less.
3. The first candidate window is `ceil((80000 − 160) / 320)` = 250, so a window's centre is at or past the target.
4. The scan stops before `n_windows − floor(n_windows × 0.2)`. Only this trailing margin is excluded; despite the constant's comment, the head end is not trimmed. As a result, pass 2 can find nothing until the open segment holds more than about 312 windows (about 6.25 s).
5. Return the centre of the first window, `(w + 0.5) × 320`, whose energy is at most 0.5 × the median, provided the absolute cut lies strictly inside the open segment.
6. The ratio gate makes truly gapless speech fall through to the 16 s cap rather than being cut at an arbitrary least-loud point on every scan. File mode's energy seam (`_energy_seam` in `./client/vad.py`) has no such gate, because it runs only when a cut is mandatory.

**Logging.** Hits are logged at debug as "early-split (webrtcvad)" with the gap, head length and cut time, or as "early-split (energy)" with the head length, cut time, window energy and median.

### Finalisation (`_flush`)

Called with an end sample.

1. Build the event's PCM from all open PCM, or an empty float32 array if there is none.
2. Log at debug "segment finalised [start-end] dur=…". If `end − start` is at least the 16 s cap, append " (force-flush: exceeded MAX_SEGMENT_SECONDS)".
3. Build the event: `start` = open start / 16000, `end` = end sample / 16000, plus the given `final` and `spliceable` values.
4. If recovery owned the segment, call `VADIterator.reset_states()`.
5. Clear the open state: no open start, empty PCM, last-provisional marker at 0, last-split-scan marker at the end sample, recovery-owned flag off.
6. Purge at the end sample, so that silence-since-finding restarts there and the just-finalised speech's tail does not fire again.
7. Callers that re-open (early split, primary force-flush) set the new open state after `_flush` returns.

### Force-flush carryover (splice)

**What it is for.** A primary-driven force-flush chops mid-word. The pipeline therefore holds back the trailing ASR entry of such a final and asks the VAD to carry that entry's audio into the utterance that is now open, once ASR has given the entry's exact start. This needs no fixed back-off and adds no duplicate audio.

**Stash.**

- It is one slot: the full PCM and absolute start sample of the last primary-driven force-flushed segment.
- Each such flush overwrites it.
- A successful splice clears it.
- Other kinds of flush leave it untouched.

**Request.**

- `request_splice(absolute_start_sample)` is called from the ASR worker thread.
- It only puts the integer on a thread-safe queue, so it never blocks.
- The request is applied at the start of the next `feed`. Only the capture thread ever changes the open-segment state, so no lock is needed.

**Applying a request** (`_apply_pending_splice`):

1. Drain the queue and keep only the newest request.
2. Drop it silently if any of these is true:
   - no segment is open;
   - the stash is empty;
   - the requested start lies outside the stash range (stash start up to stash start + stash length);
   - the requested start is at or past the current open start. This guards against a stale request arriving after the VAD has moved on.
3. Otherwise:
   - take the stash from `requested − stash_start` to its end;
   - prepend that slice to the open PCM, which may still be empty if no chunk has arrived since the flush;
   - move the open start back to the requested sample;
   - set the last-provisional marker to the smaller of its current value and the requested sample;
   - log at debug "force-flush carryover: spliced …s";
   - clear the stash.
4. A failed splice is a degraded path: the held entry stays dropped. Because the pipeline holds an entry only when `spliceable` is set, a failure is a rare race rather than the guaranteed loss described in issue #37.
5. Stash indices are taken relative to the recorded open start. When that start includes the 30 ms speech pad, which has no PCM behind it, a carried slice lines up with its timestamps only to within that pad.

### Logging summary

- Logger `subsvibe.capture`: INFO for the chosen device.
- Logger `subsvibe.live_vad`, at DEBUG:
  - segment finalised, tagged when it was a force-flush;
  - early-split, webrtcvad or energy;
  - recovery hit ("recovery: missed speech at [..] in ±x.xdB normalised window");
  - splice carryover.
- Exceptions are logged for failed recovery passes and failed split-scan webrtcvad passes. These failures never propagate.


## Live pipeline, renderer and ASR prompt history

Scope: `./client/pipeline.py` (the `live_capture` entry point and its worker threads), `./client/render.py` (the `LiveRenderer` terminal UI) and `./client/history.py` (prompt-history helpers shared with file mode). Interfaces consumed from `./client/capture.py`, `./client/live_vad.py`, `./client/transcribe.py`, `./client/llm.py`, `./utils/romanize.py` and `./utils/language.py` are described only as far as this layer relies on them.

### Overview and model

Live mode is "commit-on-silence". The capture/VAD stage turns loopback audio into `SegmentEvent`s for one open utterance at a time: zero or more *provisional* events (in-progress previews covering the utterance from its open position to "now") followed by exactly one *final* event (immutable, emitted when VAD confirms silence, when an early split seam is found, or on force-flush at `LIVE_MAX_SEGMENT_SECONDS`). Each event becomes one ASR job. The ASR result is carved into timed *entries*; completed entries are *committed* (permanent subtitle lines) and the trailing, still-unstable part is shown as an in-place *tail preview*. With translation on, committed lines go through a batched, streamed LLM correction+translation call and previews through a single-utterance translation call. Display is a `rich.live` region (held committed blocks plus one provisional block) with committed blocks scrolling into terminal scrollback.

Nothing is written to disk by the live pipeline: there is no SRT or transcript file in live mode. The only persistent record is terminal scrollback (stderr) and, if `--log-file` is given, log lines (committed text appears there only at DEBUG level, via the emit/commit debug logs).

### Entry point: `live_capture`

Called by `./client/client.py` for `--live`, after the session has been synced with the server (`sync_backend_with_server`) and the hybrid routes configured. Parameters and their CLI sources:

| Parameter | Source / default | Meaning |
|---|---|---|
| `asr_client` | session OpenAI client (`TRANSCRIPT_BASE_URL`, or `LLM_BASE_URL` with `--llm-asr`) | Rewrapped with `max_retries=0` (see below). |
| `asr_base_url` | same | Used only in the "could not connect" error log. |
| `model` | server's current model, or `--model` | Sent on every ASR request (overridden per request by the commit route). |
| `language` | `--language` (None = auto-detect) | Sent to ASR; picks romanizer, tail joiner, ja romaji corrector. |
| `prompt` | `--prompt` | Static ASR prompt prefix. |
| `history` | `--history N`, default 0 | ASR prompt history count cap; also the translator's count target. |
| `history_seconds` | `--history-seconds T`; client default 3.0 (0 disables) | ASR prompt history time window; translator time window when `--translate-history-seconds` is unset. |
| `translate_target` | `--translate [TARGET]`, bare = "English", None = off | Enables the translate worker. |
| `translate_prompt` | `--translate-prompt` / `--translate-prompt-file` | Extra system-prompt context for the translator. |
| `translate_system` | `--translate-system-prompt` | Full translator system-prompt replacement. |
| `translate_history_seconds` | `--translate-history-seconds`; client sets 120.0 when `--translate` is on and the flag is absent | Translator time window override (None = inherit `history_seconds`). |
| `translate_history_multiplier` | `--translate-history-multiplier`; None → `TRANSLATE_HISTORY_LEN_UPPER_BOUND_MULTIPLIER` (2) | Sawtooth growth factor for translator history. |
| `translate_temperature` | `--translate-temperature`, default 0 | LLM sampling temperature for all translation calls. |
| `romanize` | `--romanize/--no-romanize`; default on for CJK (`ja`, `zh`, `ko`, `yue`), off otherwise | Enables the romanization line. |
| `theme` | `--theme dark|light`, default dark | Renderer palette. |
| `commit_route` | `resolve_commit_route(...)` from `--commit-backend`/`--commit-model` or `LIVE_COMMIT_ASR_*`; None = single route | Hybrid live: ASR route for finals. |

Setup steps, in order:

1. `hybrid` = `commit_route is not None`.
2. Resolve the loopback device (`get_loopback_mic`; honours `LOOPBACK_DEVICE`, else the default speaker's loopback).
3. Build the romanizer: `make_romanizer(language)` when `romanize` is on, else None. Backend by language: `ja` → cutlet, `zh` → pypinyin, `ko` → korean-romanizer, anything else including auto-detect → anyascii. The romanizer returns "" for empty or pure-ASCII input, never raises, and is serialised for thread safety. It is display-only: its output never feeds the ASR prompt or the LLM.
4. Pick the async romaji corrector: `romanize_ja_fix` only when romanization is on, a romanizer exists, and `to_iso_code(language) == "ja"`. Every other language (including auto-detect) has no corrector and never makes an LLM call for romaji.
5. Rewrap the ASR client with SDK retries disabled. Rationale: by the time a retry would land the audio is stale and the stale-drop logic has already moved on.
6. Create queues, locks, events and clock anchors (below), then enter the `LiveRenderer` context and start the threads.

### Threads, queues and synchronisation

| Thread | Started when | Consumes | Produces |
|---|---|---|---|
| main | always | — | waits on `stop_event`, then runs shutdown |
| capture (`_capture_worker`, daemon) | always | loopback audio | `_Job`s into `asr_q` |
| ASR (`_transcribe_worker`, daemon) | always | `asr_q` | renderer calls (no-translate), or `_Job`s into `translate_q` |
| translate (`_translate_worker`, daemon) | `translate_target` set | `translate_q` | renderer calls |
| romaji (`_romaji_worker`, daemon) | corrector selected (ja + romanize) | `romaji_q` | `settle_held_romaji` renderer calls |

Shared state:

- `asr_q` and `translate_q`: unbounded `queue.Queue`s of `_Job` or the `None` shutdown sentinel.
- `romaji_q`: unbounded queue of `(transcript, draft, key)` tuples or `None`.
- `translate_lock`: guards every drain-and-refill region on `translate_q`. Two threads perform non-atomic drain-all-then-reput operations on it (the ASR thread in `_enqueue_translate_with_backoff`, the translate thread in `_drain_stale`, `_has_pending_tail`, `_take_queued_finals`, `_keep_newest_provisional`); without the lock a final could be reordered behind a provisional or a job lost. The lock only wraps bounded `get_nowait`/`put` loops and is never held across the translate worker's blocking `get()`, so it cannot deadlock. `asr_q` has a single producer and single consumer and needs no lock.
- `stop_event`: set by the capture worker on exit (normal or crash) and by the main thread on shutdown.
- `asr_idle`: an Event set while the ASR worker is idle and cleared for the whole duration of one transcribe cycle. It starts set. `LiveVAD` reads it (passed as `asr_idle=asr_idle.is_set`) to gate provisional emission: a provisional is emitted only when ASR is idle (and `LIVE_PROVISIONAL_MIN_INTERVAL_SECONDS` = 0.1 s has elapsed since the last), so a slow backend never accumulates queued provisionals and the next preview fires the instant ASR frees up.
- `vad_ref`: one-element list holding the `LiveVAD` instance, written once by the capture worker at startup and read by the ASR worker to post splice requests.

#### The `_Job` record

Fields: `event` (the `SegmentEvent`), `enqueued_at` (monotonic time the job was created by capture; used for lag and staleness), `utt_start_mono` (monotonic time corresponding to the audio start of this event or slice; drift-free anchor for the displayed wall-clock label), `transcript` (filled by ASR), `asr_done_at` (monotonic), `meta` (dict; keys used: `asr_elapsed`, `duration` (whole utterance length), `gain_db`, `entries` (ASR entry count of the cycle), `sliced`, `slice_idx`, `parent_start`, `tail`, `content_start`, `translate_elapsed`).

`SegmentEvent` fields relied on: `pcm` (float32 mono 16 kHz covering `[start, end]`), `start`/`end` (seconds of PCM since the first captured chunk), `final`, `spliceable` (true only for a primary-VAD force-flush final whose PCM was stashed for splice carryover).

### Clocks and timestamps

Event times (`ev.start`/`ev.end`) are cumulative sample counts and drift against the system clock (roughly 70–180 ms per hour of crystal drift), so they are never used for displayed wall-clock times or lag. Three anchors exist:

- `(capture_start, capture_start_wall)`: a (monotonic, wall) pair guarded by `_anchor_lock`. Set when the first audio chunk arrives (so WASAPI warm-up and Silero load are excluded) and re-anchored to "now" on the first event of every utterance, which re-absorbs NTP slew or suspend skew once per utterance.
- `_audio_anchor_wall`: wall time pinned at the first chunk and never updated.
- Per-utterance latch `utt_start_mono_by_utt[ev.start]`: on the first event seen for an utterance key, the pair is re-anchored and the latch is set to `now_mono - (ev.end - ev.start)` (the real onset, which also covers recovery-VAD onsets whose backtrack is already in `ev.start`). Later events with the same `ev.start` reuse the latch so the displayed time is bit-stable across provisional refreshes. The entry is removed when that utterance's final is seen.

Formatting helpers:

- `_mono_wall(mono)`: `HH:MM:SS.mmm` = anchor wall + (mono − anchor mono). Used for all UI timestamps.
- `_audio_wall(seconds)`: `HH:MM:SS.mmm` = pinned session-start wall + audio offset. Crystal-drift exposed; used only in log lines (and passed to `LiveVAD` for its logs).
- `_fmt_ts(seconds)`: `MM:SS.mmm` of session audio time (minutes may exceed 59); used only to name the uploaded WAV.

Lag shown on screen is always `monotonic() - job.enqueued_at` (time from the VAD event to the render). Sub-jobs and tails inherit their parent's `enqueued_at`.

### Capture worker

1. Constructs `LiveVAD(audio_wall_fn=_audio_wall, asr_idle=asr_idle.is_set)` and stores it in `vad_ref`.
2. Opens the loopback recorder at `LIVE_SAMPLE_RATE` (16000 Hz), 1 channel, and loops until `stop_event` is set: records `LIVE_VAD_CHUNK_FRAMES` (512) frames, flattens to float32, sets the clock anchors on the first chunk, and feeds the chunk to `vad.feed`.
3. For each event returned: latches/re-anchors the utterance start as above, drops the latch on finals, and pushes a `_Job(event, enqueued_at=now_mono, utt_start_mono=latch)` through `_enqueue_with_backoff`.
4. Any exception is logged ("capture worker died - shutting down pipeline"). In all cases the `finally` sets `stop_event` (which wakes the main thread into shutdown) and calls `vad.close()` (stops the VAD's recovery sidecar thread). The open utterance is not flushed: speech in progress when capture stops never produces a final.

#### `_enqueue_with_backoff` (into `asr_q`)

Secondary backpressure (the primary is the VAD's idle gate). A final is put directly. For a provisional, the queue is drained completely, and every queued item is re-put in order except provisionals for the same utterance (`item.event.start == ev.start`) that have waited longer than `LIVE_PROVISIONAL_BACKOFF_SECONDS` (3 × 0.1 = 0.3 s); the sentinel is re-put where found; then the new job is appended. Dropping these is lossless because a newer provisional for the same open utterance strictly contains the older one's audio. Finals, younger provisionals and provisionals of other utterances are always kept.

### Stale-item dropping (`_drain_stale`)

Applied at the start of each ASR job (on `asr_q`, no lock) and each translate job (on `translate_q`, under `translate_lock`), with `max_age = LIVE_LAG_TOLERANCE_SECONDS` (24.0 s; a constant in `./client/capture.py`, not env-configurable).

- A final in hand is returned untouched: finals are sticky, because a dropped final is a permanent gap in the transcript ("better late than lost").
- For a provisional: while the job in hand is older than `max_age` (by `enqueued_at`), take the next queued item with `get_nowait`; stop if the queue is empty; if it is the sentinel, re-put it and stop; otherwise the held job is dropped and replaced by the newer one; stop as soon as the newer one is a final. The surviving job is processed.
- Optionally reports every dropped job (`dropped_out`), used by the translate worker. Logs a warning with the count and the span jumped to.

Other staleness bounds: every ASR call, translation call and romaji correction uses `LIVE_LAG_TOLERANCE_SECONDS` (24 s) as its request timeout.

### ASR worker

`_transcribe_worker` loops on `asr_q.get()`. On the sentinel it forwards a sentinel to `translate_q` (only when translation is on) and exits. For each job it clears `asr_idle`, runs `_transcribe_one`, and restores `asr_idle` in a `finally`. Any exception from a job is logged with traceback ("asr worker error ... - job dropped") and the worker continues; for open utterances the next provisional re-covers the audio.

#### Per-utterance commit cursor

`committed_until_by_utt[ev.start]` holds the utterance-relative end (seconds) of audio already committed from that utterance. Every cycle sends only the residue after the cursor, so returned text and entries never overlap prior commits (removes cross-cycle duplication by construction; lost acoustic context across the cursor is offset by the prompt history). The entry is removed when the utterance's final is fully handled, on any final failure, and on an empty final.

#### `_transcribe_one` step by step

1. Stale drain (above). Let `ev` be the surviving event and `duration = ev.end - ev.start` (the whole utterance, not the residue).
2. Cursor trim: `committed_until` = cursor (default 0). If positive, `pcm_to_send = ev.pcm[round(committed_until × 16000):]`.
3. Empty final: if the event is final and nothing remains, pop the cursor, discard the renderer slot `(ev.start, "tail")`, and return without an ASR call.
4. Prompt: when ASR history is enabled (`history > 0 or history_seconds > 0`), `select_history(history_buf, count=history, seconds=history_seconds, now=ev.start)`; the selected texts are joined with a single space (for every language) and `compose_prompt(prompt, joined)` produces the static prompt and history joined by a newline (either may be absent; None when both are).
5. Entry intent: `want_segments = duration >= LIVE_ENTRIES_MIN_DURATION or committed_until > 0`, where `LIVE_ENTRIES_MIN_DURATION = LIVE_MAX_SEGMENT_SECONDS / 2` = 8.0 s. Rationale: below this VAD is expected to close the utterance cleanly so one whole-segment entry suffices; above it (or once the cursor has advanced) multiple entries let finished clauses graduate to committed lines mid-utterance. In hybrid mode a provisional always uses `want_segments = False` (preview-only, one whole-tail entry).
6. `tail_start_abs = ev.start + committed_until` (absolute session time of the audio sent).
7. Input cap (defence in depth): if the residue is longer than `max_input_seconds()` (the server-reported cap, default 180 s if never reported), keep only its head up to the cap and log a warning. Normally unreachable because the VAD force-flushes at 16 s.
8. Peak-normalise the residue with `peak_normalize(pcm, LIVE_ASR_PEAK_NORMALIZE_MAX_DB)` (cap 40 dB, target peak 0.99, no gain applied when the peak already reaches the target); record `gain_db`; encode as 16-bit mono 16 kHz WAV.
9. Transcribe with `live_transcribe(asr_client, model, wav, "<MM:SS.mmm>-<MM:SS.mmm>.wav", language, prompt, timeout=24 s, segment_duration=<residue seconds>, want_segments, route)`, where `route` is `commit_route` for finals and None (session backend) for provisionals. The contract relied on: it returns `(text, entries)`, text folded to one line, entries `{start, end, text}` in seconds relative to the audio sent; non-empty text always yields at least one entry (a synthetic `[0, segment_duration]` entry when no timing exists); `want_segments=False` yields exactly one entry.
10. Failure handling:
    - Hybrid finals only: an `APIConnectionError` (which includes `APITimeoutError`) or `APIStatusError` on the commit route logs a warning ("commit ASR timeout/error ... - retrying on the session backend") and retries once with `route=None` (same WAV, prompt, intent and timeout). Rationale: in hybrid mode provisionals never commit, so a lost final would lose the line outright.
    - Any remaining timeout → error log "ASR timeout ... - dropping"; connection error → error log naming `asr_base_url`; status error → error log with status code and message. In each case, if the event is final, the cursor is popped and the tail slot discarded so no stale preview lingers for an utterance that will never commit; then return.
11. Empty text: for a final, pop the cursor and discard the tail slot (most commonly a sub-second tail the server returns nothing for); for a provisional, leave state unchanged. Return.
12. Record `asr_done_at` and replace `job.meta` with `{asr_elapsed, duration, gain_db, entries: len(entries)}`.
13. Force-flush handling:
    - `is_force_flush = ev.final and duration >= LIVE_MAX_SEGMENT_SECONDS` (16.0 s).
    - `can_splice = is_force_flush and ev.spliceable and (len(entries) >= 2 or (len(entries) == 1 and committed_until > 0))`. Not spliceable: a single whole-segment entry at the start of an utterance (no internal boundary to anchor on; splicing would loop forever), or a flush the VAD did not stash PCM for (recovery-driven force-flush; a hold there would lose the entry). Unspliceable force-flushes commit at the chop boundary (possibly mid-word) and log at DEBUG.
    - `anchor_to_hold_start = duration >= LIVE_MAX_SEGMENT_SECONDS`.
14. Split into commits and holds with `_split_entries(ev, entries, hold_last_on_final=can_splice)`:
    - no entries → nothing;
    - final without hold flag → commit all;
    - otherwise one entry → hold it; two or more → commit all but the last, hold the last.
    The trailing entry is held even if it ends with sentence-final punctuation, because entry boundaries are unstable between cycles (the next, longer audio may merge or re-cut them). In hybrid mode a provisional's split is overridden to commit nothing and hold every entry.
15. Debug log of the promotion (kind, entry count, commit/hold counts, each entry's span and first 30 characters).
16. For each committed entry, in order, build a sub-job: a final `SegmentEvent` with `start/end = tail_start_abs + entry.start/end` (sharing the parent PCM), `enqueued_at` and `asr_done_at` from the parent, `utt_start_mono = parent latch + (sub start − ev.start)`, `transcript` = entry text stripped, meta = parent meta plus `sliced=True`, `slice_idx`, `parent_start = ev.start`. If ASR history is enabled and the transcript is non-empty, append `(sub end, transcript)` to `history_buf` and trim it. Without translation the sub-job is committed immediately via `_emit` (no pacing); with translation all sub-jobs of this cycle are queued together through `_enqueue_translate_with_backoff` so the translate worker sends them in one call ("queue-first": the transcript does not appear until its translation is ready; the previous committed line stays on screen meanwhile).
17. Cursor update:
    - commits on a final → pop the cursor;
    - commits on a provisional → new cursor = `committed_until + holds[0].start` when `anchor_to_hold_start` and a hold exists (closes the window where the next cycle could re-cut a boundary this cycle already carved), else `committed_until + commits[-1].end`;
    - no commits on a final → pop the cursor.
18. Splice request (force-flush carryover): when `can_splice`, holds exist and the VAD is known, compute `held_start = tail_start_abs + holds[0].start` and a floor = `tail_start_abs + commits[-1].end` (or `tail_start_abs` if nothing was committed this cycle), both converted to samples (rounded at 16 kHz); `splice_start = max(held_start, floor)`. If `splice_start` is before `ev.end` (in samples), call `LiveVAD.request_splice(splice_start)`: the VAD prepends the range `[splice_start, ev.end)` of the just-flushed PCM to the now-open next utterance, so the dropped, likely mid-word entry is re-transcribed with full context (lossless, no duplication). The floor clamp guarantees the re-fed audio is disjoint from committed audio despite float or aligner drift; even tiny ranges are forwarded because they are prepended to the next utterance's audio, not transcribed alone. The held entry itself is not displayed.
19. Tail preview (provisional with holds only): text = held entries' stripped texts joined with "" when `is_spaceless(language)` (ja, zh, yue, th, lo, my, km) else with a space (auto-detect uses a space). The tail job has event `[ev.start, ev.end]` (provisional), the parent's `utt_start_mono` and `enqueued_at`, meta = parent meta plus `sliced=True`, `tail=True`, `content_start = tail_start_abs + holds[0].start` (session time where the preview's text begins). With translation it is queued via `_enqueue_translate_with_backoff` (rendered only once its translation exists); without, rendered immediately with `_emit_transcript`.
20. No-translate cleanup: when translation is off, something was committed, and either no new tail was produced or the event is final, discard the tail slot `(ev.start, "tail")` immediately. (With translation the translate worker does this after the sub-finals land, to avoid blanking the region during the LLM round-trip.)

#### Hybrid live summary (as seen by the pipeline)

With a commit route: finals go to the commit backend/model (with one fallback retry on the session backend); provisionals stay on the session backend with `want_segments=False`, commit nothing, never advance the cursor and are preview-only. Consequently nothing is committed mid-utterance: a long utterance commits only when the VAD closes it, an early split fires, or the 16 s force-flush cap fires. Because the cursor stays at 0, a hybrid final requests multiple entries only when its duration is at least 8 s.

### Utterance keys

- An utterance is keyed by its `ev.start` (float). The VAD keeps it stable across an utterance's provisionals and resets it between utterances.
- The tail preview uses `(ev.start, "tail")`, a separate namespace, so a committed sub-final whose absolute start equals the utterance start does not collide with the tail slot.
- A committed line's key is its own event start: the sub-final's absolute start, or the reply entry's start for lines produced by `translate_entries`. Keys are used by the renderer to match slots and by the romaji settle to find a held block.

### Translate worker

Runs only with `--translate`. Holds the translation history buffer `buf` of `(start, end, source, translation)` tuples, oldest first, containing committed lines only (provisional output never enters it). Lines that committed without a translation are not added.

#### Translation history window (sawtooth)

- `effective_history_seconds` = `translate_history_seconds` if given, else `history_seconds`. In practice the client sets 120 s whenever `--translate` is on and the flag is absent, so the effective default is a 120 s window; passing `--translate-history-seconds 0` disables the time window.
- Count target: `history` if `--history N > 0`; else None (no count bound) if the time window is positive (so a time-only window really yields its full span rather than capping at 10 lines); else `TRANSLATE_HISTORY_LEN` (10).
- Count ceiling = `max(target, target × multiplier)` (None when the target is None). Time ceiling = `effective_history_seconds × multiplier`. Multiplier default 2; 1 means trim on every commit.
- `_trim_translate_history`, run after each append: if the count exceeds the ceiling, keep only the newest `target` entries; if a time window is set and the span between the newest and oldest entries' *end* times exceeds the time ceiling, drop everything before the first entry whose end is at least `newest end − effective_history_seconds` (always keeping at least the newest entry). Time is measured against the newest entry rather than the clock, so silence never erodes the window.
- The buffer is passed as-is to every call (`_hist_pairs` copies it without windowing). Rationale: append-only growth between trims keeps the prompt prefix byte-identical so the LLM backend reuses its prompt/KV cache; the effective window varies between 1× and N× the configured bound.

#### `_enqueue_translate_with_backoff` (into `translate_q`, from the ASR thread)

Accepts one or more jobs (`new_job, *more`); all are appended consecutively under one lock hold so sibling sub-finals arrive together. Under `translate_lock`:

- A final without `parent_start` is appended directly (in practice every final reaching here is a sliced sub-final and carries `parent_start`).
- Otherwise the queue is drained and re-put in order, except: (a) when the new job is a provisional, queued provisionals for the same `ev.start` older than 0.3 s are dropped (same rule as `asr_q`); (b) when the new job is a sliced sub-final, queued *tail* provisionals whose start equals its `parent_start` are dropped, because their audio overlaps the line about to commit and would otherwise render the same text twice. The sentinel is preserved. Then the new jobs are appended.

#### Per-job processing (`_translate_one`)

1. Stale drain under `translate_lock`, collecting dropped jobs. For every dropped tail provisional whose utterance start differs from the surviving job's, discard its renderer slot `(start, "tail")` — otherwise a tail rendered earlier whose refresher was dropped would stay on screen forever. A dropped tail of the same utterance as the survivor is left (the survivor refreshes it).
2. Final in hand: collect up to `TRANSLATE_BATCH_MAX − 1` (7) more finals queued directly behind it (`_take_queued_finals`: drains under the lock, takes leading finals until the first provisional, sentinel or the limit, re-puts the rest in order), and run `_translate_finals` on the batch of at most 8.
3. Provisional (preview translation): call `translate(transcript, history, target, extra_context=translate_prompt, system_override=translate_system, temperature, timeout=24 s, final=False)` (the preview LLM, `LLM_*`, never the commit LLM). On `APIConnectionError`/`APIStatusError` (timeouts included) log an error and drop it — the next preview catches up. On success with a non-empty translation, render atomically: `_emit_transcript` then `_emit_translation` back to back, so the preview appears already paired. An empty translation renders nothing (a transcript-only preview would reintroduce the blank-line flicker the queue-first design avoids).

The worker loop exits on the sentinel. Any exception from a job is logged with traceback ("translate worker error ... - job dropped") and the loop continues.

#### Batched committed translation (`_translate_finals`)

Goal: commit consecutive finals (the sibling entries of one ASR result, plus any finals that piled up behind a slow call) through one streamed `translate_entries` call, and never lose a final.

Call: `translate_entries(lines, history, on_entry, target, extra_context, system_override, temperature, timeout=24 s, final=True)` where `lines` is `[(start, end, transcript)]` of the batch. Contract relied on: the model returns timed entries `{start, end, source, translation}` — `source` is the ASR text corrected by the LLM, the model may merge or split lines, times stay within the input span with strictly increasing starts; each entry is handed to `on_entry` as soon as it closes in the stream; the timeout bounds the stream excluding time spent in `on_entry` and raises `TimeoutError` after partial delivery; API and transport errors also propagate after partial delivery. `final=True` routes to the commit LLM when configured.

For each streamed entry (`on_entry`):

1. Anchor: the last batch job whose start ≤ entry start + 1e-6 (the first job if none). The committed line's job takes its times, text (`source`) and key from the entry, and its `enqueued_at`, `asr_done_at`, meta copy and timing anchor (`utt_start_mono` shifted by `entry.start − anchor.start`) from the anchor job.
2. Coverage: the anchor job is marked covered, and so is every batch job whose midpoint `(start + end) / 2` lies within `[entry.start, entry.end]`. Coverage is recorded before committing so a commit that raises is not committed a second time.
3. Commit with the entry's translation (empty → None).

Commit and pacing (`commit` helper, shared by every path below):

- The first commit of a call first calls `renderer.clear_provisional()`: the preview on screen is this utterance's stale tail, whose key never matches the entries', and no preview renders while the reply streams.
- Each later commit is paced: if less than `LIVE_COMMIT_MIN_INTERVAL_SECONDS` (0.5 s) has passed since the previous commit, sleep only the remainder so the gap is exactly 0.5 s; a line already that far apart is not delayed. Pacing always applies, even when more finals are queued behind this call. The first line of a call is never delayed. The timestamp is taken as the line goes up (before rendering), so render time counts toward the gap.
- `_commit_final` records `translate_elapsed` (time since the call started), appends `(start, end, transcript, translation)` to the history buffer and trims it when the translation is non-empty, then calls `_emit`.

After the stream ends (normally or by exception), `rest` = batch jobs not covered:

- If the call failed (any exception — API error, broken stream, mid-stream provider error, timeout): every uncovered line commits transcript-only (raw ASR text, no translation), with a warning naming "timeout" or the error and the span. Non-API, non-timeout exceptions are additionally logged with traceback ("translate entries failed").
- If the call succeeded but left lines uncovered (skipped by the model or past where it stopped): each is translated individually with `translate(..., final=True)`; any exception there logs a warning and commits transcript-only.
- Such fallback lines commit after the streamed entries, so a fallback line can appear below a later line.

Post-batch cleanup:

1. For each distinct `parent_start` among the batch jobs, discard the renderer slot `(parent_start, "tail")` unless a tail provisional for that parent is still queued (`_has_pending_tail`, a locked peek): a queued successor will overwrite the slot when it renders, and an eager discard would create a blank gap during its LLM round-trip.
2. If anything was committed, `_keep_newest_provisional(after = max end of the batch)`: under the lock, drop every queued provisional except the newest one whose text starts at or after the committed audio's end (its `content_start`, falling back to its event start, ≥ `after − 0.05`); finals and the sentinel keep their order. The preview slot then refills after one translation with speech following the committed lines instead of replaying older previews one by one. The dropped previews were never rendered, so no slot needs discarding.

### Romaji correction flow (Japanese only)

- Synchronous half (`_romaji_draft`, inside `_emit`): when a corrector is active and the transcript is non-empty, the committed line is rendered with the rule-based draft (cutlet) pinned as its romaji and `romaji_pending = bool(draft)`. Without a corrector the draft is None and the renderer derives romaji on the fly. A pure-ASCII transcript yields "" (pinned, not pending, no job queued).
- Asynchronous half: after the renderer has placed the block (ordering matters: queueing first could let the settle race the commit and no-op, leaving the block pending until the cap forces it out), `(transcript, draft, key)` is queued to `romaji_q` when the draft is non-empty.
- The romaji worker processes jobs strictly FIFO and settles every one: it calls `romanize_ja_fix(transcript, draft, timeout=24 s)` (LLM route: the romaji LLM if configured, else the commit LLM, else `LLM_*`); any exception is logged at DEBUG and treated as no correction. It then always calls `settle_held_romaji(fixed if fixed differs from the draft else None, key)`, which releases the block and flips its romaji to the committed colour even when nothing changed.
- In the translate path the romaji is computed for the committed line's text, which is the LLM-corrected `source` for streamed entries and the raw ASR text for fallback lines.
- Provisional lines never use the corrector; they always show the rule-based romaji.

### ASR prompt history (`./client/history.py` and pipeline buffer)

- `history_buf` holds `(end_time, text)` for committed sub-final transcripts only (raw ASR text, appended in the ASR thread at slice time, before any LLM correction); provisional text never enters it, so prompt context cannot drift on mid-sentence noise. Enabled when `history > 0` or `history_seconds > 0`; with the client defaults (`--history 0`, `--history-seconds 3.0`) it is on with a 3-second window.
- `select_history(buf, count, seconds, now)`: empty if the buffer is empty or both bounds are ≤ 0; when `seconds > 0`, keep entries whose end ≥ `now − seconds`; when `count > 0`, keep the newest `count` of those; return their texts in order. Live mode passes `now = ev.start` (the utterance start), so on continuation cycles the already-committed prefix of the current utterance is part of the prompt.
- `compose_prompt(*parts)`: drops empty parts and joins the rest with newlines (no headers, because Whisper tokenises `initial_prompt` as prior speech); None if nothing remains. File mode uses the same two helpers.
- `_trim_history`: once the buffer spans at least `HISTORY_TRIM_AFTER_SECONDS` (7200 s) between its oldest and newest end times, drop entries older than `HISTORY_KEEP_SECONDS` (3600 s) before the newest. This only caps memory in long sessions.

### Render emitters (pipeline side)

- `_emit(job, translation)`: committed line. Calls `renderer.commit(transcript, translation, key, lag, entries=<ASR entry count>, tag="sliced"/"tail"/None, ts=_mono_wall(utt_start_mono), duration=ev.end − ev.start, gain_db, romaji=draft, romaji_pending=bool(draft))`, then queues the romaji fix, then logs at DEBUG.
- `_emit_transcript(job)`: preview transcript via `renderer.provisional_transcript(...)` with the tail key, the same header fields, and `inherit_from = ev.start` when the key is a tuple. The inherit hint is retained defensively; since previews are always tail-keyed it never matches and is effectively a no-op.
- `_emit_translation(job, translation)`: `renderer.provisional_translation(translation, key, lag)` when non-empty.
- `_log_emit`: DEBUG line with kind, audio-wall span, utterance duration, ASR time, translate time (if any) and lag.

### Live renderer (`./client/render.py`)

#### Console, refresh and wrapping

- A `rich` `Console` writing to **stderr** (so stdout can be redirected without hiding the UI), `soft_wrap=True`, themed with the chosen palette. A `rich.live.Live` region at 12 refreshes per second, `transient=False` (the last frame stays on screen after stop). `Live` updates are thread-safe; renderer state is additionally guarded by `_hold_lock`.
- The renderer does not write raw `\r` sequences: "in-place" means the `Live` region is redrawn atomically, and scrolled lines are printed above it with `console.print`.
- Terminal width comes from `rich`'s console size detection; there is no custom width logic. Every subtitle row and header is a `Text` with `no_wrap=False, overflow="fold"`, which overrides the console's soft-wrap print options. Without it the live region would crop long lines at the console width; with it long rows fold onto extra lines identically in the live region and in scrollback.
- Logging is routed through the same console while the renderer is active (below), so log lines scroll above the live region instead of colliding with it.

#### Themes (semantic style keys)

| Key | dark | light |
|---|---|---|
| timestamp / header | grey42 | grey42 |
| provisional transcript | grey82 | grey46 |
| provisional romaji | yellow | dark_goldenrod |
| provisional translation | cyan | dark_cyan |
| committed transcript | bold white | bold black |
| committed romaji | bright_yellow | bold dark_goldenrod |
| committed translation | bold cyan | bold dark_cyan |

No background auto-detection. (A code note records that the old "grey80" is not a valid rich colour and rendered unstyled; grey82 realises the intended dim look.)

#### Block layout

Each displayed utterance is a block of: header line; transcript line; romaji line (only when a romanizer is active; blank when the romaji is empty, so the height stays stable); translation line (blank when there is none, e.g. translation off). So blocks are 3 lines without romanization and 4 with it. When neither held blocks nor a provisional exist, the region renders as one block of blank lines of the same height so it does not jump during silence.

Header fields, in order, each separated by two spaces and all in the timestamp style; a field appears only when known: `HH:MM:SS.mmm` start time, `dur=<s.ss>s`, gain `<+d.d>dB`, `lag=<s.ss>s`, `n=<ASR entry count>`, `prov=<transcript character count>` (provisional only), and the tag (`sliced` for committed slices, `tail` for previews). A committed header's time falls back to the matching provisional's time, then to the current wall time.

Region contents from top to bottom: held committed blocks (oldest first, committed colours) then the single provisional block (provisional colours). There is exactly one provisional slot; a preview with a new key replaces it wholesale.

What is shown by mode:

| Mode | Provisional block | Committed block |
|---|---|---|
| no `--translate` | transcript (dim), romaji if on, blank translation line | bold transcript, romaji if on, blank translation line |
| `--translate` | appears only once its translation arrives: transcript, romaji, translation | appears only with its translation (or transcript-only if translation failed) |
| ja + romanize | romaji from cutlet in provisional colour | draft romaji in provisional colour until the correction settles, then committed colour |

#### Held blocks and scrolling

Committed lines are not printed to scrollback immediately; they stay in the live region as `_HeldBlock`s (transcript, translation, key, pinned romaji, `romaji_pending`, `wants_flush`, header fields). A block scrolls into history only when both: `wants_flush` is set (a release trigger fired) and its romaji is not pending. Scrolling is strictly FIFO: only the oldest block may flush, so a settled block behind a pending one waits and scrollback order always equals commit order. There is no time-based flush: during silence the last committed line stays visible.

Release triggers:

- `commit(...)`: releases every block already held, then appends the new one.
- `provisional_transcript(...)`: releases held blocks only if the provisional slot (after the update) already has a translation; otherwise the previous committed block is kept visible until the preview's translation arrives or the next commit lands (so the viewer sees the last committed line linger rather than a blank translation flicker; the region temporarily grows by one block).
- `provisional_translation(...)`: releases all held blocks.
- In no-translate mode no provisional ever gains a translation, so the newest committed block stays held until the next commit.

Cap: `HELD_MAX_BLOCKS` = 4. When more than 4 blocks are held, the oldest is flushed regardless of its release flag or pending romaji (logged at DEBUG when it carried a pending draft), bounding region growth when the corrector is slow or down.

Flushing (`_flush_first_locked`): pop the oldest block, push the shrunken region into `Live` (`update` then `refresh`), then print the block's scrollback copy — header, transcript, romaji (always in the committed colour, with whatever romaji it has, since scrollback is immutable), translation or blank — all inside one buffered console context so the terminal receives a single write (otherwise the intermediate refresh is a visible flicker). The refresh-before-print order prevents the stale block from being re-rendered under its scrolled copy. Several blocks flushing together go out as one write.

#### Renderer operations

- `commit(transcript, translation, key, lag, entries, tag, ts, duration, gain_db, romaji, romaji_pending)`: if `key` is None or equals the provisional slot's key, the provisional slot is cleared (a late commit for an older utterance never evicts a fresher preview). Resolves the header time (`ts`, else the matching preview's time, else now). Releases prior blocks, appends the new block (empty translation stored as None), runs the flush loop and redraws.
- `provisional_transcript(transcript, key, ..., inherit_from)`: a new key resets the translation to None unless an `inherit_from` key equals the current slot key (then that translation is carried over); it never borrows a held block's translation across utterances (truthful pairing is preferred over a one-round-trip gap). The header time is the supplied `ts`, else kept from the slot, else now on a new key. Updates transcript, lag, entry count, tag, duration and gain, applies the release rule above, flushes and redraws.
- `provisional_translation(translation, key, lag)`: ignored when `key` does not match the current slot (the slot moved to another utterance); otherwise sets the translation (and lag when given), releases held blocks, flushes and redraws.
- `discard_provisional(key)`: clears the slot only if its key matches (no-op otherwise).
- `clear_provisional()`: clears the slot whatever it holds (no-op when already empty).
- `settle_held_romaji(romaji, key)`: finds the held block with that key; if none (already scrolled or force-flushed) returns False and the scrollback keeps the draft. Otherwise replaces the romaji when one is given, clears `romaji_pending`, runs the flush loop, redraws and returns True.

#### Logging integration

On entering the renderer context, the root logger's handlers are replaced by a `RichHandler` on the renderer's console (time shown as `HH:MM:SS.mmm`, no path, rich tracebacks, markup off, message format `<logger name padded to 18> <message>`), whose level is copied from the first existing non-file `StreamHandler` (else the root level); existing `FileHandler`s (the `--log-file` handler) are kept attached. On exit the rich handler is removed and the saved handlers and root level restored. Logger names used here: `subsvibe.pipeline`, `subsvibe.render`. Console verbosity is `--log-level` (default INFO); the file can use `--log-file-level`.

Notable log levels: INFO "live capture started - commit-on-silence (Ctrl+C to stop)"; WARNING for stale drops, input-cap trims, hybrid commit-route retries and transcript-only commits; ERROR for ASR timeouts, connection failures, server errors and dropped preview translations; exceptions with traceback for worker crashes; DEBUG for every emit, promotion, backoff collapse, renderer slot operation, held-cap force-flush and history trim.

### Shutdown

1. The main thread blocks on `stop_event.wait()`. Ctrl+C raises `KeyboardInterrupt` there (caught by `./client/client.py`, which logs "stopped"); a capture-worker crash sets the event and `live_capture` returns normally.
2. In the `finally`: set `stop_event`; put the sentinel on `asr_q`; join capture (2 s timeout), ASR (10 s; ASR processes whatever was queued ahead of the sentinel, then forwards a sentinel to `translate_q`), translate (10 s). Then, only after those producers are done, put the sentinel on `romaji_q` (so no correction job can land behind it) and join the romaji worker (5 s; it may be mid-LLM-call, and a late settle no-ops against the flushed renderer). All workers are daemon threads, so timed-out joins do not block process exit.
3. Leaving the renderer context flushes every held block to scrollback, pending corrections included (with whatever romaji they have), restores logging and stops the `Live` region.
4. The utterance open at shutdown is not finalised (the VAD is closed, not flushed), so its speech is not committed.

### `--llm-asr` in live mode

The pipeline has no dedicated multimodal-chat path. With `--live --llm-asr` the client skips the server sync and passes the LLM client (`LLM_BASE_URL`) and `LLM_ASR_MODEL_ID` (default `gemma4:e4b`, or `--model`) as `asr_client`/`model`; `live_capture` then calls `live_transcribe`, i.e. the OpenAI audio-transcriptions endpoint on that base URL, exactly as with the server. The input cap stays at the default 180 s since no server report was read. Hybrid commit routes are rejected with `--llm-asr`. The chat-based `llm_asr_chat_transcribe` is used by file mode only.

### Constants defined or relied on

| Constant | Value | Where | Role here |
|---|---|---|---|
| `LIVE_SAMPLE_RATE` | 16000 | capture | capture rate, sample/second conversions |
| `LIVE_VAD_CHUNK_FRAMES` | 512 | capture | frames per recorder read / VAD feed |
| `LIVE_MAX_SEGMENT_SECONDS` | 16.0 | capture | force-flush detection, `anchor_to_hold_start` |
| `LIVE_ENTRIES_MIN_DURATION` | 8.0 (MAX/2) | pipeline | multi-entry request threshold |
| `LIVE_LAG_TOLERANCE_SECONDS` | 24.0 | capture | stale drop age; ASR, translate, romaji timeouts |
| `LIVE_PROVISIONAL_MIN_INTERVAL_SECONDS` | 0.1 | capture | VAD preview emit floor |
| `LIVE_PROVISIONAL_BACKOFF_SECONDS` | 0.3 | capture | queue collapse age for same-utterance previews |
| `LIVE_ASR_PEAK_NORMALIZE_MAX_DB` | 40.0 | capture | max gain on the segment sent to ASR |
| `LIVE_COMMIT_MIN_INTERVAL_SECONDS` | 0.5 | pipeline | pacing between committed lines of one call |
| `HISTORY_TRIM_AFTER_SECONDS` / `HISTORY_KEEP_SECONDS` | 7200 / 3600 | pipeline | ASR history memory cap |
| `TRANSLATE_BATCH_MAX` | 8 | llm | max finals per `translate_entries` call |
| `TRANSLATE_HISTORY_LEN` | 10 | llm | default translator count target |
| `TRANSLATE_HISTORY_LEN_UPPER_BOUND_MULTIPLIER` | 2 | llm | default sawtooth multiplier |
| `HELD_MAX_BLOCKS` | 4 | render | held-block cap |
| `DEFAULT_MAX_INPUT_SECONDS` | 180.0 | transcribe | input cap when the server never reported one |


## LLM translation, romanization, language and text helpers

This section covers `./client/llm.py` (all OpenAI-compatible chat calls made for translation and romaji correction), `./utils/romanize.py` (the display romanization line), `./utils/language.py` (language identifiers, CJK / spaceless classification) and `./utils/text.py` (shared text utilities used by the client subtitle assembly and by the server backends).

### LLM clients and routes (`./client/llm.py`)

#### Default client (`LLM_*`)

Read once, at module import, from the environment (no stripping):

| Env var | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible endpoint (Ollama by default) |
| `LLM_MODEL_ID` | `qwen3.5:4b` | Model for every call that is not routed elsewhere |
| `LLM_API_KEY` | `ollama` | API key (Ollama ignores it, but the SDK requires a value) |

- A single module-level OpenAI SDK client, `llm_client`, is built from these with SDK retries disabled (`max_retries=0`). Rationale: it serves live translation, where a retried call would be stale work; the pipeline's staleness drop moves on to newer segments instead.
- `llm_client` and `LLM_BASE_URL` are also reused by the `--llm-asr` multimodal transcription path, which lives in `./client/transcribe.py` (not in this module; there the model is `LLM_ASR_MODEL_ID`, default `gemma4:e4b`).
- The SDK's HTTP client honours `HTTPS_PROXY` / `NO_PROXY`, so a remote base URL goes through a configured proxy while `127.0.0.1` does not.

#### Optional routes: commit LLM and romaji LLM

Two further, optional clients exist for live sessions, each held in module globals and configured once per live session:

- **Commit LLM** — serves *committed* (final) work: translation of final lines and, unless a romaji LLM is configured, the Japanese romaji correction. Provisional previews always stay on the `LLM_*` client. Typical use: finals on OpenRouter, previews on local Ollama.
- **Romaji LLM** — dedicated to the Japanese romaji correction only; takes precedence over the commit LLM for that one purpose. Typical use: finals translate remotely while romaji is corrected on a local model.

Both are opened by a shared helper, `_open_route`, parameterised by an env prefix (`LIVE_COMMIT_LLM` or `LIVE_ROMAJI_LLM`). For prefix `P` it reads (each value whitespace-stripped, read at configure time, not import time):

| Variable | Fallback | Notes |
|---|---|---|
| `P_MODEL_ID` | — | A CLI flag value overrides it. Empty after the override → route is off. |
| `P_BASE_URL` | `LLM_BASE_URL` | |
| `P_API_KEY` | `LLM_API_KEY` (only when the base URL equals `LLM_BASE_URL`) | See refusal rule below. |
| `P_REASONING_EFFORT` | `none` | Sent as `reasoning_effort` on this route's calls. |

Refusal rule: if the route's base URL differs (exact string comparison) from `LLM_BASE_URL` and `P_API_KEY` is empty, the route is refused with a warning naming the prefix, label, model and URL plus what happens instead ("committed lines use `<LLM_MODEL_ID>` instead" for the commit LLM; "romaji falls back to the commit LLM, else LLM_*" for the romaji LLM). Rationale from the code: falling back to `LLM_API_KEY` would send e.g. `ollama` to OpenRouter and every call would 401. When the base URL equals `LLM_BASE_URL`, an empty own key silently falls back to `LLM_API_KEY`. The route's client is a new SDK client, also with `max_retries=0`.

Note the romaji LLM's base URL and key fall back to `LLM_*`, never to the commit LLM's settings.

Reasoning-effort rationale (code comment): `none` keeps calls fast, but some models refuse it (e.g. a model answering 400 "Reasoning is mandatory"); `minimal` or `low` then costs about one reasoning token and about one second. Reasoning tokens count against each call's token cap.

**`configure_commit_llm(model)`** — `model` is `--commit-llm-model`, overriding `LIVE_COMMIT_LLM_MODEL_ID`. Returns whether a commit LLM is now active. On success it:
- stores client, model id and reasoning effort in the module globals;
- generates one UUID for the session and derives two OpenRouter session ids, one per purpose: `subsvibe-translate-<uuid>` and `subsvibe-romaji-<uuid>`;
- logs the model, base URL and reasoning effort; if the base URL contains `openrouter.ai`, also logs the session ids.

**`configure_romaji_llm(model)`** — `model` is `--romaji-llm-model`, overriding `LIVE_ROMAJI_LLM_MODEL_ID`. Same mechanics; its own session id is `subsvibe-romaji-<fresh uuid>` (a different UUID from the commit LLM's). Logs likewise.

When the client calls them (`./client/client.py`, live mode only):
- `configure_commit_llm` is called when `--translate` is on, or when Japanese romaji correction is in play (romanization on and the language resolves to ISO `ja`). With neither, there is nothing for a commit LLM to do and it is not configured.
- `configure_romaji_llm` is called only when Japanese romaji is in play. `--romaji-llm-model` without `--language ja` and romanization on is a CLI error.
- `--commit-llm-model` and `--romaji-llm-model` outside `--live` are CLI errors.

#### Route selection (`_route_for`)

Every call carries two routing inputs: `final` (committed vs preview) and `purpose` (`translate` or `romaji`). Selection, first match wins:

1. `purpose == "romaji"` and a romaji LLM is configured → romaji LLM, its reasoning effort, its session id.
2. `final` and a commit LLM is configured → commit LLM, its reasoning effort, and the commit session id for that purpose (`translate` or `romaji`).
3. Otherwise → `llm_client`, `LLM_MODEL_ID`, reasoning effort `none`, no session id.

`_llm_for` is a thin variant returning only (client, model).

**OpenRouter `x-session-id` header.** Whenever the chosen route carries a session id (i.e. any commit-LLM or romaji-LLM call), the request includes an `x-session-id` header with it, regardless of the endpoint (other endpoints ignore it). Rationale: OpenRouter keeps every call carrying the same id on the same provider endpoint, so its prompt cache stays warm, and groups the id's calls in its activity log (separate ids split translation spend from romaji spend). Without an id, OpenRouter keys stickiness on a hash of the first non-system message — for translation that is the history block, which changes on every commit, so the sticky key would change too. Default-route calls send no header.

#### Shared request settings (`_request`, `_complete`, `_content`)

Every chat completion in this module goes through `_request`, which sends:
- the route's model, the caller's messages and temperature;
- a token cap under the name `max_completion_tokens` when the client's base URL contains `api.openai.com` (OpenAI's reasoning-capable models reject `max_tokens`), otherwise `max_tokens` (Ollama, OpenRouter);
- `reasoning_effort` = the route's effort (always sent; `none` on the default route);
- `frequency_penalty` = 0 and `presence_penalty` = 0, pinned. Rationale: every stage is a faithful rendering of its input, so repetition in the source must survive; a non-zero penalty on short subtitle lines pushes the model off the correct word toward a synonym;
- `timeout` only when the caller gave one (per-request SDK timeout);
- `response_format` only when given;
- `stream=True` only when streaming;
- the `x-session-id` header as above.

No retries happen at any level (all clients have `max_retries=0`); API and transport errors propagate to the caller.

`_content` extracts the assistant text from a non-streamed completion: no choices → none; a refusal → logs a warning with the refusal text and returns none; otherwise the message content (which may itself be empty/none). `_complete` = `_request` + `_content`, defaulting to `final=False`, `purpose="translate"`.

### Translation

#### Constants

| Constant | Value | Meaning |
|---|---|---|
| `TRANSLATE_HISTORY_LEN` | 10 | Default history count bound (target the buffer trims down to) |
| `TRANSLATE_HISTORY_LEN_UPPER_BOUND_MULTIPLIER` | 2 | Sawtooth growth factor (default of `--translate-history-multiplier`) |
| `TRANSLATE_MAX_TOKENS` | 256 | Token cap for a single-utterance `translate` |
| `TRANSLATE_BATCH_MAX` | 8 | Most committed lines sent in one `translate_entries` call (enforced by the pipeline) |
| `TRANSLATE_ENTRY_MAX_TOKENS` | 384 | Per-input-line token budget for `translate_entries` (source rewrite + translation + JSON framing); the call's cap is this times the number of lines |

**Sawtooth history trimming (rationale).** The history buffer is not trimmed on every commit; it may grow to bound × multiplier and is then cut back to the bound in one step. Trimming on every append would rewrite the history block each call, so the prompt prefix would diverge a few tokens after the system prompt and the backend would re-prefill almost everything. Growing append-only keeps the prefix byte-identical between trims, so the re-prefill cost is paid once per bound's worth of commits. Trade-off: the effective window varies between 1× and N× the configured length. A multiplier of 1 restores trim-on-every-append. The trim itself (count and time window, `--history`, `--history-seconds`, `--translate-history-seconds` with default 120 s) is implemented in `./client/pipeline.py`; this module only defines the constants and consumes the buffer as given.

#### Target language

The target is free text, not a language code: `--translate [TARGET]` passes its value verbatim into the prompts (e.g. `English`, `simplified Chinese`, `casual Japanese`); bare `--translate` means `English`. Both functions default `target` to `English`. No mapping through `./utils/language.py` is applied to it.

#### System prompt (`_translate_system`)

Built from `target`, optional `extra_context` and optional `override`:
- If `override` is given (`--translate-system-prompt`), it is used verbatim as the entire system prompt and `extra_context` is ignored; the caller is responsible for specifying target language and style. (The CLI makes `--translate-system-prompt` and `--translate-prompt` mutually exclusive.)
- Otherwise the built-in prompt states, in prose: the model is a real-time subtitle translator; input is segmented by voice activity detection, so each input is a complete utterance that may be mid-sentence if the speaker paused; recent committed utterances are supplied as context, already shown to the viewer and immutable, and must not be re-translated — only the current utterance is translated; the target language (interpolated); output natural, fluent target-language text that reads well as a subtitle line; preserve proper nouns and technical terms when context makes them unambiguous; translate a short fragment as a fragment without inventing continuations; output only the translation as plain text with no quotes, labels or explanation.
- If `extra_context` is given (`--translate-prompt`, or `--translate-prompt-file` contents joined by blank lines), it is appended after a blank line under a short heading introducing it as additional context from the user (glossaries, speaker names, tone hints).

#### History format (`_base_messages`)

History is a list of `HistoryItem`s, each (start, end, source, translation), with start/end in seconds on the session's audio clock, oldest first. It must contain committed (final) lines only — provisional output would pollute future calls. When `translate_entries` produced the line, `source` is the LLM-corrected text.

Message layout shared by both translation functions (byte-identical so both reuse one cached prompt prefix):
1. System message: `_translate_system(...)`.
2. Only if history is non-empty: a user message whose content is a one-line header (recent committed utterances, JSON, oldest to newest, start/end in seconds) followed by a JSON array rendered one object per line — opening bracket on its own line, each object indented two spaces, objects separated by a comma and newline, closing bracket on its own line. Each object has keys `start`, `end`, `source`, `translation` in that order; times are rounded to 2 decimals (`_ts`); non-ASCII is written literally (no `\u` escaping). This is the same shape `translate_entries` replies in.
3. Only if history is non-empty: an assistant message with the single word acknowledgement "Understood.".

The caller then appends the final user turn.

#### `translate(text, history, *, target, extra_context, system_override, temperature=0, timeout=None, final=False)` — single utterance

- Used for provisional previews (`final=False`, default route) and, in the pipeline, as the per-line fallback for committed lines a batched reply left uncovered (`final=True`, commit route when configured).
- Final user turn: the utterance prefixed with "Current utterance: ".
- Plain-text mode, `TRANSLATE_MAX_TOKENS` (256), purpose `translate`.
- No output (refusal / empty) → warning logged, returns the empty string.
- Otherwise the whole reply is the translation, with all whitespace runs (including newlines the model may wrap) collapsed to single spaces so it stays one line.
- Exceptions (API, timeout) propagate; the pipeline drops a failed preview and commits a failed final transcript-only.

#### `translate_entries(lines, history, *, on_entry, target, extra_context, system_override, temperature=0, timeout=None, final=True) -> int` — batched committed lines, streamed

Purpose: correct and translate consecutive committed lines in one streamed request. Input `lines` are (start, end, asr_text), oldest first (1 to `TRANSLATE_BATCH_MAX`). Each reply entry is handed to `on_entry` as soon as it closes in the stream, as a dict {start, end, source, translation}, where `source` is the ASR text with recognition errors corrected and `translation` is its single-line translation. Returns the number of entries handed over.

**Request.**
- Messages: `_base_messages` (same prefix as `translate`), then one user turn containing:
  - a header saying the following is JSON of consecutive utterances, oldest first, start/end in seconds, and that `text` is raw speech-recognition output that may contain recognition errors;
  - the payload: a compact single-line JSON array of {start, end, text} objects (times rounded to 2 decimals, non-ASCII literal);
  - the instructions (they ride this last user turn, so they still apply under `--translate-system-prompt`): reply with only a JSON object with an `entries` array, each entry having `start`, `end`, `source`, `translation`, in time order; `source` is the utterance in its original language with clear recognition errors fixed (misheard words, wrong homophones or characters, names made consistent with history and context) but otherwise the speaker's exact wording — never paraphrase, summarise or add words; `translation` is the source translated into the target as one subtitle line; `start`/`end` are the covered utterance's times copied exactly; keep one entry per utterance unless an utterance boundary clearly cuts a sentence badly (merge: first start, last end) or one utterance holds clearly separate sentences (split within its times); cover every utterance.
- Token cap: `TRANSLATE_ENTRY_MAX_TOKENS` × number of lines (384 × n). Purpose `translate`; `final` defaults to `True` (commit route when configured). Streamed.

**Structured output and fallback.** While the process-wide flag `_json_schema_ok` is true, the request carries a strict `json_schema` response format named `entries`: an object with a required `entries` array whose items are objects with required `start` (number), `end` (number), `source` (string), `translation` (string), no additional properties at either level. If opening the stream raises a 400 (`BadRequestError`), a warning is logged, the flag is cleared for the rest of the process, and the same request is re-sent without `response_format` — the JSON is then requested by prompt alone, which the stream parser reads the same way. Only a 400 at stream creation triggers the fallback; any other error propagates.

**Stream parsing (`_EntryStreamParser`).** An incremental scanner over the accumulated reply text that yields each complete top-level object inside the first JSON array of the reply:
- Before the first `[`, all characters are ignored — so a wrapping `{"entries": ...}`, a bare array, code fences or prose around the JSON are all tolerated.
- Inside the array it tracks string state (a `"` toggles in-string; a backslash escapes the next character inside a string) so braces and brackets inside text do not count.
- `{` increments a depth counter (recording the start position at depth 0); `}` decrements it, and on returning to depth 0 the slice from the recorded start is parsed as JSON; if it parses to an object it is emitted, otherwise it is silently skipped.
- A `]` at depth 0 ends parsing; further text is ignored.
- Parsing resumes where it left off on each new chunk, so each object is emitted exactly once, as soon as its closing brace arrives.

**Per-entry normalisation.** Let lo = first input line's start, hi = last input line's end. Running state starts at previous start = lo − 1 and previous end = lo. For each parsed object:
1. `source` and `translation`: non-string values become empty; strings have whitespace runs collapsed to single spaces. If both are empty the object is skipped (not counted, no state change).
2. `start`/`end` are coerced to floats; non-numeric or NaN counts as missing.
3. start = given start, or the previous entry's end if missing; clamped into [lo, hi]; then raised to at least previous start + 0.001 s (starts are strictly increasing because they key committed lines).
4. end = given end, or the new start if missing; clamped into [start, max(hi, start)] (so end ≥ start always, and end ≤ hi unless the start was pushed past hi).
5. Update previous start/end, increment the count, call `on_entry` with the normalised dict.

**Timeout.** `timeout` is passed both as the SDK request timeout and as an overall deadline for the whole stream (monotonic clock). The deadline is checked on each arriving chunk; past it a `TimeoutError` is raised (after whatever entries were already delivered). Time spent inside `on_entry` (rendering, commit pacing) is added back to the deadline, so it does not count against the model. The pipeline passes `LIVE_LAG_TOLERANCE_SECONDS` (24 s).

**Failure semantics.** API and transport errors propagate, possibly after partial delivery. The stream is always closed (if it supports closing) on exit, normal or not. Chunks without choices or without delta content are skipped. If no entry was parsed, the first 300 characters of the reply are logged at debug. The caller is responsible for finishing lines the reply did not cover — in `./client/pipeline.py`, `_translate_finals` anchors each entry to the input line containing (else nearest before) its start, marks input lines whose midpoint the entry spans as covered, commits each entry as it arrives, then: on failure commits uncovered lines transcript-only; on a reply that merely omitted lines, translates each uncovered line with `translate(final=True)`.

#### Translation-related CLI options (validated in `./client/client.py`)

- `--translate [TARGET]` (live only), `--translate-prompt TEXT` / `--translate-prompt-file FILE` (repeatable, mutually exclusive with `--translate-prompt`), `--translate-system-prompt TEXT` (mutually exclusive with `--translate-prompt`), `--translate-temperature T` (default 0, must be ≥ 0), `--translate-history-seconds T` (default 120, ≥ 0), `--translate-history-multiplier N` (default 2, ≥ 1). All of these except `--translate` require `--translate`, and all are rejected outside `--live`.
- The temperature applies to both `translate` and `translate_entries`; romaji correction always uses temperature 0.

### Japanese romaji correction (`romanize_ja_fix`)

#### Why a hybrid corrector

The rule-based romanizer (cutlet) produces a mostly correct Hepburn draft but mis-sounds in a few predictable classes: lexicalized particles in set phrases romanized by spelling rather than sound (e.g. こんにちは ending in "ha"), context-dependent kanji readings (e.g. お兄ちゃん read as "oanichan"), and bad compound splits (e.g. 月曜日 split as "getsuyou hi"). Rather than re-romanizing from scratch — which makes small models invent phantom words — the LLM is given cutlet's draft and asked to edit only what mis-sounds. The draft anchors the model; the job shrinks to a few tokens, leaving little room to fabricate. The code records that this corrector beat from-scratch romanization at 4B scale (evaluated in `./tests/test_ja_romaji_llm.py`).

Prompt-design notes from the code: examples are deliberately minimal. At 4B, a word-level example fixes exactly the word it names and does not generalise (an お姉ちゃん example did not fix お兄ちゃん), and examples compete for attention (adding one broke a previously working fix); a pattern statement (曜日 words read "...youbi") does generalise. Any example added to the prompt leaks the matching evaluation row in `./tests/test_ja_romaji_llm.py`, whose leak annotations must be kept in sync.

#### Prompt content (described)

System prompt: the model proofreads a Hepburn romaji draft of Japanese text produced by a dictionary tool, mostly correct; it must fix only the parts that mis-sound when read aloud and keep everything else exactly. It lists three common error classes: lexicalized particles in set phrases romanized by spelling instead of sound; a kanji read with the wrong reading for its context (one example: 私 in plain conversation is "watashi", not "watakushi"); a compound wrongly split (pattern: 曜日 words read "...youbi", with one draft-to-fix example). Rules: change a word only if it genuinely mis-sounds against the source; copy every other word character-for-character and never respell in a different romanization style; the draft deliberately writes long vowels as doubled letters, which is correct and must be kept; do not add, drop or reorder words; match the source mora-for-mora; keep the draft's spacing and casing. Output only the corrected romaji as plain text — no quotes, labels or notes — in plain ASCII letters only (no macrons or accented characters); if the draft is already correct, output it unchanged.

User message: two labelled lines, the source text and the draft.

#### Behaviour

- Signature: `romanize_ja_fix(source, draft, *, temperature=0, timeout=None)`.
- Empty or whitespace-only `source` → returns `draft` without calling the LLM.
- Call: plain text, `ROMANIZE_JA_MAX_TOKENS` = 256, `final=True`, purpose `romaji` — so it runs on the romaji LLM if configured, else the commit LLM if configured, else `LLM_*`.
- No output (refusal / empty) → warning, returns `draft` unchanged. Otherwise returns the reply with whitespace runs collapsed. Best-effort: never worse than cutlet alone. Exceptions propagate (the pipeline catches them).
- There is no failure-class detector in the code that gates the call: every committed Japanese line with a non-empty draft is sent for correction. The gate is only: romanization on, language resolves to ISO `ja` (explicit `--language`; auto-detect gets no corrector), and the draft is non-empty (pure-ASCII transcripts produce an empty draft and are skipped).

#### How the pipeline uses it (context, from `./client/pipeline.py`)

- Committed lines only; provisional previews always use the pure rule-based romanizer so the ~1 Hz refresh path makes no LLM call.
- The commit renders immediately with the cutlet draft, shown dim and marked pending; the correction is queued to a dedicated FIFO worker thread (queued after the render, so the settle cannot race the commit) with timeout `LIVE_LAG_TOLERANCE_SECONDS`. Every job is settled: on exception the block settles on its draft; the corrected text replaces the draft only when non-empty and different. A pending block does not scroll to scrollback until its own correction settles (bounded by the renderer's held-block cap, which force-flushes with the draft).
- For lines committed through `translate_entries`, the correction runs per entry against the LLM-corrected `source`.

### Romanization (`./utils/romanize.py`)

`make_romanizer(language)` returns a thread-safe `str -> str` callable producing the Latin-script line shown between the transcript and translation in live mode. It is a display aid only: never fed to the translator or the ASR prompt.

#### Engine selection

`language` (ISO code or canonical name, or none) is resolved with `to_iso_code`:

| ISO | Engine | Output |
|---|---|---|
| `ja` | cutlet (fugashi/MeCab + unidic-lite) | Hepburn romaji |
| `zh` | pypinyin, tone-mark style | Tone-marked pinyin; non-Han runs pass through as their own items; items joined by spaces |
| `ko` | korean-romanizer | Revised Romanization |
| anything else, including none / auto-detect, and `yue` | anyascii | Generic best-effort transliteration |

(Cantonese `yue` is classed as CJK, so the line defaults on, but it is romanized by anyascii, not pypinyin.)

#### cutlet configuration

A single cutlet instance per romanizer with: `use_he` = false and `use_wo` = false (cutlet's flags are inverted from intuition — true keeps the literal he/wo; both false gives natural Hepburn e/o for the particles へ/を), `use_wa` left at its default true (は as particle → wa), and `use_foreign_spelling` = false (katakana loanwords stay phonetic, e.g. コーヒー → koohii, rather than guessed English spellings). Long vowels therefore come out as doubled letters, which the romaji-correction prompt relies on.

#### Common contract for every engine

- Empty input, or input with no character above code point 127 (pure ASCII), returns the empty string — English-looking text gets no spurious romaji line.
- Output has whitespace runs collapsed to single spaces and is trimmed.
- Any exception in the engine is caught, logged at debug (first 40 characters of the input), and yields the empty string — the live loop never crashes on odd input.
- Thread safety: each returned callable is wrapped so calls are serialised under a per-romanizer lock. The live pipeline shares one instance across the renderer, the commit-path draft and the romaji worker, and MeCab taggers are not guaranteed thread-safe; calls are millisecond-scale so the lock is effectively uncontended.
- Engine libraries are imported lazily inside the factory, so only the selected engine needs to be importable.

#### When the line is shown

`--romanize` / `--no-romanize` (live only) is tri-state: unset means on for CJK source languages (`is_cjk(--language)`: zh, ja, ko, yue) and off otherwise — anyascii on Latin-script sources is rarely useful and auto-detect cannot be resolved up front. With romanization off the renderer has no romaji line.

### Language identifiers (`./utils/language.py`)

Two conventions coexist: Qwen3-ASR wants canonical English names ("Japanese"), faster-whisper wants ISO-639-1 codes ("ja"). Either form is accepted on the wire and backends convert.

#### Tables

- `LANGUAGE_NONE_VALUES`: empty string, `auto`, `detect`, `none` (case-insensitive after trimming) — all mean auto-detect (none).
- `ISO_TO_NAME`: 30 entries, the languages Qwen3-ASR supports — zh Chinese, en English, yue Cantonese, ar Arabic, de German, fr French, es Spanish, pt Portuguese, id Indonesian, it Italian, ko Korean, ru Russian, th Thai, vi Vietnamese, ja Japanese, tr Turkish, hi Hindi, ms Malay, nl Dutch, sv Swedish, da Danish, fi Finnish, pl Polish, cs Czech, tl Filipino, fa Persian, el Greek, ro Romanian, hu Hungarian, mk Macedonian.
- A reverse map from lower-cased names to codes.
- Aliases: `zh-cn`, `zh-tw`, `cmn`, `mandarin` → zh; `zh-yue` → yue; `fil` → tl; and ISO-639-3 codes some providers return (e.g. ElevenLabs Scribe's `jpn`) for every table language: zho, eng, ara, deu, fra, spa, por, ind, ita, kor, rus, tha, vie, jpn, tur, hin, msa, nld, swe, dan, fin, pol, ces, fas, ell, ron, hun, mkd.

Resolution order for a trimmed, lower-cased value: ISO code in the table, then canonical name, then alias.

#### Functions

- `to_canonical_name(value)`: none for none/auto values; the canonical English name for any resolvable value; raises `ValueError` (message suggests an ISO-639-1 code or canonical name) for anything else. The client uses it (as `normalize_language`) to validate `--language` at the CLI edge, except under `--llm-asr`, where the hint is passed through unchanged. Consequently, after validation the client's language is a canonical name.
- `to_iso_code(value)`: none for none/auto values; the ISO code for resolvable values; unknown values pass through lower-cased (the backend rejects them later).
- `SPACELESS_ISO` = ja, zh, yue, th, lo, my, km; `is_spaceless(value)` — true if the language writes without word-separating spaces; false for none and unknown. Used by the live pipeline to join tokenised pieces of a tail preview without spurious spaces.
- `CJK_ISO` = zh, ja, ko, yue; `is_cjk(value)` — false for none and unknown. Used for the romanization default.

Known asymmetries recorded in the module: the table covers only Qwen3-ASR's ~30 languages although Whisper supports ~99, so e.g. `sw` raises client-side even though faster-whisper could handle it; and `to_iso_code` passes unknowns through while `to_canonical_name` raises — the two should fail symmetrically.

### Text helpers (`./utils/text.py`)

#### Punctuation sets and line lengths

| Constant | Members / value |
|---|---|
| `FULLSTOP_MARKERS` | ASCII period, ideographic full stop 。, fullwidth period ．, halfwidth ideographic full stop ｡ |
| `SENTENCE_END_MARKERS` | . ! ? 。 ！ ？ |
| `SOFT_BREAK_MARKERS` | , 、 ， ; ； : ： |
| `CLOSING_PUNCTUATION` | . , ! ? ; : ) ] } 、 。 ， ！ ？ ； ： 」 』 ） 》 〉 】 |
| `OPENING_PUNCTUATION` | ( [ { ' " 「 『 《 〈 【 |
| `SUBTITLE_MAX_LINE_CJK` | 16 characters |
| `SUBTITLE_MAX_LINE_LATIN` | 42 characters |

These are consumed by the SRT/subtitle assembly in `./client/subtitle.py`.

- `contains_cjk(text)`: true if any character is in CJK Unified Ideographs Extension A (U+3400–U+4DBF), CJK Unified Ideographs (U+4E00–U+9FFF), Hiragana/Katakana (U+3040–U+30FF) or CJK Compatibility Ideographs (U+F900–U+FAFF). Hangul and halfwidth katakana are not included, so Korean text gets the Latin limits.
- `max_line_chars(text)`: 16 if `contains_cjk`, else 42. Also used in `./client/vad.py` to pick a CJK vs Latin characters-per-second limit.
- `is_overlong(text)`: length ≥ `max_line_chars(text)` (note: reaching the limit already counts as overlong).
- `strip_trailing_fullstop(text)`: if the last character is a `FULLSTOP_MARKERS` member, removes it and trailing whitespace before it; otherwise returns the text unchanged. Only one marker is removed.

#### `strip_hallucinations(text, threshold=20)`

Collapses runaway repetition that ASR models (whisper-family especially) emit. Constants: `HALLUCINATION_REPEAT_THRESHOLD` = 20, `HALLUCINATION_PATTERN_MAX_LEN` = 20. Used server-side by the faster-whisper backend (on the incoming prompt), the qwen backend (on each output text) and the anime-whisper backend (on the output text). Two passes, character pass first:

1. **Character runs**: any run of the same character longer than the threshold (21+ with the default) is replaced by one copy; shorter runs are kept.
2. **Pattern runs** (recursive): if the text is shorter than twice the threshold it is returned unchanged. Scanning positions i from the start while at least two thresholds' worth of characters remain, for pattern lengths k = 1…20 (stopping when k × threshold would pass the end), the substring of length k at i is a hit if it is immediately repeated so that there are at least `threshold` consecutive copies (20+ with the default — note the off-by-one relative to the character pass, so a character run of exactly 20 is collapsed here). On a hit the run is extended over every further consecutive copy, one copy is emitted, the remainder after the run is processed recursively by the same pattern pass, and scanning stops. Without a hit at i, the character at i is emitted and scanning advances. Any unscanned tail is appended verbatim. Shorter k are tried first, so the smallest repeating unit wins.

Empty input is returned as is.

#### `fold_word_marks(words)`

Turns word-timestamp output that carries punctuation (as separate mark-only tokens or embedded in tokens) into words with internal punctuation preserved in `word` and boundary marks in `trailing`, which is what the entry builder flushes on. Used by the remote (`openrouter`) server backend. If any word has non-empty `trailing`, `attach_punctuation` returns all words without searching the response text, so folding must preserve internal marks itself; text-vs-words spelling differences cannot misplace or duplicate punctuation.

- A "mark" is any character whose Unicode category starts with P (punctuation), Z (separator) or S (symbol).
- Each input dict's token is taken from `word`, else `text` (both keys removed); all other fields are kept; output always uses `word`.
- A token consisting only of marks is dropped: its text is appended to the previous output word's `trailing`, and the previous word's `end` is extended to the max of its end and this token's end (when the token has one). Mark-only tokens before any letter-bearing word are dropped entirely.
- Otherwise the token is split into leading marks, body (first to last non-mark) and trailing marks: leading marks go to the previous word's `trailing`; `word` keeps the body's interior marks verbatim except for the full-width breaks below; `trailing` is the token's existing `trailing` (if any) plus the trailing marks. Thus `3.5`, `1,000`, `12:30`, `don't` and `A+B` remain intact, while `U.S.` becomes `word="U.S"`, `trailing="."`.
- An interior run of marks holding a full-width sentence-end or soft-break mark (`。 ！ ？ 、 ， ； ：`) splits the body there. A provider returns unspaced text as one token (`Hi。Hello。Hello` across several seconds), and removing its marks would glue the letters and lose the sentence ends. Each piece becomes a word of its own with the entire run as its `trailing` (the last piece takes the token's existing `trailing` plus trailing marks), all other fields copied, and the token's `start`–`end` shared between the pieces in proportion to their non-mark character counts when both timestamps are present. Preserved internal marks do not add timing weight. ASCII marks never split (`3.5`, `U.S.`).
- Digits either side of a token boundary are two numbers: a provider returns a number as one token, marks and all (every recorded mai-transcribe, Scribe and Grok response does: `0.8`, `1,500`). The word stream carries no whitespace, so a list (`1, 2`), a sentence end before a digit (`1990. 20`) and a spaced pair (`3 4人`) would otherwise fold into what the entry builder merges as one number. Where a word, its `trailing` and the next word satisfy `joins_number`, a space is appended to that `trailing`. Skipped when no word has any `trailing`: `attach_punctuation` then takes the spacing from the response text, and a whitespace `trailing` would stop it from searching.

#### `joins_number(left, mark, right)`

True when `left`, `mark` and `right` read as one number: `left` ends and `right` starts with a decimal digit, and `mark` is either empty or exactly one of `NUMERIC_SEPARATORS`: `. , : / - + ． ٫ ٬`, or a non-breaking grouping space (U+00A0, U+202F). The empty case is a number a tokenizer split into digits (the forced aligner's Japanese tokenizer turns `1,500` into `1 5 0 0`). Shared by the entry builder, which merges such pieces, and `fold_word_marks`, which keeps token boundaries from reading as one.

#### `attach_punctuation(words, full_text)`

Restores punctuation and whitespace stripped by the forced aligner by walking `full_text` and attaching what lies between words to each word's `trailing`. Used by the client in `./client/transcribe.py` and `./client/client.py`. Output words get `text` and `trailing`; other fields are preserved.

- If any input word already has a non-empty `trailing` (a backend that folded its own marks, e.g. via `fold_word_marks`), every word is returned with `text` = its `text` or `word` and `trailing` as given; `full_text` is not consulted. This includes words whose own `trailing` is empty: their internal punctuation must already be intact, because this path cannot recover it from `full_text`.
- Empty word list or empty `full_text` → words returned with empty `text` and `trailing`.
- Otherwise a cursor walks `full_text`. For each word with a non-empty token:
  - Search window: from the cursor, spanning the token's length + `ATTACH_SEARCH_SLACK` (24) + the total length of currently unmatched ("pending") tokens. Rationale: between two consecutive aligner words the text holds only punctuation and whitespace, so a hit further out is a false one (a one-character CJK token recurs every few characters).
  - If a hit is found but the skipped span (cursor to hit) contains word characters (alphanumeric), it must be confirmed: the next non-empty token must be found within its own length + 24 after the hit; otherwise the hit is rejected.
  - No (confirmed) hit → the word is added to the pending run and the cursor stays.
  - Hit → the skipped span is "leading". If a pending run exists it is settled with that span (below); else, if leading is non-empty and this is not the first word, leading is appended to the previous word's `trailing` (leading text before the very first word is dropped). The word's `text` becomes its token and the cursor advances past it.
  - Settling a pending run with a span: if the span contains word characters, the span stands in for the unmatched words (a spelling difference): their `text` stays empty and the span goes into the last pending word's `trailing` — so the output text is always `full_text` in order, never a token plus its `full_text` spelling twice, and a miss cannot cascade. If the span has no word characters, the tokens were genuinely absent from `full_text`: they keep their own text and the span is appended to the last pending word's `trailing`.
- If no token matched at all, one warning is logged and every word keeps its own text with empty `trailing` (timing survives, punctuation is lost).
- At the end, the remaining tail of `full_text` settles any pending run, or else is appended to the last word's `trailing`. The number of words spelled from the text is logged at debug.

#### `output_newline()`

Returns the `newline=` argument for files SubsVibe writes (SRT output in `./client/subtitle.py`, log files and console reconfiguration in `./utils/logging_config.py`), read from `SUBSVIBE_NEWLINE` at call time (trimmed, lower-cased): `lf` → LF, `crlf` → CRLF, `auto`, unset or unrecognised → none, meaning Python's platform default translation (CRLF on Windows, LF elsewhere).


## Client entry point, transcription transport and file mode

This section covers the client's command line (`./client/client.py`), its transport to the transcription server (`./client/transcribe.py`), the file-mode chunker (`./client/vad.py`) and its per-backend profiles (`./client/chunking.py`), subtitle entry assembly and SRT writing (`./client/subtitle.py`, `./utils/subtitle.py`), the shared audio codec (`./utils/audio_codec.py`) and time formatting (`./utils/time.py`). The live pipeline itself (capture, live VAD, translation, rendering) is specified elsewhere; only the parts of it this code drives are described here.

### Command line (`./client/client.py`)

`main` builds one argparse parser. Every flag, its default and where it applies:

| Flag | Default | Applies to | Meaning |
|---|---|---|---|
| `-i`, `--input FILE` | none | file mode | Audio/video file to subtitle (anything PyAV/FFmpeg decodes). |
| `-o`, `--output FILE` | input path with suffix `.srt` | file mode | Output SRT path. Silently ignored in live mode. |
| `--live` | off | live mode | Capture the default system output via loopback. |
| `--backend NAME` | `TRANSCRIPT_BACKEND`, else server default | all server paths | Session backend, named on every request; also the target of `--load`, `--load-aligner`, `--unload`, `--health`. Not validated client-side (the server rejects unknown names with 400). Help text lists `KNOWN_BACKENDS`. |
| `--model ID` | backend's current model (server-reported); `LLM_ASR_MODEL_ID` (`gemma4:e4b`) with `--llm-asr` | session or `--load` | Model within the backend. On a local backend a different id makes the server switch to it; on `openrouter` it rides each request. |
| `--llm-asr` | off | both modes | Route audio to the LLM endpoint (`LLM_BASE_URL`) as chat completions instead of the transcription server. |
| `--language L` | auto-detect | both | ISO-639-1 code or canonical name. Without `--llm-asr` it is normalised to the canonical English name (`to_canonical_name`); `""`, `auto`, `detect`, `none` mean auto; unknown values are a parser error. With `--llm-asr` it is passed through unchanged. |
| `--prompt TEXT` | none | both | Context prepended to each ASR prompt (or the LLM-ASR system prompt). |
| `--phrases FILE` | none | both, not `--llm-asr` | Repeatable keyword-biasing phrase list (JSON); see Phrase lists. |
| `--phrase-groups NAMES` | every group | with `--phrases` | Comma-separated group names to take from grouped phrase files, in that order. |
| `--context-src FILE` | none | file mode only | Reference `.srt`; its overlapping entries are appended to each chunk's prompt and its entry starts replace VAD as chunk boundaries. Only `.srt` accepted. |
| `--history N` | 0 (off) | both | Append up to the last N committed transcripts to each prompt. Must be >= 0. |
| `--history-seconds T` | 3.0 (`DEFAULT_HISTORY_SECONDS`) | both | Include prior committed entries whose end lies within T seconds before the segment start; 0 disables. Must be >= 0. The default is applied after parsing so an explicit 0 is distinguishable. |
| `--translate [TARGET]` | off; bare flag = `English` | live only | Translate live subtitles; TARGET is free text passed to the LLM. |
| `--translate-prompt TEXT` | none | live + translate | Extra translator system-prompt context. |
| `--translate-prompt-file FILE` | none | live + translate | Repeatable; UTF-8 files, each stripped, non-empty ones joined with a blank line; all-empty yields none. Mutually exclusive with `--translate-prompt`. Read errors are parser errors. |
| `--translate-system-prompt TEXT` | none | live + translate | Experimental full replacement of the translator system prompt; mutually exclusive with `--translate-prompt`. |
| `--translate-history-seconds T` | 120.0 (`LIVE_DEFAULT_TRANSLATE_HISTORY_SECONDS`) when translating | live + translate | Translator history window; >= 0. |
| `--translate-history-multiplier N` | `TRANSLATE_HISTORY_LEN_UPPER_BOUND_MULTIPLIER` (from `./client/llm.py`) | live + translate | Sawtooth growth factor of the translator history; >= 1. |
| `--translate-temperature T` | 0.0 | live + translate | Translator sampling temperature; >= 0. Any non-zero value without `--translate` is an error. |
| `--commit-backend NAME` | `LIVE_COMMIT_ASR_BACKEND`, else none | live only | Hybrid live: backend for final segments. Must be in `KNOWN_BACKENDS`. |
| `--commit-model ID` | `LIVE_COMMIT_ASR_MODEL_ID` (only when the commit backend is the env one), else backend's current | live only | Model for the commit backend. Requires a commit backend. |
| `--commit-llm-model ID` | `LIVE_COMMIT_LLM_MODEL_ID`, else none | live only | LLM for committed lines. |
| `--romaji-llm-model ID` | `LIVE_ROMAJI_LLM_MODEL_ID`, else commit LLM, else `LLM_MODEL_ID` | live, `ja` with romanization on | LLM for the committed-line romaji correction. |
| `--romanize` / `--no-romanize` | on for CJK source languages (ja/zh/ko), off otherwise (including auto-detect) | live only | Show a romanization line. |
| `--theme dark/light` | `dark` | live only | Live UI palette. |
| `--log-level` | `INFO` | all | Console log level (DEBUG/INFO/WARNING/ERROR). |
| `--log-file PATH` | none | all | Also log to a plain-text file. |
| `--log-file-level` | same as `--log-level` | all | Level for the log file. |
| `--health` | off | management | Probe server health and the named/default backend. |
| `--load` | off | management or modifier | Load the backend's ASR model (selecting `--model` first). A step when no session is requested; a warm-up modifier with `--live`/`--input`. |
| `--load-aligner` | off | management | Load only the backend's forced aligner. |
| `--unload` | off | management | Unload ASR + aligner of the `--backend`-named backend, or every backend when `--backend` is not given. |

#### Processing order

`main` processes arguments in this fixed order; each management step prints a result and returns, so later steps never run:

1. Parse. Resolve `--translate-prompt-file` (error if combined with `--translate-prompt`).
2. Configure logging.
3. Normalise `--language` (skipped with `--llm-asr`). A bad language is an error even for management flags.
4. `--health`: call `GET /health`; an unreachable server exits with `error: <message>`. Prints `status: <status>  loaded: <comma list or none>`, then probes `GET /backend` for `--backend` or the session backend (`TRANSCRIPT_BACKEND`); if that probe succeeds it appends `  backend: <name>  model: <id>  model_loaded: <bool>`, otherwise (logged at DEBUG) prints just the first part.
5. Build the lifecycle target: `{backend: --backend or TRANSCRIPT_BACKEND}` when either is set, else empty.
6. `--load` without `--live`/`--input`: `POST /model/load` with the target plus `model` when `--model` is given, timeout 900 s. Prints `<status>: <backend> / <model>`.
7. `--load-aligner`: `POST /aligner/load` with the target, timeout 900 s. Prints `aligner <status> on <backend>`. Runs even when a session flag is also present (the session is dropped).
8. `--unload`: `POST /model/unload` with `{backend}` only when `--backend` was given explicitly (the `TRANSCRIPT_BACKEND` fallback is not used, so an unnamed unload unloads every backend), timeout 30 s. Prints `<status>` plus ` (asr: a, b; aligner: c)` listing what was unloaded. Also preempts a session.
9. Validate `--history` and `--history-seconds` (>= 0); default `--history-seconds` to 3.0.
10. Require `--live` or `--input`, else a parser error naming the management flags.
11. Phrase validation and loading (see Phrase lists).
12. Mode dispatch: `--live` is checked first, so giving both `--live` and `--input` runs live mode and ignores `--input`.

Lifecycle requests (`_lifecycle_request`) go through `server_json`; any failure exits with `error: <server error text>`. Combining two management flags runs only the first in the order above; this is unsupported rather than rejected.

#### Opening an ASR session

`open_asr_session` runs only after the mode's own argument checks (it reaches the server and, with `--load`, may wait on a model load, so bad flags and a missing input file must fail first). Without `--llm-asr` it calls `sync_backend_with_server(backend=--backend, model=--model, load=--load)`; a `RuntimeError` (only possible from the load step) exits with `error: ...`. It then calls `get_asr_client(--llm-asr, --model or server_model)`, returning (client, model, base_url):

- Transcription server: the module-level `transcribe_client` (OpenAI SDK, `TRANSCRIPT_API_KEY`, `TRANSCRIPT_BASE_URL`), model `--model`, else the server-reported current model, else empty (meaning "the backend's current model").
- `--llm-asr`: the shared LLM client from `./client/llm.py` (`LLM_BASE_URL`, default `http://127.0.0.1:11434/v1`, SDK retries disabled), model `--model` else `LLM_ASR_MODEL_ID` (default `gemma4:e4b`). No backend sync and `--load` is not honoured; word timestamps come from the server's aligner, warmed separately by `--load-aligner`.

The base URL is returned for error messages only.

#### Live mode dispatch

Checks, all parser errors: `--context-src` is file-only; `--translate-prompt`, `--translate-system-prompt`, `--translate-history-seconds`, `--translate-history-multiplier` and a non-zero `--translate-temperature` each require `--translate`; `--translate-system-prompt` and `--translate-prompt` are mutually exclusive; numeric bounds as in the table. With `--translate` and no explicit `--translate-history-seconds`, it becomes 120.0.

Romanization is tri-state: an explicit `--romanize`/`--no-romanize` wins, else `is_cjk(language)`.

Hybrid commit route resolution:

- `--commit-model` with neither `--commit-backend` nor `LIVE_COMMIT_ASR_BACKEND` is an error; `--commit-backend`/`--commit-model` with `--llm-asr` is an error.
- Commit backend = empty under `--llm-asr`, else `--commit-backend` or `LIVE_COMMIT_ASR_BACKEND`. Commit model = `--commit-model`, else `LIVE_COMMIT_ASR_MODEL_ID` only if the commit backend equals the env commit backend (an env model never transfers to a different backend). An unknown commit backend (not in `KNOWN_BACKENDS`) is an error.
- Only when a commit backend is set: if no `--model` was given and `LIVE_PROV_ASR_MODEL_ID` is set and the session backend (`--backend` or `LIVE_PROV_ASR_BACKEND`) equals `LIVE_PROV_ASR_BACKEND`, the session model becomes `LIVE_PROV_ASR_MODEL_ID`; the session backend becomes `--backend` or `LIVE_PROV_ASR_BACKEND` (or unset). Without a commit backend the `LIVE_PROV_ASR_*` variables are ignored.
- The session is then opened, and `resolve_commit_route(commit_backend, commit_model)` builds the route (None when no commit backend).

LLM routes: `ja_romaji` is true when romanization is on and the language's ISO code is `ja`. `--romaji-llm-model` without `ja_romaji` is an error. `configure_commit_llm(--commit-llm-model)` is called when translating or `ja_romaji` (otherwise `--commit-llm-model` is silently unused); `configure_romaji_llm(--romaji-llm-model)` is called when `ja_romaji`.

`live_capture` (in `./client/pipeline.py`) then runs with the client, base URL, model, language, prompt, history settings, translator settings, romanize, theme and commit route. `KeyboardInterrupt` logs `stopped`; `APIConnectionError` exits with `error: could not connect to transcription backend at <base_url>`.

#### File mode dispatch

Checks, all parser errors: the input file must exist; every live-only flag (`--translate`, `--translate-prompt`, `--translate-system-prompt`, `--translate-history-seconds`, `--translate-history-multiplier`, non-zero `--translate-temperature`, `--commit-backend`/`--commit-model`/`--commit-llm-model`, `--romaji-llm-model`, `--romanize`/`--no-romanize`, a non-`dark` `--theme`) is rejected; `--context-src` must exist and have suffix `.srt` (case-insensitive). Then the session is opened and `transcribe_file` runs. `APIConnectionError` exits with `error: could not connect to transcription backend at <base_url>`; `APIStatusError` exits with `error: server returned <status>: <message>`.

#### Phrase lists

- `--phrase-groups` without `--phrases` is an error; `--phrases` with `--llm-asr` is an error.
- Group names are split on commas, trimmed, empties dropped; none left means "every group".
- `load_phrases` reads each file (UTF-8 JSON) in command-line order. Accepted shapes: a bare array of strings; an object whose `phrases` is an array; an object whose `phrases` maps group names to arrays. Anything else raises. An ungrouped file is always taken whole; a grouped file contributes every group in file order when no groups were named, else the named groups in the order named. Each item must be a string (else error); items are stripped, empties dropped, and duplicates removed keeping the first occurrence across all files. A named group present in no grouped file is an error.
- An empty result is an error. Otherwise the list becomes the session phrase list, logged with its count; past `PHRASE_LIST_SOFT_MAX` (800, i.e. 80% of mai-transcribe-2's 1000-phrase cap) a warning says the bias is weak this long. The server, not the client, truncates at 1000.
- The list is sent on every transcription request as the form field `phrases`, a JSON array string (non-ASCII kept verbatim).

### Transcription transport (`./client/transcribe.py`)

#### Configuration

| Name | Env var | Default |
|---|---|---|
| `TRANSCRIPT_HOST` | `TRANSCRIPT_HOST` | `127.0.0.1` |
| `TRANSCRIPT_PORT` | `TRANSCRIPT_PORT` | `5183` |
| `TRANSCRIPT_BASE_URL` | `TRANSCRIPT_BASE_URL` | `http://{host}:{port}/v1` (the `/v1` is part of the base; paths are appended to it) |
| `TRANSCRIPT_API_KEY` | `TRANSCRIPT_API_KEY` | `not-needed-locally` |
| `TRANSCRIPT_BACKEND` | `TRANSCRIPT_BACKEND` | empty (server default) |
| `DEFAULT_MAX_INPUT_SECONDS` | — | 180.0 (used only when the server cannot be asked) |
| `FILE_ASR_TIMEOUT_SECONDS` | — | 2100.0 |
| `SERVER_BACKEND_TIMEOUT_SECONDS` | — | 30.0 |
| `SERVER_BACKEND_LOAD_TIMEOUT_SECONDS` | — | 900.0 (a cold load may include a HuggingFace download) |
| `LLM_ASR_MODEL_ID` | `LLM_ASR_MODEL_ID` | `gemma4:e4b` |
| `LLM_ASR_MAX_TOKENS` | — | 512 |
| `COMMIT_ASR_BACKEND` / `COMMIT_ASR_MODEL_ID` | `LIVE_COMMIT_ASR_BACKEND` / `LIVE_COMMIT_ASR_MODEL_ID` | empty (stripped) |
| `PROV_ASR_BACKEND` / `PROV_ASR_MODEL_ID` | `LIVE_PROV_ASR_BACKEND` / `LIVE_PROV_ASR_MODEL_ID` | empty (stripped) |
| `PHRASE_LIST_SOFT_MAX` | — | 800 |

`FILE_ASR_TIMEOUT_SECONDS` is sized for a long-form chunk of up to an hour: the server's remote backend may spend 3 attempts × (300 s upload + 300 s response) plus backoff, about 1806 s.

#### Backend tables

- Segment-trust backends (`_BACKENDS_USE_SEGMENTS`): `faster-whisper` — its own segments become entries.
- Word backends (`_BACKENDS_USE_WORDS`): `qwen`, `anime-whisper`, `openrouter` — entries are built from aligned words (qwen/anime-whisper return one segment covering the whole utterance; openrouter models either zero their segments or follow whisper, and the server's report decides per model).
- `KNOWN_BACKENDS` = sorted segment backends then sorted word backends: `faster-whisper`, `anime-whisper`, `openrouter`, `qwen`. It is used for help text, the commit-backend check and the unknown-backend warning, deliberately not to validate `--backend`.
- `DEFAULT_BACKEND` (`./utils/backend.py`) is `faster-whisper`, shared with the server.

#### Session state

Module-level state, all set at session start:

- Active backend (`active_backend`): the backend entries are post-processed for; initially `TRANSCRIPT_BACKEND` or `DEFAULT_BACKEND`. `set_active_backend` warns once if the name is not in `KNOWN_BACKENDS` (an unknown backend takes the word-aligner path).
- Session backend (`session_backend`): the name sent on each request; initially `TRANSCRIPT_BACKEND`; empty means send nothing.
- Max input seconds (`max_input_seconds`): initially 180.0.
- Long-form flag (`server_long_form`), entries source (`segments`/`words`), max lossless bytes (`server_max_lossless_bytes`): all None until reported.
- Session phrase list.

`adopt_backend_report` applies a `GET /v1/backend` body: session backend = reported `backend` (else unchanged); active backend = session backend or `DEFAULT_BACKEND`; `max_input_seconds` adopted if a positive number; `long_form` if a boolean; `entries_from` if `segments` or `words`; `max_lossless_bytes` = int of a positive number, else None (re-set every call).

`backend_returns_segments` is true when the server reported `entries_from == "segments"`; with no report, when the active backend is in the segment-trust table.

#### JSON transport to the server

`server_json(path, payload, method, timeout)` uses the standard library HTTP client against `TRANSCRIPT_BASE_URL` (trailing slash stripped) + path. The verb defaults to POST with a payload, GET without; a bodyless POST sends an empty body. A JSON payload sets `Content-Type: application/json`. Default timeout 30 s. Every failure raises `RuntimeError`:

- HTTP error: `<path> returned <code>: <detail>`, where detail is the JSON body's `detail` field if the body is a JSON object, else the raw body.
- Connection/OS error: `cannot reach transcription server at <url>: <error>`.
- A 2xx body that is not a JSON object: `<path> returned a non-JSON response: <first 200 bytes>` (treated as a transport failure, e.g. a proxy page).

`get_server_health` is `GET /health`. `get_server_backend(backend, model)` is `GET /backend` with `backend` and `model` query parameters included only when non-empty; it returns `{backend, default, model, supported, model_loaded, aligner_loaded, max_concurrent, max_input_seconds, long_form, entries_from, max_lossless_bytes}`. With `model`, the profile fields describe that model while `model` in the reply stays the current id.

#### `sync_backend_with_server`

1. Wanted backend = trimmed `--backend`, else `TRANSCRIPT_BACKEND` (possibly empty).
2. `GET /backend` for (wanted, model). On failure: session backend = wanted, warn `could not read server backend (...); assuming <wanted or default>`, active backend = wanted or `DEFAULT_BACKEND`, return empty model (requests then send an empty model, meaning the backend's current one). Failure here never aborts.
3. On success, adopt the report; if nothing was wanted, log the server's default backend name.
4. With `load`: payload `{backend: <resolved>}` plus `model` when given. The load request is sent only if a model was given or the report says `model_loaded` is false, with a 900 s timeout. A load failure raises (hard failure: the server answered but could not load).
5. Return the reported current model id (or empty).

#### Request fields

`request_backend_fields(backend=None)` returns the non-OpenAI fields for an SDK transcription call, as `extra_body` (sent as multipart form fields): `backend` = the given name, else the session backend, omitted if empty; `phrases` = the JSON-encoded session phrase list, omitted if empty. Returns nothing when both are absent.

#### Word parsing

`word_from_response(w, offset)` accepts an SDK object or dict and produces `{word, start, end}` with `word` from `word` or else `text`, start/end shifted by `offset` (missing/None treated as 0). A non-empty `trailing` field (punctuation the remote backend folded into the word) is kept, which makes `attach_punctuation` leave the word untouched.

#### Hybrid commit route

`AsrRoute` is an immutable (backend, model, use_segments) triple. `resolve_commit_route(backend, model)` returns None for an empty backend. Otherwise it queries `GET /backend` for that backend/model; the model becomes the given one, else the reported current model, else empty. `use_segments` follows the reported `entries_from` when it is `segments`/`words`, else the client's segment-trust table. An unreachable server only warns (`could not read commit backend ... using defaults`). The route is logged as `live finals transcribe on <backend> / <model or <backend default>> (entries from segments|words)`.

#### `live_transcribe`

Transcribes one live segment and returns (text, entries), with entries in segment-relative seconds. Invariant: non-empty text always yields at least one entry.

- With a route, the request's model is the route's model and the backend field is the route's backend; otherwise the session's.
- Timeout is supplied per call by the caller (the live pipeline passes `LIVE_LAG_TOLERANCE_SECONDS`, 24 s). The transcription client is the SDK default for retries (not overridden for live).
- `want_segments` false (caller needs the segment as one unit): request with `response_format=json`, no timestamps (which also skips qwen/anime-whisper's aligner pass). Text = response text (or the raw string response) stripped and folded to one line; entries = one synthetic entry.
- `want_segments` true: `use_segments` comes from the route, else `backend_returns_segments`; request `response_format=verbose_json` with `timestamp_granularities=[segment]` or `[word]`. Empty text returns ("", []). Segment path: each response segment with non-empty stripped text becomes `{start, end, text}` rounded to 3 decimals. Word path: words via `word_from_response` (no offset), `attach_punctuation` against the unfolded text, then `entries_from_words`.
- `language` and `prompt` are sent only when non-empty.
- Text is then folded to one line (`_single_line`): if it contains line breaks (mai-transcribe-2 breaks after each sentence), the lines are joined with script-aware spacing (`_join_word_tokens`); single-line text is unchanged.
- `_ensure_entries`: entries unchanged if any; else non-empty text yields one entry `[0, segment_duration]` (rounded to 3 decimals); empty text yields none.

#### LLM-ASR (`--llm-asr`)

`build_llm_asr_system_prompt` joins, with blank lines, the non-empty parts in order: the base prompt; `The audio is in <language>.`; `History (recent transcriptions, for context):` + newline + history; `Reference (existing subtitle for this segment, may be inaccurate but use as a guide):` + newline + reference.

`llm_asr_chat_transcribe` sends one chat completion: system message = the system prompt + blank line + `[request_id:<16 random hex chars>]` (a per-request nonce forcing an Ollama cache-slot miss; reused slots sized for the previous audio occasionally tripped a ggml assertion, ollama#15333); user message = an `input_audio` part (base64 WAV, format `wav`) followed by the text `Transcribe this audio.`. Parameters: temperature 0, max_tokens 512, `reasoning_effort="none"` (so the model does not spend its budget thinking), frequency and presence penalties 0 (a transcript must reproduce repetitions). Returns the reply content stripped.

`align_words(base_url, wav, text, language, timeout=120)` posts a hand-built multipart body to `<base_url>/audio/align`: file field `file` (`segment.wav`, `audio/wav`), `text`, `backend` (the session backend, when set), `language` (when set). It returns the response's `words` list (`{text, start, end}`). An HTTP error raises `RuntimeError` with the status and body.

### File-mode transcription (`transcribe_file`)

#### Setup

1. Without `--llm-asr`, the client is re-optioned with timeout 2100 s and zero SDK retries (a retry would re-upload the chunk, and the server already retries remote upstream calls). The LLM-ASR client keeps its own settings.
2. Output path = `--output`, else the input with suffix `.srt`. If it does not exist it is created empty up front, so its creation time records the run's start and its final write's modification time the finish; an existing file is left in place (the final write truncates it in place, preserving its creation time).
3. Audio duration (`_get_audio_duration`): the first audio stream's duration × time base; if the stream carries none (webm/mkv/ogg), the container duration; any failure warns and yields 0.0.
4. With `--context-src`, the reference SRT is parsed (`read_srt`) and used both as prompt context and as chunk boundaries.
5. Chunk profile: `chunk_profile(active backend, server long_form)`; with `--llm-asr`, `chunk_profile(None)` (the default 30/5 s profile). Without `--llm-asr`, if the profile maximum exceeds the server's `max_input_seconds`, the maximum is clamped to it and the minimum becomes `min(min, max/2)` (logged).
6. Lossless budget: the server's `max_lossless_bytes`, only for a long-form profile and not with `--llm-asr`.
7. Log `chunking for <backend|llm-asr>: <min>-<max>s per request[, long-form even split][, under <MB> MB flac]`.
8. Build the `CoarseChunker`.
9. `segment_timed` = not `--llm-asr` and `backend_returns_segments()`. First-entry anchoring is on when `segment_timed` and the profile's `anchor_first_entry`.

#### Per-chunk loop

The cursor starts at 0. While the chunker returns a chunk for the cursor:

1. Encode the chunk's WAV (peak-normalised to its own level) and note the ASR gain.
2. Progress: `committed_until` (end of the last committed entry, monotonic) over the audio duration as a percentage, plus elapsed wall time since start. The rate clock starts at the top of chunk 2 (chunk 1 pays model load); once committed progress has advanced since then, rate = committed audio seconds advanced / wall seconds since the rate clock started, and ETA = remaining audio / rate. Re-transcribed provisional tails therefore count as overhead.
3. History: `select_history(buffer, count=--history, seconds=--history-seconds, now=chunk start)`. The buffer holds (end, text) of committed entries; with a seconds window only entries ending at or after `start - seconds` qualify, and a count keeps the most recent N. History is enabled whenever either bound is positive — so with the defaults (count 0, 3.0 s) file mode feeds the last 3 s of committed text by default.
4. Context: history text = selected texts joined by spaces; reference text = all reference entries overlapping `[chunk start - 3.0, chunk end + 3.0]` (`REFERENCE_CONTEXT_PAD_SECONDS`), joined by newlines.
5. Log one line per chunk: index, start-end, length, cut method, gain (shown as `vad±x,asr±y dB` when the VAD window's gain differs from the chunk's by >= 0.05 dB), progress/rate/ETA, and `hist N entries` / `ref N chars`.
6. Transcribe: a chunk shorter than `MIN_REQUEST_SECONDS` (0.1 s) is not sent (yields no entries). Otherwise the LLM-ASR path or the server path (below).
7. Anchor the first entry when enabled (see First-entry anchoring).
8. `split_provisional` decides the committed entries and the next cursor; log cursor, candidate count, entry counts, and `final` (cursor − chunk start) vs `provisional` (chunk end − cursor) seconds.
9. Append committed entries; advance `committed_until` to max(itself, last committed end); add committed non-empty texts to the history buffer.

After the loop, no entries at all logs `no speech transcribed in <file>` and returns (the pre-created output stays empty). Otherwise it logs chunk/entry totals, audio length, wall span and the steady-state rate, the anchor tally when anchoring was on, sorts entries by start, writes the SRT with duration normalisation only when not `segment_timed`, and prints `subtitles written to: <path>`.

#### Server request paths

Both send the WAV as multipart file `seg_<start:.3f>-<end:.3f>.wav` (`audio/wav`), `response_format=verbose_json`, `language` and `prompt` only when set, plus `request_backend_fields()`. The prompt is `compose_prompt(--prompt, history text, reference text)`: non-empty parts joined by newlines, with no headers (Whisper tokenises its prompt as prior speech).

- Segment-trust (`backend_returns_segments` true): `timestamp_granularities=[segment]`. Each segment (SDK object or dict) with non-empty stripped text becomes an entry with start/end offset by the chunk start, rounded to 3 decimals. No segments but non-empty text: one entry spanning the whole chunk. Neither: none.
- Word-aligner: `timestamp_granularities=[word]`. Words are parsed with `word_from_response` offset by the chunk start; `_words_to_entries` runs `attach_punctuation` with the full text then `entries_from_words`; if that yields nothing, non-empty text becomes one whole-chunk entry.

#### LLM-ASR path

System prompt from `--prompt`, language, history text and reference text; `llm_asr_chat_transcribe`; empty text yields no entries. Word timestamps come from `align_words` against `TRANSCRIPT_BASE_URL`; any exception warns (`alignment failed for segment [...]`) and leaves no words. Words are offset by the chunk start and go through `_words_to_entries` (whole-chunk fallback entry when alignment failed).

#### First-entry anchoring (`anchor_first_entry`, `./client/vad.py`)

Rationale: Whisper's segment timestamps are predicted, so the first segment opens at the head of the audio it was handed and absorbs any leading silence; every later entry has real speech behind it. The chunker's speech detector already measured the onset.

- Empty entries: returned unchanged, no tally. No `speech_start` on the chunk (reference, file-tail, flat-cut and every long-form chunk): tally `no onset`, unchanged.
- Target = max(onset − `ANCHOR_LEAD_IN_SECONDS`, first entry start) — forward-only.
- If target − start < `ANCHOR_MIN_SHIFT_SECONDS` (0.05 s): tally `kept` (DEBUG log).
- Limits on the latest allowed start: entry end − `SRT_MIN_DURATION_SECONDS` (0.5 s, "minimum duration"); and, if the text has any letters/digits (Unicode categories L*/N*, punctuation, symbols and spaces excluded), entry end − chars / max cps ("density"), where max cps is `ANCHOR_MAX_CPS_CJK` if the text contains CJK, else `ANCHOR_MAX_CPS_LATIN`. The binding limit is the earliest. If target exceeds it: tally `refused: <kind>`, unchanged (INFO log) — the VAD and the ASR disagree about the opening, and the ASR's answer at least matches the text.
- Otherwise the first entry's start becomes target rounded to 3 decimals; tally `shifted`. Entry ends are never changed.

| Env var | Default | Meaning |
|---|---|---|
| `ANCHOR_MAX_CPS_CJK` | 11 | Max density after the shift, CJK text (Japanese speech measured ~5 cps median, ~8 at p95) |
| `ANCHOR_MAX_CPS_LATIN` | 20 | Same for non-CJK (English ~12–15 letters/s) |
| `ANCHOR_LEAD_IN_SECONDS` | 0.12 | Lead-in kept before the onset; 0 lands exactly on it |

`format_anchor_stats` summarises as `<n> shifted, <n> refused (<n> <kind>, ...), <n> kept[, <n> without onset]`, counted per chunk (a chunk whose only entry is later discarded still counts).

#### Provisional split and cursor (`split_provisional`)

A chunk's trailing edge is a coarse cut unrelated to sentence structure, so its last entry is likely half-heard.

- If the chunk is marked `final` (it ends at real end of audio) or has at most one entry: commit everything; next cursor = chunk end.
- Otherwise discard the last entry; next cursor = end of the last committed entry (not the discarded entry's start), so committed subtitles and the next chunk's audio tile without a hole. The snap-back is never capped: an implausibly long trailing entry is itself a sign of degraded inference worth re-running.
- Anti-livelock backstop: if that cursor is less than `MIN_PROGRESS_SECONDS` (1.0 s) past the chunk start (degenerate output such as two entries sharing a start, or a sliver first entry), commit everything and move the cursor to the chunk end, with a warning.

### Coarse chunker (`CoarseChunker`, `./client/vad.py`)

A chunk is one ASR request's worth of audio, not a subtitle segment. Successive chunks tile the timeline from 0 to end of file, silence included; the cursor only moves forward. The chunker owes a cut at least the minimum and at most the maximum from the cursor, on a speech onset when one can be found.

Construction requires 0 < min < max (else `ValueError`). A non-positive lossless budget is treated as none; a zero/None duration as unknown. Reference onsets are the reference entries' start times, sorted and de-duplicated.

#### Decoding and buffering

The file's first audio stream is decoded lazily through PyAV and resampled to mono float32 at 16 000 Hz (the resampler is flushed at end of stream). Decoded audio accumulates in a rolling buffer with a known timeline start; `_fill_to(t)` decodes until the buffer covers `t` or end of file, `_trim_to(cursor)` drops audio before the cursor. The Silero model (`load_silero_vad(onnx=True)`) loads on first use and is kept.

Each returned chunk carries `start`, `end`, `method` (detector and abbreviated params, or `reference`, `file-tail`, `flat-cut`), `candidates` (onsets the winning pass found in the window), `vad_gain_db`, and optionally `final` and `speech_start`.

#### Short form (`next_chunk`)

1. Trim to the cursor; fill to cursor + max + min (so end of file within one minimum past the window is discovered).
2. Available = buffered end − cursor; under one sample: done (None).
3. End of file reached and available <= max: return the rest as the final chunk (`file-tail`, `final`, may be shorter than the minimum).
4. Window bounds lo = min, hi = max (relative to the cursor). If end of file is known but the rest does not fit, hi = max(lo, min(hi, available − min)), so the remainder is a whole chunk rather than a hallucination-prone sliver.
5. Reference cut: the latest reference onset in [cursor + lo, cursor + hi] (binary search). If found, return a chunk ending there (`reference`, 1 candidate, no detection, no model load).
6. Otherwise take the audio [cursor, cursor + max], peak-normalise it (max gain 20 dB, target peak 0.99; detection only — the ASR gets its own gain) and run the detector ladder. For each pass, candidates are onsets in [lo, hi]; the first pass with any candidates wins and the chunk ends at cursor + the latest candidate (maximising audio per request). For the speech detectors (silero, webrtcvad) `speech_start` = cursor + the earliest onset that pass found anywhere in the window, rounded to 3 decimals.
7. No pass finds a candidate: flat cut at cursor + hi, with a warning.

#### Detector ladder (`DETECTOR_LADDER`)

Tried in order until one yields a boundary inside the window:

1. Silero, threshold 0.2 (permissive; catches onsets across a quiet gap). Other Silero `get_speech_timestamps` parameters are the library defaults; onsets are span starts in seconds.
2. Silero, threshold 0.8, `min_silence_duration_ms` 50 (splits on phrase-level pauses the permissive pass rides through).
3. webrtcvad, aggressiveness 3 (marks marginal frames unvoiced, giving most re-trigger opportunities). Uses the shared `webrtcvad_speech_timestamps` from `./client/live_vad.py`: 30 ms frames of int16 PCM, a ring of the last 300 ms (10 frames) of verdicts; a span opens when more than 90% of the ring is voiced, back-dated to the ring's head, and closes when more than 90% is unvoiced; a partial final frame is skipped.
4. Energy: no speech model. The band [lo, hi] is split into 20 ms windows (`ENERGY_WINDOW_MS`); the window with the lowest mean absolute amplitude is the seam, placed at its centre. Not a speech onset, so it never sets `speech_start`.

Logged method strings abbreviate params (`thr`, `min_sil_ms`, `aggr`, `min_speech_ms`, `pad_ms`).

#### Long form (`_next_long_form`)

For models taking minutes to an hour per request: split the remaining audio into the fewest equal parts no longer than the maximum, recomputed from the cursor every chunk so each pull-back is absorbed rather than accumulated (61 minutes become two ~30-minute chunks, not 60 + 1). The reference SRT is not consulted.

The plan reserves each boundary's pull-back (`long_form_plan`): a cut lands up to 60 s before its target at a seam, and the next chunk starts back at the re-heard trailing entry, so every boundary but the last gives back up to `LONG_FORM_BOUNDARY_RESERVE_SECONDS` (75 s: the 60 s scan window plus a 15 s `LONG_FORM_REHEAR_SECONDS` allowance). For a per-part capacity C and reserve R (capped at C ÷ 2): remaining ≤ C is one part; otherwise parts = max(2, ceil((remaining − R) ÷ (C − R))) and target = min(C, (remaining + (parts − 1) × R) ÷ parts), so the parts come out even after their pull-backs and the remainder after any pull-back up to R still plans as one part fewer. Planned without the reserve, a part filled near its limit pushed the remainder over by one part (simulated: about 14 % of files under a 37.1 MB budget at typical speech rates gained a part mid-run; with the reserve none do, and the total part count is slightly lower). A longer re-heard entry only costs an extra part.

1. Trim to the cursor. Remaining = duration − cursor. With no usable duration (or non-positive remaining), decode ahead max + min and use what is buffered; nothing buffered means done.
2. (parts, target) = `long_form_plan`(remaining, max).
3. Fill to cursor + target + 60 s (`LONG_FORM_SCAN_SECONDS`) so end of file within that margin is seen. Available under one sample: done. If end of file was reached, the decoded length replaces the estimate and parts/target are recomputed from it.
4. hi = min(target, max, available). Split label `even/<parts>`.
5. Lossless budget (when set): FLAC-measure the candidate part [cursor, cursor + hi] (`_lossless_fit`). If the fitting prefix is shorter than hi and also shorter than the profile's lossless minimum, warn and cut by time (label `even/<parts>,lossy`; the server sends it lossy). Else, with a positive byte rate, plan by bytes too: (byte parts, byte target) = `long_form_plan`(remaining, budget ÷ encoded byte rate). If that needs more parts than the time plan, it replaces parts and target; if it does, or the fitting prefix is shorter than hi, hi = min(target, fitting prefix) (label `even/<parts>,flac`). The average rate plans the remainder with the same boundary reserve, so a part that only just fits does not push the rest over; the prefix that actually fits caps the cut.
6. If parts is 1: decode to end of file and return everything as the final chunk (`file-tail`, `final`).
7. Seam scan window: lo = max(min, hi − 60 s); if that leaves under 1 s, lo = max(0, hi − 60 s). Peak-normalise [cursor + lo, cursor + hi] and run the same detector ladder with candidates in [0, span]; the chunk ends at cursor + lo + the latest candidate; method is `<split label>,<detector params>`. No `speech_start` is recorded.
8. No candidate: flat cut at cursor + hi with a warning (method `<split label>,flat-cut`).

`_lossless_fit(cursor, seconds)` peak-normalises the part the same way `wav` would, builds its FLAC byte timeline, and returns (seconds that fit the budget, bytes per second): the whole part if its total size fits, else the longest prefix under budget (`seconds_within`). An empty timeline returns (seconds, 0). Cost is about one second per hour of audio.

#### WAV for the request

`wav(chunk)` decodes through the chunk end, peak-normalises the chunk's own samples (max 20 dB gain, target peak 0.99, no gain applied when the peak already reaches it, silence untouched), and encodes 16 kHz mono int16 WAV. Returns (bytes, gain dB). A quiet chunk in a loud file thus reaches the ASR at full scale.

### Chunk profiles (`./client/chunking.py`)

`ChunkProfile` fields: `max_seconds` (default 30.0), `min_seconds` (default 5.0), `anchor_first_entry` (default true), `long_form` (default false), `lossless_min_seconds` (default 0.0). The short-form defaults are Whisper-shaped: 30 s is the training window, and below ~5 s the ASR starves for context and hallucinates.

| Backend | max | min | anchor | long form | lossless min |
|---|---|---|---|---|---|
| `faster-whisper` | 30 | 5 | yes | no | 0 |
| `qwen` | 30 | 5 | yes | no | 0 |
| `anime-whisper` | 30 | 5 | yes | no | 0 |
| `openrouter` | 3480 | 600 | no | yes | 900 |
| default (unknown backend, `--llm-asr`) | 30 | 5 | yes | no | 0 |
| generic long form | 3480 | 600 | no | yes | 900 |

Each table row reads env overrides `<PREFIX>_CHUNK_MAX_SECONDS`, `<PREFIX>_CHUNK_MIN_SECONDS`, `<PREFIX>_CHUNK_LOSSLESS_MIN_SECONDS` with prefixes `FASTER_WHISPER`, `QWEN`, `ANIME_WHISPER`, `OPENROUTER` (empty or unset keeps the constant; values read once at import). The default and generic long-form profiles take no overrides.

Long-form rationale: 3480 s sits a couple of minutes under the remote backend's one-hour limit so VBR Opus at 80 kbps stays inside its 50 MB request body; the server's lossless budget usually binds first (about 27 minutes of speech as FLAC). The 600 s minimum only matters for a file barely over one chunk. The 900 s lossless minimum exists because many small lossless parts (each a round trip plus a re-heard trailing entry) cost more than Opus at 80 kbps, which measured within noise of lossless; at the default cap it binds only if `OPENROUTER_JSON_CAP_BYTES` is lowered.

`chunk_profile(backend, long_form)`: None backend → default profile; otherwise the table row (default for an unknown name). If the server reported `long_form` and it disagrees with the row, the generic long-form profile (when long) or the default profile (when short) is used instead — e.g. a whisper model on `openrouter` reported short-form takes the default 30/5 s bounds.

### Word-to-entry segmentation (`entries_from_words`, `./client/subtitle.py`)

Input: words carrying `text`, `start`, `end` and optional `trailing` (punctuation/whitespace after the word), as produced by `attach_punctuation`.

Before segmentation, `_coalesce_numeric_words` merges the pieces of a number into one display word: a word and the next one merge when the first word's text, its `trailing` and the next word's text satisfy `joins_number` and the gap rule below finds no pause between them (measured from the piece before, not from the merged word). The forced aligner delivers numbers in pieces: its Japanese tokenizer splits `0.8`, `1,500` and `12:30` into digits, its Chinese one splits `3.5` at the point, and `attach_punctuation` restores each separator as `trailing`. The separator stays inside the displayed number, so it neither gains spaces nor triggers a sentence or soft break, and the number moves as one word at the cue budget. A merged word takes the first piece's start, the largest end and the last piece's `trailing`; input words are not modified and no timing is interpolated.

Only an exact separator, or nothing, joins: whitespace from the transcript, multi-mark runs, brackets and the full-width breaks (`。 ！ ？ 、 ， ； ：`) keep their boundary behaviour, so a list (`1, 2, 3`), a sentence end before a digit (`1990. 20 years`) and a spaced dash stay apart. Remote words carry no whitespace; `fold_word_marks` spaces every token boundary between digits instead, since a provider returns a number as one token.

Display words are accumulated into a current entry; before appending each word (when the entry is non-empty):

- Gap = word start − previous word end. Flush if gap >= `WORD_GAP_FLUSH_SECONDS` (1.0 s) when the previous word carries a mark (non-empty stripped trailing), or >= `WORD_GAP_FLUSH_UNMARKED_SECONDS` (2.0 s) when it does not (character-level word backends leave second-long pauses inside a word).
- Otherwise, if the accumulated text including the new word would exceed the cue budget (`cue_budget`), flush first.

After appending a word, using its trailing:

- Ends with a sentence-end marker (`. ! ? 。 ！ ？`), looking through trailing brackets, quotes and spaces (`。」`, `."`, `。「`): any run of opening brackets at the trailing's end (`( [ { 「 『 《 〈 【` and spaces) is removed from this word and carried to prefix the next word's text; then flush.
- Else ends with a soft-break marker (`, 、 ， ; ； : ：`) and the accumulated text already fills one line (length >= `max_line_chars`): flush.

Flush builds the text by joining word texts and trailings with script-aware spacing, strips trailing soft-break markers repeatedly, then strips one trailing full stop (`.`, `。`, `．`, `｡`; not `!`/`?`). Non-empty text becomes `{start: first word start, end: last word end}` rounded to 3 decimals — real word boundaries, no proportional interpolation. A carry left after the last word is appended to the final entry.

Line budgets (`./utils/text.py`): `max_line_chars` is 16 for text containing CJK (Hiragana/Katakana, CJK Unified Ideographs and Extension A, Compatibility Ideographs), else 42.

Cue budget (`cue_budget`, `./client/subtitle.py`): `max_line_chars × SRT_MAX_LINES_CJK` (3 lines, 48 characters) for text containing CJK, else `max_line_chars × SRT_MAX_LINES` (2 lines, 84 characters). CJK text has no spaces and character-level word backends report one word per character, so a cut forced at the budget lands inside a word; the third line lets a CJK cue run on to the next sentence-end or soft-break flush, which most reach before the budget.

Script-aware joining (`_join_word_tokens`): tokens are stripped, empties skipped; a token is glued without a space when it starts with closing punctuation, follows opening punctuation or a full-width closing mark, when both neighbours are CJK or CJK joiners (`々〆ゝゞヽヾー`), or when a digit meets CJK on either side; otherwise one space separates. This avoids `3 チーム 11 人`, `甘 々`, `です。 それで` from character-level backends.

### SRT writing (`write_srt`, `./client/subtitle.py`)

Passes, in order:

1. Drop entries whose text is blank; collapse every whitespace run (including newlines, tabs, NBSP, ideographic space) to one space — a blank line inside a cue would end the SRT block early.
2. `_merge_degenerate`: for each maximal run of entries with end <= start (plus following entries sharing the run's pinned start, whatever their end), merge into one entry from max(previous kept entry's end or pinned, pinned) to max(next entry's start, that start); with no next entry, the end is pinned + 0.5 s × run length. Texts are joined with spaces.
3. `_fix_overlaps`: an entry starting at or before the previous end is moved to previous end + 1 ms, its end raised to the new start if needed.
4. `_normalize_durations` — only for non-segment-timed entries (word aligner, LLM-ASR); segment-timed (faster-whisper-style) timings are trusted as-is, sub-minimum durations included:
   - An entry shorter than 0.5 s (`SRT_MIN_DURATION_SECONDS`) is extended to start + 0.5 s, capped at the next start − 0.08 s (`SRT_NEXT_GAP_SECONDS`), never shortened. If still under 0.5 s and a next entry exists, it is merged forward into the next (start = this start, end = next end, texts space-joined) and re-examined.
   - Tail extension: every entry's end is extended by up to 1.0 s (`SRT_TAIL_EXTEND_SECONDS`), capped at the next entry's start − 0.005 s (`SRT_TAIL_EXTEND_GAP_SECONDS`).
5. `_split_overlong`: an entry longer than the cue budget (`cue_budget`: 48 characters with CJK, else 84) is split into pieces of at most that budget. Each split point is chosen within the budget window: after the last sentence-end marker, else after the last soft-break marker, else after the last space (if not at index 0), else a hard cut at the budget. If that yields one piece, or the entry is shorter than 0.5 s × pieces, the entry is kept intact (warning). Otherwise time is shared proportionally to piece length, the last piece ending exactly at the original end.
6. Log entry text length statistics (avg, median, min, max).
7. Write UTF-8 (no BOM), newline per `SUBSVIBE_NEWLINE` (`lf`, `crlf`, or `auto`/unset/unrecognised = platform default): 1-based index, `HH:MM:SS,mmm --> HH:MM:SS,mmm`, wrapped text, blank line. Timestamps round to whole milliseconds before decomposition (so 1422.9996 s becomes `00:23:43,000`), negatives clamp to 0.

Line wrapping (`_wrap_two_lines`): text no longer than the larger of `max_line_chars × SRT_WRAP_RATIO` (2.0) and the cue budget is written on one line — so after step 5 only entries kept overlong get wrapped, and a CJK cue of 33–48 characters takes no line break. Otherwise the break is searched outward from the midpoint (midpoint first, then −k before +k): the first position following a sentence-end or soft-break marker, or sitting on a space; if none, the midpoint. Output is always at most two lines.

### SRT reading and reference overlap (`./utils/subtitle.py`)

`read_srt` reads UTF-8 (BOM tolerated), splits blocks on one or more blank lines, drops whitespace-only lines, and takes the timing line as the first line if it contains `-->` else the second. Timestamps match `H:MM:SS,mmm` or `.mmm` with 1–2 hour digits and 1–3 millisecond digits (right-padded, so `,5` is 500 ms). Malformed or textless blocks are skipped. Text lines are joined with single spaces. Entries are sorted by start.

`overlapping_text(entries, start, end)` selects entries with end > start and start < end (strict), joins their texts with newlines, and returns `{start: first match start, end: last match end, text}`, or None when nothing overlaps or the text is empty.

### Audio codec (`./utils/audio_codec.py`)

Shared by the server's remote backend (which sends these encodings) and the long-form chunker (which measures them), so both see the same bytes for the same samples. Uses PyAV's bundled FFmpeg (no external binary).

- `to_int16`: float32 clipped to [−1, 1] × 32767; int16 passes through.
- Encoding feeds the whole PCM as one 16 kHz mono s16 frame; the encoder re-frames to its block size. Empty end-of-stream packets are skipped.
- `encode_flac`: FLAC in a FLAC container.
- `encode_opus(pcm, bitrate)`: libopus in Ogg, VBR on, `application=voip`.
- `flac_byte_timeline`: after each muxed packet, (seconds encoded so far, cumulative bytes written including the stream header). FLAC blocks are independent, so a prefix's size is the timeline entry at its end within one block (~72 ms).
- `seconds_within(timeline, budget)`: the longest prefix whose cumulative size is <= budget; 0.0 if even the first block exceeds it.

### Time formatting (`./utils/time.py`)

- `format_timestamp(seconds)`: `HH:MM:SS.ss` when at least an hour, `MM:SS.ss` when at least a minute, else `S.ss` (two decimals). Used in logs.
- `format_hms(seconds)`: a duration rounded to whole seconds (negatives clamp to 0), `HH:MM:SS` from one hour, else `MM:SS` (minutes always zero-padded). Used for elapsed time and ETA.


## Transcription server

The transcription server is a FastAPI application (`./server/server.py`) that exposes an OpenAI-Whisper-compatible HTTP API in front of several automatic-speech-recognition (ASR) backends. Every supported backend is served at the same time; each request names the backend (and optionally the model) it wants. Local backends run their model inside a spawned child process (`./server/worker.py`) so their GPU memory can be reclaimed by killing the process. The remote backend (`openrouter`) runs nothing locally: it re-encodes the audio and forwards each request to OpenRouter.

The server process is launched as `./server/server.py` with the repo root on `PYTHONPATH` (`./scripts/server.sh` does this). Modules inside `./server/` import each other as top-level modules (`model`, `worker`, `backends`, `hallucination_filter`); shared helpers come from `./utils/`.

### Process layout and startup

- `main` runs uvicorn on `TRANSCRIPT_HOST` (default `0.0.0.0`) and `TRANSCRIPT_PORT` (default `5183`), with the colourised log configuration from `uvicorn_log_config` in `./utils/logging_config.py`. These two variables are read with plain `os.environ.get`, so an empty `TRANSCRIPT_PORT` fails at start-up rather than falling back.
- The application lifespan (`_lifespan`) does three things on start:
  - Replaces the event loop's default thread pool with one sized for every backend at its concurrency limit plus headroom: `OPENROUTER_MAX_CONCURRENT + (number of local backends) × TRANSCRIPT_MAX_CONCURRENT + 8` threads. With three local backends and the defaults this is 8 + 3 × 2 + 8 = 22. The rationale (from the code): every in-flight transcription holds one pool thread, and Python's default pool (CPU count + 4, at most 32) could be smaller than what the admission gates allow on a small machine, letting a saturated remote backend starve a local one of threads. The sizes are read from `./server/backends/config.py`, not from backend objects, so that start-up does not import every ML framework.
  - Logs the default backend and that nothing is loaded. **No model is loaded at start-up**; models load on first use or on `POST /v1/model/load`.
  - Starts the idle-unload background task (see "Idle unload"). On shutdown the task is cancelled and awaited.
- An HTTP middleware logs, at debug level, the method and path of every request as soon as its headers are received.
- There is no authentication on any endpoint and no CORS configuration. (The client's `TRANSCRIPT_API_KEY` is sent but never checked by this server.)
- Worker children are daemon processes, so they die with the server.

### Audio decoding

Both audio endpoints decode the uploaded file with `decode_audio`:

- The bytes are opened with PyAV (bundled FFmpeg), so any container/codec FFmpeg understands is accepted. Only the first audio stream is decoded.
- Every decoded frame is resampled to planar float, mono, 16 000 Hz; the resampled pieces are concatenated into one float32 array. The resampler is not flushed at end of stream.
- No decoded samples at all raises "could not decode audio".
- Peak normalisation: if the absolute peak exceeds 1.0 the whole signal is divided by the peak; it is then clipped to [-1.0, 1.0]. Signals already within range are left unscaled (no gain is applied to quiet audio).
- Decoding runs in a worker thread (`asyncio.to_thread`). Any exception during decoding becomes HTTP 400 `audio decode failed: <reason>`.
- `duration` values reported by the server are `samples / 16000`, rounded to 3 decimals.

Language form values on both audio endpoints are trimmed and lower-cased; the empty string, `auto`, `detect` and `none` all mean "auto-detect" (passed to the backend as no language).

### Endpoints

| Method and path | Purpose | Admission / locking | Touches idle timer |
|---|---|---|---|
| `GET /health`, `/healthz`, `/v1/health`, `/v1/healthz` | Liveness and what is loaded | none | no |
| `GET /v1/models` | OpenAI-style model list, one entry per backend | none | no |
| `POST /v1/model/load` | Load (and optionally switch) a backend's ASR model | exclusive gate on resident-model backends, then lifecycle lock | yes |
| `POST /v1/aligner/load` | Load a backend's forced aligner | lifecycle lock only | yes |
| `POST /v1/model/unload` | Unload ASR + aligner of one or all backends | exclusive gate per backend, then lifecycle lock | no |
| `GET /v1/backend` | Report one backend and a (backend, model) profile | lifecycle lock | no |
| `POST /v1/audio/transcriptions` | Transcribe (OpenAI-compatible multipart) | one admission slot; exclusive prepare step if switching model | yes, on arrival and on completion |
| `POST /v1/audio/align` | Align supplied text against audio | one admission slot | yes, on arrival and on completion |

#### Health

Returns `status` (always `ok`), `model_loaded` (true when any backend's ASR model is loaded), `loaded` (names of constructed backends whose ASR model is loaded) and `default` (the server default backend name). Only backends already constructed this run are considered; nothing is constructed or loaded by the probe.

#### Models

Returns an OpenAI list object (`object: list`) whose `data` has one entry per supported backend, in registry order (`faster-whisper`, `qwen`, `anime-whisper`, `openrouter`). Each entry carries `id` = the model that backend currently uses for requests naming none (its startup `<BACKEND>_MODEL_ID` until a switch), `object: model`, and `owned_by` = the backend name. It does not construct backends.

#### Lifecycle request body

`POST /v1/model/load`, `/v1/aligner/load` and `/v1/model/unload` accept an optional JSON body with two optional string fields: `backend` and `model` (`model` is read only by `/v1/model/load`). No body, or an omitted/empty `backend`, means the server default backend — except on unload, where an omitted or empty `backend` means every constructed backend. An unknown backend name is HTTP 400 with `unknown backend: '<name>' (supported: ...)`.

#### `POST /v1/model/load`

1. Resolves the backend; trims `model` (blank means none).
2. Decides, at arrival, whether this is a switch: a model was named and it differs from the backend's current model id. `already_loaded` is decided at the same moment (not switching and the ASR model is loaded).
3. The load step runs under the global lifecycle lock:
   - Switching: `_switch_model_locked` (see "Model switching").
   - Not switching and not loaded: loads the backend's ASR model in a thread. On a local backend, a `WorkerCrashed` during load (out of memory, bad model id, missing dependency) becomes HTTP 500 `cannot load '<model>' on <backend>: <last line of the child traceback>`; the backend stays unloaded.
4. On a resident-model backend (all local ones) the load step runs as an exclusive step of that backend's admission gate: it waits for in-flight requests on that backend to drain and holds back new arrivals meanwhile. On `openrouter` it runs directly (no gate).
5. Refreshes the idle timer and returns `status` (`already_loaded` or `loaded`), `backend`, and `model` (the backend's current model id after the step).

Edge cases from the code: on `openrouter`, "loading" only sets a flag and raises a plain `RuntimeError` when `OPENROUTER_API_KEY` is empty; that error is not caught, so it surfaces as a generic HTTP 500, and if it happened during a switch the switched default model is not reverted (the revert path only handles `WorkerCrashed`).

#### `POST /v1/aligner/load`

Under the lifecycle lock (no admission gate): if the backend already has its secondary (aligner) model loaded, refreshes the idle timer and returns `status: already_loaded` plus `backend`; otherwise loads the aligner in a thread, refreshes the idle timer and returns `status: loaded` plus `backend`. On `faster-whisper` and `openrouter` the aligner load is a no-op and they never report a secondary model, so this endpoint always answers `loaded` for them. A crash while loading the aligner is not mapped and surfaces as a generic HTTP 500.

#### `POST /v1/model/unload`

Targets the named backend, or with no (or empty) `backend` every backend constructed so far this run. For each target, in order, as an exclusive step of that backend's admission gate (waiting for its in-flight requests to drain, holding back new arrivals) and then under the lifecycle lock: unloads the ASR model if loaded, then the aligner if loaded. Returns `status` (`unloaded` if anything was unloaded, else `not_loaded`), `backends` (the targets), `asr_unloaded` and `aligner_unloaded` (backend names each step actually unloaded). Unload does not refresh the idle timer. The `model` field is ignored.

#### `GET /v1/backend`

Query parameters `backend` and `model`, both optional. Resolves the backend (unknown name is HTTP 400), trims `model`, and under the lifecycle lock (so the fields come from one consistent moment, never straddling a switch) builds the report. Constructs the backend object if needed but loads nothing.

| Field | Meaning |
|---|---|
| `backend` | Resolved backend name |
| `default` | Server default backend name |
| `model` | Model id the backend uses for requests naming none (not the `?model=` value) |
| `supported` | All supported backend names |
| `model_loaded` | Whether this backend's ASR model is loaded |
| `aligner_loaded` | Whether this backend's aligner is loaded |
| `max_concurrent` | The backend's admission limit (`max_concurrency()`) |
| `max_input_seconds` | Profile: longest audio one request may carry |
| `long_form` | Profile: the model takes minutes to an hour per request (client cuts evenly near the cap) rather than Whisper-style 30 s windows |
| `entries_from` | Profile: `segments` when the backend's own segments are subtitle-shaped, `words` when the client must build entries from word timestamps |
| `max_lossless_bytes` | Profile: largest FLAC encoding the backend forwards losslessly, or `null` when there is no byte bound |

The four profile fields describe the (backend, model) pair: with `?model=` they describe that model instead of the backend's current one. This only changes anything on `openrouter`, where each request carries its own model; every local backend returns the same profile for every model. The bundled client adopts these at session start.

#### `POST /v1/audio/transcriptions`

Multipart form fields:

| Field | Required | Behaviour |
|---|---|---|
| `file` | yes | Audio in any FFmpeg-decodable format. Missing is a FastAPI validation error (422); empty is 400 `empty file` |
| `backend` | no | Backend name; blank or absent = server default; unknown = 400 |
| `model` | no | Model within the backend; trimmed; blank or absent = the backend's current model |
| `language` | no | ISO-639-1 code or language name; blank/`auto`/`detect`/`none` = auto-detect |
| `prompt` | no | Passed to the backend (see per-backend notes for how each uses it) |
| `phrases` | no | SubsVibe extension: a JSON array of strings for keyword biasing |
| `response_format` | no | `json` (default), `verbose_json`, `text`; any other value is answered as `json` |
| `timestamp_granularities` | no | `word` and/or `segment`; repeated field |
| `timestamp_granularities[]` | no | Bracket alias the OpenAI SDK sends; merged with the plain field |
| `temperature`, `chunking_strategy` | no | Accepted for OpenAI compatibility and ignored |

Granularity parsing: each submitted value is first tried as JSON; if it parses to a list, the list's items are added; otherwise the raw string is added. So both repeated plain values and a single JSON-array value work.

Phrase parsing: absent or whitespace-only is "no phrases". Otherwise it must parse as JSON (else 400 `phrases is not JSON: ...`) and be a list of strings (else 400 `phrases must be a JSON array of strings`). Items are trimmed, blanks dropped; an all-blank list is "no phrases".

Processing order:

1. Resolve the backend. Decide the model handling **at arrival**:
   - Resident-model backend (local): if a model was named and differs from the backend's current model, a switch step is prepared (it re-checks under the lifecycle lock, so an earlier request that already switched to the same model makes it a no-op). The backend is called with no per-call model.
   - `openrouter`: the per-call model is the named model, else the backend's current model, pinned now.
2. Refresh the idle timer.
3. Read the file (400 if empty), decode it (400 on failure), normalise the language, parse granularities and phrases.
4. `verbose_json` with neither `word` nor `segment` requested implies `segment`. Word timestamps are requested from the backend only when `word` is in the granularities.
5. Take one slot of the backend's admission gate. With a switch step, the gate first drains and runs the switch exclusively, then admits this request before anyone else (see "Admission control"). The effective model, used later for the hallucination filter, is read after admission.
6. Run the backend's `transcribe_result` in a pool thread.
7. Refresh the idle timer again on completion, because a long transcription can outlast `IDLE_UNLOAD_SECONDS` counted from arrival.
8. Log elapsed time, audio duration and real-time factor.
9. Apply the hallucination filter (see below). A match blanks `text`, `segments` and `words`.
10. Format the response.

Because the switch decision is made at arrival, a request that names the then-current model does not switch, even if a request queued ahead of it switches the backend to another model before it is admitted; it then runs on the other model.

Response formats:

- `text`: a plain-text body containing only the transcript text.
- `verbose_json`: `task` (`transcribe`), `language` (backend-reported language, else the request language, else null), `duration`, `text`, `segments` (always present, possibly empty), and `words` only when `word` granularity was requested.
- `json` (default and any unrecognised format): `text`; plus `segments` when `segment` was requested and the result has segments; plus `words` when `word` was requested and the result has words; and, only when segments or words were included, `language` (if known) and `duration`.

Segment objects carry `text`, `start`, `end`; word objects carry `word`, `start`, `end` (OpenAI `TranscriptionWord` naming). Words from `openrouter` additionally carry `trailing` (punctuation folded off the token, see below). Times are seconds relative to the start of the uploaded audio, rounded to 3 decimals.

Error mapping:

| Condition | Status |
|---|---|
| Unknown backend, empty file, decode failure, malformed `phrases` | 400 |
| `ValueError` raised in the parent process by the backend (e.g. `openrouter` audio over the model's `max_input_seconds`, empty `OPENROUTER_API_KEY`, an unknown language name on `qwen`) | 400 with the message |
| A requested model that fails to load during a switch (selection reverted) | 400 `cannot load model '<id>' on <backend>: <reason>` |
| `RemoteError` from `openrouter` after its own retries | 502 with the upstream detail |
| `WorkerCrashed`: child died mid-inference, the configured default model failed its lazy load, or any exception raised inside the child (including the child-side input-length check on local backends) | 500 `model '<id>' on <backend> failed: <traceback>` |

Note that on the local backends the `max_input_seconds` check runs inside the child process, so over-long audio there surfaces as a 500 (wrapped `WorkerCrashed`) rather than a 400.

#### `POST /v1/audio/align`

Multipart fields: `file` (required), `text` (required), `backend` and `language` (optional). Validation: empty file is 400 `empty file`; whitespace-only text is 400 `empty text`; decode failure is 400. The idle timer is refreshed on arrival and completion. The alignment takes one (non-exclusive) admission slot labelled "alignment" and runs in a pool thread.

- `faster-whisper` and `openrouter` raise `NotImplementedError`, answered as HTTP 501 with a message pointing to word timestamps on the transcription endpoint.
- `qwen` and `anime-whisper` run the shared forced aligner (anime-whisper always aligns as Japanese). Audio over `TRANSCRIPT_MAX_INPUT_SECONDS`, or an unknown language name, is a `ValueError`, answered 400. Empty audio or blank text yields an empty word list.
- An aligner crash is not mapped and surfaces as a generic 500.

The response is `words` and `duration`. The word objects returned here come straight from the aligner child and are keyed `text`, `start`, `end` (not renamed to `word` as on the transcription endpoint). The hallucination filter is not applied.

### Backend registry (`./server/model.py`)

- `SUPPORTED_BACKENDS` is derived from the keys of `DEFAULT_MODEL_IDS` in `./server/backends/config.py`: `faster-whisper`, `qwen`, `anime-whisper`, `openrouter`. Deriving it from that table guarantees every accepted name is constructible.
- `DEFAULT_BACKEND_NAME` is `TRANSCRIPT_BACKEND` read once at import, falling back to `DEFAULT_BACKEND` from `./utils/backend.py` (`faster-whisper`). The fallback lives in `./utils/` because the client needs the identical fallback and cannot import from `./server/`; a disagreement would silently mismatch entry post-processing against the model that produced the text. `faster-whisper` is chosen because it runs without a GPU. The value is not validated at start-up: an invalid name, or a variable set to the empty string (which is not treated as unset here), makes every request that names no backend fail with 400.
- `resolve(name)`: the trimmed name, else the default; raises `ValueError` (mapped to 400 by the server) if not supported.
- Backend objects are constructed lazily on first use (`_get_backend`) by importing the module named in a fixed table (`backends.faster_whisper.FasterWhisperBackend`, `backends.qwen.QwenBackend`, `backends.anime_whisper.AnimeWhisperBackend`, `backends.remote.RemoteBackend`) and calling the class with the backend's current model id. Each object is kept for the rest of the run. Importing lazily means only frameworks in use are loaded. `constructed()` lists the backends built so far; only those can hold anything loaded.
- Per-backend current model: a dictionary of model ids per backend, starting empty, so `resolved_model_id` returns the backend's `<BACKEND>_MODEL_ID` until a switch. There is no server-wide "active" backend or model.
- `switch_model(backend, model_id)`: on a resident-model backend that is loaded, unloads it first; then records the new id and calls the backend's `set_model_id`. The new model lazy-loads later. The caller is responsible for having drained the backend. On `openrouter` it only changes the default for requests naming no model; calls in flight keep theirs.
- All other functions (`profile`, `max_concurrency`, `resident_model`, `load_model`, `unload_model`, `is_model_loaded`, `transcribe_result`, `has_secondary`, `unload_secondary`, `load_aligner`, `align`) take the backend name first and delegate to the backend object, constructing it if necessary. `transcribe_result` passes a per-call model id only for non-resident backends; resident ones are called with none after switching.

### Admission control (`_Admission`)

One `_Admission` gate exists per backend, created on first use with `limit = max_concurrency()` of that backend (fixed for the run). It is an asyncio condition variable with an `in_flight` counter and an `_exclusive_waiting` counter. Waiting requests hold no thread.

- **Normal slot**: a request waits until `in_flight < limit` and no exclusive step is waiting, then increments `in_flight`, runs, and on exit decrements it and wakes all waiters. Waiters are woken in the order they began waiting, so admission is in arrival order. A log line records queueing (when the gate is full or an exclusive step is pending) and the admission delay when it was at least 1 s.
- **Slot with a prepare step** (used by a transcription that must switch model): increments `_exclusive_waiting` (which immediately blocks new normal admissions), waits until `in_flight == 0`, runs the prepare step while still holding the condition's lock (nothing can enter or leave the gate meanwhile), decrements `_exclusive_waiting`, wakes everyone, then takes a slot itself before any other request can be admitted, so the body runs on what the prepare step set up. If the prepare step raises, the exclusive counter is still released.
- **Exclusive step** (`exclusive`): a prepare-step slot with an empty body; used for explicit loads on resident backends, unloads, and idle unloads.
- Because exclusive waiters hold back new arrivals, a steady stream of requests cannot starve a switch or unload.
- Backends never wait on each other: each has its own gate. The only cross-backend serialisation is the global lifecycle lock, held only during lifecycle steps.

### Lifecycle lock (`_lifecycle_lock`)

A single global asyncio lock serialises every model lifecycle transition across all backends: explicit loads, aligner loads, unloads, idle unloads, on-request model switches, and the `GET /v1/backend` report. It ensures a load can never race a concurrent unload. Lazy loads performed inside a transcription (the backend starting its worker because it is not running) are not under this lock; they are protected by the worker's own thread lock.

### Model switching (`_switch_model_locked`)

Called with the lifecycle lock held and the backend drained. It records the previous model id, calls `switch_model` (unloading the resident model), and then loads the new model eagerly in a thread, so a bad model name fails the request that asked for it instead of poisoning the backend for later requests. If the load raises `WorkerCrashed`, the selection is switched back to the previous id (the previous model is not reloaded; it lazy-loads on the next request) and HTTP 400 is raised with the last line of the child's error. Two sessions alternating models on one local backend therefore reload it on every request; the code comments recommend separate backends or the same model.

### Idle unload

- `IDLE_UNLOAD_SECONDS` (default 120) and `IDLE_CHECK_SECONDS` (default 10), both seconds, read with plain `float(os.environ.get(...))`.
- One global "last activity" monotonic timestamp is shared by all backends. It is refreshed by transcription (arrival and completion), alignment (arrival and completion), `POST /v1/model/load` and `POST /v1/aligner/load`. Health, models, backend report and unload do not refresh it.
- The loop sleeps `IDLE_CHECK_SECONDS`; does nothing until the first activity (timestamp still zero); does nothing if the last activity is more recent than `IDLE_UNLOAD_SECONDS`. Otherwise, for every constructed backend with nothing in flight (a busy backend is skipped rather than drained, so its arrivals are not held back), it runs an exclusive gate step that takes the lifecycle lock, re-checks the timer (a load may have refreshed it while waiting), then unloads the secondary/aligner model first and the ASR model second, each only if loaded.
- Because the timer is global, activity on any backend keeps every backend's models resident. Once idle, the exclusive step repeats every check interval for each constructed backend, as a no-op when nothing is loaded.
- Models reload lazily on the next request.

### Model worker (`./server/worker.py`)

Purpose: backends that hold C-level GPU state (CTranslate2 in faster-whisper, HuggingFace models) cannot be destructed safely in-process (the destructor on the wrong thread can crash the whole server, observed as SIGSEGV on Windows). Model load and inference therefore run in a child process, and unloading kills the child; the operating system reclaims its GPU memory unconditionally.

- Processes use the multiprocessing `spawn` context (required on Windows; fork would copy CUDA state from the parent). The child is a daemon named `subsvibe-<name>`.
- **Entry**: a module-level (picklable) callable plus positional arguments, forwarded by `start(*entry_args)`. Backends pass their model id this way, so the model id never goes through the environment. The child calls the entry to build the handler object; heavy framework imports happen only in the child. Configuration constants are re-imported in the child, reflecting the inherited environment at spawn time.
- **Wire protocol** over two multiprocessing queues of pickled tuples: request = (request id, method name, positional args, keyword args); response = (request id, `ok`, result) or (request id, `err`, formatted traceback). A `None` request is the shutdown sentinel. The construction acknowledgement carries request id `None`.
- **Start**: under a per-worker thread lock; a no-op if the child is alive. Spawns the child and blocks until the construction acknowledgement arrives (no timeout). A failed construction (`err`) tears down the queues and raises `WorkerCrashed` "<name> worker failed to initialize" with the child traceback. On success it starts one parent-side reader thread for this child. A later `start` with different arguments only takes effect after `stop`.
- **Child loop**: each incoming request is served on its own daemon thread, which looks the method up on the handler by name and replies `ok` or `err`; any exception, including `ValueError` input checks, is sent back as a traceback string. Calls therefore overlap in the child whenever the handler allows it.
- **Calls** (`call`): refused with `WorkerCrashed` "is not running" if the child is not alive. Otherwise allocates the next request id (a counter starting at 1), registers a pending entry (an event plus status and payload), puts the request on the queue (a queue error deregisters it and raises `WorkerCrashed` "died during <method>"), and waits on the event without a timeout. `ok` returns the result; `err` raises `WorkerCrashed` "worker error in <method>" with the child traceback; anything else (`dead`) raises `WorkerCrashed` "died during <method>" with the reason. Any number of threads may call at once.
- **Reader and dead-child detection**: the reader thread polls the response queue with a 1 s timeout (`_READER_POLL_SECONDS`). On a timeout it checks whether the child is alive; if not, it ends with reason "exited with code <n>". A queue error ends it with "queue closed". Each reply is matched to its pending entry by request id. When the reader ends, every still-pending call is failed with status `dead`. This turns a child that dies without closing its queue into a prompt `WorkerCrashed` for all callers instead of an endless wait.
- **Stop**: under the lifecycle thread lock; a no-op if never started. If the child is alive, best-effort puts the sentinel, then immediately terminates it, joins for up to 10 s (`WORKER_JOIN_TIMEOUT_SECONDS`), kills it if still alive and joins up to 10 s again. Then closes both queues, clears the process and queue references, and fails every pending call with reason "worker stopped".
- **Loaded state** of a local backend is simply "its worker child is alive".

### Backend contract (`./server/backends/base.py`)

Every backend is constructed with the model id to serve and provides:

| Member | Contract |
|---|---|
| `set_model_id(id)` | Select the model the next load uses. The caller unloads first; a running worker keeps the model it was spawned with |
| `load()` | Load the primary model now (otherwise lazily on the next request) |
| `load_aligner()` | Load the secondary/aligner model; no-op where there is none |
| `max_concurrency()` | How many `transcribe_result` calls the server runs at once |
| `resident_model()` | True when one model is loaded at a time (a call for another model needs `set_model_id` first, done with nothing in flight, and calls then pass no model); false when each call carries its own model |
| `transcribe_result(audio, language, prompt, want_words, model_id=None, phrases=None)` | Transcribe float32 mono 16 kHz audio; returns `text`, `language` (string or none), `words` (list of `word`/`start`/`end`) and `segments` (list of `text`/`start`/`end`). `want_words` asks for word timestamps (the expensive part everywhere). `phrases` is a keyword-biasing hint list read only by models with a phrase-list input |
| `align(audio, text, language)` | Align external text; returns a list of timed words |
| `is_loaded()`, `unload()` | Primary model state / release |
| `has_secondary()`, `unload_secondary()` | Secondary (aligner) model state / release |
| `profile(model_id=None)` | How a client should feed the backend for its current model, or for `model_id` on a non-resident backend; must not load anything. Keys: `max_input_seconds` (float), `long_form` (bool), `entries_from` (`segments` or `words`), and optionally `max_lossless_bytes` (int or none) |

### Backend comparison

| Property | `faster-whisper` | `qwen` | `anime-whisper` | `openrouter` |
|---|---|---|---|---|
| Module / class | `./server/backends/faster_whisper.py` `FasterWhisperBackend` | `./server/backends/qwen.py` `QwenBackend` | `./server/backends/anime_whisper.py` `AnimeWhisperBackend` | `./server/backends/remote.py` `RemoteBackend` |
| Default model | `Systran/faster-whisper-large-v3` | `Qwen/Qwen3-ASR-1.7B` | `litagin/anime-whisper` | `microsoft/mai-transcribe-2.5` |
| Runtime | CTranslate2 `WhisperModel` in a worker child | `qwen_asr` `Qwen3ASRModel` in a worker child | transformers ASR pipeline in a worker child | HTTP to OpenRouter, nothing local |
| Resident model | yes | yes | yes | no (model per call) |
| Concurrency | `TRANSCRIPT_MAX_CONCURRENT` (2) | same | same | `OPENROUTER_MAX_CONCURRENT` (8) |
| Parallel inference | yes (CTranslate2 model is thread-safe; two inferences really overlap) | no: GPU work serialised by a parent-side infer lock shared with its aligner | no: same as qwen | yes |
| Word timestamps | native (`word_timestamps`) | Qwen forced aligner | Qwen forced aligner | provider's own words |
| Segments | native, always | only when words requested (one segment spanning all words) | only when words requested (one segment) | one segment spanning all words (shipped specs) |
| `entries_from` | `segments` | `words` | `words` | `words` |
| `long_form` | false | false | false | true for tuned long-form rows, else false |
| `max_input_seconds` | `TRANSCRIPT_MAX_INPUT_SECONDS` (180) | same | same | per model spec (3600 for long-form rows, 180 otherwise) |
| `max_lossless_bytes` | absent (null) | null | null | FLAC budget of the transport (37 116 000 bytes by default) |
| `/v1/audio/align` | 501 | supported | supported (always Japanese) | 501 |
| Language handling | ISO code (`to_iso_code`; unknown values passed through) | canonical English name (`to_canonical_name`; unknown is 400) | ignored, forced Japanese, reports `ja` | ISO code forwarded |
| Prompt | cleaned, then `initial_prompt` | `context` | converted to Whisper `prompt_ids` | dropped (no shipped spec forwards it) |
| Phrases | ignored | ignored | ignored | Azure `phraseList` on mai models only |
| Secondary model | none | Qwen forced aligner child | Qwen forced aligner child | none |

#### `faster-whisper`

- Parent side forwards to a worker named `faster-whisper`; `load` starts it with the model id, `is_loaded` is "worker alive", `unload` stops it. If the worker is not alive at transcription time it is started lazily.
- Child construction: device is `FASTER_WHISPER_DEVICE`, else `cuda` when torch reports CUDA available, else `cpu` (also `cpu` when torch is not importable). Compute type is `FASTER_WHISPER_COMPUTE_TYPE`, else `float16` on CUDA and `int8` otherwise. CPU threads apply only on CPU: `FASTER_WHISPER_CPU_THREADS` when non-zero, else logical CPUs divided by 2 (at least 1) as a physical-core estimate because SMT siblings share execution units and usually hurt int8 GEMM throughput; 0 (unknown CPU count) means CTranslate2's own default (4). On CUDA the thread count passed is 0.
- Transcription (child): empty audio returns an empty result. Audio longer than `TRANSCRIPT_MAX_INPUT_SECONDS` raises (surfacing as 500). The language is mapped to an ISO code. The prompt is passed through `strip_hallucinations` (from `./utils/text.py`: any single character repeated more than 20 times in a row, or any pattern of up to 20 characters repeated 20 or more times, collapses to one copy); a warning is logged when that changed it. The model is called with the language, the cleaned prompt as `initial_prompt`, `condition_on_previous_text` on, beam size `FASTER_WHISPER_BEAM_SIZE`, and word timestamps only when requested. faster-whisper's internal VAD filter is not used (the client always runs VAD).
- Output: each segment gives `start`/`end` (rounded to 3 decimals) and its trimmed text; the full text is the concatenation of the untrimmed segment texts, trimmed. Words (when requested) are trimmed and rounded. `language` is the model's detected (or given) language.

#### `qwen`

- ASR worker `qwen-asr` plus a `QwenAligner` with its own worker; both share one parent-side infer lock, so ASR and alignment calls on this backend never run on the GPU at the same time. Importing the module sets `TRANSFORMERS_VERBOSITY=error` if unset (inherited by children).
- Child construction: `Qwen3ASRModel.from_pretrained` with `max_new_tokens = QWEN_MAX_NEW_TOKENS`; on CUDA `device_map cuda:0`, `bfloat16`, SDPA attention; on CPU `float32` and eager attention.
- Transcription: the language is converted in the parent to a canonical English name (an unsupported value raises `ValueError`, giving HTTP 400). Empty audio returns an empty result. The worker is started lazily if needed. The child enforces `TRANSCRIPT_MAX_INPUT_SECONDS` and calls the model with the audio as a single chunk, the prompt as `context` and the canonical language; it returns per-chunk texts (trimmed) and languages. In the parent each text passes through `strip_hallucinations` and the texts are joined with no separator; the language is the first non-empty language the model reported, as the model names it (not normalised to ISO).
- Without word timestamps the result has empty `words` and `segments`. With them, the aligner runs on the same single-chunk audio with the texts and detected languages (empty string when none); words are renamed from `text` to `word`, and `segments` is one segment from the first word's start to the last word's end carrying the full text (none if there are no words or no text).

#### `anime-whisper`

- Japanese-only ASR (a fine-tune on kotoba-whisper-v2.0). Same worker + aligner + shared infer lock structure as `qwen`.
- Child construction: transformers `automatic-speech-recognition` pipeline; device `cuda` with float16 when available, else `cpu` with float32; `chunk_length_s = ANIME_WHISPER_CHUNK_LENGTH_S`, `batch_size = ANIME_WHISPER_BATCH_SIZE`.
- Transcription: the request language is ignored. The child enforces `TRANSCRIPT_MAX_INPUT_SECONDS` and generates with language Japanese, `no_repeat_ngram_size = ANIME_WHISPER_NO_REPEAT_NGRAM_SIZE`, `repetition_penalty = ANIME_WHISPER_REPETITION_PENALTY`; a non-empty prompt is converted to `prompt_ids` with the pipeline tokenizer and moved to the model device. The parent trims the text and applies `strip_hallucinations`. `language` is always `ja`.
- Word timestamps: the aligner runs with language Japanese; output shaped as for `qwen` (one segment spanning all words).

#### Qwen forced aligner (`./server/backends/_qwen_aligner.py`)

- `QwenAligner` is a parent-side dispatcher owning a worker named `qwen-aligner`; each of `qwen` and `anime-whisper` owns its own instance, so both may hold an aligner child at once. It serialises its calls through the infer lock supplied by its owning backend.
- Child: `Qwen3ForcedAligner.from_pretrained(TRANSCRIPT_ALIGNER_ID)` with the same CUDA/CPU settings as Qwen ASR. Alignment takes lists of (audio, sample rate) chunks, texts and languages; for each result item it emits `text` (trimmed), `start` and `end` (rounded to 3 decimals), keeping an item if its text is non-empty or its end is after its start. Results of all chunks are flattened.
- `align_chunks` lazily starts the worker (so the aligner loads on the first request that needs word timestamps) and calls the child under the infer lock.
- `align_one` (used by `/v1/audio/align`): empty audio or blank text gives an empty list; audio over the given maximum raises `ValueError`; the language is converted to a canonical name (empty when none).
- Helpers: `strip_word_trailing` renames `text` to `word` and keeps only `word`/`start`/`end`; `segments_from_words` builds the single spanning segment described above.

#### `openrouter` (`./server/backends/remote.py`)

Nothing is loaded. `load` refuses when `OPENROUTER_API_KEY` is empty and otherwise sets a "loaded" flag; `unload` clears it; a transcription also sets it. The flag exists only so the lifecycle endpoints and idle unload keep their meaning. `resident_model` is false: `transcribe_result` takes the model id per call (falling back to the backend's current id), and everything model-specific in a call reads that local id, so a concurrent `set_model_id` cannot change a call in flight. Each backend instance reads the base URL, key, timeouts and retry count once at construction.

Per-model spec table (`MODEL_SPECS`, with `DEFAULT_SPEC` for ids not in the table). Fields: `long_form`, `max_input_seconds`, `codec` (`auto`, `opus`, `flac` or `wav`), `transport` (`json` or `multipart`), `trust_segments`, `send_prompt` (default false), `send_language` (default true), `phrase_list_provider` (default none), `transcribe_style` (default none), `profanity_filter` (default none). `entries_from` is `segments` when `trust_segments`, else `words`.

| Model id | long_form | max_input_seconds | codec | transport | trust_segments | send_prompt | send_language | phrase list | transcribe style | profanity filter |
|---|---|---|---|---|---|---|---|---|---|---|
| `microsoft/mai-transcribe-2` | yes | `OPENROUTER_MAX_INPUT_SECONDS` (3600) | auto | json | no | no | yes | `azure` | `verbatim` | `None` |
| `microsoft/mai-transcribe-2.5` | yes | 3600 | auto | json | no | no | yes | `azure` | `verbatim` | `None` |
| `x-ai/grok-stt-2.0` | yes | 3600 | auto | json | no | no | yes | — | — | — |
| `elevenlabs/scribe-v2` | yes | 3600 | auto | json | no | no | yes | — | — | — |
| any other id (`DEFAULT_SPEC`) | no | `TRANSCRIPT_MAX_INPUT_SECONDS` (180) | auto | json | no | no | yes | — | — | — |

Rationale recorded in the code: long-form providers (mai, Grok STT, Scribe) all measured the same shape — minutes to an hour per request in a JSON body, per-character words with punctuation marks as words of their own, and one untimed segment (100 min went through in one 24 MB Opus request). mai segments come back with zeroed timings, hence entries from words. The mai style is pinned to verbatim rather than left to the provider default, and the Azure profanity filter (service default `Masked`, which replaces each profane word with an asterisk run) is pinned to `None` so subtitles carry what was said. OpenRouter accepts `prompt` for every model but only Groq-hosted ones read it, so it is not forwarded. OpenRouter silently passes unknown option keys through, so only measured rows set a phrase-list provider. Unknown ids are fed like a Whisper endpoint, which is safe for any model, only slower than a tuned row.

Codec and body caps:

- Transport body caps: `OPENROUTER_JSON_CAP_BYTES` (50 000 000) for the JSON transport (base64 `input_audio`) and `OPENROUTER_MULTIPART_CAP_BYTES` (25 000 000) for multipart. A 512 000-byte margin is reserved for the other fields (enough for a full 1000 × 50-character CJK phrase list, about 150 kB as UTF-8 JSON).
- Audio payload budget (`payload_budget`): (cap − margin) × 3 ÷ 4 on JSON to allow for base64 inflation (37 116 000 bytes by default), (cap − margin) on multipart (24 488 000).
- `codec = auto` (every shipped row): encode lossless FLAC; if it fits the payload budget, send FLAC; otherwise log a warning ("lossy fallback") and send Opus in an Ogg container at `OPENROUTER_OPUS_BITRATE` (80 000 bit/s), noting the discarded FLAC size and encode time in the request log line. The provider rejects every AAC form; Opus at 80 kbps measured within noise of lossless (32k loses clauses, 64k kept 97.5 % of characters, 80k 98.6 % with nothing known missing, 96k no better), and an hour of 80k Opus fits under the JSON cap. A fixed codec (`opus`, `flac`, `wav`) is used as-is.
- `max_lossless_bytes` in the profile is the payload budget when the codec is `auto`, else none. The client cuts long-form chunks so their FLAC stays under it, so the Opus fallback only catches audio the client did not measure.
- Encoders are the shared ones in `./utils/audio_codec.py` (PyAV's bundled FFmpeg; no external ffmpeg binary): float audio is clipped and scaled to int16; FLAC in a FLAC container; Opus via libopus in Ogg, VBR on, `voip` application tuning; WAV is 16-bit mono 16 kHz. The client uses the same FLAC encoder to measure its cuts, so both sides see the same bytes for the same samples.

Transcription call:

1. Audio shorter than `MIN_REQUEST_SECONDS` (0.1 s) returns an empty result without contacting the provider (the provider answers a bare 400 to an empty file, and the client's chunker can emit a 0-second tail chunk).
2. Audio longer than the spec's `max_input_seconds` raises `ValueError` (HTTP 400). An empty API key raises `ValueError` (HTTP 400).
3. A dropped prompt or dropped phrases are logged once per model id.
4. Encode per the spec. Build the request fields: `model`, `response_format` `verbose_json`, `timestamp_granularities` both `segment` and `word` (words are always requested, whatever the client asked), `temperature` 0.0; `language` as an ISO-639-1 code when the client gave one and the spec forwards it (the bundled client sends canonical names such as "Japanese"; providers take ISO codes); `prompt` only when the spec forwards it.
5. Provider options under `provider.options`: for specs with a style or profanity setting, `azure.enhancedMode.modelOptions.transcribeStyle` and `azure.profanityFilterMode`; for specs with a phrase-list provider and non-empty phrases, `<provider>.phraseList.phrases`. The phrase list is fitted to Azure's caps (measured through OpenRouter: 1001 phrases or one 51-character phrase answer a bare 400): phrases longer than 50 characters (`AZURE_PHRASE_MAX_CHARS`) are dropped, the rest cut to the first 1000 (`AZURE_PHRASE_LIST_MAX`), with one warning per model.
6. JSON transport: the payload goes base64-encoded as `input_audio` with `format` `ogg`, `flac` or `wav`; the body is serialised as raw UTF-8 (not `\u` escapes, halving CJK phrase-list bytes). Multipart transport: one form part per field (list values as repeated `name[]` parts) plus the file part (`audio.ogg`/`audio.flac`/`audio.wav` with matching MIME type). No shipped spec uses multipart; nested option objects would be sent there as their string form.
7. POST to `<OPENROUTER_BASE_URL>/audio/transcriptions` (trailing slash on the base stripped) with `Authorization: Bearer <key>`, the content type and `Accept: application/json`.

Timeouts are phased: the socket starts with `OPENROUTER_UPLOAD_TIMEOUT_SECONDS` (300 s), which bounds connecting and sending the entire body (a near-cap 50 MB body fits 150 s only above about 2.7 Mbit/s upstream, hence 300 s); once the request is sent the socket timeout is switched to `OPENROUTER_TIMEOUT_SECONDS` (300 s), which bounds the wait for the reply and then each read. Long-form models answer an hour chunk in about a minute (mai 100 min in 92 s, Scribe in 117 s); five minutes absorbs slow outliers while a hung provider is still retried. Proxy handling of the standard library opener is kept. The code notes that the client's file-mode timeout must exceed all attempts together.

Retries (`_post`): up to `OPENROUTER_MAX_RETRIES` (2) retries, so 3 attempts by default (a negative setting is treated as 0). Retryable failures:

- HTTP errors with status 5xx or 429;
- connection errors, timeouts, OS errors and malformed or truncated replies (these may already have been billed upstream);
- a 200 response whose JSON contains an `error` object whose `code` is 5xx or 429 (OpenRouter wraps upstream failures, e.g. 524 edge timeout, 529 overloaded, in a 200).

Final (not retried): any other 4xx, a non-JSON body, a JSON body that is not an object, and a wrapped error with any other code. The pause before retry number n is: the previous error's `Retry-After` header when it was given in delta-seconds form (clamped to 0–120 s; the HTTP-date form is ignored; only bare HTTP errors carry it); else 15 s × n for a rate-limited (429) error (`RATE_LIMIT_BACKOFF_SECONDS`); else 2 s × n (`RETRY_BACKOFF_SECONDS`). The pause is a blocking sleep inside the request's thread, so the request keeps its admission slot. After the last attempt the last `RemoteError` is raised (HTTP 502 at the endpoint). Error messages carry the model id, status and up to 500 characters of upstream detail.

Response normalisation:

- `text` is the provider's text, trimmed.
- Words: only dict entries with non-null `start` and `end`, not typed `audio_event` (Scribe's non-speech tags such as "[音楽]"), and not bracketed (a token longer than one character that starts with one of `[`, `(`, `（`, `【` and ends with one of `]`, `)`, `）`, `】`). They then pass through `fold_word_marks` (`./utils/text.py`): leading punctuation, separator and symbol characters go into the previous word's `trailing`, trailing marks into this word's `trailing`, and internal marks remain in `word` unless their run contains a full-width sentence-end or soft-break mark (`。 ！ ？ 、 ， ； ：`). Such runs split the token, become the preceding piece's `trailing`, and divide its duration by non-mark character counts. A mark-only token is dropped, its text appended to the previous word's `trailing` and its end extending the previous word's end; marks before the first word are dropped. A provider returns a number as one token, so a token boundary between digits that would read as one number (`joins_number`) gets a space in its `trailing` (`1, 2` stays a list; see `fold_word_marks`). Words left empty are dropped. Each output word has `word`, `start`, `end` (rounded to 3 decimals) and `trailing`. When any word has non-empty `trailing`, the client's punctuation attachment uses these folded words without searching the response text.
- Segments: with `trust_segments`, the provider's segments with non-empty trimmed text and missing times defaulting to 0; otherwise (every shipped row) one segment spanning the first to last word with the full text. A warning is logged when text came back with neither words nor segments.
- `language`: the provider's reported language as an ISO code, else the request language.
- Each call logs model, audio duration, codec, payload size (plus the fallback note), encode time, request time, word count, `usage.cost` when present, and the phrase count when phrases were sent.

### Hallucination filter (`./server/hallucination_filter.py`)

- Purpose: ASR models emit filler text for pure silence (for example "Thank you.", "ご視聴ありがとうございました") and for non-speech noise or music (BGM stings, channel-promotion overlays). The server blanks a transcription whose entire text is a known such output.
- Two datasets, each toggled at import time: silence (`TRANSCRIPT_SILENCE_FILTER`) and noise (`TRANSCRIPT_NOISE_FILTER`). Both default on; the values `0`, `false`, `off`, `no` (case-insensitive, trimmed) disable a source.
- Normalisation: casefold, then remove whitespace and every character whose Unicode category is punctuation (P*) or symbol (S*), leaving letters, digits and marks ("Thank you." becomes "thankyou").
- Blocklists are built per backend on first use and cached for the run: for each enabled source, the file's entries for that backend are read (a missing or unreadable file logs a warning and contributes nothing), normalised, and the sources are merged by union into model id → ISO language → set of texts.
- Match (`is_hallucination(text, backend, model, language)`): false if the text is empty or both sources are disabled, or if the backend has no entries for the exact model id. If the language (the backend-reported language, else the request language) maps to an ISO code, only that language's set is checked (a language with no entry matches nothing); with no language, the union of all the model's languages is checked. Only a whole-text match after normalisation counts; a hallucination embedded in real speech is never touched.
- The filter runs after every transcription, for every response format, using the effective model id read after admission. A match blanks `text`, `segments` and `words` and is logged.

Data files (`./server/data/`), structure only:

- `silence_hallucinations.json` (built by `./tests/test_silence_hallucinations.py`) and `noise_hallucinations.json` (hand-curated, same structure and matching) are JSON objects keyed by backend name; each backend maps model id → ISO language code → list of observed output strings (an empty list means no hallucination observed). Only backend-named keys are read.
- Reserved keys are ignored by the filter: `_meta` (description, `updated` date, and in the silence file the list of silence `samples` used) and, in the silence file only, `_runs` (backend → model → language → sample file → counts of `runs` and `hallucinated`).
- Current coverage: `anime-whisper` (`litagin/anime-whisper`, `ja`), `faster-whisper` (`Systran/faster-whisper-tiny`, `-base`, `-small`, `-medium`, `-large-v3`, each `en`, `es`, `ja`, `ko`, `zh`) and `qwen` (`Qwen/Qwen3-ASR-1.7B`, same five languages). There are no `openrouter` entries, so remote results are never filtered.

### Configuration reference

Environment helpers (`./utils/env.py`), shared by client and server: `env_str`, `env_int`, `env_float` return the constant default when the variable is unset, empty or whitespace-only, so an env file can list every knob with an empty value as documentation; otherwise the trimmed value (parsed as int/float, a malformed number failing at import). Values in `./server/backends/config.py` are read once at import; worker children re-import the module and see the same inherited environment.

Server process variables (read directly, not through the helpers):

| Variable | Default | Unit / values | Effect |
|---|---|---|---|
| `TRANSCRIPT_HOST` | `0.0.0.0` | address | Bind address |
| `TRANSCRIPT_PORT` | `5183` | port | Bind port |
| `TRANSCRIPT_BACKEND` | `faster-whisper` (`DEFAULT_BACKEND`) | backend name | Default backend for requests naming none |
| `IDLE_UNLOAD_SECONDS` | 120 | seconds | Idle time before models are unloaded |
| `IDLE_CHECK_SECONDS` | 10 | seconds | Idle watcher period |
| `TRANSCRIPT_SILENCE_FILTER` | on | `0`/`false`/`off`/`no` disable | Silence hallucination dataset |
| `TRANSCRIPT_NOISE_FILTER` | on | same | Noise hallucination dataset |

Backend configuration (`./server/backends/config.py`; constant `DEFAULT_<NAME>` holds the built-in value):

| Variable | Default | Read by | Meaning |
|---|---|---|---|
| `TRANSCRIPT_MAX_INPUT_SECONDS` | 180.0 s | local backends, aligner, `openrouter` default spec | Longest audio per request; the client must split |
| `TRANSCRIPT_MAX_CONCURRENT` | 2 (minimum 1) | local backends | Admission limit per local backend; two lets one request's parent-side work overlap another's inference |
| `TRANSCRIPT_ALIGNER_ID` | `Qwen/Qwen3-ForcedAligner-0.6B` | `qwen`, `anime-whisper` | Forced aligner model |
| `FASTER_WHISPER_MODEL_ID` | `Systran/faster-whisper-large-v3` | registry | Startup model of `faster-whisper` |
| `QWEN_MODEL_ID` | `Qwen/Qwen3-ASR-1.7B` | registry | Startup model of `qwen` |
| `ANIME_WHISPER_MODEL_ID` | `litagin/anime-whisper` | registry | Startup model of `anime-whisper` |
| `OPENROUTER_MODEL_ID` | `microsoft/mai-transcribe-2.5` | registry | Startup/default model of `openrouter` |
| `FASTER_WHISPER_DEVICE` | empty (auto) | faster-whisper | `cuda`, `cpu`, or auto-detect |
| `FASTER_WHISPER_COMPUTE_TYPE` | empty (auto) | faster-whisper | CTranslate2 compute type; auto is `float16` on CUDA, `int8` on CPU |
| `FASTER_WHISPER_BEAM_SIZE` | 5 | faster-whisper | Beam size |
| `FASTER_WHISPER_CPU_THREADS` | 0 (auto) | faster-whisper | CPU-only intra-op threads; 0 means logical CPUs ÷ 2 |
| `QWEN_MAX_NEW_TOKENS` | 512 | qwen | Generation cap per request (covers 180 s of speech) |
| `ANIME_WHISPER_NO_REPEAT_NGRAM_SIZE` | 5 | anime-whisper | Generation (model card recommendation) |
| `ANIME_WHISPER_REPETITION_PENALTY` | 1.0 | anime-whisper | Generation |
| `ANIME_WHISPER_CHUNK_LENGTH_S` | 30.0 s | anime-whisper | Pipeline chunk length |
| `ANIME_WHISPER_BATCH_SIZE` | 16 | anime-whisper | Pipeline batch size |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | openrouter | Endpoint base |
| `OPENROUTER_API_KEY` | empty | openrouter | Bearer key; required to load or transcribe |
| `OPENROUTER_MAX_INPUT_SECONDS` | 3600.0 s | openrouter long-form rows | Longest audio per long-form request |
| `OPENROUTER_UPLOAD_TIMEOUT_SECONDS` | 300.0 s | openrouter | Connect + whole-body upload bound |
| `OPENROUTER_TIMEOUT_SECONDS` | 300.0 s | openrouter | Reply wait and per-read bound |
| `OPENROUTER_MAX_RETRIES` | 2 | openrouter | Retries after the first attempt |
| `OPENROUTER_MAX_CONCURRENT` | 8 (minimum 1) | openrouter | Admission limit; bounds open connections and in-flight re-encoded audio (an hour chunk is 115 MB of PCM plus its body), not the provider's own rate limits |
| `OPENROUTER_OPUS_BITRATE` | 80 000 bit/s | openrouter | Opus fallback bitrate |
| `OPENROUTER_JSON_CAP_BYTES` | 50 000 000 | openrouter | JSON body cap; lower it to force Opus sooner |
| `OPENROUTER_MULTIPART_CAP_BYTES` | 25 000 000 | openrouter | Multipart body cap |

Fixed constants (not configurable): sample rate 16 000 Hz; `MIN_REQUEST_SECONDS` 0.1; `AZURE_PHRASE_LIST_MAX` 1000; `AZURE_PHRASE_MAX_CHARS` 50; `RETRY_BACKOFF_SECONDS` 2.0; `RATE_LIMIT_BACKOFF_SECONDS` 15.0; `Retry-After` clamp 120 s; body cap margin 512 000 bytes; `WORKER_JOIN_TIMEOUT_SECONDS` 10.0; `_READER_POLL_SECONDS` 1.0; hallucination repeat threshold 20 and pattern length 20 (`./utils/text.py`); thread pool headroom 8.

### Model download script (`./server/download_models.py`)

Run from `./server/` (via `./scripts/core/download_models.sh`, which `./scripts/setup.sh` and `./scripts/setup.colab.sh` call with `--timestamps`). It resolves the backend from `TRANSCRIPT_BACKEND` (unset or empty means `faster-whisper`; an unknown name fails) and prints it. On `openrouter` it prints that there is no model to download and stops. Otherwise it prints the backend's current model id, loads that model so its weights are downloaded, and then unloads it so the worker child exits. With `--timestamps` it also loads and then unloads the forced aligner `TRANSCRIPT_ALIGNER_ID` on `qwen` and `anime-whisper`; on `faster-whisper` it prints that timestamps are built in and no aligner is needed.


## Setup, scripts and configuration

### Overview

Every operational entry point is a bash script under `./scripts/`. The scripts are written for a POSIX shell: bash on Linux and macOS, Git Bash on Windows. Each one locates the repository root from its own path (the script's directory, walked up one or two levels), so they can be invoked from any working directory, with two exceptions noted below (`./scripts/dev/typecheck.sh` and the tests that use relative paths). All scripts run with bash's strict mode (exit on error, on unset variables, and on a failure anywhere in a pipeline), except the sourced helpers.

Configuration is a single sourced shell file, `./scripts/env.sh`, which every runtime script sources before starting Python. It is local, per-machine and gitignored; `./scripts/env.example.sh` is the tracked template and documents every option. A fresh checkout must copy the template to `./scripts/env.sh` before running `./scripts/setup.sh`, `./scripts/server.sh` or `./scripts/client.sh`, which all source it unconditionally and abort if it is missing. Only `./scripts/core/python.sh` (and the scripts that go through it) tolerates its absence.

The README states that Python 3.14 is required (the lockfile is compiled with Python 3.14).

### Shared helpers (`./scripts/core/`)

- `./scripts/core/venv.sh` — sourced, never executed. Expects the caller to have set the repository root, and sets two variables, the Python interpreter and pip to use. Resolution order:
  1. If `SKIP_VENV` is `1` (Colab), the system interpreter: `python3`, else `python`, from `PATH`; pip likewise `pip3`, else `pip`.
  2. Otherwise the project virtualenv at `./.venv`, checking the Windows layout first (`.venv/Scripts/python` and `.venv/Scripts/pip`, which is what a venv created under Git Bash on Windows has), then the POSIX layout (`.venv/bin/python`, `.venv/bin/pip`).
  3. If neither exists it prints an error telling the user to run `./scripts/setup.sh` and exits with status 1.
  The venv is never "activated"; scripts call the interpreter by absolute path.
- `./scripts/core/python.sh` — runs any Python command (a script path, `-m module`, or `-c code`) with the project interpreter. It sources `./scripts/env.sh` only when the file exists (it may not exist yet during setup, so absence is not an error), then sources `./scripts/core/venv.sh`, then replaces itself with the interpreter, with `PYTHONPATH` set to the repository root (replacing, not appending to, any existing `PYTHONPATH`). It does not change the working directory. This is the standard way to run tests and dev tools.
- `./scripts/core/download_models.sh` — changes into `./server/` and runs `./server/download_models.py` through `./scripts/core/python.sh`, passing its arguments through; see the model download script above for what it fetches.

### Setup scripts

`./scripts/setup.sh` (local machines, with a virtualenv). Steps, in order:

1. Creates the virtualenv at `./.venv` with `python -m venv` (whatever `python` resolves to on `PATH`).
2. Sources `./scripts/core/venv.sh` (to pick up the new venv's interpreter and pip), then `./scripts/env.sh`.
3. Installs PyTorch by evaluating `PYTORCH_INSTALL_CMD` from `./scripts/env.sh`, with the first occurrence of `pip3` in that command replaced by the venv's pip, so the platform-specific wheel (CUDA, ROCm, CPU) lands inside the venv.
4. Installs pip-tools quietly.
5. Re-compiles the lockfile: runs pip-compile on `./requirements.in` to regenerate `./requirements.txt` (so each setup refreshes the pins to the latest versions allowed by `./requirements.in`, rather than only syncing to the committed lock).
6. Runs pip-sync against `./requirements.txt`, which installs exactly the locked set and removes anything else from the venv.
7. Runs `./scripts/core/download_models.sh --timestamps` (model pre-download).
8. Prints that setup is complete and that the next step is `./scripts/server.sh`.

Install order matters: PyTorch is installed before pip-sync. The lockfile pins plain `torch==2.11.0` (torch is not listed in `./requirements.in`; it arrives transitively through `accelerate` and `silero-vad`, as does `torchaudio`). A platform build carries a local version tag (`+cu130`, `+rocm6.2`, `+cpu`), which satisfies the plain pin, so pip-sync keeps the chosen wheel instead of replacing it with the generic PyPI one. To switch platform, edit `PYTORCH_INSTALL_CMD` and re-run setup.

`./scripts/setup.colab.sh` (Google Colab, system interpreter, no virtualenv). Intended for running the transcription server on a Colab GPU while the client runs locally. Steps:

1. If `./scripts/env.sh` does not exist, generates it by copying `./scripts/env.example.sh` and rewriting four lines in place: `PYTORCH_INSTALL_CMD` becomes a plain `pip3 install torch torchvision` (default PyPI wheels on Linux are already CUDA builds), `FASTER_WHISPER_MODEL_ID` becomes `Systran/faster-whisper-large-v3`, `LLM_MODEL_ID` becomes `qwen3.5:9b`, and `IDLE_UNLOAD_SECONDS` becomes 3600 (Colab sessions are long-lived, so models stay in VRAM for an hour). It then appends a Colab block exporting `SKIP_VENV=1`. If `./scripts/env.sh` already exists it is kept untouched.
2. Sources `./scripts/env.sh`, then `./scripts/core/venv.sh` (which, with `SKIP_VENV=1`, resolves the system interpreter and pip).
3. Installs PyTorch via `PYTORCH_INSTALL_CMD` (normally a no-op, since Colab ships a CUDA PyTorch).
4. Installs dependencies with `pip install -r requirements.in` — the unlocked input list, deliberately not pip-sync, because syncing against the system interpreter would uninstall Colab's preinstalled packages.
5. Pre-downloads models with `--timestamps`, as in local setup.

### Run scripts

- `./scripts/server.sh` — sources `./scripts/env.sh`, then `./scripts/core/venv.sh`, exports `PYTHONPATH` as the repository root, and starts `./server/server.py` as a background child process. It installs a trap on interrupt and terminate signals that sends a terminate signal to the Python process and waits for it, then waits on the child. The effect is that Ctrl-C or a terminate signal to the script shuts the server down cleanly and the script's exit follows the server's. Host and port come from `TRANSCRIPT_HOST` / `TRANSCRIPT_PORT`.
- `./scripts/client.sh` — sources `./scripts/env.sh` and runs `./client/client.py` through `./scripts/core/python.sh`, passing every argument through unchanged. Without arguments it runs the client with none. The rest of the file is commented-out example invocations kept as a cheat sheet: file mode (`--input`), with a language hint, with an ASR prompt hint, with `--llm-asr` plus `--context-src` reference subtitles and `--history`, live loopback (`--live --translate`, with language and prompt variants), live and file `--llm-asr` (Gemma-4 e4b via Ollama), and overriding the `--llm-asr` model with `--model`.

### Backend env files (`./scripts/backends/`)

Per-backend settings files, one per backend: `env.faster-whisper.sh`, `env.qwen.sh`, `env.anime-whisper.sh`, `env.openrouter.sh`. Each documents every tunable of its backend (prefixed with the backend's name) with the built-in default shown as a commented line; an unset or empty variable keeps the default from `./server/backends/config.py` (or `./client/chunking.py` for the chunk bounds). They are sourced side by side from the local `./scripts/env.sh`, so every backend's tuning is visible at once — required because the server hosts every backend simultaneously and the client picks a per-backend chunk profile at session start.

These files, and `./scripts/backends/examples/`, are gitignored local config. The tracked template `./scripts/env.example.sh` does not source them; it carries the core per-backend knobs inline instead. A local `./scripts/env.sh` may source them so that every backend's tuning sits side by side. The OpenRouter file is where the remaining `OPENROUTER_*` knobs live (see the reference table below), together with the constraint that the client's file-mode request timeout (`FILE_ASR_TIMEOUT_SECONDS`, 2100 s, in `./client/transcribe.py`) must exceed (retries + 1) × (upload timeout + reply timeout). `./scripts/backends/examples/` holds sample invocations to copy from, not runnable scripts.

### Developer tools (`./scripts/dev/`)

Each `.sh` wrapper runs its matching `.py` through `./scripts/core/python.sh`.

- `check_cpu` — read-only report of CPU features affecting faster-whisper / CTranslate2 throughput: CPU brand, platform, physical vs logical core counts (via psutil if installed, else `/proc/cpuinfo` on Linux or `sysctl` on macOS) and SMT state; a suggested `FASTER_WHISPER_CPU_THREADS` (the physical core count, else half the logical count); a yes/no list of SIMD extensions (AVX2, AVX-512F, AVX-512 VNNI, AVX-VNNI, AVX-512 BF16, AVX-512 FP16, AMX-INT8, AMX-BF16, NEON), from py-cpuinfo when available, else `/proc/cpuinfo` or `sysctl`; and a recommended compute type (int8 with native VNNI; int8 without VNNI when AVX2 or NEON is present; float32 otherwise; bfloat16 listed when native; float16 flagged as not recommended unless AVX-512 FP16 is present). On Windows without py-cpuinfo flag detection is unavailable and it says so.
- `check_cuda` — exit 2 if PyTorch is not installed, exit 1 if CUDA is unavailable or a small device allocation fails; otherwise lists each GPU with its total memory in GB, runs a tiny tensor smoke test and prints the PyTorch version and device count.
- `check_mps` — the macOS equivalent: exit 2 without PyTorch; exit 1 if the MPS backend is absent from the build, not built, not available (requires macOS 12.3+ on Apple Silicon), or the smoke-test allocation fails; otherwise prints the smoke-test result and PyTorch version.
- `typecheck` — a syntax-only check: parses every `.py` file under `client`, `server`, `utils` and `tests` with the standard library parser and prints each syntax error as path, line and column, then a count; exits 1 on any error. The roots are relative to the current directory, so it must be run from the repository root (elsewhere it silently checks zero files). Real type checking is documented as swapping in pyright (installed into the venv) over the same four roots.
- `gen-silence-samples.sh` — requires ffmpeg on `PATH` (errors out otherwise). Generates pure-silence MP3s (16 kHz, mono, 64 kbps) of 1, 2, 3, 5, 10, 15 and 30 seconds into `./tests/samples/` as `silence_<n>s.mp3`, overwriting existing ones. These are gitignored and must be generated after a fresh clone before `./tests/test_silence_hallucinations.py` is run.

### Platform differences

- **Windows**: run scripts from Git Bash. The venv lives in the Windows layout (`.venv/Scripts/`), which `./scripts/core/venv.sh` checks first. Use `127.0.0.1` rather than `localhost` in `TRANSCRIPT_BASE_URL` to avoid the IPv6 loopback delay (the template already does). Loopback capture is native (WASAPI). Console and file line endings default to CRLF unless `SUBSVIBE_NEWLINE` pins them.
- **Linux**: venv in `.venv/bin/`; capture needs PulseAudio running.
- **macOS**: venv in `.venv/bin/`; there is no native loopback, so a virtual device such as BlackHole is required and `LOOPBACK_DEVICE` must name it (e.g. `BlackHole 2ch`); the client suppresses the loopback-unsupported warning the capture library raises on macOS. The template's `PYTORCH_INSTALL_CMD` points at a CUDA wheel index and must be changed. `check_mps` verifies Apple Silicon acceleration.
- **Colab**: system interpreter (`SKIP_VENV=1`), no lockfile sync, larger default models, one-hour idle unload; used for the server only, with the client on the local machine.

### Dependencies (`./requirements.in`)

`./requirements.in` is the human-edited input; `./requirements.txt` is the pip-compile lockfile generated from it (Python 3.14). Roles:

| Package | Role |
|---|---|
| soundcard (0.4.5 or later) | System-audio loopback capture in the client |
| numpy (2.2.3 or later) | PCM buffers and audio arrays throughout |
| silero-vad, with the ONNX CPU extra | Primary voice-activity detector (live and file mode), run on the ONNX CPU runtime |
| webrtcvad | Secondary VAD: live recovery / early-split seam search and file-mode chunking |
| openai | OpenAI SDK for transcription requests and all LLM calls |
| rich | Live terminal subtitle rendering |
| fastapi, uvicorn with the standard extra | Transcription server and its ASGI runner |
| av (PyAV) | Decoding input media to PCM; FLAC/Opus encoding of chunks for the remote backend |
| qwen-asr | Qwen3-ASR backend and the shared Qwen3 forced aligner |
| faster-whisper | faster-whisper (CTranslate2) backend |
| huggingface_hub with the hf_xet extra | Model downloads |
| py-cpuinfo | CPU feature detection in `check_cpu` |
| cutlet, unidic-lite | Japanese romaji (rule-based) with the bundled small dictionary |
| pypinyin | Chinese pinyin romanization |
| anyascii | Generic transliteration for other languages |
| korean-romanizer | Korean romanization |

Torch is intentionally absent from `./requirements.in` (a comment says to install it manually per the PyTorch site, since the build is CUDA-version-specific); see the install-order rule above. pytest is not a dependency: the test bench runs files directly. After editing `./requirements.in`, the lock is refreshed with pip-compile (setup also does this on every run).

### Logging (`./utils/logging_config.py`)

- **Stream setup**: before configuring handlers, both the client and server reconfigure standard output and standard error to UTF-8 with undecodable characters replaced, and pin their newline translation to `SUBSVIBE_NEWLINE` (`lf`, `crlf`, or `auto`/unset/unrecognised meaning the platform default — CRLF on Windows, LF elsewhere). Without this, Python's text mode would write CRLF on Windows into anything stdout is redirected or teed to.
- **Console format** (both sides): coloured lines of time with milliseconds (dimmed, hours:minutes:seconds), level padded to seven characters and coloured per level (DEBUG cyan, INFO green, WARNING yellow, ERROR red, CRITICAL bold red), logger name in bold padded to eighteen characters, then the message, followed by any exception traceback or stack.
- **Client** (`setup_logging`, called from `./client/client.py` and from `./tests/run_file_transcripts.py`): replaces all root handlers with one console handler at the level of `--log-level` (DEBUG, INFO, WARNING or ERROR; default INFO). With `--log-file PATH` it adds a plain-text file handler (UTF-8, no ANSI colours, same layout without colour, newline per `SUBSVIBE_NEWLINE`) at the level of `--log-file-level` if given, else the console level; the root logger is set to the lower of the two, so DEBUG can go to the file while the console stays at INFO. The noisy `httpx` and `httpcore` loggers are capped at WARNING; the `openai` logger is set to INFO.
- **Server** (`uvicorn_log_config`, passed to uvicorn by `./server/server.py`): a dictionary logging config with the same coloured formatter writing to standard error; the root, `uvicorn` and `uvicorn.error` loggers at INFO, `uvicorn.access` at WARNING (per-request access lines suppressed). The server has no log-file or level option.

### `./README.md`

The user-facing overview. It describes the two modes (live subtitles from system audio with optional LLM revision/translation; file mode producing an `.srt` beside the input, with no LLM step, pointing to an external subtitle translator for that), a demo video, the feature list, the live and file pipelines, the setup sequence (copy the env template, set `PYTORCH_INSTALL_CMD`, run setup, server, client), the PyTorch-first install rationale, the `SUBSVIBE_NEWLINE` option, a pointer to the Colab setup script, a pipeline-stage table (input, VAD, transcribe, LLM, subtitle, with live/file applicability), a backend comparison table (Faster Whisper, Qwen3-ASR 1.7B and 0.6B, Anime Whisper — the `openrouter` remote backend is not listed there), a hybrid-live table and example (preview vs committed routes for ASR, translation and romaji correction), and a platform support table (Windows native WASAPI, Linux PulseAudio, macOS BlackHole).

### Environment variable reference

All variables come from `./scripts/env.sh` (template: `./scripts/env.example.sh`). "Template value" is what the template exports; "commented" means the template lists it commented out. "Built-in default" is what the code uses when the variable is unset; for backend tunables an empty value also keeps the default.

**Server binding**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `TRANSCRIPT_HOST` | `0.0.0.0` | server `0.0.0.0`; client `127.0.0.1` | Server bind address. The client uses it only to build a base URL when `TRANSCRIPT_BASE_URL` is unset |
| `TRANSCRIPT_PORT` | `5183` | `5183` | Server port; also interpolated into the template's `TRANSCRIPT_BASE_URL` |

**Transcription backend (shared)**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `TRANSCRIPT_BACKEND` | `faster-whisper` | server: `faster-whisper`; client: none (server decides) | One of `faster-whisper`, `qwen`, `anime-whisper`, `openrouter`. Server: backend for requests naming none. Client: backend a session asks for when `--backend` is absent; the server's resolved answer is then named on every request |
| `TRANSCRIPT_MAX_INPUT_SECONDS` | commented `180` | `180` | Longest audio a local backend accepts per request; reported to the client, which splits before posting. Server-side only (openrouter has its own) |
| `TRANSCRIPT_MAX_CONCURRENT` | commented `2` | `2` (minimum 1) | Transcriptions a local backend runs at once; the rest queue in arrival order |
| `TRANSCRIPT_ALIGNER_ID` | commented `Qwen/Qwen3-ForcedAligner-0.6B` | same | Forced aligner for word/segment timestamps on qwen and anime-whisper; faster-whisper never loads it |
| `TRANSCRIPT_SILENCE_FILTER` | `1` | on | Blank transcripts matching a known silence hallucination for the backend/model/language; `0`, `false`, `off` or `no` disables |
| `TRANSCRIPT_NOISE_FILTER` | `1` | on | Same, for the background noise/music hallucination dataset |

**faster-whisper backend**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `FASTER_WHISPER_MODEL_ID` | `Systran/faster-whisper-medium` | `Systran/faster-whisper-large-v3` | Startup model (CTranslate2 Whisper repos: tiny, base, small, medium, large-v2, large-v3) |
| `FASTER_WHISPER_DEVICE` | empty | empty (auto) | `cuda`, `cpu`, or auto-detect |
| `FASTER_WHISPER_COMPUTE_TYPE` | empty | empty (auto: float16 on CUDA, int8 on CPU) | `float16`, `int8_float16`, `int8` |
| `FASTER_WHISPER_BEAM_SIZE` | `5` | `5` | Decoding beam width |
| `FASTER_WHISPER_CPU_THREADS` | empty | 0 = estimate physical cores (logical / 2) | CPU-only intra-op threads |

**Qwen3-ASR backend**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `QWEN_MODEL_ID` | `Qwen/Qwen3-ASR-1.7B` | same | Startup model |
| `QWEN_MAX_NEW_TOKENS` | `512` | `512` | Generation cap per request |

**Anime Whisper backend**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `ANIME_WHISPER_MODEL_ID` | `litagin/anime-whisper` | same | Startup model (Japanese-only) |
| `ANIME_WHISPER_NO_REPEAT_NGRAM_SIZE` | `5` | `5` | Raise toward 10 if repetition appears |
| `ANIME_WHISPER_REPETITION_PENALTY` | `1.0` | `1.0` | Generation repetition penalty |
| `ANIME_WHISPER_CHUNK_LENGTH_S` | `30.0` | `30.0` | Pipeline chunk length in seconds |
| `ANIME_WHISPER_BATCH_SIZE` | `16` | `16` | Lower on out-of-memory |

**OpenRouter remote backend** (the template lists only the key and model; the rest are documented in `./scripts/backends/env.openrouter.sh`)

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `OPENROUTER_API_KEY` | commented empty | empty | API key, read from the environment only |
| `OPENROUTER_MODEL_ID` | commented `microsoft/mai-transcribe-2.5` (alternatives listed: `x-ai/grok-stt-2.0`, `elevenlabs/scribe-v2`, `openai/whisper-large-v3`) | `microsoft/mai-transcribe-2.5` | Startup model. mai-transcribe, grok-stt-2.0 and scribe-v2 are long-form (up to an hour per request); any other id is fed like Whisper (180 s requests, 30 s file-mode windows) |
| `OPENROUTER_BASE_URL` | — | `https://openrouter.ai/api/v1` | Endpoint |
| `OPENROUTER_MAX_INPUT_SECONDS` | — | `3600` | Longest audio per request; reported on the backend endpoint |
| `OPENROUTER_JSON_CAP_BYTES` | — | `50000000` | Request body cap for the JSON (base64) transport; audio is sent as FLAC while it fits, else Opus |
| `OPENROUTER_MULTIPART_CAP_BYTES` | — | `25000000` | Body cap for the multipart transport |
| `OPENROUTER_OPUS_BITRATE` | — | `80000` | Opus bitrate when FLAC would not fit |
| `OPENROUTER_UPLOAD_TIMEOUT_SECONDS` | — | `300` | Per-attempt bound on sending the body |
| `OPENROUTER_TIMEOUT_SECONDS` | — | `300` | Per-attempt bound on waiting for the reply |
| `OPENROUTER_MAX_RETRIES` | — | `2` | Retries on timeouts, connection errors and 5xx only |
| `OPENROUTER_MAX_CONCURRENT` | — | `8` (minimum 1) | Requests forwarded at once; the rest queue in arrival order |

**Client connection to the transcription server**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `TRANSCRIPT_BASE_URL` | `http://127.0.0.1:${TRANSCRIPT_PORT}/v1` | built from `TRANSCRIPT_HOST` and `TRANSCRIPT_PORT` (`http://127.0.0.1:5183/v1`) | Where the client posts audio |
| `TRANSCRIPT_API_KEY` | `not-needed-locally` | same | Bearer key sent to the server; set a real one for secured remote deployments |

**LLM**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | same (Ollama) | OpenAI-compatible LLM endpoint |
| `LLM_MODEL_ID` | `qwen3.5:4b` | `qwen3.5:4b` | Translation/refinement model (all lines, or previews only under hybrid live) |
| `LLM_API_KEY` | `ollama` | `ollama` | Ollama ignores it but the SDK needs a value |
| `LLM_ASR_MODEL_ID` | `gemma4:e4b` | `gemma4:e4b` | Multimodal model used for transcription under `--llm-asr` (bypasses the transcription server) |

**Hybrid live** (all commented in the template; all unset means a single route)

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `LIVE_COMMIT_ASR_BACKEND` | commented `openrouter` | unset (off) | Backend that transcribes final segments (flag `--commit-backend`); provisionals become preview-only and never commit |
| `LIVE_COMMIT_ASR_MODEL_ID` | commented `x-ai/grok-stt-2.0` | unset (that backend's current model) | Model within the commit backend (`--commit-model`) |
| `LIVE_PROV_ASR_BACKEND` | commented `faster-whisper` | unset | Default for `--backend` in a hybrid session; ignored without a commit backend |
| `LIVE_PROV_ASR_MODEL_ID` | commented `Systran/faster-whisper-medium` | unset | Default for `--model` in a hybrid session; same condition |
| `LIVE_COMMIT_LLM_MODEL_ID` | commented `deepseek/deepseek-v4.1-flash-1017` | unset (off) | LLM for committed-line translation and romaji correction (`--commit-llm-model`); previews keep `LLM_MODEL_ID` |
| `LIVE_COMMIT_LLM_BASE_URL` | commented `https://openrouter.ai/api/v1` | `LLM_BASE_URL` | Commit LLM endpoint |
| `LIVE_COMMIT_LLM_API_KEY` | commented, taken from `OPENROUTER_API_KEY` | `LLM_API_KEY` only when the base URL equals `LLM_BASE_URL` | A different endpoint with no key of its own disables the commit LLM with a warning |
| `LIVE_COMMIT_LLM_REASONING_EFFORT` | commented `none` | `none` | Sent as reasoning effort; use `minimal` or `low` for models that refuse `none` |
| `LIVE_ROMAJI_LLM_MODEL_ID` | commented `qwen3.5:9b` | unset (romaji follows the commit LLM, else `LLM_MODEL_ID`) | Dedicated LLM for the Japanese romaji correction (`--romaji-llm-model`), ahead of the commit LLM |
| `LIVE_ROMAJI_LLM_BASE_URL` | commented `http://127.0.0.1:11434/v1` | `LLM_BASE_URL` (not the commit LLM's) | Romaji LLM endpoint |
| `LIVE_ROMAJI_LLM_API_KEY` | commented `ollama` | `LLM_API_KEY` under the same same-endpoint rule | Romaji LLM key |
| `LIVE_ROMAJI_LLM_REASONING_EFFORT` | commented `none` | `none` | Romaji LLM reasoning effort |

On OpenRouter the commit LLM sends a fixed session id per purpose per run (translate and romaji, each a prefix plus a random id, logged at startup). Remote LLM and server-management calls honour the standard `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY` variables (not in the template's exports; mentioned in its comments).

**Client audio capture**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `LOOPBACK_DEVICE` | commented empty | empty: loopback of the default speaker | Input device to capture, matched by id among all microphones including loopback ones. Required on macOS (e.g. `BlackHole 2ch`) |

**Client file-mode chunking and anchoring**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `FASTER_WHISPER_CHUNK_MAX_SECONDS` / `_MIN_SECONDS` | commented `30` / `5` | `30` / `5` | Upper/lower bound on audio per ASR request when the session backend is faster-whisper |
| `QWEN_CHUNK_MAX_SECONDS` / `_MIN_SECONDS` | commented `30` / `5` | `30` / `5` | Same for qwen |
| `ANIME_WHISPER_CHUNK_MAX_SECONDS` / `_MIN_SECONDS` | commented `30` / `5` | `30` / `5` | Same for anime-whisper |
| `OPENROUTER_CHUNK_MAX_SECONDS` / `_MIN_SECONDS` | — (backend env file) | `3480` / `600` | Long-form bounds; the client clamps the maximum to the server's cap |
| `<BACKEND>_CHUNK_LOSSLESS_MIN_SECONDS` | — | `900` for openrouter, `0` otherwise | Long form only: shortest part worth keeping lossless; a shorter budget-driven part is cut by time and sent lossy |
| `ANCHOR_LEAD_IN_SECONDS` | commented `0.12` | `0.12` | A chunk's first entry start moves onto the VAD speech onset this much early (0 = exactly on it) |
| `ANCHOR_MAX_CPS_CJK` | commented `11` | `11` | Refuse that move if it would make a CJK entry denser than this many letters/digits per second |
| `ANCHOR_MAX_CPS_LATIN` | commented `20` | `20` | Same cap for non-CJK entries |

`--llm-asr` and unknown backends use the 30 / 5 defaults. A `--context-src` reference subtitle replaces coarse VAD wherever it reaches (its entry starts become chunk boundaries).

**Lifecycle, output and install**

| Variable | Template value | Built-in default | Meaning |
|---|---|---|---|
| `IDLE_UNLOAD_SECONDS` | `120` | `120` | Server unloads models (aligner first, then ASR) after this long without requests |
| `IDLE_CHECK_SECONDS` | `10` | `10` | Idle-check interval |
| `SUBSVIBE_NEWLINE` | commented `auto` | auto (CRLF on Windows, LF elsewhere) | Line ending for `.srt` files, `--log-file` logs and console output: `lf`, `crlf`, `auto` |
| `PYTORCH_INSTALL_CMD` | pip install of torch and torchvision from the PyTorch CUDA 13.0 wheel index | — | Command setup evaluates to install PyTorch; must match the machine's platform |
| `SKIP_VENV` | — (appended by the Colab setup) | unset | `1` makes all scripts use the system interpreter instead of `./.venv` |
| `PYTHONPATH` | — | — | Set to the repository root by `./scripts/server.sh` and `./scripts/core/python.sh`; not user-configured |

## Test bench

### Conventions

`./tests/` is a mixed bench, not a pytest suite: pytest is not a dependency and no file uses it. Every file is run directly as a script, normally through `./scripts/core/python.sh` (which sources `./scripts/env.sh`, uses the project interpreter and puts the repository root on `PYTHONPATH`). Each file's module header states what kind of file it is and how to run it. Offline unit tests print `ok` (or `OK`) and fail by assertion or a non-zero exit; probes, harnesses and analyses produce reports or data and never gate anything.

### Files

| File | Kind | What it is and how it runs |
|---|---|---|
| `./tests/test_fold_word_marks.py` | Unit test (offline) | Internal punctuation preservation through folding and subtitle assembly, punctuation attachment with and without existing trailing marks, full-width splitting with non-mark timing weights, and the space given to token boundaries between digits. Run via `./scripts/core/python.sh`; needs no server, model or network |
| `./tests/test_numeric_punctuation.py` | Unit test (offline) | Numbers reaching the entry builder in pieces: forced-aligner pieces in the tokenizers' shapes (Japanese digits, Chinese split at the point) merged into the number the transcript spells; lists, sentence ends, spaced marks, full-width breaks and pauses kept apart; cue budgets, outer times and exact SRT timing; remote tokens through the backend's folding (numbers whole, digits across tokens apart). Synthetic fixtures; no server, model or network |
| `./tests/test_live_hybrid.py` | Unit test (offline) | Hybrid-live configuration surface: commit LLM off unless a model is named, refused on a remote endpoint without its own key, routes only final calls when on; romaji LLM takes romaji calls ahead of it (on the `LLM_*` endpoint and key, reasoning `none` by default); no commit ASR route without a commit backend. Run via `./scripts/core/python.sh`. Pipeline behaviour (preview-only provisionals, session-backend retry) is not covered |
| `./tests/test_llm_batch.py` | Unit test (offline) | Streamed timed-entry translation (`translate_entries` in `./client/llm.py`) with the request layer stubbed by a fake chunk stream: entries handed over as they close, merges/splits, times clamped into the input span with strictly increasing starts, unparseable reply yields nothing. Run via `./scripts/core/python.sh` |
| `./tests/test_phrases.py` | Unit test (offline) | Keyword-biasing phrase-list plumbing: the client's `--phrases` file shapes and the form field added to requests, the server's parse of it, and the remote backend's request body (Azure phrase list under provider options for mai-transcribe models only). Run via `./scripts/core/python.sh` |
| `./tests/test_ja_romaji.py` | Unit/behaviour test (offline) | Pins the configured Japanese romanizer (cutlet on unidic-lite) with exact-match corpora: PASS cases are the contract; KNOWN_BAD cases assert the current wrong output (failure classes A lexicalised particle, B kanji reading ambiguity, C segmentation glitch) so an upstream fix makes the test fail and prompts promotion. Run directly with Python (header) or via `./scripts/core/python.sh`; exits 1 listing failures |
| `./tests/test_ja_romaji_llm.py` | Evaluation harness (live LLM) | Compares rule-based cutlet against the hybrid corrector (`romanize_ja_fix`: cutlet draft, LLM fixes what mis-sounds) on GOOD and KNOWN_BAD blocks, timing each corrector call. Non-deterministic, no assertions, judged by ear. Needs an LLM at `LLM_BASE_URL`; sweep models by setting `LLM_MODEL_ID` per run |
| `./tests/test_silence_hallucinations.py` | Manual integration / data builder | Feeds the silence samples to a running server per model × sample × language × repeat and merges every distinct non-empty output, plus per-sample run counts, into `./server/data/silence_hallucinations.json` (extends, never overwrites). Backend from `TRANSCRIPT_BACKEND`; model list defaults to that backend's common variants, switched via the request's model field. Options for models, samples, languages, repeats (default 3) and output path. Requires the samples from `./scripts/dev/gen-silence-samples.sh` and a server started with `TRANSCRIPT_SILENCE_FILTER=0` |
| `./tests/run_file_transcripts.py` | Batch bench (manual, real models) | File-mode benchmark driven by metadata JSON in `./tests/data/`; see below. Run via `./scripts/core/python.sh`, optionally naming metadata files; no JSON files means a no-op |
| `./tests/test_openrouter_whisper.py` | Manual probe (costs money) | Talks to OpenRouter directly. Default mode: per model, one request per probe shape (json with/without language, verbose_json with segment, word, both, or no language) on the same 30 s window, printed as a table and saved with raw bodies to `./tests/data/openrouter_probe.json`. `--chunked` runs the whole file through the real file-mode path with the ASR client pointed at OpenRouter. Options for input, offset, duration, models, probes, FLAC, language |
| `./tests/test_openrouter_longform.py` | Manual probe (costs money) | Long-form check of mai-transcribe-2 via OpenRouter directly: one-shot vs split at a quiet midpoint seam, Azure diarization and whether multipart forwards provider options, transcribe style, codec and transport choice. Writes per-mode `.srt` and raw `.json` plus a run summary under `./tests/data/`. Has a no-network dry run and a rebuild-from-saved-JSON mode |
| `./tests/openrouter_common.py` | Shared helper, not a test | Helpers imported by the two OpenRouter probes (key and base URL from the `OPENROUTER_*` environment, word normalisation for mai's per-character words) |
| `./tests/test_proxy_ip.py` | Manual network check | Prints the public IP seen through the configured `HTTP(S)_PROXY` using both stacks the client uses (urllib for server-management calls, httpx under the OpenAI SDK). Run after sourcing `./scripts/env.sh` |
| `./tests/test_qwen_aligner.py` | Library try-out | Headerless script that loads the Qwen3 forced aligner on the first CUDA GPU in bfloat16, aligns a short Chinese sentence against a remote sample WAV and prints the result. Needs a GPU and network |

### `./tests/run_file_transcripts.py` in detail

- Each `./tests/data/<name>.json` names one media file (relative to the JSON), a file-level language (ISO code or name; null for auto-detect) and prompt, and a list of runs, each a backend and model. A run may override language and prompt, and may name a phrase-list file (the client's `--phrases` format) with optional phrase groups and a tag; the tag (defaulting to the phrase file's stem) is added to the output name so it does not overwrite the plain run.
- Client and server run in one process without sockets: the client's file mode talks to the server's FastAPI app through Starlette's test client (an httpx client the OpenAI SDK accepts), so every request goes through the real endpoint code (decode, hallucination filter, response shaping); model workers are still the server's spawned child processes.
- Runs are grouped by backend then model across all metadata files, so each model loads once and is unloaded (aligner first, then ASR) before the next group.
- Output per run: `<input stem>.out.<backend>.<model basename>[.<tag>].srt` beside the input. Each run appends one JSON line to `./tests/data/bench_runs.jsonl` (or `--results`): timestamp, input, backend, model, language, phrase settings, output name, media seconds, model-load seconds, transcribe seconds, speed as a multiple of real time, and any error. The file accumulates across invocations.
- Options: filter by `--backend` and `--model` (repeatable), `--skip-existing` for non-empty outputs, `--dry-run` to print the grouped plan, `--log-level` and `--log-file`, `--results`.

### Data layout

- `./tests/data/` — gitignored except `.keep`: test media is large and often copyrighted, so each developer supplies their own. Expected contents: media files plus one metadata JSON per media file for the batch bench; optional hand-kept `<stem>.control.srt` reference subtitles (no script reads them) and `<stem>.phrases.json` phrase lists; bench and probe outputs named `<stem>.out.<backend>.<model>[.<mode or tag>].srt` with matching raw `.json`; `bench_runs.jsonl`; and dated `archive/` snapshots of earlier runs.
- `./tests/samples/` — tracked `.keep` only; the `silence_<n>s.mp3` files (1, 2, 3, 5, 10, 15, 30 s) are generated by `./scripts/dev/gen-silence-samples.sh` and gitignored.

### Agent skills (`./.claude/skills/`)

- `openai-sdk-subsvibe` — guide for OpenAI-SDK use in the client: transcription and chat calls, structured output, streaming, tool calling.
- `transcription-ref` — navigation guide to the upstream reference implementations for server, backend and transcription-API work.
- `webrtcvad` — reference for py-webrtcvad: frame-format constraints, `is_speech`, the triggered-segmenter pattern, and when to use it versus Silero.


## Platform notes and known gaps

### Platforms

| Platform | Capture | Scripts | Notes |
|---|---|---|---|
| Windows | Native WASAPI loopback of the default output device | Git Bash; venv in `.venv/Scripts/` | Use `127.0.0.1`, not `localhost`, in `TRANSCRIPT_BASE_URL` to avoid the IPv6 loopback delay. Line endings default to CRLF unless `SUBSVIBE_NEWLINE` pins them. |
| Linux | PulseAudio monitor via SoundCard; PulseAudio must be running | bash; venv in `.venv/bin/` | — |
| macOS | No native loopback: install a virtual device such as BlackHole and name it in `LOOPBACK_DEVICE` | bash; venv in `.venv/bin/` | The template's `PYTORCH_INSTALL_CMD` targets a CUDA wheel index and must be changed; `./scripts/dev/check_mps.sh` checks Apple Silicon acceleration. |
| Google Colab | Server only (no capture) | `./scripts/setup.colab.sh`, system interpreter | Client runs on the local machine against the Colab server. |

If no loopback device is found, make sure audio output is active.

### Streaming

The server never streams: every transcription request gets exactly one response. Live latency comes from the client's segment cadence, not from token streaming. The only streamed call is the client's committed-line translation (`translate_entries`), which parses LLM output entry by entry.

### Known gaps

Behaviour the code has today that is unintended, unguarded or surprising. Each is described as it currently behaves.

- **Setup re-locks dependencies.** `./scripts/setup.sh` runs pip-compile on every invocation, so a fresh setup can move `./requirements.txt` to newer pins instead of syncing the committed lock.
- **Unfinished utterance at shutdown.** Ctrl+C closes the live VAD without flushing it, so speech still open at that moment never commits.
- **Silently ignored flag combinations.** `--live` with `--input` runs live mode and ignores the file; two server-management flags in one call run only the first in the fixed order; a management flag alongside a session runs the step and drops the session (except `--load`); `--commit-llm-model` without `--translate` or the Japanese romaji correction is unused.
- **Unnamed unload unloads everything.** `--unload` without `--backend` does not fall back to `TRANSCRIPT_BACKEND`; it unloads every backend.
- **Error codes on local backends.** The `max_input_seconds` check runs inside the worker child, so over-length audio on a local backend is a 500, not a 400. On `openrouter`, `POST /v1/model/load` with no API key is an uncaught generic 500, and a model switch that hits it is not reverted.
- **Global idle timer.** One activity timestamp covers all backends, so activity on any backend keeps every backend's models loaded.
- **Empty default backend.** `TRANSCRIPT_BACKEND` set to an empty string on the server is not treated as unset; every request naming no backend then fails with 400.
- **Untimed worker start.** `ModelWorker.start` waits for the child's construction acknowledgement without a timeout.
- **Recovery sidecar buffer.** The live recovery VAD's buffer is emptied only at a VAD finding, so in a long stretch without one it grows without limit and each 0.5 s pass rescans all of it.
- **Recovery-opened segments.** The chunks captured between the recovery pass that found speech and the capture thread accepting it are not added to the segment's audio.
- **Long-form profile fallback.** When the server's `long_form` report disagrees with a backend's chunk-profile row, the client uses a generic profile that ignores the `<BACKEND>_CHUNK_*` overrides.
- **Dead code.** `LIVE_CAPTURE_TICK_FRAMES` is never read; the renderer's `inherit_from` hint never matches.
