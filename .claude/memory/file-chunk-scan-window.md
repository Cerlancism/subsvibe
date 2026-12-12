---
name: file-chunk-scan-window
description: "The `openrouter` remote backend (implemented 2026-10-12) and the long-form even-split chunking it uses: the settings as built (58 min chunks, FLAC when under the 50 MB JSON body else Opus 80k, mai-transcribe-2 verbatim, auto language), the measured OpenRouter/Azure limits and codec acceptance behind them, where each piece lives, and what is still open (--model ordering, hour-long WAV uploads)."
metadata:
  node_type: memory
  type: project
  originSessionId: 1b8b56a3-fc2c-439d-ac89-498a1d5348f8
  modified: 2026-10-20T16:53:05.223Z
---

# The `openrouter` backend and long-form chunking

Builds on the `CoarseChunker` section of [[recovery-vad-webrtcvad]]. The
short-form (30 s) strategy in `./client/vad.py` is unchanged for local
backends; `CoarseChunker._next_long_form` is the second strategy, used when
the server reports `long_form` for its active model.

**Why still chunk on such a backend:** the tail scan lands the chunk end on
a quiet seam instead of a flat cut at the maximum length, and chunking
keeps progress/ETA, bounded retries and the `split_provisional` overlap.
Cost of the scan is secondary.

**Even split (user direction, 2026-10-12):** never greedy. Each chunk
recomputes `parts = ceil(remaining / max)`, `target = remaining / parts`,
and scans only the last `LONG_FORM_SCAN_SECONDS` (60) before the target
with the detector ladder (latest Silero onset wins, energy seam last, flat
cut never seen so far). 61 min -> 2 x ~30.5, not 60 + 1. The reference SRT
is not consulted in this mode. Needs the container duration up front
(`_get_audio_duration`); at EOF the decoded length replaces it. Verified on
the 100 min clip: 2965 s + 3071 s.

## Facts that shape the chunker (measured 2026-10-09, 15 min Japanese clip)

- Silero's `get_speech_timestamps` is stateful: a scan of a sub-band with
  lead-in does not reproduce a scan from the window start. A tail-only scan
  therefore cuts differently from the 30 s chunker; fine for a backend with
  its own chunk size, not a drop-in.
- SRT diffs cannot validate chunker changes: two runs of the same code
  differ by ~1170 diff lines because faster-whisper on GPU is not
  deterministic and the ASR-driven cursor cascades the variance. Compare
  chunker decisions (end, method) directly. mai is not deterministic either:
  same FLAC twice agrees 99.4% of characters.

## Settings as built (2026-10-12; constants in `./server/backends/config.py`)

- **Model** `microsoft/mai-transcribe-2.5` (default since 2026-12-04,
  user's call after the 5 min read alone, 15/100 min samples not re-run;
  `mai-transcribe-2` before), one request per chunk:
  `transcribeStyle: verbatim` sent explicitly on both mai rows since
  2026-12-04 (`transcribe_style` in the spec), no diarization (`provider`
  carries the style and the phrase list, see [[mai-phrase-list]]). `prompt` is
  dropped (`send_prompt=False` in the spec). `language` is forwarded only
  when the client gives one; otherwise detected (returned `ja`).
- **Spec table** `MODEL_SPECS` in `./server/backends/remote.py`, keyed by
  model id: `long_form`, `max_input_seconds`, `codec`, `transport`,
  `trust_segments`, `send_prompt`, `send_language`. Unknown ids get
  `DEFAULT_SPEC` (short-form, 180 s, FLAC, entries from words). A whisper
  row later is one entry with `trust_segments=True`; the client then takes
  the short-form profile because the server reports `long_form: false`.
- **Chunking**: `openrouter` row in `./client/chunking.py` = the
  `LONG_FORM_PROFILE` (max 3480 s, min 600 s, `anchor_first_entry=False`,
  `long_form=True`), env `OPENROUTER_CHUNK_MAX_SECONDS` / `_MIN_SECONDS`.
  3480 keeps VBR Opus under the 50 MB body. `transcribe_file` clamps the
  maximum to the server's reported cap. Chunks under `MIN_REQUEST_SECONDS`
  (0.1 s) are not sent.
- **Encode** (changed 2026-10-18): spec codec is `"auto"` - `encode_for` in
  `remote.py` tries lossless FLAC first (~1.4 MB/min, 7.5 MB for 5.5 min)
  and falls back to `encode_opus` only when the base64 body would pass the
  transport cap (`OPENROUTER_JSON_CAP_BYTES` 50 MB / `_MULTIPART_` 25 MB in
  `config.py`, less `_CAP_MARGIN_BYTES` in `remote.py`: 512 kB since
  2026-11-15, was 256 kB, raised so a full phrase list fits beside the
  audio). JSON budget = (50 MB - margin) x 3/4 for base64 = ~37.1 MB of
  FLAC, i.e. FLAC up to ~26 min per request at 1.4 MB/min. Verified
  2026-10-18: mai, whisper-large-v3, grok-stt, scribe-v2 all accept FLAC on
  the JSON transport. Opus: PyAV bundled libopus (no ffmpeg binary), 80 kbps
  VBR, `application=voip`, 16 kHz mono, Ogg, ~0.6 MB/min, 1.2 s per 7 min.
  The per-request log line names the codec sent, its MB, and the FLAC size
  and time it fell back from. Same day: the budget is reported as
  `max_lossless_bytes` on `GET /v1/backend` (`lossless_budget` in
  `remote.py`, ~37.1 MB) and `CoarseChunker._next_long_form` (`_lossless_fit`)
  FLAC-encodes each candidate part via the shared `utils/audio_codec.py`
  (`flac_byte_timeline`: byte-exact against the server's encoder), re-divides
  the remainder by the measured byte rate and caps the cut at the prefix that
  fits, then runs the usual seam scan. 100-min sample: 4 parts of ~25 min,
  method `even/4,flac,silero,...`, all sent as FLAC. `OPENROUTER_MAX_INPUT_SECONDS`
  stays the hard time cap above it. `LONG_FORM_LOSSLESS_MIN_SECONDS` (900,
  env `<BACKEND>_CHUNK_LOSSLESS_MIN_SECONDS`) in `./client/chunking.py`: a
  part the budget would cut shorter than that is cut by time and sent lossy
  (method `even/N,lossy`; server logs the Opus fallback as a warning). FLAC
  on 16 kHz mono can't exceed raw PCM, so ~19 min always fits the default
  budget and the guard only binds with a lowered `OPENROUTER_JSON_CAP_BYTES`.
- **Reserved plan** (2026-12-07): `long_form_plan` in `./client/vad.py`
  plans parts and target (time cap and byte budget alike) with each
  boundary's pull-back reserved (`LONG_FORM_BOUNDARY_RESERVE_SECONDS` = 60 s
  seam scan + 15 s re-heard entry): parts = ceil((rem - R) / (C - R)),
  target = (rem + (parts - 1) R) / parts. Before, a part filled near its
  limit plus the seam/re-hear pull-back pushed the remainder over by one
  part (simulated ~14 % of files at 37.1 MB / 23 kB/s gained a part
  mid-run; now 0 %, total parts slightly lower). Rejected first: a 35 MB
  server-side target with headroom - it only moved which file lengths
  tipped over; the budget stays as big as possible (~37.1 MB).
- **Transport**: JSON body `POST <base>/audio/transcriptions` with
  `input_audio: {data, format: "ogg"}`, `verbose_json`, `["segment","word"]`,
  `temperature 0`, Bearer key. urllib, no SDK. Multipart exists in
  `_multipart` for a spec row that needs it.
- **Response**: `normalize_words` in `remote.py` = `fold_word_marks`
  (`./utils/text.py`, shared with the probes' `normalize_words`) plus
  rounding: marks at a token's edges go to `trailing` (leading ones to the
  previous word's), marks inside a token stay in `word` (`0.8`, `1,500`),
  mark-only tokens fold into the previous word, and a token boundary
  between digits that `joins_number` would merge gets a space (a number is
  one token, so digits across tokens are two numbers). Words cross
  the wire with `trailing`; the client's `word_from_response`
  (`./client/transcribe.py`, both parse sites) keeps it and
  `attach_punctuation` then leaves such words untouched, so the response
  text is never searched. `segments` = one span from `segments_from_words`;
  `language` passed through; a 200 with an `error` body raises
  `RemoteError`. Server maps `RemoteError` to 502.
- **Timeouts / retries**: split per phase (2026-10-21) via `_phased_opener`
  in `./server/backends/remote.py`: `OPENROUTER_UPLOAD_TIMEOUT_SECONDS` 300
  bounds connect + the whole body send (`sendall` counts its timeout over
  the full send), `OPENROUTER_TIMEOUT_SECONDS` 300 (was 150, before that
  600) bounds the reply wait and each read. Why: at 150 s one shared bound,
  a ~50 MB FLAC body hit "The write operation timed out" twice and only
  the 3rd attempt landed (559 s for a 2141 s file). `_MAX_RETRIES`
  2 with linear backoff on timeouts, connection errors, 5xx; 4xx and
  wrapped provider errors final. Client file mode: `with_options(timeout=
  FILE_ASR_TIMEOUT_SECONDS (2100, above 3 x 600 + backoff), max_retries=0)`
  in `transcribe_file`.
  Measured: 441 s chunk in 42 s, 480 s chunk in 16 s.
- **Cost**: `usage.cost` logged per request; $0.026 per 15 min.
- **Profile contract**: `Backend.profile()` -> `max_input_seconds`,
  `long_form`, `entries_from`; `GET /v1/backend` reports it;
  `adopt_backend_report` in `./client/transcribe.py` takes it (also used
  by `./tests/run_file_transcripts.py`). The server report wins over the
  client's `_BACKENDS_USE_*` tables.
- **Joiner fixes** landed first (commit f32dc2f): `_join_word_tokens` glues
  full-width closing marks, digits next to CJK, and `々〆ゝゞヽヾー`. Ported
  from `transit/feat/openrouter-backend` (2026-10-12): `entries_from_words`
  sees a sentence end through brackets and quotes (`。」`, `."`) and carries
  a trailing opener (`。「`) to the next cue; `attach_punctuation` bounds
  its search (`ATTACH_SEARCH_SLACK`) so a miss cannot cascade. That
  branch's own `remote.py` (whisper-large-v3, multipart WAV, local aligner
  fallback when no words come back) was not ported: `DEFAULT_SPEC` already
  feeds unknown ids Whisper-shaped, and the aligner fallback is not needed
  for mai.
- **Grok STT and Scribe (2026-10-12)**: `x-ai/grok-stt-1.0` and
  `elevenlabs/scribe-v2` share mai's row (`LONG_FORM_OPUS_SPEC`): 100 min
  as one 24 MB Opus 32k JSON request answered 200 (grok 77 s, $0.17;
  scribe 117 s, $0.18), per-character words with marks as words, one
  untimed segment. Scribe returns ISO-639-3 (`jpn`) and per-word
  `confidence`; `to_iso_code` maps the 3-letter codes (aliases in
  `./utils/language.py`) and the backend normalises the returned
  language. Both take `language`; mai runs are sent none (bench json
  per-run `"language": null`). Scribe/Grok leave 1-2 s holes inside a
  word (です -> で ... す), so `entries_from_words` needs
  `WORD_GAP_FLUSH_UNMARKED_SECONDS` (2 s) after an unmarked word; Scribe
  also emits `[音楽]` audio events, dropped in `normalize_words`. 5 min
  quality review 2026-10-13: mai > Scribe > local large-v3 > Grok >
  OpenRouter whisper (Scribe rewrites ハッシュタグ as `#` and flipped one
  polarity; Grok drops crosstalk). `x-ai/grok-stt-2.0` (2026-11-14) runs
  on the same row (FLAC, 5 min in one 5 s request, $0.009): close to a
  patched 1.0 (same words and timings in most cues). It fixes 1.0's
  mid-file timing drift (which had dropped a whole sentence) and its
  Korean token leak. It still drops crosstalk, misnames characters and
  cast, and garbles the closing chant, so mai stays the reference.
  Scribe still beats grok 2.0 on series terms and names (event terms,
  character names, the chant nearly verbatim) and on crosstalk; order
  stays mai > Scribe > grok 2.0 > grok 1.0.
  Whisper on OpenRouter: `DEFAULT_SPEC`
  (FLAC, JSON) verified on 16 requests, no row needed.
- **Not planned**: diarization, clean style.

## OpenRouter / Azure facts the settings rest on (measured 2026-10-11/12)

Probes: `./tests/test_openrouter_longform.py` (mai, `--codec`, `--bitrate`,
`--transport`, `--style`, `--rebuild`), `./tests/test_openrouter_whisper.py`,
shared `./tests/openrouter_common.py`. Outputs, raw JSON and logs under
`tests/data/archive/2026-10-11-openrouter/` (15 min runs) and
`tests/data/archive/2026-10-12-openrouter-100min/` (100 min, codec and
bitrate runs). Env: `OPENROUTER_API_KEY` from `OPENROUTER_KEY_GENERIC` in
`./scripts/backends/env.openrouter.sh`.

- **Body caps**: multipart 25 MB (400 from OpenRouter); JSON body 50 MB
  (52428800 bytes, 413 at the edge). The documented 60 s upstream timeout
  is not enforced for mai.
- **Codecs accepted**: wav, flac, ogg/opus, mp3. Rejected with "Provider
  returned 400" in every shape: AAC (fdk HE-AAC, fdk LC, native; m4a, ADTS;
  any mime or JSON `format`) and webm/opus.
- **Sizes at 16 kHz mono**: WAV 1.92 MB/min, FLAC ~1.4 MB/min on this
  material (fits ~26 min per JSON request), Opus/MP3 at N kbps = N/133
  MB/min. 100 min one-shot works at Opus 32k (24 MB, 92 s, $0.17); mai's
  own 2 h limit comes before the cap at that rate.
- **Codec vs quality** (first 15 min, characters identical to FLAC, noise
  floor 99.4%): Opus 32k 95.6% and drops a clause; Opus/MP3 64k 97.5%;
  Opus 80k 98.6% with every known miss recovered; Opus 96k 98.0%, so the
  effect bottoms out at 80k. MP3 80k 98.1% but lost a clause again. Chunk
  length does not change the transcript (Ogg 15 min vs first 15 of 100 min
  99.3%). Hence 80k Opus at 60 min; a shorter cap buys nothing.
- **Formats**: only `json` / `verbose_json`; `srt`/`vtt`/`text` 400. SRT is
  always ours. mai returns `words` (every character a word, each mark its
  own word) and `segments`; segments were once all `start: 0, end: 0`.
- **Word normalisation is mandatory**: no mark reaches `trailing`
  otherwise, so `entries_from_words` never flushes on sentence ends.
  whisper providers embed marks in tokens (`さい。`); mai separates them.
  `normalize_words` handles both.
- **Diarization** (`provider.options.azure.diarization.enabled`, JSON body
  only) gives 2-3 alternating labels for 11 speakers: turn boundaries, not
  identity. `maxSpeakers` -> provider 400; snake-case is dropped silently.
- **Clean style** (`provider.options.azure.enhancedMode.modelOptions.transcribeStyle`)
  removes fillers and un-splices interjections but drops a few real words;
  same cost. Verbatim chosen.
- **Quality verdict vs local faster-whisper-large-v3** (read side by side,
  `tests/data/archive/2026-10-11/`): mai verbatim is the safe replacement.
  large-v3 fabricates lines, loops (`乾杯` x7) and turns crosstalk into word
  salad; mai never invents, keeps terms consistent, and misses only two
  short reactions and one polarity flip in 15 min. Cast-name readings are
  wrong on every system. Do not score with a text-distance metric against
  `sample_15mins_ja.control.srt`: it omits crosstalk and penalises the
  faithful transcript (`tests/srt_cer.py` was tried and deleted).
- **mai-transcribe-2.5 vs 2** (released 2026-12-03, same $0.1/h, read
  2026-12-04): shares `MAI_SPEC` with mai-2 (same response shape, takes
  the Azure phrase list, see [[mai-phrase-list]]). Cleaner and less
  verbatim: drops fillers, repeats and overlapping backchannels, with some
  real short reactions lost; no invented lines. That cleanliness is baked
  in: `transcribeStyle` unset / `verbatim` / `clean` come back alike
  (`clean` only adds formatting such as spoken "hashtag" -> `#`), so 2.5
  has no verbatim mode. On mai-2 unset = `verbatim` (identical), `clean`
  drops fillers and fewer line breaks. 2.5 unset / `verbatim` is
  non-deterministic (proper-noun spellings and the odd short line change
  run to run), but `clean` returned byte-identical text twice, so the
  style still picks a different path; mai-2 repeats itself either way. Proper nouns lean kanji
  and land more often, but kana names get over-kanjified, and a misheard
  term becomes a plausible real word repeated consistently (harder to
  spot than a phonetic miss). Longer sentences mean more mid-word splits
  from `_split_overlong`. About 30x real time.
- **Remote long-form ranking for ja subtitles** (2026-12-04): mai-2.5 ≥
  scribe-v2 > mai-2 > grok-stt-2.0 > local large-v3 > OpenRouter
  whisper-large-v3 > nemotron-3.5 (unusable: duplicated fragments, gaps,
  502s). scribe-v2 is strongest on domain terms but substitutes whole
  names with other real names and cuts lines badly; grok-stt-2.0 is
  fastest but drops stretches and garbles chanted/sung parts.
- **Speed / cost per 15 min**: mai one-shot 25-60 s, $0.026; mai through
  the 30 s chunker 714 s (~16 s fixed latency per request); whisper-large-v3
  chunked 369 s. Only mai is long-form.

## Where it lives

Server-side, as decided 2026-10-10: `RemoteBackend` in
`./server/backends/remote.py`, one backend *name* per endpoint, per-name
env by prefix (`OPENROUTER_*` in `config.py`, documented in
`./scripts/backends/env.openrouter.sh` and `./server/README.md`),
table-driven `_BACKEND_CLASSES` in `./server/model.py`. Kept: `GET
/v1/backend` as the only client sync path, hallucination filter keyed by
backend + model (no entries for `openrouter`), keys server-side, the
in-process bench. Audio crosses the wire twice (client WAV to server,
server Opus out); an hour of WAV is 115 MB in RAM on both sides, accepted.
Client-direct to a foreign endpoint is not supported.

## Concurrency (2026-10-16)

Same day, extended to every backend and the switch endpoint dropped: the
server hosts all backends side by side (`./server/model.py` registry, every
call keyed by backend name; `resolve` applies `TRANSCRIPT_BACKEND` when a
request names none) and `POST /v1/backend` is gone. `openrouter`:
`max_concurrency()` = `OPENROUTER_MAX_CONCURRENT` (default 8),
`resident_model()` False, `transcribe_result` takes `model_id` per call
reading only that local, so nothing ever switches. Local backends:
`max_concurrency()` = `TRANSCRIPT_MAX_CONCURRENT` (default 2),
`resident_model()` True; a request naming another model takes the
backend's `_Admission` gate exclusively (drain, hold back arrivals, switch +
eager load under `_lifecycle_lock`, revert on failure), unloads use the same
path. `ModelWorker` multiplexes calls by request id (parent reader thread,
child thread per call, dead-child poll) so faster-whisper really runs two
at once; qwen / anime-whisper keep their infer lock. Client: `--backend` is
a session option sent on every request via `request_backend_fields`
(`extra_body`), `sync_backend_with_server(backend=, model=, load=)` asks
`GET /v1/backend?backend=&model=`; lifecycle flags take `{backend, model}`.
The bench (`./tests/run_file_transcripts.py`) calls `switch_model(backend,
model)` / `profile(backend)` / `load_model(backend)` per group. Verified
with fake backends behind uvicorn (peak 8 in flight on openrouter, two
backends in parallel, local drain-then-switch) and a real spawned worker
child (two overlapping calls, crash fails waiters).

## Open

- ~~`--model` on a session: the client fixes its profile from the server's
  *active* model at sync, before the first request switches it.~~ Closed
  2026-10-16: the sync asks `GET /v1/backend?model=` for the session's
  model. On local backends every model shares one profile anyway.
- Client file-mode timeout (`FILE_ASR_TIMEOUT_SECONDS`, 2100 s) now also
  covers time spent queued behind `OPENROUTER_MAX_CONCURRENT` other
  requests; with 8 slots and hour chunks at about a minute each that is
  comfortable, but a much lower limit or many clients could reach it.
- `transcribe` in `./server/server.py` logs the whole text at INFO per
  request; an hour chunk makes that line enormous. Pre-existing.
- `write_srt`'s entry merge joins CJK entries with a space
  (`こんばんは こんばんは`); separate from the word joiner, untouched.
- Known edge, won't fix (2026-11-16): `_lossless_fit` in `./client/vad.py`
  peak-normalises the whole candidate span, but `wav()` normalises the cut
  chunk alone. When the span's loudest peak falls past the seam, the sent
  chunk gets more gain (seen: measured ~0 dB, sent +5 dB, ~+3 MB FLAC on
  30 min) and the server logs `lossy fallback ... sending opus` for that
  chunk. Rare; not caused by the 512 kB margin. Fix if it ever matters:
  re-measure `[cursor, end]` after picking the seam.
- ~~Decimal points vanish on the per-character remote models (mai, scribe,
  grok): the response text has `0.8` but the .srt shows `08`.~~ Closed
  2026-12-13 (PR #2). Mechanism, checked against all 30 recorded bodies
  under `./tests/data/` (172k tokens): the number arrives as ONE token
  (`0.8`, `。0.8`, `1,500`, `5.6。`) and `fold_word_marks` stripped its
  interior marks; it now keeps them. No number is ever split across
  tokens in the recordings (the digit|digit token boundaries are lists,
  sentence ends and Scribe's spaced `3 4人`), so `fold_word_marks` spaces
  every such boundary the client would merge. The client merger
  `_coalesce_numeric_words` (`./client/subtitle.py`) is for the forced
  aligner: its Japanese tokenizer (nagisa) splits `0.8`, `1,500`, `12:30`
  into digits and the Chinese one splits `3.5` at the point, and
  `attach_punctuation` gives exact `trailing` there. A text-guided
  whitespace walk (`restore_mark_spacing`) was tried and dropped: it changed
  no subtitle in the recordings, lost sync on repetitive CJK text, and a
  position-free text check would merge `3 4人` ("3 or 4 people") whenever
  `34` occurs elsewhere in the response.
