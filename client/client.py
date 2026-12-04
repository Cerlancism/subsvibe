from __future__ import annotations

import logging
import sys
import time
from collections import Counter
from pathlib import Path

import av
from openai import OpenAI

from history import compose_prompt, select_history
from llm import TRANSLATE_HISTORY_LEN_UPPER_BOUND_MULTIPLIER, configure_commit_llm, configure_romaji_llm
from subtitle import entries_from_words, write_srt
from transcribe import (
    COMMIT_ASR_BACKEND,
    COMMIT_ASR_MODEL_ID,
    FILE_ASR_TIMEOUT_SECONDS,
    KNOWN_BACKENDS,
    PROV_ASR_BACKEND,
    PROV_ASR_MODEL_ID,
    LLM_ASR_MODEL_ID,
    SERVER_BACKEND_LOAD_TIMEOUT_SECONDS as SERVER_LOAD_TIMEOUT_SECONDS,
    SERVER_BACKEND_TIMEOUT_SECONDS as SERVER_TIMEOUT_SECONDS,
    TRANSCRIPT_BASE_URL,
    active_backend,
    backend_returns_segments,
    build_llm_asr_system_prompt,
    align_words,
    get_asr_client,
    get_server_backend,
    get_server_health,
    llm_asr_chat_transcribe,
    PHRASE_LIST_SOFT_MAX,
    load_phrases,
    max_input_seconds,
    server_json,
    normalize_language,
    request_backend_fields,
    resolve_commit_route,
    server_long_form,
    server_max_lossless_bytes,
    set_session_phrases,
    session_backend,
    sync_backend_with_server,
    word_from_response,
)
from utils.language import is_cjk, to_iso_code
from utils.logging_config import setup_logging
from utils.subtitle import overlapping_text, read_srt
from utils.text import attach_punctuation
from utils.time import format_hms, format_timestamp

log = logging.getLogger("subsvibe.client")

REFERENCE_CONTEXT_PAD_SECONDS = 3.0

# Default history windows. Applied after parsing rather than as argparse
# defaults so an explicit `0` (disable) stays distinguishable from "unset" —
# the translator window only applies when --translate is on.
DEFAULT_HISTORY_SECONDS = 3.0
LIVE_DEFAULT_TRANSLATE_HISTORY_SECONDS = 120.0


def _get_audio_duration(path: Path) -> float:
    try:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
            # Streams in e.g. webm/mkv/ogg carry no per-stream duration;
            # fall back to FFmpeg's container-level estimate.
            if container.duration is not None:
                return container.duration / av.time_base
    except Exception as e:
        log.warning("could not get audio duration: %s", e)
    return 0.0


def _words_to_entries(
    bare_words: list[dict],
    full_text: str,
    *,
    fallback_start: float,
    fallback_end: float,
) -> list[dict]:
    """Common post-processing: punctuation attachment + word→entry segmentation.
    Falls back to a single full-segment entry if word timing is unavailable."""
    if bare_words:
        words = attach_punctuation(bare_words, full_text)
        entries = entries_from_words(words)
        if entries:
            return entries
    if full_text:
        return [{"start": fallback_start, "end": fallback_end, "text": full_text}]
    return []


def _transcribe_segment_asr(
    seg: dict,
    wav: bytes,
    *,
    asr_client: OpenAI,
    model: str,
    language: str | None,
    prompt: str | None,
) -> list[dict]:
    """OpenAI-compatible audio.transcriptions.create() path.
    Returns SRT entries for the segment.

    Routed by the server's active backend (see backend_returns_segments):
    either the model's own segments map straight to SRT entries, or
    word-level timestamps come back from the server's forced aligner and
    attach_punctuation + entries_from_words build the entries from them."""
    if backend_returns_segments():
        return _transcribe_segment_asr_segments(
            seg, wav, asr_client=asr_client, model=model, language=language, prompt=prompt,
        )
    return _transcribe_segment_asr_words(
        seg, wav, asr_client=asr_client, model=model, language=language, prompt=prompt,
    )


def _asr_kwargs(
    seg: dict,
    wav: bytes,
    *,
    model: str,
    language: str | None,
    prompt: str | None,
    granularity: str,
) -> dict:
    start, end = seg["start"], seg["end"]
    filename = f"seg_{start:.3f}-{end:.3f}.wav"
    kwargs: dict = dict(
        model=model,
        file=(filename, wav, "audio/wav"),
        response_format="verbose_json",
        timestamp_granularities=[granularity],
    )
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt
    kwargs.update(request_backend_fields())
    return kwargs


def _transcribe_segment_asr_words(
    seg: dict,
    wav: bytes,
    *,
    asr_client: OpenAI,
    model: str,
    language: str | None,
    prompt: str | None,
) -> list[dict]:
    """Word-aligner path (Qwen3-ASR style)."""
    start, end = seg["start"], seg["end"]
    kwargs = _asr_kwargs(seg, wav, model=model, language=language, prompt=prompt, granularity="word")
    result = asr_client.audio.transcriptions.create(**kwargs)
    log.debug("segment result: %s", result)

    full_text = (result if isinstance(result, str) else (result.text or "")).strip()
    bare_words = [word_from_response(w, start) for w in (getattr(result, "words", None) or [])]

    return _words_to_entries(bare_words, full_text, fallback_start=start, fallback_end=end)


def _transcribe_segment_asr_segments(
    seg: dict,
    wav: bytes,
    *,
    asr_client: OpenAI,
    model: str,
    language: str | None,
    prompt: str | None,
) -> list[dict]:
    """Segment-trust path (faster-whisper style). Maps Whisper segments
    directly to SRT entries without running the word aligner."""
    start, end = seg["start"], seg["end"]
    kwargs = _asr_kwargs(seg, wav, model=model, language=language, prompt=prompt, granularity="segment")
    result = asr_client.audio.transcriptions.create(**kwargs)
    log.debug("segment result: %s", result)

    full_text = (result if isinstance(result, str) else (result.text or "")).strip()
    raw_segments = list(getattr(result, "segments", None) or [])

    def _field(s: object, name: str, default: object = "") -> object:
        if isinstance(s, dict):
            return s.get(name, default)
        return getattr(s, name, default)

    entries: list[dict] = []
    for s in raw_segments:
        text = str(_field(s, "text", "") or "").strip()
        if not text:
            continue
        entries.append({
            "start": round(start + float(_field(s, "start", 0)), 3),
            "end": round(start + float(_field(s, "end", 0)), 3),
            "text": text,
        })

    if entries:
        return entries
    if full_text:
        return [{"start": start, "end": end, "text": full_text}]
    return []


def _transcribe_segment_llm(
    seg: dict,
    wav: bytes,
    *,
    asr_client: OpenAI,
    model: str,
    language: str | None,
    base_prompt: str | None,
    history_text: str | None,
    reference_text: str | None,
    align_base_url: str,
) -> list[dict]:
    """Chat-completions path for multimodal LLMs (e.g. gemma4:e4b on Ollama).
    Calls /v1/audio/align on the transcription server for word timestamps."""
    start, end = seg["start"], seg["end"]
    system_prompt = build_llm_asr_system_prompt(
        language=language,
        base_prompt=base_prompt,
        history=history_text,
        reference=reference_text,
    )
    full_text = llm_asr_chat_transcribe(asr_client, model, wav, system_prompt=system_prompt)
    if not full_text:
        return []

    try:
        raw_words = align_words(align_base_url, wav, full_text, language)
    except Exception as exc:
        log.warning("alignment failed for segment [%.2f-%.2f]: %s", start, end, exc)
        raw_words = []

    bare_words = [
        {
            "text": str(w.get("text", "")),
            "start": start + float(w.get("start", 0.0)),
            "end": start + float(w.get("end", 0.0)),
        }
        for w in raw_words
    ]
    return _words_to_entries(bare_words, full_text, fallback_start=start, fallback_end=end)


def _build_segment_context(
    reference_entries: list[dict] | None,
    history_texts: list[str] | None,
    seg: dict,
) -> tuple[str | None, str | None, dict | None]:
    """Resolve per-segment context. Returns
    (history_text, reference_text, reference_match). The lookup window for
    reference is padded by REFERENCE_CONTEXT_PAD_SECONDS on each side."""
    history_text = " ".join(history_texts) if history_texts else None

    match: dict | None = None
    if reference_entries:
        pad_start = seg["start"] - REFERENCE_CONTEXT_PAD_SECONDS
        pad_end = seg["end"] + REFERENCE_CONTEXT_PAD_SECONDS
        match = overlapping_text(reference_entries, pad_start, pad_end)
    reference_text = match["text"] if match else None

    return history_text, reference_text, match


def transcribe_file(
    path: Path,
    *,
    asr_client: OpenAI,
    model: str,
    language: str | None,
    prompt: str | None,
    output: Path | None = None,
    reference_srt: Path | None = None,
    history: int = 0,
    history_seconds: float = 0.0,
    use_llm_asr: bool = False,
) -> None:
    from chunking import chunk_profile
    from vad import (
        MIN_REQUEST_SECONDS,
        CoarseChunker,
        anchor_first_entry,
        format_anchor_stats,
        split_provisional,
    )

    if not use_llm_asr:
        # Per-request timeout sized for the longest chunk any backend takes,
        # and no SDK retries: a retry would re-upload the chunk, and the
        # server already retries a remote backend's upstream call.
        asr_client = asr_client.with_options(timeout=FILE_ASR_TIMEOUT_SECONDS, max_retries=0)

    out_path = output if output is not None else path.with_suffix(".srt")
    # Claim the output up front: its creation time then records when the run
    # started and the final write's modified time when it finished. An
    # existing file is left alone, so a rerun keeps the original creation
    # time (write_srt truncates in place rather than replacing the file).
    if not out_path.exists():
        out_path.touch()

    audio_duration = _get_audio_duration(path)
    log.info("audio duration: %s", format_timestamp(audio_duration))

    reference_entries: list[dict] | None = None
    if reference_srt is not None:
        reference_entries = read_srt(reference_srt)
        log.info("loaded %d reference subtitles from %s — used as prompt context and as chunk boundaries",
                 len(reference_entries), reference_srt.name)

    # Coarse VAD and ASR interleave: each chunk is cut on the fly from the
    # cursor, transcribed, and its last entry discarded as provisional so the
    # *next* chunk resumes at the end of the last committed entry and hears
    # that utterance whole. Chunk count is therefore unknown up front.
    # Reference entries do double duty: prompt context per chunk, and — since
    # their start times are speech onsets already — the boundary source, which
    # lets the chunker skip VAD wherever the reference reaches.
    # Chunk bounds are the serving model's: the session's backend selects
    # the profile; --llm-asr has no server backend and takes the default.
    profile = chunk_profile(None if use_llm_asr else active_backend(),
                            None if use_llm_asr else server_long_form())
    max_seconds, min_seconds = profile.max_seconds, profile.min_seconds
    if not use_llm_asr and max_seconds > max_input_seconds():
        # The server's cap is the one that rejects requests; the profile only
        # chooses how much of it to use.
        max_seconds = max_input_seconds()
        min_seconds = min(min_seconds, max_seconds / 2)
        log.info("chunk maximum clamped to the server's %.0fs cap", max_seconds)
    # The server may also bound a request by its lossless size; the long-form
    # chunker measures each cut against it so the audio leaves as FLAC.
    lossless_bytes = None if use_llm_asr or not profile.long_form else server_max_lossless_bytes()
    log.info("chunking for %s: %.0f-%.0fs per request%s%s",
             "llm-asr" if use_llm_asr else active_backend(),
             min_seconds, max_seconds,
             ", long-form even split" if profile.long_form else "",
             f", under {lossless_bytes / 1e6:.1f} MB flac" if lossless_bytes else "")
    chunker = CoarseChunker(
        path, reference_entries=reference_entries,
        max_seconds=max_seconds, min_seconds=min_seconds,
        long_form=profile.long_form, duration=audio_duration,
        lossless_bytes=lossless_bytes, lossless_min_seconds=profile.lossless_min_seconds,
    )
    # faster-whisper entries carry the model's own segment timings; LLM-ASR
    # and word-aligner backends produce forced-aligned ones. The difference
    # decides two things: whether a chunk's first entry gets its start from
    # the VAD (only segment timings need it - aligned words already sit on
    # the audio, and a profile may opt out) and whether write_srt runs the
    # min-duration repair.
    segment_timed = not use_llm_asr and backend_returns_segments()
    anchor = segment_timed and profile.anchor_first_entry
    anchor_stats: Counter[str] = Counter()
    cursor = 0.0
    n = 0
    # Progress tracks the end of the last *committed* entry, so the discarded
    # provisional never counts as finished work — the cursor would overstate
    # it, sitting at the chunk end whenever nothing was discarded.
    committed_until = 0.0

    all_entries: list[dict] = []
    history_enabled = history > 0 or history_seconds > 0
    history_buf: list[tuple[float, str]] = []  # (end_time, text)

    t_start = time.monotonic()
    # Chunk 1 pays for model load (ASR weights, Silero, first CUDA context),
    # which can dwarf its inference and would drag the rate down for the rest
    # of the run. Rate/ETA therefore measure the steady state: both clocks
    # restart at the top of chunk 2. `elapsed` still counts from t_start —
    # that is real time spent, warm-up included.
    t_rate: float | None = None
    rate_from = 0.0  # committed_until when the rate clock started

    while (chunk := chunker.next_chunk(cursor)) is not None:
        n += 1
        wav, gain_db = chunker.wav(chunk)
        now = time.monotonic()
        if n == 2:
            t_rate, rate_from = now, committed_until
        # rate/ETA measure how fast committed subtitles advance through the
        # timeline, so re-transcribed provisional tails count as overhead.
        elapsed = now - t_start
        progress = (committed_until / audio_duration * 100) if audio_duration > 0 else 0.0
        eta_str = f" {progress:.2f}% span {format_hms(elapsed)}"
        if t_rate is not None and committed_until > rate_from and now > t_rate:
            rate = (committed_until - rate_from) / (now - t_rate)
            remaining = max(0.0, audio_duration - committed_until)
            eta_str += f" {rate:.2f}x ETA {format_hms(remaining / rate)}"
        history_texts = select_history(history_buf, count=history, seconds=history_seconds, now=chunk["start"]) or None
        history_text, reference_text, ref_match = _build_segment_context(reference_entries, history_texts, chunk)
        ctx_parts = []
        if history_texts:
            ctx_parts.append(f"hist {len(history_texts)} entries")
        if ref_match is not None:
            ctx_parts.append(f"ref {len(ref_match['text'])} chars")
        ctx_str = f" {' '.join(ctx_parts)}" if ctx_parts else ""
        # Both gains are peak_normalize, but over different spans: the VAD's
        # is the full max_seconds detection window, the ASR's is just
        # the chosen chunk. They agree whenever the window's loudest sample
        # falls inside the chunk (the common case), so show the second only
        # when it actually differs.
        vad_gain_db = chunk.get("vad_gain_db", 0.0)
        gain_str = f"{gain_db:+.1f}dB"
        if abs(vad_gain_db - gain_db) >= 0.05:
            gain_str = f"vad{vad_gain_db:+.1f}dB,asr{gain_str}"
        log.info(
            "chunk %d [%s-%s] %.1fs %s,%s%s%s",
            n,
            format_timestamp(chunk["start"]), format_timestamp(chunk["end"]),
            chunk["end"] - chunk["start"],
            chunk.get("method", "?"), gain_str,
            eta_str, ctx_str,
        )

        if chunk["end"] - chunk["start"] < MIN_REQUEST_SECONDS:
            # A sliver of file tail: nothing to hear, and a remote backend
            # answers an empty request with an error.
            chunk_entries = []
        elif use_llm_asr:
            chunk_entries = _transcribe_segment_llm(
                chunk, wav,
                asr_client=asr_client, model=model, language=language,
                base_prompt=prompt, history_text=history_text, reference_text=reference_text,
                align_base_url=TRANSCRIPT_BASE_URL,
            )
        else:
            chunk_prompt = compose_prompt(prompt, history_text, reference_text)
            chunk_entries = _transcribe_segment_asr(
                chunk, wav,
                asr_client=asr_client, model=model, language=language, prompt=chunk_prompt,
            )

        if anchor:
            chunk_entries = anchor_first_entry(chunk_entries, chunk, anchor_stats)

        committed, cursor = split_provisional(chunk_entries, chunk)
        # Durations are measured against the chunk, not the entries: the gap
        # between the last committed entry's end and the cursor is silence the
        # next chunk re-hears, so it belongs to neither side's text but is
        # counted with the provisional tail that gets re-transcribed.
        log.info("  cursor %s: %d candidates -> %d entries -> %d committed,"
                 " %.1fs final / %.1fs provisional",
                 format_timestamp(cursor), chunk.get("candidates", 0),
                 len(chunk_entries), len(committed),
                 cursor - chunk["start"], chunk["end"] - cursor)
        all_entries.extend(committed)
        if committed:
            # max() keeps progress monotonic: a re-transcribed span can come
            # back with slightly different timings after the cursor snaps back.
            committed_until = max(committed_until, float(committed[-1]["end"]))
        if history_enabled:
            for e in committed:
                txt = (e.get("text") or "").strip()
                if txt:
                    history_buf.append((float(e["end"]), txt))

    if not all_entries:
        log.warning("no speech transcribed in %s", path.name)
        return

    total_elapsed = time.monotonic() - t_start
    rate_str = ""
    if t_rate is not None and committed_until > rate_from:
        # Same steady-state window as the per-chunk rate: warm-up excluded.
        rate_str = f", {(committed_until - rate_from) / (time.monotonic() - t_rate):.2f}x"
    log.info("transcribed %d chunks into %d entries (audio %s, span %s%s)",
             n, len(all_entries), format_timestamp(audio_duration),
             format_hms(total_elapsed), rate_str)
    if anchor:
        log.info("first-entry anchor: %s", format_anchor_stats(anchor_stats))

    all_entries.sort(key=lambda e: e["start"])

    write_srt(all_entries, out_path, normalize_durations=not segment_timed)
    print(f"subtitles written to: {out_path}")


def _lifecycle_request(path: str, payload: dict | None = None, *, timeout: float = SERVER_TIMEOUT_SECONDS) -> dict:
    """POST a lifecycle endpoint (`payload` names the backend and, for a
    load, the model; empty means the server default, or every backend for
    an unload), exiting with the server's own error text. Goes through
    server_json, so every server-facing flag shares one transport, one
    timeout pair and one error convention; the load paths pass the longer
    timeout because a cold model may have to download first."""
    try:
        return server_json(path, payload or None, method="POST", timeout=timeout)
    except RuntimeError as exc:
        sys.exit(f"error: {exc}")


def main() -> None:
    import argparse

    from openai import APIConnectionError, APIStatusError

    from pipeline import live_capture

    parser = argparse.ArgumentParser(
        description="SubsVibe client - transcription and live subtitles.",
    )
    parser.add_argument("-i", "--input", type=Path, default=None, help="Audio/video file to subtitle (mp3, wav, mp4, …)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output .srt path (default: alongside --input with .srt suffix)")
    parser.add_argument("--live", action="store_true", help="Live capture from default system audio output (loopback)")
    parser.add_argument("--backend", default=None, metavar="NAME", help=f"ASR backend on the server for this session ({', '.join(KNOWN_BACKENDS)}; default: TRANSCRIPT_BACKEND, else the server's default). Named on every request; the server hosts every backend side by side, so sessions on different backends run together. Also selects the backend for --load, --load-aligner and --unload.")
    parser.add_argument("--model", default=None, help=f"Model within the backend for this session or for --load (default: the backend's current model, or {LLM_ASR_MODEL_ID} with --llm-asr). On a local backend a different id makes the server switch that backend to it once its in-flight requests finish, so the backend must be able to load it; on openrouter it simply goes out with each request.")
    parser.add_argument("--llm-asr", action="store_true", help="Route audio to the LLM backend (LLM_BASE_URL) instead of the FastAPI transcription server. Use with multimodal LLMs that accept audio (e.g. gemma4:e4b on Ollama)")
    parser.add_argument("--language", default=None, help="Language hint: ISO-639-1 code (e.g. ja, zh) or canonical name (e.g. Japanese). Default: auto-detect")
    parser.add_argument("--prompt", default=None, help="Optional context appended to the ASR system prompt to bias vocabulary or style (e.g. proper nouns, jargon)")
    parser.add_argument("--phrases", type=Path, action="append", default=None, metavar="FILE", help="Keyword-biasing phrase list (JSON; repeatable, files concatenated in order): a bare array of strings, or an object whose `phrases` is an array or an object of named groups. Sent with every transcription request; the server forwards it to models that read a phrase list (openrouter microsoft/mai-transcribe models, as Azure's phraseList: at most 1000 phrases of at most 50 characters) and ignores it elsewhere. Hints, not forced output: write each term as it should be spelled. Keep it short - the bias weakens as the list grows (measured: 30 targeted phrases fixed most names, 234 about half as many, 1000 none).")
    parser.add_argument("--phrase-groups", default=None, metavar="NAMES", help="Comma-separated group names to take from grouped --phrases files, in this order (default: every group). Ungrouped files are always taken whole.")
    parser.add_argument("--context-src", default=None, help="Context source (file mode only). Path to an .srt file whose entries overlapping each ASR chunk are appended to --prompt. Entry start times also replace the coarse VAD as chunk boundaries, so no detection runs where the reference reaches. Other formats reserved for future use.")
    parser.add_argument("--history", type=int, default=0, metavar="N", help="Append up to the last N committed transcripts to each segment's prompt. In live mode only finalised segments count (provisionals never enter history). Default: 0 (disabled). Combine with --history-seconds to cap both ways.")
    parser.add_argument("--history-seconds", type=float, default=None, metavar="T", help=f"Time-bounded history window: include prior segments whose end falls within the last T seconds before the current segment's start. Combine with --history to additionally cap by count. Default: {DEFAULT_HISTORY_SECONDS}. Pass 0 to disable.")
    parser.add_argument("--translate", nargs="?", const="English", default=None, metavar="TARGET", help="Translate live subtitles via LLM (--live only). Optional value is free-text target language passed to the LLM (e.g. 'English', 'simplified Chinese', 'casual Japanese'). Default when bare: English.")
    parser.add_argument("--translate-prompt", default=None, metavar="TEXT", help="Extra context appended to the translator's system prompt (--live + --translate only). Use for proper-noun glossaries, tone hints, or domain vocabulary (e.g. 'Speakers: Ana, Koko. Render Koko-chan with the suffix.').")
    parser.add_argument("--translate-prompt-file", type=Path, action="append", default=None, metavar="FILE", help="Read the --translate-prompt text from UTF-8 files instead (repeatable: files joined in order, a blank line between them; same rules; mutually exclusive with --translate-prompt).")
    parser.add_argument("--translate-system-prompt", default=None, metavar="TEXT", help="EXPERIMENTAL: fully replace the translator's built-in system prompt (--live + --translate only). The replacement must itself specify target language and behaviour — the --translate TARGET and --translate-prompt values are ignored when this is set. Mutually exclusive with --translate-prompt.")
    parser.add_argument("--translate-history-seconds", type=float, default=None, metavar="T", help=f"EXPERIMENTAL: override the translator's history time window independently of --history-seconds (--live + --translate only). Default: {LIVE_DEFAULT_TRANSLATE_HISTORY_SECONDS}. Pass 0 to disable the time window for the translator only. When --history is unset, the time window is the translator's SOLE bound — the default 10-line count cap is lifted so the full T seconds of context reach the LLM. The translator applies its window on a sawtooth (see --translate-history-multiplier) measured against the newest committed line, so context may reach N x T old between trims and a silent gap never shrinks the window.")
    parser.add_argument("--translate-history-multiplier", type=int, default=None, metavar="N", help=f"Let the translator's history buffer grow to N x its bound before trimming back down to it (--live + --translate only). Applies to BOTH the count bound and the time window (--translate-history-seconds / --history-seconds). Default: {TRANSLATE_HISTORY_LEN_UPPER_BOUND_MULTIPLIER}. Growing append-only keeps the LLM prompt prefix stable between trims so the backend reuses its cache instead of re-prefilling every call; the cost is a history window that varies between 1x and Nx. Pass 1 to trim on every commit (fixed window, no cache reuse).")
    parser.add_argument("--translate-temperature", type=float, default=0.0, metavar="T", help="Sampling temperature for the LLM translator (--live + --translate only). Default: 0 (deterministic). Raise (e.g. 0.7-1.0) for creative / persona-style outputs via --translate-system-prompt or --translate-prompt.")
    parser.add_argument("--commit-backend", default=None, metavar="NAME", help=f"Hybrid live (--live only): ASR backend for COMMITTED lines ({', '.join(KNOWN_BACKENDS)}; default: LIVE_COMMIT_ASR_BACKEND, else none). When set, final segments are transcribed on this backend while in-progress previews stay on the session's --backend / --model, and previews no longer commit clauses mid-utterance: a long sentence commits only when it ends or the force-flush cap fires. A final that fails here is retried once on the session backend.")
    parser.add_argument("--commit-model", default=None, metavar="ID", help="Hybrid live: model within --commit-backend (default: LIVE_COMMIT_ASR_MODEL_ID, else that backend's current model).")
    parser.add_argument("--commit-llm-model", default=None, metavar="ID", help="Hybrid live (--live + --translate, or ja romaji): LLM for COMMITTED lines (default: LIVE_COMMIT_LLM_MODEL_ID, else none - every line uses LLM_MODEL_ID). Previews keep LLM_MODEL_ID. Endpoint and key come from LIVE_COMMIT_LLM_BASE_URL / LIVE_COMMIT_LLM_API_KEY, each falling back to its LLM_* value. Independent of --commit-backend.")
    parser.add_argument("--romaji-llm-model", default=None, metavar="ID", help="Live ja romaji: LLM for the committed-line romaji correction, ahead of the commit LLM (default: LIVE_ROMAJI_LLM_MODEL_ID, else the commit LLM, else LLM_MODEL_ID). Endpoint and key come from LIVE_ROMAJI_LLM_BASE_URL / LIVE_ROMAJI_LLM_API_KEY, each falling back to its LLM_* value; LIVE_ROMAJI_LLM_REASONING_EFFORT defaults to none.")
    parser.add_argument("--romanize", action=argparse.BooleanOptionalAction, default=None, help="Show a romanization line (romaji/pinyin/transliteration) between the transcript and translation (--live only). Backend is picked from --language: ja->cutlet, zh->pypinyin, ko->korean-romanizer, anything else (incl. auto-detect)->generic (anyascii). Default: on for CJK source languages (ja/zh/ko), off otherwise. Force with --romanize / disable with --no-romanize.")
    parser.add_argument("--theme", default="dark", choices=["dark", "light"], help="Colour palette for the live UI (--live only). dark (default) matches a dark terminal background; light swaps in darker inks for light backgrounds.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Client log verbosity (default: INFO)")
    parser.add_argument("--log-file", default=None, metavar="PATH", help="Also write logs to this file (plain text, no ANSI colours)")
    parser.add_argument("--log-file-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"], metavar="LEVEL", help="Log level for --log-file (default: same as --log-level). Useful for capturing DEBUG to file while keeping the console at INFO.")

    server_group = parser.add_argument_group("server management")
    server_group.add_argument("--health", action="store_true", help="Check server health, which backends have a model loaded, and the backend --backend names (or the server default)")
    server_group.add_argument("--load", action="store_true", help="Ask the server to load the ASR model of the backend --backend names (or its default), selecting --model first when given, then exit. Alongside --live/--input it is a modifier instead: warm the model up front rather than on first use.")
    server_group.add_argument("--load-aligner", action="store_true", help="Ask the server to load only the forced aligner of the backend --backend names (used by --llm-asr for word timestamps)")
    server_group.add_argument("--unload", action="store_true", help="Ask the server to unload the models (ASR + aligner) of the backend --backend names, or of every backend when none is named")

    args = parser.parse_args()
    if args.translate_prompt_file is not None:
        if args.translate_prompt is not None:
            parser.error("--translate-prompt and --translate-prompt-file are mutually exclusive")
        parts = []
        for path in args.translate_prompt_file:
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                parser.error(f"--translate-prompt-file: {exc}")
            if text:
                parts.append(text)
        args.translate_prompt = "\n\n".join(parts) or None

    setup_logging(
        level=getattr(logging, args.log_level),
        log_file=args.log_file,
        log_file_level=getattr(logging, args.log_file_level) if args.log_file_level else None,
    )

    if args.llm_asr:
        # gemma4 / multimodal LLMs don't take Qwen3-ASR's canonical language names.
        # Pass the user's hint through unchanged; the model will most likely ignore it.
        pass
    else:
        try:
            args.language = normalize_language(args.language)
        except ValueError as exc:
            parser.error(str(exc))

    # Each server-management flag below is its own step and returns. They are
    # matched in a fixed order, so giving two of them runs the first and
    # silently drops the rest - an unsupported combination, not a checked one.
    # The supported sequence is one step per call: switch, then load, then run.
    # --load is the exception: it is a modifier, read by --backend and by a
    # --live/--input session rather than being a step of its own.
    if args.health:
        # /health is the probe that answers "is the server up at all", so a
        # connection failure here is the diagnosis, not a crash.
        try:
            result = get_server_health()
        except RuntimeError as exc:
            sys.exit(f"error: {exc}")
        loaded = ", ".join(result.get("loaded") or []) or "none"
        line = f"status: {result.get('status', '?')}  loaded: {loaded}"
        try:
            info = get_server_backend(args.backend or session_backend())
        except RuntimeError as exc:
            log.debug("backend probe failed: %s", exc)
            print(line)
        else:
            print(
                f"{line}  backend: {info.get('backend', '?')}  model: {info.get('model', '')}"
                f"  model_loaded: {info.get('model_loaded')}"
            )
        return

    # The lifecycle flags act on the backend --backend names, else the one the
    # client would use for a session (TRANSCRIPT_BACKEND, else the server
    # default). Without a name --unload acts on every backend.
    target: dict = {}
    if args.backend or session_backend():
        target["backend"] = args.backend or session_backend()

    # --load is a step only when no session follows; with --live/--input it is
    # a modifier, applied by open_asr_session below.
    if args.load and not (args.live or args.input):
        payload = dict(target)
        if args.model:
            payload["model"] = args.model
        result = _lifecycle_request("/model/load", payload, timeout=SERVER_LOAD_TIMEOUT_SECONDS)
        print(f"{result.get('status', '?')}: {result.get('backend', '?')} / {result.get('model', '')}")
        return

    if args.load_aligner:
        result = _lifecycle_request("/aligner/load", target, timeout=SERVER_LOAD_TIMEOUT_SECONDS)
        print(f"aligner {result.get('status', '?')} on {result.get('backend', '?')}")
        return

    if args.unload:
        result = _lifecycle_request("/model/unload", target if args.backend else {})
        status = result.get("status", "?")
        parts = []
        asr = result.get("asr_unloaded") or []
        aligner = result.get("aligner_unloaded") or []
        if asr:
            parts.append(f"asr: {', '.join(asr)}")
        if aligner:
            parts.append(f"aligner: {', '.join(aligner)}")
        detail = f" ({'; '.join(parts)})" if parts else ""
        print(f"{status}{detail}")
        return

    if args.history < 0:
        parser.error("--history must be >= 0")
    if args.history_seconds is not None and args.history_seconds < 0:
        parser.error("--history-seconds must be >= 0")
    if args.history_seconds is None:
        args.history_seconds = DEFAULT_HISTORY_SECONDS

    if not args.live and args.input is None:
        parser.error("provide --input, --live, or a server management flag (--health, --load, --load-aligner, --unload)")

    if args.phrase_groups is not None and not args.phrases:
        parser.error("--phrase-groups requires --phrases")
    if args.phrases:
        if args.llm_asr:
            parser.error("--phrases is not supported with --llm-asr")
        groups = [g.strip() for g in (args.phrase_groups or "").split(",") if g.strip()] or None
        try:
            phrases = load_phrases(args.phrases, groups)
        except (OSError, ValueError) as exc:
            parser.error(f"--phrases: {exc}")
        if not phrases:
            parser.error("--phrases: the selected lists hold no phrases")
        set_session_phrases(phrases)
        log.info("phrase list: %d phrases from %s", len(phrases), ", ".join(str(p) for p in args.phrases))
        if len(phrases) > PHRASE_LIST_SOFT_MAX:
            log.warning("phrase list has %d phrases (warn past %d; the server cuts at 1000) - "
                        "the bias is weak this long: use a shorter list or --phrase-groups",
                        len(phrases), PHRASE_LIST_SOFT_MAX)

    def open_asr_session() -> tuple[OpenAI, str, str]:
        """Resolve the (client, model, base_url) triple for a session.

        Called only after the mode's own argument checks, because it reaches
        the server - and with --load waits out a model load - so a bad flag or
        a missing input file has to fail before it, not after it.

        The session settles its backend with the server (--backend, else
        TRANSCRIPT_BACKEND, else the server default) and names it on every
        request; entry post-processing differs per backend (segment-trust
        vs word-aligner), so the server's resolved name is what it follows.
        The model id comes back from the same call, so every request names
        the model that backend is actually using. --llm-asr bypasses the
        transcription server for ASR, so it has no backend to sync and no
        --load to honour (its word timestamps come from the aligner, which
        --load-aligner warms as its own step).

        --load warms the session's backend and model up front: with --model
        the server selects that model and loads it in one step."""
        server_model = ""
        if not args.llm_asr:
            try:
                server_model = sync_backend_with_server(
                    backend=args.backend, model=args.model, load=args.load,
                )
            except RuntimeError as exc:
                sys.exit(f"error: {exc}")
        return get_asr_client(args.llm_asr, args.model or server_model)

    if args.live:
        if args.context_src is not None:
            parser.error("--context-src is only supported with --input")
        if args.translate_prompt is not None and args.translate is None:
            parser.error("--translate-prompt requires --translate")
        if args.translate_system_prompt is not None and args.translate is None:
            parser.error("--translate-system-prompt requires --translate")
        if args.translate_system_prompt is not None and args.translate_prompt is not None:
            parser.error("--translate-system-prompt and --translate-prompt are mutually exclusive")
        if args.translate_history_seconds is not None:
            if args.translate is None:
                parser.error("--translate-history-seconds requires --translate")
            if args.translate_history_seconds < 0:
                parser.error("--translate-history-seconds must be >= 0")
        elif args.translate is not None:
            args.translate_history_seconds = LIVE_DEFAULT_TRANSLATE_HISTORY_SECONDS
        if args.translate_history_multiplier is not None:
            if args.translate is None:
                parser.error("--translate-history-multiplier requires --translate")
            if args.translate_history_multiplier < 1:
                parser.error("--translate-history-multiplier must be >= 1")
        if args.translate_temperature != 0.0 and args.translate is None:
            parser.error("--translate-temperature requires --translate")
        if args.translate_temperature < 0:
            parser.error("--translate-temperature must be >= 0")
        # Tri-state: explicit --romanize/--no-romanize wins; otherwise default
        # on only for CJK source languages (anyascii on Latin-script sources is
        # rarely useful, and auto-detect can't be resolved up front).
        romanize = is_cjk(args.language) if args.romanize is None else args.romanize
        # Hybrid live: a commit backend (--commit-backend, else
        # LIVE_COMMIT_ASR_BACKEND) routes finals there. --llm-asr bypasses
        # the transcription server, so it has no commit route.
        if args.commit_model and not args.commit_backend and not COMMIT_ASR_BACKEND:
            parser.error("--commit-model requires --commit-backend (or LIVE_COMMIT_ASR_BACKEND)")
        if args.llm_asr and (args.commit_backend or args.commit_model):
            parser.error("--commit-backend / --commit-model are not supported with --llm-asr")
        commit_backend = "" if args.llm_asr else (args.commit_backend or COMMIT_ASR_BACKEND)
        # The env model belongs to the env backend: a --commit-backend naming
        # a different one must not inherit it.
        commit_model = args.commit_model or (
            COMMIT_ASR_MODEL_ID if commit_backend == COMMIT_ASR_BACKEND else ""
        )
        if commit_backend and commit_backend not in KNOWN_BACKENDS:
            parser.error(f"unknown commit backend {commit_backend!r} (choose from: {', '.join(KNOWN_BACKENDS)})")
        if commit_backend:
            # LIVE_PROV_ASR_* default the session (= preview) backend/model
            # of a hybrid session only; without a commit backend the usual
            # --backend / TRANSCRIPT_BACKEND resolution applies untouched.
            # The env model belongs to the env backend, as above.
            if not args.model and PROV_ASR_MODEL_ID and (args.backend or PROV_ASR_BACKEND) == PROV_ASR_BACKEND:
                args.model = PROV_ASR_MODEL_ID
            args.backend = args.backend or PROV_ASR_BACKEND or None
        asr_client, asr_model, asr_base_url = open_asr_session()
        commit_route = resolve_commit_route(commit_backend, commit_model)
        # The commit LLM serves committed-line translation and the ja romaji
        # correction; with neither in play there is nothing for it to do.
        ja_romaji = romanize and to_iso_code(args.language) == "ja"
        if args.romaji_llm_model and not ja_romaji:
            parser.error("--romaji-llm-model requires --language ja with romanization on")
        if args.translate is not None or ja_romaji:
            configure_commit_llm(args.commit_llm_model)
        # The romaji LLM, when set, takes the ja romaji correction off the
        # commit LLM (e.g. a local model while finals translate remotely).
        if ja_romaji:
            configure_romaji_llm(args.romaji_llm_model)
        try:
            live_capture(
                asr_client=asr_client,
                asr_base_url=asr_base_url,
                model=asr_model,
                language=args.language,
                prompt=args.prompt,
                history=args.history,
                history_seconds=args.history_seconds,
                translate_target=args.translate,
                translate_prompt=args.translate_prompt,
                translate_system=args.translate_system_prompt,
                translate_history_seconds=args.translate_history_seconds,
                translate_history_multiplier=args.translate_history_multiplier,
                translate_temperature=args.translate_temperature,
                romanize=romanize,
                theme=args.theme,
                commit_route=commit_route,
            )
        except KeyboardInterrupt:
            log.info("stopped")
        except APIConnectionError:
            sys.exit(f"error: could not connect to transcription backend at {asr_base_url}")
    elif args.input is not None:
        if not args.input.exists():
            parser.error(f"File not found: {args.input}")
        if args.translate is not None:
            parser.error("--translate is only supported with --live")
        if args.translate_prompt is not None:
            parser.error("--translate-prompt is only supported with --live")
        if args.translate_system_prompt is not None:
            parser.error("--translate-system-prompt is only supported with --live")
        if args.translate_history_seconds is not None:
            parser.error("--translate-history-seconds is only supported with --live")
        if args.translate_history_multiplier is not None:
            parser.error("--translate-history-multiplier is only supported with --live")
        if args.translate_temperature != 0.0:
            parser.error("--translate-temperature is only supported with --live")
        if args.commit_backend or args.commit_model or args.commit_llm_model:
            parser.error("--commit-backend / --commit-model / --commit-llm-model are only supported with --live")
        if args.romaji_llm_model:
            parser.error("--romaji-llm-model is only supported with --live")
        if args.romanize is not None:
            parser.error("--romanize/--no-romanize is only supported with --live")
        if args.theme != "dark":
            parser.error("--theme is only supported with --live")
        reference_srt: Path | None = None
        if args.context_src is not None:
            ctx_path = Path(args.context_src)
            if not ctx_path.exists():
                parser.error(f"Context source not found: {ctx_path}")
            if ctx_path.suffix.lower() == ".srt":
                reference_srt = ctx_path
            else:
                parser.error(f"--context-src only supports .srt files for now (got {ctx_path.suffix})")
        asr_client, asr_model, asr_base_url = open_asr_session()
        try:
            transcribe_file(args.input, asr_client=asr_client, model=asr_model, language=args.language, prompt=args.prompt, output=args.output, reference_srt=reference_srt, history=args.history, history_seconds=args.history_seconds, use_llm_asr=args.llm_asr)
        except APIConnectionError:
            sys.exit(f"error: could not connect to transcription backend at {asr_base_url}")
        except APIStatusError as exc:
            sys.exit(f"error: server returned {exc.status_code}: {exc.message}")


if __name__ == "__main__":
    main()
