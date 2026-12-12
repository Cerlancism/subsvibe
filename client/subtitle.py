from __future__ import annotations

import logging
from pathlib import Path

from utils.text import (
    CLOSING_PUNCTUATION,
    OPENING_PUNCTUATION,
    SENTENCE_END_MARKERS,
    SOFT_BREAK_MARKERS,
    contains_cjk,
    is_overlong,
    joins_number,
    max_line_chars,
    output_newline,
    strip_trailing_fullstop,
)

log = logging.getLogger("subsvibe.subtitle")

SRT_MIN_DURATION_SECONDS = 0.5
SRT_READING_BUFFER_SECONDS = 1.0
SRT_NEXT_GAP_SECONDS = 0.08
SRT_TAIL_EXTEND_SECONDS = 1.0
SRT_TAIL_EXTEND_GAP_SECONDS = 0.005

SRT_MAX_LINES = 2
# CJK text has no spaces, and character-level word backends (mai-transcribe,
# Scribe on katakana) report one "word" per character, so a cut forced at the
# 2-line budget lands inside words ("アンコ" | "ール"). A CJK cue may instead
# run on to this many lines' worth: most reach a punctuation flush before it.
SRT_MAX_LINES_CJK = 3
SRT_WRAP_RATIO = 2.0

WORD_GAP_FLUSH_SECONDS = 1.0
# A pause after a word that carries no mark is as likely a timing artifact
# as a break: character-level word backends (Scribe, Grok) leave a second
# inside です before the final す. Such a pause must be this long to flush.
WORD_GAP_FLUSH_UNMARKED_SECONDS = 2.0


# Full-width closing marks: CJK text continues straight after them, where an
# ASCII mark is followed by a space. Backends that emit each mark as its own
# word (mai-transcribe-2) otherwise produce "です。 それで".
_WIDE_CLOSING_PUNCTUATION = frozenset(c for c in CLOSING_PUNCTUATION if ord(c) > 0x2FFF)

# Iteration and sound marks sit between CJK code blocks and are not CJK by
# contains_cjk, yet they only ever continue the preceding character.
_CJK_JOINERS = frozenset("々〆ゝゞヽヾー")


def _is_cjk_glue(ch: str) -> bool:
    return ch in _CJK_JOINERS or contains_cjk(ch)


def _join_word_tokens(tokens: list[str]) -> str:
    """Join word/trailing tokens with script-aware spacing: adjacent CJK
    characters, CJK iteration marks, full-width punctuation and digits next
    to CJK are glued; everything else gets one space. Word backends that
    split on characters rather than words (mai-transcribe-2) would otherwise
    read "3 チーム 11 人", "甘 々", "です。 それで"."""
    text = ""
    for token in tokens:
        piece = token.strip()
        if not piece:
            continue
        if not text:
            text = piece
            continue
        prev, nxt = text[-1], piece[0]
        if (
            nxt in CLOSING_PUNCTUATION
            or prev in OPENING_PUNCTUATION
            or prev in _WIDE_CLOSING_PUNCTUATION
            or (_is_cjk_glue(prev) and _is_cjk_glue(nxt))
            or (prev.isdigit() and contains_cjk(nxt))
            or (contains_cjk(prev) and nxt.isdigit())
        ):
            text += piece
        else:
            text += f" {piece}"
    return text.strip()


def _accumulated_text(words: list[dict]) -> str:
    parts: list[str] = []
    for w in words:
        parts.append(str(w.get("text", "") or ""))
        trailing = str(w.get("trailing", "") or "")
        if trailing:
            parts.append(trailing)
    return _join_word_tokens(parts).strip()


# Unambiguous bracket/quote pairs. A closer may sit between a sentence-end
# mark and the end of a word's trailing ("。」") without hiding the sentence
# end; an opener at the end of a trailing ("。「") belongs to the next cue.
# ASCII quotes are left out of both: '"' opens and closes alike.
_BRACKET_CLOSERS = frozenset(")]}」』）》〉】")
_BRACKET_OPENERS = frozenset("([{「『《〈【")
_MARK_LOOKTHROUGH = _BRACKET_CLOSERS | _BRACKET_OPENERS | frozenset("\"'")


def cue_budget(text: str) -> int:
    """Most characters one cue may hold before a cut is forced."""
    lines = SRT_MAX_LINES_CJK if contains_cjk(text) else SRT_MAX_LINES
    return max_line_chars(text) * lines


def _endswith_any(s: str, markers: frozenset[str]) -> bool:
    """True when `s` ends with a marker, looking through brackets, quotes and
    spaces that follow it ("。」", "。「", '."')."""
    s = s.rstrip()
    i = len(s)
    while i and (s[i - 1] in _MARK_LOOKTHROUGH or s[i - 1].isspace()):
        i -= 1
    return i > 0 and s[i - 1] in markers


def _split_trailing(trailing: str) -> tuple[str, str]:
    """Split a word's trailing into (kept, carry): `carry` is the run of
    opening brackets (and spaces) at its end, which opens the next cue."""
    s = trailing.rstrip()
    i = len(s)
    while i and (s[i - 1] in _BRACKET_OPENERS or s[i - 1].isspace()):
        i -= 1
    return s[:i], s[i:]


def _paused(prev: dict, word: dict) -> bool:
    """A pause after `prev` long enough to end a cue: WORD_GAP_FLUSH_SECONDS
    after a word with a mark, WORD_GAP_FLUSH_UNMARKED_SECONDS after one
    without."""
    gap = float(word["start"]) - float(prev["end"])
    marked = bool(str(prev.get("trailing", "") or "").strip())
    return gap >= (WORD_GAP_FLUSH_SECONDS if marked else WORD_GAP_FLUSH_UNMARKED_SECONDS)


def _coalesce_numeric_words(words: list[dict]) -> list[dict]:
    """Merge the pieces of one number (joins_number) into one display word,
    so its marks neither gain spaces nor end a cue, and the cue budget cannot
    cut inside it. A pause between two pieces keeps them apart. A merged word
    spans its pieces and takes the last one's `trailing`; the input words are
    not modified."""
    out: list[dict] = []
    for i, word in enumerate(words):
        text = str(word.get("text") or "")
        if out and not _paused(words[i - 1], word):
            last = out[-1]
            left, mark = str(last.get("text") or ""), str(last.get("trailing") or "")
            if joins_number(left, mark, text):
                out[-1] = {
                    **last,
                    "text": left + mark + text,
                    "end": max(float(last["end"]), float(word["end"])),
                    "trailing": str(word.get("trailing") or ""),
                }
                continue
        out.append(word)
    return out


def entries_from_words(words: list[dict]) -> list[dict]:
    """Group aligner words into subtitle entries on word boundaries.

    The pieces of a number are merged first (_coalesce_numeric_words).
    Flushes on: gap >= WORD_GAP_FLUSH_SECONDS (WORD_GAP_FLUSH_UNMARKED_SECONDS
    when the previous word carries no mark), accumulated text reaching the
    cue budget (cue_budget), sentence-end punctuation, or soft-break punctuation when the
    accumulator already fills one line. A sentence end still counts when a
    closing bracket follows it ("。」"), and an opening bracket after it
    ("。「") moves to the start of the next cue instead of dangling at the end
    of this one. Timestamps come from the words' actual start/end so splits
    land on real boundaries (no character-proportional interpolation)."""
    entries: list[dict] = []
    current: list[dict] = []
    carry = ""

    def flush() -> None:
        if not current:
            return
        text = _accumulated_text(current).rstrip()
        while text and text[-1] in SOFT_BREAK_MARKERS:
            text = text[:-1].rstrip()
        text = strip_trailing_fullstop(text)
        if text:
            entries.append({
                "start": round(float(current[0]["start"]), 3),
                "end": round(float(current[-1]["end"]), 3),
                "text": text,
            })
        current.clear()

    for word in _coalesce_numeric_words(words):
        if current:
            if _paused(current[-1], word):
                flush()
            else:
                # would adding this word push us over the cue budget?
                tentative = _accumulated_text(current + [word])
                if len(tentative) > cue_budget(tentative):
                    flush()
        if carry:
            word = {**word, "text": carry + str(word.get("text", "") or "")}
            carry = ""
        current.append(word)
        trailing = str(word.get("trailing", "") or "")
        if _endswith_any(trailing, SENTENCE_END_MARKERS):
            kept, rest = _split_trailing(trailing)
            if rest.strip():
                current[-1] = {**current[-1], "trailing": kept}
                carry = rest.strip()
            flush()
        elif _endswith_any(trailing, SOFT_BREAK_MARKERS) and is_overlong(_accumulated_text(current)):
            flush()

    flush()
    if carry and entries:
        entries[-1]["text"] += carry
    return entries


def _srt_timestamp(seconds: float) -> str:
    """Format as HH:MM:SS,mmm. Rounds to whole milliseconds *first*, then
    decomposes, so a value like 1422.9996 carries into the next second
    (00:23:43,000) instead of emitting an invalid 4-digit ,1000 field."""
    total_ms = int(round(max(0.0, seconds) * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _find_split_point(text: str, budget: int) -> int:
    assert budget >= 1
    window = text[:budget]
    for markers in (SENTENCE_END_MARKERS, SOFT_BREAK_MARKERS):
        for i in range(len(window) - 1, -1, -1):
            if window[i] in markers:
                return i + 1
    space = window.rfind(" ")
    if space > 0:
        return space + 1
    return budget


def _split_text_at_boundaries(text: str, budget: int) -> list[str]:
    pieces: list[str] = []
    remaining = text
    while len(remaining) > budget:
        cut = _find_split_point(remaining, budget)
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        pieces.append(remaining)
    return [p for p in pieces if p]


def _split_overlong(entries: list[dict]) -> list[dict]:
    out: list[dict] = []
    for e in entries:
        text = e["text"].strip()
        budget = cue_budget(text)
        if len(text) <= budget:
            out.append(e)
            continue
        pieces = _split_text_at_boundaries(text, budget)
        if len(pieces) <= 1:
            out.append(e)
            continue
        duration = e["end"] - e["start"]
        if duration < SRT_MIN_DURATION_SECONDS * len(pieces):
            log.warning(
                "kept overlong entry [%.3f-%.3f] (%d chars, %d pieces) intact - "
                "splitting would produce sub-minimum pieces",
                e["start"], e["end"], len(text), len(pieces),
            )
            out.append(e)
            continue
        total_chars = sum(len(p) for p in pieces)
        cursor = e["start"]
        for piece in pieces:
            share = duration * (len(piece) / total_chars)
            out.append({"start": cursor, "end": cursor + share, "text": piece})
            cursor += share
        out[-1]["end"] = e["end"]
    return out


def _collapse_whitespace(text: str) -> str:
    """Flatten every whitespace run inside a cue's text to a single space.

    Newlines are the reason this exists: a blank line inside a cue terminates
    the block early, so a strict SRT parser sees more cues than were written -
    index labels then run ahead of their real position and the final label
    undercounts the file. Tabs, non-breaking spaces and the CJK ideographic
    space collapse too, which is what we want inside a single cue."""
    return " ".join(text.split())


def _wrap_two_lines(text: str) -> str:
    text = _collapse_whitespace(text)
    line_max = max_line_chars(text)
    # A cue within its budget stays on one line: a CJK cue past two lines'
    # worth would otherwise take a line break at its midpoint, inside a word.
    if len(text) <= max(int(line_max * SRT_WRAP_RATIO), cue_budget(text)):
        return text
    midpoint = len(text) // 2
    best = -1
    for offset in range(midpoint):
        directions = (0,) if offset == 0 else (-1, 1)
        for direction in directions:
            i = midpoint + direction * offset
            if 0 < i < len(text):
                if text[i - 1] in SENTENCE_END_MARKERS or text[i - 1] in SOFT_BREAK_MARKERS:
                    best = i
                    break
                if text[i] == " ":
                    best = i
                    break
        if best != -1:
            break
    if best == -1:
        best = midpoint
    line1 = text[:best].rstrip()
    line2 = text[best:].lstrip()
    return f"{line1}\n{line2}"


def _merge_degenerate(entries: list[dict]) -> list[dict]:
    """Repair entries where start == end (aligner returned zero-span words for
    a whole run). For each maximal run of degenerate entries, collapse the run
    into a single entry spanning from the previous valid entry's end (or the
    run's pinned timestamp) to the next valid entry's start, concatenating
    their text. The run also absorbs subsequent entries whose start equals
    the run's pinned timestamp, even if their end > start - those come from
    the same bad aligner result and have nonsensical end values."""
    out: list[dict] = [dict(e) for e in entries]
    result: list[dict] = []
    n = len(out)
    i = 0
    while i < n:
        if out[i]["end"] > out[i]["start"]:
            result.append(out[i])
            i += 1
            continue
        pinned = out[i]["start"]
        j = i
        while j < n and (out[j]["end"] <= out[j]["start"] or out[j]["start"] == pinned):
            j += 1
        prev_end = result[-1]["end"] if result else pinned
        next_start = out[j]["start"] if j < n else pinned + SRT_MIN_DURATION_SECONDS * (j - i)
        span_start = max(prev_end, pinned)
        span_end = max(next_start, span_start)
        count = j - i
        merged_text = " ".join(out[k]["text"].strip() for k in range(i, j) if out[k]["text"].strip()).strip()
        log.debug(
            "merged %d degenerate entr%s pinned at %.3fs into one across [%.3f–%.3f]",
            count, "y" if count == 1 else "ies", pinned, span_start, span_end,
        )
        result.append({
            "start": round(span_start, 3),
            "end": round(span_end, 3),
            "text": merged_text,
        })
        i = j
    return result


def _fix_overlaps(entries: list[dict]) -> list[dict]:
    """Ensure each entry starts strictly after the previous one ends. When the
    next entry's start <= previous end, push it to prev_end + 1ms (and extend
    its end if needed to keep start < end)."""
    out: list[dict] = [dict(e) for e in entries]
    for i in range(1, len(out)):
        prev_end = out[i - 1]["end"]
        if out[i]["start"] <= prev_end:
            new_start = round(prev_end + 0.001, 3)
            log.debug(
                "overlap: entry %d start=%.3f <= prev end=%.3f, bumped to %.3f",
                i, out[i]["start"], prev_end, new_start,
            )
            out[i]["start"] = new_start
            if out[i]["end"] < new_start:
                out[i]["end"] = new_start
    return out


def _normalize_durations(entries: list[dict]) -> list[dict]:
    """Ensure every entry meets SRT_MIN_DURATION_SECONDS. Entries already long
    enough are left untouched (real word-end timestamp preserved). Short entries
    are extended forward, capped at SRT_NEXT_GAP_SECONDS before the next entry;
    if that's still not enough, merged forward into the next entry. The merge
    can produce overlong text for packed runs of short entries - callers should
    re-run _split_overlong afterward."""
    out: list[dict] = [dict(e) for e in entries]
    i = 0
    while i < len(out):
        e = out[i]
        if e["end"] - e["start"] >= SRT_MIN_DURATION_SECONDS:
            i += 1
            continue

        target_end = e["start"] + SRT_MIN_DURATION_SECONDS
        if i + 1 < len(out):
            target_end = min(target_end, out[i + 1]["start"] - SRT_NEXT_GAP_SECONDS)
        new_end = max(e["end"], target_end)

        if new_end - e["start"] >= SRT_MIN_DURATION_SECONDS or i + 1 >= len(out):
            e["end"] = new_end
            i += 1
            continue

        nxt = out[i + 1]
        merged_text = f"{e['text'].strip()} {nxt['text'].strip()}".strip()
        out[i + 1] = {"start": e["start"], "end": nxt["end"], "text": merged_text}
        del out[i]

    for i, e in enumerate(out):
        cap = e["end"] + SRT_TAIL_EXTEND_SECONDS
        if i + 1 < len(out):
            cap = min(cap, out[i + 1]["start"] - SRT_TAIL_EXTEND_GAP_SECONDS)
        if cap > e["end"]:
            e["end"] = round(cap, 3)
    return out


def write_srt(entries: list[dict], out_path: Path, *, normalize_durations: bool = True) -> None:
    """`normalize_durations=False` skips the _normalize_durations pass for
    entries whose timings come straight from the ASR model's own segments
    (faster-whisper): those timestamps are trusted as-is, including sub-minimum
    durations and tail gaps. Forced-aligner-derived entries (word paths) keep
    the pass — aligner word timings routinely need the min-duration repair."""
    log.info("post-processing %d subtitle entries", len(entries))
    # Collapse before anything measures text: every later pass sizes line
    # budgets against this text, and _wrap_two_lines is the only pass allowed
    # to reintroduce a newline.
    entries = [
        {**e, "text": _collapse_whitespace(e["text"])}
        for e in entries
        if e["text"].strip()
    ]
    log.info("after dropping empty entries: %d entries", len(entries))
    entries = _merge_degenerate(entries)
    log.info("after _merge_degenerate: %d entries", len(entries))
    entries = _fix_overlaps(entries)
    log.info("after _fix_overlaps: %d entries", len(entries))
    if normalize_durations:
        entries = _normalize_durations(entries)
        log.info("after _normalize_durations: %d entries", len(entries))
    else:
        log.info("skipping _normalize_durations (segment-timed backend)")
    entries = _split_overlong(entries)
    log.info("after _split_overlong: %d entries", len(entries))
    if entries:
        lengths = sorted(len(e["text"]) for e in entries)
        n = len(lengths)
        median = lengths[n // 2] if n % 2 else (lengths[n // 2 - 1] + lengths[n // 2]) / 2
        log.info(
            "entry text length - avg=%.1f median=%.1f min=%d max=%d",
            sum(lengths) / n, median, lengths[0], lengths[-1],
        )
    with out_path.open("w", encoding="utf-8", newline=output_newline()) as f:
        for i, e in enumerate(entries, 1):
            f.write(f"{i}\n")
            f.write(f"{_srt_timestamp(e['start'])} --> {_srt_timestamp(e['end'])}\n")
            f.write(f"{_wrap_two_lines(e['text'].strip())}\n\n")
    log.info("wrote %d subtitles to %s", len(entries), out_path)
