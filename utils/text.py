from __future__ import annotations

import logging
import os

log = logging.getLogger("subsvibe.text")

FULLSTOP_MARKERS = frozenset((".", "。", "．", "｡"))
SENTENCE_END_MARKERS = frozenset((".", "!", "?", "。", "！", "？"))
SOFT_BREAK_MARKERS = frozenset((",", "、", "，", ";", "；", ":", "："))
CLOSING_PUNCTUATION = frozenset(".,!?;:)]}、。，！？；：」』）》〉】")
OPENING_PUNCTUATION = frozenset("([{'\"「『《〈【")

SUBTITLE_MAX_LINE_CJK = 16
SUBTITLE_MAX_LINE_LATIN = 42


def contains_cjk(value: str) -> bool:
    for ch in value:
        code = ord(ch)
        if (
            0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0x3040 <= code <= 0x30FF
            or 0xF900 <= code <= 0xFAFF
        ):
            return True
    return False


def max_line_chars(text: str) -> int:
    return SUBTITLE_MAX_LINE_CJK if contains_cjk(text) else SUBTITLE_MAX_LINE_LATIN


def is_overlong(text: str) -> bool:
    return len(text) >= max_line_chars(text)


def strip_trailing_fullstop(text: str) -> str:
    return text[:-1].rstrip() if text and text[-1] in FULLSTOP_MARKERS else text


HALLUCINATION_REPEAT_THRESHOLD = 20
HALLUCINATION_PATTERN_MAX_LEN = 20


def strip_hallucinations(text: str, threshold: int = HALLUCINATION_REPEAT_THRESHOLD) -> str:
    """Collapse runaway character and short-pattern repetitions that ASR
    models sometimes emit (whisper-family especially). A run of any char
    or short pattern longer than `threshold` collapses to one copy."""
    if not text:
        return text

    def fix_char_repeats(s: str, thresh: int) -> str:
        out: list[str] = []
        i, n = 0, len(s)
        while i < n:
            count = 1
            while i + count < n and s[i + count] == s[i]:
                count += 1
            if count > thresh:
                out.append(s[i])
            else:
                out.append(s[i:i + count])
            i += count
        return "".join(out)

    def fix_pattern_repeats(s: str, thresh: int, max_len: int = HALLUCINATION_PATTERN_MAX_LEN) -> str:
        n = len(s)
        if n < thresh * 2:
            return s
        i = 0
        out: list[str] = []
        while i <= n - thresh * 2:
            found = False
            for k in range(1, max_len + 1):
                if i + k * thresh > n:
                    break
                pattern = s[i:i + k]
                if not all(s[i + r * k:i + r * k + k] == pattern for r in range(1, thresh)):
                    continue
                end = i + thresh * k
                while end + k <= n and s[end:end + k] == pattern:
                    end += k
                out.append(pattern)
                out.append(fix_pattern_repeats(s[end:], thresh, max_len))
                i = n
                found = True
                break
            if not found:
                out.append(s[i])
                i += 1
        if i < n:
            out.append(s[i:])
        return "".join(out)

    return fix_pattern_repeats(fix_char_repeats(text, threshold), threshold)


# Full-width sentence-end and soft-break marks. Unlike "." or "," ("3.5",
# "U.S.", "1,000") they never sit inside a word, so one inside a token
# separates two words the provider ran together.
_WIDE_BREAK_MARKS = frozenset(c for c in SENTENCE_END_MARKERS | SOFT_BREAK_MARKERS if ord(c) > 0x2FFF)

# Marks that sit inside a number: decimal points, group separators (the
# non-breaking spaces included), times, fractions, ranges and signs.
NUMERIC_SEPARATORS = frozenset(".,:/-+．٫٬\u00a0\u202f")


def joins_number(left: str, mark: str, right: str) -> bool:
    """True when `left`, `mark` and `right` read as one number: decimal digits
    either side of one numeric separator ("3.5", "1,000", "12:30") or of
    nothing, as a tokenizer that splits a number into digits leaves them."""
    return (
        (not mark or mark in NUMERIC_SEPARATORS)
        and left[-1:].isdecimal()
        and right[:1].isdecimal()
    )


def fold_word_marks(words: list[dict]) -> list[dict]:
    """Turn word-timestamp output that carries punctuation (as separate
    mark-only tokens, or embedded in tokens) into subtitle words: internal
    marks stay in `word`, boundary marks go to `trailing`, which is what
    entries_from_words flushes on. If any word has non-empty `trailing`,
    attach_punctuation returns all words untouched, so the response text
    cannot restore discarded internal marks or misplace punctuation due to
    a text-vs-words spelling difference.

    A leading mark goes to the previous word's trailing, a trailing mark to
    this word's; a token that is only marks is dropped with its text and
    time span folded into the previous word. Marks before the first
    letter-bearing word have no word to hang on and are dropped. A token
    holding a full-width break mark between letters ("Hi。Hello。Hello", which
    a provider returns whole because it has no spaces) is split there into
    one word per piece, each carrying its mark as `trailing` and a share of
    the token's time span by non-mark character count; other interior marks
    are kept verbatim. Input dicts carry `word` (or `text`), `start`, `end`
    and any other fields, which are kept; the output always uses `word`.

    A provider returns a number as one token, marks and all ("0.8",
    "1,500"), so digits either side of a token boundary are two numbers
    ("3 4人", "1, 2", "1990. 20"). The word stream has no whitespace, so
    where such a boundary would read as one number (joins_number) its
    `trailing` gets a space."""
    import unicodedata

    def is_mark(c: str) -> bool:
        return unicodedata.category(c).startswith(("P", "Z", "S"))

    out: list[dict] = []
    for raw in words:
        w = dict(raw)
        token = str(w.pop("word", None) or w.pop("text", None) or "")
        w.pop("text", None)
        first = next((i for i, c in enumerate(token) if not is_mark(c)), None)
        if first is None:
            if out:
                out[-1]["trailing"] += token
                if w.get("end") is not None:
                    out[-1]["end"] = max(float(out[-1]["end"] or 0.0), float(w["end"]))
            continue
        last = next(i for i in range(len(token) - 1, -1, -1) if not is_mark(token[i]))
        head, body, tail = token[:first], token[first:last + 1], token[last + 1:]
        if out:
            out[-1]["trailing"] += head
        # [body, trailing marks] per piece; a mark run splits the body only
        # when it holds a full-width break mark. Other runs stay in the body.
        pieces: list[list[str]] = [["", ""]]
        run = ""
        for c in body:
            if is_mark(c):
                run += c
                continue
            if run and not _WIDE_BREAK_MARKS.isdisjoint(run):
                pieces[-1][1] = run
                pieces.append(["", ""])
            else:
                pieces[-1][0] += run
            run = ""
            pieces[-1][0] += c
        pieces[-1][1] = str(w.get("trailing") or "") + tail
        timed = len(pieces) > 1 and w.get("start") is not None and w.get("end") is not None
        start = float(w["start"]) if timed else 0.0
        counts = [sum(not is_mark(c) for c in text) for text, _ in pieces]
        per_letter = (float(w["end"]) - start) / sum(counts) if timed else 0.0
        done = 0
        for (text, marks), count in zip(pieces, counts):
            piece = {**w, "word": text, "trailing": marks}
            if timed:
                piece["start"] = start + per_letter * done
                done += count
                piece["end"] = start + per_letter * done
            out.append(piece)
    # With no marks at all, attach_punctuation reads the spacing from the
    # response text instead, and a whitespace `trailing` would stop it.
    if any(w["trailing"] for w in out):
        for w, nxt in zip(out, out[1:]):
            if joins_number(w["word"], w["trailing"], nxt["word"]):
                w["trailing"] += " "
    return out


# How far past the cursor attach_punctuation looks for the next word. Between
# two consecutive aligner words the full text holds only punctuation and
# whitespace, so a hit further out than this is a false one (a one-character
# CJK token recurs every few characters) rather than the word itself.
ATTACH_SEARCH_SLACK = 24


def _has_word_chars(s: str) -> bool:
    return any(c.isalnum() for c in s)


def attach_punctuation(words: list[dict], full_text: str) -> list[dict]:
    """Walk full_text and append surrounding punctuation/whitespace to each
    aligner word, since the forced aligner strips all non-letter chars.

    Each input word must have a `text` (or `word`) field; output words get
    `text` and `trailing` fields populated, with all other fields preserved.
    Words that already carry a non-empty `trailing` (a backend that emits
    marks as tokens and folded them in itself) are returned as they are,
    with `text` filled in; full_text is not consulted.

    A token that cannot be located in full_text is treated as a spelling
    difference, not as missing: the search for later words stays local
    (ATTACH_SEARCH_SLACK plus the unmatched tokens' length, and a hit that
    skips word characters must be confirmed by the following token), and the
    span of full_text that stands in for the unmatched run goes into the
    run's last word as `trailing` with those words' own `text` left empty.
    The output text is therefore always full_text in order, never a token
    plus its full_text spelling twice, and a miss cannot cascade to the end
    of the text. When the skipped span holds no word characters the tokens
    were genuinely absent from full_text and keep their own text. If no
    token matches at all, the words keep their text and full_text is ignored
    (one warning), so timing survives at the cost of punctuation."""
    def _word_text(w: dict) -> str:
        return str(w.get("text") or w.get("word") or "")

    def _trailing(w: dict) -> str:
        return str(w.get("trailing") or "")

    if any(_trailing(w) for w in words):
        return [{**w, "text": _word_text(w), "trailing": _trailing(w)} for w in words]

    enriched: list[dict] = [{**w, "text": "", "trailing": ""} for w in words]
    if not enriched or not full_text:
        return enriched

    tokens = [_word_text(w) for w in words]
    cursor = 0
    n = len(full_text)
    pending: list[int] = []  # words not located since the last match
    matched = 0
    collapsed = 0

    def _find(token: str, start: int, budget: int) -> int:
        return full_text.find(token, start, min(n, start + budget))

    def _settle_pending(span: str) -> None:
        """`span` is the full_text between the last match and the next one;
        it stands in for the pending tokens when it holds word characters."""
        nonlocal collapsed
        if not pending:
            return
        if _has_word_chars(span):
            collapsed += len(pending)
        else:
            for i in pending:
                enriched[i]["text"] = tokens[i]
        enriched[pending[-1]]["trailing"] += span
        pending.clear()

    for idx, word in enumerate(enriched):
        token = tokens[idx]
        if not token:
            continue
        budget = len(token) + ATTACH_SEARCH_SLACK + sum(len(tokens[i]) for i in pending)
        match = _find(token, cursor, budget)
        if match >= 0 and _has_word_chars(full_text[cursor:match]):
            nxt = next((t for t in tokens[idx + 1:] if t), None)
            if nxt is not None and _find(nxt, match + len(token), len(nxt) + ATTACH_SEARCH_SLACK) < 0:
                match = -1
        if match < 0:
            pending.append(idx)
            continue
        leading = full_text[cursor:match]
        if pending:
            _settle_pending(leading)
        elif leading and idx > 0:
            enriched[idx - 1]["trailing"] += leading
        word["text"] = token
        cursor = match + len(token)
        matched += 1

    if matched == 0:
        log.warning(
            "attach_punctuation: none of %d words found in text (%d chars); keeping word text without punctuation",
            len(tokens), n,
        )
        for i, w in enumerate(enriched):
            w["text"] = tokens[i]
            w["trailing"] = ""
        return enriched

    tail = full_text[cursor:]
    if pending:
        _settle_pending(tail)
    elif tail:
        enriched[-1]["trailing"] += tail
    if collapsed:
        log.debug("attach_punctuation: %d of %d words not found verbatim; spelled from text", collapsed, len(tokens))
    return enriched


# Line ending used for files SubsVibe writes (SRT subtitles, log files).
# Python text mode translates "\n" to os.linesep, which makes output CRLF on
# Windows and LF elsewhere; SUBSVIBE_NEWLINE pins it instead. Accepted: "lf",
# "crlf", or "auto". Unset (or unrecognised) means auto.
_NEWLINE_MODES = {"lf": "\n", "crlf": "\r\n", "auto": None}


def output_newline() -> str | None:
    """Return the `newline=` argument for open()/FileHandler, per
    SUBSVIBE_NEWLINE. None means "translate to the platform default"."""
    mode = os.environ.get("SUBSVIBE_NEWLINE", "auto").strip().lower()
    return _NEWLINE_MODES.get(mode, None)
