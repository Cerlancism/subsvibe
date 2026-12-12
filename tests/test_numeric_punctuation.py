"""Offline regressions for numbers that reach the subtitle builder in pieces.

Run directly: scripts/core/python.sh tests/test_numeric_punctuation.py

The forced aligner strips punctuation and attach_punctuation restores it from
the transcript, so a number arrives split: Japanese (nagisa) cuts "1,500"
into digits, Chinese cuts "3.5" at the point. Its pieces must show as one
number while lists and sentence ends between digits stay apart. A remote
provider returns a number as one token, so there digits either side of a
token boundary are two numbers. Synthetic fixtures in the tokenizers'
shapes; needs no server, model or network.
"""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "client", ROOT / "server"):
    sys.path.insert(0, str(path))

from backends.remote import normalize_words  # noqa: E402
from subtitle import entries_from_words, write_srt  # noqa: E402
from utils.text import NUMERIC_SEPARATORS, attach_punctuation  # noqa: E402


def timed(parts: tuple[str, ...], key: str = "text") -> list[dict]:
    return [{key: part, "start": i / 4, "end": (i + 1) / 4} for i, part in enumerate(parts)]


def aligned(parts: tuple[str, ...], transcript: str) -> list[str]:
    """Entry texts for forced-aligner words, punctuation from the transcript."""
    words = timed(parts)
    before = copy.deepcopy(words)
    texts = [e["text"] for e in entries_from_words(attach_punctuation(words, transcript))]
    assert words == before, words
    return texts


def remote(parts: tuple[str, ...], text: str) -> list[str]:
    """Entry texts for provider tokens through the remote backend's folding."""
    words = normalize_words(timed(parts, "word"))
    return [e["text"] for e in entries_from_words(attach_punctuation(words, text))]


def built(*words: tuple[str, str, float, float]) -> list[dict]:
    """entries_from_words over (text, trailing, start, end) words."""
    return entries_from_words([{"text": t, "trailing": m, "start": s, "end": e} for t, m, s, e in words])


# Aligner pieces join into the number the transcript spells; lists, sentence
# ends and spaced marks between digits stay apart.
for parts, transcript, expected in [
    (("今", "は", "0", "8", "倍", "です"), "今は0.8倍です。", ["今は0.8倍です"]),
    (("1", "5", "0", "0", "円", "の", "1", "割"), "1,500円の1割。", ["1,500円の1割"]),
    (("1", "2", "3", "0", "に", "会おう"), "12:30に会おう。", ["12:30に会おう"]),
    (("现", "在", "是", "3", "5", "倍"), "现在是3.5倍。", ["现在是3.5倍"]),
    (("1", "000", "人"), "1,000人。", ["1,000人"]),
    (("Count", "1", "2", "3"), "Count 1, 2, 3.", ["Count 1, 2, 3"]),
    (("Born", "in", "1990", "20", "years", "later"), "Born in 1990. 20 years later.",
     ["Born in 1990", "20 years later"]),
    (("It", "was", "2020", "15", "people"), "It was 2020 - 15 people.", ["It was 2020 - 15 people"]),
    (("3", "4", "人", "ぐらい"), "3 4人ぐらい。", ["3 4人ぐらい"]),
]:
    assert aligned(parts, transcript) == expected, (parts, aligned(parts, transcript))

# Every numeric separator joins; whitespace after it, doubled marks and a
# non-digit after a full stop keep their boundary meaning.
for mark in NUMERIC_SEPARATORS:
    assert aligned(("x", "3", "5"), f"x 3{mark}5.") == [f"x 3{mark}5"], mark
for transcript, expected in [("3. 5.", ["3", "5"]), ("3.\n5.", ["3", "5"]), ("3..5.", ["3.", "5"]),
                             ('3." 5.', ['3."', "5"])]:
    assert aligned(("3", "5"), transcript) == expected, transcript
assert aligned(("3", "Next"), "3. Next.") == ["3", "Next"]

# Full-width breaks between digits still break (soft ones once a line is full).
prefix = "甲" * 16
for mark in "。！？、，；：":
    kept = mark if mark in "！？" else ""
    assert aligned((prefix, "3", "5"), f"{prefix}3{mark}5。") == [prefix + "3" + kept, "5"], mark

# A pause keeps pieces apart: 1 s after a mark, 2 s after none. The pause is
# measured from the piece before, not from a longer overlapping one.
for start, expected in ((1.999, ["3.5"]), (2.0, ["3", "5"])):
    assert [e["text"] for e in built(("3", ".", 0.0, 1.0), ("5", ".", start, start + 0.2))] == expected
for start, expected in ((2.999, ["35"]), (3.0, ["3", "5"])):
    assert [e["text"] for e in built(("3", "", 0.0, 1.0), ("5", ".", start, start + 0.2))] == expected
assert built(("3", ".", 0.0, 0.9), ("5", ".", 0.2, 0.3), ("6", ".", 1.4, 1.5)) == [
    {"start": 0.0, "end": 0.9, "text": "3.5"},
    {"start": 1.4, "end": 1.5, "text": "6"},
]

# A number moves as one word at the cue budget and never takes a soft break
# inside; it spans its pieces' outer times.
assert built(("x" * 81, "", 0.0, 0.25), ("3", ".", 0.25, 0.5), ("5", ".", 0.5, 1.0)) == [
    {"start": 0.0, "end": 0.25, "text": "x" * 81},
    {"start": 0.25, "end": 1.0, "text": "3.5"},
]
for mark in ",:":
    assert [e["text"] for e in built(("x" * 40, " ", 0.0, 0.5), ("1", mark, 0.5, 0.75), ("000", ".", 0.75, 1.0))] \
        == ["x" * 40 + " 1" + mark + "000"], mark
assert built(("3", ".", 1.235, 1.9), ("5", ".", 1.6, 1.8)) == [{"start": 1.235, "end": 1.9, "text": "3.5"}]

# Remote tokens: a number arrives whole ("0.8" was shown as "08"), and digits
# either side of a token boundary are two numbers, whatever the stream joins.
for parts, text, expected in [
    (("今", "は", "0.8", "倍", "です", "。"), "今は0.8倍です。", ["今は0.8倍です"]),
    (("1,500", "円", "の", "1", "割", "。"), "1,500円の1割。", ["1,500円の1割"]),
    (("Count", "1", ",", "2", ",", "3", "."), "Count 1, 2, 3.", ["Count 1, 2, 3"]),
    (("Born", "in", "1990.", "20", "years", "later."), "Born in 1990. 20 years later.",
     ["Born in 1990", "20 years later"]),
    (("3", "4", "人", "ぐらい", "。"), "3 4人ぐらい。", ["3 4人ぐらい"]),
    # With no marks at all the client reads the spacing from the text.
    (("3", "4", "人"), "34人", ["34人"]),
    (("3", "4", "人"), "3 4人", ["3 4人"]),
]:
    assert remote(parts, text) == expected, (parts, remote(parts, text))

# Export without duration normalization to verify the subtitle times exactly.
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "numeric.srt"
    entries = built(("3", ".", 65.123, 65.5), ("5", ".", 65.5, 66.8), ("Next", "!", 67.0, 67.6))
    write_srt(entries, out, normalize_durations=False)
    assert out.read_text(encoding="utf-8").splitlines() == [
        "1", "00:01:05,123 --> 00:01:06,800", "3.5", "",
        "2", "00:01:07,000 --> 00:01:07,600", "Next!", "",
    ]

print("OK")
