"""Unit test: preserve internal punctuation while splitting full-width breaks.

Run directly (no pytest):  scripts/core/python.sh tests/test_fold_word_marks.py

A provider returns unspaced text as one word ("Hi。Hello。Hello。Hello，" over
17 s). Removing its full-width breaks glued the letters and lost sentence
ends; removing other internal marks corrupted numbers such as "3.5".
Needs no server, model or network.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "client"))

from subtitle import entries_from_words  # noqa: E402
from utils.text import attach_punctuation, fold_word_marks  # noqa: E402


def fold(*tokens: tuple[str, float, float]) -> list[dict]:
    return fold_word_marks([{"word": w, "start": s, "end": e} for w, s, e in tokens])


# One token, 17 letters over 17 s: split at each 。 and ，, timed by letters.
words = fold(("Hi。Hello。Hello。Hello，", 0.0, 17.0), ("谢", 17.0, 17.3), ("谢", 17.3, 17.6), ("。", 17.6, 17.6))
assert [(w["word"], w["trailing"]) for w in words[:4]] == [("Hi", "。"), ("Hello", "。"), ("Hello", "。"), ("Hello", "，")], words
assert [(round(w["start"], 3), round(w["end"], 3)) for w in words[:4]] == [(0.0, 2.0), (2.0, 7.0), (7.0, 12.0), (12.0, 17.0)], words

# Each sentence end now flushes its own cue.
entries = entries_from_words(attach_punctuation(words, ""))
assert [e["text"] for e in entries] == ["Hi", "Hello", "Hello", "Hello，谢谢"], entries

# Leading, trailing and mark-only tokens fold as before; other interior marks
# stay inside the word, never split on.
words = fold(("「さい。", 0.0, 0.5), ("、", 0.5, 0.5), ("3.5", 0.5, 1.0), ("U.S.", 1.0, 1.5))
assert [(w["word"], w["trailing"]) for w in words] == [("さい", "。、"), ("3.5", ""), ("U.S", ".")], words

# Preserve punctuation, symbols and separators between non-mark characters.
for token, body, trailing in [
    ("3.5", "3.5", ""),
    ("1,000", "1,000", ""),
    ("12:30", "12:30", ""),
    ("3/4", "3/4", ""),
    ("don't", "don't", ""),
    ("state-of-the-art", "state-of-the-art", ""),
    ("U.S.", "U.S", "."),
    ("3+5", "3+5", ""),
    ("1\u202f000", "1\u202f000", ""),
    ("３．５", "３．５", ""),
]:
    words = fold((token, 2.0, 3.0))
    assert words == [{"word": body, "trailing": trailing, "start": 2.0, "end": 3.0}], words

# A different word's trailing mark bypasses full-text recovery for the whole
# list. Numeric punctuation must survive even when full_text cannot help.
words = fold(("3.5", 0.0, 0.25), ("per", 0.25, 0.5), ("1,000", 0.5, 0.75), ("people.", 0.75, 1.0))
for full_text in ("3.5 per 1,000 people.", "", "A different provider spelling."):
    enriched = attach_punctuation(words, full_text)
    assert [w["text"] for w in enriched] == ["3.5", "per", "1,000", "people"], enriched
    entries = entries_from_words(enriched)
    assert entries == [{"start": 0.0, "end": 1.0, "text": "3.5 per 1,000 people"}], entries

# With no trailing marks, the normal full-text attachment path still works.
words = fold(("3.5", 0.0, 0.5), ("litres", 0.5, 1.0))
enriched = attach_punctuation(words, "3.5 litres.")
assert [(w["text"], w["trailing"]) for w in enriched] == [("3.5", " "), ("litres", ".")], enriched
assert [e["text"] for e in entries_from_words(enriched)] == ["3.5 litres"]

# Mixed numeric/abbreviation pieces retain punctuation, but split timing is
# still proportional to non-mark counts (2:4:2), not displayed length (3:5:3).
raw = {"text": "3.5。1,000，U.S.", "start": 10.0, "end": 18.0, "trailing": "!", "speaker": "A"}
original = dict(raw)
words = fold_word_marks([raw])
assert raw == original, raw
assert words == [
    {"word": "3.5", "start": 10.0, "end": 12.0, "trailing": "。", "speaker": "A"},
    {"word": "1,000", "start": 12.0, "end": 16.0, "trailing": "，", "speaker": "A"},
    {"word": "U.S", "start": 16.0, "end": 18.0, "trailing": "!.", "speaker": "A"},
], words

# Every existing full-width break still splits, carrying its entire mark run.
for mark in "。！？、，；：":
    words = fold((f"3.5{mark}」kg", 0.0, 4.0))
    assert [(w["word"], w["trailing"]) for w in words] == [("3.5", mark + "」"), ("kg", "")], words
    assert [(w["start"], w["end"]) for w in words] == [(0.0, 2.0), (2.0, 4.0)], words

# A provider returns a number as one token, so digits either side of a token
# boundary are two numbers. Where the client would join them (nothing or one
# numeric separator between) the boundary gets a space; other marks stay as
# they are, and so does a stream with no marks (attach_punctuation then reads
# the spacing from the text).
for tokens, expected in [
    (("3", "4", "人。"), [("3", " "), ("4", ""), ("人", "。")]),
    (("1", ",", "2", ".", "5."), [("1", ", "), ("2", ". "), ("5", ".")]),
    (("3", "、", "4", "人。"), [("3", "、"), ("4", ""), ("人", "。")]),
    (("1,500", "円。"), [("1,500", ""), ("円", "。")]),
    (("3", "4", "人"), [("3", ""), ("4", ""), ("人", "")]),
]:
    words = fold(*((t, float(i), float(i + 1)) for i, t in enumerate(tokens)))
    assert [(w["word"], w["trailing"]) for w in words] == expected, (tokens, words)
words = fold(*((t, i / 4, (i + 1) / 4) for i, t in enumerate(("Count", "1", ",", "2", ",", "3", "."))))
assert [e["text"] for e in entries_from_words(attach_punctuation(words, ""))] == ["Count 1, 2, 3"]

print("OK")
