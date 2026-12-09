"""Unit test: fold_word_marks splits a token at a full-width break mark.

Run directly (no pytest):  scripts/core/python.sh tests/test_fold_word_marks.py

A provider returns unspaced text as one word ("Hi。Hello。Hello。Hello，" over
15 s). Removing the marks inside it glued the letters ("HiHelloHelloHello")
and lost the sentence ends, so four utterances became one cue. Needs no
server, model or network.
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
# are still removed, never split on.
words = fold(("「さい。", 0.0, 0.5), ("、", 0.5, 0.5), ("3.5", 0.5, 1.0), ("U.S.", 1.0, 1.5))
assert [(w["word"], w["trailing"]) for w in words] == [("さい", "。、"), ("35", ""), ("US", ".")], words

print("OK")
