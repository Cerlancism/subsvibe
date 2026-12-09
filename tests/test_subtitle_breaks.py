"""Unit test: a CJK cue runs on to the next punctuation, up to 48 characters.

Run directly (no pytest):  scripts/core/python.sh tests/test_subtitle_breaks.py

Character-level word backends report one "word" per character, so the cut
once forced at 32 characters landed inside words ("...フェスアンコ" | "ール...").
The three places that apply the cue budget (`cue_budget` in
./client/subtitle.py) must agree, or write_srt re-splits or wraps what
entries_from_words kept whole. Needs no server, model or network.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "client"))

from subtitle import entries_from_words, write_srt  # noqa: E402


def char_words(text: str) -> list[dict]:
    """One word per character; a 、 or 。 becomes the previous word's trailing."""
    words: list[dict] = []
    for ch in text:
        if ch in "、。":
            words[-1]["trailing"] = ch
        else:
            t = len(words) * 0.1
            words.append({"text": ch, "start": t, "end": t + 0.1})
    return words


# 38 characters before the first mark: past the old 32, within the 48.
head = "ラブライブシリーズアニバーサリーラブライブフェスアンコールイン東京ドームにも"
tail = "リエラ出演させていただきますので"
entries = entries_from_words(char_words(f"{head}、{tail}。"))
assert [e["text"] for e in entries] == [head, tail], entries

# With no mark at all the cut is still forced, at 48 characters.
assert [len(e["text"]) for e in entries_from_words(char_words("あ" * 100))] == [48, 48, 4]

# write_srt neither re-splits nor wraps the 38-character cue.
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "out.srt"
    write_srt(entries[:1], out)
    assert out.read_text(encoding="utf-8").split("\n")[2].strip() == head

print("OK")
