"""Helpers shared by the recording hooks and the span builder.

No third-party imports: recording hooks run under plain python3.
"""

from __future__ import annotations

import json

# Token counts of one model step -> span attribute. See transcript._usage.
TOKEN_ATTRS = {
    "input_tokens": "llm.token_count.prompt",
    "output_tokens": "llm.token_count.completion",
    "cache_read_tokens": "llm.token_count.prompt_details.cache_read",
}


def event_ns(event: dict) -> int:
    return int(event.get("ts_ns") or 0)


def middle_truncate(s, max_chars: int) -> str:
    """Keep the head and tail of s within max_chars, eliding the middle."""
    if s is None:
        return ""
    if not isinstance(s, str):
        s = json.dumps(s, default=str, ensure_ascii=False)
    if len(s) <= max_chars:
        return s
    half = max(max_chars, 0) // 2
    tail = s[-half:] if half else ""  # s[-0:] is the whole string
    return f"{s[:half]}\n…[{len(s)} chars, middle elided]…\n{tail}"


def read_records(path) -> list[dict]:
    """Read JSONL, skipping blank and half-written lines."""
    out = []
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return out
    # Split on b"\n" only: str.splitlines() also cuts at U+2028 and U+0085, which
    # occur raw inside a row. "replace": the last line can stop inside a character.
    for line in data.split(b"\n"):
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out
