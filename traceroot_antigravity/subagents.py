"""Find the subagents a turn started and hang their steps under the call that started them.

A subagent is a conversation of its own, with its own transcript in the same brain folder:
  <brain>/<conversation id>/.system_generated/logs/transcript_full.jsonl
The output of invoke_subagent names its conversation id. The path is built from that id
and never taken from the output, so tool output cannot point the plugin at another file.
"""

from __future__ import annotations

from pathlib import Path

from .text import read_records
from .transcript import QUIET_NS, Turn, mark_ended, read_turns

MAX_DEPTH = 10


def full_transcript(path: Path) -> Path:
    """transcript.jsonl leaves out long texts. Use the full one next to it if it is there."""
    full = path.with_name("transcript_full.jsonl")
    return full if full.is_file() else path


def changed_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def attach_subagents(turn: Turn, brain: Path, events: list[dict], now_ns: int) -> bool:
    """Fill in every call's subagents, nested ones too. True while one of them still works."""
    seen = {turn.conversation_id}

    def attach(turn: Turn, depth: int) -> bool:
        working = False
        for call in (c for s in turn.steps for c in s.tool_calls):
            for child in call["children"]:
                if child in seen:
                    continue
                seen.add(child)
                path = full_transcript(
                    brain / child / ".system_generated" / "logs" / "transcript.jsonl"
                )
                changed = changed_ns(path)
                runs = read_turns(read_records(path), child, events, turn.conversation_id)
                mark_ended(runs, now_ns, changed)
                if runs and not runs[-1].ended and now_ns - changed < QUIET_NS:
                    working = True
                for run in runs:
                    if depth < MAX_DEPTH:
                        working = attach(run, depth + 1) or working
                call["subagents"] += runs
        return working

    return attach(turn, 1)
