"""Parse an Antigravity transcript (transcript_full.jsonl) into turns.

Observed rows (Antigravity 2.38, agy 1.5.25). Every row has step_index and created_at:
  USER_INPUT / USER_EXPLICIT   "<USER_REQUEST>\\n..\\n</USER_REQUEST>\\n<ADDITIONAL_METADATA>.."
  PLANNER_RESPONSE / MODEL     content, thinking, model, token counts, tool_calls [{name, args}]
  GENERIC / MODEL              one tool result; content starts with Created At / Completed At lines
  SYSTEM_MESSAGE / SYSTEM      "[Message] timestamp=.. sender=<conversation id> .. content=.."
  ERROR_MESSAGE / SYSTEM       a failed model request, text in "error"; a retry often follows

Tool calls carry no id. The results of the model row at step N are the rows N+1, N+2
and so on, in call order. created_at is the second the step started.

The transcript does not say when a turn ended. The Stop events recorded by the hook do.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect, bisect_left
from dataclasses import dataclass, field
from datetime import datetime

from .text import event_ns

# A turn with a finished answer and no Stop counts as over after this much silence.
QUIET_NS = 60 * 10**9

_PROMPT_RE = re.compile(
    r"^<USER_REQUEST>\r?\n?(.*?)\r?\n?</USER_REQUEST>"
    r"(?=\s*(?:<ADDITIONAL_METADATA>|<USER_SETTINGS_CHANGE>|$))",
    re.DOTALL,
)
_MESSAGE_RE = re.compile(
    r"^\[Message\] timestamp=\S+ sender=([\w-]+) priority=\S+ content=(.*?)\n</SYSTEM_MESSAGE>",
    re.DOTALL | re.MULTILINE,
)
_TIMES_RE = re.compile(r"Created At: ([^\r\n]+)\r?\nCompleted At: ([^\r\n]+)(?:\r?\n|$)")
_EXIT_RE = re.compile(r"Command exited with code (-?\d{1,10})\.")
_CHILD_RE = re.compile(r'"conversationId":\s*"([\w-]+)"')
_FINISHED = {"DONE", "ERROR", "FAILED", "CANCELED", "CANCELLED"}
_SECOND_NS = 10**9
_PROMPT_MATCH_CHARS = 200


@dataclass
class Step:
    """One model response."""

    index: int
    start_ns: int
    end_ns: int = 0  # 0: not finished yet, as far as the transcript and Stop events tell
    text: str = ""
    thinking: str = ""
    model: str = ""
    usage: dict = field(default_factory=dict)
    # What the model got since the step before, besides tool results: [{"role", "text", "media"}]
    inputs: list = field(default_factory=list)
    # [{"name", "input", "step", "id", "output", "media", "start_ns", "end_ns", "done",
    #   "running", "failed", "exit_code", "children", "subagents"}]. subagents: a Turn per run.
    tool_calls: list = field(default_factory=list)


@dataclass
class Turn:
    key: str
    conversation_id: str
    start_ns: int
    first_index: int
    last_index: int  # newest row that belongs to this turn
    last_ns: int  # when that row started
    prompts: list = field(default_factory=list)  # [{"role", "text", "media"}]
    steps: list = field(default_factory=list)
    stop_ns: int = 0  # newest Stop of this turn, 0 if none came
    reason: str = ""  # that Stop's terminationReason
    stop_error: str = ""  # that Stop's error
    error: str = ""  # the last model request that failed, if no step came after it
    ended: bool = False


def turn_from_dict(data: dict) -> Turn:
    """Undo dataclasses.asdict for a turn read back from a pending file."""
    steps = [Step(**step) for step in data["steps"]]
    for step in steps:
        for call in step.tool_calls:
            call["subagents"] = [turn_from_dict(t) for t in call["subagents"]]
    return Turn(**{**data, "steps": steps})


def time_ns(value) -> int:
    """An ISO time with a zone as Unix nanoseconds, 0 if it is not one."""
    try:
        at = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return int(at.timestamp()) * 10**9 + at.microsecond * 1000 if at.tzinfo else 0
    except (AttributeError, ValueError, OverflowError, OSError):
        return 0


def _str(value) -> str:
    return value if isinstance(value, str) else ""


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _rows(records: list[dict]) -> list[dict]:
    """Usable rows in step order. A step written twice counts once, as it was last."""
    out = {}
    for r in records:
        index, at = r.get("step_index"), time_ns(r.get("created_at"))
        if type(index) is not int or index < 0 or at <= 0:
            continue
        if r.get("type") == "USER_INPUT":
            # Later steps never are older than a prompt. These are from before it was edited.
            out = {i: o for i, o in out.items() if i < index or time_ns(o["created_at"]) >= at}
        out[index] = r
    return [out[i] for i in sorted(out)]


def _media(row: dict) -> list[dict]:
    return [
        {"mime": m["mime_type"], "uri": m["uri"]}
        for m in _list(row.get("media"))
        if isinstance(m, dict) and _str(m.get("mime_type")) and _str(m.get("uri"))
    ]


def _usage(row: dict) -> dict:
    """The row's token counts. Antigravity counts cached input apart, traceroot inside the input."""
    names = ("input_tokens", "output_tokens", "cache_read_tokens")
    counts = {k: row[k] for k in names if type(row.get(k)) is int and row[k] > 0}
    if not counts.get("output_tokens") and not counts.get("input_tokens"):
        return {}
    counts["input_tokens"] = counts.get("input_tokens", 0) + counts.get("cache_read_tokens", 0)
    return counts


def _tool_call(call, step: int, row: dict | None, hook: dict, model_ns: int) -> dict:
    """One call joined with its result row (None while it runs) and its PostToolUse event."""
    call = call if isinstance(call, dict) else {}
    output = _str((row or {}).get("content"))
    start = end = 0
    while m := _TIMES_RE.match(output):  # some results carry the two lines twice
        start, end = start or time_ns(m[1]), time_ns(m[2])
        output = output[m.end() :]
    start = max(start or time_ns((row or {}).get("created_at")), model_ns)
    exit_code = int(m[1]) if (m := _EXIT_RE.match(output)) else None
    status = _str((row or {}).get("status"))
    error = _str(hook.get("error")) or _str((row or {}).get("error"))
    return {
        "name": _str(call.get("name")) or "tool",
        "input": call.get("args"),
        "step": step,
        "id": _str(hook.get("call_id")) or f"step-{step}",
        "output": output or error,
        "media": _media(row or {}),
        "start_ns": start,
        "end_ns": max(start, end),
        "done": row is not None and status in _FINISHED,
        "running": row is not None and status not in _FINISHED,
        "failed": bool(error or exit_code or status in ("ERROR", "FAILED")),
        "exit_code": exit_code,
        "children": _CHILD_RE.findall(output)
        if output.startswith("Created the following subagent")
        else [],
        "subagents": [],
    }


def prompt_hash(text: str) -> str:
    """Tells which prompt a Stop belongs to, without saving the prompt. "" for a blank one."""
    start = " ".join(text.split())[:_PROMPT_MATCH_CHARS]
    # surrogatepass: a text cut in the middle of an emoji must not fail the hook.
    return hashlib.sha256(start.encode("utf-8", "surrogatepass")).hexdigest()[:16] if start else ""


class _Parser:
    def __init__(self, records: list[dict], cid: str, events: list[dict], parent: str):
        self.cid, self.parent = cid, parent
        self.rows = _rows(records)
        self.by_index = {r["step_index"]: r for r in self.rows}
        mine = sorted((e for e in events if e.get("cid") == cid), key=event_ns)
        self.stops = [e for e in mine if e.get("event") == "Stop"]
        self.hooks = {e.get("step"): e for e in mine if e.get("event") == "PostToolUse"}
        self.turns: list[Turn] = []
        self.active: Turn | None = None  # the turn of the newest prompt
        self.current: Turn | None = None  # the turn the next model step belongs to
        self.starters: dict[str, Turn] = {}  # subagent id -> the turn that started it
        self.waiting: list[dict] = []  # inputs the next model step will get
        self.marks: list[tuple] = []  # (time, turn, prompt text or None) of every placed row
        self.work: list[tuple] = []  # (step index, time) of every row the agent itself made

    def parse(self) -> list[Turn]:
        for row in self.rows:
            index, at = row["step_index"], time_ns(row["created_at"])
            kind, source = row.get("type"), row.get("source")
            if kind == "USER_INPUT" and source == "USER_EXPLICIT":
                content = _str(row.get("content"))
                m = _PROMPT_RE.match(content)
                said = {"role": "user", "text": m[1] if m else content, "media": _media(row)}
                self._prompt(index, at, said, self._tool_running(at))
            elif kind == "SYSTEM_MESSAGE":
                self._message(index, at, row)
            elif kind == "PLANNER_RESPONSE":
                self._model(index, at, row)
            elif kind == "ERROR_MESSAGE" and self.current:
                self.current.error = _str(row.get("error")) or _str(row.get("content"))
                self._place(self.current, index, at)
        self._place_stops()
        self._end_steps()
        return self.turns

    def _place(self, turn: Turn, index: int, at: int, prompt: str | None = None) -> None:
        self.marks.append((at, turn, prompt))
        turn.last_index, turn.last_ns = max(turn.last_index, index), max(turn.last_ns, at)
        if prompt is None:
            self.work.append((index, at))

    def _in_loop(self, at: int) -> bool:
        """The active turn called tools, and no Stop came since."""
        last = self.active.steps[-1] if self.active and self.active.steps else None
        if last is None or not last.tool_calls:
            return False
        return not any(last.start_ns < event_ns(s) <= at + _SECOND_NS for s in self.stops)

    def _tool_running(self, at: int) -> bool:
        """A tool still ran when this prompt came, so it went to the running turn.

        Being in the loop is not enough: a cancelled turn may have left no Stop, and the
        next prompt after it is a turn of its own.
        """
        if not self._in_loop(at):
            return False
        calls = self.active.steps[-1].tool_calls
        return any(c["running"] or c["end_ns"] > at for c in calls)

    def _prompt(self, index: int, at: int, said: dict, joins: bool) -> None:
        if not joins:
            self.active = Turn(
                key=f"{index}-{at // _SECOND_NS}",
                conversation_id=self.cid,
                start_ns=at,
                first_index=index,
                last_index=index,
                last_ns=at,
            )
            self.turns.append(self.active)
        self.active.prompts.append(said)
        self.current = self.active
        self.waiting.append(said)
        self._place(self.active, index, at, said["text"])

    def _message(self, index: int, at: int, row: dict) -> None:
        """Messages from other agents, or a notice from Antigravity itself."""
        content = _str(row.get("content"))
        for sender, text in _MESSAGE_RE.findall(content) or [("", content)]:
            if sender and sender == self.parent:
                said = {"role": "user", "text": text, "media": []}
                self._prompt(index, at, said, self._in_loop(at))
                continue
            self.waiting.append({"role": "system", "text": text, "media": []})
            # A report wakes the turn that started the subagent, unless another turn is at work.
            idle = self.active and self.active.steps and not self.active.steps[-1].tool_calls
            if idle and sender in self.starters:
                self.current = self.starters[sender]
            if self.current:
                self.marks.append((at, self.current, None))

    def _model(self, index: int, at: int, row: dict) -> None:
        turn = self.current
        if turn is None:
            return  # nothing asked for it: the transcript starts in the middle
        step = Step(
            index=index,
            start_ns=at,
            text=_str(row.get("content")),
            thinking=_str(row.get("thinking")).strip(),
            model=_str(row.get("model")),
            usage=_usage(row),
            inputs=self.waiting,
        )
        self.waiting, turn.error = [], ""
        turn.steps.append(step)
        self._place(turn, index, at)
        for n, call in enumerate(_list(row.get("tool_calls")), index + 1):
            result = self.by_index.get(n)
            if result and (
                result.get("source") != "MODEL" or result.get("type") == "PLANNER_RESPONSE"
            ):
                result = None
            hook = self.hooks.get(n) or {}
            if event_ns(hook) < at:
                hook = {}  # an edited chat reuses step numbers
            done = _tool_call(call, n, result, hook, at)
            step.tool_calls.append(done)
            if result:
                self._place(turn, n, time_ns(result["created_at"]))
            for child in done["children"]:
                self.starters[child] = turn
        if not step.tool_calls:
            self.current = self.active

    def _place_stops(self) -> None:
        """Give each Stop to the turn that was at work: the owner of the last row before it."""
        marks = sorted(self.marks, key=lambda m: m[0])  # stable: rows of one second keep order
        n = 0
        for stop in self.stops:
            at, prompt = event_ns(stop), _str(stop.get("prompt_hash"))
            while n < len(marks) and marks[n][0] <= at:
                n += 1
            if n == 0:
                continue
            i = n - 1
            # created_at has no fractions, so a prompt sent right after this Stop can look older.
            while i > 0 and prompt and marks[i][2] is not None:
                if prompt_hash(marks[i][2]) == prompt:
                    break
                i -= 1
            turn = marks[i][1]
            turn.stop_ns, turn.reason = at, _str(stop.get("reason"))
            turn.stop_error = _str(stop.get("error"))

    def _end_steps(self) -> None:
        self.work.sort()
        stops = [event_ns(s) for s in self.stops]
        for turn in self.turns:
            for step in turn.steps:
                if step.tool_calls:
                    if all(c["done"] for c in step.tool_calls):
                        step.end_ns = max(c["end_ns"] for c in step.tool_calls)
                    continue
                # An answer ends at its Stop, or when the agent moves on, whichever came first.
                moved_on = [at for _, at in self.work[bisect(self.work, (step.index + 1,)) :][:1]]
                stopped = stops[bisect_left(stops, step.start_ns) :][:1]
                step.end_ns = min(moved_on + stopped, default=0)


def read_turns(records: list[dict], cid: str, events: list[dict], parent: str = "") -> list[Turn]:
    """Every turn in one conversation's transcript, oldest first.

    For a subagent, parent is the conversation that gives it work: each message from it
    starts a run, the way a prompt starts a turn.
    """
    return _Parser(records, cid, events, parent).parse()


def mark_ended(turns: list[Turn], now_ns: int, changed_ns: int) -> None:
    """Decide which turns are over. changed_ns is when the conversation last changed.

    A newer prompt alone proves nothing: it can wait in line while the turn before it works.
    """
    worked = max((t.steps[-1].index for t in turns if t.steps), default=-1)
    stopped = max((t.first_index for t in turns if t.stop_ns), default=-1)
    for t in turns:
        answered = bool(t.steps) and not t.steps[-1].tool_calls
        t.ended = (
            0 < t.last_ns <= t.stop_ns
            or max(worked, stopped) > t.last_index
            or (answered and now_ns - changed_ns >= QUIET_NS)
        )


def is_failed(turn: Turn) -> bool:
    """Retries that worked in the end never fail a turn, and neither does a cancel."""
    if turn.reason == "USER_CANCELED":
        return False
    if turn.stop_ns:
        bad_reason = turn.reason == "ERROR" or turn.reason.startswith("MAX_")
        return bad_reason or bool(turn.stop_error)
    return turn.ended and bool(turn.error)
