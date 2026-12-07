"""Write fake Antigravity chats, with the row shapes of a real agy 1.5.25 transcript."""

import json
from datetime import UTC, datetime
from pathlib import Path

from traceroot_antigravity.transcript import prompt_hash

SECOND = 10**9
BASE_S = 1_796_590_900  # 2026-12-06T21:01:40Z


def at_ns(second: float) -> int:
    """Unix nanoseconds of a second counted from BASE_S."""
    return int((BASE_S + second) * SECOND)


def iso(second: float) -> str:
    when = datetime.fromtimestamp(BASE_S + int(second), tz=UTC)
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


class Chat:
    """One conversation. Each method appends one row (or a given step) at a second.

    Nothing is on disk until write(), so a test can write a half-done chat, go on, and
    write again.
    """

    def __init__(self, brain: Path, cid: str):
        self.brain, self.cid = brain, cid
        self.folder = brain / cid
        self.path = self.folder / ".system_generated" / "logs" / "transcript_full.jsonl"
        self.rows: list[dict] = []

    def row(self, second: float, source: str, kind: str, step: int | None = None, **fields):
        step = len(self.rows) if step is None else step
        base = {"step_index": step, "source": source, "type": kind, "status": "DONE"}
        self.rows.append({**base, "created_at": iso(second), **fields})
        return self

    def prompt(self, second: float, text: str, **fields):
        content = (
            f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n"
            f"The current local time is: {iso(second)}.\n</ADDITIONAL_METADATA>"
        )
        return self.row(second, "USER_EXPLICIT", "USER_INPUT", content=content, **fields)

    def model(self, second: float, text: str = "", calls=(), counts=(100, 0, 10), **fields):
        """counts is (input, cache read, output), or None for a row without counts."""
        if counts:
            names = ("input_tokens", "cache_read_tokens", "output_tokens")
            fields = {**dict(zip(names, counts)), **fields}
        if text:
            fields["content"] = text
        if calls:
            fields["tool_calls"] = [{"name": n, "args": a} for n, a in calls]
        fields.setdefault("model", "gemini-4")
        return self.row(second, "MODEL", "PLANNER_RESPONSE", **fields)

    def result(self, start: float, end: float, output: str, **fields):
        content = f"Created At: {iso(start)}\nCompleted At: {iso(end)}\n{output}"
        return self.row(start, "MODEL", "GENERIC", content=content, **fields)

    def command(self, start: float, end: float, output: str = "ok", code: int = 0):
        text = f"Command exited with code {code}.\n\nCommand output:\n{output}"
        return self.result(start, end, text)

    def started(self, start: float, end: float, child: str):
        """The result of invoke_subagent."""
        info = json.dumps({"conversationId": child, "logAbsoluteUri": "file:///nope"}, indent=2)
        return self.result(start, end, f"Created the following subagent:\n{info}\nWait for it.")

    def message(self, second: float, sender: str, text: str):
        """A message from another agent: a parent's task, or a subagent's report."""
        content = (
            "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n"
            f"<SYSTEM_MESSAGE>\n[Message] timestamp={iso(second)} sender={sender} "
            f"priority=MESSAGE_PRIORITY_HIGH content={text}\n</SYSTEM_MESSAGE>"
        )
        return self.row(second, "SYSTEM", "SYSTEM_MESSAGE", content=content)

    def error(self, second: float, text: str):
        """A model request that failed. Antigravity usually retries it."""
        return self.row(second, "SYSTEM", "ERROR_MESSAGE", error=text)

    def write(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows)
        self.path.write_text(text, encoding="utf-8")
        return self.path

    # What the hooks get on stdin.

    def payload(self, event: str, root: str = "", **fields) -> dict:
        base = {
            "hookEventName": event,
            "conversationId": self.cid,
            "rootConversationId": root or self.cid,
            "transcriptPath": str(self.path),
            "artifactDirectoryPath": str(self.folder),
            "cwd": "",
            "workspacePaths": [],
            "modelName": "gemini-4",
            "lastUserInput": "",
            "error": "",
        }
        return {**base, **fields}

    def tool_hook(self, step: int, root: str = "", **fields) -> dict:
        call = {"id": f"call_{step}", "name": "run_command", "args": {}}
        tool = {"stepIdx": step, "toolCall": call, "result": "x"}
        return self.payload("PostToolUse", root, **{**tool, **fields})

    def stop_hook(self, prompt: str = "", reason: str = "NO_TOOL_CALL", root: str = "", **fields):
        stop = {"terminationReason": reason, "lastUserInput": prompt, "fullyIdle": True}
        return self.payload("Stop", root, **{**stop, **fields})


def stop_event(cid: str, second: float, reason="NO_TOOL_CALL", error="", prompt="") -> dict:
    """A Stop the way emit._record saves it."""
    return {
        "event": "Stop",
        "cid": cid,
        "ts_ns": at_ns(second),
        "reason": reason,
        "error": error,
        "prompt_hash": prompt_hash(prompt),
    }


def tool_event(cid: str, second: float, step: int, call_id: str, error="") -> dict:
    """A PostToolUse the way emit._record saves it."""
    return {
        "event": "PostToolUse",
        "cid": cid,
        "ts_ns": at_ns(second),
        "step": step,
        "call_id": call_id,
        "error": error,
    }
