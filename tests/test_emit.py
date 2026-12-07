"""Hook dispatch end to end: hooks in, spans out of the fake exporter, turns on disk.

The wall clock is a fake: `emit.time` and `state.time` are swapped for `Clock`, so the
24 hour window and the quiet minute are set by a test, never waited for.
"""

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from chat import SECOND, Chat, at_ns
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import StatusCode

from traceroot_antigravity import config, debug, emit, state

ROOT = Path(__file__).resolve().parents[1]
KEY0 = "0-1796590900"  # key of a turn whose prompt is the chat's first row, at second 0
HOUR = 3600


class Clock:
    """Stands in for the `time` module: the test sets the time, sleep only moves it."""

    def __init__(self):
        self.now_ns, self.mono = at_ns(0), 1000.0

    def at(self, second: float) -> None:
        self.now_ns = at_ns(second)

    def time_ns(self) -> int:
        return self.now_ns

    def time(self) -> float:
        return self.now_ns / SECOND

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.mono += seconds
        self.now_ns += int(seconds * SECOND)


class Lab:
    """Makes chats and plays their hooks."""

    def __init__(self, root: Path, clock: Clock, monkeypatch):
        self.root, self.clock, self.mp = root, clock, monkeypatch

    def chat(self, cid="c1", t0=0, answer="done", prompt="fix it", chat=None) -> Chat:
        """A turn at t0: a prompt, one command (result at step 2), and the final answer."""
        chat = chat or Chat(self.root / "brain", cid)
        chat.prompt(t0, prompt)
        chat.model(t0 + 1, calls=[("run_command", {"CommandLine": "ls"})])
        chat.command(t0 + 2, t0 + 3, "ok")
        if answer:
            chat.model(t0 + 4, answer)
        return chat

    def publish(self, chat: Chat) -> None:
        """Write the chat as it is now, with a file time that matches the fake clock."""
        chat.write()
        os.utime(chat.path, ns=(self.clock.now_ns, self.clock.now_ns))

    def hook(self, second: float, payload: dict) -> None:
        self.clock.at(second)
        emit.dispatch(payload)

    def stop(self, chat: Chat, second: float, reason="NO_TOOL_CALL", **fields) -> None:
        self.hook(second, chat.stop_hook(reason=reason, **fields))

    def flow(self, chat: Chat, t0=0, reason="NO_TOOL_CALL", tool_step=2, **fields) -> None:
        """SessionStart, one PostToolUse, then Stop five seconds in."""
        self.hook(t0 + 0.5, chat.payload("SessionStart"))
        self.hook(t0 + 3, chat.tool_hook(tool_step))
        self.clock.at(t0 + 5)
        self.publish(chat)
        self.stop(chat, t0 + 5, reason, **fields)

    def worker(self, passes=1) -> None:
        """One recovery run of exactly this many passes, with no waiting between them."""
        self.mp.setattr(emit, "_WORKER_BUDGET_S", 21 + passes - 0.5)
        self.mp.setattr(emit, "_wait", lambda delay, deadline: self._tick())
        emit.run_recovery()

    def _tick(self) -> bool:
        self.clock.mono += 1
        return False


@pytest.fixture(autouse=True)
def lab(exporter, monkeypatch, isolated):
    clock = Clock()
    monkeypatch.setattr(emit, "time", clock)
    monkeypatch.setattr(state, "time", clock)
    monkeypatch.setattr(debug, "failed", False)  # a failed send flags it for the whole process
    return Lab(isolated, clock, monkeypatch)


@pytest.fixture
def refuse(exporter, monkeypatch):
    """Rules (spans, request number) -> True make the fake server turn that request down."""
    real, rules = exporter.export, []

    def export(spans):
        n = len(exporter.attempts) + 1
        if any(rule(spans, n) for rule in rules):
            exporter.attempts.append(list(spans))
            return SpanExportResult.FAILURE
        return real(spans)

    monkeypatch.setattr(exporter, "export", export)
    return rules


@pytest.fixture
def bad_chats(refuse):
    """Chat ids whose turns the fake server turns down."""
    bad: set = set()
    refuse.append(lambda spans, n: session(spans) in bad)
    return bad


def session(spans) -> str:
    return spans[0].attributes["session.id"]


def roots(spans) -> list:
    return [s for s in spans if s.name == "Antigravity Turn"]


def top(spans):
    return roots(spans)[0]


def paths(spans) -> list:
    return sorted(tuple(s.attributes["traceroot.span.path"]) for s in spans)


def pending() -> list:
    return [(r["conversation_id"], r["key"]) for r in state.list_pending()]


def sent_chats(exporter) -> list:
    return [session(batch) for batch in exporter.attempts]


def span_ids(spans) -> list:
    return [s.context.span_id for s in spans]


def assert_untouched(exporter) -> None:
    assert (exporter.attempts, list(state.STATE_ROOT.glob("**/*"))) == ([], [])


def sent_prompts(exporter) -> list:
    """The prompt of every turn the exporter was given, in order."""
    return [s.attributes["input.value"] for batch in exporter.attempts for s in roots(batch)]


def shape(spans) -> list:
    """Names and attributes of spans, whatever order they came in."""
    pairs = [(s.name, sorted(s.attributes.items())) for s in spans]
    return sorted(pairs, key=repr)


@pytest.fixture
def workspace(lab):
    """A project folder. project_file() writes its .agents/traceroot.json."""
    folder = lab.root / "ws"
    (folder / ".agents").mkdir(parents=True)
    return folder


def project_file(folder: Path, **setting) -> str:
    (folder / ".agents" / "traceroot.json").write_text(json.dumps(setting))
    return str(folder)


def play(lab, chat: Chat, t0: float, prompt: str, cwd: str = "") -> None:
    """Add one turn to the chat at t0 and play its hooks, ending in a Stop."""
    tool_step = len(chat.rows) + 2
    lab.chat(t0=t0, prompt=prompt, chat=chat)
    lab.hook(t0 + 0.5, chat.payload("SessionStart", cwd=cwd))
    lab.hook(t0 + 3, chat.tool_hook(tool_step, cwd=cwd))
    lab.clock.at(t0 + 5)
    lab.publish(chat)
    lab.stop(chat, t0 + 5, cwd=cwd)


# --- the main path


def test_full_turn_sends_one_trace(lab, exporter):
    lab.flow(lab.chat())

    assert paths(exporter.accepted) == [
        ("Antigravity Turn",),
        ("Antigravity Turn", "gemini-4"),
        ("Antigravity Turn", "gemini-4"),
        ("Antigravity Turn", "gemini-4", "run_command"),
    ]
    assert pending() == []


def test_recording_hooks_load_no_opentelemetry(tmp_path):
    """They run under plain python3, where opentelemetry is not installed."""
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1])\n"
        "from traceroot_antigravity import emit\n"
        "emit._spawn_hook = lambda *a, **k: None\n"
        "base = {'conversationId': 'c1', 'transcriptPath': ''}\n"
        "for name in ('SessionStart', 'PostToolUse'):\n"
        "    emit.dispatch({**base, 'hookEventName': name})\n"
        "print(json.dumps([m for m in sys.modules if m.startswith('opentelemetry')]))\n"
    )
    env = {**os.environ, "HOME": str(tmp_path), "TRACEROOT_API_KEY": "k"}
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code, str(ROOT)],
        capture_output=True,
        env=env,
        timeout=30,
    )

    saved = (tmp_path / ".gemini" / "state" / "traceroot" / "c1" / "events.jsonl").read_text()
    assert (proc.returncode, proc.stdout.strip()) == (0, b"[]")
    assert [json.loads(line)["event"] for line in saved.splitlines()] == [
        "SessionStart",
        "PostToolUse",
    ]


def test_recording_hooks_send_nothing(lab, exporter):
    chat = lab.chat()

    lab.hook(0.5, chat.payload("SessionStart"))
    lab.hook(3, chat.tool_hook(2))

    assert exporter.attempts == []


def test_child_hooks_save_under_main_chat(lab, exporter):
    kid = Chat(lab.root / "brain", "kid")

    lab.hook(1, kid.tool_hook(4, root="main"))
    lab.stop(kid, 2, root="main")

    assert [(e["event"], e["cid"]) for e in state.read_events("main")] == [
        ("PostToolUse", "kid"),
        ("Stop", "kid"),
    ]
    assert not (state.STATE_ROOT / "kid").exists()
    assert exporter.attempts == []


# --- pending turns


@pytest.mark.parametrize("who", ["main", "subagent"])
def test_stop_note_holds_no_prompt(lab, who):
    """The transcript has the prompt already. A note only says which chat, step, time and error."""
    chat = lab.chat("c1" if who == "main" else "kid", prompt="purple elephant")
    lab.publish(chat)

    lab.stop(chat, 5, prompt="purple elephant", root="c1")

    notes = (state.STATE_ROOT / "c1" / "events.jsonl").read_text()
    assert ('"event": "Stop"' in notes, "elephant" in notes) == (True, False)


def test_half_emoji_prompt_is_sent(lab, exporter):
    """Antigravity can cut the prompt in the middle of an emoji. The Stop must survive that."""
    lab.flow(lab.chat(), prompt="fix it \ud83d")

    assert top(exporter.accepted).attributes["antigravity.turn.stop_reason"] == "NO_TOOL_CALL"


def test_turn_is_pending_before_send(lab, exporter, monkeypatch):
    """A kill in the middle of the send must find the turn on disk."""
    seen, real = [], exporter.export

    def spy(spans):
        seen.append(pending())
        return real(spans)

    monkeypatch.setattr(exporter, "export", spy)

    lab.flow(lab.chat())

    assert seen == [[("c1", KEY0)]]


def test_failed_send_stays_pending(lab, exporter):
    exporter.raises = RuntimeError("connection reset")

    lab.flow(lab.chat())

    assert (pending(), exporter.accepted) == ([("c1", KEY0)], [])


def test_next_stop_resends_same_span_ids(lab, exporter):
    chat = lab.chat()
    exporter.answer = SpanExportResult.FAILURE
    lab.flow(chat)
    exporter.answer = SpanExportResult.SUCCESS

    lab.stop(chat, 30)

    assert (span_ids(exporter.accepted), pending()) == (span_ids(exporter.attempts[0]), [])


@pytest.mark.parametrize(
    ("name", "value"),
    [("TRACEROOT_API_KEY", "other-key"), ("TRACEROOT_HOST_URL", "https://other.example")],
    ids=["other-key", "other-host"],
)
def test_pending_waits_for_its_destination(lab, exporter, monkeypatch, name, value):
    exporter.answer = SpanExportResult.FAILURE
    lab.flow(lab.chat("c1"))
    exporter.answer = SpanExportResult.SUCCESS
    monkeypatch.setenv(name, value)

    lab.flow(lab.chat("c2", t0=100), t0=100)

    assert (sent_chats(exporter), pending()) == (["c1", "c2"], [("c1", KEY0)])


def test_own_turn_first_then_three_older(lab, exporter, bad_chats):
    bad_chats.update({"c1", "c2", "c3", "c4", "c5"})
    for n in range(1, 6):
        lab.flow(lab.chat(f"c{n}", t0=n * 100), t0=n * 100)
    bad_chats.clear()
    exporter.attempts.clear()

    lab.flow(lab.chat("c6", t0=600), t0=600)

    assert sent_chats(exporter) == ["c6", "c1", "c2", "c3"]
    assert [cid for cid, _ in pending()] == ["c4", "c5"]


def test_failed_send_ends_the_stop(lab, exporter, bad_chats):
    bad_chats.update({"c1", "c2", "c3"})

    for n in (1, 2, 3):
        lab.flow(lab.chat(f"c{n}", t0=n * 100), t0=n * 100)

    assert sent_chats(exporter) == ["c1", "c2", "c3"]


def test_failing_turn_goes_to_back(lab, exporter, bad_chats):
    bad_chats.update({"c1", "c2"})
    lab.flow(lab.chat("c1", t0=100), t0=100)
    lab.flow(lab.chat("c2", t0=200), t0=200)
    bad_chats.discard("c2")
    exporter.attempts.clear()

    lab.flow(lab.chat("c3", t0=300), t0=300)  # c3 goes out, then c1 fails again
    assert [cid for cid, _ in pending()] == ["c2", "c1"]
    lab.flow(lab.chat("c4", t0=400), t0=400)  # c2 is not stuck behind c1 now

    assert sent_chats(exporter) == ["c3", "c1", "c4", "c2", "c1"]


def test_error_text_survives_resend(lab, exporter, bad_chats):
    bad_chats.add("c1")
    lab.flow(lab.chat("c1", t0=100), t0=100, reason="ERROR", error="quota exceeded")
    shutil.rmtree(lab.root / "brain")
    bad_chats.clear()

    lab.flow(lab.chat("c2", t0=200), t0=200)

    red = top([s for s in exporter.accepted if session([s]) == "c1"]).status
    assert (red.status_code, red.description) == (StatusCode.ERROR, "quota exceeded")


# --- when nothing should be saved or sent


def test_no_key_saves_nothing(lab, exporter, monkeypatch):
    monkeypatch.delenv("TRACEROOT_API_KEY")

    lab.flow(lab.chat())

    assert_untouched(exporter)


def test_disabled_saves_nothing(lab, exporter, monkeypatch):
    monkeypatch.setenv("TRACEROOT_ENABLED", "false")

    lab.flow(lab.chat())

    assert_untouched(exporter)


@pytest.mark.parametrize(
    ("setting", "check"),
    [
        ({"enabled": False}, lambda exp: exp.attempts == []),
        (
            {"environment": "staging"},
            lambda exp: (
                {s.attributes["traceroot.environment"] for s in exp.accepted} == {"staging"}
            ),
        ),
    ],
    ids=["off", "environment"],
)
def test_project_file_steers_dispatch(lab, exporter, setting, check):
    workspace = lab.root / "ws"
    (workspace / ".agents").mkdir(parents=True)
    (workspace / ".agents" / "traceroot.json").write_text(json.dumps(setting))
    chat = lab.chat()
    lab.hook(0.5, chat.payload("SessionStart", cwd=str(workspace)))
    lab.publish(chat)

    lab.stop(chat, 5, cwd=str(workspace))

    assert check(exporter)


# --- tracing turned off and on in one chat


@pytest.fixture(params=["env", "project-file", "no-key"])
def tracing(request, workspace, monkeypatch):
    """tracing(False) turns tracing off for chats in `workspace`, tracing(True) on again."""

    def switch(on: bool) -> None:
        if request.param == "env":
            monkeypatch.setenv("TRACEROOT_ENABLED", "true" if on else "false")
        elif request.param == "project-file":
            project_file(workspace, enabled=on)
        elif on:
            monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
        else:
            monkeypatch.delenv("TRACEROOT_API_KEY")

    return switch


def test_off_turn_is_never_sent(lab, exporter, workspace, tracing):
    """Hooks fire during the private turn. When tracing is on again, it must stay private."""
    cwd, chat = str(workspace), Chat(lab.root / "brain", "c1")
    play(lab, chat, 0, "first", cwd)
    tracing(False)
    play(lab, chat, 100, "private", cwd)
    tracing(True)

    play(lab, chat, 200, "third", cwd)

    assert sent_prompts(exporter) == ["first", "third"]


def test_turn_open_at_off_hook_not_sent(lab, exporter, workspace, tracing):
    """Tracing comes on again before the turn ends, but part of it was never recorded."""
    cwd, chat = str(workspace), Chat(lab.root / "brain", "c1")
    play(lab, chat, 0, "first", cwd)
    tool_step = len(chat.rows) + 2
    lab.chat(t0=100, prompt="half private", chat=chat)
    tracing(False)
    lab.hook(103, chat.tool_hook(tool_step, cwd=cwd))
    tracing(True)
    lab.clock.at(105)
    lab.publish(chat)

    lab.stop(chat, 105, cwd=cwd)

    assert sent_prompts(exporter) == ["first"]


def test_silent_off_turn_not_sent(lab, exporter, workspace, tracing):
    """No hook of its own: only the new session's first hook shows the turn is old."""
    cwd, chat = str(workspace), Chat(lab.root / "brain", "c1")
    play(lab, chat, 0, "first", cwd)
    tracing(False)
    lab.hook(20, chat.payload("SessionStart", cwd=cwd))
    lab.chat(t0=100, prompt="silent", chat=chat)
    lab.publish(chat)
    tracing(True)
    lab.hook(300, chat.payload("SessionStart", cwd=cwd))
    tool_step = len(chat.rows) + 2
    lab.chat(t0=310, prompt="third", chat=chat)
    lab.hook(313, chat.tool_hook(tool_step, cwd=cwd))
    lab.clock.at(315)
    lab.publish(chat)

    lab.stop(chat, 315, cwd=cwd)

    assert sent_prompts(exporter) == ["first", "third"]


def test_subagent_hook_in_off_project(lab, exporter, workspace):
    """A subagent can work in a folder with tracing off. The main chat is not off."""
    off = project_file(workspace, enabled=False)
    chat, kid = lab.chat(), Chat(lab.root / "brain", "kid")
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.hook(2, kid.tool_hook(4, root="c1", cwd=off))
    lab.hook(3, chat.tool_hook(2))
    lab.clock.at(5)
    lab.publish(chat)

    lab.stop(chat, 5)

    assert sent_prompts(exporter) == ["fix it"]


def test_off_keeps_pending_turns(lab, exporter, workspace, tracing):
    cwd, chat = str(workspace), Chat(lab.root / "brain", "c1")
    exporter.answer = SpanExportResult.FAILURE
    play(lab, chat, 0, "first", cwd)
    exporter.answer = SpanExportResult.SUCCESS
    tracing(False)
    play(lab, chat, 100, "private", cwd)
    waiting = pending()
    tracing(True)

    play(lab, chat, 200, "third", cwd)

    sent = [s.attributes["input.value"] for s in roots(exporter.accepted)]
    assert (waiting, sent, pending()) == ([("c1", KEY0)], ["third", "first"], [])


def test_old_turns_are_not_sent(lab, exporter):
    chat = lab.chat(prompt="old question")
    lab.chat(t0=10, prompt="new question", chat=chat)

    lab.flow(chat, t0=10, tool_step=6)

    assert [s.attributes["input.value"] for s in roots(exporter.accepted)] == ["new question"]


@pytest.mark.parametrize(("age_hours", "sent"), [(20, 1), (24, 0)], ids=["inside-24h", "past-24h"])
def test_turn_older_than_a_day(lab, exporter, age_hours, sent):
    """The hook at second 100 keeps events alive, so only the turn's own age can stop it."""
    chat = lab.chat()
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.hook(100, chat.tool_hook(2))
    lab.publish(chat)
    lab.clock.at(100 + age_hours * HOUR - 1)

    lab.worker()

    assert len(exporter.attempts) == sent


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"hookEventName": 5},
        {"hookEventName": "Stop"},
        {"hookEventName": "Stop", "conversationId": 5, "rootConversationId": ["x"]},
        {"hookEventName": "PostToolUse", "conversationId": "c1", "toolCall": "no", "stepIdx": "x"},
        {"hookEventName": "Stop", "conversationId": "c1", "transcriptPath": 5, "cwd": 7},
        {"hookEventName": "Stop", "conversationId": "c1", "workspacePaths": "x", "error": 1},
        {"hookEventName": "SessionStart", "conversationId": "c1", "terminationReason": None},
    ],
    ids=["empty", "event-int", "no-chat", "chat-types", "tool-types", "path-int", "paths", "none"],
)
def test_broken_payload_sends_nothing(lab, exporter, payload):
    lab.hook(1, payload)

    assert exporter.attempts == []


# --- how a turn ends


@pytest.mark.parametrize(
    ("reason", "fields", "want"),
    [
        ("ERROR", {}, (StatusCode.ERROR, "Antigravity Turn ended with ERROR")),
        ("MAX_STEPS", {}, (StatusCode.ERROR, "Antigravity Turn ended with MAX_STEPS")),
        ("NO_TOOL_CALL", {"error": "boom"}, (StatusCode.ERROR, "boom")),
        ("USER_CANCELED", {}, (StatusCode.UNSET, None)),
        ("USER_CANCELED", {"error": "canceled"}, (StatusCode.UNSET, None)),
        ("NO_TOOL_CALL", {}, (StatusCode.UNSET, None)),
    ],
    ids=["error", "max-limit", "stop-error", "cancelled", "cancel-error", "normal"],
)
def test_stop_reason_colors_top_span(lab, exporter, reason, fields, want):
    lab.flow(lab.chat(), reason=reason, **fields)

    status = top(exporter.accepted).status
    assert (status.status_code, status.description) == want


def test_late_answer_is_sent_again(lab, exporter):
    chat = lab.chat(answer="")
    lab.flow(chat)
    chat.model(4, "all done")  # written late, but it started before the Stop
    lab.clock.at(40)
    lab.publish(chat)

    lab.worker()

    first, last = top(exporter.attempts[0]), top(exporter.attempts[-1])
    assert (len(exporter.attempts), "output.value" in first.attributes) == (2, False)
    assert (last.attributes["output.value"], last.context.span_id) == (
        "all done",
        first.context.span_id,
    )


@pytest.mark.parametrize(("answer", "starts"), [("", 1), ("done", 0)], ids=["late", "on-disk"])
def test_late_answer_starts_worker(lab, exporter, monkeypatch, answer, starts):
    calls = []
    monkeypatch.setattr(emit, "_start_worker", calls.append)
    chat = lab.chat(answer=answer)
    lab.publish(chat)

    lab.stop(chat, 5)

    assert len(calls) == starts


# --- the worker


def live_turn(lab, answer="", cid="c1", cwd=""):
    """A turn whose command is done but that has no answer and no Stop."""
    chat = lab.chat(cid, answer=answer)
    lab.hook(0.5, chat.payload("SessionStart", cwd=cwd))
    lab.hook(3, chat.tool_hook(2, cwd=cwd))
    lab.clock.at(10)
    lab.publish(chat)
    return chat


def test_worker_sends_live_steps_without_top_span(lab, exporter):
    live_turn(lab)

    lab.worker()

    assert paths(exporter.accepted) == [
        ("Antigravity Turn", "gemini-4"),
        ("Antigravity Turn", "gemini-4", "run_command"),
    ]


def test_full_send_reuses_live_span_ids(lab, exporter):
    chat = live_turn(lab)
    lab.worker()
    live = span_ids(exporter.accepted)
    chat.model(11, "done")
    lab.clock.at(12)
    lab.publish(chat)

    lab.stop(chat, 13)

    full = span_ids(exporter.attempts[-1])
    assert (set(live) < set(full), len(full)) == (True, 4)


def test_worker_skips_unchanged_steps(lab, exporter):
    live_turn(lab)

    lab.worker(passes=2)

    assert [len(batch) for batch in exporter.attempts] == [2]


def test_next_worker_sends_only_new_steps(lab, exporter):
    """A worker lives two minutes. The one after it must not send the whole turn again."""
    chat = live_turn(lab)
    lab.worker()
    chat.model(11, calls=[("view_file", {})]).result(12, 13, "text")
    lab.clock.at(14)
    lab.publish(chat)

    lab.worker()

    assert [[s.name for s in batch] for batch in exporter.attempts] == [
        ["run_command", "gemini-4"],
        ["view_file", "gemini-4"],
    ]


def test_next_worker_resends_changed_step(lab, exporter):
    chat = live_turn(lab)
    lab.worker()
    chat.rows[2]["content"] += " and more"
    lab.clock.at(14)
    lab.publish(chat)

    lab.worker()

    assert [[s.name for s in batch] for batch in exporter.attempts[1:]] == [["run_command"]]


def test_refused_live_steps_are_sent_again(lab, exporter):
    live_turn(lab)
    exporter.answer = SpanExportResult.FAILURE
    lab.worker()
    exporter.answer = SpanExportResult.SUCCESS

    lab.worker()

    assert [len(batch) for batch in exporter.attempts] == [2, 2]


def test_new_key_gets_every_live_step(lab, exporter, monkeypatch):
    """Steps the old project has are still missing in the new one."""
    live_turn(lab)
    lab.worker()
    monkeypatch.setenv("TRACEROOT_API_KEY", "other-key")

    lab.worker()

    assert [len(batch) for batch in exporter.attempts] == [2, 2]


def test_worker_skips_steps_the_stop_sent(lab, exporter):
    """A subagent works on after the Stop. The Stop has sent the main agent's steps."""
    chat = Chat(lab.root / "brain", "c1").prompt(0, "fix it")
    chat.model(1, calls=[("invoke_subagent", {"TypeName": "helper"})])
    chat.started(2, 3, "kid").model(4, "main done")
    kid = Chat(lab.root / "brain", "kid").message(2.5, "c1", "do it")
    kid.model(3, calls=[("run_command", {})])
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.clock.at(5)
    lab.publish(chat)
    lab.publish(kid)
    lab.stop(chat, 5)
    stop_sent = len(exporter.attempts)

    lab.worker()

    resent = [s.name for batch in exporter.attempts[stop_sent:] for s in batch]
    assert (stop_sent, resent) == (1, [])


@pytest.mark.parametrize(("second", "count"), [(30, 0), (100, 1)], ids=["too-soon", "quiet-minute"])
def test_worker_recovers_turn_without_stop(lab, exporter, second, count):
    live_turn(lab, answer="done")
    lab.clock.at(second)

    lab.worker()

    assert len(roots(exporter.accepted)) == count


def test_worker_resends_turn_when_subagent_ends(lab, exporter):
    chat = Chat(lab.root / "brain", "c1").prompt(0, "fix it")
    chat.model(1, calls=[("invoke_subagent", {"TypeName": "helper"})])
    chat.started(2, 3, "kid").model(4, "main done")
    kid = Chat(lab.root / "brain", "kid").message(2.5, "c1", "do it").model(3, "child done")
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.clock.at(5)
    lab.publish(chat)
    lab.publish(kid)
    lab.stop(chat, 5)
    lab.hook(20, kid.stop_hook(root="c1"))

    lab.worker()

    def kid_reason(batch):
        spans = [s for s in batch if s.name == "Antigravity Subagent"]
        return spans[0].attributes.get("antigravity.subagent.stop_reason")

    assert [kid_reason(batch) for batch in exporter.attempts] == [None, "NO_TOOL_CALL"]
    assert top(exporter.attempts[-1]).name == "Antigravity Turn"


def test_stop_beats_live_send(lab, exporter, monkeypatch):
    """The worker saw the turn running. A Stop stores it before the live send."""
    chat = live_turn(lab)
    real, once = emit._check_chat, []

    def check(cfg, cid, now_ns):
        out = real(cfg, cid, now_ns)
        if not once:
            once.append(1)
            lab.stop(chat, 11, reason="USER_CANCELED")
        return out

    monkeypatch.setattr(emit, "_check_chat", check)

    lab.worker()

    assert [len(batch) for batch in exporter.attempts] == [3]


@pytest.mark.parametrize(("held", "sends"), [(True, 0), (False, 1)], ids=["held", "free"])
def test_one_worker_per_destination(lab, exporter, held, sends):
    live_turn(lab, answer="done")
    lab.clock.at(100)
    state.STATE_ROOT.mkdir(parents=True, exist_ok=True)

    if held:
        with emit._worker_lock(config.load_config()):
            lab.worker()
    else:
        lab.worker()

    assert len(exporter.attempts) == sends


@pytest.mark.parametrize(("held", "starts"), [(True, 0), (False, 1)], ids=["held", "free"])
def test_recording_hook_starts_one_worker(lab, monkeypatch, held, starts):
    spawned = []
    monkeypatch.setattr(emit, "_spawn_hook", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(emit, "_warm_uv", lambda: None)
    state.STATE_ROOT.mkdir(parents=True, exist_ok=True)
    chat = lab.chat()

    if held:
        with emit._worker_lock(config.load_config()):
            lab.hook(1, chat.payload("SessionStart"))
    else:
        lab.hook(1, chat.payload("SessionStart"))

    assert len(spawned) == starts


# --- big turns


def many_calls(lab, count: int, output: str) -> Chat:
    chat = Chat(lab.root / "brain", "c1")
    chat.prompt(0, "go")
    chat.model(1, calls=[("run_command", {"n": n}) for n in range(count)])
    for _ in range(count):
        chat.command(2, 3, output)
    return chat


def part_bytes(part) -> int:
    return encode_spans(part).ByteSize()


def test_turn_splits_by_size(lab, exporter, monkeypatch):
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", "4000")

    lab.flow(many_calls(lab, 6, "x" * 1500), reason="USER_CANCELED")

    parts = exporter.attempts
    assert (len(parts) > 1, sum(map(len, parts)), max(map(part_bytes, parts)) <= 4000) == (
        True,
        8,
        True,
    )


def test_turn_splits_by_span_count(lab, exporter):
    lab.flow(many_calls(lab, 1100, "ok"), reason="USER_CANCELED", tool_step=2)

    assert [len(part) for part in exporter.attempts] == [1024, 78]


def test_turn_pending_until_every_part_accepted(lab, exporter, refuse, monkeypatch):
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", "4000")
    refuse.append(lambda spans, n: n == 2)
    chat = many_calls(lab, 6, "x" * 1500)

    lab.flow(chat, reason="USER_CANCELED")

    assert (len(exporter.attempts), len(exporter.accepted) < 8, len(pending())) == (2, True, 1)


def test_retry_sends_only_missing_parts(lab, exporter, refuse, monkeypatch):
    """A turn too big for one try must still get its top span, which is in the last part."""
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", "4000")
    refuse.append(lambda spans, n: n == 3)
    lab.flow(many_calls(lab, 6, "x" * 1500), reason="USER_CANCELED")
    before = len(roots(exporter.accepted))

    lab.worker()

    ids = span_ids(exporter.accepted)
    assert (before, len(ids), len(set(ids)), pending()) == (0, 8, 8, [])
    assert len(roots(exporter.accepted)) == 1


def test_retry_resends_step_that_changed(lab, exporter, refuse, monkeypatch):
    """The turn is stored again with newer content between two tries."""
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", "4000")
    refuse.append(lambda spans, n: n == 3)
    chat = many_calls(lab, 6, "x" * 1500)
    lab.flow(chat, reason="USER_CANCELED")
    chat.rows[2]["content"] += " and more"
    lab.clock.at(14)
    lab.publish(chat)

    lab.worker()

    count = Counter(span_ids(exporter.accepted))
    assert (len(count), sorted(count.values())) == (8, [1] * 7 + [2])


def test_live_retry_sends_only_missing_parts(lab, exporter, refuse, monkeypatch):
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", "4000")
    refuse.append(lambda spans, n: n == 3)
    chat = many_calls(lab, 6, "x" * 1500)
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.clock.at(5)
    lab.publish(chat)
    lab.worker()

    lab.worker()

    ids = span_ids(exporter.accepted)
    assert (len(ids), len(set(ids)), roots(exporter.accepted)) == (7, 7, [])


def test_accepted_part_counts_as_activity(lab):
    """The last turn of the day has no next hook. A worker that got further starts another."""
    state.add_sent("c1", "t1", {"a": "1"})
    os.utime(state.STATE_ROOT / "c1" / "sent.json", ns=(at_ns(50), at_ns(50)))

    assert emit._newest_activity() == at_ns(50)


# --- turns that run for days


def long_turn(lab, hours: int) -> Chat:
    """A tool fails in the first seconds, known only from its hook. The turn goes on for hours."""
    chat = Chat(lab.root / "brain", "c1").prompt(0, "go")
    chat.model(1, calls=[("view_file", {})]).result(2, 3, "some output")
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.hook(3, chat.tool_hook(2, error="permission denied"))
    lab.publish(chat)
    lab.worker()
    end = hours * HOUR
    chat.model(end, calls=[("run_command", {})]).command(end + 1, end + 2)
    lab.hook(end + 2, chat.tool_hook(4))
    chat.model(end + 3, "done")
    lab.clock.at(end + 4)
    lab.publish(chat)
    lab.stop(chat, end + 5)
    return chat


def first_tool(exporter):
    """The failed tool the way the server has it: as it was sent last."""
    return [s for s in exporter.accepted if s.name == "view_file"][-1]


def test_error_survives_a_turn_of_days(lab, exporter):
    long_turn(lab, hours=30)

    assert len(roots(exporter.accepted)) == 1
    assert first_tool(exporter).status.status_code == StatusCode.ERROR


def test_next_turn_keeps_error_of_long_turn(lab, exporter):
    """The long turn is over, but the next check still reads it and could send it again."""
    chat = long_turn(lab, hours=30)

    play(lab, chat, 31 * HOUR, "next")

    assert len(roots(exporter.accepted)) == 2
    assert first_tool(exporter).status.status_code == StatusCode.ERROR


def test_notes_of_old_turns_are_dropped(lab, exporter):
    """A chat used every day must not keep its notes for ever."""
    chat = Chat(lab.root / "brain", "c1")
    for day in range(4):
        play(lab, chat, day * 25 * HOUR, f"day {day}")

    notes = state.read_events("c1")

    assert min(e["ts_ns"] for e in notes) >= at_ns(2 * 25 * HOUR)


# --- a chat opened again after a long time


def test_resumed_chat_skips_old_turn(lab, exporter):
    chat = lab.chat(prompt="old question")
    lab.publish(chat)
    lab.hook(500, chat.payload("SessionStart"))
    lab.chat(t0=510, prompt="new question", chat=chat)
    lab.hook(513, chat.tool_hook(6))
    lab.clock.at(515)
    lab.publish(chat)

    lab.stop(chat, 515)

    assert sent_prompts(exporter) == ["new question"]


def test_same_second_prompt_after_worker_check(lab, exporter):
    """created_at has whole seconds: the new prompt shows the second the SessionStart came."""
    chat = lab.chat(prompt="old question")
    lab.publish(chat)
    lab.hook(510.4, chat.payload("SessionStart"))
    lab.worker()  # the prompt row is not on disk yet
    lab.chat(t0=510, prompt="new question", chat=chat)
    lab.hook(513, chat.tool_hook(6))
    lab.clock.at(515)
    lab.publish(chat)

    lab.stop(chat, 515)

    assert sent_prompts(exporter) == ["new question"]


def test_late_session_start_keeps_new_turn(lab, exporter):
    """SessionStart is recorded three seconds after the prompt, before any model row."""
    chat = lab.chat(prompt="old question")
    chat.prompt(100, "new question")
    lab.publish(chat)
    lab.hook(103, chat.payload("SessionStart"))
    lab.worker()
    chat.model(105, "all done")
    lab.clock.at(106)
    lab.publish(chat)

    lab.stop(chat, 106)

    assert sent_prompts(exporter) == ["new question"]


def test_first_hook_mid_turn_keeps_turn(lab, exporter):
    """The first hook is a PostToolUse after a five minute command. Its rows are old."""
    chat = Chat(lab.root / "brain", "c1").prompt(0, "fix it")
    chat.model(1, calls=[("run_command", {"CommandLine": "sleep 300"})])
    chat.command(2, 300, "done")
    lab.hook(300, chat.tool_hook(2))
    lab.publish(chat)
    lab.worker()
    chat.model(301, "all done")
    lab.clock.at(302)
    lab.publish(chat)

    lab.stop(chat, 302)

    assert sent_prompts(exporter) == ["fix it"]


# --- tracing on in one project only


@pytest.fixture
def user_off_project_on(lab, workspace, monkeypatch):
    """The user file turns tracing off. The project file turns it on again for its chats."""
    user = lab.root / "user.json"
    user.write_text(json.dumps({"enabled": False}))
    monkeypatch.setattr(config, "CONFIG_FILE", user)
    return project_file(workspace, enabled=True)


def test_worker_sends_live_steps_of_on_project(lab, exporter, user_off_project_on):
    live_turn(lab, cwd=user_off_project_on)

    lab.worker()

    assert paths(exporter.accepted) == [
        ("Antigravity Turn", "gemini-4"),
        ("Antigravity Turn", "gemini-4", "run_command"),
    ]


def test_worker_resends_pending_of_on_project(lab, exporter, user_off_project_on):
    exporter.answer = SpanExportResult.FAILURE
    play(lab, Chat(lab.root / "brain", "c1"), 0, "fix it", user_off_project_on)
    exporter.answer = SpanExportResult.SUCCESS

    lab.worker()

    assert ([s.attributes["input.value"] for s in roots(exporter.accepted)], pending()) == (
        ["fix it"],
        [],
    )


def test_worker_keeps_pending_of_off_project(lab, exporter, workspace):
    cwd = project_file(workspace, enabled=True)
    exporter.answer = SpanExportResult.FAILURE
    play(lab, Chat(lab.root / "brain", "c1"), 0, "fix it", cwd)
    exporter.answer = SpanExportResult.SUCCESS
    project_file(workspace, enabled=False)

    lab.worker()

    assert (len(exporter.attempts), pending()) == (1, [("c1", KEY0)])


# --- the user's OTEL_* settings


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OTEL_SDK_DISABLED", "true"),
        ("OTEL_TRACES_SAMPLER", "always_off"),
        ("OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT", "5"),
        ("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "1"),
        ("OTEL_SPAN_LINK_COUNT_LIMIT", "abc"),
    ],
)
def test_otel_env_never_changes_turn(lab, exporter, monkeypatch, name, value):
    """They are for the user's own app. The turn that arrives is the same with or without."""
    long = {"prompt": "fix the long failing test", "answer": "all done, the test passes now"}
    lab.flow(lab.chat(**long))
    plain = shape(exporter.accepted)
    shutil.rmtree(state.STATE_ROOT)
    exporter.accepted.clear()
    exporter.attempts.clear()
    monkeypatch.setenv(name, value)

    lab.flow(lab.chat(**long))

    assert (len(plain), shape(exporter.accepted)) == (4, plain)


def test_empty_build_keeps_turn_pending(lab, exporter, monkeypatch):
    """No spans is a failure to build, not a send that worked."""
    monkeypatch.setattr(emit, "_build", lambda rec, live=False: [])

    lab.flow(lab.chat())

    assert (exporter.attempts, pending()) == ([], [("c1", KEY0)])


# --- the debug log of a project


def log_lines() -> list:
    log = state.STATE_ROOT / "debug.log"
    return [line.split(" ", 1)[1] for line in log.read_text().splitlines()] if log.exists() else []


def test_project_debug_logs_on_stop(lab, exporter, workspace):
    cwd = project_file(workspace, debug=True)

    play(lab, Chat(lab.root / "brain", "c1"), 0, "fix it", cwd)

    assert log_lines() == [f"sent turn {KEY0} with 4 spans, conversation=c1"]


def test_project_debug_logs_before_send(lab, exporter, workspace):
    """Nothing is sent here, so only the hook's own folder can turn the log on."""
    empty = Chat(lab.root / "brain", "c1")
    lab.publish(empty)

    lab.stop(empty, 5, "USER_CANCELED", cwd=project_file(workspace, debug=True))

    assert log_lines() == ["stop: nothing new in conversation=c1"]


def test_resend_logs_for_its_own_project(lab, exporter, workspace):
    """A Stop in a quiet project sends an older turn of a project that logs."""
    loud = project_file(workspace, debug=False)
    exporter.answer = SpanExportResult.FAILURE
    play(lab, Chat(lab.root / "brain", "c1"), 0, "fix it", loud)
    exporter.answer = SpanExportResult.SUCCESS
    project_file(workspace, debug=True)

    play(lab, Chat(lab.root / "brain", "c2"), 100, "other")

    assert log_lines() == [f"sent turn {KEY0} with 4 spans, conversation=c1"]


def test_project_debug_logs_in_worker(lab, exporter, workspace):
    live_turn(lab, cwd=project_file(workspace, debug=True))

    lab.worker()

    assert log_lines() == [f"sent 2 live steps of turn {KEY0}, conversation=c1"]


def test_other_project_logs_nothing_on_stop(lab, exporter, workspace):
    quiet = project_file(workspace, environment="staging")
    (lab.root / "ws2" / ".agents").mkdir(parents=True)
    loud = project_file(lab.root / "ws2", debug=True)

    play(lab, Chat(lab.root / "brain", "c1"), 0, "fix it", loud)
    play(lab, Chat(lab.root / "brain", "c2"), 100, "other", quiet)

    assert log_lines() == [f"sent turn {KEY0} with 4 spans, conversation=c1"]


def test_other_project_logs_nothing_in_worker(lab, exporter, workspace):
    quiet = project_file(workspace, environment="staging")
    (lab.root / "ws2" / ".agents").mkdir(parents=True)
    loud = project_file(lab.root / "ws2", debug=True)
    live_turn(lab, cid="c1", cwd=loud)
    live_turn(lab, cid="c2", cwd=quiet)

    lab.worker()

    assert log_lines() == [f"sent 2 live steps of turn {KEY0}, conversation=c1"]


# --- starting and keeping the worker


def run_spawned(command: str, args: tuple, tmp_path: Path, uv_exit: int) -> list:
    """Run the spawn command with a fake uv and a fake python3 that only write their args."""
    stubs, log = tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    for name, code in (("uv", uv_exit), ("python3", 0)):
        stub = stubs / name
        stub.write_text(f'#!/bin/sh\necho "{name} $@" >> "$LOG"\nexit {code}\n')
        stub.chmod(0o755)
    env = {"PATH": str(stubs), "LOG": str(log)}
    subprocess.run(["/bin/sh", "-c", command, "sh", *args], env=env, check=True, timeout=30)
    return log.read_text().splitlines()


@pytest.mark.parametrize(
    ("uv_exit", "calls"),
    [
        (0, ["uv run --quiet --script {hook} --recover"]),
        (1, ["uv run --quiet --script {hook} --recover", "python3 {hook} --recover"]),
    ],
    ids=["uv-works", "uv-fails"],
)
def test_worker_command_recovers_either_way(lab, monkeypatch, tmp_path, uv_exit, calls):
    spawned = []
    monkeypatch.setattr(emit, "_spawn_hook", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(emit, "_warm_uv", lambda: None)
    hook = ROOT / "hooks" / "traceroot_hook.py"
    lab.hook(1, lab.chat().payload("SessionStart"))
    command, *args = spawned[0]

    ran = run_spawned(command, tuple(args), tmp_path, uv_exit)

    assert ran == [call.format(hook=hook) for call in calls]


@pytest.mark.parametrize(
    ("answer", "starts"),
    [(SpanExportResult.FAILURE, 1), (SpanExportResult.SUCCESS, 0)],
    ids=["failed-send", "all-sent"],
)
def test_stop_starts_worker_if_unsent(lab, exporter, monkeypatch, answer, starts):
    calls = []
    monkeypatch.setattr(emit, "_start_worker", calls.append)
    chat = lab.chat()
    lab.hook(0.5, chat.payload("SessionStart"))
    calls.clear()
    lab.publish(chat)
    exporter.answer = answer

    lab.stop(chat, 5)

    assert len(calls) == starts


def test_server_down_waits_grow(lab, exporter, monkeypatch):
    """Every pass fails to send, so the wait doubles up to its limit."""
    exporter.answer = SpanExportResult.FAILURE
    live_turn(lab)
    waits = []

    def wait(delay, deadline):
        waits.append(delay)
        lab.clock.sleep(delay)
        return False

    monkeypatch.setattr(emit, "_wait", wait)
    monkeypatch.setattr(emit, "_WORKER_BUDGET_S", 21 + 40)

    emit.run_recovery()

    assert waits == [1, 2, 4, 8, 15, 15]


# --- the full transcript


PROMPT = "fix the flaky test " + "and keep the other tests green " * 20
ANSWER = "Final answer: the flaky test now waits for the server. " * 5


def cut_hooks(lab, chat: Chat, **stop) -> Path:
    """Hooks name transcript.jsonl: long texts cut, no final answer. The full one is next to it."""
    chat.write()
    cut = chat.path.with_name("transcript.jsonl")
    rows = [{**r, "content": r["content"][:12] + "…"} if "content" in r else r for r in chat.rows]
    cut.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:-1]))
    lab.hook(0.5, chat.payload("SessionStart", transcriptPath=str(cut)))
    lab.hook(3, chat.tool_hook(2, transcriptPath=str(cut)))
    lab.clock.at(5)
    lab.publish(chat)
    lab.stop(chat, 5, transcriptPath=str(cut), **stop)
    return cut


def test_stop_sends_full_text(lab, exporter):
    cut_hooks(lab, lab.chat(prompt=PROMPT, answer=ANSWER))

    root = top(exporter.accepted)

    assert (root.attributes["input.value"], root.attributes["output.value"]) == (PROMPT, ANSWER)


def test_answer_in_full_file_ends_wait(lab, exporter):
    """The final answer is only in the full file. Waiting for it in the cut one never ends."""
    before = lab.clock.mono

    cut_hooks(lab, lab.chat(prompt=PROMPT, answer=ANSWER))

    assert lab.clock.mono == before


# --- trace ids and newer copies


def test_each_turn_has_own_trace(lab, exporter):
    chat = lab.chat(prompt="first")
    lab.chat(t0=10, prompt="second", chat=chat)
    lab.hook(0.5, chat.payload("SessionStart"))
    lab.clock.at(20)
    lab.publish(chat)

    lab.stop(chat, 20)

    sizes = Counter(s.context.trace_id for s in exporter.accepted)
    assert sorted(sizes.values()) == [4, 4]


def test_newer_copy_saved_during_send_stays(lab, exporter, monkeypatch):
    real, saved = exporter.export, []

    def export_and_save(spans):
        if not saved:
            old = state.load_pending("c1", KEY0)
            with state.conversation_lock("c1"):
                state.save_pending(
                    "c1", KEY0, {**old, "hash": "newer", "stop_ns": old["stop_ns"] + 1}
                )
            saved.append(old["hash"])
        return real(spans)

    monkeypatch.setattr(exporter, "export", export_and_save)

    lab.flow(lab.chat())

    assert ([r["hash"] for r in state.list_pending()], len(exporter.accepted)) == (["newer"], 4)
