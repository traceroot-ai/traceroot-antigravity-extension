"""Hook dispatch.

Recording hooks (fast, plain python3, no traceroot import):
  SessionStart, PostToolUse, and Stop of a subagent
  -> append one small event to the main chat's events.jsonl
  -> make sure the background worker runs

Stop hook of the main chat:
  -> append its event, wait briefly for the transcript to hold the final answer
  -> read the transcript and store every turn that is over as pending
  -> send; a turn stays pending until the server accepts it

Background worker (detached, about two minutes, one per host and API key):
  -> sends the finished steps of turns that still run
  -> stores turns whose Stop never came, and turns a subagent changed after Stop
  -> sends pending turns again

A turn can be sent more than once. Its span ids never change, so the server keeps one copy.

Fail open: every handler returns quietly on missing config or bad input.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path

from . import debug as _debug
from . import state as _state
from . import transcript as _t
from .config import load_config
from .debug import debug_log, problem
from .subagents import attach_subagents, changed_ns, full_transcript
from .text import event_ns, read_records

_SETTLE_TIMEOUT_S = 2.0
_SETTLE_POLL_S = 0.1
_SEND_TIMEOUT_S = 5.0
# The worker holds up nobody, so a big turn on a slow line gets more time there.
_WORKER_SEND_TIMEOUT_S = 20.0
# Older unsent turns retried per stop, after this chat's. The stop hook has 30s.
_RETRY_PER_STOP = 3
# Time one stop may spend from entry; an older turn starts only if a full send
# still fits. Leaves room under the 30s limit for uv start-up and process exit.
_STOP_BUDGET_S = 20.0
_WORKER_BUDGET_S = 120.0
_WORKER_MAX_DELAY_S = 15.0
_WORKER_START_GRACE_S = 10.0
# A worker that ends this soon after something happened hands over to a fresh one.
_WORKER_HANDOVER_NS = _t.QUIET_NS + 15 * 10**9
# SessionStart can be recorded a little after the prompt it belongs to.
_SESSION_START_LAG_NS = 10 * 10**9
_ERROR_CHARS = 2000
_HOOK = Path(__file__).resolve().parents[1] / "hooks" / "traceroot_hook.py"


def _drop_otel_env() -> None:
    """The user's OTEL_* env vars are for their own app. They must not drop or cut a turn.

    Call it before the first opentelemetry import, which reads some of them.
    """
    for name in [n for n in os.environ if n.startswith("OTEL_")]:
        del os.environ[name]


def _exporter(cfg, timeout_s: float):
    # Imported here, like traceroot below: recording hooks run without them.
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return OTLPSpanExporter(
        endpoint=f"{cfg.host_url.rstrip('/')}/api/v1/public/traces",
        headers={"Authorization": f"Bearer {cfg.api_key}"},
        timeout=timeout_s,
        compression=Compression.Gzip,
    )


def _git(root: str, *args: str) -> str:
    """Output of a git command run in root, or "" if it fails."""
    import subprocess  # not for recording hooks, like traceroot

    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=2
        ).strip()
    except Exception:
        return ""


def _resolve_git(root: str) -> list:
    """[repo, commit] of the workspace, None where there is none."""
    ctx: dict = {}
    try:
        from traceroot import git_context

        if root:  # with no folder open, the hook's own folder is not the user's repo
            ctx = git_context.git_context_from_files(root)
    except Exception:
        pass
    repo, ref = ctx.get("git_repo"), ctx.get("git_ref")
    # traceroot reads only <root>/.git. In a worktree that is a file, and in a
    # subfolder of a repo it is missing, so ask git itself.
    if root and not ref:
        ref = _git(root, "rev-parse", "HEAD")
    if root and not repo:
        url = _git(root, "remote", "get-url", "origin")
        m = re.search(r"github\.com[:/](.+?)(?:\.git)?/?$", url)
        repo = m.group(1) if m else None
    # The workspace has no usable .git: fall back to what traceroot-py reads.
    env = os.environ
    repo = repo or env.get("TRACEROOT_GIT_REPO") or env.get("GITHUB_REPOSITORY") or None
    ref = ref or env.get("TRACEROOT_GIT_REF") or env.get("GITHUB_SHA") or None
    return [repo, ref]


def _dest(cfg) -> str:
    """Which project a turn belongs to, without storing the key itself."""
    return hashlib.sha256(f"{cfg.host_url.rstrip('/')}\n{cfg.api_key}".encode()).hexdigest()[:16]


def _export(cfg, spans, timeout_s: float) -> bool:
    """Post spans; True only if the server accepted them.

    The exporter's own timeout does not cover DNS, so the post runs on a daemon
    thread and a post still running after timeout_s counts as failed.
    """
    from opentelemetry.sdk.trace.export import SpanExportResult

    # The exporter logs each retry to stderr; failures go to debug.log below instead.
    logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
    result: list = []

    def post():
        exp = _exporter(cfg, timeout_s)
        try:
            result.append(exp.export(spans))
        except Exception as e:
            debug_log(f"send: export raised {type(e).__name__}: {e}")
        finally:
            exp.shutdown()

    th = threading.Thread(target=post, daemon=True)
    th.start()
    th.join(timeout_s + 1)
    return result == [SpanExportResult.SUCCESS]


def _str(value) -> str:
    return value if isinstance(value, str) else ""


def _main_chat(payload: dict) -> str:
    """Hooks also fire for subagents. Everything is stored under the main chat's id."""
    return _str(payload.get("rootConversationId")) or _str(payload.get("conversationId"))


def _workspace(payload: dict) -> str:
    paths = payload.get("workspacePaths")
    first = paths[0] if isinstance(paths, list) and paths else ""
    return _str(payload.get("cwd")) or _str(first)


def dispatch(payload: dict) -> None:
    event = payload.get("hookEventName")
    if event not in ("SessionStart", "PostToolUse", "Stop"):
        return
    chat = _main_chat(payload)
    _debug.project = _workspace(payload)
    cfg = load_config(_debug.project or None)
    is_main = _str(payload.get("conversationId")) in ("", chat)
    if not chat:
        return
    if not cfg.api_key or not cfg.enabled:
        if is_main:  # a subagent can work in another folder, with settings of its own
            _state.mark_off(chat)
        return
    if event == "Stop" and is_main:
        handle_stop(cfg, chat, payload)
    else:
        _record(chat, payload)
        _warm_uv()
        _start_worker(cfg)


def _record(chat: str, payload: dict) -> dict:
    """Save what the transcript does not say. Texts and results are in the transcript."""
    ev = {
        "event": payload["hookEventName"],
        "ts_ns": time.time_ns(),
        "cid": _str(payload.get("conversationId")) or chat,
        "path": _str(payload.get("transcriptPath")),
        "cwd": _workspace(payload),
        "model": _str(payload.get("modelName")),
    }
    if error := _str(payload.get("error")):
        ev["error"] = error[:_ERROR_CHARS]
    if ev["event"] == "PostToolUse":
        call = payload.get("toolCall")
        ev["step"] = payload.get("stepIdx")
        ev["call_id"] = _str(call.get("id")) if isinstance(call, dict) else ""
    elif ev["event"] == "Stop":
        ev["reason"] = _str(payload.get("terminationReason"))
        ev["prompt_hash"] = _t.prompt_hash(_str(payload.get("lastUserInput")))
    with _state.conversation_lock(chat):
        _state.append_event(chat, ev)
    return ev


def _worker_lock(cfg):
    return _state.try_lock(_state.STATE_ROOT / f".recovery-{_dest(cfg)}.lock")


def _spawn_hook(command: str, *args: str) -> None:
    import subprocess

    subprocess.Popen(
        ["sh", "-c", command, "sh", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _start_worker(cfg) -> None:
    """Keep dependency startup, live steps and retries outside Antigravity's hook process."""
    try:
        with _worker_lock(cfg) as available:
            if not available:
                return
            starting = _state.STATE_ROOT / f".recovery-{_dest(cfg)}.starting"
            if (
                starting.exists()
                and time.time_ns() - starting.stat().st_mtime_ns < _WORKER_START_GRACE_S * 10**9
            ):
                return
            _spawn_hook(
                'uv run --quiet --script "$1" --recover || python3 "$1" --recover', str(_HOOK)
            )
            starting.touch()
    except OSError as e:
        debug_log(f"could not start the worker: {type(e).__name__}")


_WARM_RETRY_S = 600  # a warm-up still running (or killed) is not started again sooner


def _warm_uv() -> None:
    """Build the stop hook's uv environment in the background.

    On first run uv downloads traceroot before the stop hook's script starts. If
    that ran inside Stop it could pass the 30s limit before the turn is saved.
    The done marker is named after the hook script, so a plugin update that
    changes its dependencies warms again, and it is written only when uv
    succeeds, so a warm-up that failed (offline) is retried later.
    """
    try:
        tag = hashlib.sha256(_HOOK.read_bytes()).hexdigest()[:12]
        done = _state.STATE_ROOT / f".uv-warmed-{tag}"
        started = _state.STATE_ROOT / f".uv-warming-{tag}"
        if done.exists() or (
            started.exists() and time.time() - started.stat().st_mtime < _WARM_RETRY_S
        ):
            return

        _state.make_root()
        started.touch()
        _spawn_hook('uv run --quiet --script "$1" && touch "$2"', str(_HOOK), str(done))
    except Exception:
        pass  # no uv or no sh: the stop hook installs on its own or falls back to python3


def _last(events: list[dict], field: str, cid: str) -> str:
    return next((e[field] for e in reversed(events) if e.get("cid") == cid and e.get(field)), "")


def _pending_record(
    cfg, chat: str, cwd: str, turn: _t.Turn, brain: Path, model: str, git: list
) -> dict:
    data = asdict(turn)
    return {
        "conversation_id": chat,
        "cwd": cwd,
        "key": turn.key,
        "hash": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16],
        "turn": data,
        "model": model,
        "brain": str(brain),
        # The project file can change them, and a retry may come from another project.
        "settings": {
            "max_chars": cfg.max_chars,
            "capture_images": cfg.capture_images,
            "environment": cfg.environment,
            "user_id": cfg.user_id,
        },
        "stop_ns": max(turn.stop_ns, turn.last_ns),
        "git": git,
        "dest": _dest(cfg),
    }


def _first_ns(turns: list[_t.Turn], events: list[dict]) -> int:
    """Start of the first turn to send: the one at work when the chat's first hook fired.

    In an old chat that is opened again, the last turn was over by then. The next one is first.
    """
    first = min(events, key=event_ns, default={})
    seen = event_ns(first)
    turn = max((t for t in turns if t.start_ns <= seen), key=lambda t: t.start_ns, default=None)
    if turn is None:
        return 0
    opened = first.get("event") == "SessionStart" and first.get("cid") == turn.conversation_id
    if opened and max(turn.last_ns, turn.stop_ns) < seen - _SESSION_START_LAG_NS:
        return turn.start_ns + 1
    return turn.start_ns


def _check_chat(cfg, chat: str, now_ns: int) -> tuple[list[dict], list[dict]]:
    """Store every turn that is over and is not stored like this yet.

    Returns the records it stored, and a record for each turn that still runs.
    """
    with _state.conversation_lock(chat):
        st = _state.load_state(chat)
        events = _state.drop_stale(_state.read_events(chat), st.keep_ns)
    found = _last(events, "path", chat)
    if not found or not full_transcript(Path(found)).is_file():
        # A chat that only just started has none yet. One that stopped should.
        if any(e.get("event") == "Stop" and e.get("cid") == chat for e in events):
            problem(f"no transcript on disk for conversation={chat}")
        return [], []
    path = full_transcript(Path(found))
    changed = max([changed_ns(path), *map(event_ns, events)])
    if st.seen_ns == changed:
        return [], []
    # Outside the lock, where the next recording hook waits: this loads traceroot.
    cwd = _last(events, "cwd", chat)
    git = _resolve_git(cwd)

    stored, running, starts = [], [], []
    # The transcript is read under the lock. Two checks at once could otherwise store
    # what they read in the wrong order, and an older copy of the turn would win.
    with _state.conversation_lock(chat):
        st = _state.load_state(chat)
        events = _state.drop_stale(_state.read_events(chat), st.keep_ns)
        changed = max([changed_ns(path), *map(event_ns, events)])
        turns = _t.read_turns(read_records(path), chat, events)
        _t.mark_ended(turns, now_ns, changed)
        st.first_ns = st.first_ns or max(st.off_ns, _first_ns(turns, events))
        brain = path.parents[3]
        model = _last(events, "model", chat) or "antigravity"
        for turn in turns:
            newest = max(turn.last_ns, turn.stop_ns)
            if turn.start_ns < st.first_ns or now_ns - newest >= _state.EVENT_TTL_NS:
                continue
            starts.append(turn.start_ns)
            working = attach_subagents(turn, brain, events, now_ns)
            known = st.turns.get(turn.key) or {}
            rec = _pending_record(cfg, chat, cwd, turn, brain, model, known.get("git") or git)
            if not turn.ended or working:
                running.append({**rec, "stored_hash": known.get("hash")})
            # A turn a subagent still works on is stored once, then again when that one is done.
            if not turn.ended or rec["hash"] == known.get("hash") or (working and known):
                continue
            for old in _state.save_pending(chat, turn.key, rec):
                problem(f"dropped turn {old}, over {_state.PENDING_MAX} unsent")
            st.turns.pop(turn.key, None)  # a turn stored again counts as the newest
            st.turns[turn.key] = {"hash": rec["hash"], "git": rec["git"]}
            stored.append(rec)
        st.seen_ns = 0 if running else changed
        st.keep_ns = min(starts, default=0)
        _state.save_state(chat, st)
    return stored, running


def _build(rec: dict, live: bool = False) -> list:
    from . import send as _send_mod  # imports opentelemetry; not for recording hooks
    from . import spans as _s

    chat = rec["conversation_id"]
    return _send_mod.collect_spans(
        f"{chat}:{rec['key']}",
        tuple(rec["git"]),
        lambda tracer, label: _s.TurnSpans(
            tracer, label, chat, rec["model"], Path(rec["brain"]), rec["settings"]
        ).build(_t.turn_from_dict(rec["turn"]), live),
    )


def _post(cfg, rec: dict, note: str, spans: list, timeout_s: float, deadline: float) -> bool:
    """Post spans in as many requests as they need. True only if all were accepted.

    Each accepted part is noted under this name, so the next try can skip it. The caller
    notes the last one, together with the rest. Needs the send lock.
    """
    from .send import split

    parts = split(spans, cfg.max_request_bytes)
    for n, part in enumerate(parts, 1):
        if deadline - time.monotonic() < timeout_s + 1 or not _export(cfg, part, timeout_s):
            return False
        if n < len(parts):
            _remember_sent(rec, note, _looks(part))
    return True


def _post_turn(cfg, rec: dict, spans: list, timeout_s: float, deadline: float) -> bool:
    """Post a whole turn. One that needs more time than a try has goes on where it stopped."""
    half = _half_key(rec)
    done = _state.load_sent(rec["conversation_id"]).get(half)
    left = _unsent(spans, _looks(spans), done) if done else spans
    return _post(cfg, rec, half, left, timeout_s, deadline)


def _span_id(span) -> str:
    return format(span.context.span_id, "016x")


def _looks(spans: list) -> dict[str, str]:
    """Span id -> a hash of what the span says, the same in every process."""
    looks = {}
    for span in spans:
        data = json.loads(span.to_json())
        data.pop("resource", None)  # holds a random id per process
        text = json.dumps(data, sort_keys=True)
        looks[_span_id(span)] = hashlib.sha256(text.encode()).hexdigest()[:16]
    return looks


def _sent_key(rec: dict) -> str:
    # A step sent to one project is still new to another.
    return f"{rec['dest']}:{rec['key']}"


def _half_key(rec: dict) -> str:
    # Apart from the live steps: the turn's own send posts those once more.
    return f"{_sent_key(rec)}:half"


def _unsent(spans: list, looks: dict[str, str], sent: dict[str, str]) -> list:
    return [s for s in spans if sent.get(_span_id(s)) != looks[_span_id(s)]]


def _remember_sent(rec: dict, note: str, looks: dict[str, str]) -> None:
    """Note what the server has, so it is not sent again. Needs the send lock."""
    try:
        _state.add_sent(rec["conversation_id"], note, looks)
    except OSError as e:
        debug_log(f"could not note the sent steps: {type(e).__name__}")


def _pending_for(dest: str) -> list[dict]:
    """Unsent turns of this API key and host. A turn waits while tracing is off for its project."""
    return [
        rec
        for rec in _state.list_pending()
        if rec.get("dest") == dest and load_config(rec.get("cwd") or None).enabled
    ]


def _send_pending(cfg, first: list[dict], timeout_s: float, deadline: float) -> None:
    """Send these turns, then up to _RETRY_PER_STOP older ones. Stop at the first failure.

    Only turns stored under this API key and host are retried. A failed turn moves
    to the back of the line, so one the server always rejects cannot block the rest.
    A turn starts only while a full send still fits before the deadline.
    """
    dest = _dest(cfg)
    mine = {(r["conversation_id"], r["key"]) for r in first}
    older = [r for r in _pending_for(dest) if (r["conversation_id"], r["key"]) not in mine]
    retries = 0
    for n, rec in enumerate(first + older):
        is_retry = n >= len(first)
        if retries >= _RETRY_PER_STOP:
            return
        if deadline - time.monotonic() < timeout_s + 1:
            debug_log("send: out of time, unsent turns wait for the next pass")
            return
        ok = False
        chat, key = rec["conversation_id"], rec["key"]
        _debug.project = rec.get("cwd") or ""
        try:
            with _state.send_lock(chat) as acquired:
                if not acquired:
                    continue
                with _state.conversation_lock(chat):
                    rec = _state.load_pending(chat, key)
                if not rec or rec.get("dest") != dest:
                    continue
                retries += is_retry
                try:
                    spans = _build(rec)
                    ok = bool(spans) and _post_turn(cfg, rec, spans, timeout_s, deadline)
                finally:
                    with _state.conversation_lock(chat):
                        if ok:
                            _state.drop_pending(chat, key, rec["hash"])
                        else:
                            _state.requeue_pending(chat, key, rec["hash"], time.time_ns())
                if ok:
                    _remember_sent(rec, _sent_key(rec), _looks(spans))
                    _state.drop_sent(chat, _half_key(rec))
            if ok:
                debug_log(f"sent turn {key} with {len(spans)} spans, conversation={chat}")
            else:
                problem(f"send failed for turn {key}, kept pending, conversation={chat}")
        except ImportError as e:
            problem(f"cannot send, {e.name} is not installed; install uv (see README)")
        except Exception as e:
            problem(f"could not build turn {key}: {type(e).__name__}: {e}")
        if not ok:
            return  # likely offline; the next pass tries again


def _send_live(cfg, rec: dict, deadline: float) -> bool:
    """Send the finished steps of a turn that still runs. True if there was something new.

    What was sent is on disk, so also the next worker posts only what is new or changed.
    """
    chat = rec["conversation_id"]
    with _state.send_lock(chat) as acquired:
        stored = _state.load_state(chat).turns.get(rec["key"]) or {}
        if not acquired or stored.get("hash") != rec["stored_hash"]:
            return False  # a Stop stored the turn meanwhile, and that copy is newer
        spans = _build(rec, live=True)
        looks = _looks(spans)
        key = _sent_key(rec)
        new = _unsent(spans, looks, _state.load_sent(chat).get(key, {}))
        if not new or not _post(cfg, rec, key, new, _WORKER_SEND_TIMEOUT_S, deadline):
            return False
        _remember_sent(rec, key, looks)
        debug_log(f"sent {len(new)} live steps of turn {rec['key']}, conversation={chat}")
        return True


def _work_chat(dest: str, chat: str, deadline: float) -> bool:
    """One worker pass over one chat. True if something moved."""
    events = _state.read_events(chat)
    _debug.project = _last(events, "cwd", chat)
    cfg = load_config(_debug.project or None)
    if not cfg.enabled or _dest(cfg) != dest:
        return False
    stored, running = _check_chat(cfg, chat, time.time_ns())
    moved = bool(stored)
    stored_keys = {r["key"] for r in stored}
    for rec in running:
        if rec["key"] not in stored_keys:
            moved = _send_live(cfg, rec, deadline) or moved
    return moved


def _newest_activity() -> int:
    """When a hook last recorded something, a turn was last stored, or the server took a part."""
    names = ("*/events.jsonl", "*/pending/*.json", "*/sent.json")
    files = [f for name in names for f in _state.STATE_ROOT.glob(name)]
    return max(map(changed_ns, files), default=0)


def _wait(delay: float, deadline: float) -> bool:
    """Wait before the next pass. True if a hook cut the wait short."""
    before, until = _newest_activity(), min(time.monotonic() + delay, deadline)
    while (left := until - time.monotonic()) > 0:
        time.sleep(min(1.0, left))
        if _newest_activity() > before:
            return True
    return False


def run_recovery() -> None:
    _drop_otel_env()
    # Tracing can be on in one project only, so each chat and each pending turn checks that.
    cfg = load_config()
    if not cfg.api_key:
        return
    dest = _dest(cfg)
    with _worker_lock(cfg) as acquired:
        if not acquired:
            return
        deadline = time.monotonic() + _WORKER_BUDGET_S
        delay = 1.0
        while deadline - time.monotonic() >= _WORKER_SEND_TIMEOUT_S + 1:
            # A config file can change while the worker waits.
            current = load_config()
            if _dest(current) != dest:
                return
            moved = False
            for chat in list(_state.event_conversations()):
                try:
                    moved = _work_chat(dest, chat, deadline) or moved
                except Exception as e:
                    debug_log(f"worker: failed for conversation={chat}: {type(e).__name__}: {e}")
            _send_pending(current, [], _WORKER_SEND_TIMEOUT_S, deadline)
            if moved:
                delay = 1.0
            delay = 1.0 if _wait(delay, deadline) else min(delay * 2, _WORKER_MAX_DELAY_S)
    # The agent may still be at work. A chat that went quiet gets no new worker,
    # so a server that stays down does not keep one alive for ever.
    if time.time_ns() - _newest_activity() < _WORKER_HANDOVER_NS:
        _start_worker(cfg)


def _wait_for_answer(path: Path) -> bool:
    """Stop can fire before the final answer is on disk. Give it _SETTLE_TIMEOUT_S."""
    deadline = time.monotonic() + _SETTLE_TIMEOUT_S
    while True:
        turns = _t.read_turns(read_records(full_transcript(path)), "", [])
        last = max((t.steps[-1] for t in turns if t.steps), key=lambda s: s.index, default=None)
        asked = max((t.last_index for t in turns), default=0)
        if last and last.index == asked and not last.tool_calls:
            return True
        if time.monotonic() >= deadline:
            debug_log("stop: no final answer on disk yet, sending what is there")
            return False
        time.sleep(_SETTLE_POLL_S)


def handle_stop(cfg, chat: str, payload: dict) -> None:
    _drop_otel_env()
    deadline = time.monotonic() + _STOP_BUDGET_S
    event = _record(chat, payload)
    answered = True
    if event["path"] and event["reason"] == "NO_TOOL_CALL":
        answered = _wait_for_answer(Path(event["path"]))
    stored, running = _check_chat(cfg, chat, time.time_ns())
    if not stored and not running:
        debug_log(f"stop: nothing new in conversation={chat}")
    _send_pending(cfg, stored, _SEND_TIMEOUT_S, deadline)
    _state.drop_stale_everywhere()
    if running or not answered or _pending_for(_dest(cfg)):
        _start_worker(cfg)
