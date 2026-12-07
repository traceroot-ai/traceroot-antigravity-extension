"""Per-conversation state on disk.

Layout: STATE_ROOT/<conversation_id>/
  .lock         flock target; every hook of one conversation takes turns
  state.json    where tracing began or was last off, turns already queued, last check
  events.jsonl  small hook events waiting for Stop
  sent.json     a hash of each step the server has, so the worker skips it
  pending/      one <turn key>.json per turn the server has not accepted yet

A turn can be queued again with newer content under the same key, so a pending
record carries a "hash" of its content and every change to a file checks it.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .text import event_ns, read_records

try:
    import fcntl
except ImportError:  # Windows: run without a lock rather than fail
    fcntl = None

STATE_ROOT = Path.home() / ".gemini" / "state" / "traceroot"

# Events whose Stop never came (crash, window closed) are dropped after this.
# Turns the server never accepted are dropped after the same time.
EVENT_TTL_NS = 24 * 3600 * 10**9
# Unsent turns kept per conversation; the oldest goes first.
PENDING_MAX = 50
# A conversation's folder is removed after this long without a write.
UNUSED_TTL_NS = 30 * EVENT_TTL_NS


# Turns remembered per conversation; the oldest goes first.
TURNS_MAX = 500
# Turns whose sent steps are remembered per conversation; the oldest goes first.
SENT_TURNS_MAX = 20


@dataclass
class ConversationState:
    # Start of the first turn the plugin saw in this chat. Earlier turns are not ours.
    first_ns: int = 0
    # When a hook last found tracing off. Turns that began before it are never sent.
    off_ns: int = 0
    # Turn key -> {"hash": str, "git": [repo, ref]} for turns already queued.
    # A turn queued again moves to the end, so the newest TURNS_MAX are kept on save.
    turns: dict = field(default_factory=dict)
    # When the chat had last changed at a check that found nothing left to do, else 0.
    seen_ns: int = 0
    # Start of the oldest turn that can still be sent. Its events are kept, however old.
    keep_ns: int = 0


def _safe(conversation_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", conversation_id)[:128] or "unknown"


def make_root() -> None:
    """Only the user may open the folder: pending turns hold prompts and tool outputs."""
    STATE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)


def _dir(conversation_id: str) -> Path:
    make_root()
    d = STATE_ROOT / _safe(conversation_id)
    d.mkdir(mode=0o700, exist_ok=True)
    return d


def _replace(f: Path, text: str) -> None:
    """Write a file in one step, so a killed hook never leaves half of it."""
    # Unique per call: two processes writing one file must never share a temp file.
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, f)


@contextmanager
def conversation_lock(conversation_id: str):
    with open(_dir(conversation_id) / ".lock", "a+") as fh:  # closing the file unlocks it
        if fcntl:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield


@contextmanager
def send_lock(conversation_id: str):
    """Skip a chat another stop is exporting, without blocking recording hooks."""
    with try_lock(_dir(conversation_id) / ".send-lock") as acquired:
        yield acquired


@contextmanager
def try_lock(path: Path):
    with path.open("a+") as fh:
        if fcntl:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
        yield True


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def load_state(conversation_id: str) -> ConversationState:
    """The saved state, or a fresh one when the file is missing or has wrong types."""
    try:
        data = json.loads((_dir(conversation_id) / "state.json").read_text(encoding="utf-8"))
        first_ns = data.get("first_ns", 0)
        turns = data.get("turns", {})
        seen_ns = data.get("seen_ns", 0)
        off_ns = data.get("off_ns", 0)
        keep_ns = data.get("keep_ns", 0)
        times = (first_ns, seen_ns, off_ns, keep_ns)
        if not (all(map(_int, times)) and isinstance(turns, dict)):
            return ConversationState()
        if not all(isinstance(v, dict) for v in turns.values()):
            return ConversationState()
        return ConversationState(first_ns, off_ns, turns, seen_ns, keep_ns)
    except Exception:
        return ConversationState()


def save_state(conversation_id: str, st: ConversationState) -> None:
    turns = dict(list(st.turns.items())[-TURNS_MAX:])
    data = {**vars(st), "turns": turns}
    _replace(_dir(conversation_id) / "state.json", json.dumps(data))


def load_sent(conversation_id: str) -> dict[str, dict]:
    """Turn -> {span id: hash} of the steps the server has. Empty if the file is unreadable."""
    try:
        data = json.loads((_dir(conversation_id) / "sent.json").read_text(encoding="utf-8"))
        return {turn: looks for turn, looks in data.items() if isinstance(looks, dict)}
    except Exception:
        return {}


def add_sent(conversation_id: str, turn: str, looks: dict[str, str]) -> None:
    """Note steps the server accepted. Call with the send lock held."""
    sent = load_sent(conversation_id)
    sent[turn] = {**sent.pop(turn, {}), **looks}  # popped first: it now counts as the newest
    kept = dict(list(sent.items())[-SENT_TURNS_MAX:])
    _replace(_dir(conversation_id) / "sent.json", json.dumps(kept))


def drop_sent(conversation_id: str, turn: str) -> None:
    """Forget one turn's sent steps. Call with the send lock held."""
    sent = load_sent(conversation_id)
    if sent.pop(turn, None) is not None:
        _replace(_dir(conversation_id) / "sent.json", json.dumps(sent))


def mark_off(conversation_id: str) -> None:
    """Tracing is off for this chat. Once it is on again, the chat starts over from there.

    A chat the plugin never saw gets no folder: with tracing off, nothing is saved.
    """
    d = STATE_ROOT / _safe(conversation_id)
    if not d.is_dir():
        return
    with conversation_lock(conversation_id):
        st = load_state(conversation_id)
        st.first_ns, st.off_ns = 0, time.time_ns()
        save_state(conversation_id, st)
        (d / "events.jsonl").unlink(missing_ok=True)


def append_event(conversation_id: str, event: dict) -> None:
    """Append one event. Call with the conversation lock held."""
    with open(_dir(conversation_id) / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def read_events(conversation_id: str) -> list[dict]:
    return read_records(_dir(conversation_id) / "events.jsonl")


def write_events(conversation_id: str, events: list[dict]) -> None:
    """Replace the event file. Call with the conversation lock held."""
    text = "".join(json.dumps(e, default=str) + "\n" for e in events)
    _replace(_dir(conversation_id) / "events.jsonl", text)


def drop_stale(events: list[dict], keep_ns: int) -> list[dict]:
    """Drop events older than a day, but not those of a turn that began at keep_ns or later.

    A turn can run for days, and only its events know some tool errors. A chat with no
    event for a day is over, so then nothing is kept.
    """
    oldest_ns = time.time_ns() - EVENT_TTL_NS
    if keep_ns and any(event_ns(e) > oldest_ns for e in events):
        oldest_ns = min(oldest_ns, keep_ns - 1)
    return [e for e in events if event_ns(e) > oldest_ns]


def _remove_if_unused(d: Path) -> None:
    """Remove a conversation's folder, unless it was used lately or pending/ holds a file."""
    try:
        with conversation_lock(d.name):
            if time.time_ns() - max(f.stat().st_mtime_ns for f in d.iterdir()) < UNUSED_TTL_NS:
                return
            for tmp in list(d.glob("*.tmp")) + list((d / "pending").glob("*.tmp")):
                tmp.unlink(missing_ok=True)  # left by a hook that was killed mid-write
            if (d / "pending").exists():
                (d / "pending").rmdir()  # fails if not empty, which keeps the folder
            for name in ("events.jsonl", "state.json", "sent.json", ".send-lock", ".lock"):
                (d / name).unlink(missing_ok=True)
            d.rmdir()
    except OSError:
        pass


def event_conversations():
    return (f.parent.name for f in STATE_ROOT.glob("*/events.jsonl"))


def drop_stale_everywhere() -> None:
    """Drop expired events and unused folders, also of chats that never get another stop."""
    for lock in STATE_ROOT.glob("*/.lock"):
        _remove_if_unused(lock.parent)
    for cid in event_conversations():
        with conversation_lock(cid):
            events = read_events(cid)
            kept = drop_stale(events, load_state(cid).keep_ns)
            if len(kept) < len(events):
                write_events(cid, kept)


def _pending_dir(conversation_id: str) -> Path:
    d = _dir(conversation_id) / "pending"
    d.mkdir(exist_ok=True)
    return d


def _key_of(f: Path) -> str | None:
    """The turn key in "<stop time>-<key>.json", or None for a name not in that shape."""
    parts = f.stem.split("-", 1)
    return parts[1] if len(parts) == 2 else None


def _pending_file(conversation_id: str, key: str) -> Path | None:
    # Match the key part exactly: a glob on "*-1.json" also finds "...-turn-1.json".
    want = _safe(key)
    files = _pending_dir(conversation_id).glob("*.json")
    return next((f for f in files if _key_of(f) == want), None)


def _stop_ns(f: Path) -> int:
    """When the turn in a pending file ended, or 0 if the file is unreadable."""
    try:
        return int(json.loads(f.read_text(encoding="utf-8"))["stop_ns"])
    except Exception:
        return 0


def save_pending(conversation_id: str, key: str, record: dict) -> list[str]:
    """Store a turn until the server accepts it. Call with the conversation lock held.

    A turn queued again under the same key replaces the older file, but only after
    the new one is written, so a kill in between loses nothing.
    File names start with the zero-padded stop time, or the time of the last failed
    send, so name order is the retry order.
    Returns the keys dropped to stay within PENDING_MAX.
    """
    d = _pending_dir(conversation_id)
    name = f"{int(record['stop_ns']):020d}-{_safe(key)}.json"
    _replace(d / name, json.dumps(record, default=str))
    for f in d.glob("*.json"):
        if f.name != name and _key_of(f) == _safe(key):
            f.unlink(missing_ok=True)
    files = sorted(p for p in d.glob("*.json") if _key_of(p))
    if len(files) <= PENDING_MAX:
        return []
    # A retry renames the file, so only the record itself tells which turn is the oldest.
    dropped = sorted(files, key=_stop_ns)[:-PENDING_MAX]
    for old in dropped:
        old.unlink(missing_ok=True)
    return [_key_of(old) for old in dropped]


def load_pending(conversation_id: str, key: str) -> dict | None:
    f = _pending_file(conversation_id, key)
    return json.loads(f.read_text(encoding="utf-8")) if f else None


def has_pending(conversation_id: str, key: str) -> bool:
    return _pending_file(conversation_id, key) is not None


def _file_with_hash(conversation_id: str, key: str, hash: str) -> Path | None:
    """The key's pending file, only if it still holds the content with this hash."""
    f = _pending_file(conversation_id, key)
    try:
        rec = json.loads(f.read_text(encoding="utf-8")) if f else None
    except Exception:
        return None
    return f if isinstance(rec, dict) and rec.get("hash") == hash else None


def drop_pending(conversation_id: str, key: str, hash: str) -> None:
    """Remove a sent turn. Call with the conversation lock held.

    A newer copy saved during the send has another hash and stays.
    """
    f = _file_with_hash(conversation_id, key, hash)
    if f:
        f.unlink(missing_ok=True)


def requeue_pending(conversation_id: str, key: str, hash: str, now_ns: int) -> None:
    """Move a turn to the back of the retry line. Call with the conversation lock held.

    Only the file name changes; the 24h limit still counts from the record's stop time.
    A newer copy saved during the send (another hash) is left alone.
    """
    f = _file_with_hash(conversation_id, key, hash)
    if f:
        os.replace(f, f.with_name(f"{now_ns:020d}-{_safe(key)}.json"))


def list_pending(now_ns: int | None = None) -> list[dict]:
    """Every conversation's unsent turns, oldest first. Expired ones are deleted."""
    from .debug import debug_log  # debug imports this module

    now_ns = now_ns or time.time_ns()
    out = []
    for f in sorted(STATE_ROOT.glob("*/pending/*.json"), key=lambda f: f.name):
        if not _key_of(f):
            continue  # not a turn, so not ours to delete
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(rec, dict):
                raise ValueError("not a turn")
        except FileNotFoundError:
            continue  # another stop sent it meanwhile
        except Exception:
            f.unlink(missing_ok=True)
            debug_log(f"stop: dropped turn {f.stem}, its pending file is unreadable")
            continue
        if now_ns - int(rec.get("stop_ns") or 0) >= EVENT_TTL_NS:
            f.unlink(missing_ok=True)
            debug_log(f"stop: dropped turn {rec.get('key')}, unsent for 24h")
            continue
        out.append(rec)
    return out
