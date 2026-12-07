import json
import os
import time

import pytest

from traceroot_antigravity import debug, state
from traceroot_antigravity.send import SPANS_PER_REQUEST, collect_spans, split
from traceroot_antigravity.text import read_records


def test_state_round_trips(isolated):
    st = state.ConversationState(
        first_ns=4, off_ns=7, turns={"4": {"hash": "h", "git": ["o/r", "abc"]}}, seen_ns=9
    )

    state.save_state("c1", st)

    assert state.load_state("c1") == st


@pytest.mark.parametrize(
    "content",
    [
        {"first_ns": "4"},
        {"first_ns": True},
        {"turns": []},
        {"turns": {"4": "h"}},
        {"seen_ns": 1.5},
        {"off_ns": "7"},
        [],
        "{broken",
    ],
    ids=[
        "str-step",
        "bool-step",
        "list-turns",
        "str-turn",
        "float-ns",
        "str-off",
        "list-file",
        "broken",
    ],
)
def test_wrong_types_give_fresh_state(isolated, content):
    d = state.STATE_ROOT / "c1"
    d.mkdir(parents=True)
    (d / "state.json").write_text(content if isinstance(content, str) else json.dumps(content))

    assert state.load_state("c1") == state.ConversationState()


def test_state_without_off_time_still_loads(isolated):
    """A file saved before off_ns existed must keep its other fields."""
    d = state.STATE_ROOT / "c1"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"first_ns": 4, "turns": {}, "seen_ns": 9}))

    assert state.load_state("c1") == state.ConversationState(first_ns=4, seen_ns=9)


def test_only_newest_turns_are_saved(isolated, monkeypatch):
    monkeypatch.setattr(state, "TURNS_MAX", 3)
    turns = {str(n): {"hash": "h"} for n in range(5)}

    state.save_state("c1", state.ConversationState(turns=turns))

    assert list(state.load_state("c1").turns) == ["2", "3", "4"]


def pending(key, stop_ns, hash="h1", cid="c1"):
    return {"conversation_id": cid, "key": key, "stop_ns": stop_ns, "hash": hash}


def test_newer_copy_replaces_older_file(isolated):
    now = time.time_ns()
    state.save_pending("c1", "7", pending("7", now, "h1"))

    state.save_pending("c1", "7", pending("7", now + 5, "h2"))

    assert [(r["key"], r["hash"]) for r in state.list_pending(now)] == [("7", "h2")]


def test_drop_after_send_keeps_newer_copy(isolated):
    """A turn is saved again while its first copy is being sent."""
    now = time.time_ns()
    state.save_pending("c1", "7", pending("7", now, "h1"))
    state.save_pending("c1", "7", pending("7", now + 5, "h2"))

    state.drop_pending("c1", "7", "h1")

    assert state.load_pending("c1", "7")["hash"] == "h2"


def test_drop_removes_the_copy_that_was_sent(isolated):
    state.save_pending("c1", "7", pending("7", time.time_ns(), "h1"))

    state.drop_pending("c1", "7", "h1")

    assert state.has_pending("c1", "7") is False


def test_requeue_keeps_newer_copy_in_place(isolated):
    now = time.time_ns()
    state.save_pending("c1", "a", pending("a", now + 1))
    state.save_pending("c1", "b", pending("b", now + 2))
    state.save_pending("c1", "a", pending("a", now + 3, "h2"))

    state.requeue_pending("c1", "a", "h1", now + 10)

    assert [r["key"] for r in state.list_pending(now)] == ["b", "a"]
    assert state.load_pending("c1", "a")["hash"] == "h2"
    names = sorted(f.name[:20] for f in (state.STATE_ROOT / "c1" / "pending").glob("*.json"))
    assert names == [f"{now + 2:020d}", f"{now + 3:020d}"]


def test_requeue_moves_sent_copy_to_back(isolated):
    now = time.time_ns()
    state.save_pending("c1", "a", pending("a", now + 1))
    state.save_pending("c1", "b", pending("b", now + 2))

    state.requeue_pending("c1", "a", "h1", now + 3)

    assert [r["key"] for r in state.list_pending(now)] == ["b", "a"]


def test_pending_kept_until_ttl(isolated):
    now = time.time_ns()
    state.save_pending("c1", "old", pending("old", now - state.EVENT_TTL_NS))
    state.save_pending("c1", "new", pending("new", now - state.EVENT_TTL_NS + 10**9))

    assert [r["key"] for r in state.list_pending(now)] == ["new"]
    assert not state.has_pending("c1", "old")


def test_pending_capped_oldest_dropped(isolated, monkeypatch):
    """Offline for days: the store must not grow without end."""
    monkeypatch.setattr(state, "PENDING_MAX", 2)
    now = time.time_ns()
    dropped = [state.save_pending("c1", f"k{n}", pending(f"k{n}", now + n)) for n in range(3)]

    assert (dropped, [r["key"] for r in state.list_pending(now)]) == (
        [[], [], ["k0"]],
        ["k1", "k2"],
    )


def test_cap_drops_oldest_after_retry(isolated, monkeypatch):
    """A failed retry moves a turn to the back of the line. That does not make it newer."""
    monkeypatch.setattr(state, "PENDING_MAX", 2)
    now = time.time_ns()
    for n in range(2):
        state.save_pending("c1", f"k{n}", pending(f"k{n}", now + n))
    state.requeue_pending("c1", "k0", "h1", now + 10)

    dropped = state.save_pending("c1", "k2", pending("k2", now + 2))

    assert (dropped, [r["key"] for r in state.list_pending(now)]) == (["k0"], ["k1", "k2"])


def test_cap_drops_unreadable_file_first(isolated, monkeypatch):
    """A broken file must not stop a new turn from being saved, or push out a good one."""
    monkeypatch.setattr(state, "PENDING_MAX", 2)
    now = time.time_ns()
    for n in range(2):
        state.save_pending("c1", f"k{n}", pending(f"k{n}", now + n))
    next((state.STATE_ROOT / "c1" / "pending").glob("*-k1.json")).write_text("{not json")

    dropped = state.save_pending("c1", "k2", pending("k2", now + 2))

    assert (dropped, [r["key"] for r in state.list_pending(now)]) == (["k1"], ["k0", "k2"])


def test_sent_steps_add_up(isolated):
    state.add_sent("c1", "t1", {"a": "1", "b": "1"})
    state.add_sent("c1", "t1", {"b": "2", "c": "1"})

    assert state.load_sent("c1") == {"t1": {"a": "1", "b": "2", "c": "1"}}


def test_only_newest_sent_turns_kept(isolated, monkeypatch):
    """A long chat must not grow the file without end. A turn sent again counts as new."""
    monkeypatch.setattr(state, "SENT_TURNS_MAX", 2)

    for turn in ("t1", "t2", "t1", "t3"):
        state.add_sent("c1", turn, {"a": "1"})

    assert state.load_sent("c1") == {"t1": {"a": "1"}, "t3": {"a": "1"}}


@pytest.mark.parametrize("content", ["{not json", "[]", '{"t1": 5}'])
def test_unreadable_sent_file_is_empty(isolated, content):
    state.add_sent("c1", "t1", {"a": "1"})
    (state.STATE_ROOT / "c1" / "sent.json").write_text(content)

    assert state.load_sent("c1") == {}


def test_pending_listed_oldest_first_across_conversations(isolated):
    now = time.time_ns()
    state.save_pending("c2", "b", pending("b", now + 2, cid="c2"))
    state.save_pending("c1", "a", pending("a", now + 1))

    assert [r["key"] for r in state.list_pending(now)] == ["a", "b"]


@pytest.mark.parametrize("content", ["{not json", "[]"])
def test_unreadable_pending_file_dropped(isolated, content):
    state.save_pending("c1", "k", pending("k", time.time_ns()))
    next((isolated / "state").glob("*/pending/*.json")).write_text(content)

    assert (state.list_pending(), state.has_pending("c1", "k")) == ([], False)


def test_pending_key_matched_exactly(isolated):
    """Key "1" must not find or delete the file of key "turn-1"."""
    now = time.time_ns()
    state.save_pending("c1", "turn-1", pending("turn-1", now))

    state.drop_pending("c1", "1", "h1")

    assert (state.has_pending("c1", "1"), [r["key"] for r in state.list_pending(now)]) == (
        False,
        ["turn-1"],
    )


@pytest.fixture
def stray(isolated):
    """A file a user dropped in a conversation's pending/ dir, with no "-" in its name."""
    state.save_pending("c1", "k0", pending("k0", time.time_ns()))
    file = state.STATE_ROOT / "c1" / "pending" / "notes.json"
    file.write_text("{}")
    return file


def test_stray_pending_file_skipped_by_lookups(stray):
    state.drop_pending("c1", "k0", "h1")

    assert (state.has_pending("c1", "k0"), state.has_pending("c1", "notes")) == (False, False)


def test_stray_pending_file_survives_cap_drop(isolated, stray, monkeypatch):
    """The cap drops old turns only, never a file that is not a turn."""
    monkeypatch.setattr(state, "PENDING_MAX", 1)
    now = time.time_ns()

    dropped = [state.save_pending("c1", f"k{n}", pending(f"k{n}", now + n)) for n in (1, 2)]

    assert (dropped, stray.exists()) == ([["k0"], ["k1"]], True)


def test_stray_pending_file_survives_listing(stray):
    assert ([r["key"] for r in state.list_pending()], stray.exists()) == (["k0"], True)


def age(cid, ns):
    """Make every file of a conversation look last written ns ago."""
    then = time.time_ns() - ns
    for f in (state.STATE_ROOT / cid).rglob("*"):
        os.utime(f, ns=(then, then))


def conversation(cid):
    with state.conversation_lock(cid):
        state.save_state(cid, state.ConversationState())
        state.write_events(cid, [])
        state.add_sent(cid, "t1", {"a": "1"})
        state.has_pending(cid, "k")  # creates pending/
    return state.STATE_ROOT / cid


def test_unused_conversation_folder_removed(isolated):
    old, recent = conversation("old"), conversation("recent")
    age("old", state.UNUSED_TTL_NS)
    age("recent", state.UNUSED_TTL_NS - 60 * 10**9)

    state.drop_stale_everywhere()

    assert (old.exists(), (recent / "state.json").exists()) == (False, True)


def test_quiet_chat_drops_notes_of_its_last_turn(isolated):
    """The turn at keep_ns never got a stop. A day later its notes go like any others."""
    old = time.time_ns() - state.EVENT_TTL_NS
    state.append_event("c1", {"event": "PostToolUse", "ts_ns": old})
    state.save_state("c1", state.ConversationState(keep_ns=old - 10**9))

    state.drop_stale_everywhere()

    assert state.read_events("c1") == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such modes")
@pytest.mark.parametrize("first", ["note", "debug-log"])
def test_only_the_user_can_open_saved_data(isolated, monkeypatch, first):
    """Pending turns hold prompts and tool outputs. Other accounts must not read them."""
    monkeypatch.setenv("TRACEROOT_PLUGIN_DEBUG", "true")
    before = os.umask(0o022)
    try:
        if first == "debug-log":
            debug.debug_log("hello")
        state.append_event("c1", {"event": "SessionStart"})
    finally:
        os.umask(before)

    folders = (state.STATE_ROOT, state.STATE_ROOT / "c1")
    assert [f.stat().st_mode & 0o777 for f in folders] == [0o700, 0o700]


def test_unused_folder_with_pending_file_kept_whole(isolated):
    """An unsent turn, or a file the user put there, keeps its conversation's state."""
    folder = conversation("c1")
    (folder / "pending" / "notes.json").write_text("{}")
    age("c1", state.UNUSED_TTL_NS)

    state.drop_stale_everywhere()

    assert (folder / "pending" / "notes.json").exists() and (folder / "state.json").exists()


def test_unused_folder_with_dead_temp_files_removed(isolated):
    """A hook killed mid-write leaves a temp file. It must not keep the folder forever."""
    folder = conversation("c1")
    (folder / "state.json.1.ab.tmp").write_text("{")
    (folder / "pending" / "0-k.json.1.ab.tmp").write_text("{")
    age("c1", state.UNUSED_TTL_NS)

    state.drop_stale_everywhere()

    assert folder.exists() is False


def test_records_split_on_newline_only(tmp_path):
    """U+2028 and U+0085 occur raw inside rows; splitlines() would cut the row there."""
    rows = [{"content": "a" + chr(0x2028) + "b" + chr(0x85) + "c\x0bd\x0ce"}, {"n": 2}]
    path = tmp_path / "t.jsonl"
    path.write_bytes(b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows))

    assert read_records(path) == rows


def test_records_skip_bad_lines(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_bytes(b'{"n": 1}\n\n[1]\n"x"\n{broken\n\xff\xfe\n{"n": 2}\n{"n": 3')

    assert read_records(path) == [{"n": 1}, {"n": 2}]


def test_record_with_invalid_utf8_is_kept(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_bytes(b'{"s": "caf\xc3"}\n')

    assert read_records(path) == [{"s": "caf�"}]


def test_missing_file_gives_no_records(tmp_path):
    assert read_records(tmp_path / "nope.jsonl") == []


# send.py: span ids and request splitting


def ids_of(spans):
    return {s.name: s.context.span_id for s in spans}


def build_two(tracer, label):
    label("step:1")
    with tracer.start_as_current_span("first"):
        pass
    label("step:2")
    with tracer.start_as_current_span("second"):
        pass


def test_ids_follow_labels_not_build_order():
    def reversed_build(tracer, label):
        label("step:2")
        with tracer.start_as_current_span("second"):
            pass
        label("step:1")
        with tracer.start_as_current_span("first"):
            pass

    one = ids_of(collect_spans("c1:1", ("o/r", "abc"), build_two))
    other = ids_of(collect_spans("c1:1", ("o/r", "abc"), reversed_build))

    assert one == other
    assert one["first"] != one["second"]


def test_ids_change_with_seed():
    a = collect_spans("c1:1", ("", ""), build_two)
    b = collect_spans("c1:2", ("", ""), build_two)

    assert {s.context.span_id for s in a}.isdisjoint({s.context.span_id for s in b})
    assert a[0].context.trace_id != b[0].context.trace_id


def test_unended_span_is_not_collected():
    def build(tracer, label):
        label("done")
        with tracer.start_as_current_span("done"):
            pass
        label("open")
        tracer.start_span("open")  # never ended: a step still running

    assert [s.name for s in collect_spans("c1:1", ("", ""), build)] == ["done"]


def test_span_without_label_fails():
    def build(tracer, label):
        tracer.start_span("anon").end()

    with pytest.raises(ValueError, match=r"ids\.label"):
        collect_spans("c1:1", ("", ""), build)


def test_child_span_carries_path_and_git():
    def build(tracer, label):
        label("root")
        with tracer.start_as_current_span("root"):
            label("child")
            with tracer.start_as_current_span("child"):
                pass

    spans = {s.name: s for s in collect_spans("c1:1", ("o/r", "abc"), build)}

    assert list(spans["child"].attributes["traceroot.span.path"]) == ["root", "child"]
    assert list(spans["child"].attributes["traceroot.span.ids_path"]) == [
        format(spans["root"].context.span_id, "016x")
    ]
    assert spans["child"].attributes["traceroot.git.repo"] == "o/r"


def make_spans(*texts):
    def build(tracer, label):
        for i, text in enumerate(texts):
            label(f"s{i}")
            span = tracer.start_span(f"s{i}")
            span.set_attribute("t", text)
            span.end()

    return collect_spans("c1:1", ("", ""), build)


def size(span):
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    return encode_spans([span]).ByteSize()


def test_split_keeps_order_and_byte_limit():
    spans = make_spans(*["y" * 100] * 10)
    limit = size(spans[0]) * 3 + 1

    parts = split(spans, limit)

    assert [s for p in parts for s in p] == spans
    assert [len(p) for p in parts] == [3, 3, 3, 1]
    assert all(sum(size(s) for s in p) <= limit for p in parts)


def test_split_caps_span_count():
    parts = split(make_spans(*["x"] * (SPANS_PER_REQUEST + 1)), 10**9)

    assert [len(p) for p in parts] == [SPANS_PER_REQUEST, 1]


def test_oversized_span_goes_alone():
    spans = make_spans("x", "z" * 5000, "x")

    parts = split(spans, 1000)

    assert [[s.name for s in p] for p in parts] == [["s0"], ["s1"], ["s2"]]


def test_split_of_nothing_is_empty():
    assert split([], 1000) == []
