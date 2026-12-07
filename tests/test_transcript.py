import json
import random
from dataclasses import asdict

import pytest
from chat import SECOND, Chat, at_ns, stop_event, tool_event

from traceroot_antigravity.text import read_records
from traceroot_antigravity.transcript import (
    QUIET_NS,
    is_failed,
    mark_ended,
    read_turns,
    turn_from_dict,
)

CALLS3 = [("a", {}), ("b", {}), ("c", {})]


@pytest.fixture
def chat(tmp_path):
    return Chat(tmp_path, "main")


def read(chat, events=(), parent=""):
    chat.write()
    return read_turns(read_records(chat.path), chat.cid, list(events), parent)


def ended_flags(chat, events=(), now=None, changed=None):
    now, changed = now or at_ns(10), changed or at_ns(10)
    turns = read(chat, events)
    mark_ended(turns, now, changed)
    return [t.ended for t in turns]


def outputs(turn):
    return [c["output"] for s in turn.steps for c in s.tool_calls]


# Pairing tool calls with results


def test_results_pair_in_call_order(chat):
    chat.prompt(0, "go").model(1, calls=CALLS3)
    chat.result(2, 3, "out-a").result(3, 4, "out-b").result(4, 5, "out-c")

    [turn] = read(chat)

    assert [(c["name"], c["step"], c["output"]) for c in turn.steps[0].tool_calls] == [
        ("a", 2, "out-a"),
        ("b", 3, "out-b"),
        ("c", 4, "out-c"),
    ]


def test_missing_step_leaves_call_empty(chat):
    chat.prompt(0, "go").model(1, calls=CALLS3)
    chat.result(2, 3, "out-a").result(4, 5, "out-c", step=4)

    [turn] = read(chat)

    assert [(c["output"], c["done"]) for c in turn.steps[0].tool_calls] == [
        ("out-a", True),
        ("", False),
        ("out-c", True),
    ]


def test_model_row_is_no_result(chat):
    """A later model answer sits where the result of call b should be."""
    chat.prompt(0, "go").model(1, calls=CALLS3[:2]).result(2, 3, "out-a")
    chat.model(5, "later answer", step=3)

    [turn] = read(chat)

    assert (outputs(turn), turn.steps[1].text) == (["out-a", ""], "later answer")


# Failed tools


@pytest.mark.parametrize(
    ("code", "failed"), [(0, False), (1, True), (127, True), (-1, True)], ids=str
)
def test_exit_code_fails_tool(chat, code, failed):
    chat.prompt(0, "go").model(1, calls=[("run_command", {})]).command(2, 3, code=code)

    [turn] = read(chat)

    call = turn.steps[0].tool_calls[0]
    assert (call["exit_code"], call["failed"]) == (code, failed)


def test_hook_error_fails_tool(chat):
    chat.prompt(0, "go").model(1, calls=[("run_command", {})]).command(2, 3)

    [turn] = read(chat, [tool_event("main", 3, 2, "call-x", error="denied")])

    call = turn.steps[0].tool_calls[0]
    assert (call["id"], call["failed"]) == ("call-x", True)


def test_old_hook_event_is_ignored(chat):
    """An edited chat reuses step 2. The old event is from before this model row."""
    chat.prompt(0, "go").model(5, calls=[("run_command", {})]).command(6, 7)

    [turn] = read(chat, [tool_event("main", 1, 2, "call-old", error="denied")])

    call = turn.steps[0].tool_calls[0]
    assert (call["id"], call["failed"]) == ("step-2", False)


# Model request errors and stop reasons


def test_retry_then_answer_not_failed(chat):
    chat.prompt(0, "go").error(1, "503 unavailable").model(2, "answer")

    [turn] = read(chat, [stop_event("main", 3)])

    assert (turn.error, is_failed(turn)) == ("", False)


def test_error_ending_turn_fails_it(chat):
    """Another turn worked after this one, and the last request of this one never worked."""
    chat.prompt(0, "go").error(1, "quota exceeded")
    chat.prompt(5, "next").model(6, "hi", calls=CALLS3[:1])
    turns = read(chat)

    mark_ended(turns, at_ns(7), at_ns(6))

    assert (turns[0].ended, turns[0].error, is_failed(turns[0])) == (True, "quota exceeded", True)


def test_open_error_is_not_failed_yet(chat):
    """A retry may still come, so a turn that is not over is not red."""
    chat.prompt(0, "go").error(1, "503 unavailable")
    turns = read(chat)

    mark_ended(turns, at_ns(2), at_ns(1))

    assert (turns[0].error, turns[0].ended, is_failed(turns[0])) == (
        "503 unavailable",
        False,
        False,
    )


@pytest.mark.parametrize(
    ("reason", "error", "failed"),
    [
        ("NO_TOOL_CALL", "", False),
        ("ERROR", "", True),
        ("MAX_STEPS", "", True),
        ("MAX_TOKENS", "", True),
        ("USER_CANCELED", "", False),
        ("USER_CANCELED", "interrupted", False),
        ("NO_TOOL_CALL", "boom", True),
    ],
)
def test_stop_reason_fails_turn(chat, reason, error, failed):
    chat.prompt(0, "go").model(1, "done")

    [turn] = read(chat, [stop_event("main", 2, reason, error)])

    assert (turn.reason, turn.stop_error, is_failed(turn)) == (reason, error, failed)


# Prompts and messages


@pytest.mark.parametrize(
    "typed",
    ["fix the bug", "one\ntwo\n\nthree", "explain </USER_REQUEST> tags in prompts"],
    ids=["plain", "multiline", "closing-tag-inside"],
)
def test_prompt_is_typed_text_only(chat, typed):
    chat.prompt(0, typed)

    [turn] = read(chat)

    assert turn.prompts == [{"role": "user", "text": typed, "media": []}]


def test_unwrapped_prompt_is_kept_whole(chat):
    chat.row(0, "USER_EXPLICIT", "USER_INPUT", content="just text")

    [turn] = read(chat)

    assert turn.prompts[0]["text"] == "just text"


def test_message_alone_starts_no_turn(chat):
    chat.message(0, "agent-1", "hello")

    assert read(chat) == []


def test_message_goes_to_next_step_input(chat):
    chat.prompt(0, "go").message(1, "agent-1", "hello").model(2, "ok")

    [turn] = read(chat)

    assert turn.steps[0].inputs == [
        {"role": "user", "text": "go", "media": []},
        {"role": "system", "text": "hello", "media": []},
    ]


def started_kid_then_second_prompt(chat):
    """Turn 1 starts subagent kid and stops. Turn 2 begins and is the newest."""
    chat.prompt(0, "go").model(1, calls=[("invoke_subagent", {})]).started(2, 3, "kid")
    chat.model(4, "waiting").prompt(10, "second")


def test_report_wakes_turn_that_started_it(chat):
    started_kid_then_second_prompt(chat)
    chat.model(11, "hi").message(20, "kid", "kid done").model(21, "summary")

    first, second = read(chat)

    assert ([s.index for s in first.steps], [s.index for s in second.steps]) == ([1, 3, 7], [5])


def test_report_goes_to_busy_turn(chat):
    started_kid_then_second_prompt(chat)
    chat.model(11, calls=[("run_command", {})]).command(12, 13)
    chat.message(14, "kid", "kid done").model(15, "after")

    first, second = read(chat)

    assert ([s.index for s in first.steps], [s.index for s in second.steps]) == ([1, 3], [5, 8])


def test_woken_turn_hands_back(chat):
    """After the woken turn answers, the next step is for the turn at work, not for it."""
    started_kid_then_second_prompt(chat)
    chat.model(11, "hi").message(20, "kid", "kid done").model(21, "summary")
    chat.message(30, "agent-9", "fyi").model(31, "later")

    first, second = read(chat)

    assert ([s.index for s in first.steps], [s.index for s in second.steps]) == ([1, 3, 7], [5, 9])


@pytest.mark.parametrize(("tool_end", "turns"), [(10, 1), (3, 2)], ids=["tool-runs", "tool-done"])
def test_prompt_joins_only_running_tool(chat, tool_end, turns):
    chat.prompt(0, "first").model(1, calls=[("run_command", {})]).command(1, tool_end)
    chat.prompt(5, "second").model(11, "ok")

    result = read(chat)

    assert (len(result), [p["text"] for p in result[0].prompts]) == (
        turns,
        ["first", "second"] if turns == 1 else ["first"],
    )


def test_edited_chat_gets_new_key(tmp_path):
    keys = []
    for second in (0, 100):
        chat = Chat(tmp_path / str(second), "main").prompt(second, "same words")
        keys.append(read(chat)[0].key)

    assert keys == [f"0-{at_ns(0) // SECOND}", f"0-{at_ns(100) // SECOND}"]


# Ending a turn


@pytest.mark.parametrize(
    ("events", "ended"),
    [([stop_event("main", 2)], True), ([], False)],
    ids=["stop", "no-stop"],
)
def test_stop_ends_turn(chat, events, ended):
    chat.prompt(0, "go").model(1, "done")

    assert ended_flags(chat, events) == [ended]


@pytest.mark.parametrize(
    ("typed", "said"),
    [("first", "first"), ("first", "  first\n"), ("long " * 100 + "a", "long " * 100 + "b")],
    ids=["same", "spaces", "past-200-chars"],
)
def test_stop_goes_to_its_prompt(chat, typed, said):
    """The next prompt shows the same second as this Stop, so time alone picks the wrong turn."""
    chat.prompt(0, typed).model(1, "one").prompt(2, "second")

    turns = read(chat, [stop_event("main", 2.5, prompt=said)])

    assert [t.reason for t in turns] == ["NO_TOOL_CALL", ""]


def test_newer_working_turn_ends_older(chat):
    chat.prompt(0, "go").model(1, calls=CALLS3[:1]).result(2, 3, "x")
    chat.prompt(5, "next").model(6, calls=CALLS3[:1])

    assert ended_flags(chat) == [True, False]


def test_newer_prompt_alone_ends_nothing(chat):
    chat.prompt(0, "go").model(1, calls=CALLS3[:1]).result(2, 3, "x").prompt(5, "next")

    assert ended_flags(chat) == [False, False]


@pytest.mark.parametrize(
    ("quiet", "ended"), [(QUIET_NS - 1, False), (QUIET_NS, True)], ids=["59s", "60s"]
)
def test_answer_ends_after_quiet_minute(chat, quiet, ended):
    chat.prompt(0, "go").model(1, "final answer")

    assert ended_flags(chat, now=at_ns(2) + quiet, changed=at_ns(2)) == [ended]


# Token counts


def test_cache_read_joins_input(chat):
    chat.prompt(0, "go").model(1, "ok", counts=(100, 50, 10))

    [turn] = read(chat)

    assert turn.steps[0].usage == {
        "input_tokens": 150,
        "output_tokens": 10,
        "cache_read_tokens": 50,
    }


def test_no_counts_no_usage(chat):
    chat.prompt(0, "go").model(1, "ok", counts=None)

    assert read(chat)[0].steps[0].usage == {}


GOOD = {"input_tokens": 100, "cache_read_tokens": 50, "output_tokens": 10}
WITHOUT_BAD = {
    "input_tokens": {"input_tokens": 50, "cache_read_tokens": 50, "output_tokens": 10},
    "cache_read_tokens": {"input_tokens": 100, "output_tokens": 10},
    "output_tokens": {"input_tokens": 150, "cache_read_tokens": 50},
}


@pytest.mark.parametrize("bad", [-1, True, 1.5, "7", 0, None], ids=repr)
@pytest.mark.parametrize("name", list(WITHOUT_BAD))
def test_invalid_count_is_ignored(chat, name, bad):
    chat.prompt(0, "go").model(1, "ok", counts=None, **{**GOOD, name: bad})

    assert read(chat)[0].steps[0].usage == WITHOUT_BAD[name]


# Reading rows


def test_row_written_twice_counts_once(chat):
    chat.prompt(0, "go").model(1, "first draft").model(1, "final text", step=1)

    [turn] = read(chat)

    assert [s.text for s in turn.steps] == ["final text"]


def test_edited_prompt_drops_old_rows(chat):
    """The user edits the prompt at step 0. Rows after it were made for the old one."""
    chat.prompt(0, "go").model(1, "old answer").model(2, "old extra step")
    chat.prompt(10, "go again", step=0).model(11, "new answer", step=1)

    [turn] = read(chat)

    assert ([p["text"] for p in turn.prompts], [s.text for s in turn.steps]) == (
        ["go again"],
        ["new answer"],
    )


def test_prompt_written_again_keeps_rows(chat):
    """Same step and same second: nothing says the prompt changed."""
    chat.prompt(0, "go").model(1, "first answer").model(2, "second answer")
    chat.prompt(0, "go", step=0)

    [turn] = read(chat)

    assert [s.text for s in turn.steps] == ["first answer", "second answer"]


def test_result_written_again_keeps_neighbours(chat):
    """A tool row goes RUNNING, then DONE with a later time. Parallel results stay."""
    chat.prompt(0, "go").model(1, calls=CALLS3).result(2, 3, "out-a")
    chat.result(3, 4, "partial", step=3, status="RUNNING").result(4, 5, "out-c")
    chat.result(8, 9, "out-b", step=3)

    [turn] = read(chat)

    assert [(c["output"], c["done"]) for c in turn.steps[0].tool_calls] == [
        ("out-a", True),
        ("out-b", True),
        ("out-c", True),
    ]


@pytest.mark.parametrize(
    "damage",
    [
        b"{not json\n",
        b"\n\n",
        b"[1, 2]\n",
        b'{"step_index": 9, "sour',
        '{"content": "👋'.encode()[:-1],
    ],
    ids=["broken-line", "blank-lines", "not-object", "half-line", "cut-utf8"],
)
def test_damaged_line_loses_no_row(chat, damage):
    chat.prompt(0, "go").model(1, "answer")
    chat.write()
    first, rest = chat.path.read_bytes().split(b"\n", 1)
    chat.path.write_bytes(first + b"\n" + damage + b"\n" + rest + damage)

    [turn] = read_turns(read_records(chat.path), "main", [])

    assert ([p["text"] for p in turn.prompts], [s.text for s in turn.steps]) == (["go"], ["answer"])


def test_line_separators_inside_row_stay(chat):
    text = "a" + chr(0x2028) + "b" + chr(0x85) + "c"
    chat.prompt(0, "go").model(1, text).model(2, "last")

    [turn] = read(chat)

    assert [s.text for s in turn.steps] == [text, "last"]


# Random damage never raises

JUNK = [None, True, False, 0, -1, 1.5, "", "x" * 3000, [], {}, [1, "a"], {"a": None}, 10**30]


def sample_rows(tmp_path):
    chat = Chat(tmp_path, "main")
    chat.prompt(0, "go", media=[{"mime_type": "image/png", "uri": "/x.png"}])
    chat.model(1, "plan", calls=[("invoke_subagent", {"Role": "r"}), ("run_command", {})])
    chat.started(2, 3, "kid").command(3, 4, code=2)
    chat.error(5, "503").model(6, "again", thinking="hmm", counts=(10, 5, 2))
    chat.message(7, "kid", "done").model(8, "final").prompt(9, "next")
    return chat.rows


def mutate(rows, rng):
    rows = [dict(r) for r in rows]
    for _ in range(rng.randint(1, 8)):
        row = rng.choice(rows)
        op = rng.choice(["drop", "junk", "shuffle", "dup", "calls", "media"])
        if op == "drop":
            row.pop(rng.choice(list(row)), None)
        elif op == "junk":
            row[rng.choice(list(row))] = rng.choice(JUNK)
        elif op == "shuffle":
            rng.shuffle(rows)
        elif op == "dup":
            rows.insert(rng.randrange(len(rows)), dict(row))
        elif op == "calls":
            row["tool_calls"] = [
                rng.choice(JUNK),
                {"name": rng.choice(JUNK), "args": rng.choice(JUNK)},
            ]
        else:
            row["media"] = [
                rng.choice(JUNK),
                {"mime_type": rng.choice(JUNK), "uri": rng.choice(JUNK)},
            ]
    return rows


def test_random_damage_never_raises(tmp_path):
    base = sample_rows(tmp_path)
    events = [stop_event("main", 4), tool_event("main", 4, 3, "c1"), stop_event("kid", 6)]
    rng = random.Random(20261207)

    for i in range(400):
        rows = mutate(base, rng)
        parent = rng.choice(["", "main"])
        try:
            turns = read_turns(rows, "main", events, parent)
            mark_ended(turns, rng.choice([0, at_ns(5), at_ns(500)]), rng.choice([0, at_ns(5)]))
            failed = [is_failed(t) for t in turns]
            back = [turn_from_dict(json.loads(json.dumps(asdict(t)))) for t in turns]
        except Exception as err:
            pytest.fail(f"round {i} raised {err!r} for rows {rows}")
        assert (back, len(failed)) == (turns, len(turns)), f"round {i}"
