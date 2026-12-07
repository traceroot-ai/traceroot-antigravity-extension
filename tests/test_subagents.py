import os

import pytest
from chat import Chat, at_ns, stop_event

from traceroot_antigravity.subagents import (
    MAX_DEPTH,
    attach_subagents,
    full_transcript,
)
from traceroot_antigravity.text import read_records
from traceroot_antigravity.transcript import QUIET_NS, mark_ended, read_turns

SPAWN = ("invoke_subagent", {"TypeName": "explorer", "Role": "scout"})


@pytest.fixture
def brain(tmp_path):
    return tmp_path / "brain"


def main_chat(brain, *kids):
    """A turn whose first step starts every kid with its own invoke_subagent call."""
    chat = Chat(brain, "main").prompt(0, "go").model(1, calls=[SPAWN] * len(kids))
    for n, kid in enumerate(kids):
        chat.started(2 + n, 3 + n, kid)
    return chat


def kid_chat(brain, cid, parent="main", task="do it", answer="found it"):
    """A subagent: the parent's message starts a run, the run answers."""
    Chat(brain, cid).message(1, parent, task).model(2, answer).write()


def load_turn(chat, events=(), now=None):
    """The chat's only turn with its subagents attached, and whether one still works."""
    chat.write()
    events = list(events)
    turns = read_turns(read_records(chat.path), chat.cid, events)
    mark_ended(turns, now or at_ns(100), at_ns(100))
    working = attach_subagents(turns[0], chat.brain, events, now or at_ns(100))
    return turns[0], working


def kids_of(turn):
    return [[r.conversation_id for r in c["subagents"]] for s in turn.steps for c in s.tool_calls]


def depth(turn):
    call = next((c for s in turn.steps for c in s.tool_calls if c["subagents"]), None)
    return 0 if call is None else 1 + depth(call["subagents"][0])


def test_children_nest_under_their_call(brain):
    chat = main_chat(brain, "kid1", "kid2")
    kid_chat(brain, "kid1", answer="one")
    kid_chat(brain, "kid2", answer="two")

    turn, _ = load_turn(chat)

    runs = [c["subagents"][0] for c in turn.steps[0].tool_calls]
    assert [(r.conversation_id, r.steps[0].text) for r in runs] == [
        ("kid1", "one"),
        ("kid2", "two"),
    ]


def test_output_path_is_never_opened(brain, tmp_path):
    """The tool output holds a real file uri, but only the id builds the path."""
    elsewhere = Chat(tmp_path, "elsewhere").message(1, "main", "x").model(2, "secret").write()
    info = f'{{"conversationId": "ghost", "logAbsoluteUri": "file://{elsewhere}"}}'
    chat = Chat(brain, "main").prompt(0, "go").model(1, calls=[SPAWN])
    chat.result(2, 3, f"Created the following subagent:\n{info}\n")

    turn, _ = load_turn(chat)

    assert kids_of(turn) == [[]]


@pytest.mark.parametrize("bad", ["../outside", "a/../../outside", ".."])
def test_dotted_id_is_never_opened(brain, tmp_path, bad):
    Chat(tmp_path, "outside").message(1, "main", "x").model(2, "secret").write()
    chat = main_chat(brain, bad)

    turn, _ = load_turn(chat)

    assert kids_of(turn) == [[]]


def test_later_work_is_another_round(brain):
    chat = main_chat(brain, "kid")
    Chat(brain, "kid").message(1, "main", "task1").model(2, "ans1").message(
        10, "main", "task2"
    ).model(11, "ans2").write()

    turn, _ = load_turn(chat)

    runs = turn.steps[0].tool_calls[0]["subagents"]
    assert [(r.prompts[0]["text"], r.steps[0].text) for r in runs] == [
        ("task1", "ans1"),
        ("task2", "ans2"),
    ]


def test_nested_subagents_hang_under_parent(brain):
    chat = main_chat(brain, "kid")
    Chat(brain, "kid").message(1, "main", "t").model(2, calls=[SPAWN]).started(
        3, 4, "grand"
    ).write()
    kid_chat(brain, "grand", parent="kid", answer="deep")

    turn, _ = load_turn(chat)

    kid_run = turn.steps[0].tool_calls[0]["subagents"][0]
    grand = kid_run.steps[0].tool_calls[0]["subagents"][0]
    assert (grand.conversation_id, grand.steps[0].text) == ("grand", "deep")


def test_depth_is_limited(brain):
    names = [f"c{i}" for i in range(MAX_DEPTH + 3)]
    chat = main_chat(brain, names[0])
    for n, name in enumerate(names):
        kid = Chat(brain, name).message(1, "main" if n == 0 else names[n - 1], "t")
        if n + 1 < len(names):
            kid.model(2, calls=[SPAWN]).started(3, 4, names[n + 1])
        kid.write()

    turn, _ = load_turn(chat)

    assert depth(turn) == MAX_DEPTH


def test_a_turn_keeps_all_its_subagents(brain):
    names = [f"k{i}" for i in range(200)]
    chat = main_chat(brain, *names)
    for name in names:
        kid_chat(brain, name)

    turn, _ = load_turn(chat)

    assert kids_of(turn) == [[name] for name in names]


def test_cycle_is_cut(brain):
    chat = main_chat(brain, "kid")
    Chat(brain, "kid").message(1, "main", "t").model(2, calls=[SPAWN]).started(3, 4, "main").write()

    turn, _ = load_turn(chat)

    assert depth(turn) == 1


@pytest.mark.parametrize("broken", [None, b"\xff\xfe not a transcript"], ids=["missing", "garbage"])
def test_unreadable_child_is_left_out(brain, broken):
    chat = main_chat(brain, "bad", "good")
    kid_chat(brain, "good")
    if broken:
        bad = Chat(brain, "bad")
        bad.write()
        bad.path.write_bytes(broken)

    turn, _ = load_turn(chat)

    assert kids_of(turn) == [[], ["good"]]


def test_child_error_stop_is_kept(brain):
    chat = main_chat(brain, "kid")
    kid_chat(brain, "kid")

    turn, _ = load_turn(chat, [stop_event("kid", 5, "ERROR", "boom")])

    run = turn.steps[0].tool_calls[0]["subagents"][0]
    assert (run.reason, run.stop_error) == ("ERROR", "boom")


@pytest.mark.parametrize(
    ("silence", "stop", "working"),
    [(5, False, True), (QUIET_NS // 10**9 + 1, False, False), (5, True, False)],
    ids=["busy", "quiet-minute", "stopped"],
)
def test_working_while_child_has_news(brain, silence, stop, working):
    chat = main_chat(brain, "kid")
    kid = Chat(brain, "kid").message(1, "main", "t").model(2, calls=[("run_command", {})])
    kid.write()
    os.utime(kid.path, ns=(at_ns(20), at_ns(20)))
    events = [stop_event("kid", 3)] if stop else []

    _, now_working = load_turn(chat, events, now=at_ns(20 + silence))

    assert now_working is working


@pytest.mark.parametrize("both", [True, False], ids=["full-and-short", "short-only"])
def test_full_transcript_wins(tmp_path, both):
    short = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    short.write_text("")
    if both:
        full.write_text("")

    assert full_transcript(short) == (full if both else short)
