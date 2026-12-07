import json

import pytest
from chat import Chat, stop_event
from opentelemetry.trace import StatusCode
from test_subagents import kid_chat, load_turn, main_chat

from traceroot_antigravity.send import collect_spans
from traceroot_antigravity.spans import TurnSpans

SETTINGS = {"max_chars": 20000, "capture_images": False, "environment": "", "user_id": ""}
STOP = stop_event("main", 5)
COMMON = {
    "session.id": "main",
    "traceroot.sdk.name": "traceroot-antigravity-extension",
    "traceroot.sdk.version": "0.1.0",
    "traceroot.environment": "staging",
    "traceroot.trace.user_id": "u1",
    "traceroot.git.repo": "repo",
    "traceroot.git.ref": "abc123",
}
TOOL_OUT = "Command exited with code 0.\n\nCommand output:\na.py"


def render(turn, brain, live=False, git=("repo", "abc123"), **settings):
    cfg = {**SETTINGS, "environment": "staging", "user_id": "u1", **settings}
    return collect_spans(
        "seed",
        git,
        lambda tracer, label: TurnSpans(tracer, label, "main", "fallback-model", brain, cfg).build(
            turn, live
        ),
    )


def build(chat, events=(STOP,), **kwargs):
    """The spans of the chat's one turn, in the order they ended."""
    turn, _ = load_turn(chat, events)
    return render(turn, chat.brain, **kwargs)


def path(span):
    return span.attributes["traceroot.span.path"]


def hexid(span):
    return format(span.context.span_id, "016x")


def kind(span):
    return span.attributes["openinference.span.kind"]


@pytest.fixture
def chat(tmp_path):
    """Prompt, one model step with one command, a final answer."""
    c = Chat(tmp_path, "main").prompt(0, "list files")
    c.model(
        1,
        "ok",
        calls=[("run_command", {"CommandLine": "ls"})],
        thinking="hmm",
        counts=(100, 50, 10),
    )
    return c.command(2, 3, "a.py").model(4, "done")


def test_tree_shape(chat):
    spans = build(chat)

    assert [(path(s), kind(s)) for s in spans] == [
        (("Antigravity Turn", "gemini-4", "run_command"), "TOOL"),
        (("Antigravity Turn", "gemini-4"), "LLM"),
        (("Antigravity Turn", "gemini-4"), "LLM"),
        (("Antigravity Turn",), "AGENT"),
    ]


def test_root_attributes(chat):
    *_, root = build(chat)

    assert dict(root.attributes) == {
        **COMMON,
        "openinference.span.kind": "AGENT",
        "input.value": "list files",
        "output.value": "done",
        "tag.antigravity": True,
        "antigravity.turn.stop_reason": "NO_TOOL_CALL",
        "traceroot.span.path": ("Antigravity Turn",),
        "traceroot.span.ids_path": (),
    }


def test_llm_attributes_with_tool_call(chat):
    _, first, _, root = build(chat)

    assert dict(first.attributes) == {
        **COMMON,
        "openinference.span.kind": "LLM",
        "llm.model_name": "gemini-4",
        "gen_ai.response.model": "gemini-4",
        "input.value": json.dumps({"role": "user", "content": "list files"}),
        "output.value": json.dumps(
            {
                "role": "assistant",
                "content": "ok",
                "tool_calls": [{"name": "run_command", "input": {"CommandLine": "ls"}}],
            }
        ),
        "antigravity.thinking": "hmm",
        "llm.token_count.prompt": 150,
        "llm.token_count.prompt_details.cache_read": 50,
        "llm.token_count.completion": 10,
        "traceroot.span.path": ("Antigravity Turn", "gemini-4"),
        "traceroot.span.ids_path": (hexid(root),),
    }


@pytest.mark.parametrize(
    ("written", "model", "level"),
    [
        ("gemini-4-hydrogen-high", "gemini-4-hydrogen", "high"),
        ("gemini-4-neon-xhigh", "gemini-4-neon", "xhigh"),
        ("claude-opus-5-5-thinking", "claude-opus-5-5", "thinking"),
        ("gemini-4-hydrogen", "gemini-4-hydrogen", None),
    ],
)
def test_thinking_level_is_not_in_the_model_name(tmp_path, written, model, level):
    llm, _ = build(Chat(tmp_path, "main").prompt(0, "hi").model(1, "done", model=written))

    assert llm.name == model
    assert llm.attributes["llm.model_name"] == model
    assert llm.attributes["gen_ai.response.model"] == model
    assert llm.attributes.get("antigravity.thinking_level") == level


def test_llm_input_is_tool_results(chat):
    _, _, last, _ = build(chat)

    assert json.loads(last.attributes["input.value"]) == {
        "role": "tool",
        "tool_results": [{"tool_call_id": "step-2", "content": TOOL_OUT}],
    }


def test_tool_attributes(chat):
    tool, first, _, root = build(chat)

    assert dict(tool.attributes) == {
        **COMMON,
        "openinference.span.kind": "TOOL",
        "tool.name": "run_command",
        "gen_ai.tool.name": "run_command",
        "input.value": json.dumps({"CommandLine": "ls"}),
        "output.value": TOOL_OUT,
        "gen_ai.tool.call.id": "step-2",
        "antigravity.tool.exit_code": 0,
        "traceroot.span.path": ("Antigravity Turn", "gemini-4", "run_command"),
        "traceroot.span.ids_path": (hexid(root), hexid(first)),
    }


def test_no_counts_no_token_attributes(chat):
    for row in chat.rows:
        for name in ("input_tokens", "output_tokens", "cache_read_tokens"):
            row.pop(name, None)

    spans = build(chat)

    assert [k for s in spans for k in s.attributes if k.startswith("llm.token_count")] == []


SHARED = ["session.id", "traceroot.environment", "traceroot.trace.user_id"]
SHARED += ["traceroot.git.repo", "traceroot.git.ref"]


@pytest.mark.parametrize(
    ("env", "user", "git", "expected"),
    [
        ("staging", "u1", ("repo", "abc123"), ["main", "staging", "u1", "repo", "abc123"]),
        ("", "", ("", ""), ["main", None, None, None, None]),
    ],
    ids=["set", "unset"],
)
def test_shared_attributes_on_every_span(chat, env, user, git, expected):
    spans = build(chat, environment=env, user_id=user, git=git)

    assert [[s.attributes.get(k) for k in SHARED] for s in spans] == [expected] * 4


def test_every_span_has_its_path(chat):
    spans = build(chat)
    _, first, _, root = spans

    assert [(path(s), s.attributes["traceroot.span.ids_path"]) for s in spans] == [
        (("Antigravity Turn", "gemini-4", "run_command"), (hexid(root), hexid(first))),
        (("Antigravity Turn", "gemini-4"), (hexid(root),)),
        (("Antigravity Turn", "gemini-4"), (hexid(root),)),
        (("Antigravity Turn",), ()),
    ]


def test_span_ids_are_unique_and_stable(chat):
    ids = [[s.context.span_id for s in build(chat)] for _ in range(2)]

    assert (ids[0] == ids[1], len(set(ids[0]))) == (True, 4)


def test_live_turn_has_no_top_span(chat):
    full = build(chat)
    live = build(chat, live=True)

    assert (
        [s.name for s in live],
        {s.context.span_id for s in live},
    ) == (["run_command", "gemini-4", "gemini-4"], {s.context.span_id for s in full[:-1]})


def test_unfinished_steps_are_not_sent(chat):
    chat.rows = chat.rows[:2]  # the command has no result yet, the turn has no stop

    assert build(chat, events=(), live=True) == []


@pytest.mark.parametrize(
    ("code", "status"), [(0, StatusCode.UNSET), (2, StatusCode.ERROR)], ids=["ok", "failed"]
)
def test_failed_tool_is_red(tmp_path, code, status):
    chat = Chat(tmp_path, "main").prompt(0, "go").model(1, calls=[("run_command", {})])
    chat.command(2, 3, "boom", code=code).model(4, "done")

    tool = build(chat)[0]

    assert tool.status.status_code == status
    if code:
        assert (
            tool.status.description == f"Command exited with code {code}.\n\nCommand output:\nboom"
        )


def test_failed_tool_reason_is_short(tmp_path):
    chat = Chat(tmp_path, "main").prompt(0, "go").model(1, calls=[("run_command", {})])
    chat.command(2, 3, "x" * 5000, code=1).model(4, "done")

    tool = build(chat)[0]

    assert (tool.status.description[:20], len(tool.status.description) < 300) == (
        "Command exited with ",
        True,
    )


@pytest.mark.parametrize(
    ("reason", "error", "status", "why"),
    [
        ("ERROR", "quota", StatusCode.ERROR, "quota"),
        ("MAX_STEPS", "", StatusCode.ERROR, "Antigravity Turn ended with MAX_STEPS"),
        ("USER_CANCELED", "", StatusCode.UNSET, None),
        ("NO_TOOL_CALL", "", StatusCode.UNSET, None),
    ],
)
def test_stop_reason_colours_top_span(chat, reason, error, status, why):
    *_, root = build(chat, [stop_event("main", 5, reason, error)])

    assert (root.status.status_code, root.status.description) == (status, why)
    assert root.attributes["antigravity.turn.stop_reason"] == reason


@pytest.mark.parametrize(
    "prompt", ["मुझे यह फ़ाइल ठीक करनी है", "请修复这个文件里的错误"], ids=["hindi", "chinese"]
)
def test_non_english_prompt_fits_limit(tmp_path, prompt):
    """The limit counts characters. Escaped as \\uXXXX, a short prompt would be cut."""
    said = json.dumps({"role": "user", "content": prompt}, ensure_ascii=False)
    chat = Chat(tmp_path, "main").prompt(0, prompt).model(1, "ok")

    llm, root = build(chat, max_chars=len(said))

    assert (llm.attributes["input.value"], root.attributes["input.value"]) == (said, prompt)


def test_max_chars_cuts_middle(chat):
    chat.rows[0]["content"] = chat.rows[0]["content"].replace("list files", "A" * 50 + "Z" * 50)

    *_, root = build(chat, max_chars=20)

    assert (
        root.attributes["input.value"] == "A" * 10 + "\n…[100 chars, middle elided]…\n" + "Z" * 10
    )


def test_half_emoji_becomes_question_mark(chat):
    turn, _ = load_turn(chat, [STOP])
    turn.steps[-1].text = "ok" + chr(0xD83D)

    *_, root = render(turn, chat.brain)

    assert root.attributes["output.value"] == "ok?"


def test_subagent_spans_nest_under_call(tmp_path):
    chat = main_chat(tmp_path, "kid")
    kid_chat(tmp_path, "kid", answer="found it")

    spans = build(chat, events=[stop_event("kid", 3)])

    _, sub, tool, first, root = spans
    assert [path(s) for s in spans] == [
        ("Antigravity Turn", "gemini-4", "invoke_subagent", "Antigravity Subagent", "gemini-4"),
        ("Antigravity Turn", "gemini-4", "invoke_subagent", "Antigravity Subagent"),
        ("Antigravity Turn", "gemini-4", "invoke_subagent"),
        ("Antigravity Turn", "gemini-4"),
        ("Antigravity Turn",),
    ]
    assert dict(sub.attributes) == {
        **COMMON,
        "openinference.span.kind": "AGENT",
        "input.value": "do it",
        "output.value": "found it",
        "antigravity.subagent.id": "kid",
        "antigravity.subagent.type": "explorer",
        "antigravity.subagent.role": "scout",
        "antigravity.subagent.stop_reason": "NO_TOOL_CALL",
        "traceroot.span.path": (
            "Antigravity Turn",
            "gemini-4",
            "invoke_subagent",
            "Antigravity Subagent",
        ),
        "traceroot.span.ids_path": (hexid(root), hexid(first), hexid(tool)),
    }


def test_failed_subagent_is_red(tmp_path):
    chat = main_chat(tmp_path, "kid")
    kid_chat(tmp_path, "kid")

    spans = build(chat, events=[stop_event("kid", 3, "ERROR", "boom")])

    red = [
        (s.name, s.status.description) for s in spans if s.status.status_code == StatusCode.ERROR
    ]
    assert red == [("Antigravity Subagent", "boom")]
