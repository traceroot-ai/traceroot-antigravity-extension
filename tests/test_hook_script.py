import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import traceroot_antigravity
from traceroot_antigravity import debug

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "hooks" / "traceroot_hook.py"


def _run(stdin: bytes, home: Path, *args: str, flags=()) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRACEROOT_")}
    return subprocess.run(
        [sys.executable, *flags, str(HOOK), *args],
        input=stdin,
        capture_output=True,
        env={**env, "HOME": str(home)},
        timeout=30,
    )


@pytest.mark.parametrize(
    "stdin",
    [b"not json", b"[1]", b"null", b'"x"', b"\xff\xfe\x00", b"", b"   \n"],
    ids=["text", "list", "null", "string", "bytes", "empty", "blank"],
)
def test_garbage_stdin_prints_empty_object(tmp_path, stdin):
    proc = _run(stdin, tmp_path, flags=["-S"])

    assert (proc.returncode, proc.stdout) == (0, b"{}")


def test_fallback_after_failed_uv_run_exits_one_silently(tmp_path):
    proc = _run(b"", tmp_path, "--fallback", flags=["-S"])

    assert (proc.returncode, proc.stdout) == (1, b"")


def test_recording_modules_import_without_packages():
    # -S drops site-packages: this fails if a recording hook module reaches opentelemetry.
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import traceroot_antigravity.config, traceroot_antigravity.debug,"
        "traceroot_antigravity.emit, traceroot_antigravity.subagents"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code, str(ROOT)], capture_output=True, timeout=30
    )

    assert (proc.returncode, proc.stderr) == (0, b"")


@pytest.fixture
def hook(isolated, monkeypatch):
    """Run the hook script's main() in this process with a stubbed emit."""
    monkeypatch.setattr(debug, "failed", False)
    calls = []
    stub = SimpleNamespace(dispatch=lambda payload: calls.append(payload), run_recovery=None)
    monkeypatch.setitem(sys.modules, "traceroot_antigravity.emit", stub)
    monkeypatch.setattr(traceroot_antigravity, "emit", stub, raising=False)
    spec = importlib.util.spec_from_file_location("traceroot_hook_under_test", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(stdin: bytes, *argv: str):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(stdin)))
        monkeypatch.setattr(sys, "argv", ["traceroot_hook.py", *argv])
        out = io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        return module.main(), out.getvalue()

    run.calls = calls
    run.stub = stub
    return run


EVENT = {"hookEventName": "PostToolUse", "conversationId": "c1", "cwd": "/work"}


@pytest.mark.parametrize("event", ["SessionStart", "PostToolUse", "Stop"])
def test_every_event_prints_empty_object(hook, event):
    payload = {**EVENT, "hookEventName": event}

    code, out = hook(json.dumps(payload).encode())

    assert (code, out, hook.calls) == (0, "{}", [payload])


def test_non_ascii_payload_is_decoded(hook):
    payload = {**EVENT, "result": "caf\u00e9 " + chr(0x2028)}

    hook(json.dumps(payload, ensure_ascii=False).encode())

    assert hook.calls == [payload]


def test_empty_stdin_warmup_skips_dispatch(hook):
    assert hook(b"") == (0, "{}")
    assert hook.calls == []


def test_fallback_with_input_works_as_normal(hook):
    code, out = hook(json.dumps(EVENT).encode(), "--fallback")

    assert (code, out, hook.calls) == (0, "{}", [EVENT])


def test_fallback_with_empty_input_exits_one(hook):
    assert hook(b"", "--fallback") == (1, "")


def test_dispatch_error_still_exits_zero(hook):
    def boom(payload):
        raise RuntimeError("boom")

    hook.stub.dispatch = boom

    assert hook(json.dumps(EVENT).encode()) == (0, "{}")


@pytest.mark.parametrize("how", ["problem", "raise"])
def test_fail_on_error_exits_one(hook, monkeypatch, how):
    monkeypatch.setenv("TRACEROOT_PLUGIN_FAIL_ON_ERROR", "1")

    def dispatch(payload):
        if how == "raise":
            raise RuntimeError("boom")
        debug.problem("send failed")

    hook.stub.dispatch = dispatch

    assert hook(json.dumps(EVENT).encode()) == (1, "{}")


def test_problem_without_fail_on_error_exits_zero(hook):
    hook.stub.dispatch = lambda payload: debug.problem("send failed")

    assert hook(json.dumps(EVENT).encode()) == (0, "{}")


def test_fail_on_error_without_problem_exits_zero(hook, monkeypatch):
    monkeypatch.setenv("TRACEROOT_PLUGIN_FAIL_ON_ERROR", "1")

    assert hook(json.dumps(EVENT).encode()) == (0, "{}")


def test_garbage_stdin_is_not_a_problem(hook, monkeypatch):
    monkeypatch.setenv("TRACEROOT_PLUGIN_FAIL_ON_ERROR", "1")

    assert hook(b"not json") == (0, "{}")


def test_recover_runs_recovery(hook):
    ran = []
    hook.stub.run_recovery = lambda: ran.append(1)

    assert (hook(b"", "--recover"), ran) == ((0, ""), [1])


def test_hooks_json_matches_script():
    hooks = json.loads((ROOT / "hooks.json").read_text())["traceroot"]
    stop = hooks["Stop"][0]

    assert set(hooks) == {"SessionStart", "PostToolUse", "Stop"}
    assert hooks["SessionStart"][0]["command"] == "python3 ./hooks/traceroot_hook.py"
    assert hooks["PostToolUse"][0]["matcher"] == "*"
    assert stop["command"] == (
        "uv run --quiet --script ./hooks/traceroot_hook.py"
        " || python3 ./hooks/traceroot_hook.py --fallback"
    )
