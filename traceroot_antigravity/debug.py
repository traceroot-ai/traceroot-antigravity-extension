"""Opt-in debug log at STATE_ROOT/debug.log. Never raises."""

from __future__ import annotations

import time
import traceback

from . import state as _state
from .config import load_config

# Set once a problem was recorded. The hook script exits 1 when fail_on_error is on.
failed = False
# Folder of the chat at hand. Its project file can turn the log on.
project = ""


def debug_log(msg: str) -> None:
    try:
        if not load_config(project or None).debug:
            return
        _state.make_root()
        with open(_state.STATE_ROOT / "debug.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")
    except Exception:
        pass


def problem(msg: str) -> None:
    """Log a failure the hook survived, and remember it for fail_on_error."""
    global failed
    failed = True
    debug_log(msg)


def debug_exc(msg: str) -> None:
    global failed
    failed = True
    debug_log(f"{msg}\n{traceback.format_exc()}")
