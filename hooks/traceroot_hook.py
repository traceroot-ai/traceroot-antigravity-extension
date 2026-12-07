#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["traceroot>=0.1.11"]
# ///
"""Antigravity hook entry point. Reads the hook JSON on stdin, prints the reply JSON.

Always prints {} and exits 0, so tracing never blocks Antigravity. The one exception
is the fail_on_error setting: a problem the hook survived then exits 1.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _exit_code(cwd) -> int:
    try:
        from traceroot_antigravity import debug
        from traceroot_antigravity.config import load_config

        if debug.failed and load_config(cwd if isinstance(cwd, str) else None).fail_on_error:
            return 1
    except Exception:
        pass
    return 0


def main() -> int:
    if sys.argv[1:] == ["--recover"]:
        try:
            from traceroot_antigravity.emit import run_recovery

            run_recovery()
        except Exception:
            try:
                from traceroot_antigravity.debug import debug_exc

                debug_exc("recovery failed")
            except Exception:
                pass
        return _exit_code(None)
    try:
        raw = sys.stdin.buffer.read()
    except Exception:
        raw = b""
    # The stop command runs uv first, which reads stdin. Empty stdin here means that
    # run already failed on purpose, so say so with the exit code and print nothing.
    if "--fallback" in sys.argv[1:] and not raw.strip():
        return 1
    cwd = None
    try:
        payload = json.loads(raw.decode("utf-8", errors="replace")) if raw.strip() else None
    except ValueError:
        payload = None  # garbage in: not a problem of ours, nothing to record
    try:
        if isinstance(payload, dict):
            cwd = payload.get("cwd")
            from traceroot_antigravity import emit

            emit.dispatch(payload)
    except Exception:
        try:
            from traceroot_antigravity.debug import debug_exc

            debug_exc("hook failed")
        except Exception:
            pass
    sys.stdout.write("{}")
    sys.stdout.flush()
    return _exit_code(cwd)


if __name__ == "__main__":
    code = main()
    # Skip atexit handlers: a send that timed out still runs on a daemon thread,
    # and Antigravity waits on this process until it exits.
    os._exit(code)
