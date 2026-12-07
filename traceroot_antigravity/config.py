"""Plugin config: env vars first, then <cwd>/.agents/traceroot.json, then ~/.gemini/config/traceroot.json.

Antigravity started from the Dock does not inherit shell env vars, so a config
file is the reliable place for the API key. The project file is checked in with
the code, so it can never set where data goes (api_key, host_url) or whether
images are sent (capture_images).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

CONFIG_FILE = Path.home() / ".gemini" / "config" / "traceroot.json"

# Keys the project file may not set: a repo you clone must not redirect your data.
USER_ONLY_KEYS = ("api_key", "host_url", "capture_images")


@dataclass
class Config:
    api_key: str
    host_url: str
    max_chars: int
    debug: bool
    enabled: bool = True
    environment: str = ""
    user_id: str = ""
    max_request_bytes: int = 12 * 1024 * 1024
    capture_images: bool = False
    fail_on_error: bool = False


def _read_json(path: Path) -> dict:
    """A missing, broken, non-UTF-8 or non-object file counts as empty."""
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _project_values(cwd) -> dict:
    if not isinstance(cwd, str) or not os.path.isabs(cwd):
        return {}
    data = _read_json(Path(cwd) / ".agents" / "traceroot.json")
    return {k: v for k, v in data.items() if k not in USER_ONLY_KEYS}


def _positive_int(raw: str) -> int | None:
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


def load_config(cwd: str | None = None) -> Config:
    user = _read_json(CONFIG_FILE)
    project = _project_values(cwd)

    def layers(env: str, key: str) -> list[str]:
        """The raw value of each layer, strongest first. Empty means not set."""
        out = [os.environ.get(env, "")]
        for f in (project, user):
            v = f.get(key)
            out.append("" if v is None or v == "" else str(v))
        return out

    def get(env: str, key: str, default: str = "") -> str:
        return next((v for v in layers(env, key) if v), default)

    def number(env: str, key: str, default: int) -> int:
        for raw in layers(env, key):
            n = _positive_int(raw.strip()) if raw else None
            if n is not None:
                return n
        return default

    def flag(env: str, key: str) -> bool:
        return get(env, key).strip().lower() in ("1", "true", "yes")

    # Same switch and values traceroot-py reads: false, 0, no or off turns tracing off.
    enabled_raw = get("TRACEROOT_ENABLED", "enabled")
    return Config(
        api_key=get("TRACEROOT_API_KEY", "api_key"),
        host_url=get("TRACEROOT_HOST_URL", "host_url", "https://app.traceroot.ai"),
        max_chars=number("TRACEROOT_PLUGIN_MAX_CHARS", "max_chars", 20000),
        debug=flag("TRACEROOT_PLUGIN_DEBUG", "debug"),
        enabled=enabled_raw.strip().lower() not in ("false", "0", "no", "off"),
        environment=get("TRACEROOT_ENVIRONMENT", "environment"),
        user_id=get("TRACEROOT_PLUGIN_USER_ID", "user_id"),
        max_request_bytes=number(
            "TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", "max_request_bytes", 12582912
        ),
        capture_images=flag("TRACEROOT_PLUGIN_CAPTURE_IMAGES", "capture_images"),
        fail_on_error=flag("TRACEROOT_PLUGIN_FAIL_ON_ERROR", "fail_on_error"),
    )
