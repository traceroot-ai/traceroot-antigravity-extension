import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_plugin_version_matches_everywhere():
    from traceroot_antigravity.spans import SDK_VERSION

    plugin = json.loads((ROOT / "plugin.json").read_text())["version"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    locked = next(p for p in lock if p["name"] == "traceroot-antigravity-extension")["version"]

    assert plugin == SDK_VERSION
    assert project == plugin
    assert locked == plugin
