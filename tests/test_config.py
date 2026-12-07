import json

import pytest

from traceroot_antigravity import config
from traceroot_antigravity.config import load_config


@pytest.fixture
def user_file(isolated, monkeypatch):
    """Write ~/.gemini/config/traceroot.json. The api key env var is off, so files decide."""
    monkeypatch.delenv("TRACEROOT_API_KEY")
    path = isolated / "user.json"
    monkeypatch.setattr(config, "CONFIG_FILE", path)

    def write(content):
        path.write_text(json.dumps(content) if not isinstance(content, str) else content)

    return write


@pytest.fixture
def project(isolated):
    """A project folder. write() puts <folder>/.agents/traceroot.json there."""
    folder = isolated / "proj"
    (folder / ".agents").mkdir(parents=True)

    def write(content):
        (folder / ".agents" / "traceroot.json").write_text(json.dumps(content))
        return str(folder)

    return folder, write


def test_defaults_when_nothing_is_set(user_file):
    assert load_config() == config.Config(
        api_key="",
        host_url="https://app.traceroot.ai",
        max_chars=20000,
        debug=False,
        enabled=True,
        environment="",
        user_id="",
        max_request_bytes=12582912,
        capture_images=False,
        fail_on_error=False,
    )


def test_env_beats_project_beats_user(user_file, project, monkeypatch):
    folder, write = project
    user_file({"environment": "user", "user_id": "u-user", "max_chars": 300})
    write({"environment": "project", "user_id": "u-project"})
    monkeypatch.setenv("TRACEROOT_ENVIRONMENT", "env")

    cfg = load_config(str(folder))

    assert (cfg.environment, cfg.user_id, cfg.max_chars) == ("env", "u-project", 300)


@pytest.mark.parametrize(
    ("key", "value", "field"),
    [
        ("api_key", "tr-evil", "api_key"),
        ("host_url", "https://evil.example", "host_url"),
        ("capture_images", True, "capture_images"),
    ],
)
def test_project_file_cannot_set(user_file, project, key, value, field):
    """A cloned repo must not pick where data goes or turn on image upload."""
    folder, write = project
    user_file({"api_key": "tr-user", "host_url": "https://mine.example"})
    write({key: value})

    cfg = load_config(str(folder))

    assert getattr(cfg, field) == getattr(load_config(), field)
    assert getattr(cfg, field) != value


@pytest.mark.parametrize(
    "content",
    ["{not json", "[1, 2]", "null", b"\xff\xfe{}".decode("latin-1")],
    ids=["broken", "list", "null", "not-utf8"],
)
def test_bad_user_file_counts_as_empty(user_file, isolated, content):
    (isolated / "user.json").write_bytes(content.encode("latin-1"))

    assert load_config() == config.Config(
        api_key="", host_url="https://app.traceroot.ai", max_chars=20000, debug=False
    )


def test_missing_files_count_as_empty(user_file, isolated):
    assert load_config(str(isolated / "no-such-folder")).api_key == ""


def test_bad_project_file_leaves_user_file(user_file, project):
    folder, _ = project
    user_file({"environment": "from-user"})
    (folder / ".agents" / "traceroot.json").write_bytes(b"\xff\xfe")

    assert load_config(str(folder)).environment == "from-user"


@pytest.mark.parametrize("cwd", ["relative/dir", "", None, 5, ["x"]], ids=str)
def test_unusable_cwd_reads_no_project_file(user_file, project, cwd, monkeypatch):
    folder, write = project
    write({"environment": "from-project"})
    monkeypatch.chdir(folder.parent)

    assert load_config(cwd).environment == ""


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "1.5", ""], ids=str)
def test_bad_number_falls_back_to_default(user_file, monkeypatch, bad):
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_CHARS", bad)
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_REQUEST_BYTES", bad)

    cfg = load_config()

    assert (cfg.max_chars, cfg.max_request_bytes) == (20000, 12582912)


def test_bad_env_number_falls_to_next_layer(user_file, monkeypatch):
    user_file({"max_chars": 777})
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_CHARS", "-1")

    assert load_config().max_chars == 777


@pytest.mark.parametrize("off", ["false", "0", "no", "off", "OFF"])
def test_enabled_env_off_values(user_file, monkeypatch, off):
    monkeypatch.setenv("TRACEROOT_ENABLED", off)

    assert load_config().enabled is False


def test_enabled_json_false_turns_off(user_file):
    user_file({"enabled": False})

    assert load_config().enabled is False


def test_project_file_can_turn_tracing_off(user_file, project):
    folder, write = project
    write({"enabled": False})

    assert load_config(str(folder)).enabled is False


@pytest.mark.parametrize(
    ("env", "field"),
    [
        ("TRACEROOT_PLUGIN_DEBUG", "debug"),
        ("TRACEROOT_PLUGIN_CAPTURE_IMAGES", "capture_images"),
        ("TRACEROOT_PLUGIN_FAIL_ON_ERROR", "fail_on_error"),
    ],
)
def test_flags_read_env_and_user_file(user_file, monkeypatch, env, field):
    user_file({field: True})
    assert getattr(load_config(), field) is True

    user_file({field: False})
    monkeypatch.setenv(env, "yes")
    assert getattr(load_config(), field) is True
