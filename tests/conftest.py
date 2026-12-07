import os

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult

from traceroot_antigravity import config, debug, emit, state


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Keep state, config and API key away from the real machine."""
    for name in [n for n in os.environ if n.startswith(("TRACEROOT_", "OTEL_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(debug, "project", "")
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "nope.json")
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setattr(emit, "_SETTLE_TIMEOUT_S", 0.3)
    monkeypatch.setattr(emit, "_SETTLE_POLL_S", 0.01)
    monkeypatch.setattr(emit, "_spawn_hook", lambda *a, **k: None)  # no worker, no uv
    return tmp_path


class FakeExporter:
    """Stands in for the OTLP exporter: same export() result type, no network.

    get_finished_spans() holds only what the "server" accepted. Set `answer` to
    FAILURE (server error or offline), or `raises` to an exception, to fail sends.
    """

    def __init__(self):
        self.answer = SpanExportResult.SUCCESS
        self.raises: Exception | None = None
        self.accepted: list = []
        self.attempts: list[list] = []  # every batch posted, accepted or not
        self.open = 0

    def build(self, cfg, timeout_s):
        self.open += 1
        return self

    def export(self, spans):
        self.attempts.append(list(spans))
        if self.raises:
            raise self.raises
        if self.answer == SpanExportResult.SUCCESS:
            self.accepted.extend(spans)
        return self.answer

    def shutdown(self):
        self.open -= 1

    def get_finished_spans(self):
        return tuple(self.accepted)


@pytest.fixture
def exporter(isolated, monkeypatch):
    """Send spans to memory instead of traceroot. traceroot is never imported."""
    exp = FakeExporter()
    monkeypatch.setattr(emit, "_exporter", exp.build)
    return exp
