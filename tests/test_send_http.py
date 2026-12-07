"""The real OTLP exporter against a local 127.0.0.1 server: what the stop hook posts,
and how the server's answer decides whether a turn stays pending."""

import gzip
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from chat import BASE_S, Chat
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from traceroot_antigravity import debug, emit, state

ROOT = Path(__file__).resolve().parents[1]
KEY = "sk-secret-0123456789"


@pytest.fixture(autouse=True)
def quiet_send(isolated, monkeypatch):
    """A short send timeout: the exporter then gives up at once instead of backing off."""
    monkeypatch.setattr(emit, "_SEND_TIMEOUT_S", 0.3)
    monkeypatch.setattr(debug, "failed", False)  # a failed send flags it for the whole process
    monkeypatch.setenv("TRACEROOT_API_KEY", KEY)


@pytest.fixture
def server(monkeypatch):
    """A stand-in for traceroot. `status` is its answer. `got` holds each post it took."""
    got: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        status = 200

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            req = ExportTraceServiceRequest()
            req.ParseFromString(gzip.decompress(body))
            names = [s.name for rs in req.resource_spans for ss in rs.scope_spans for s in ss.spans]
            got.append({"path": self.path, "auth": self.headers["Authorization"], "names": names})
            self.send_response(Handler.status)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv("TRACEROOT_HOST_URL", f"http://127.0.0.1:{srv.server_port}/")
    yield Handler, got
    srv.shutdown()
    srv.server_close()


def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def finish_turn(tmp_path) -> None:
    """One answered turn, then its Stop. It is ten seconds old, because old turns are not sent."""
    t0 = int(time.time()) - 10 - BASE_S
    chat = Chat(tmp_path / "brain", "c1")
    chat.prompt(t0, "hi").model(t0 + 1, "hello")
    chat.write()
    emit.dispatch(chat.payload("SessionStart"))
    emit.dispatch(chat.stop_hook())


def pending_chats() -> list:
    return [r["conversation_id"] for r in state.list_pending()]


@pytest.mark.parametrize("status", [200, 204], ids=["ok", "no-content"])
def test_accepted_post_clears_pending(server, tmp_path, status):
    handler, got = server
    handler.status = status

    finish_turn(tmp_path)

    assert (got, pending_chats()) == (
        [
            {
                "path": "/api/v1/public/traces",
                "auth": f"Bearer {KEY}",
                "names": ["gemini-4", "Antigravity Turn"],
            }
        ],
        [],
    )


def run_worker() -> None:
    """One pass of the worker in a process of its own, as the hook starts it."""
    script = (
        "import sys; from pathlib import Path; from traceroot_antigravity import emit, state;"
        "state.STATE_ROOT = Path(sys.argv[1]); emit._wait = lambda *a: sys.exit();"
        "emit.run_recovery()"
    )
    args = [sys.executable, "-c", script, str(state.STATE_ROOT)]
    subprocess.run(args, cwd=ROOT, check=True, timeout=20)


def test_next_worker_process_skips_sent_steps(server, tmp_path):
    """OpenTelemetry puts a random id in every process. It must not make a step look new."""
    _, got = server
    t0 = int(time.time()) - 10 - BASE_S
    chat = Chat(tmp_path / "brain", "c1").prompt(t0, "hi")
    chat.model(t0 + 1, calls=[("run_command", {})]).command(t0 + 2, t0 + 3)
    chat.write()
    emit.dispatch(chat.payload("SessionStart"))

    run_worker()
    run_worker()

    assert [post["names"] for post in got] == [["run_command", "gemini-4"]]


@pytest.fixture(params=["", "_TRACES"], ids=["all-signals", "traces"])
def app_client_cert(request, monkeypatch):
    """The user's own app sends its telemetry with a client certificate. It is not ours to use."""
    monkeypatch.setenv(f"OTEL_EXPORTER_OTLP{request.param}_CLIENT_CERTIFICATE", "/nope/app.pem")


def test_stop_ignores_app_certificate(server, app_client_cert, tmp_path):
    _, got = server

    finish_turn(tmp_path)

    assert (len(got), pending_chats()) == (1, [])


def test_worker_ignores_app_certificate(server, tmp_path, monkeypatch):
    handler, got = server
    handler.status = 500
    finish_turn(tmp_path)
    handler.status = 200
    got.clear()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE", "/nope/app.pem")

    run_worker()

    assert (len(got), pending_chats()) == (1, [])


@pytest.mark.parametrize("status", [400, 401, 429, 500, 503], ids=str)
def test_rejected_post_keeps_turn_pending(server, tmp_path, status):
    handler, got = server
    handler.status = status

    finish_turn(tmp_path)

    assert (len(got) >= 1, pending_chats()) == (True, ["c1"])


def test_refused_connection_keeps_turn_pending(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEROOT_HOST_URL", f"http://127.0.0.1:{closed_port()}")

    finish_turn(tmp_path)

    assert pending_chats() == ["c1"]


@pytest.mark.parametrize("status", [200, 500, "refused"], ids=["accepted", "error", "refused"])
def test_api_key_stays_out_of_debug_log(server, tmp_path, monkeypatch, status):
    handler, _ = server
    if status == "refused":
        monkeypatch.setenv("TRACEROOT_HOST_URL", f"http://127.0.0.1:{closed_port()}")
    else:
        handler.status = status
    monkeypatch.setenv("TRACEROOT_PLUGIN_DEBUG", "1")

    finish_turn(tmp_path)

    lines = (state.STATE_ROOT / "debug.log").read_text().splitlines()
    assert lines
    assert [line for line in lines if KEY in line] == []
