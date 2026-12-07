"""Build one turn's spans on a private provider and collect them for export.

traceroot.flush() reports nothing back, so a send that failed looked like one
that worked and the turn was gone. Here the spans are collected instead, and
the caller posts them with an exporter whose result it can read.

Span and trace ids come from a seed (conversation id + turn key) and a label per
span, so resending the same turn writes the same ids and the server keeps one copy.
A span that is never ended is not collected: that is how unfinished steps are held back.

The span-path attributes match what TracerootSpanProcessor stamps: the backend
uses them to place each span in the tree.
"""

from __future__ import annotations

import hashlib

from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.id_generator import IdGenerator
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

# The OTLP server takes at most this many spans in one request.
SPANS_PER_REQUEST = 1024

# UNSET means no limit. A limit left out would be the SDK's own, 128 attributes per span.
_NO_LIMITS = SpanLimits(
    max_attributes=SpanLimits.UNSET,
    max_events=SpanLimits.UNSET,
    max_links=SpanLimits.UNSET,
    max_span_attributes=SpanLimits.UNSET,
    max_event_attributes=SpanLimits.UNSET,
    max_link_attributes=SpanLimits.UNSET,
    max_attribute_length=SpanLimits.UNSET,
    max_span_attribute_length=SpanLimits.UNSET,
)


class SeededIds(IdGenerator):
    """Same seed, same label -> same id, whatever order the spans are built in."""

    def __init__(self, seed: str):
        self._seed = seed
        self._label: str | None = None

    def _id(self, label: str, nbytes: int) -> int:
        digest = hashlib.sha256(f"{self._seed}:{label}".encode()).digest()
        return int.from_bytes(digest[:nbytes], "big") or 1  # 0 is the invalid id

    def label(self, name: str) -> None:
        """Name the next span. Call it right before each span is started."""
        self._label = name

    def generate_trace_id(self) -> int:
        return self._id("trace", 16)

    def generate_span_id(self) -> int:
        if self._label is None:
            raise ValueError("start every span right after ids.label(name)")
        label, self._label = self._label, None
        return self._id(label, 8)


class _Collect(SpanProcessor):
    def __init__(self, git: tuple):
        self.spans: list[ReadableSpan] = []
        self._git = git
        self._paths: dict[int, tuple[list, list]] = {}

    def on_start(self, span, parent_context=None) -> None:
        path, ids = [], []
        if span.parent:
            pid = span.parent.span_id
            path, ids = self._paths.get(pid, ([], []))
            ids = ids + [format(pid, "016x")]
        path = path + [span.name]
        self._paths[span.context.span_id] = (path, ids)
        span.set_attribute("traceroot.span.path", path)
        span.set_attribute("traceroot.span.ids_path", ids)
        for name, value in zip(("repo", "ref"), self._git):
            if value:
                span.set_attribute(f"traceroot.git.{name}", value)

    def on_end(self, span: ReadableSpan) -> None:
        self.spans.append(span)


def collect_spans(seed: str, git: tuple, build) -> list[ReadableSpan]:
    """Run build(tracer, label) and return the spans it ended, in end order.

    build calls label(name) before it starts each span; the span id comes from that name.
    """
    col = _Collect(git)
    ids = SeededIds(seed)
    provider = TracerProvider(
        sampler=ALWAYS_ON, span_limits=_NO_LIMITS, id_generator=ids, shutdown_on_exit=False
    )
    provider.add_span_processor(col)
    build(provider.get_tracer("traceroot.antigravity"), ids.label)
    return col.spans


def split(spans: list[ReadableSpan], max_bytes: int) -> list[list[ReadableSpan]]:
    """Cut spans, in order, into requests of at most max_bytes and SPANS_PER_REQUEST spans.

    A single span over max_bytes goes alone: it cannot be cut, so the server decides.
    """
    parts: list[list[ReadableSpan]] = []
    part: list[ReadableSpan] = []
    size = 0
    for span in spans:
        n = encode_spans([span]).ByteSize()
        if part and (size + n > max_bytes or len(part) >= SPANS_PER_REQUEST):
            parts.append(part)
            part, size = [], 0
        part.append(span)
        size += n
    if part:
        parts.append(part)
    return parts
