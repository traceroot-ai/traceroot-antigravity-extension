"""Build the backdated span tree for one Antigravity turn.

Tree:
  AGENT "Antigravity Turn"     input = user prompt, output = final answer
    LLM  <model>               one per model row in the transcript
      TOOL <tool_name>         one per tool call, nested under its LLM step
        AGENT "Antigravity Subagent"   one per run of a subagent the call started

Structure, text, times and token counts come from the transcript (transcript.py).

A turn that still runs is built the same way, but its top span and unfinished steps are
left open. Open spans are never sent, and the finished ones keep their ids when the whole
turn is sent later.
"""

from __future__ import annotations

import re
from pathlib import Path

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from .images import MAX_SPAN_BYTES, is_image, load_images
from .text import TOKEN_ATTRS, middle_truncate
from .transcript import Turn, is_failed

SDK_NAME = "traceroot-antigravity-extension"
SDK_VERSION = "0.1.0"  # keep in sync with plugin.json

OI: dict[str, str] = {
    "KIND": "openinference.span.kind",
    "INPUT": "input.value",
    "OUTPUT": "output.value",
    "MODEL": "llm.model_name",
    "GEN_MODEL": "gen_ai.response.model",
    "TOOL_NAME": "tool.name",
    "GEN_TOOL": "gen_ai.tool.name",
    "TOOL_CALL_ID": "gen_ai.tool.call.id",
    "SESSION": "session.id",
}
_REASON_CHARS = 200
# Antigravity adds the thinking level to the model name: "gemini-4-hydrogen-high".
_LEVEL_RE = re.compile(r"(.+)-(low|medium|high|xhigh|thinking)", re.IGNORECASE)


def _span_text(s, max_chars: int) -> str:
    """Cut s to size. Half an emoji becomes "?", or the exporter drops the whole text."""
    return middle_truncate(s, max_chars).encode(errors="replace").decode()


def _split_level(model: str) -> tuple[str, str]:
    """The model name and its thinking level. traceroot has prices for the plain name only."""
    m = _LEVEL_RE.fullmatch(model)
    return (m[1], m[2]) if m else (model, "")


class TurnSpans:
    """Everything the spans of one trace share."""

    def __init__(self, tracer, label, session_id: str, model: str, brain: Path, settings: dict):
        self.tracer, self.label = tracer, label
        self.session_id, self.model, self.brain = session_id, model, brain
        self.max_chars: int = settings["max_chars"]
        self.capture_images: bool = settings["capture_images"]
        self.common = {
            OI["SESSION"]: session_id,
            # Tells the backend which client sent the span.
            "traceroot.sdk.name": SDK_NAME,
            "traceroot.sdk.version": SDK_VERSION,
        }
        if settings["environment"]:
            self.common["traceroot.environment"] = settings["environment"]
        if settings["user_id"]:
            self.common["traceroot.trace.user_id"] = settings["user_id"]

    def _text(self, s) -> str:
        return _span_text(s, self.max_chars)

    def _start(self, label: str, name: str, kind: str, start_ns: int, attrs: dict, parent=None):
        self.label(label)
        return self.tracer.start_span(
            _span_text(name, _REASON_CHARS),
            start_time=start_ns,
            context=None if parent is None else trace.set_span_in_context(parent),
            attributes={OI["KIND"]: kind, **self.common, **attrs},
        )

    def _with_notes(self, text: str, media: list[dict], where: str) -> str:
        """text, plus a note for each image that another span holds."""
        notes = [f"[image: see {where}]" for m in media if self.capture_images and is_image(m)]
        return "\n".join([text, *notes])

    def _images(self, cid: str, media: list[dict], room: int) -> list[str]:
        return load_images(media, self.brain / cid, room) if self.capture_images else []

    def _input(self, cid: str, results: list[dict], inputs: list[dict]) -> str:
        """What the model got for one step: the tool results before it, prompts and messages."""
        messages: list[dict] = [{"role": "tool", "tool_results": results}] if results else []
        room, found = MAX_SPAN_BYTES, False
        for said in inputs:
            images = self._images(cid, said["media"], room)
            room -= sum(map(len, images))
            found = found or bool(images)
            text = said["text"]
            if images:  # cut the text first, so an image is never cut
                text = "\n".join([middle_truncate(text, self.max_chars), *images])
            messages.append({"role": said["role"], "content": text})
        if not messages:
            return ""
        value = messages[0] if len(messages) == 1 else messages
        return self._text(value) if not found else _span_text(value, MAX_SPAN_BYTES * 2)

    def build(self, turn: Turn, live: bool = False, parent=None, about: dict | None = None) -> int:
        """Build one turn's tree and return its end time.

        For a subagent's run, parent is its TOOL span and about the attributes that name it.
        """
        cid = turn.conversation_id
        said = [
            self._with_notes(
                p["text"], p["media"], "a later model call" if i else "first model call"
            )
            for i, p in enumerate(turn.prompts)
        ]
        kind = "turn" if about is None else "subagent"
        attrs = {OI["INPUT"]: self._text("\n\n".join(said)), **(about or {"tag.antigravity": True})}
        if turn.reason:
            attrs[f"antigravity.{kind}.stop_reason"] = turn.reason
        answer = next((s.text for s in reversed(turn.steps) if s.text), "")
        if answer:
            attrs[OI["OUTPUT"]] = self._text(answer)
        name = f"Antigravity {kind.capitalize()}"
        root = self._start(f"{cid}:turn:{turn.key}", name, "AGENT", turn.start_ns, attrs, parent)

        end_ns = max(turn.start_ns, turn.stop_ns, turn.last_ns)
        results: list[dict] = []
        for step in turn.steps:
            model, level = _split_level(step.model or self.model)
            output = step.text
            if step.tool_calls:
                calls = [{"name": c["name"], "input": c["input"]} for c in step.tool_calls]
                output = {"role": "assistant", "content": step.text, "tool_calls": calls}
            # A row without counts gets none, so traceroot estimates them from the text.
            attrs = {
                OI["MODEL"]: model,
                OI["GEN_MODEL"]: model,
                OI["OUTPUT"]: self._text(output),
                **{attr: step.usage[k] for k, attr in TOKEN_ATTRS.items() if k in step.usage},
            }
            if step_input := self._input(cid, results, step.inputs):
                attrs[OI["INPUT"]] = step_input
            if level:
                attrs["antigravity.thinking_level"] = level
            if step.thinking:
                attrs["antigravity.thinking"] = self._text(step.thinking)
            llm = self._start(f"{cid}:{step.index}", model, "LLM", step.start_ns, attrs, root)
            results = []
            for call in step.tool_calls:
                end_ns = max(end_ns, self._tool(cid, call, llm, live))
                content = self._with_notes(
                    self._text(call["output"]), call["media"], f"tool call {call['id']}"
                )
                results.append({"tool_call_id": call["id"], "content": content})
            # A step cut short still covers the calls that did finish.
            step_end = step.end_ns or max([step.start_ns, *(c["end_ns"] for c in step.tool_calls)])
            if step.end_ns or not live:
                llm.end(end_time=max(step_end, step.start_ns))
            end_ns = max(end_ns, step_end)

        if is_failed(turn):
            reason = turn.stop_error or turn.error or f"{name} ended with {turn.reason}"
            root.set_status(Status(StatusCode.ERROR, _span_text(reason, _REASON_CHARS)))
        # A live turn's top span stays open. A subagent that is done inside it does not.
        if not live or (parent is not None and turn.ended):
            root.end(end_time=end_ns)
        return end_ns

    def _tool(self, cid: str, call: dict, llm, live: bool) -> int:
        output = self._text(call["output"])
        images = self._images(cid, call["media"], MAX_SPAN_BYTES)
        attrs = {
            OI["TOOL_NAME"]: call["name"],
            OI["GEN_TOOL"]: call["name"],
            OI["INPUT"]: self._text(call["input"]),
            OI["OUTPUT"]: "\n".join([output, *images]),
            OI["TOOL_CALL_ID"]: call["id"],
        }
        if call["exit_code"] is not None:
            attrs["antigravity.tool.exit_code"] = call["exit_code"]
        span = self._start(
            f"{cid}:{call['step']}", call["name"], "TOOL", call["start_ns"], attrs, llm
        )
        if call["failed"]:
            span.set_status(Status(StatusCode.ERROR, _span_text(output, _REASON_CHARS)))
        end_ns = call["end_ns"]
        args = call["input"] if isinstance(call["input"], dict) else {}
        for run in call["subagents"]:
            about = {"antigravity.subagent.id": run.conversation_id}
            for attr, arg in (("type", "TypeName"), ("role", "Role")):
                if isinstance(args.get(arg), str):
                    about[f"antigravity.subagent.{attr}"] = self._text(args[arg])
            end_ns = max(end_ns, self.build(run, live, span, about))
        if call["done"] or not live:
            span.end(end_time=end_ns)
        return end_ns
