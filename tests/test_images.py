import base64
import json

import pytest
from chat import Chat
from test_spans import STOP, render
from test_subagents import load_turn

from traceroot_antigravity.images import (
    IMAGE_TOO_LARGE,
    MAX_IMAGE_BYTES,
    MAX_SPAN_BYTES,
    SPAN_TOO_LARGE,
    load_images,
)

MIB = 1024 * 1024
PNG = b"\x89PNG\r\n\x1a\n-pixels-"


def url(data=PNG, mime="image/png"):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def media(uri, mime="image/png"):
    return {"mime": mime, "uri": str(uri)}


def big_file(path, size):
    """A sparse file, so a 5 MiB test image costs no disk."""
    with open(path, "wb") as fh:
        fh.truncate(size)
    return path


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "brain" / "main"
    folder.mkdir(parents=True)
    return folder


@pytest.mark.parametrize("mime", ["image/png", "image/jpeg", "image/gif", "image/webp"])
def test_image_types_are_sent_whole(folder, mime):
    (folder / "pic").write_bytes(PNG)

    assert load_images([media(folder / "pic", mime)], folder, MAX_SPAN_BYTES) == [url(mime=mime)]


@pytest.mark.parametrize("form", ["path", "file-url", "localhost-url"])
def test_uri_forms_inside_folder(folder, form):
    (folder / "pic.png").write_bytes(PNG)
    uri = {
        "path": f"{folder}/pic.png",
        "file-url": f"file://{folder}/pic.png",
        "localhost-url": f"file://localhost{folder}/pic.png",
    }[form]

    assert load_images([media(uri)], folder, MAX_SPAN_BYTES) == [url()]


def test_other_types_are_skipped(folder):
    (folder / "doc.txt").write_bytes(b"hello")

    assert load_images([media(folder / "doc.txt", "text/plain")], folder, MAX_SPAN_BYTES) == []


def outside_uris(folder, tmp_path):
    secret = tmp_path / "secret.png"
    secret.write_bytes(PNG)
    (folder / "link.png").symlink_to(secret)
    (folder / "sub").mkdir()
    return {
        "absolute": str(secret),
        "dotdot": f"{folder}/sub/../../../secret.png",
        "symlink": str(folder / "link.png"),
        "relative": "pic.png",
        "remote-host": f"file://example.com{folder}/pic.png",
        "folder-itself": str(folder),
        "missing": str(folder / "gone.png"),
    }


@pytest.mark.parametrize(
    "case",
    ["absolute", "dotdot", "symlink", "relative", "remote-host", "folder-itself", "missing"],
)
def test_file_outside_folder_is_never_read(folder, tmp_path, case):
    (folder / "pic.png").write_bytes(PNG)

    uri = outside_uris(folder, tmp_path)[case]

    assert load_images([media(uri)], folder, MAX_SPAN_BYTES) == []


def test_image_over_5_mib_becomes_note(folder):
    big_file(folder / "big.png", MAX_IMAGE_BYTES + 1)

    assert load_images([media(folder / "big.png")], folder, MAX_SPAN_BYTES) == [IMAGE_TOO_LARGE]


def test_image_of_5_mib_is_sent(folder):
    big_file(folder / "ok.png", MAX_IMAGE_BYTES)

    [out] = load_images([media(folder / "ok.png")], folder, MAX_SPAN_BYTES)

    assert out == url(bytes(MAX_IMAGE_BYTES))


def test_span_room_runs_out(folder):
    for name in ("a.png", "b.png"):
        big_file(folder / name, 4 * MIB)
    pics = [media(folder / "a.png"), media(folder / "b.png")]

    out = load_images(pics, folder, MAX_SPAN_BYTES)

    assert out == [url(bytes(4 * MIB)), SPAN_TOO_LARGE]


# In spans


def shot(chat, name="shot.png", data=PNG):
    chat.folder.mkdir(parents=True, exist_ok=True)
    (chat.folder / name).write_bytes(data)
    return [{"mime_type": "image/png", "uri": str(chat.folder / name)}]


def images_chat(tmp_path):
    chat = Chat(tmp_path, "main")
    chat.prompt(0, "look", media=shot(chat)).model(1, calls=[("view", {})])
    chat.result(2, 3, "saw it", media=shot(chat, "tool.png", b"tool-pixels"))
    return chat.model(4, "done")


def spans_of(chat, **settings):
    turn, _ = load_turn(chat, [STOP])
    return render(turn, chat.brain, **settings)


def holders(spans, image):
    """Names of spans where the image's data url appears in any attribute."""
    return [s.name for s in spans if any(image in str(v) for v in s.attributes.values())]


def test_images_are_off_by_default(tmp_path):
    spans = spans_of(images_chat(tmp_path))

    assert [str(v) for s in spans for v in s.attributes.values() if "image" in str(v)] == []


def test_prompt_image_is_in_first_llm_span_only(tmp_path):
    chat = images_chat(tmp_path)

    tool, first, last, root = spans_of(chat, capture_images=True)

    assert holders([tool, first, last, root], url()) == [first.name]
    assert (root.attributes["input.value"], first.attributes["input.value"]) == (
        "look\n[image: see first model call]",
        json.dumps({"role": "user", "content": f"look\n{url()}"}),
    )


def test_tool_image_is_in_tool_span_only(tmp_path):
    tool, first, last, root = spans_of(images_chat(tmp_path), capture_images=True)

    assert holders([tool, first, last, root], url(b"tool-pixels")) == ["view"]
    assert json.loads(last.attributes["input.value"])["tool_results"][0]["content"] == (
        "saw it\n[image: see tool call step-2]"
    )


def test_max_chars_cuts_text_not_image(tmp_path):
    chat = Chat(tmp_path, "main")
    chat.prompt(0, "A" * 50 + "Z" * 50, media=shot(chat)).model(1, "done")

    first, _ = spans_of(chat, capture_images=True, max_chars=20)

    assert json.loads(first.attributes["input.value"])["content"] == (
        "A" * 10 + "\n…[100 chars, middle elided]…\n" + "Z" * 10 + "\n" + url()
    )
