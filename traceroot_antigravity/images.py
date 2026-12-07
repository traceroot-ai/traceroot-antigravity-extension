"""Images attached to prompts and tool results, as the data URLs traceroot stores.

Only read when capture_images is on, and only from inside the conversation's own folder.
"""

from __future__ import annotations

import base64
from pathlib import Path
from urllib.parse import unquote, urlsplit

MIME_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_SPAN_BYTES = 8 * 1024 * 1024
IMAGE_TOO_LARGE = "[image omitted: larger than 5 MiB]"
SPAN_TOO_LARGE = "[image omitted: span larger than 8 MiB]"


def is_image(media: dict) -> bool:
    return media["mime"] in MIME_TYPES


def _path(uri: str, folder: Path) -> Path | None:
    """The file behind uri, if it is a regular file inside folder once links are followed."""
    if uri.startswith("file:"):
        parts = urlsplit(uri)
        if parts.netloc not in ("", "localhost"):
            return None
        uri = unquote(parts.path)
    path = Path(uri)
    if not path.is_absolute():
        return None
    path, folder = path.resolve(), folder.resolve()
    return path if folder in path.parents and path.is_file() else None


def load_images(media: list[dict], folder: Path, room: int) -> list[str]:
    """A data URL, or a note why it is left out, per image. room is what the span can still take."""
    out = []
    for m in filter(is_image, media):
        try:
            path = _path(m["uri"], folder)
            if path is None:
                continue
            with path.open("rb") as fh:
                data = fh.read(MAX_IMAGE_BYTES + 1)
        except (OSError, ValueError, RuntimeError):
            continue
        if len(data) > MAX_IMAGE_BYTES:
            out.append(IMAGE_TOO_LARGE)
            continue
        url = f"data:{m['mime']};base64,{base64.b64encode(data).decode()}"
        if len(url) > room:
            out.append(SPAN_TOO_LARGE)
            continue
        room -= len(url)
        out.append(url)
    return out
