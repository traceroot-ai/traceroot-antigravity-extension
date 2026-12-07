import pytest

from traceroot_antigravity.text import event_ns, middle_truncate, read_records

LONG = "HEAD" + "m" * 100 + "TAIL"


@pytest.mark.parametrize("limit", [-5, 0, 1])
def test_tiny_limit_never_returns_input(limit):
    """A limit of 0 once returned the whole text, because s[-0:] is all of s."""
    out = middle_truncate(LONG, limit)

    assert (LONG in out, "TAIL" in out) == (False, False)


def test_cut_keeps_head_and_tail():
    text = "a" * 50 + "z" * 50

    assert middle_truncate(text, 20) == "a" * 10 + "\n…[100 chars, middle elided]…\n" + "z" * 10


@pytest.mark.parametrize("size", [20, 21], ids=["at-limit", "under-limit"])
def test_text_within_limit_is_unchanged(size):
    assert middle_truncate("x" * 20, size) == "x" * 20


@pytest.mark.parametrize("size", [21, 2000], ids=["limit+1", "100x"])
def test_cut_output_has_bounded_size(size):
    out = middle_truncate("x" * size, 20)

    assert (len(out) < 20 + 40, "middle elided" in out) == (True, True)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, ""),
        ({"a": [1, "é"]}, '{"a": [1, "é"]}'),
        (42, "42"),
        ({1}, '"{1}"'),
    ],
    ids=["none", "dict", "int", "unserialisable"],
)
def test_non_text_becomes_text(value, text):
    assert middle_truncate(value, 100) == text


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ({"q": "你好世界你好"}, '{"q": "你好世界你好"}'),
        (["नमस्ते", {"k": "é"}], '["नमस्ते", {"k": "é"}]'),
    ],
    ids=["chinese-dict", "hindi-list"],
)
def test_non_english_json_not_cut(value, text):
    """Escaped as \\uXXXX, each letter takes six characters and the text would be cut."""
    assert middle_truncate(value, len(text)) == text


def test_missing_file_has_no_records(tmp_path):
    assert read_records(tmp_path / "nope.jsonl") == []


def test_records_keep_objects_only(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"a": 1}\n\n[1]\n"text"\n{broken\n{"b": 2}')

    assert read_records(path) == [{"a": 1}, {"b": 2}]


@pytest.mark.parametrize(
    ("event", "ns"),
    [({"ts_ns": 5}, 5), ({}, 0), ({"ts_ns": None}, 0), ({"ts_ns": 0}, 0)],
    ids=["set", "missing", "none", "zero"],
)
def test_event_time(event, ns):
    assert event_ns(event) == ns


def test_bad_byte_inside_row_keeps_row(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"a": "x\xffy"}\n{"b": 2}')

    assert read_records(path) == [{"a": "x\ufffdy"}, {"b": 2}]
