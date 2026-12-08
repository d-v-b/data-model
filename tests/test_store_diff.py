"""Tests for the per-node store metadata diff."""

from __future__ import annotations

import json
import math
import sys
from typing import TYPE_CHECKING

import pytest
import zarr

from eopf_geozarr import cli
from eopf_geozarr.store_diff import (
    JSON,
    NodeChange,
    PatchOperation,
    diff_documents,
    diff_json,
    format_changes,
    format_summary,
    read_node_documents,
    summarize,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ({"a": 1}, {"a": 1}, []),
        ({"a": 1}, {"a": 1.0}, []),
        ({"a": math.nan}, {"a": math.nan}, []),
        ({"a": True}, {"a": 1}, [PatchOperation("replace", "/a", 1)]),
        ({"a": 1}, {"a": "1"}, [PatchOperation("replace", "/a", "1")]),
        (
            {"a": 1, "b": 2},
            {"b": 3, "c": 4},
            [
                PatchOperation("remove", "/a"),
                PatchOperation("add", "/c", 4),
                PatchOperation("replace", "/b", 3),
            ],
        ),
        ({"a/b": {"c~d": 1}}, {"a/b": {"c~d": 2}}, [PatchOperation("replace", "/a~1b/c~0d", 2)]),
        ({"a": [1, 2]}, {"a": [1, 3]}, [PatchOperation("replace", "/a/1", 3)]),
        ({"a": [1, 2]}, {"a": [1, 2, 3]}, [PatchOperation("replace", "/a", [1, 2, 3])]),
        ({"a": {"b": 1}}, {"a": [1]}, [PatchOperation("replace", "/a", [1])]),
        ({"a": None}, {"a": 0}, [PatchOperation("replace", "/a", 0)]),
    ],
)
def test_diff_json(before: JSON, after: JSON, expected: list[PatchOperation]) -> None:
    assert diff_json(before, after) == expected


def test_diff_documents() -> None:
    before: dict[str, dict[str, JSON]] = {
        "/": {"node_type": "group", "attributes": {"version": "1", "keep": 1}},
        "/gone": {"node_type": "array"},
        "/same": {"node_type": "array", "shape": [2]},
        "/noise": {"node_type": "array", "attributes": {"history": {"time": "t0"}}},
    }
    after: dict[str, dict[str, JSON]] = {
        "/": {"node_type": "group", "attributes": {"version": "2", "keep": 1}},
        "/new": {"node_type": "group"},
        "/same": {"node_type": "array", "shape": [2]},
        "/noise": {"node_type": "array", "attributes": {"history": {"time": "t1"}}},
    }
    assert diff_documents(before, after, ignore=["/attributes/hist*"]) == [
        NodeChange(
            "/", "changed", "group", (PatchOperation("replace", "/attributes/version", "2"),)
        ),
        NodeChange("/gone", "removed", "array"),
        NodeChange("/new", "added", "group"),
    ]


def test_summarize_and_format() -> None:
    changes = [
        NodeChange("/a", "changed", "array", (PatchOperation("replace", "/shape/0", 3),)),
        NodeChange("/b", "changed", "array", (PatchOperation("replace", "/shape/1", 3),)),
        NodeChange("/c", "added", "array"),
        NodeChange("/d", "removed", "group"),
    ]
    assert summarize(changes) == [
        ("replace", "/shape/*", 2, "/a"),
        ("added", "array", 1, "/c"),
        ("removed", "group", 1, "/d"),
    ]
    assert format_changes(changes).splitlines() == [
        "~ /a (array)",
        "    replace /shape/0 3",
        "~ /b (array)",
        "    replace /shape/1 3",
        "+ /c (array)",
        "- /d (group)",
    ]
    assert format_summary(changes).splitlines()[2] == "| replace | `/shape/*` | 2 | `/a` |"


def _write_store(path: Path, *, attrs: dict[str, JSON], shape: int) -> None:
    root = zarr.create_group(str(path), attributes=attrs)
    child = root.create_group("child")
    child.create_array("values", shape=(shape,), dtype="int8")
    root.create_array("top", shape=(2,), dtype="float32")
    zarr.consolidate_metadata(str(path))


def test_read_node_documents(tmp_path: Path) -> None:
    _write_store(tmp_path / "s.zarr", attrs={"a": 1}, shape=4)
    documents = read_node_documents(str(tmp_path / "s.zarr"))
    assert sorted(documents) == ["/", "/child", "/child/values", "/top"]
    assert documents["/child/values"]["shape"] == [4]
    assert "consolidated_metadata" not in documents["/"]
    with_consolidated = read_node_documents(str(tmp_path / "s.zarr"), include_consolidated=True)
    assert isinstance(with_consolidated["/"]["consolidated_metadata"], dict)


def test_read_node_documents_skips_directories_without_metadata(tmp_path: Path) -> None:
    _write_store(tmp_path / "s.zarr", attrs={}, shape=4)
    (tmp_path / "s.zarr" / "child" / "stray").mkdir()
    assert "/child/stray" not in read_node_documents(str(tmp_path / "s.zarr"))


def test_read_node_documents_rejects_store_without_root_metadata(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"no zarr\.json at the root"):
        read_node_documents(str(tmp_path))


def test_read_node_documents_rejects_non_v3_document(tmp_path: Path) -> None:
    (tmp_path / "zarr.json").write_text(json.dumps({"zarr_format": 2, "node_type": "group"}))
    with pytest.raises(ValueError, match="not a Zarr V3 metadata document"):
        read_node_documents(str(tmp_path))


def test_read_node_documents_rejects_unknown_node_type(tmp_path: Path) -> None:
    (tmp_path / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "other"}))
    with pytest.raises(ValueError, match="no valid node_type"):
        read_node_documents(str(tmp_path))


def test_read_node_documents_rejects_invalid_child_document(tmp_path: Path) -> None:
    _write_store(tmp_path / "s.zarr", attrs={}, shape=4)
    (tmp_path / "s.zarr" / "child" / "zarr.json").write_text("[]")
    with pytest.raises(ValueError, match=r"/child: zarr\.json is not a Zarr V3"):
        read_node_documents(str(tmp_path / "s.zarr"))


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["eopf-geozarr", "diff", *argv])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    return int(exit_info.value.code or 0)


@pytest.mark.parametrize(
    ("after_attrs", "after_shape", "extra", "code", "output"),
    [
        ({"a": 1}, 4, [], 0, ""),
        ({"a": 2}, 4, [], 1, "~ / (group)\n    replace /attributes/a 2\n"),
        ({"a": 2}, 4, ["--ignore", "/attributes"], 0, ""),
        ({"a": 1}, 5, ["--summary"], 1, "| replace | `/shape/*` | 1 | `/child/values` |"),
        ({"a": 2}, 4, ["--format", "json"], 1, '"op": "replace"'),
    ],
)
def test_diff_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    after_attrs: dict[str, JSON],
    after_shape: int,
    extra: list[str],
    code: int,
    output: str,
) -> None:
    _write_store(tmp_path / "a.zarr", attrs={"a": 1}, shape=4)
    _write_store(tmp_path / "b.zarr", attrs=after_attrs, shape=after_shape)
    assert _run_cli(monkeypatch, str(tmp_path / "a.zarr"), str(tmp_path / "b.zarr"), *extra) == code
    out = capsys.readouterr().out
    if output:
        assert output in out
    else:
        assert out == ""


def test_diff_command_unreadable_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_store(tmp_path / "a.zarr", attrs={}, shape=4)
    assert _run_cli(monkeypatch, str(tmp_path / "a.zarr"), str(tmp_path / "missing")) == 2
    assert "no zarr.json at the root" in capsys.readouterr().err
