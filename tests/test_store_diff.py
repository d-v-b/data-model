"""Tests for the per-node store metadata diff."""

from __future__ import annotations

import json
import math
import shutil
import sys
from typing import TYPE_CHECKING

import pytest
import zarr

from eopf_geozarr import cli, store_diff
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
        ({"a": True}, {"a": 1}, [PatchOperation("replace", "/a", 1, old=True)]),
        ({"a": 1}, {"a": "1"}, [PatchOperation("replace", "/a", "1", old=1)]),
        (
            {"a": 1, "b": 2},
            {"b": 3, "c": 4},
            [
                PatchOperation("remove", "/a", old=1),
                PatchOperation("add", "/c", 4),
                PatchOperation("replace", "/b", 3, old=2),
            ],
        ),
        (
            {"a/b": {"c~d": 1}},
            {"a/b": {"c~d": 2}},
            [PatchOperation("replace", "/a~1b/c~0d", 2, old=1)],
        ),
        ({"a": [1, 2]}, {"a": [1, 3]}, [PatchOperation("replace", "/a/1", 3, old=2)]),
        (
            {"a": [1, 2]},
            {"a": [1, 2, 3]},
            [PatchOperation("replace", "/a", [1, 2, 3], old=[1, 2])],
        ),
        ({"a": {"b": 1}}, {"a": [1]}, [PatchOperation("replace", "/a", [1], old={"b": 1})]),
        ({"a": None}, {"a": 0}, [PatchOperation("replace", "/a", 0, old=None)]),
        (
            {"codecs": [{"name": "x", "configuration": {"k": 1}}]},
            {"codecs": [{"name": "x", "configuration": {"k": 2}}]},
            [PatchOperation("replace", "/codecs/0/configuration/k", 2, old=1)],
        ),
        (
            {"codecs": [{"name": "x", "configuration": {"k": 1}}]},
            {"codecs": [{"name": "y", "configuration": {"k": 1}}]},
            [
                PatchOperation(
                    "replace",
                    "/codecs/0",
                    {"name": "y", "configuration": {"k": 1}},
                    old={"name": "x", "configuration": {"k": 1}},
                )
            ],
        ),
        (
            {"codecs": [{"configuration": {"codecs": [{"name": "zstd"}]}}]},
            {"codecs": [{"configuration": {"codecs": [{"name": "gzip"}]}}]},
            [
                PatchOperation(
                    "replace",
                    "/codecs/0/configuration/codecs/0",
                    {"name": "gzip"},
                    old={"name": "zstd"},
                )
            ],
        ),
        (
            {
                "codecs": [
                    {
                        "configuration": {
                            "codecs": [{"configuration": {"index_codecs": [{"name": "crc32c"}]}}]
                        }
                    }
                ]
            },
            {
                "codecs": [
                    {
                        "configuration": {
                            "codecs": [{"configuration": {"index_codecs": [{"name": "zstd"}]}}]
                        }
                    }
                ]
            },
            [
                PatchOperation(
                    "replace",
                    "/codecs/0/configuration/codecs/0/configuration/index_codecs/0",
                    {"name": "zstd"},
                    old={"name": "crc32c"},
                )
            ],
        ),
        (
            {"consolidated_metadata": {"metadata": {"a": {"codecs": [{"name": "zstd"}]}}}},
            {"consolidated_metadata": {"metadata": {"a": {"codecs": [{"name": "gzip"}]}}}},
            [
                PatchOperation(
                    "replace",
                    "/consolidated_metadata/metadata/a/codecs/0",
                    {"name": "gzip"},
                    old={"name": "zstd"},
                )
            ],
        ),
        (
            {"chunk_grid": {"name": "regular"}},
            {"chunk_grid": {"name": "rectilinear"}},
            [
                PatchOperation(
                    "replace", "/chunk_grid", {"name": "rectilinear"}, old={"name": "regular"}
                )
            ],
        ),
        (
            {"attributes": {"name": "P1", "other": 2}},
            {"attributes": {"name": "P2", "other": 3}},
            [
                PatchOperation("replace", "/attributes/name", "P2", old="P1"),
                PatchOperation("replace", "/attributes/other", 3, old=2),
            ],
        ),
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
            "/",
            "changed",
            "group",
            (PatchOperation("replace", "/attributes/version", "2", old="1"),),
        ),
        NodeChange("/gone", "removed", "array"),
        NodeChange("/new", "added", "group"),
    ]


def test_node_change_to_json() -> None:
    change = NodeChange(
        "/a",
        "changed",
        "array",
        (
            PatchOperation("replace", "/fill_value", 0, old=math.nan),
            PatchOperation("remove", "/attributes/x", old=1),
            PatchOperation("add", "/attributes/y", math.inf),
        ),
    )
    document = change.to_json()
    assert document["patch"] == [
        {"op": "test", "path": "/fill_value", "value": "NaN"},
        {"op": "replace", "path": "/fill_value", "value": 0},
        {"op": "test", "path": "/attributes/x", "value": 1},
        {"op": "remove", "path": "/attributes/x"},
        {"op": "add", "path": "/attributes/y", "value": "Infinity"},
    ]
    json.dumps(document, allow_nan=False)


def test_summarize_and_format() -> None:
    statistics = tuple(
        PatchOperation("remove", f"/attributes/assets/{band}/statistics", old={"mean": 1})
        for band in ("b01", "b02", "b03")
    )
    changes = [
        NodeChange(
            "/",
            "changed",
            "group",
            (*statistics, PatchOperation("remove", "/attributes/proj:code", old="EPSG:4326")),
        ),
        NodeChange("/a", "changed", "array", (PatchOperation("replace", "/shape/0", 3, old=2),)),
        NodeChange("/b", "changed", "array", (PatchOperation("replace", "/shape/1", 3, old=4),)),
        NodeChange("/c", "added", "array"),
        NodeChange("/d", "removed", "group"),
        NodeChange("/d/e", "removed", "group"),
        NodeChange("/d/e/f", "removed", "array"),
        NodeChange("/g", "removed", "group"),
        NodeChange("/g/h", "removed", "array"),
        NodeChange(
            "/i",
            "changed",
            "array",
            (
                PatchOperation("replace", "/dimension_names/0", "lat", old="y"),
                PatchOperation("replace", "/fill_value", "NaN", old=math.nan),
            ),
        ),
    ]
    rows = summarize(changes)
    assert [(r.change, r.pointer, len(r.pointers), r.nodes, r.example) for r in rows] == [
        ("replace", "/shape/*", 2, ["/a", "/b"], "2 -> 3"),
        ("removed", "group", 2, ["/d", "/g"], "2 nodes below"),
        ("remove", "/attributes/assets/*/statistics", 3, ["/"], 'was {"mean": 1}'),
        ("remove", "/attributes/proj:code", 1, ["/"], 'was "EPSG:4326"'),
        ("replace", "/dimension_names/*", 1, ["/i"], '"y" -> "lat"'),
        ("replace", "/fill_value", 1, ["/i"], 'NaN -> "NaN"'),
        ("added", "array", 1, ["/c"], ""),
    ]
    assert format_changes(changes).splitlines() == [
        "~ / (group)",
        '    remove /attributes/assets/b01/statistics was {"mean": 1}',
        '    remove /attributes/assets/b02/statistics was {"mean": 1}',
        '    remove /attributes/assets/b03/statistics was {"mean": 1}',
        '    remove /attributes/proj:code was "EPSG:4326"',
        "~ /a (array)",
        "    replace /shape/0 2 -> 3",
        "~ /b (array)",
        "    replace /shape/1 4 -> 3",
        "+ /c (array)",
        "- /d (group, 2 nodes below)",
        "- /g (group, 1 node below)",
        "~ /i (array)",
        '    replace /dimension_names/0 "y" -> "lat"',
        '    replace /fill_value NaN -> "NaN"',
    ]
    assert format_summary(changes).splitlines()[2] == (
        "| replace | `/shape/*` | 2 | `/a`, `/b` | 2 -> 3 |"
    )
    assert format_summary([]) == ""


def test_summarize_merges_one_attribute_key_per_row() -> None:
    def remove(*pointers: str) -> NodeChange:
        ops = tuple(PatchOperation("remove", pointer, old=1) for pointer in pointers)
        return NodeChange("/", "changed", "group", ops)

    nested = remove("/attributes/a/x/s", "/attributes/a/y/s", "/attributes/b/x/s")
    assert sorted(r.pointer for r in summarize([nested])) == [
        "/attributes/a/*/s",
        "/attributes/b/x/s",
    ]
    outside = remove("/consolidated_metadata/metadata/a/k", "/consolidated_metadata/metadata/b/k")
    assert sorted(r.pointer for r in summarize([outside])) == [
        "/consolidated_metadata/metadata/a/k",
        "/consolidated_metadata/metadata/b/k",
    ]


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


@pytest.mark.parametrize("root", ["run[1]/s.zarr", "plain/s.zarr"])
def test_read_node_documents_reads_names_with_glob_characters(tmp_path: Path, root: str) -> None:
    group = zarr.create_group(str(tmp_path / root))
    for name in ("a[1]", "a1", "b*", "c?"):
        group.create_group(name)
    assert sorted(read_node_documents(str(tmp_path / root))) == [
        "/",
        "/a1",
        "/a[1]",
        "/b*",
        "/c?",
    ]


def test_read_node_documents_reads_fsspec_urls() -> None:
    group = zarr.create_group("memory://store-diff-test/s.zarr")
    group.create_group("child").create_array("values", shape=(2,), dtype="int8")
    assert sorted(read_node_documents("memory://store-diff-test/s.zarr")) == [
        "/",
        "/child",
        "/child/values",
    ]


def test_read_node_documents_reads_archives(tmp_path: Path) -> None:
    _write_store(tmp_path / "s.zarr", attrs={}, shape=4)
    archive = shutil.make_archive(str(tmp_path / "a"), "zip", tmp_path / "s.zarr")
    assert sorted(read_node_documents(f"zip://::file://{archive}")) == [
        "/",
        "/child",
        "/child/values",
        "/top",
    ]


def test_read_node_documents_skips_directories_without_metadata(tmp_path: Path) -> None:
    _write_store(tmp_path / "s.zarr", attrs={}, shape=4)
    (tmp_path / "s.zarr" / "child" / "stray").mkdir()
    assert "/child/stray" not in read_node_documents(str(tmp_path / "s.zarr"))


def test_read_node_documents_rejects_store_without_root_metadata(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"no zarr\.json at the root"):
        read_node_documents(str(tmp_path))


@pytest.mark.parametrize(
    ("url", "options"),
    [
        ("https://example.com/s.zarr", {}),
        ("simplecache::http://example.com/s.zarr", {}),
        ("blockcache::https://example.com/s.zarr", {}),
        ("dir::https://example.com/s.zarr", {}),
        ("simplecache://example.com/s.zarr", {"target_protocol": "https"}),
    ],
)
def test_read_node_documents_rejects_http(url: str, options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="HTTP stores cannot be listed"):
        read_node_documents(url, storage_options=options)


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
        ({"a": 1}, 4, ["--format", "markdown"], 0, ""),
        ({"a": 2}, 4, [], 1, "~ / (group)\n    replace /attributes/a 1 -> 2\n"),
        ({"a": 2}, 4, ["--ignore", "/attributes"], 0, ""),
        ({"a": 1}, 5, ["--format", "markdown"], 1, "| replace | `/shape/*` | 1 |"),
        ({"a": math.nan}, 4, ["--format", "json"], 1, '"value": "NaN"'),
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


def test_diff_command_unexpected_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: object, **kwargs: object) -> list[NodeChange]:
        raise RuntimeError("no credentials")

    monkeypatch.setattr(store_diff, "diff_stores", fail)
    assert _run_cli(monkeypatch, str(tmp_path / "a"), str(tmp_path / "b")) == 2
    assert "RuntimeError: no credentials" in capsys.readouterr().err
