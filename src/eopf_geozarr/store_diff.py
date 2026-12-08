"""Compare the Zarr V3 metadata of two stores, node by node.

This module reads metadata only. It never reads chunk data and never writes.

Each node's own ``zarr.json`` document is read from the store. Consolidated
metadata is not used to find or read nodes, because it can be stale. The
differences in a node's document are reported as an RFC 6902 JSON Patch that
turns the first store's document into the second store's document.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import fsspec

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from fsspec import AbstractFileSystem

type JSON = bool | int | float | str | list[JSON] | dict[str, JSON] | None

ZARR_JSON = "zarr.json"
ROOT = "/"


@dataclass(frozen=True, slots=True)
class PatchOperation:
    """One RFC 6902 operation.

    ``value`` is ignored for ``remove`` operations.
    """

    op: Literal["add", "remove", "replace"]
    path: str
    value: JSON = None

    def to_json(self) -> dict[str, JSON]:
        """Return the operation as an RFC 6902 JSON object."""
        if self.op == "remove":
            return {"op": self.op, "path": self.path}
        return {"op": self.op, "path": self.path, "value": self.value}


@dataclass(frozen=True, slots=True)
class NodeChange:
    """How one node differs between two stores.

    ``patch`` is empty for added and removed nodes. ``node_type`` is the node
    type in the second store, or in the first store for a removed node.
    """

    path: str
    change: Literal["added", "removed", "changed"]
    node_type: str
    patch: tuple[PatchOperation, ...] = ()

    def to_json(self) -> dict[str, JSON]:
        """Return the change as a JSON object."""
        return {
            "path": self.path,
            "change": self.change,
            "node_type": self.node_type,
            "patch": [op.to_json() for op in self.patch],
        }


def _join(root: str, relative: str) -> str:
    return f"{root.rstrip('/')}/{relative}" if relative else root.rstrip("/")


def _node_path(relative: str) -> str:
    return "/" + relative if relative else ROOT


def _parse_document(raw: bytes, node: str, *, include_consolidated: bool) -> dict[str, JSON]:
    document = json.loads(raw)
    if not isinstance(document, dict) or document.get("zarr_format") != 3:
        raise ValueError(f"{node}: zarr.json is not a Zarr V3 metadata document")
    if document.get("node_type") not in ("array", "group"):
        raise ValueError(f"{node}: zarr.json has no valid node_type")
    if not include_consolidated:
        document.pop("consolidated_metadata", None)
    return document


def _read_children(
    fs: AbstractFileSystem, root: str, group: str, *, include_consolidated: bool
) -> dict[str, dict[str, JSON]]:
    """Read the documents of the direct children of a group.

    A child is a directory under the group that holds a ``zarr.json``.
    Directories without one are skipped.
    """
    entries = fs.ls(_join(root, group), detail=True)
    names = [
        str(entry["name"]).rstrip("/").rsplit("/", 1)[-1]
        for entry in entries
        if entry.get("type") == "directory"
    ]
    relatives = [f"{group}/{name}" if group else name for name in names]
    if not relatives:
        return {}
    wanted = {_join(root, f"{relative}/{ZARR_JSON}"): relative for relative in relatives}
    results = fs.cat(list(wanted), on_error="return")
    if not isinstance(results, dict):
        raise TypeError(f"expected a mapping from the filesystem, got {type(results).__name__}")
    children: dict[str, dict[str, JSON]] = {}
    for key, raw in results.items():
        relative = wanted.get(str(key).rstrip("/"))
        if relative is None:
            raise ValueError(f"unexpected key {key!r} returned by the filesystem")
        if isinstance(raw, FileNotFoundError):
            continue
        if isinstance(raw, BaseException):
            raise raw
        children[relative] = _parse_document(
            raw, _node_path(relative), include_consolidated=include_consolidated
        )
    return children


def read_node_documents(
    url: str,
    *,
    storage_options: Mapping[str, object] | None = None,
    include_consolidated: bool = False,
) -> dict[str, dict[str, JSON]]:
    """Read the ``zarr.json`` document of every node in a Zarr V3 hierarchy.

    The hierarchy is walked from the root group by listing each group's
    directory. Array directories are not listed, so chunk keys are never read.

    Parameters
    ----------
    url : str
        Local path or fsspec URL of the root of the hierarchy.
    storage_options : Mapping[str, object], optional
        Keyword arguments for the fsspec filesystem.
    include_consolidated : bool
        Keep the ``consolidated_metadata`` field of group documents. It is
        dropped by default because it repeats the members' own documents.

    Returns
    -------
    dict[str, dict[str, JSON]]
        Node path (``"/"`` for the root, ``"/measurements/r10m"`` for a member)
        mapped to that node's document.
    """
    fs, root = fsspec.core.url_to_fs(url, **dict(storage_options or {}))
    try:
        raw = fs.cat_file(_join(root, ZARR_JSON))
    except FileNotFoundError:
        raise ValueError(f"{url}: no zarr.json at the root of the store") from None
    documents = {ROOT: _parse_document(raw, ROOT, include_consolidated=include_consolidated)}
    pending = [""] if documents[ROOT]["node_type"] == "group" else []
    while pending:
        group = pending.pop()
        for relative, document in _read_children(
            fs, root, group, include_consolidated=include_consolidated
        ).items():
            documents[_node_path(relative)] = document
            if document["node_type"] == "group":
                pending.append(relative)
    return documents


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _equal(before: JSON, after: JSON) -> bool:
    """Compare two JSON values the way JSON defines equality.

    Numbers compare by value (``1`` equals ``1.0``), booleans are not numbers,
    and NaN equals NaN so an unchanged NaN is not reported.
    """
    if isinstance(before, bool) or isinstance(after, bool):
        return isinstance(before, bool) and isinstance(after, bool) and before == after
    if isinstance(before, int | float) and isinstance(after, int | float):
        if isinstance(before, float) and isinstance(after, float) and math.isnan(before):
            return math.isnan(after)
        return before == after
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(
            _equal(before[key], after[key]) for key in before
        )
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(
            _equal(b, a) for b, a in zip(before, after, strict=True)
        )
    return type(before) is type(after) and before == after


def diff_json(before: JSON, after: JSON, pointer: str = "") -> list[PatchOperation]:
    """Return an RFC 6902 patch that turns ``before`` into ``after``.

    Objects are compared key by key. Arrays of the same length are compared
    element by element. An array whose length changed is replaced whole.
    """
    if isinstance(before, dict) and isinstance(after, dict):
        removed = [
            PatchOperation("remove", f"{pointer}/{_escape(key)}")
            for key in sorted(before.keys() - after.keys())
        ]
        added = [
            PatchOperation("add", f"{pointer}/{_escape(key)}", after[key])
            for key in sorted(after.keys() - before.keys())
        ]
        changed = [
            op
            for key in sorted(before.keys() & after.keys())
            for op in diff_json(before[key], after[key], f"{pointer}/{_escape(key)}")
        ]
        return removed + added + changed
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [
            op
            for index, (b, a) in enumerate(zip(before, after, strict=True))
            for op in diff_json(b, a, f"{pointer}/{index}")
        ]
    if _equal(before, after):
        return []
    return [PatchOperation("replace", pointer, after)]


def _ignored(pointer: str, patterns: Sequence[str]) -> bool:
    return any(
        fnmatch.fnmatchcase(pointer, pattern) or fnmatch.fnmatchcase(pointer, pattern + "/*")
        for pattern in patterns
    )


def diff_documents(
    before: Mapping[str, Mapping[str, JSON]],
    after: Mapping[str, Mapping[str, JSON]],
    *,
    ignore: Sequence[str] = (),
) -> list[NodeChange]:
    """Compare two sets of node documents, as returned by :func:`read_node_documents`.

    Parameters
    ----------
    before, after : Mapping[str, Mapping[str, JSON]]
        Node path mapped to that node's document.
    ignore : Sequence[str]
        Shell-style patterns matched against the JSON Pointer of each patch
        operation, for example ``"/attributes/processing_history"``. A pattern
        also matches every pointer below it. A node whose remaining patch is
        empty is not reported.

    Returns
    -------
    list[NodeChange]
        One entry per added, removed or changed node, sorted by node path.
    """
    changes: list[NodeChange] = []
    for path in sorted(before.keys() | after.keys()):
        if path not in after:
            changes.append(NodeChange(path, "removed", str(before[path].get("node_type"))))
            continue
        if path not in before:
            changes.append(NodeChange(path, "added", str(after[path].get("node_type"))))
            continue
        patch = tuple(
            op
            for op in diff_json(dict(before[path]), dict(after[path]))
            if not _ignored(op.path, ignore)
        )
        if patch:
            changes.append(NodeChange(path, "changed", str(after[path].get("node_type")), patch))
    return changes


def diff_stores(
    before_url: str,
    after_url: str,
    *,
    before_options: Mapping[str, object] | None = None,
    after_options: Mapping[str, object] | None = None,
    ignore: Sequence[str] = (),
    include_consolidated: bool = False,
) -> list[NodeChange]:
    """Compare the per-node metadata of two Zarr V3 stores.

    See :func:`read_node_documents` and :func:`diff_documents`.
    """
    before = read_node_documents(
        before_url, storage_options=before_options, include_consolidated=include_consolidated
    )
    after = read_node_documents(
        after_url, storage_options=after_options, include_consolidated=include_consolidated
    )
    return diff_documents(before, after, ignore=ignore)


_INDEX = re.compile(r"(?<=/)\d+(?=/|$)")


def summarize(changes: Iterable[NodeChange]) -> list[tuple[str, str, int, str]]:
    """Group changes that repeat across nodes.

    Returns ``(change, pointer, node count, first node path)`` rows. For added
    and removed nodes, ``pointer`` is the node type. For changed nodes, the
    change is the patch operation and array indices in the pointer become
    ``*``. Rows are sorted by node count, largest first.
    """
    counts: Counter[tuple[str, str]] = Counter()
    first: dict[tuple[str, str], str] = {}
    for change in changes:
        if change.change == "changed":
            keys = {(op.op, _INDEX.sub("*", op.path)) for op in change.patch}
        else:
            keys = {(change.change, change.node_type)}
        for key in keys:
            counts[key] += 1
            first.setdefault(key, change.path)
    return sorted(
        (
            (kind, pointer, count, first[(kind, pointer)])
            for (kind, pointer), count in counts.items()
        ),
        key=lambda row: (-row[2], row[0], row[1]),
    )


def _short(value: JSON, limit: int = 120) -> str:
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def format_changes(changes: Iterable[NodeChange]) -> str:
    """Render changes as plain text, one block per node."""
    lines: list[str] = []
    for change in changes:
        if change.change == "added":
            lines.append(f"+ {change.path} ({change.node_type})")
        elif change.change == "removed":
            lines.append(f"- {change.path} ({change.node_type})")
        else:
            lines.append(f"~ {change.path} ({change.node_type})")
            for op in change.patch:
                suffix = "" if op.op == "remove" else " " + _short(op.value)
                lines.append(f"    {op.op} {op.path}{suffix}")
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def format_summary(changes: Iterable[NodeChange]) -> str:
    """Render :func:`summarize` as a Markdown table."""
    lines = ["| change | pointer | nodes | example node |", "|---|---|---|---|"]
    lines.extend(
        f"| {kind} | `{_cell(pointer)}` | {count} | `{_cell(example)}` |"
        for kind, pointer, count, example in summarize(changes)
    )
    return "\n".join(lines)
