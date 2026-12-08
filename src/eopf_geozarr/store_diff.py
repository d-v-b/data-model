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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import fsspec

from eopf_geozarr.conversion.fs_utils import replace_json_invalid_floats

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fsspec import AbstractFileSystem

type JSON = bool | int | float | str | list[JSON] | dict[str, JSON] | None

ZARR_JSON = "zarr.json"
ROOT = "/"

# Protocols whose directory listings cannot be trusted to show every child.
_UNLISTABLE_PROTOCOLS = frozenset({"http", "https"})

# Positions in a Zarr V3 array document that hold a named configuration
# ({"name": ..., "configuration": ...}): the chunk grid, chunk key encoding,
# an extension data type, each codec and storage transformer, and the codecs
# nested in a codec's configuration (sharding, at any depth). The same
# positions in a member document inside consolidated metadata also count.
_NAMED_CONFIGURATION = re.compile(
    r"(/consolidated_metadata/metadata/[^/]+)?"
    r"(/(chunk_grid|chunk_key_encoding|data_type)"
    r"|/(storage_transformers|codecs(/\d+/configuration/(codecs|index_codecs))*)/\d+)"
)


@dataclass(frozen=True, slots=True)
class PatchOperation:
    """One RFC 6902 operation, plus the value it replaces or removes.

    ``value`` is the new value, ignored for ``remove``. ``old`` is the value in
    the first document, ignored for ``add``.
    """

    op: Literal["add", "remove", "replace"]
    path: str
    value: JSON = None
    old: JSON = None

    def to_json(self) -> list[dict[str, JSON]]:
        """Return the operation as RFC 6902 JSON objects.

        A ``replace`` or ``remove`` is preceded by a ``test`` operation that
        holds the old value, so the patch shows what changed and fails to apply
        to a document that does not hold that value.
        """
        if self.op == "add":
            return [{"op": "add", "path": self.path, "value": self.value}]
        test: dict[str, JSON] = {"op": "test", "path": self.path, "value": self.old}
        if self.op == "remove":
            return [test, {"op": "remove", "path": self.path}]
        return [test, {"op": "replace", "path": self.path, "value": self.value}]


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
        """Return the change as a JSON object with an RFC 6902 patch.

        NaN and infinite values are written as the strings ``"NaN"``,
        ``"Infinity"`` and ``"-Infinity"``, as Zarr V3 encodes them, so the
        output is strict JSON.
        """
        patch: list[JSON] = [item for op in self.patch for item in op.to_json()]
        document: dict[str, JSON] = {
            "path": self.path,
            "change": self.change,
            "node_type": self.node_type,
            "patch": patch,
        }
        sanitized = replace_json_invalid_floats(document)
        if not isinstance(sanitized, dict):
            raise TypeError("sanitizing a JSON object returned a non-object")
        return sanitized


def _join(root: str, relative: str) -> str:
    # An archive filesystem's root is "", where paths take no leading slash.
    if not root or not relative:
        return relative or root.rstrip("/") or root
    return f"{root.rstrip('/')}/{relative}"


def _node_path(relative: str) -> str:
    return "/" + relative if relative else ROOT


def _listed_protocols(fs: AbstractFileSystem) -> set[str]:
    """Return the protocols of the filesystem that answers directory listings.

    Wrappers such as caches (``simplecache::``), ``dir::`` and the async
    wrapper list through the filesystem they wrap, so they are unwrapped.
    Archive filesystems such as ``zip://`` list their own entries.
    """
    inner: object = fs
    while True:
        wrapped = getattr(inner, "fs", None) or getattr(inner, "sync_fs", None)
        if wrapped is None or wrapped is inner:
            break
        inner = wrapped
    protocol = getattr(inner, "protocol", ())
    return {protocol} if isinstance(protocol, str) else set(protocol)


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
    names = sorted(
        str(entry["name"]).rstrip("/").rsplit("/", 1)[-1]
        for entry in entries
        if entry.get("type") == "directory"
    )
    relatives = [f"{group}/{name}" if group else name for name in names]
    if not relatives:
        return {}
    paths = [_join(root, f"{relative}/{ZARR_JSON}") for relative in relatives]
    # cat_ranges reads each path literally and returns results in input order.
    # cat would expand names holding glob characters such as "[" or "*".
    nones: list[int | None] = [None] * len(paths)
    results = fs.cat_ranges(paths, nones, nones, on_error="return")
    children: dict[str, dict[str, JSON]] = {}
    for relative, raw in zip(relatives, results, strict=True):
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
    HTTP URLs are rejected, because HTTP has no reliable directory listing.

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
    if _listed_protocols(fs) & _UNLISTABLE_PROTOCOLS:
        raise ValueError(f"{url}: HTTP stores cannot be listed; use an s3:// or local path")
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


def _renamed(before: dict[str, JSON], after: dict[str, JSON], pointer: str) -> bool:
    """Whether two named configurations (codecs, chunk grids, ...) differ in name."""
    return (
        _NAMED_CONFIGURATION.fullmatch(pointer) is not None
        and "name" in before
        and "name" in after
        and not _equal(before["name"], after["name"])
    )


def diff_json(before: JSON, after: JSON, pointer: str = "") -> list[PatchOperation]:
    """Return an RFC 6902 patch that turns ``before`` into ``after``.

    Objects are compared key by key, except that a named configuration of a
    Zarr V3 array document (a codec, the chunk grid, ...) is replaced whole
    when its ``name`` changes. Arrays of the same length are compared element by element.
    An array whose length changed is replaced whole.
    """
    if (
        isinstance(before, dict)
        and isinstance(after, dict)
        and not _renamed(before, after, pointer)
    ):
        removed = [
            PatchOperation("remove", f"{pointer}/{_escape(key)}", old=before[key])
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
    return [PatchOperation("replace", pointer, after, old=before)]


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
        also matches every pointer below it. It does not look inside the value
        of an operation, so a matching key inside a value that is added or
        replaced whole is still reported. A node whose remaining patch is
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


def _parent(path: str) -> str:
    return path.rsplit("/", 1)[0] or ROOT


def _subtree_tops(changes: Sequence[NodeChange]) -> list[tuple[NodeChange, int]]:
    """Fold added and removed nodes into the top node of each added or removed subtree.

    Returns each change that is not inside a subtree added or removed whole,
    with the number of nodes folded into it.
    """
    kinds = {change.path: change.change for change in changes}
    tops: dict[str, tuple[NodeChange, int]] = {}
    # Sorted by path, every ancestor comes before its descendants.
    for change in sorted(changes, key=lambda c: c.path):
        top = change.path
        if change.change != "changed":
            while top != ROOT and kinds.get(_parent(top)) == change.change:
                top = _parent(top)
        if top == change.path:
            tops[top] = (change, 0)
        else:
            head, folded = tops[top]
            tops[top] = (head, folded + 1)
    return list(tops.values())


def _short(value: JSON, limit: int = 160) -> str:
    # Non-finite floats print as bare NaN / Infinity, unlike the strings "NaN" / "Infinity".
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _below(folded: int) -> str:
    if not folded:
        return ""
    return "1 node below" if folded == 1 else f"{folded} nodes below"


def _describe(op: PatchOperation) -> str:
    if op.op == "add":
        return _short(op.value)
    if op.op == "remove":
        return f"was {_short(op.old)}"
    return f"{_short(op.old)} -> {_short(op.value)}"


@dataclass(slots=True)
class SummaryRow:
    """Changes that repeat across nodes or keys.

    For added and removed nodes, ``pointer`` is the node type and ``example``
    counts the nodes folded into each subtree. For changed nodes, ``change``
    is the patch operation and ``pointer`` is a pattern: numeric segments (array
    indices, or object keys made of digits) become ``*``, and so does one
    attribute key that varies below a common leaf.
    """

    change: str
    pointer: str
    nodes: list[str] = field(default_factory=list)
    example: str = ""
    pointers: set[str] = field(default_factory=set)


_INDEX = re.compile(r"(?<=/)\d+(?=/|$)")


def _merge_varying_keys(rows: dict[tuple[str, str], SummaryRow]) -> None:
    """Merge rows whose pointers differ in one attribute key that is not the last segment.

    Only keys below ``/attributes`` are merged, since the other fields of a
    Zarr document each mean something different. A pointer that already holds
    a ``*`` is not merged again, so each row has at most one merged key.
    """
    depth = max((pointer.count("/") for _, pointer in rows), default=0)
    for position in range(depth - 1, 1, -1):
        groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for kind, pointer in rows:
            segments = pointer.split("/")
            if kind in ("added", "removed") or len(segments) <= position + 1:
                continue
            if segments[1] != "attributes" or "*" in segments:
                continue
            segments[position] = "*"
            groups.setdefault((kind, "/".join(segments)), []).append((kind, pointer))
        for key, members in groups.items():
            if len(members) < 2:
                continue
            merged = rows.get(key) or SummaryRow(key[0], key[1])
            for member in sorted(members, key=lambda m: m[1]):
                row = rows.pop(member)
                merged.example = merged.example or row.example
                merged.nodes.extend(node for node in row.nodes if node not in merged.nodes)
                merged.pointers |= row.pointers
            rows[key] = merged


def summarize(changes: Sequence[NodeChange]) -> list[SummaryRow]:
    """Group changes that repeat across nodes or object keys.

    Rows are sorted by node count, then by pointer count, largest first.
    """
    rows: dict[tuple[str, str], SummaryRow] = {}
    for change, folded in _subtree_tops(changes):
        if change.change == "changed":
            entries = [(op.op, _INDEX.sub("*", op.path), op) for op in change.patch]
        else:
            entries = [(change.change, change.node_type, None)]
        for kind, pointer, op in entries:
            row = rows.setdefault((kind, pointer), SummaryRow(kind, pointer))
            if change.path not in row.nodes:
                row.nodes.append(change.path)
            if op is None:
                row.example = row.example or _below(folded)
                row.pointers.add(change.path)
            else:
                row.example = row.example or _describe(op)
                row.pointers.add(op.path)
    _merge_varying_keys(rows)
    return sorted(
        rows.values(), key=lambda r: (-len(r.nodes), -len(r.pointers), r.pointer, r.change)
    )


def format_changes(changes: Sequence[NodeChange]) -> str:
    """Render changes as plain text, one block per node.

    Nodes inside a subtree added or removed whole are counted, not listed.
    """
    lines: list[str] = []
    for change, folded in _subtree_tops(changes):
        below = f", {_below(folded)}" if folded else ""
        if change.change == "added":
            lines.append(f"+ {change.path} ({change.node_type}{below})")
        elif change.change == "removed":
            lines.append(f"- {change.path} ({change.node_type}{below})")
        else:
            lines.append(f"~ {change.path} ({change.node_type})")
            lines.extend(f"    {op.op} {op.path} {_describe(op)}" for op in change.patch)
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _nodes_cell(nodes: list[str], limit: int = 3) -> str:
    shown = ", ".join(f"`{_cell(node)}`" for node in nodes[:limit])
    return shown if len(nodes) <= limit else f"{shown} and {len(nodes) - limit} more"


def format_summary(changes: Sequence[NodeChange]) -> str:
    """Render :func:`summarize` as a Markdown table.

    Returns an empty string when there are no changes.
    """
    rows = summarize(changes)
    if not rows:
        return ""
    lines = [
        "| change | pointer | keys | nodes | example |",
        "|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {row.change} | `{_cell(row.pointer)}` | {len(row.pointers)} "
        f"| {_nodes_cell(row.nodes)} | {_cell(row.example)} |"
        for row in rows
    )
    return "\n".join(lines)
