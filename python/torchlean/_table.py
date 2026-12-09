"""Lean's operator table, the codec facts and pointwise forms the Python captures read from Lean.

`op_table(checker)` returns the JSON of `IR.opTable` for the 13 dtypes in `DTYPES`: the
artifact format name, the codec record version, each dtype's JSON and the typed forms of every
pointwise operator. It also holds the codes the codec writes for division rounding, GELU
approximation, reductions, pools, scatters, square root policies, bitcast words and cast sources.
A capture reads it from the caller's checker, so a `checker=` argument supplies the table too. A
table whose codec record version differs from `_VERSION` is rejected: the captures name operators
by the tags of that version, so such a checker would decode none of their records. The same holds
for a control-flow artifact version other than `_FLOW_VERSION`, the layout `_flow.lower` writes.

The table is checked when it is read: each field of `_FIELDS` of its type and the JSON of every
dtype of `DTYPES`. Every capture of the process shares the cached table, so its objects and arrays
are immutable; a `copy.copy` or `copy.deepcopy` of one is a plain, mutable `dict` or `list`.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, NoReturn

from ._checker import Checker

DTYPES = ("float16", "bfloat16", "float32", "float64", "bool", "int8", "int16", "int32",
          "int64", "uint8", "uint16", "uint32", "uint64")

# The fields of an op table and their JSON types (an integer is never a Boolean).
_FIELDS = (("format", str), ("version", int), ("flow_version", int), ("dtypes", dict),
           ("codes", dict), ("pointwise", dict))

# The codec record version the captures write, Lean's `Op.Wire.formatVersion`.
_VERSION = 20

# The control-flow artifact version `_flow.lower` writes, Lean's `Flow.formatVersion`.
_FLOW_VERSION = 1

# Cache by the resolved checker choice and optional table file. Environment overrides can change
# during a process, so a default argument alone does not identify the source of a table.
_TABLES: dict[tuple, dict] = {}


def _refuse(*args: object, **kwargs: object) -> NoReturn:
    raise TypeError("Lean's op table is shared by every capture and read-only: change a "
                    "copy.deepcopy of it")


class _Object(dict):
    """An immutable JSON object of the cached table; a copy of it is a plain `dict`."""

    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _refuse

    def __copy__(self) -> dict:
        return dict(self)

    def __deepcopy__(self, memo: dict) -> dict:
        return {key: copy.deepcopy(value, memo) for key, value in self.items()}

    def __reduce_ex__(self, protocol: Any) -> tuple:
        return dict, (dict(self),)


class _Array(list):
    """An immutable JSON array of the cached table; a copy of it is a plain `list`."""

    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse
    append = clear = extend = insert = pop = remove = reverse = sort = _refuse

    def __copy__(self) -> list:
        return list(self)

    def __deepcopy__(self, memo: dict) -> list:
        return [copy.deepcopy(value, memo) for value in self]

    def __reduce_ex__(self, protocol: Any) -> tuple:
        return list, (list(self),)


def _frozen(value: Any) -> Any:
    """Parsed JSON `value` with each object and array replaced by a read-only one."""
    if isinstance(value, dict):
        return _Object((key, _frozen(item)) for key, item in value.items())
    if isinstance(value, list):
        return _Array(_frozen(item) for item in value)
    return value


def _checked(table: Any) -> dict:
    """Return `table` if it is an op table of the versions the captures write; raise otherwise."""
    if not isinstance(table, dict):
        raise RuntimeError("the checker did not produce a TorchLean op table")

    def field(name: str, kind: type) -> Any:
        value = table.get(name)
        if not isinstance(value, kind) or isinstance(value, bool):
            raise RuntimeError(f"the checker's op table has no {kind.__name__} field {name!r}")
        return value

    # The codec version comes first: a table of another version may lack the other fields, and
    # the remedy is the same either way.
    if field("version", int) != _VERSION:
        raise RuntimeError(
            f"the checker reads codec records of version {table['version']}, and these "
            f"captures write version {_VERSION}: rebuild the checker "
            "(scripts/lake.sh build verify)")
    for name, kind in _FIELDS:
        field(name, kind)
    # A dtype's JSON (Lean's `DType.toJson`) is a string or an object.
    missing = [name for name in DTYPES if not isinstance(table["dtypes"].get(name), (str, dict))]
    if missing:
        raise RuntimeError(f"the checker's op table has no JSON for {', '.join(missing)}")
    if table["flow_version"] != _FLOW_VERSION:
        raise RuntimeError(
            f"the checker reads control-flow artifacts of version {table['flow_version']}, and "
            f"these captures write version {_FLOW_VERSION}: rebuild the checker "
            "(scripts/lake.sh build verify)")
    return table


def _file_key(path: str | Path) -> tuple:
    path = Path(path).resolve()
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (str(path),)
    return (str(path), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


def _key(checker: str | Path | Sequence[str] | None) -> tuple:
    # `Checker` raises TypeError for a malformed command, so only a valid command forms a key.
    if checker is None:
        return (None, _file_key(Path(__file__).resolve().parents[2] / ".lake/build/bin/verify"),
                ("ir",))
    if isinstance(checker, (str, Path)):
        command = (str(checker), "ir")
    else:
        Checker(checker)
        command = tuple(checker)
    return (_file_key(shutil.which(command[0]) or command[0]), command[1:])


def op_table(checker: str | Path | Sequence[str] | None = None) -> dict:
    """Return the parsed op table for `DTYPES`, read-only and cached until its source changes.

    The table is the file named by `TORCHLEAN_OP_TABLE` when that variable is set, else the one
    `Checker(checker).op_table` returns, `checker` as in `torchlean.verify`: None finds
    `TORCHLEAN_VERIFY`, else the native `_torchlean.op_table`, else the local `verify` executable.
    """
    path = os.environ.get("TORCHLEAN_OP_TABLE")
    selected = checker if checker is not None else os.environ.get("TORCHLEAN_VERIFY")
    key = (_key(selected), _file_key(path) if path else None)
    table = _TABLES.get(key)
    if table is None:
        if path:
            text = Path(path).read_text(encoding="utf-8")
        else:
            with tempfile.TemporaryDirectory(prefix="torchlean-table-") as temporary:
                text = Checker(checker).op_table(DTYPES, Path(temporary))
        table = _frozen(_checked(json.loads(text)))
        _TABLES[key] = table
    return table


def op_record(tag: str, fields: list, table: dict) -> dict:
    """The codec record of the registered operator `tag` of `TorchLean.Op` (Lean's `Op.encode`):
    the record version of `table`, the tag and the fields in binder order."""
    return {"version": table["version"], "tag": tag, "fields": fields}
