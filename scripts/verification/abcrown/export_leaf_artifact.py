#!/usr/bin/env python3
"""Export TorchLean alpha-beta-CROWN-style leaf artifacts.

This script writes the artifacts that TorchLean's `abcrown_leaf_artifact_v0_1` checker reads. It
does not run alpha-beta-CROWN. It converts a small raw leaf/domain dump from an external verifier
into the JSON schema read by:

  `scripts/lake.sh exe verify -- abcrown-leaf <artifact.json>`

For external integrations, import `write_abcrown_leaf_artifact` and pass the root box plus
terminal leaves. If `out_path` is omitted, the helper writes to the path in the
`ABCROWN_ARTIFACT_OUT` environment variable.

Every number is carried exactly, since the checker compares the rationals the decimals denote. A
JSON number is read as a `Decimal`; from Python, an integer, a binary float of any width (its exact
integer ratio, with no binary64 step) and a fraction with a finite decimal expansion are read as the
rational they hold. Each is written back as the same rational. Witnesses are chosen by exact
comparison. Booleans, numeric strings and fractions such as 1/3 are refused.
"""

from __future__ import annotations

import argparse
import json
import numbers
import os
import subprocess
import sys
import warnings
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, Context, Decimal, Inexact, Rounded
from fractions import Fraction
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Mapping, Sequence


FORMAT = "abcrown_leaf_artifact_v0_1"
ENV_OUT = "ABCROWN_ARTIFACT_OUT"
# The context of exact decimal arithmetic: a result it would round raises instead.
_EXACT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[Inexact, Rounded])
# What `_get_optional` returns for a field that a record does not give, unlike a JSON `null`.
_MISSING = object()


class ArtifactExportError(ValueError):
    """Raised when a raw verifier dump cannot be converted into the TorchLean schema."""


def _as_object(value: Any, ctx: str) -> Mapping[str, Any]:
    """Return `value` as a JSON object or raise a useful exporter error."""

    if not isinstance(value, Mapping):
        raise ArtifactExportError(f"{ctx}: expected JSON object")
    return value


def _get_any(obj: Mapping[str, Any], names: Sequence[str], ctx: str) -> Any:
    """Return the value `obj` gives under the spellings `names`, read as `_get_optional` does.

    A record with none of the spellings raises `ArtifactExportError`.
    """

    value = _get_optional(obj, names, ctx)
    if value is _MISSING:
        joined = ", ".join(names)
        raise ArtifactExportError(f"{ctx}: expected one of fields: {joined}")
    return value


def _same(a: Any, b: Any) -> bool:
    """Whether two raw values are one value for the exporter.

    Objects and lists agree entry by entry, numbers by the exact value `_number` reads, and any
    other value only with one of its own type: `true` is not `1`, nor `"1"`. So a value that agrees
    with a valid one is valid too.
    """

    if isinstance(a, Mapping) or isinstance(b, Mapping):
        return (isinstance(a, Mapping) and isinstance(b, Mapping) and a.keys() == b.keys()
                and all(_same(a[key], b[key]) for key in a))
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(map(_same, a, b)))
    try:
        return _number(a, "") == _number(b, "")
    except ArtifactExportError:
        return type(a) is type(b) and a == b


def _get_optional(obj: Mapping[str, Any], names: Sequence[str], ctx: str) -> Any:
    """Return the value `obj` gives under the spellings `names` of one field, or `_MISSING`.

    A field given as `null` is given: its value is `None`, which every reader of a value refuses,
    so a `null` never stands for an absent field. Two spellings that are not the same value
    (`_same`) raise `ArtifactExportError` naming both keys, since reading either one would
    silently drop the other, and the one read is validated for both.
    """

    present = [name for name in names if name in obj]
    for name in present[1:]:
        if not _same(obj[name], obj[present[0]]):
            raise ArtifactExportError(
                f"{ctx}: fields {present[0]} and {name} give different values"
            )
    return obj[present[0]] if present else _MISSING


def _decimal_of_ratio(numerator: int, denominator: int, item: Any, ctx: str) -> Decimal:
    """The `Decimal` equal to `numerator / denominator`, which needs a denominator of the form
    `2 ^ a * 5 ^ b` once in lowest terms; any other is refused, since its decimal never ends."""

    ratio = Fraction(numerator, denominator)
    rest, twos, fives = ratio.denominator, 0, 0
    while rest % 2 == 0:
        rest, twos = rest // 2, twos + 1
    while rest % 5 == 0:
        rest, fives = rest // 5, fives + 1
    if rest != 1:
        # The ratio is not shown: Python refuses to write an integer of more than 4300 digits.
        raise ArtifactExportError(
            f"{ctx}: expected a number with a finite decimal expansion, got a {type(item).__name__}"
            " whose denominator has a prime factor other than 2 and 5"
        )
    scale = max(twos, fives)
    # `Decimal(int)` and `scaleb` in the exact context read no decimal text, so no length limit
    # applies, and neither rounds.
    coefficient = ratio.numerator * 2 ** (scale - twos) * 5 ** (scale - fives)
    return Decimal(coefficient).scaleb(-scale, _EXACT)


def _number(item: Any, ctx: str) -> Decimal:
    """Return the finite number `item` as the exact `Decimal` it denotes.

    A `Decimal` (how `_read_json` reads a JSON number) and an integer are taken as they are. A
    binary float of any width (Python's, numpy's `float32` or `longdouble`) is read from its exact
    integer ratio, and a fraction from its numerator and denominator, as the rational it holds;
    a fraction must have a finite decimal expansion (1/5, not 1/3). Booleans, strings, nonfinite
    values and real types with no exact ratio are refused.
    """

    if isinstance(item, Decimal):
        value = item
    elif isinstance(item, bool):
        raise ArtifactExportError(f"{ctx}: expected number, got {item!r}")
    elif isinstance(item, numbers.Integral):
        value = Decimal(int(item))
    elif isinstance(item, numbers.Rational):
        value = _decimal_of_ratio(item.numerator, item.denominator, item, ctx)
    elif isinstance(item, numbers.Real) and hasattr(item, "as_integer_ratio"):
        try:
            numerator, denominator = item.as_integer_ratio()
        except (OverflowError, ValueError) as exc:
            raise ArtifactExportError(f"{ctx}: expected finite number, got {item!r}") from exc
        value = _decimal_of_ratio(numerator, denominator, item, ctx)
    else:
        raise ArtifactExportError(f"{ctx}: expected number, got {item!r}")
    if not value.is_finite():
        raise ArtifactExportError(f"{ctx}: expected finite number, got {item!r}")
    return value


def _number_list(value: Any, ctx: str) -> list[Decimal]:
    """Parse a flat JSON number list."""

    if not isinstance(value, list):
        raise ArtifactExportError(f"{ctx}: expected a list of numbers")
    return [_number(item, f"{ctx}[{i}]") for i, item in enumerate(value)]


def _number_list_or_scalar(value: Any, dim: int, ctx: str) -> list[Decimal]:
    """Parse a threshold vector, accepting a scalar by broadcasting it to `dim`."""

    if isinstance(value, list):
        return _number_list(value, ctx)
    return [_number(value, ctx)] * dim


def _parse_csv_numbers(text: str, ctx: str) -> list[Decimal]:
    """Parse a comma-separated list of JSON numbers from the command line."""

    if not text.strip():
        raise ArtifactExportError(f"{ctx}: expected at least one number")
    parts = []
    for i, part in enumerate(text.split(",")):
        try:
            parts.append(_read_json_text(part))
        except (JSONDecodeError, ArtifactExportError) as exc:
            raise ArtifactExportError(f"{ctx}[{i}]: expected number, got {part!r}") from exc
    return _number_list(parts, ctx)


def _best_witness(lb: Sequence[Decimal], threshold: Sequence[Decimal]) -> int:
    """Return the coordinate with the largest positive exact `lb - threshold` margin."""

    if len(lb) != len(threshold):
        raise ArtifactExportError(
            f"leaf: lb and threshold lengths differ ({len(lb)} vs {len(threshold)})"
        )
    if not lb:
        raise ArtifactExportError("leaf: lb/threshold vectors must be nonempty")
    margins = [Fraction(a) - Fraction(b) for a, b in zip(lb, threshold)]
    idx = max(range(len(margins)), key=lambda i: margins[i])
    if not margins[idx] > 0:
        raise ArtifactExportError(
            "leaf: no verified witness found; expected some coordinate with lb > threshold"
        )
    return idx


def _box_root_from_leaves(
    leaves: Sequence[Mapping[str, Any]],
) -> tuple[list[Decimal], list[Decimal]]:
    """Derive a root box from the componentwise min/max over leaves."""

    if not leaves:
        raise ArtifactExportError("cannot infer root from an empty leaf list")
    root_lo = _number_list(_get_any(leaves[0], LEAF_LO_FIELDS, "leaf[0]"), "leaf[0].lo")
    root_hi = _number_list(_get_any(leaves[0], LEAF_HI_FIELDS, "leaf[0]"), "leaf[0].hi")
    for idx, leaf in enumerate(leaves[1:], start=1):
        lo = _number_list(_get_any(leaf, LEAF_LO_FIELDS, f"leaf[{idx}]"), f"leaf[{idx}].lo")
        hi = _number_list(_get_any(leaf, LEAF_HI_FIELDS, f"leaf[{idx}]"), f"leaf[{idx}].hi")
        if len(lo) != len(root_lo) or len(hi) != len(root_hi):
            raise ArtifactExportError(f"leaf[{idx}]: input dimension does not match first leaf")
        root_lo = [min(a, b) for a, b in zip(root_lo, lo)]
        root_hi = [max(a, b) for a, b in zip(root_hi, hi)]
    return root_lo, root_hi


LEAF_LO_FIELDS = ("lo", "input_lo", "x_L", "x_l", "domain_lo", "lower")
LEAF_HI_FIELDS = ("hi", "input_hi", "x_U", "x_u", "domain_hi", "upper")
LEAF_LB_FIELDS = ("lb", "lower_bound", "lower_bounds", "output_lb", "margin_lb")
LEAF_THRESHOLD_FIELDS = ("threshold", "thresholds", "rhs", "unsafe_threshold")
LEAF_LIST_FIELDS = ("leaves", "domains", "verified_domains", "terminal_domains")


def _has_box_fields(obj: Mapping[str, Any]) -> bool:
    """Return whether `obj` carries both endpoints of an input box under any accepted alias."""

    return (
        any(name in obj for name in LEAF_LO_FIELDS)
        and any(name in obj for name in LEAF_HI_FIELDS)
    )


def _declared_root(
    top: Mapping[str, Any], *, single: bool
) -> tuple[list[Decimal], list[Decimal]] | None:
    """The root box that `top` declares, or None.

    A dump may declare its root as a `root` object and as top-level bounds. Every declaration is
    read, and they must be the same box, since keeping one would drop the domain the other states.
    A single leaf's `input_lo` and `x_L` are its own box, not a root.
    """

    roots: list[tuple[str, list[Decimal], list[Decimal]]] = []
    root_obj = _get_optional(top, ("root", "input_box"), "top-level")
    if root_obj is not _MISSING:
        root = _as_object(root_obj, "root")
        roots.append((
            "the root object",
            _number_list(_get_any(root, ("lo", "x_L", "lower"), "root"), "root.lo"),
            _number_list(_get_any(root, ("hi", "x_U", "upper"), "root"), "root.hi"),
        ))
    lo_names = ("root_lo",) if single else ("root_lo", "input_lo", "x_L")
    hi_names = ("root_hi",) if single else ("root_hi", "input_hi", "x_U")
    root_lo_raw = _get_optional(top, lo_names, "top-level")
    root_hi_raw = _get_optional(top, hi_names, "top-level")
    if (root_lo_raw is _MISSING) != (root_hi_raw is _MISSING):
        raise ArtifactExportError("root requires both bounds")
    if root_lo_raw is not _MISSING:
        roots.append((
            "the top-level bounds",
            _number_list(root_lo_raw, "root.lo"),
            _number_list(root_hi_raw, "root.hi"),
        ))
    for where, lo, hi in roots[1:]:
        if (lo, hi) != roots[0][1:]:
            raise ArtifactExportError(
                f"top-level: {roots[0][0]} and {where} declare different roots"
            )
    return roots[0][1:] if roots else None


def normalize_leaf(
    leaf: Mapping[str, Any],
    *,
    index: int,
    input_dim: int,
    default_threshold: Any,
) -> dict[str, Any]:
    """Normalize one raw external leaf into TorchLean's artifact schema.

    `default_threshold` is the threshold of a leaf that gives none, or `_MISSING`.
    """

    ctx = f"leaf[{index}]"
    lo = _number_list(_get_any(leaf, LEAF_LO_FIELDS, ctx), f"{ctx}.lo")
    hi = _number_list(_get_any(leaf, LEAF_HI_FIELDS, ctx), f"{ctx}.hi")
    if len(lo) != input_dim or len(hi) != input_dim:
        raise ArtifactExportError(
            f"{ctx}: input dimension mismatch; expected {input_dim}, got lo={len(lo)} hi={len(hi)}"
        )
    for i, (a, b) in enumerate(zip(lo, hi)):
        if a > b:
            raise ArtifactExportError(f"{ctx}: invalid box at coordinate {i}: lo={a} > hi={b}")

    lb = _number_list(_get_any(leaf, LEAF_LB_FIELDS, ctx), f"{ctx}.lb")
    threshold_raw = _get_optional(leaf, LEAF_THRESHOLD_FIELDS, ctx)
    if threshold_raw is _MISSING:
        if default_threshold is _MISSING:
            raise ArtifactExportError(
                f"{ctx}: missing threshold; provide leaf threshold or top-level default_threshold"
            )
        threshold_raw = default_threshold
    threshold = _number_list_or_scalar(threshold_raw, len(lb), f"{ctx}.threshold")
    witness_idx = _best_witness(lb, threshold)

    return {
        "lo": lo,
        "hi": hi,
        "lb": lb,
        "threshold": threshold,
        "witness_idx": witness_idx,
    }


def build_abcrown_leaf_artifact(
    raw: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    root_lo: Sequence[Any] | None = None,
    root_hi: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build a TorchLean `abcrown_leaf_artifact_v0_1` object from a raw leaf dump.

    A dump that already carries the TorchLean format tag is returned unchanged, so re-exporting an
    artifact is a no-op.  The checker reads only its `root` and each leaf's `lo`, `hi`, `lb` and
    `threshold`, so the shortcut first reads every other spelling of those fields as the ordinary
    path does and refuses the artifact where one states something else: top-level root bounds
    beside `root` must be the same box, or the artifact would declare a domain that the checker
    does not certify.  That shortcut cannot honour a caller-supplied root box, so it is skipped
    whenever one is given, and the ordinary path re-normalizes the artifact's leaves under the
    caller's root.  Silently keeping the artifact's own root would discard the property domain the
    caller passed in, and that domain is what a robustness claim is about.

    The root box is, in this order, the one passed in, the one the dump records, or else the hull
    of the leaves, with a warning: a hull says nothing about the points of the property domain
    outside it.  A dump may record its root as a `root` object and as top-level bounds; then the
    two must be the same box, or the dump is refused.  A dump that is a single leaf keeps its other
    fields as the envelope, so its root and `default_threshold` are read as a list's are.  Only its
    own box fields are not read as a root there, since they are the leaf's.
    """

    if (root_lo is None) != (root_hi is None):
        raise ArtifactExportError(
            "root override requires both bounds; pass root_lo and root_hi together"
        )

    if isinstance(raw, Mapping) and raw.get("format") == FORMAT and root_lo is None:
        _declared_root(raw, single=False)
        leaves_value = _get_optional(raw, LEAF_LIST_FIELDS, "top-level")
        for i, leaf in enumerate(leaves_value if isinstance(leaves_value, list) else []):
            if isinstance(leaf, Mapping):
                for names in (LEAF_LO_FIELDS, LEAF_HI_FIELDS, LEAF_LB_FIELDS,
                              LEAF_THRESHOLD_FIELDS):
                    _get_optional(leaf, names, f"leaf[{i}]")
        return dict(raw)

    single = False
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        leaves_raw = [_as_object(item, f"leaf[{i}]") for i, item in enumerate(raw)]
        top: Mapping[str, Any] = {}
    else:
        top = _as_object(raw, "top-level")
        leaves_value = _get_optional(top, LEAF_LIST_FIELDS, "top-level")
        if leaves_value is not _MISSING:
            # A dump that carries a domain list is a branch-and-bound run, even when the top
            # level also carries x_L/x_U, which are then read as the root box. alpha-beta-CROWN
            # writes both, so the list is read first: the single-leaf reading would silently drop
            # every domain.
            if not isinstance(leaves_value, list):
                raise ArtifactExportError("top-level leaves/domains field must be a list")
            leaves_raw = [_as_object(item, f"leaf[{i}]") for i, item in enumerate(leaves_value)]
        elif _has_box_fields(top):
            leaves_raw = [top]
            single = True
        else:
            # Neither a domain list nor a leaf box.  Name the list aliases, since that is the
            # field a producer is most likely to have called something else.
            joined = ", ".join(LEAF_LIST_FIELDS)
            raise ArtifactExportError(f"top-level: expected one of fields: {joined}")

    if root_lo is None or root_hi is None:
        declared = _declared_root(top, single=single)
        if declared is not None:
            root_lo, root_hi = declared
        else:
            warnings.warn(
                "no root box given: the root is the hull of the leaves, so the artifact "
                "says nothing about the property domain outside them",
                stacklevel=2,
            )
            root_lo, root_hi = _box_root_from_leaves(leaves_raw)

    root_lo = _number_list(list(root_lo), "root.lo")
    root_hi = _number_list(list(root_hi), "root.hi")
    if len(root_lo) != len(root_hi):
        raise ArtifactExportError(
            f"root dimension mismatch; lo has {len(root_lo)} entries, hi has {len(root_hi)}"
        )
    for i, (a, b) in enumerate(zip(root_lo, root_hi)):
        if a > b:
            raise ArtifactExportError(f"root coordinate {i}: lo={a} > hi={b}")

    # A single leaf's `threshold` is its own, which `normalize_leaf` reads first.
    default_names = ("default_threshold",)
    if not single:
        default_names += ("threshold", "thresholds", "rhs")
    default_threshold = _get_optional(top, default_names, "top-level")
    if default_threshold is not _MISSING:
        # Read now, so a default that no leaf takes is validated too.
        _number_list_or_scalar(default_threshold, 1, "top-level.default_threshold")
    leaves = [
        normalize_leaf(
            leaf,
            index=i,
            input_dim=len(root_lo),
            default_threshold=default_threshold,
        )
        for i, leaf in enumerate(leaves_raw)
    ]

    return {
        "format": FORMAT,
        "input_dim": len(root_lo),
        "root": {"lo": root_lo, "hi": root_hi},
        "leaves": leaves,
    }


def write_abcrown_leaf_artifact(
    *,
    root_lo: Sequence[Any] | None,
    root_hi: Sequence[Any] | None,
    leaves: Sequence[Mapping[str, Any]],
    out_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Write a TorchLean leaf artifact.

    If `out_path` is omitted, `ABCROWN_ARTIFACT_OUT` supplies the output path. Call it from an
    instrumented external verifier once it has terminal leaf boxes and lower bounds.
    """

    output = out_path or os.environ.get(ENV_OUT, "")
    if not output:
        raise ArtifactExportError(f"no output path supplied; pass out_path or set {ENV_OUT}")
    out = Path(output)
    artifact = build_abcrown_leaf_artifact(list(leaves), root_lo=root_lo, root_hi=root_hi)
    _write_json(out, artifact)
    return out


def _refuse_constant(name: str) -> Any:
    """Refuse the non-JSON constants `NaN`, `Infinity` and `-Infinity` that `json` accepts."""

    raise ArtifactExportError(f"expected a finite JSON number, got {name}")


def _object_of_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """The JSON object of the key-value `pairs`, refusing a key given twice, as the checker does:
    keeping either value would let the artifact state one box and the checker read another."""

    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ArtifactExportError(f"repeated key {key!r} in a JSON object")
        obj[key] = value
    return obj


def _read_json_text(text: str) -> Any:
    """Parse JSON `text`, reading every number as the exact `Decimal` it spells.

    An integer is read as a `Decimal` too, since Python refuses to read one of more than 4300
    digits as an `int`. An object that gives a key twice is refused.
    """

    return json.loads(text, parse_float=Decimal, parse_int=Decimal,
                      parse_constant=_refuse_constant, object_pairs_hook=_object_of_pairs)


def _read_json(path: Path) -> Any:
    """Read JSON or newline-delimited JSON leaves from `path`."""

    text = path.read_text(encoding="utf-8")
    try:
        return _read_json_text(text)
    except JSONDecodeError:
        leaves = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                leaves.append(_read_json_text(stripped))
            except JSONDecodeError as exc:
                raise ArtifactExportError(
                    f"{path}:{lineno}: expected JSON object line in JSONL dump"
                ) from exc
        if not leaves:
            raise ArtifactExportError(f"{path}: empty JSON/JSONL input")
        return leaves


def _render(value: Any, depth: int = 0) -> str:
    """Render `value` as JSON with sorted keys, one entry per line, numbers exactly.

    `json.dumps` cannot write a `Decimal`, and a float would round it, so the numbers of the
    artifact are written by their exact decimal text (which is a JSON number for every finite
    `Decimal`).
    """

    pad, inner = "  " * depth, "  " * (depth + 1)
    if isinstance(value, Mapping):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(key)}: {_render(value[key], depth + 1)}"
                 for key in sorted(value)]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, list):
        if not value:
            return "[]"
        return "[\n" + ",\n".join(inner + _render(item, depth + 1) for item in value) + f"\n{pad}]"
    if isinstance(value, (Decimal, numbers.Number)) and not isinstance(value, bool):
        return str(_number(value, "artifact"))
    return json.dumps(value)


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    """Write JSON to `path`."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render(obj) + "\n", encoding="utf-8")


def _print_hook() -> None:
    """Print a short integration snippet for external verifier instrumentation."""

    print(
        """\
from scripts.verification.abcrown.export_leaf_artifact import write_abcrown_leaf_artifact

# Call this after the external verifier has collected terminal verified leaves.
# Each leaf should contain lo/hi input-box bounds, lb lower bounds, and threshold(s).
write_abcrown_leaf_artifact(
    root_lo=root_lo,
    root_hi=root_hi,
    leaves=terminal_leaves,
)
"""
    )


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Raw external leaf/domain JSON dump.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output artifact path. Defaults to ${ENV_OUT} if set.",
    )
    parser.add_argument("--root-lo", help="Override root lower box as comma-separated numbers.")
    parser.add_argument("--root-hi", help="Override root upper box as comma-separated numbers.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run `scripts/lake.sh exe verify -- abcrown-leaf` on the exported artifact.",
    )
    parser.add_argument(
        "--print-hook",
        action="store_true",
        help="Print the importable Python hook for external verifier instrumentation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.print_hook:
        _print_hook()
        return 0
    if args.input is None:
        raise ArtifactExportError("--input is required unless --print-hook is used")

    out = args.out or os.environ.get(ENV_OUT)
    if not out:
        raise ArtifactExportError(f"missing --out; pass --out or set {ENV_OUT}")
    root_lo = _parse_csv_numbers(args.root_lo, "--root-lo") if args.root_lo is not None else None
    root_hi = _parse_csv_numbers(args.root_hi, "--root-hi") if args.root_hi is not None else None

    raw = _read_json(args.input)
    artifact = build_abcrown_leaf_artifact(raw, root_lo=root_lo, root_hi=root_hi)
    out_path = Path(out)
    _write_json(out_path, artifact)
    print(f"Wrote TorchLean alpha-beta-CROWN-style leaf artifact to {out_path}", flush=True)

    if args.check:
        root = Path(__file__).resolve().parents[3]
        subprocess.run(
            [str(root / "scripts/lake.sh"), "exe", "verify", "--",
             "abcrown-leaf", str(out_path.resolve())],
            cwd=root,
            check=True,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ArtifactExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
