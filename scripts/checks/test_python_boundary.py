"""Tests of the Python side of the Lean checker boundary: report validation in
`torchlean._checker.Checker.check` and op-table validation in `torchlean._table.op_table`.

A report must name the requested checks in order, give each finding a known status and a message,
and give the verdict `ok` exactly when every finding has its check's passing status; through the
executable, the exit status must be 0 exactly then. These cases send hand-made reports through
both transports, a stand-in `_torchlean` extension and a stand-in executable, and need no PyTorch.
An op table must have each field of its type, the JSON of every dtype the captures name and the
versions they write, and the cached table must be immutable at every depth.

With PyTorch installed, `torchlean.state` must give the bit representation of a lazily negated
view. With the
built `verify` executable (`$TORCHLEAN_VERIFY`, else `.lake/build/bin/verify`) too, captures checked
by it must keep the caller's grad mode, aliases, strides and lazy negation, reject or keep apart a
top-k mask of a wider dtype, and disclose the cutoff assumption of a partial top-k mask.

With JAX and the built `verify`, TorchLean's reverse mode of the import of
`lax.linalg.tridiagonal_solve` at the identity system, executed by the checker, must be finite and
agree with JAX's vjp, and the import of each StableHLO module of `scripts/checks/stablehlo/` must
give the outputs that its producer recorded.

A frontend counts as installed when it imports at its release in `scripts/checks/frontends.py` or a
later one. The cases that need a frontend or `verify` skip without them, and
`TORCHLEAN_REQUIRE_INTEROP=1` makes them fail, the other cases still running.
Run with `python3 -B scripts/checks/test_python_boundary.py`.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts/checks"))

import frontends  # noqa: E402
from torchlean import _checker, _table  # noqa: E402

#: The checker of the live captures, read before `main` clears `TORCHLEAN_VERIFY` for the stand-in
#: extension.
CHECKER = Path(os.environ.get("TORCHLEAN_VERIFY") or ROOT / ".lake/build/bin/verify")
HAS_TORCH = frontends.installed("torch")
HAS_JAX = frontends.installed("jax")
TORCH = frontends.requirement("torch")
JAX = frontends.requirement("jax")


def live(present: bool, reason: str):
    """The decorator of a class of live cases: it skips them unless `present`, and under
    `TORCHLEAN_REQUIRE_INTEROP=1` makes them fail instead, the other classes still running."""
    if present or os.environ.get("TORCHLEAN_REQUIRE_INTEROP") != "1":
        return unittest.skipUnless(present, reason)

    def failing(case: type) -> type:
        def setUpClass(cls) -> None:
            raise RuntimeError(f"TORCHLEAN_REQUIRE_INTEROP=1: {case.__name__} {reason}")

        case.setUpClass = classmethod(setUpClass)
        return case

    return failing


REQUESTS = ["types", "execute", "compare"]


def report(ok: bool, statuses: list[str | None], *, messages: bool = True) -> dict:
    """A report on `REQUESTS` with verdict `ok` and the finding statuses `statuses`."""
    findings = []
    for name, status in zip(REQUESTS, statuses):
        finding: dict = {"name": name}
        if status is not None:
            finding["status"] = status
        if messages:
            finding["message"] = f"{name}: {status}"
        findings.append(finding)
    return {"format": "torchlean.verification", "ok": ok, "checks": findings}


PASSING = ["checked", "executed", "compared"]

#: Reports the checker must reject, with the text of the error.
REFUSED = [
    ("a pass over failed checks", report(True, ["failed"] * 3), "verdict conflicts"),
    ("a failure over passed checks", report(False, PASSING), "verdict conflicts"),
    ("a pass over an unsupported check", report(True, PASSING[:2] + ["unsupported"]),
     "verdict conflicts"),
    ("another check's passing status", report(True, ["checked", "checked", "compared"]),
     "verdict conflicts"),
    ("a finding without a status", report(True, PASSING[:2] + [None]), "known status"),
    ("an unknown status", report(True, PASSING[:2] + ["ok"]), "known status"),
    ("findings without messages", report(True, PASSING, messages=False), "known status"),
]

#: Reports the checker must accept and return unchanged.
ACCEPTED = [
    ("every check passed", report(True, PASSING)),
    ("a failed check", report(False, PASSING[:2] + ["failed"])),
    ("an unsupported check", report(False, ["unsupported", "executed", "compared"])),
]


class NativeTransport(unittest.TestCase):
    """Reports from a stand-in `_torchlean` extension."""

    def checker(self, document: dict, requests: list[str] | None = None) -> _checker.Checker:
        """A checker whose extension returns `document`, appending each request it is sent to
        `requests`."""
        native = types.ModuleType("_torchlean")

        def check(source: str, request: str) -> str:
            if requests is not None:
                requests.append(request)
            return json.dumps(document)

        native.check = check
        native.op_table = lambda names: "{}"
        sys.modules["_torchlean"] = native
        self.addCleanup(sys.modules.pop, "_torchlean", None)
        return _checker.Checker(None)

    def test_refused(self) -> None:
        for label, document, text in REFUSED:
            with self.subTest(label), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(RuntimeError, text):
                    self.checker(document).check("{}", REQUESTS, Path(directory))

    def test_accepted(self) -> None:
        for label, document in ACCEPTED:
            with self.subTest(label), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(self.checker(document).check("{}", REQUESTS, Path(directory)),
                                 document)

    def test_request(self) -> None:
        """The extension is sent the checks and the NaN policy as one JSON object."""
        for bitwise in (False, True):
            sent: list[str] = []
            with self.subTest(bitwise=bitwise), tempfile.TemporaryDirectory() as directory:
                self.checker(ACCEPTED[0][1], sent).check("{}", REQUESTS, Path(directory),
                                                         bitwise=bitwise)
                self.assertEqual([json.loads(request) for request in sent],
                                 [{"checks": REQUESTS, "bitwise": bitwise}])


class ExecutableTransport(unittest.TestCase):
    """Reports from a stand-in executable, which exits with `status`."""

    def check(self, document: dict, status: int, *, bitwise: bool = False,
              flags: list[str] | None = None) -> dict:
        """Check through a stand-in that prints `document` and, unless `flags` is none, fails
        unless its arguments before the document's path are `flags`."""
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "checker.py"
            guard = "" if flags is None else (
                f"if sys.argv[1:-{len(REQUESTS) + 1}] != {flags!r}:\n    sys.exit(2)\n")
            script.write_text(f"import sys\n{guard}print({json.dumps(json.dumps(document))})\n"
                              f"sys.exit({status})\n", encoding="utf-8")
            return _checker.Checker([sys.executable, str(script)]).check(
                "{}", REQUESTS, Path(directory), bitwise=bitwise)

    def test_refused(self) -> None:
        for label, document, text in REFUSED:
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, text):
                self.check(document, 0 if document["ok"] else 1)

    def test_exit_status(self) -> None:
        for label, document, status in [("exit 0 on a failure", ACCEPTED[1][1], 0),
                                        ("exit 1 on a pass", ACCEPTED[0][1], 1)]:
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, "exit status"):
                self.check(document, status)

    def test_accepted(self) -> None:
        for label, document in ACCEPTED:
            with self.subTest(label):
                self.assertEqual(self.check(document, 0 if document["ok"] else 1), document)

    def test_request(self) -> None:
        """The executable is given `--bitwise` before the document exactly when it is set."""
        for bitwise, flags in ((False, []), (True, ["--bitwise"])):
            with self.subTest(bitwise=bitwise):
                self.assertEqual(self.check(ACCEPTED[0][1], 0, bitwise=bitwise, flags=flags),
                                 ACCEPTED[0][1])


class Passed(unittest.TestCase):
    """`passed`, which `torchlean.verify`'s compilation reads failures by."""

    def test_passing_statuses(self) -> None:
        for name, status in zip(REQUESTS, PASSING):
            self.assertTrue(_checker.passed({"name": name, "status": status}))
            self.assertFalse(_checker.passed({"name": name, "status": "failed"}))
        self.assertFalse(_checker.passed({"name": "execute", "status": "checked"}))
        self.assertFalse(_checker.passed({"name": "unknown", "status": "checked"}))


def op_table(**changes: object) -> dict:
    """A table of the shape of Lean's `IR.opTable`, with the fields `changes` replaced."""
    table = {"format": "torchlean.ir", "version": _table._VERSION,
             "flow_version": _table._FLOW_VERSION,
             "dtypes": {name: "bool" if name == "bool" else {"kind": "named", "name": name}
                        for name in _table.DTYPES},
             "codes": {"div": {"none": 0}},
             "pointwise": {"add": [{"keyword": None, "arity": 2,
                                    "forms": {"float32": {"float32": {"steps": [
                                        {"args": [["operand", 0]],
                                         "record": {"tag": 1, "fields": [{"shape": []}]}}]}}}}]}}
    table.update(changes)
    return table


class OpTable(unittest.TestCase):
    """`op_table` on tables read from `TORCHLEAN_OP_TABLE`."""

    def path(self, document: object) -> str:
        """A new file holding `document`, so a new entry of the cache."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "op-table.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return str(path)

    def read(self, path: str) -> dict:
        with mock.patch.dict(os.environ, {"TORCHLEAN_OP_TABLE": path}):
            return _table.op_table()

    def test_refused(self) -> None:
        incomplete = op_table()
        del incomplete["flow_version"]
        dtypes = {name: {} for name in _table.DTYPES if name != "uint64"}
        numbered = {**dtypes, "uint64": 64}
        for label, document, text in [
                ("an array", [], "did not produce a TorchLean op table"),
                ("no flow version", incomplete, "no int field 'flow_version'"),
                ("a Boolean version", op_table(version=True), "no int field 'version'"),
                ("codes in an array", op_table(codes=[]), "no dict field 'codes'"),
                ("a dtype without its JSON", op_table(dtypes=dtypes), "no JSON for uint64"),
                ("a dtype's JSON a number", op_table(dtypes=numbered), "no JSON for uint64"),
                ("another codec version", op_table(version=_table._VERSION - 1),
                 f"codec records of version {_table._VERSION - 1}"),
                ("another codec version, no other field",
                 {"version": _table._VERSION - 1}, "rebuild the checker"),
                ("another flow version", op_table(flow_version=_table._FLOW_VERSION + 1),
                 f"control-flow artifacts of version {_table._FLOW_VERSION + 1}")]:
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, text):
                self.read(self.path(document))

    def test_read_only(self) -> None:
        path = self.path(op_table())
        table = self.read(path)
        form = table["pointwise"]["add"][0]["forms"]["float32"]["float32"]
        record = form["steps"][0]["record"]
        for label, change in [
                ("a field", lambda: table.__setitem__("version", 99)),
                ("a removed field", lambda: table.pop("codes")),
                ("an update", lambda: table["codes"].update(div={})),
                ("a default", lambda: table["dtypes"].setdefault("float8", {})),
                ("a nested record", lambda: record.__setitem__("tag", 2)),
                ("an appended step", lambda: form["steps"].append({})),
                ("an extended array", lambda: record["fields"].__iadd__([{}])),
                ("a replaced entry", lambda: record["fields"].__setitem__(0, {})),
                ("a sorted array", lambda: table["pointwise"]["add"].sort()),
                ("a removed entry", lambda: record["fields"].__delitem__(0))]:
            with self.subTest(label), self.assertRaisesRegex(TypeError, "read-only"):
                change()
        # The cached table, read again, is the one first read and checked.
        self.assertIs(self.read(path), table)
        self.assertEqual(table, op_table())

    def test_copies(self) -> None:
        table = self.read(self.path(op_table()))
        for label, duplicate in [("deep", copy.deepcopy(table)),
                                 ("pickled", pickle.loads(pickle.dumps(table)))]:
            with self.subTest(label):
                self.assertEqual(duplicate, op_table())
                record = duplicate["pointwise"]["add"][0]["forms"]["float32"]["float32"]
                record["steps"].append({})
                duplicate["version"] = 99
                self.assertEqual(table, op_table())
        shallow = copy.copy(table)
        shallow["version"] = 99
        self.assertEqual(table["version"], _table._VERSION)
        self.assertEqual(json.loads(json.dumps(table)), op_table())


@live(HAS_TORCH, f"needs {TORCH}")
class StateExport(unittest.TestCase):
    """`torchlean.state.document` on PyTorch's lazily negated views."""

    def test_negated_views(self) -> None:
        """The imaginary part of a conjugate is a view with PyTorch's negative bit, whose words
        are those of the negated values, the sign of a zero included."""
        import torch
        from torchlean import state

        for imag, word in ((2.0, 0xC0000000), (0.0, 0x80000000)):
            value = torch.tensor(complex(1, imag), dtype=torch.complex64).conj().imag
            self.assertTrue(value.is_neg())
            self.assertEqual(state.document({"x": value})["entries"]["x"],
                             {"dtype": "float32", "shape": [], "words": [word]})


EXECUTE = ("types", "execute")
COMPARE = EXECUTE + ("compare",)


def words(tensor) -> list[int]:
    """The unsigned words of a float32 tensor in row-major order."""
    import torch

    flat = tensor.detach().resolve_neg().contiguous().reshape(-1).view(torch.int32)
    return [word & 0xFFFFFFFF for word in flat.tolist()]


def steps(document: dict) -> list[dict]:
    """The steps of the artifact of a capture document without control flow."""
    return document["artifact"]["nodes"]


def tags(document: dict) -> list[str]:
    """The record tags of the operator steps of a capture document."""
    return [step["op"]["record"]["tag"] for step in steps(document) if "op" in step]


@live(HAS_TORCH and CHECKER.is_file(), f"needs {TORCH} and the built verify executable")
class PyTorchCapture(unittest.TestCase):
    """`torchlean.verify` on PyTorch callables, checked by the built checker."""

    def verify(self, function, *inputs, checks=COMPARE, export=None) -> dict:
        import torchlean

        return torchlean.verify(function, *inputs, checks=checks, checker=str(CHECKER),
                                export=export)

    def assert_passes(self, report: dict) -> None:
        self.assertTrue(report["ok"], [(check["name"], check["status"], check["message"])
                                       for check in report["checks"]])

    def test_grad_mode(self) -> None:
        """The reference runs in the caller's grad mode and leaves it set."""
        import torch

        def branch(x):
            return x + 10 if torch.is_grad_enabled() else x - 10

        x = torch.tensor([2.0], requires_grad=True)
        for enabled, expected in ((True, 12.0), (False, -8.0)):
            with self.subTest(grad_enabled=enabled), torch.set_grad_enabled(enabled):
                report = self.verify(branch, x)
                self.assert_passes(report)
                self.assertEqual(report["outputs"][0]["bits"], words(torch.tensor([expected])))
                self.assertEqual(torch.is_grad_enabled(), enabled)

    def test_views(self) -> None:
        """The capture and its reference read the caller's tensors, not compact copies: one
        strided view at an offset given twice, and a lazily negated view."""
        import torch

        base = torch.arange(12., requires_grad=True)
        view = base.reshape(3, 4)[:, 1::2]

        def layout(a, b):
            same = a is b and a.stride() == (4, 2) and a.storage_offset() == 1
            return a + 1 if same else a + 2

        report = self.verify(layout, view, view)
        self.assert_passes(report)
        self.assertEqual(report["outputs"][0]["bits"], words(view + 1))
        torch.testing.assert_close(base, torch.arange(12.))

        imag = torch.tensor([1 + 2j, 3 + 4j]).conj().imag.detach()

        def sign(x):
            return x + 10 if x.is_neg() and x.stride() == (2,) else x - 10

        report = self.verify(sign, imag)
        self.assert_passes(report)
        self.assertEqual(report["outputs"][0]["bits"], words(torch.tensor([8.0, 6.0])))

    def test_wide_top_k_mask(self) -> None:
        """A routing mask of another dtype than its scores is never captured as a top-k mask of the
        scores' dtype: one whose `zeros_like` sets the dtype is refused, and one of a wider operand
        is captured at its own dtype with no top-k mask."""
        import torch

        def mask(zeros):
            return lambda x: zeros(x).scatter(-1, torch.topk(x, 2, dim=-1).indices, 1.0)

        x = torch.tensor([[0.5, 2.0, -1.0, 3.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "narrow.json"
            self.assert_passes(self.verify(mask(torch.zeros_like), x, export=path))
            self.assertEqual(tags(json.loads(path.read_text(encoding="utf-8"))).count("topkMask"),
                             1)
            for label, zeros, refused in [
                    ("a dtype", lambda x: torch.zeros_like(x, dtype=torch.float64), True),
                    ("a wider operand", lambda x: torch.zeros_like(x.double()), False)]:
                with self.subTest(label):
                    path = Path(directory) / f"{label}.json"
                    report = self.verify(mask(zeros), x, export=path)
                    if refused:
                        self.assertTrue(report["checks"])
                        self.assertTrue(all(check["status"] == "unsupported"
                                            for check in report["checks"]))
                        continue
                    self.assert_passes(report)
                    self.assertEqual(report["outputs"][0]["element_type"], "float64")
                    self.assertNotIn("topkMask", tags(json.loads(path.read_text(encoding="utf-8"))))

    def test_top_k_cutoff_assumption(self) -> None:
        """Of masks of the top 0, 2 and 4 of tied scores, only the partial one depends on which
        tied entries are selected: the capture and the report name its assumption and its step."""
        import torch

        def masks(x):
            return tuple(torch.zeros_like(x).scatter(-1, torch.topk(x, k, dim=-1).indices, 1.0)
                         for k in (0, 2, 4))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "masks.json"
            report = self.verify(masks, torch.tensor([[1.0, 1.0, 1.0, 1.0]]), checks=EXECUTE,
                                 export=path)
            self.assert_passes(report)
            document = json.loads(path.read_text(encoding="utf-8"))
        constraints = document["capture_constraints"]
        self.assertEqual(len(constraints), 1)
        constraint = constraints[0]
        self.assertEqual({key: constraint[key] for key in ("kind", "k", "axis", "status",
                                                             "assumptions")},
                         {"kind": "top_k_mask_agreement", "k": 2, "axis": 1,
                          "status": "not_checked",
                          "assumptions": ["finite_scores", "strict_cutoff_gap"]})
        op = steps(document)[constraint["ref"][0]]["op"]
        self.assertEqual(op["record"]["tag"], "topkMask")
        self.assertEqual(op["record"]["fields"][1:], [{"nat": 1}, {"nat": 2}])
        self.assertEqual(op["inputs"], [constraint["value_ref"]])
        self.assertEqual(steps(document)[constraint["value_ref"][0]]["input"]["index"], 0)
        self.assertEqual(report["capture_constraints"], constraints)
        self.assertEqual(report["capture_constraints_status"], "not_checked")


@live(HAS_JAX and CHECKER.is_file(), f"needs {JAX} and the built verify executable")
class JaxCapture(unittest.TestCase):
    """`torchlean.verify` on a JAX function, checked by the built checker."""

    def test_tridiagonal_solve_reverse_mode(self) -> None:
        """The import of `tridiagonal_solve` computes both arms of each pivot choice and selects
        one. At the identity system the swapping arm, not taken, would have the multiplier
        `d[i] / dl[i + 1] = 1 / 0`, and the zero cotangent that the selection gives it would make
        `0 * inf = NaN`. The capture with a pullback node per input of the system
        (`_artifact._pullbacks`) holds the solution and the IR's pullback steps of it, which the
        checker executes in binary32: finite, and within rounding of JAX's value and vjp, which
        differentiates the system implicitly."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        import torchlean
        from torchlean import _artifact, jaxpr

        solve = jax.lax.linalg.tridiagonal_solve
        inputs = [jnp.zeros(3, jnp.float32), jnp.ones(3, jnp.float32), jnp.zeros(3, jnp.float32),
                  jnp.ones((3, 2), jnp.float32)]
        value, vjp = jax.vjp(solve, *inputs)
        cotangent = jnp.arange(value.size, dtype=jnp.float32).reshape(value.shape) - 2
        lower = _artifact.lower

        def with_pullbacks(nodes, input_ids, output_ids, table):
            # The solution and its pullback to each input of the system along the last input.
            pullbacks = []
            for i, leaf in enumerate(input_ids[:4]):
                pullbacks.append(len(nodes))
                nodes.append(dict(id=len(nodes), kind="custom", primitive="pullback", outputs=1,
                                  inputs=4, input=i, parents=output_ids + input_ids,
                                  shape=nodes[leaf]["shape"], dtype=nodes[leaf]["dtype"]))
            return lower(nodes, input_ids, output_ids + pullbacks, table)

        with mock.patch.object(_artifact, "lower", with_pullbacks):
            document = jaxpr.export(lambda *xs: solve(*xs[:4]), *inputs, cotangent,
                                    checker=str(CHECKER))
        document["arguments"] = [jaxpr.encode(x) for x in (*inputs, cotangent)]
        report = torchlean.verify(document, checks=EXECUTE, checker=str(CHECKER))
        self.assertTrue(report["ok"], report["checks"])
        for output, want in zip(report["outputs"], [value, *vjp(cotangent)], strict=True):
            self.assertEqual(output["element_type"], "float32")
            got = np.asarray(output["bits"], np.uint32).view(np.float32)
            self.assertTrue(np.isfinite(got).all(), got)
            np.testing.assert_allclose(got, np.asarray(want).reshape(-1), rtol=1e-6)


@live(HAS_JAX and CHECKER.is_file(), f"needs {JAX} and the built verify executable")
class StableHLOImport(unittest.TestCase):
    """`torchlean.stablehlo` on the modules of `scripts/checks/stablehlo/`, which JAX, PyTorch
    through torch_xla and TensorFlow emitted, printed without locations or module attributes
    (`jax_window.mlirbc` is the portable artifact that `jax.export` serializes). `records.json`
    gives the source of each, its arguments and the outputs of the producer's run of it on XLA's
    CPU backend, which the checker's run of the import must give word for word. Most arguments are
    small integers, so that every sum is exact and the outputs are those of every reduction
    order; the last argument of `jax_affine.mlir` is not, and reaches only an `fma`, rounded
    once."""

    def test_recorded_modules(self) -> None:
        import torchlean
        from torchlean import stablehlo

        folder = ROOT / "scripts/checks/stablehlo"
        records = json.loads((folder / "records.json").read_text())
        for name, record in records.items():
            with self.subTest(name=name):
                path = folder / name
                module = path.read_bytes() if path.suffix == ".mlirbc" else path.read_text()
                document = stablehlo.lower(module, checker=str(CHECKER))
                document.update(arguments=record["arguments"],
                                reference_outputs=record["outputs"])
                report = torchlean.verify(document, checks=COMPARE, bitwise=True,
                                          checker=str(CHECKER))
                self.assertTrue(report["ok"], report["checks"])


if __name__ == "__main__":
    os.environ.pop("TORCHLEAN_VERIFY", None)
    unittest.main()
