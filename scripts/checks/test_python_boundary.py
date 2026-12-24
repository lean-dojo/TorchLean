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
top-k mask of a wider dtype, disclose the cutoff assumption of a partial top-k mask, lower
torch.export's functorch levels (`torch.vmap`) and `flat_apply`, report any other unsupported
higher-order operator by name, report an exception raised inside `torch.export` as an unsupported
capture, lower `as_strided_scatter`, and lower the joint forward-backward graph of convolutions
without a bias and of batch, group and instance norms to PyTorch's gradient. Clamps must be
captured at the tie rule of the running PyTorch version, the piecewise-linear activations
(hardsigmoid, hardswish, hardshrink, softshrink, threshold, relu6, prelu, rrelu in evaluation)
must give PyTorch's words at every floating dtype and PyTorch's gradient through their backward
kernels, with torchvision, MobileNetV3-Small and LR-ASPP must capture, and the exact GELU and
`torch.erf` must execute at every floating dtype within a few units in the last place of
PyTorch's words.

With JAX and the built `verify`, TorchLean's reverse mode of the import of
`lax.linalg.tridiagonal_solve` at the identity system, executed by the checker, must be finite and
agree with JAX's vjp, and the import of each StableHLO module of `scripts/checks/stablehlo/` must
give the outputs that its producer recorded.

A frontend counts as installed when it imports at its release in `scripts/checks/frontends.py` or a
later one. The cases that need a frontend, torchvision or `verify` skip without them, and
`TORCHLEAN_REQUIRE_INTEROP=1` makes them fail, the other cases still running.
Run with `python3 -B scripts/checks/test_python_boundary.py`.
"""

from __future__ import annotations

import copy
import functools
import importlib.util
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
#: Whether torchvision is installed. It is looked up rather than imported, so that a torchvision
#: that fails to import (without Pillow, or built for another torch) fails its case instead of
#: skipping it.
HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
TORCH = frontends.requirement("torch")
JAX = frontends.requirement("jax")


def live(present: bool, reason: str):
    """The decorator of a class of live cases or of one case: it skips them unless `present`, and
    under `TORCHLEAN_REQUIRE_INTEROP=1` makes them fail instead, the other cases still running."""
    if present or os.environ.get("TORCHLEAN_REQUIRE_INTEROP") != "1":
        return unittest.skipUnless(present, reason)

    def failing(case):
        message = f"TORCHLEAN_REQUIRE_INTEROP=1: {case.__name__} {reason}"
        if not isinstance(case, type):
            @functools.wraps(case)
            def required(self) -> None:
                raise RuntimeError(message)

            return required

        def setUpClass(cls) -> None:
            raise RuntimeError(message)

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

    def test_functorch_regions(self) -> None:
        """torch.export records `torch.vmap` as a functorch level and indexing under
        TransformGetItemToIndex as `flat_apply` of `ModIndex` (transformers' masks), which the
        capture replaces by the ATen operators they run: a vmap of an indexing, a nested vmap of a
        number added to `exp`, and a vmap over the rows of a matmul by a parameter."""
        import torch
        from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex

        def masked(x):
            keep = x[0] > 0
            with TransformGetItemToIndex():
                mask = torch.vmap(lambda i: keep[i])(torch.arange(x.shape[1]))
            return x * mask

        weight = torch.tensor([[1.0, -2.0], [0.5, 4.0], [3.0, 0.25]], dtype=torch.float64)
        x = torch.tensor([[1.0, -2.0, 3.0], [0.5, 0.25, -1.0]], dtype=torch.float64)
        for label, function in [
                ("indexing", masked),
                ("nested", lambda x: torch.vmap(torch.vmap(lambda a: a.exp() + 1))(x)),
                ("rows", lambda x: torch.vmap(lambda r: torch.tanh(r @ weight))(x))]:
            with self.subTest(label):
                self.assert_passes(self.verify(function, x))

    def test_fresh_in_place_write(self) -> None:
        """An in-place pointwise write into a fresh tensor (`add_` and `mul_` of an `arange`, as
        transformers' masks write) is its functional operator, and one into an input is refused."""
        import torch

        def shifted(x):
            positions = torch.arange(x.shape[1], dtype=x.dtype)
            positions.add_(2).mul_(0.5)
            return x * positions

        x = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64)
        self.assert_passes(self.verify(shifted, x))
        report = self.verify(lambda x: x.add_(1) * 2, x.clone())
        self.assertEqual([check["status"] for check in report["checks"]],
                         ["unsupported"] * len(COMPARE))

    def test_unsupported_higher_order(self) -> None:
        """A higher-order operator or transform the capture does not lower ends in the report
        "Capture is unsupported" naming it, never in an exception: `scan`, and `torch.func.grad`,
        whose differentiated input torch.export lifts as a constant that a functorch level still
        wraps."""
        import torch
        from torch._higher_order_ops.scan import scan

        def scanned(x):
            return scan(lambda c, xs: (c + xs, c * xs), torch.zeros(3, dtype=x.dtype), x)[1]

        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
        for function, name in [(scanned, "scan"),
                               (lambda x: torch.func.grad(lambda a: a.sin().sum())(x[0]),
                                "a tensor constant that a functorch transform level still wraps")]:
            with self.subTest(name):
                report = self.verify(function, x)
                self.assertFalse(report["ok"])
                self.assertTrue(all(check["status"] == "unsupported"
                                    for check in report["checks"]))
                self.assertIn(name, report["checks"][0]["message"])
                self.assertTrue(report["checks"][0]["message"].startswith(
                    "Capture is unsupported: "))

    def test_backward_output_masks(self) -> None:
        """A joint forward-backward graph (aot_export_module, trace_joint) whose backward
        operators skip results by their output masks lowers through the pullbacks of their
        forward operators, and its gradient is PyTorch's up to rounding: a convolution without a
        bias (`bias_sizes = [0]`), batch norm in training (`_native_batch_norm_legit_functional`,
        whose running statistics the backward reads updated), a group norm without affine
        parameters (saved statistics read through `detach`), a depthwise convolution and an
        instance norm (`Tensor()` running statistics)."""
        import struct

        import torch
        from torch._functorch.aot_autograd import aot_export_module

        torch.manual_seed(0)
        layers = torch.nn.Sequential(
            torch.nn.Conv2d(2, 4, 3, bias=False), torch.nn.BatchNorm2d(4),
            torch.nn.GroupNorm(2, 4, affine=False),
            torch.nn.Conv2d(4, 4, 3, groups=4, padding=1, bias=False),
            torch.nn.InstanceNorm2d(4)).double()
        for parameter in layers.parameters():
            parameter.requires_grad_(False)

        class Loss(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = layers
                self.x = torch.nn.Parameter(torch.randn(2, 2, 5, 5, dtype=torch.float64))

            def forward(self):
                y = self.layers(self.x)
                return ((y * y.detach().sin()).sum(),)

        loss = Loss()
        graph, signature = aot_export_module(loss, (), trace_joint=True, output_loss_index=0)
        backward = {str(node.target) for node in graph.graph.nodes
                    if node.op == "call_function" and "backward" in str(node.target)}
        self.assertEqual(backward, {"aten.convolution_backward.default",
                                    "aten.native_batch_norm_backward.default",
                                    "aten.native_group_norm_backward.default"})
        state = {**dict(loss.named_parameters()), **dict(loss.named_buffers())}
        arguments = [state[name].detach().clone()
                     for name in (*signature.parameters, *signature.buffers)]
        expected = graph(*[argument.clone() for argument in arguments])
        report = self.verify(graph, *arguments, checks=EXECUTE)
        self.assert_passes(report)
        for output, value in zip(report["outputs"], expected):
            if not value.is_floating_point():
                continue
            got = torch.tensor(struct.unpack(f"<{len(output['bits'])}d",
                                             struct.pack(f"<{len(output['bits'])}Q",
                                                         *output["bits"])),
                               dtype=torch.float64).reshape(value.shape)
            torch.testing.assert_close(got, value, rtol=1e-12, atol=1e-12)

    def test_as_strided_scatter(self) -> None:
        """`as_strided_scatter` is a scatter into the entries of its operand's clone that the view
        addresses, in rows, columns and a transposed operand, and refused where it writes a
        storage word twice."""
        import torch

        x = torch.arange(12.0, dtype=torch.float64).reshape(3, 4)
        src = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], dtype=torch.float64)
        for label, function in [
                ("rows", lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (4, 1), 1)),
                ("columns", lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (1, 4), 5)),
                ("transposed", lambda x, s: torch.as_strided_scatter(x.t(), s, (2, 2), (3, 1), 2))]:
            with self.subTest(label):
                self.assert_passes(self.verify(function, x, src))
        report = self.verify(lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (0, 1), 0),
                             x, src)
        self.assertEqual([check["status"] for check in report["checks"]],
                         ["unsupported"] * len(COMPARE))
        # torch.export of PyTorch 2.15 and later refuses the overlapping view itself.
        message = report["checks"][0]["message"]
        self.assertTrue("as_strided_scatter writing a storage word twice" in message
                        or "torch.export raised" in message
                        and "refers to a single memory location" in message, message)


    def captured(self, function, *inputs, checks=COMPARE) -> tuple[dict, dict]:
        """The report of `function` at `inputs` and the capture document it checked."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            report = self.verify(function, *inputs, checks=checks, export=str(path))
            return report, json.loads(path.read_text())

    def clamp_pullback(self, call, operands, seed) -> list:
        """TorchLean's pullback of the one clamp record that the capture of `call` at the binary64
        `operands` writes, at the cotangent `seed`, run by the checker as a `pullback` step of that
        record: one binary64 tensor per operand, the cotangent of the record's input of that
        position."""
        import struct

        import torch

        report, document = self.captured(lambda *xs: (call(*xs[:-1]), xs[-1]),
                                         *operands, seed, checks=EXECUTE)
        self.assert_passes(report)
        nodes = document["artifact"]["nodes"]
        (step,) = [i for i, node in enumerate(nodes)
                   if node.get("op", {}).get("record", {}).get("tag") == "clamp"]
        (seeded,) = [i for i, node in enumerate(nodes)
                     if node.get("input", {}).get("index") == len(operands)]
        body = nodes[step]["op"]
        nodes.append({"pullback": {"record": body["record"], "inputs": body["inputs"],
                                   "cotangents": [[[seeded, 0]]]}})
        artifact = document["artifact"]
        artifact["scalars"].append(artifact["scalars"][step])
        artifact["constants"].append(None)
        artifact["outputs"] = [[len(nodes) - 1, j] for j in range(len(operands))]
        document.pop("reference_outputs", None)
        pulled = self.verify(document, checks=EXECUTE)
        self.assert_passes(pulled)
        return [torch.tensor(struct.unpack(f"<{len(output['bits'])}d",
                                           struct.pack(f"<{len(output['bits'])}Q", *output["bits"])),
                             dtype=torch.float64) for output in pulled["outputs"]]

    def test_clamp_tie_rules(self) -> None:
        """Each clamp is captured at the tie rule of the running PyTorch (`Tensor.ClampTies`,
        measured on 2.13.0, 2.14.1, 2.15.0 and 2.17.0.dev20261209), with PyTorch's values:
        hardtanh and relu6 at `interior` on every version; clamp, clip, clamp_min and clamp_max
        at number bounds at `closed` up to 2.13 and `interior` since 2.14; at one or two tensor
        bounds at `closed` up to 2.13 and `split` since 2.14. The record's tie field is the
        Boolean `ties = closed` at `interior` and `closed`, and the natural 2 at `split`."""
        import torch
        import torch.nn.functional as F

        since = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 14)
        number = ("clamp", "interior" if since else "closed")
        tensor = ("clamp", "split" if since else "closed")
        fields = {"interior": {"bool": False}, "closed": {"bool": True}, "split": {"nat": 2}}
        x = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0], dtype=torch.float64)
        lo, hi = torch.zeros(5, dtype=torch.float64), torch.ones(5, dtype=torch.float64)
        cases = [
            ("hardtanh", lambda x: F.hardtanh(x, 0.0, 1.0), (x,), ("clamp", "interior")),
            ("relu6", F.relu6, (x,), ("clamp", "interior")),
            ("clamp at numbers", lambda x: torch.clamp(x, 0.0, 1.0), (x,), number),
            ("clip at numbers", lambda x: torch.clip(x, 0.0, 1.0), (x,), number),
            ("clamp at a number", lambda x: torch.clamp(x, min=0.0), (x,), number),
            ("clamp_min at a number", lambda x: torch.clamp_min(x, 0.0), (x,), number),
            ("clamp_max at a number", lambda x: torch.clamp_max(x, 1.0), (x,), number),
            ("clamp at a tensor", lambda x, lo: torch.clamp(x, min=lo), (x, lo), tensor),
            ("clamp_max at a tensor", lambda x, hi: torch.clamp_max(x, hi), (x, hi), tensor),
            ("clamp at tensors", lambda x, lo, hi: torch.clamp(x, lo, hi), (x, lo, hi),
             tensor)]
        for label, function, inputs, (tag, rule) in cases:
            with self.subTest(label):
                report, document = self.captured(function, *inputs)
                self.assert_passes(report)
                ops = [step["op"]["record"] for step in steps(document) if "op" in step
                       and step["op"]["record"]["tag"] in ("clamp", "maximum", "minimum")]
                self.assertEqual([op["tag"] for op in ops], [tag])
                self.assertEqual(ops[0]["fields"][-1], fields[rule])

    def test_clamp_gradients(self) -> None:
        """TorchLean's pullback of the clamp that the capture writes for the running PyTorch, run
        by the checker as a `pullback` step of the captured record, is PyTorch's gradient in
        every word, at one and at two tensor bounds: at ordinary ties, at `x < lo = hi`,
        `x = lo = hi` and `x > lo = hi`, at reversed bounds and with a NaN in `x`, `lo` or `hi`.
        Since 2.14 the record is `split`, PyTorch's rule: at a NaN operand the input receives
        the seed unless `x < lo` or `x > hi` holds, no operand receives it at `x` beyond one bound
        with the other NaN, and the upper bound receives it too at a NaN `x` with `lo > hi`. Up to
        2.13 it is `closed`, which differs from 2.13 at two of these points: at
        `x < lo = hi`, where 2.13 gives the lower bound nothing and `closed` the seed, and at
        `x > hi` with a NaN `lo`, where 2.13's upper bound (`hi < x or hi < lo`) receives it and
        `closed`'s, which first compares `x` with `lo`, does not. (A joint graph would not test
        this: autograd writes clamp's backward formula as `where` and comparisons.)"""
        import struct

        import torch

        since = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 14)
        nan = float("nan")
        both = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0), (0.5, 2.0, 1.0), (3.0, 2.0, 1.0), (0.5, 0.0, 1.0),
                (-2.0, 0.0, 1.0), (3.0, 0.0, 1.0), (nan, 0.0, 1.0), (0.5, nan, 1.0),
                (0.5, 0.0, nan), (-1.0, 0.0, nan), (2.0, nan, 1.0), (nan, nan, nan)]
        one = [(1.0, 1.0), (0.0, 1.0), (2.0, 1.0), (nan, 1.0), (1.0, nan)]
        for label, points, call in [
                ("two tensor bounds", both, torch.clamp),
                ("tensor lower bound", one, lambda x, b: torch.clamp(x, min=b)),
                ("clamp_max at a tensor", one, torch.clamp_max)]:
            with self.subTest(label):
                operands = [torch.tensor(column, dtype=torch.float64)
                            for column in zip(*points)]
                seed = torch.arange(1.0, len(points) + 1, dtype=torch.float64)
                pulled = self.clamp_pullback(call, operands, seed)
                leaves = [operand.clone().requires_grad_() for operand in operands]
                expected = torch.autograd.grad(call(*leaves), leaves, seed)
                for index, (got, value) in enumerate(zip(pulled, expected)):
                    count = len(got)
                    # 2.13 at x < lo = hi (point 2, the lower bound) and at x > hi with a NaN lo
                    # (point 14, the upper bound): `closed` gives (3, 0) where 2.13 gives (0, 15).
                    known = {1: (2, 3.0, 0.0), 2: (14, 0.0, 15.0)}
                    if not since and label == "two tensor bounds" and index in known:
                        point, ours, theirs = known[index]
                        self.assertEqual((got[point].item(), value[point].item()), (ours, theirs))
                        got[point] = value[point]
                    self.assertEqual(struct.pack(f"<{count}d", *got.tolist()),
                                     struct.pack(f"<{count}d", *value.tolist()),
                                     (index, got.tolist(), value.tolist()))

    def test_hardtanh_nan(self) -> None:
        """At a NaN input the pullback of the captured `hardtanh` and `relu6` (`ties = interior`)
        gives the input `0`, and the seed strictly inside the bounds, at NaNs in the first entry,
        an inner one and the last of 33 (PyTorch's vectorized loop and its scalar tail). Since 2.16
        that is PyTorch's gradient word for word. Up to 2.15 PyTorch's CPU `hardtanh_backward`
        gives the seed at a NaN in its scalar loop and `0` in its vectorized loop, so there the
        test compares the entries without a NaN only."""
        import struct

        import torch
        import torch.nn.functional as F

        since = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 16)
        nan = float("nan")
        values = [-7.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 6.0, 7.0, float("inf")] * 3
        for position in (0, 10, 32):
            values[position] = nan
        x = torch.tensor(values, dtype=torch.float64)
        seed = torch.arange(1.0, len(values) + 1, dtype=torch.float64)
        for label, call in [("hardtanh", lambda v: F.hardtanh(v, -1.0, 3.0)), ("relu6", F.relu6)]:
            with self.subTest(label):
                got = self.clamp_pullback(call, [x], seed)[0]
                self.assertEqual([got[p].item() for p in (0, 10, 32)], [0.0, 0.0, 0.0])
                leaf = x.clone().requires_grad_()
                (expected,) = torch.autograd.grad(call(leaf), (leaf,), seed)
                kept = torch.ones(len(values), dtype=torch.bool) if since else ~torch.isnan(x)
                self.assertEqual(struct.pack(f"<{int(kept.sum())}d", *got[kept].tolist()),
                                 struct.pack(f"<{int(kept.sum())}d", *expected[kept].tolist()),
                                 (got.tolist(), expected.tolist()))

    def test_piecewise_activations(self) -> None:
        """hardsigmoid, hardswish, hardshrink, softshrink, threshold, relu6, prelu, rrelu in
        evaluation and hardtanh at its own bounds are compositions of IR operators whose words are
        PyTorch's at binary64, binary32, binary16 and bfloat16, at the kinks, zero, infinities and
        a NaN, through `torch.export` and through FX's symbolic trace of the modules. Their joint
        forward-backward graph (rrelu's excepted) lowers each backward kernel through the
        pullback of the composition, and the gradient is PyTorch's at the kinks too."""
        import struct

        import torch
        import torch.nn.functional as F
        from torch._functorch.aot_autograd import aot_export_module

        class Activations(torch.nn.Module):
            def __init__(self, rrelu=True):
                super().__init__()
                self.rrelu = rrelu
                self.prelu = torch.nn.PReLU(3)
                with torch.no_grad():
                    self.prelu.weight.copy_(torch.tensor([0.25, -0.5, 0.1]))

            def forward(self, x):
                rrelu = (F.rrelu(x, 0.1, 0.3, training=False),) if self.rrelu else ()
                return (F.hardsigmoid(x), F.hardswish(x), F.hardshrink(x, 0.1),
                        F.softshrink(x, 0.1), F.threshold(x, 0.1, 0.3), F.relu6(x),
                        self.prelu(x), F.hardtanh(x, -2.0, 3.0), *rrelu)

        # Without -0, which the IR's clamp at the lower bound +0 maps to +0 where relu6 keeps it,
        # and without negative entries inside [-0.1, 0.1], to which PyTorch's scalar loop of
        # binary16 and bfloat16 softshrink gives -0 and its vectorized loop +0.
        kinks = [-7.0, -6.0, -3.0, -2.999, -2.0, -1.0, -0.5, -0.2, 0.0, 0.1, 0.25, 0.5, 1.0,
                 2.999, 3.0, 6.0, 7.0, 0.05]
        special = [float("inf"), float("-inf"), float("nan")]
        values = torch.tensor(kinks + special + [0.75] * 3, dtype=torch.float64).reshape(2, 3, 4)
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                self.assert_passes(self.verify(Activations().to(dtype), values.to(dtype)))
        modules = torch.nn.Sequential(torch.nn.Hardswish(), torch.nn.Hardsigmoid(),
                                      torch.nn.Hardshrink(0.2), torch.nn.Softshrink(0.05),
                                      torch.nn.Threshold(0.3, -1.0), torch.nn.RReLU().eval(),
                                      torch.nn.ReLU6())
        from torchlean import export
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNotNone(export.export_torchlean_graph_json(
                modules, values.float(), Path(directory) / "fx.json", prefer_torch_export=False))

        class Loss(torch.nn.Module):
            def __init__(self, outputs):
                super().__init__()
                # rrelu's joint graph calls rrelu_with_noise_functional, which is not imported.
                self.layers, self.outputs = Activations(rrelu=False).double(), outputs
                for parameter in self.layers.parameters():
                    parameter.requires_grad_(False)
                self.x = torch.nn.Parameter(torch.tensor(kinks + [0.75] * 6,
                                                         dtype=torch.float64).reshape(2, 3, 4))

            def forward(self):
                ys = self.outputs(self.layers(self.x))
                return (sum((y * (y.detach().sin() + 2)).sum() for y in ys),)

        # PyTorch's binary64 hardsigmoid_backward multiplies by 1/6 rounded to binary32
        # (`0.1666666716337204` at x = 0), where the pullback multiplies by 1/6 in binary64: its
        # gradient is compared to a relative 2^-24, the others to 1e-12.
        for label, outputs, tolerance, kernels in [
                ("all but hardsigmoid", lambda ys: ys[1:], 1e-12,
                 {"aten.hardswish_backward.default", "aten.threshold_backward.default",
                  "aten.hardtanh_backward.default", "aten._prelu_kernel_backward.default"}),
                ("hardsigmoid", lambda ys: ys[:1], 2.0 ** -24,
                 {"aten.hardsigmoid_backward.default"})]:
            with self.subTest(label):
                loss = Loss(outputs)
                graph, signature = aot_export_module(loss, (), trace_joint=True,
                                                     output_loss_index=0)
                backward = {str(node.target) for node in graph.graph.nodes
                            if node.op == "call_function" and "backward" in str(node.target)}
                self.assertTrue(kernels <= backward, backward)
                state = {**dict(loss.named_parameters()), **dict(loss.named_buffers())}
                arguments = [state[name].detach().clone()
                             for name in (*signature.parameters, *signature.buffers)]
                expected = graph(*[argument.clone() for argument in arguments])
                report = self.verify(graph, *arguments, checks=EXECUTE)
                self.assert_passes(report)
                self.assertEqual(len(report["outputs"]), len(expected))
                for output, value in zip(report["outputs"], expected):
                    count = len(output["bits"])
                    got = torch.tensor(struct.unpack(f"<{count}d",
                                                     struct.pack(f"<{count}Q", *output["bits"])),
                                       dtype=torch.float64).reshape(value.shape)
                    torch.testing.assert_close(got, value, rtol=tolerance, atol=1e-12)

    @live(HAS_TORCHVISION, "needs torchvision")
    def test_mobilenet_v3(self) -> None:
        """torchvision's MobileNetV3-Small (hardswish, hardsigmoid in its squeeze-excitation
        blocks) and LR-ASPP on MobileNetV3-Large, a segmentation model, capture and type check at
        a 64 x 64 image."""
        import torch
        import torchvision

        torch.manual_seed(0)
        x = torch.randn(1, 3, 64, 64)
        for label, model in [
                ("mobilenet_v3_small", torchvision.models.mobilenet_v3_small(weights=None)),
                ("lraspp_mobilenet_v3_large", torchvision.models.segmentation
                 .lraspp_mobilenet_v3_large(weights=None, weights_backbone=None))]:
            with self.subTest(label):
                self.assert_passes(self.verify(model.eval(), x, checks=("types",)))

    def test_exact_gelu(self) -> None:
        """The exact GELU and `torch.erf` execute at every floating dtype. Their `erf` is
        FloatLib's `Model.erf` to nearest even, so the words are those of the GELU's schedule
        `(x * RN(1/2)) * (1 + erf(x * √RN(1/2)))` with each operation and `erf` correctly rounded,
        in binary32 for binary16 and bfloat16 and then rounded once, computed here with exact
        rationals and 200-digit mpmath. PyTorch's `erf` is its own approximation, and where
        `1 + erf` cancels its GELU differs more: PyTorch 2.13's binary32 `gelu(-3)` is 1140 units
        in the last place from the real value."""
        from fractions import Fraction
        import struct

        import mpmath
        import torch
        import torch.nn.functional as F

        mpmath.mp.dps = 200
        formats = {torch.float64: (53, -1022, 1023), torch.float32: (24, -126, 127)}

        def rounded(value, dtype):
            # `value` (a Fraction or an mpf) rounded to nearest even in the format of `dtype`.
            precision, emin, emax = formats[dtype]
            exact = value if isinstance(value, Fraction) else Fraction(
                int(mpmath.nint(value * mpmath.mpf(2) ** 1300)), 2 ** 1300)
            if exact == 0:
                return 0.0
            magnitude = abs(exact)
            exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
            if Fraction(2) ** exponent > magnitude:
                exponent -= 1
            quantum = Fraction(2) ** (max(exponent, emin) - precision + 1)
            result = round(magnitude / quantum) * quantum
            result = float("inf") if result >= 2 ** (emax + 1) else float(result)
            return -result if exact < 0 else result

        def erf(x, dtype):
            if x == 0 or x in (float("inf"), float("-inf")):
                return x if x == 0 else (1.0 if x > 0 else -1.0)
            return rounded(mpmath.erf(mpmath.mpf(x)), dtype)

        def gelu(x, dtype):
            if x in (float("inf"), float("-inf")):
                return x if x > 0 else -0.0
            half = rounded(Fraction(1, 2), dtype)
            root = rounded(mpmath.sqrt(mpmath.mpf(half)), dtype)
            value = erf(rounded(Fraction(x) * Fraction(root), dtype), dtype)
            left = x * half if x == 0 else rounded(Fraction(x) * Fraction(half), dtype)
            right = rounded(1 + Fraction(value), dtype)
            # A zero factor gives the zero of IEEE 754's sign rule, which a Fraction drops.
            return left * right if left == 0 or right == 0 else \
                rounded(Fraction(left) * Fraction(right), dtype)

        x = torch.tensor([-30.0, -6.0, -3.0, -1.0, -0.5, -1e-3, -0.0, 0.0, 1e-3, 0.5, 1.0, 3.0,
                          6.0, 30.0], dtype=torch.float64)
        codes = {torch.float64: ("<{}Q", "<{}d"), torch.float32: ("<{}I", "<{}f"),
                 torch.float16: ("<{}H", "<{}e"), torch.bfloat16: ("<{}H", None)}
        for dtype in codes:
            for label, function, schedule in (("gelu", F.gelu, gelu), ("erf", torch.erf, erf)):
                with self.subTest(f"{label} {dtype}"):
                    value = x.to(dtype)
                    report = self.verify(function, value, checks=EXECUTE)
                    self.assert_passes(report)
                    bits = report["outputs"][0]["bits"]
                    word, real = (code.format(len(bits)) if code else None
                                  for code in codes[dtype])
                    if real is None:
                        got = [struct.unpack("<f", struct.pack("<I", b << 16))[0] for b in bits]
                    else:
                        got = list(struct.unpack(real, struct.pack(word, *bits)))
                    work = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                    wanted = torch.tensor([schedule(v, work) for v in value.to(work).tolist()],
                                          dtype=work).to(dtype).double().tolist()
                    self.assertEqual([struct.pack("<d", v) for v in got],
                                     [struct.pack("<d", v) for v in wanted], (got, wanted))

    def test_export_errors(self) -> None:
        """An exception that torch.export raises itself is the report "Capture is unsupported:
        torch.export raised" with the exception's type and message: `associative_scan` on the CPU
        (torch 2.13), `torch.func.hessian` (2.13 and 2.15) and a vmap over dimension 1 (2.13 to
        the 2.17 nightly). Where torch.export captures the program the report names what the
        capture refuses."""
        import torch
        from torch._higher_order_ops.associative_scan import associative_scan

        class Function(torch.nn.Module):
            def __init__(self, function):
                super().__init__()
                self.function = function

            def forward(self, x):
                return self.function(x)

        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
        for label, function in [
                ("associative_scan", lambda x: associative_scan(lambda a, b: a + b, x, 0)),
                ("hessian", lambda x: torch.func.hessian(lambda a: a.sin().sum())(x[0])),
                ("vmap over dimension 1",
                 lambda x: torch.vmap(lambda c: c.cumsum(0) * c, in_dims=1, out_dims=1)(x))]:
            with self.subTest(label):
                try:
                    torch.export.export(Function(function), (x.clone(),))
                    raised = None
                except Exception as error:  # noqa: BLE001 - any exception is the case
                    raised = error
                report = self.verify(function, x)
                self.assertFalse(report["ok"])
                self.assertTrue(all(check["status"] == "unsupported"
                                    for check in report["checks"]))
                message = report["checks"][0]["message"]
                if raised is None:
                    self.assertTrue(message.startswith("Capture is unsupported: "), message)
                else:
                    self.assertEqual(message, "Capture is unsupported: torch.export raised "
                                     f"{type(raised).__name__}: {raised}")

    def test_state_guard(self) -> None:
        """`_graph._torch_state` puts back what a capture leaves open or changed when it fails
        inside: a forward-AD dual level, vmap, grad and jvp levels, a torch dispatch mode and a
        torch-function mode entered and never left, grad and forward-grad modes off, CPU autocast
        and an included dispatch key. After it, `torch.func.hessian` runs."""
        import torch
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode
        from torchlean._graph import _torch_state

        functorch = torch._C._functorch
        key = torch._C.DispatchKey.Negative

        def state():
            return (len(functorch.get_interpreter_stack() or ()), torch.is_grad_enabled(),
                    torch._C._is_fwd_grad_enabled(),
                    torch.is_autocast_enabled("cpu"), torch._C._len_torch_dispatch_stack(),
                    torch._C._len_torch_function_stack(),
                    torch._C._dispatch_tls_is_dispatch_key_included(key))

        before = state()
        with self.assertRaises(RuntimeError):
            with _torch_state():
                torch._C._enter_dual_level()
                functorch._vmap_increment_nesting(2, "error")
                functorch._grad_increment_nesting()
                functorch._jvp_increment_nesting()
                TorchDispatchMode().__enter__()
                TorchFunctionMode().__enter__()
                torch._C._set_grad_enabled(False)
                torch._C._set_fwd_grad_enabled(False)
                torch.set_autocast_enabled("cpu", True)
                torch._C._dispatch_tls_set_dispatch_key_included(key, True)
                raise RuntimeError("the capture fails here")
        self.assertEqual(state(), before)
        x = torch.tensor([0.3, -1.2], dtype=torch.float64)
        hessian = torch.func.hessian(lambda v: (v.sin() * v).sum())(x)
        self.assertTrue(torch.allclose(hessian, torch.diag(2 * x.cos() - x * x.sin()),
                                       rtol=1e-12, atol=1e-12))

    def test_state_guard_other_threads(self) -> None:
        """`_graph._torch_state` leaves process-wide settings as they are: another thread sets the
        default dtype while a capture runs, between two barriers, and the capture leaves it at
        that thread's value when it succeeds and when it fails, while its own grad mode, which is
        the thread's, is put back. The default dtype it changes itself stays changed too, as it
        would after running the model eagerly."""
        import threading

        import torch
        from torchlean._graph import _torch_state

        entry = torch.get_default_dtype()
        try:
            for fails in (False, True):
                torch.set_default_dtype(torch.float32)
                started, written = threading.Barrier(2), threading.Barrier(2)

                def other() -> None:
                    started.wait()
                    torch.set_default_dtype(torch.float64)
                    written.wait()

                thread = threading.Thread(target=other)
                thread.start()
                try:
                    with _torch_state():
                        torch._C._set_grad_enabled(False)
                        started.wait()
                        written.wait()
                        if fails:
                            raise RuntimeError("the capture fails here")
                except RuntimeError:
                    pass
                thread.join()
                self.assertEqual(torch.get_default_dtype(), torch.float64, f"fails={fails}")
                self.assertTrue(torch.is_grad_enabled())
            torch.set_default_dtype(torch.float32)
            with _torch_state():
                torch.set_default_dtype(torch.float64)
            self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(entry)

    def test_capture_restores_state(self) -> None:
        """A capture leaves no PyTorch state behind, refused or not. After `verify` of each of
        `torch.func.hessian`, `jacfwd`, `jacrev`, `jvp`, `grad`, `vmap` (captured, chunked and
        refused, of a `grad`) and of two programs torch.export refuses, in this one process: no
        functorch level, mode or forward-AD dual level is open, the grad modes and dispatch keys
        are as before, a second `verify` gives the same report, and every transform, forward AD,
        backward and torch.export run eagerly with their closed-form results. On the 2.17
        nightly a refused hessian left a dual level open, and the next hessian raised "Nested
        forward mode AD is not supported"."""
        import torch
        import torch.autograd.forward_ad as forward_ad

        def f(v):
            return (v.sin() * v).sum()

        def g(v):
            return v.sin() * v

        def branch(v):
            return v.sin() if v.sum() > 0 else v.cos()  # torch.export refuses the branch

        class Function(torch.nn.Module):
            def __init__(self, function):
                super().__init__()
                self.function = function

            def forward(self, x):
                return self.function(x)

        def dual_level_free():
            try:
                level = torch._C._enter_dual_level()
            except RuntimeError:
                return False
            torch._C._exit_dual_level(level=level)
            return True

        def state():
            keys = torch._C.DispatchKey.__members__.values()
            return (len(torch._C._functorch.get_interpreter_stack() or ()), dual_level_free(),
                    torch.is_grad_enabled(), torch._C._is_fwd_grad_enabled(),
                    torch._C._len_torch_dispatch_stack(), torch._C._len_torch_function_stack(),
                    [torch._C._dispatch_tls_is_dispatch_key_included(key) for key in keys],
                    [torch._C._dispatch_tls_is_dispatch_key_excluded(key) for key in keys])

        def forward_tangent(x, t):
            with forward_ad.dual_level():
                return forward_ad.unpack_dual(g(forward_ad.make_dual(x, t))).tangent

        def backward(x):
            v = x.clone().requires_grad_()
            f(v).backward()
            return v.grad

        x = torch.tensor([0.3, -1.2, 2.5], dtype=torch.float64)
        rows = x.unsqueeze(0).expand(2, -1)
        d = x.sin() + x * x.cos()
        eager = {
            "hessian": (lambda: torch.func.hessian(f)(x), torch.diag(2 * x.cos() - x * x.sin())),
            "jacfwd": (lambda: torch.func.jacfwd(g)(x), torch.diag(d)),
            "jacrev": (lambda: torch.func.jacrev(g)(x), torch.diag(d)),
            "jvp": (lambda: torch.func.jvp(g, (x,), (torch.ones_like(x),))[1], d),
            "grad": (lambda: torch.func.grad(f)(x), d),
            "vmap": (lambda: torch.vmap(g)(rows), g(rows)),
            "vmap of grad": (lambda: torch.vmap(torch.func.grad(f))(rows), d.expand(2, -1)),
            "forward AD": (lambda: forward_tangent(x, torch.ones_like(x)), d),
            "backward": (lambda: backward(x), d),
            "torch.export": (lambda: torch.export.export(Function(g), (x,)).module()(x), g(x))}
        captures = [
            ("hessian", lambda x: torch.func.hessian(f)(x)),
            ("jacfwd", lambda x: torch.func.jacfwd(g)(x)),
            ("jacrev", lambda x: torch.func.jacrev(g)(x)),
            ("jvp", lambda x: torch.func.jvp(g, (x,), (torch.ones_like(x),))[1]),
            ("grad", lambda x: torch.func.grad(f)(x)),
            ("vmap", lambda x: torch.vmap(g)(x.unsqueeze(0).expand(2, -1))),
            ("vmap of grad",
             lambda x: torch.vmap(torch.func.grad(f))(x.unsqueeze(0).expand(2, -1))),
            ("chunked vmap", lambda x: torch.vmap(lambda r: r.softmax(0), chunk_size=1)(
                x.unsqueeze(0).expand(2, -1))),
            ("vmap over dimension 1", lambda x: torch.vmap(
                lambda c: c.cumsum(0) * c, in_dims=1, out_dims=1)(x.unsqueeze(0).expand(2, -1))),
            ("data-dependent branch", branch)]
        for label, function in captures:
            with self.subTest(label):
                before = state()
                first = self.verify(function, x, checks=("types",))["checks"][0]
                self.assertEqual(state(), before)
                for name, (run, expected) in eager.items():
                    with self.subTest(f"{label}, then {name}"):
                        self.assertTrue(torch.allclose(run(), expected, rtol=1e-12, atol=1e-12))
                second = self.verify(function, x, checks=("types",))["checks"][0]
                self.assertEqual((second["status"], second["message"]),
                                 (first["status"], first["message"]))
                if label == "vmap":
                    self.assertEqual(first["status"], "checked", first["message"])
                else:
                    self.assertEqual(first["status"], "unsupported", first["message"])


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


@live(HAS_JAX, f"needs {JAX}")
class JaxReference(unittest.TestCase):
    """The reference outputs of a JAX capture against the plain Python call."""

    def test_dictionary_order(self) -> None:
        """JAX's pytrees sort a dictionary's keys, so for `{"z": 9, "a": 2}` the call
        `next(iter(d.values())) + 1` returns 10 in Python and 3 under `jax.jit`. The reference
        rejects such a function instead of recording 3 as the function's output, and keeps a
        function that reads its dictionary by key."""
        import jax
        import jax.numpy as jnp
        from torchlean import _jax_reference, jaxpr

        d = {"z": jnp.array([9.0], jnp.float32), "a": jnp.array([2.0], jnp.float32)}

        def first(d):
            return next(iter(d.values())) + 1

        self.assertEqual(float(first(d)[0]), 10.0)
        self.assertEqual(float(jax.jit(first)(d)[0]), 3.0)
        with self.assertRaises(jaxpr.Unsupported):
            _jax_reference.references(first, d)
        record = _jax_reference.references(lambda d: d["z"] * 2 + d["a"], d)
        want = jaxpr.encode(jnp.array([20.0], jnp.float32))
        self.assertEqual(record["reference_outputs"], [want])
        # The public capture flattens the arguments before tracing, so it checks the order itself:
        # `verify` reports the capture as unsupported instead of comparing the trace with itself.
        import torchlean

        with self.assertRaises(NotImplementedError):
            torchlean._capture(first, (d,), "jax", ("compare",))
        with self.assertRaises(NotImplementedError):
            torchlean._capture(lambda x, d: x + next(iter(d.values())),
                               (jnp.array([1.0], jnp.float32),), "jax", ("compare",),
                               kwargs={"d": d})
        # A dictionary inside a namedtuple is sorted too; static leaves stay as they are; the
        # model the caller passed is not called (the check runs on a copy, as the trace does).
        import collections

        Box = collections.namedtuple("Box", "d")
        with self.assertRaises(NotImplementedError):
            torchlean._capture(lambda b: next(iter(b.d.values())) + 1, (Box(d),), "jax",
                               ("compare",))

        class Counting:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, d, mode="sum"):
                self.calls += 1
                return d["z"] + d["a"] if mode == "sum" else d["z"]

        model = Counting()
        document = torchlean._capture(model, (d,), "jax", ("compare",), kwargs={"mode": "sum"})
        self.assertIn("reference_outputs", document)
        self.assertEqual(model.calls, 0)
        if CHECKER.is_file():
            report = torchlean.verify(first, d, frontend="jax", checks=("compare",),
                                      checker=str(CHECKER))
            self.assertFalse(report["ok"])
            self.assertEqual([c["status"] for c in report["checks"]], ["unsupported"])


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
