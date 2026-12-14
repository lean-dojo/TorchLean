"""Import an ONNX model into TorchLean's IR.

Run ``python3 -m torchlean.onnx MODEL.onnx OUT.json`` (options below), or call ``lower`` or
``capture``. Run it as a module: as a script path, its directory would come first on
``sys.path`` and ``import onnx`` would import this file. The importer has the shape of
``torchlean.stablehlo``, and everything after its second stage is the Jaxpr importer's:

1. Reading. ``onnx.load``, ``onnx.checker.check_model`` and the static shape of every graph
   input: the model's own dimensions, or ``shapes`` (by input name) and ``dims`` (by symbolic
   dimension name) for the symbolic ones. A graph input that is also an initializer has a default
   value, which the document cannot hold; it is refused unless ``bind_defaults`` makes it that
   initializer.
2. Operator translation. ``function(model)`` turns the graph into a Python function of
   ``jax.lax`` calls, one rule per ONNX operator (``_RULES``), each written from the operator's
   schema at the model's opset; where the schema defines the operator by a function body
   (``LayerNormalization``, ``Softmax``, ``Gelu`` and others), the rule follows that body, operator
   by operator. Where the IR has an operator of the ONNX operator's meaning, the rule binds it
   (``torchlean.jaxpr.ir_operator``), so the program holds that operator with its rule, its
   pullback and its backend entries: ``relu``, ``leakyReLU``, ``elu`` (Elu, Selu, Celu),
   ``softplus`` (also inside Mish), ``gelu`` of either approximation, ``clamp`` (Clip,
   HardSigmoid), ``softmax`` and ``logSoftmax``, ``pool``, ``matmul``, ``convTranspose``, and
   ``gather`` and ``scatter`` at the
   index tuples of every Gather and Scatter operator, whose indices the IR checks at run time
   (an index outside its axis is an error, as onnxruntime raises; one known at import is refused
   then). Model-local functions are inlined and an ``If`` whose condition is known at import
   is its branch. A value that depends on no graph input and no parameter is known at import:
   integer, Boolean and data-movement results of known operands are computed then
   (``jax.ensure_compile_time_eval``), so ``Shape``, ``ConstantOfShape``, ``Range``, ``Expand``,
   a ``Reshape`` to a computed shape, ``Slice`` and ``Gather`` on shapes fold for the given input
   shapes. Floating arithmetic of known operands is kept in the program and also computed at
   import, as is every operator whose operands are all known (a Cast or a Concat of such a result
   too), so the operands that a rule needs as numbers (a shape, axes, pads, ``k``, a ``Range``
   bound, sizes) are known wherever the graph computes them from constants.
   An operand a rule needs as a number that is not known at import is refused with the node's
   name, as is an operator without a rule, under its domain and opset, and an attribute or mode a
   rule does not implement. Nothing is approximated silently.
3. Tracing. ``jax.make_jaxpr`` traces that function with 64-bit types on (``trace``), and the
   equations whose results no output reads are dropped (the traced copies of known values that
   the rules read only as numbers).
4. Lowering. ``torchlean.jaxpr.lower`` lowers the Jaxpr to TorchLean's typed IR, so every ONNX
   operator becomes the IR operators of the primitives its rule calls, and one table, the Jaxpr
   importer's, maps primitives to IR records.

The program's inputs are the graph inputs, in the graph's order, then the parameters: every
floating initializer that some node reads as data (not only as a shape, a bound or scales), in
the order of the graph's initializers. The document (frontend ``"onnx"``) lists them under
``"state"``: each entry names the initializer, its input position and its role, ``"buffer"`` for
an initializer that only ``BatchNormalization`` reads, as its running mean or variance, and
``"trainable"`` for every other one, with its value (element type, shape and words, as
``torchlean.jaxpr.encode`` writes them). ``state_file`` writes the values to a file of
little-endian words instead, each entry giving its ``"offset"`` and ``"count"``, for models too
large for JSON numbers. An initializer read only as a number stays a constant of the import.
``TorchLean.IR.Imported`` (``TorchLean/NN/IR/Imported.lean``) loads the document as a program
whose inputs after the graph inputs are state, and as an ``nn.Layer`` that trains with
``Trainer.create``. ``"sources"`` gives the ONNX source of each step: ``["input", null, name]``,
``["initializer", null, name]``, ``["default", null, name]`` for an input bound to its default,
``[op_type, node_name, output_name]`` for a step of a node's rule, or ``["constant", null, null]``
for a constant that no node's rule wrote.

The output is a checked IR program, not a verified translation. Lean checks that it is well typed
and that its payload matches it; nothing proves that it computes what the ONNX graph computes. The
tests compare imported programs with ``onnx.reference``, onnxruntime and the exporting frameworks on
recorded inputs only (``docs/ONNX.md``).

Command line: ``MODEL.onnx OUT.json [--shape NAME=D0,D1,...]... [--dim NAME=N]...
[--bind-defaults] [--state-file FILE]``.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.extend.core
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
from onnx import helper, numpy_helper

from . import _onnx_resize as _geometry
from . import jaxpr as _jaxpr
from ._artifact import _LEFT_FOLD, _matmul as _matmul_fields
from ._jax_reference import call_body

Unsupported = _jaxpr.Unsupported

# The domains whose operators the rules implement: ONNX's default domain under both its names.
_DOMAINS = ("", "ai.onnx")

# The ONNX element types the importer reads, by their numpy types; others (strings, complex,
# 4-bit and float8 types) are refused where they occur.
_ELEMENTS = {
    onnx.TensorProto.FLOAT: np.dtype(np.float32), onnx.TensorProto.DOUBLE: np.dtype(np.float64),
    onnx.TensorProto.FLOAT16: np.dtype(np.float16),
    onnx.TensorProto.BFLOAT16: np.dtype(helper.tensor_dtype_to_np_dtype(onnx.TensorProto.BFLOAT16)),
    onnx.TensorProto.BOOL: np.dtype(np.bool_), onnx.TensorProto.INT8: np.dtype(np.int8),
    onnx.TensorProto.INT16: np.dtype(np.int16), onnx.TensorProto.INT32: np.dtype(np.int32),
    onnx.TensorProto.INT64: np.dtype(np.int64), onnx.TensorProto.UINT8: np.dtype(np.uint8),
    onnx.TensorProto.UINT16: np.dtype(np.uint16), onnx.TensorProto.UINT32: np.dtype(np.uint32),
    onnx.TensorProto.UINT64: np.dtype(np.uint64)}


def _element(code: int, what: str) -> np.dtype:
    if code not in _ELEMENTS:
        raise Unsupported(f"ONNX import: {what} has the element type "
                          f"{onnx.TensorProto.DataType.Name(code)}, which the import does not read")
    return _ELEMENTS[code]


def _floating(dtype: Any) -> bool:
    return np.dtype(dtype).kind == "f" or np.dtype(dtype) == _ELEMENTS[onnx.TensorProto.BFLOAT16]


def _traced(value: Any) -> bool:
    return isinstance(value, jax.core.Tracer)


class _Rule:
    """The translation of one operator: ``run(call)`` returns its outputs. ``numbers`` are the
    input positions it reads as numbers (``_Call.number``), ``buffers`` those that hold running
    statistics, and ``moves`` says whether it only moves, compares or converts values, so that
    known operands give an exact result at import."""

    def __init__(self, run: Callable[[Any], Any], numbers: Sequence[int], buffers: Sequence[int],
                 moves: bool):
        self.run, self.numbers, self.buffers, self.moves = run, frozenset(numbers), \
            frozenset(buffers), moves


_RULES: dict[str, _Rule] = {}


def _rule(*names: str, numbers: Sequence[int] = (), buffers: Sequence[int] = (),
          moves: bool = False) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    def register(run: Callable[[Any], Any]) -> Callable[[Any], Any]:
        for name in names:
            _RULES[name] = _Rule(run, numbers, buffers, moves)
        return run
    return register


@functools.lru_cache(maxsize=None)
def _schema_defaults(op_type: str, opset: int) -> dict[str, Any]:
    """The attribute defaults of the default domain's schema of ``op_type`` in force at
    ``opset`` (``onnx.defs``), by attribute name; none for an operator without a schema there."""
    try:
        schema = onnx.defs.get_schema(op_type, opset, "")
    except onnx.defs.SchemaError:
        return {}
    return {name: helper.get_attribute_value(a.default_value)
            for name, a in schema.attributes.items()
            if a.default_value.type != onnx.AttributeProto.UNDEFINED}


class _Call:
    """One node being translated: its operands (``value``, ``number``), attributes (``attr``),
    the opset of its domain (``opset``) and the declared shapes of its outputs (``declared``)."""

    def __init__(self, node: onnx.NodeProto, opset: int, values: list[Any],
                 known: list[np.ndarray | None], attributes: dict[str, Any],
                 declarations: Sequence[list[int | None] | None] = ()):
        self.node, self.opset, self.values, self.known = node, opset, values, known
        self.attributes, self.declarations = attributes, list(declarations)

    @property
    def name(self) -> str:
        return f"{self.node.op_type} node {self.node.name or self.node.output[0]!r}"

    def fail(self, message: str) -> Unsupported:
        return Unsupported(f"ONNX import: {self.name} (opset {self.opset}): {message}")

    def has(self, i: int) -> bool:
        return i < len(self.values) and self.values[i] is not None

    def value(self, i: int) -> Any:
        if not self.has(i):
            raise self.fail(f"input {i} is missing")
        return self.values[i]

    def number(self, i: int, default: Any = None) -> np.ndarray | None:
        """Input ``i`` as a NumPy array, which it must be known at import to be; ``default``
        where the input is absent."""
        if not self.has(i):
            return default
        if self.known[i] is None:
            raise self.fail(f"input {i} ({self.node.input[i]!r}) is read as a number (a shape, "
                            "axes, a bound or scales) but depends on a graph input or a "
                            "parameter, so it is not known at import")
        return self.known[i]

    def attr(self, name: str, default: Any = None) -> Any:
        """The node's attribute ``name``; where the node has none, the default of the operator's
        schema at the node's opset (a FLOAT default is the schema's binary32 value), and
        ``default`` only for an attribute whose schema gives none."""
        if name in self.attributes:
            value = self.attributes[name]
        else:
            value = _schema_defaults(self.node.op_type, self.opset).get(name, default)
        return value.decode("utf-8") if isinstance(value, bytes) else value

    def ints(self, name: str, default: Any = None) -> list[int] | None:
        value = self.attr(name, default)
        return None if value is None else [int(v) for v in value]

    def outputs(self) -> int:
        return len(self.node.output)

    def declared(self, i: int) -> list[int | None] | None:
        """The dimensions that the graph declares for output ``i`` (a graph output or a
        ``value_info`` entry), ``None`` for a symbolic one; ``None`` where it declares no shape."""
        return self.declarations[i] if i < len(self.declarations) else None


def _const(value: Any, dtype: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.dtype(dtype))


def _axis(call: _Call, axis: int, rank: int, allow_rank: bool = False) -> int:
    axis = int(axis)
    normalized = axis + rank if axis < 0 else axis
    if normalized < 0 or normalized > rank or (normalized == rank and not allow_rank):
        raise call.fail(f"axis {axis} is outside rank {rank}")
    return normalized


def _shape(x: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in np.shape(x))


def _dtype(x: Any) -> np.dtype:
    return np.dtype(x.dtype)


def _broadcast(call: _Call, *xs: Any) -> list[Any]:
    """The operands broadcast to their NumPy broadcast shape, all of one element type."""
    if any(_dtype(x) != _dtype(xs[0]) for x in xs):
        raise call.fail("operands of different element types "
                        f"({', '.join(str(_dtype(x)) for x in xs)})")
    try:
        shape = np.broadcast_shapes(*[_shape(x) for x in xs])
    except ValueError as error:
        raise call.fail(f"shapes {[_shape(x) for x in xs]} do not broadcast") from error
    return [x if _shape(x) == shape else jnp.broadcast_to(x, shape) for x in xs]


def _legacy_broadcast(call: _Call, a: Any, b: Any) -> tuple[Any, Any]:
    """The operands of a binary operator below opset 7: equal shapes, or ``B`` broadcast to ``A``
    when ``broadcast`` is set, from ``axis`` (the trailing axes of ``A`` by default)."""
    sa, sb = _shape(a), _shape(b)
    if not call.attr("broadcast", 0):
        if sa != sb:
            raise call.fail(f"operand shapes {sa} and {sb} differ and broadcast is 0")
        return a, b
    axis = call.attr("axis")
    offset = len(sa) - len(sb) if axis is None else _axis(call, axis, len(sa))
    if math.prod(sb) == 1:
        return a, jnp.broadcast_to(jnp.reshape(b, ()), sa)
    if len(sb) > len(sa) or sa[offset:offset + len(sb)] != sb:
        raise call.fail(f"B of shape {sb} has neither one element nor the axes of A {sa} from "
                        f"axis {offset}")
    placed = jnp.reshape(b, (1,) * offset + sb + (1,) * (len(sa) - offset - len(sb)))
    return a, jnp.broadcast_to(placed, sa)


def _binary(call: _Call, f: Callable[[Any, Any], Any]) -> Any:
    a, b = call.value(0), call.value(1)
    if call.opset < 7:
        a, b = _legacy_broadcast(call, a, b)
    else:
        a, b = _broadcast(call, a, b)
    return f(a, b)


# Elementwise operators of one operand, as the lax primitive of the same meaning.
_UNARY = {"Abs": lax.abs, "Neg": lax.neg, "Exp": lax.exp, "Log": lax.log, "Sqrt": lax.sqrt,
          "Sin": lax.sin, "Cos": lax.cos, "Tan": lax.tan, "Asin": lax.asin, "Acos": lax.acos,
          "Atan": lax.atan, "Sinh": lax.sinh, "Cosh": lax.cosh, "Asinh": lax.asinh,
          "Acosh": lax.acosh, "Atanh": lax.atanh, "Tanh": lax.tanh, "Sigmoid": lax.logistic,
          "Erf": lax.erf, "Floor": lax.floor, "Ceil": lax.ceil, "Sign": lax.sign,
          "Not": lax.bitwise_not,
          "Round": lambda x: lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN)}

for _name, _f in _UNARY.items():
    _rule(_name)(lambda call, f=_f: f(call.value(0)))


@_rule("Reciprocal")
def _reciprocal(call: _Call) -> Any:
    x = call.value(0)
    return lax.div(_const(1, _dtype(x)), x)


def _operator(tag: str, meaning: Callable[[Any], Any], x: Any, frozen: Sequence[float] = (),
              fields: Sequence[dict[str, Any]] = ()) -> Any:
    """``meaning(x)`` as the registered IR operator ``tag`` on ``x`` and the frozen scalars
    ``frozen`` (rounded to ``x``'s element type), with the record ``[shape] + fields``, where
    ``x`` is floating; the composition ``meaning`` itself for other element types. So the program
    holds the IR's own operator, with its rule, its pullback (PyTorch's at the kinks) and its
    entries on every backend, where one exists."""
    if not _floating(_dtype(x)):
        return meaning(x)
    operands = [_const(v, _dtype(x)) for v in frozen]
    return _jaxpr.ir_operator(tag, [{"shape": list(_shape(x))}, *fields],
                              lambda z, *_: meaning(z), x, *operands)


def _softplus_of(x: Any) -> Any:
    # The IR's softplus at beta = 1 without a threshold (`Op.softplus .smooth`), which computes
    # x + log1p(exp(-x)) above 0 and log1p(exp(x)) elsewhere, so it neither overflows nor loses
    # the small values below 0.
    return _operator("softplus", jax.nn.softplus, x, (1.0,), [{"bool": False}])


@_rule("Relu")
def _relu(call: _Call) -> Any:
    x = call.value(0)
    return _operator("relu", lambda z: lax.max(z, _const(0, _dtype(z))), x)


@_rule("IsNaN", moves=True)
def _isnan(call: _Call) -> Any:
    x = call.value(0)
    return lax.ne(x, x)


@_rule("IsInf", moves=True)
def _isinf(call: _Call) -> Any:
    x = call.value(0)
    positive = lax.eq(x, _const(np.inf, _dtype(x)))
    negative = lax.eq(x, _const(-np.inf, _dtype(x)))
    detect_positive, detect_negative = call.attr("detect_positive", 1), \
        call.attr("detect_negative", 1)
    if detect_positive and detect_negative:
        return lax.bitwise_or(positive, negative)
    if detect_positive:
        return positive
    if detect_negative:
        return negative
    return np.zeros(_shape(x), np.bool_)


def _where_positive(x: Any, positive: Any, negative: Any) -> Any:
    # The negative branch at 0 and at a NaN, where PyTorch's pullbacks take the negative slope.
    return lax.select(lax.gt(x, _const(0, _dtype(x))), positive, negative)


@_rule("LeakyRelu")
def _leaky_relu(call: _Call) -> Any:
    x = call.value(0)
    alpha = call.attr("alpha")
    return _operator("leakyReLU",
                     lambda z: _where_positive(z, z, lax.mul(_const(alpha, _dtype(z)), z)),
                     x, (alpha,))


@_rule("PRelu")
def _prelu(call: _Call) -> Any:
    x, slope = call.value(0), call.value(1)
    if call.opset < 7:
        x, slope = _legacy_broadcast(call, x, slope)
    else:
        x, slope = _broadcast(call, x, slope)
    return _where_positive(x, x, lax.mul(slope, x))


def _elu_of(x: Any, alpha: float, scale: float, input_scale: float) -> Any:
    """The IR's ELU (`Op.elu`): ``x * scale`` above 0 and ``expm1(x * input_scale) * (alpha *
    scale)`` elsewhere, PyTorch's ``aten.elu``, whose instances are ONNX's Elu, Selu and Celu."""
    def meaning(z: Any) -> Any:
        d = _dtype(z)
        return _where_positive(z, lax.mul(z, _const(scale, d)),
                               lax.mul(lax.expm1(lax.mul(z, _const(input_scale, d))),
                                       lax.mul(_const(alpha, d), _const(scale, d))))
    return _operator("elu", meaning, x, (alpha, scale, input_scale))


@_rule("Elu")
def _elu(call: _Call) -> Any:
    # alpha (exp(x) - 1) below 0.
    return _elu_of(call.value(0), call.attr("alpha"), 1.0, 1.0)


@_rule("Selu")
def _selu(call: _Call) -> Any:
    # gamma x above 0, gamma (alpha exp(x) - alpha) elsewhere; the defaults are Selu-1's
    # (1.6732, 1.0507) below opset 6 and Selu-6's from it.
    return _elu_of(call.value(0), call.attr("alpha"), call.attr("gamma"), 1.0)


@_rule("Celu")
def _celu(call: _Call) -> Any:
    # max(0, x) + min(0, alpha (exp(x / alpha) - 1)), as PyTorch's celu computes it: the ELU at
    # input scale 1 / alpha, rounded to the element type.
    alpha = float(call.attr("alpha"))
    if alpha == 0:
        raise call.fail("alpha = 0 divides by zero")
    x = call.value(0)
    return _elu_of(x, alpha, 1.0, float(_const(1.0, _dtype(x)) / _const(alpha, _dtype(x))))


@_rule("Softplus")
def _softplus(call: _Call) -> Any:
    return _softplus_of(call.value(0))


@_rule("Softsign")
def _softsign(call: _Call) -> Any:
    x = call.value(0)
    return lax.div(x, lax.add(_const(1, _dtype(x)), lax.abs(x)))


@_rule("ThresholdedRelu")
def _thresholded_relu(call: _Call) -> Any:
    x = call.value(0)
    d = _dtype(x)
    return lax.select(lax.gt(x, _const(call.attr("alpha"), d)), x,
                      jnp.zeros_like(x))


def _clamp(x: Any, low: Any, high: Any) -> Any:
    """``x`` clamped to the frozen scalars ``low`` and ``high`` (either may be None) as the IR's
    clamp (`Op.clamp` with frozen bounds and the interior tie rule, PyTorch's ``hardtanh`` and
    number-bound ``clamp`` from 2.14: the slope is one strictly between the bounds), the IEEE
    ``minimum(maximum(x, low), high)``; the composition for other element types."""
    d = _dtype(x)
    bounds = [v for v in (low, high) if v is not None]
    which = "both" if len(bounds) == 2 else "below" if low is not None else "above"

    def meaning(z: Any) -> Any:
        if low is not None:
            z = lax.max(z, _const(low, d))
        return z if high is None else lax.min(z, _const(high, d))
    if not bounds:
        return x
    return _operator("clamp", meaning, x, bounds,
                     [{"code": ["clamp", which]}, {"bool": False},
                      {"code": ["clamp_ties", "interior"]}])


def _hard_sigmoid(x: Any, alpha: float, beta: float) -> Any:
    d = _dtype(x)
    return _clamp(lax.add(lax.mul(_const(alpha, d), x), _const(beta, d)), 0.0, 1.0)


@_rule("HardSigmoid")
def _hardsigmoid(call: _Call) -> Any:
    return _hard_sigmoid(call.value(0), call.attr("alpha"), call.attr("beta"))


@_rule("HardSwish")
def _hardswish(call: _Call) -> Any:
    # The schema's body: x * HardSigmoid<alpha = 1/6, beta = 0.5>(x), with alpha the body's
    # binary32 attribute 0.16666667163372040.
    x = call.value(0)
    return lax.mul(x, _hard_sigmoid(x, float(np.float32(1.0 / 6.0)), 0.5))


@_rule("Mish")
def _mish(call: _Call) -> Any:
    # The schema's body x * Tanh(Softplus(x)), with the IR's softplus.
    x = call.value(0)
    return lax.mul(x, lax.tanh(_softplus_of(x)))


@_rule("Gelu")
def _gelu(call: _Call) -> Any:
    # The IR's GELU of the same approximation (`Op.gelu`): the exact x Phi(x) over the IR's erf,
    # or the tanh formula; the meaning is the schema's body.
    x = call.value(0)
    approximate = call.attr("approximate", "none")
    if approximate not in ("none", "tanh"):
        raise call.fail(f"approximate={approximate!r} is not a GELU of the schema")

    def meaning(z: Any) -> Any:
        d = _dtype(z)
        half = lax.mul(_const(0.5, d), z)
        if approximate == "tanh":
            inner = lax.mul(_const(math.sqrt(2.0 / math.pi), d),
                            lax.add(z, lax.mul(_const(0.044715, d), lax.mul(lax.mul(z, z), z))))
            return lax.mul(half, lax.add(_const(1, d), lax.tanh(inner)))
        return lax.mul(half, lax.add(_const(1, d),
                                     lax.erf(lax.div(z, _const(math.sqrt(2.0), d)))))
    return _operator("gelu", meaning, x, fields=[{"code": ["gelu", approximate]}])


@_rule("Shrink")
def _shrink(call: _Call) -> Any:
    x = call.value(0)
    d = _dtype(x)
    lambd, bias = _const(call.attr("lambd"), d), _const(call.attr("bias"), d)
    zero = jnp.zeros_like(x)
    return lax.select(lax.lt(x, lax.neg(lambd)), lax.add(x, bias),
                      lax.select(lax.gt(x, lambd), lax.sub(x, bias), zero))


@_rule("Clip", numbers=(1, 2))
def _clip(call: _Call) -> Any:
    # min(max(x, low), high). Bounds known at import are the IR clamp's frozen scalars, so they
    # are no state; a bound computed from a graph input is a tensor of the input's shape.
    x = call.value(0)
    d = _dtype(x)
    if call.opset < 11:
        low, high = call.attr("min"), call.attr("max")
    else:
        bounds = []
        for i in (1, 2):
            if call.has(i) and call.known[i] is None:
                return _clip_tensor(call, x)
            bounds.append(None if not call.has(i) else call.number(i))
        low, high = bounds
    if any(b is not None and np.size(b) != 1 for b in (low, high)):
        raise call.fail("min and max are scalars")
    as_float = [None if b is None else float(np.asarray(b).reshape(())) for b in (low, high)]
    if not _floating(d):
        return _clip_composed(x, [None if b is None else _const(b, d) for b in (low, high)])
    return _clamp(x, *as_float)


def _clip_composed(x: Any, bounds: Sequence[Any]) -> Any:
    low, high = bounds
    if low is not None:
        x = lax.max(x, jnp.broadcast_to(low, _shape(x)))
    if high is not None:
        x = lax.min(x, jnp.broadcast_to(high, _shape(x)))
    return x


def _clip_tensor(call: _Call, x: Any) -> Any:
    # A bound that depends on a graph input: the IEEE maximum and minimum of the broadcast bounds.
    return _clip_composed(x, [call.value(i) if call.has(i) else None for i in (1, 2)])


@_rule("Identity", moves=True)
def _identity(call: _Call) -> Any:
    return call.value(0)


@_rule("Dropout", numbers=(1, 2))
def _dropout(call: _Call) -> Any:
    x = call.value(0)
    training = call.number(2, np.asarray(False)) if call.opset >= 12 else \
        np.asarray(call.attr("is_test") == 0 if call.opset < 7 else False)
    if bool(np.asarray(training)):
        raise call.fail("training mode draws a random mask, which the import does not model")
    if call.outputs() > 1:
        return [x, np.ones(_shape(x), np.bool_)]
    return x


# Elementwise operators of two operands with NumPy broadcasting (opset 7 on) or the legacy rule.
_BINARY = {"Add": lax.add, "Sub": lax.sub, "Mul": lax.mul, "And": lax.bitwise_and,
           "Or": lax.bitwise_or, "Xor": lax.bitwise_xor, "BitwiseAnd": lax.bitwise_and,
           "BitwiseOr": lax.bitwise_or, "BitwiseXor": lax.bitwise_xor}
_COMPARISONS = {"Equal": lax.eq, "Less": lax.lt, "LessOrEqual": lax.le, "Greater": lax.gt,
                "GreaterOrEqual": lax.ge}

for _name, _f in _BINARY.items():
    _rule(_name)(lambda call, f=_f: _binary(call, f))
for _name, _f in _COMPARISONS.items():
    _rule(_name, moves=True)(lambda call, f=_f: _binary(call, f))
_rule("BitwiseNot")(lambda call: lax.bitwise_not(call.value(0)))


@_rule("Div")
def _div(call: _Call) -> Any:
    # IEEE division for floats, truncation toward zero for integers (lax.div).
    return _binary(call, lax.div)


@_rule("Mod")
def _mod(call: _Call) -> Any:
    def mod(a: Any, b: Any) -> Any:
        remainder = lax.rem(a, b)
        if call.attr("fmod", 0) or _floating(_dtype(a)):
            if not call.attr("fmod", 0):
                raise call.fail("fmod=0 of floating operands is not defined by the schema")
            return remainder
        zero = _const(0, _dtype(a))
        # The remainder with the divisor's sign, as Python's % computes it.
        shift = lax.bitwise_and(lax.ne(remainder, zero),
                                lax.ne(lax.lt(remainder, zero), lax.lt(b, zero)))
        return lax.select(shift, lax.add(remainder, b), remainder)
    return _binary(call, mod)


@_rule("Pow")
def _pow(call: _Call) -> Any:
    x, y = call.value(0), call.value(1)
    if not _floating(_dtype(x)):
        raise call.fail("an integer base is not imported")
    if _dtype(y) != _dtype(x):
        y = lax.convert_element_type(y, _dtype(x))
    if call.opset < 7:
        x, y = _legacy_broadcast(call, x, y)
    else:
        x, y = _broadcast(call, x, y)
    return lax.pow(x, y)


@_rule("Where", moves=True)
def _where(call: _Call) -> Any:
    condition, x, y = call.value(0), call.value(1), call.value(2)
    x, y = _broadcast(call, x, y)
    shape = np.broadcast_shapes(_shape(condition), _shape(x))
    return lax.select(jnp.broadcast_to(condition, shape), jnp.broadcast_to(x, shape),
                      jnp.broadcast_to(y, shape))


def _variadic(call: _Call, f: Callable[[Any, Any], Any]) -> Any:
    xs = [call.value(i) for i in range(len(call.values)) if call.has(i)]
    if call.opset < 8 and any(_shape(x) != _shape(xs[0]) for x in xs):
        raise call.fail(f"operand shapes {[_shape(x) for x in xs]} differ; {call.node.op_type} "
                        "broadcasts from opset 8")
    xs = _broadcast(call, *xs)
    result = xs[0]
    for x in xs[1:]:
        result = f(result, x)
    return result


_rule("Max")(lambda call: _variadic(call, lax.max))
_rule("Min")(lambda call: _variadic(call, lax.min))
_rule("Sum")(lambda call: _variadic(call, lax.add))


@_rule("Mean")
def _mean(call: _Call) -> Any:
    total = _variadic(call, lax.add)
    count = sum(1 for i in range(len(call.values)) if call.has(i))
    return lax.div(total, _const(count, _dtype(total)))


def _converted(x: Any, dtype: np.dtype) -> Any:
    """``x`` converted to ``dtype``: to Booleans the schema's nonzero test (NaN and both zeros as
    IEEE comparison says: NaN is true, ``±0`` false), an IR comparison rather than a conversion
    step; to another type ``lax.convert_element_type``."""
    if dtype == np.bool_ and _dtype(x) != np.bool_:
        return lax.ne(x, jnp.zeros_like(x))
    return lax.convert_element_type(x, dtype)


@_rule("Cast", moves=True)
def _cast(call: _Call) -> Any:
    return _converted(call.value(0), _element(call.attr("to"), call.name))


@_rule("CastLike", moves=True)
def _cast_like(call: _Call) -> Any:
    return _converted(call.value(0), _dtype(call.value(1)))


# Matrix products and convolutions.

def _product(a: Any, b: Any) -> Any:
    """NumPy's matmul of ``a`` and ``b``: the IR's ``matmul`` for floating operands, whose rule
    adds each entry's products in a left fold, and the contraction of ``jnp.matmul`` for
    others."""
    if not _floating(_dtype(a)):
        return jnp.matmul(a, b)
    out = jax.eval_shape(jnp.matmul, a, b).shape
    fields, _ = _matmul_fields(list(_shape(a)), list(_shape(b)), [int(d) for d in out])
    return _jaxpr.ir_operator("matmul", fields, jnp.matmul, a, b)


@_rule("MatMul")
def _matmul(call: _Call) -> Any:
    a, b = call.value(0), call.value(1)
    if _dtype(a) != _dtype(b):
        raise call.fail(f"operands of {_dtype(a)} and {_dtype(b)}")
    return _product(a, b)


@_rule("Gemm")
def _gemm(call: _Call) -> Any:
    a, b = call.value(0), call.value(1)
    if call.attr("transA", 0):
        a = jnp.transpose(a)
    if call.attr("transB", 0):
        b = jnp.transpose(b)
    if len(_shape(a)) != 2 or len(_shape(b)) != 2:
        raise call.fail(f"A and B must be matrices, got {_shape(a)} and {_shape(b)}")
    d = _dtype(a)
    y = _product(a, b)
    alpha, beta = float(call.attr("alpha", 1.0)), float(call.attr("beta", 1.0))
    if alpha != 1.0:
        y = lax.mul(_const(alpha, d), y)
    if call.has(2):
        c = call.value(2)
        if call.opset < 7 and not call.attr("broadcast", 0) and _shape(c) != _shape(y):
            raise call.fail(f"C has shape {_shape(c)}, not {_shape(y)}, and broadcast is 0")
        if beta != 1.0:
            c = lax.mul(_const(beta, d), c)
        y = lax.add(y, jnp.broadcast_to(c, _shape(y)))
    return y


def _pads(call: _Call, spatial: Sequence[int], kernel: Sequence[int], strides: Sequence[int],
          dilations: Sequence[int]) -> list[tuple[int, int]]:
    """The low and high padding of each spatial axis from ``pads`` or ``auto_pad``."""
    rank = len(spatial)
    auto_pad = call.attr("auto_pad", "NOTSET")
    if auto_pad in ("NOTSET", ""):
        pads = call.ints("pads", [0] * (2 * rank))
        if len(pads) != 2 * rank:
            raise call.fail(f"expected {2 * rank} pad entries, got {pads}")
        return [(pads[j], pads[rank + j]) for j in range(rank)]
    if auto_pad == "VALID":
        return [(0, 0)] * rank
    if auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
        raise call.fail(f"auto_pad={auto_pad!r} is not a mode of the schema")
    result = []
    for n, k, s, d in zip(spatial, kernel, strides, dilations):
        out = -(-n // s)
        total = max(0, (out - 1) * s + (k - 1) * d + 1 - n)
        small = total // 2
        result.append((small, total - small) if auto_pad == "SAME_UPPER" else
                      (total - small, small))
    return result


def _window_steps(call: _Call, name: str, rank: int) -> list[int]:
    """The ``strides`` or ``dilations`` (``name``) of a convolution, transposed convolution or pool
    over ``rank`` spatial axes, ``1`` along each where the node has none: one entry per spatial
    axis, each positive, as the schema requires and onnxruntime checks at load ("Attribute
    strides must only contain positive values"). Anything else is refused by name here, before
    the clamps of ``_windowed`` and ``_transposed_windowed`` and before any backend sees it."""
    values = call.ints(name, [1] * rank)
    if len(values) != rank or any(v < 1 for v in values):
        raise call.fail(f"{name} {values} are not {rank} positive entries, one per spatial axis, "
                        "as the schema requires")
    return values


def _windowed(spatial: Sequence[int], kernel: Sequence[int], strides: Sequence[int],
              dilations: Sequence[int], padding: Sequence[tuple[int, int]]
              ) -> tuple[list[int], list[int]]:
    """The strides and dilations of a convolution or pool over the ``spatial`` axes as its rule
    passes them on (to the JAX function and to the IR's record), clamped where they are not
    read: a dilation along an axis whose kernel has one cell is ``1``, and a stride above
    ``n + low + high + e + 1``, ``e`` the dilated kernel extent, is that bound, at which and
    above which the axis has the same windows (one at offset 0, or none) in floor and in ceil
    mode. It is the rule of the CUDA entries (``windowed``, ``TorchLean/NN/LibTorch/Kernel.lean``),
    which clamp the programs of every frontend; here it runs before any backend, XLA's
    included, sees an attribute of ``2^32`` or more along an axis of one window."""
    dilations = [1 if k <= 1 else d for k, d in zip(kernel, dilations)]
    strides = [min(s, n + lo + hi + ((k - 1) * d + 1 if k else 0) + 1) for s, n, k, d, (lo, hi)
               in zip(strides, spatial, kernel, dilations, padding)]
    return strides, dilations


def _transposed_windowed(spatial: Sequence[int], kernel: Sequence[int], strides: Sequence[int],
                         extra: Sequence[int], dilations: Sequence[int]
                         ) -> tuple[list[int], list[int]]:
    """The strides and dilations of a transposed convolution as its rule passes them on,
    clamped where they are not read: along an axis of one input entry the stride, and along an
    axis whose kernel has one cell the dilation, is at most the output padding ``extra`` plus
    one. The output extents and the entries read stay the same, and so does whether the output
    padding lies below the larger of the two. The CUDA entries' rule (``transposedWindowed``)."""
    return ([min(s, e + 1) if n <= 1 else s for n, s, e in zip(spatial, strides, extra)],
            [min(d, e + 1) if k <= 1 else d for k, d, e in zip(kernel, dilations, extra)])


@_rule("Conv")
def _conv(call: _Call) -> Any:
    x, w = call.value(0), call.value(1)
    rank = len(_shape(w)) - 2
    if rank < 1 or len(_shape(x)) != rank + 2:
        raise call.fail(f"data {_shape(x)} and weight {_shape(w)} are not N, C and {rank} "
                        "spatial axes")
    kernel = _shape(w)[2:]
    strides = _window_steps(call, "strides", rank)
    dilations = _window_steps(call, "dilations", rank)
    if call.ints("kernel_shape") not in (None, list(kernel)):
        raise call.fail(f"kernel_shape {call.ints('kernel_shape')} is not the weight's {kernel}")
    padding = _pads(call, _shape(x)[2:], kernel, strides, dilations)
    if any(lo < 0 or hi < 0 for lo, hi in padding):
        raise call.fail("negative padding is not imported")
    strides, dilations = _windowed(_shape(x)[2:], kernel, strides, dilations, padding)
    spatial = "".join("DHW"[3 - rank + j] if rank <= 3 else chr(ord("a") + j)
                      for j in range(rank))
    numbers = ("NC" + spatial, "OI" + spatial, "NC" + spatial)
    y = lax.conv_general_dilated(x, w, strides, padding, rhs_dilation=dilations,
                                 dimension_numbers=numbers,
                                 feature_group_count=int(call.attr("group", 1)))
    if call.has(2):
        bias = call.value(2)
        y = lax.add(y, jnp.broadcast_to(jnp.reshape(bias, (1, -1) + (1,) * rank), _shape(y)))
    return y


@_rule("ConvTranspose")
def _conv_transpose(call: _Call) -> Any:
    # The IR's transposed convolution (`Op.convTranspose`), whose kernel has ONNX's layout
    # (C, M / group, kernel...): output extent stride (n - 1) + output_padding + (k - 1) dilation
    # + 1 - pad_begin - pad_end, the pads from `pads`, or from `auto_pad` or `output_shape` (the
    # schema's total padding, split as SAME_UPPER puts the smaller half first and every other
    # mode last).
    x, w = call.value(0), call.value(1)
    rank = len(_shape(w)) - 2
    shape, kernel = _shape(x), _shape(w)[2:]
    if rank < 1 or len(shape) != rank + 2:
        raise call.fail(f"data {shape} and weight {_shape(w)} are not N, C and {rank} spatial "
                        "axes")
    if not _floating(_dtype(x)) or _dtype(w) != _dtype(x):
        raise call.fail("only floating data and weights of one element type are imported")
    if call.ints("kernel_shape") not in (None, list(kernel)):
        raise call.fail(f"kernel_shape {call.ints('kernel_shape')} is not the weight's {kernel}")
    group = int(call.attr("group", 1))
    channels, per_group = _shape(w)[0], _shape(w)[1]
    if group < 1 or shape[1] != channels or channels % group:
        raise call.fail(f"{shape[1]} input channels for a weight of {channels} in {group} groups")
    strides = _window_steps(call, "strides", rank)
    dilations = _window_steps(call, "dilations", rank)
    extra = call.ints("output_padding", [0] * rank)
    if any(e >= max(s, dd) for e, s, dd in zip(extra, strides, dilations)):
        # onnxruntime ("output_padding[0] (2) must be less than max(stride, dilation)") and
        # PyTorch's conv_transpose refuse it: the padding would add a row no input entry reaches.
        raise call.fail(f"output_padding {extra} is not below max(stride, dilation) for strides "
                        f"{strides} and dilations {dilations}")
    spatial = shape[2:]
    total = None
    if call.ints("output_shape") is not None:
        target = call.ints("output_shape")[-rank:]
        total = [s * (n - 1) + e + (k - 1) * d + 1 - t
                 for n, k, s, d, e, t in zip(spatial, kernel, strides, dilations, extra, target)]
    elif call.attr("auto_pad", "NOTSET") in ("SAME_UPPER", "SAME_LOWER"):
        total = [s * (n - 1) + e + (k - 1) * d + 1 - n * s
                 for n, k, s, d, e in zip(spatial, kernel, strides, dilations, extra)]
    if total is not None:
        if any(t < 0 for t in total):
            raise call.fail(f"the output shape needs negative padding {total}")
        upper = call.attr("auto_pad", "NOTSET") == "SAME_UPPER"
        padding = [(t // 2, t - t // 2) if upper else (t - t // 2, t // 2) for t in total]
    elif call.attr("auto_pad", "NOTSET") in ("NOTSET", "", "VALID"):
        pads = call.ints("pads", [0] * (2 * rank)) if call.attr("auto_pad", "NOTSET") != "VALID" \
            else [0] * (2 * rank)
        if len(pads) != 2 * rank:
            raise call.fail(f"expected {2 * rank} pad entries, got {pads}")
        padding = [(pads[j], pads[rank + j]) for j in range(rank)]
    else:
        raise call.fail(f"auto_pad={call.attr('auto_pad')!r} is not a mode of the schema")
    if any(lo < 0 or hi < 0 for lo, hi in padding) or any(e < 0 for e in extra):
        raise call.fail("negative padding is not imported")
    strides, dilations = _transposed_windowed(spatial, kernel, strides, extra, dilations)
    d = _dtype(x)
    bias = call.value(2) if call.has(2) else np.zeros(group * per_group, d)
    if _shape(bias) != (group * per_group,):
        raise call.fail(f"bias of shape {_shape(bias)} for {group * per_group} output channels")

    def meaning(kernel_value: Any, b: Any, z: Any) -> Any:
        # The gradient of the convolution: the input dilated by the strides, the kernel flipped,
        # its two channel axes exchanged within each group.
        grouped = jnp.reshape(kernel_value, (group, channels // group, per_group) + kernel)
        flipped = jnp.flip(jnp.reshape(jnp.swapaxes(grouped, 1, 2),
                                       (group * per_group, channels // group) + kernel),
                           axis=tuple(range(2, rank + 2)))
        windows = [((k - 1) * dd - lo, (k - 1) * dd - hi + e)
                   for k, dd, (lo, hi), e in zip(kernel, dilations, padding, extra)]
        letters = "".join("DHW"[3 - rank + j] if rank <= 3 else chr(ord("a") + j)
                          for j in range(rank))
        y = lax.conv_general_dilated(z, flipped, [1] * rank, windows, lhs_dilation=strides,
                                     rhs_dilation=dilations,
                                     dimension_numbers=("NC" + letters, "OI" + letters,
                                                        "NC" + letters),
                                     feature_group_count=group)
        return lax.add(y, jnp.broadcast_to(jnp.reshape(b, (1, -1) + (1,) * rank), _shape(y)))
    axes = list(range(rank + 2))
    fields = [{"shape": list(shape)}, {"shape": list(_shape(w))}, {"nat": rank}, {"nats": axes},
              {"nats": [1, 0] + axes[2:]}, {"nats": strides},
              {"nats": [lo for lo, _ in padding]}, {"nats": [hi for _, hi in padding]},
              {"nats": extra}, {"nats": dilations}, {"nat": group}]
    return _jaxpr.ir_operator("convTranspose", fields, meaning, w, bias, x)


def _window(call: _Call, x: Any) -> tuple[list[int], list[int], list[int], list[tuple[int, int]],
                                           list[int]]:
    """The kernel, strides, dilations (positive, ``_window_steps``, and clamped where they are not
    read, ``_windowed``) and padding of a pooling node over the spatial axes of ``x``, and the
    extra high padding that ``ceil_mode`` adds: the last window that starts inside the input or
    its low padding is kept."""
    spatial = _shape(x)[2:]
    rank = len(spatial)
    kernel = call.ints("kernel_shape")
    if kernel is None or len(kernel) != rank:
        raise call.fail(f"kernel_shape {kernel} for {rank} spatial axes")
    strides = _window_steps(call, "strides", rank)
    dilations = _window_steps(call, "dilations", rank)
    padding = _pads(call, spatial, kernel, strides, dilations)
    strides, dilations = _windowed(spatial, kernel, strides, dilations, padding)
    extra = [0] * rank
    if call.attr("ceil_mode", 0):
        for j, (n, k, s, d, (lo, hi)) in enumerate(zip(spatial, kernel, strides, dilations,
                                                      padding)):
            span = (k - 1) * d + 1
            out = -(-(n + lo + hi - span) // s) + 1
            if (out - 1) * s >= n + lo:
                out -= 1
            extra[j] = max(0, (out - 1) * s + span - (n + lo + hi))
    return kernel, strides, dilations, padding, extra


def _pool(call: _Call, x: Any, code: str, kernel: Sequence[int], strides: Sequence[int],
          dilations: Sequence[int], padding: Sequence[tuple[int, int]],
          meaning: Callable[[Any], Any]) -> Any:
    """The pooling ``meaning(x)`` as the IR's ``pool`` with that window (the batch and channel
    axes with the unit window) and the op table's pool code named ``code``, where the IR has it: a
    floating operand and padding of at most half the kernel on each side, as the IR's window
    requires (``Shape.poolExtent``). Otherwise the composition ``meaning`` itself."""
    if not _floating(_dtype(x)) or any(lo > k // 2 or hi > k // 2
                                       for (lo, hi), k in zip(padding, kernel)):
        return meaning(x)
    rank = len(_shape(x))
    lead = rank - len(kernel)
    fields = [{"shape": list(_shape(x))},
              {"code": ["pool", code]},
              {"nats": [1] * lead + list(kernel)}, {"nats": [1] * lead + list(strides)},
              {"nats": [0] * lead + [lo for lo, _ in padding]},
              {"nats": [0] * lead + [hi for _, hi in padding]},
              {"nats": [1] * lead + list(dilations)},
              {"bool": bool(call.attr("ceil_mode", 0))}, _LEFT_FOLD]
    return _jaxpr.ir_operator("pool", fields, meaning, x)


@_rule("MaxPool")
def _max_pool(call: _Call) -> Any:
    if call.outputs() > 1 and call.node.output[1]:
        raise call.fail("the Indices output is not imported")
    if call.attr("storage_order", 0):
        raise call.fail("storage_order=1 is not imported")
    x = call.value(0)
    kernel, strides, dilations, padding, extra = _window(call, x)
    d = _dtype(x)
    init = _const(-np.inf, d) if _floating(d) else _const(np.iinfo(d).min, d)
    pads = [(0, 0), (0, 0)] + [(lo, hi + e) for (lo, hi), e in zip(padding, extra)]

    def meaning(z: Any) -> Any:
        # Windowed maxima over the input padded with -inf (the type's least value).
        return lax.reduce_window(z, init, lax.max, (1, 1) + tuple(kernel),
                                 (1, 1) + tuple(strides), pads,
                                 window_dilation=(1, 1) + tuple(dilations))
    return _pool(call, x, "max", kernel, strides, dilations, padding, meaning)


@_rule("AveragePool")
def _average_pool(call: _Call) -> Any:
    # The window sum divided by the number of entries it covers: the input's, and the explicit
    # padding's with count_include_pad; never the padding that ceil_mode adds.
    x = call.value(0)
    kernel, strides, dilations, padding, extra = _window(call, x)
    d = _dtype(x)
    window = ((1, 1) + tuple(kernel), (1, 1) + tuple(strides))
    pads = [(0, 0), (0, 0)] + [(lo, hi + e) for (lo, hi), e in zip(padding, extra)]
    include = bool(call.attr("count_include_pad", 0))
    ones = np.ones(_shape(x), np.float64)
    counted = pads
    if include:
        ones = np.pad(ones, [(0, 0), (0, 0)] + padding, constant_values=1.0)
        counted = [(0, 0), (0, 0)] + [(0, e) for e in extra]
    with jax.ensure_compile_time_eval():
        counts = np.asarray(lax.reduce_window(ones, 0.0, lax.add, *window, counted,
                                              window_dilation=(1, 1) + tuple(dilations)))

    def meaning(z: Any) -> Any:
        total = lax.reduce_window(z, _const(0, d), lax.add, *window, pads,
                                  window_dilation=(1, 1) + tuple(dilations))
        return lax.div(total, counts.astype(d))
    return _pool(call, x, "avg" if include else "avg_exclude_pad", kernel, strides, dilations,
                 padding, meaning)


def _reduce(x: Any, axes: Sequence[int], kind: str) -> Any:
    """The reduction ``kind`` of ``x`` over ``axes`` as one reduction over one axis: the reduced
    axes are moved last, in order, and merged, which keeps the row-major order of the fold over
    them, so the IR's one-axis reduction computes the same left fold."""
    axes = sorted(axes)
    shape = _shape(x)
    if len(axes) > 1:
        rest = [a for a in range(len(shape)) if a not in axes]
        if rest + axes != list(range(len(shape))):
            x = jnp.transpose(x, rest + axes)
        x = jnp.reshape(x, [shape[a] for a in rest] + [math.prod(shape[a] for a in axes)])
        axes = [len(rest)]
    d = _dtype(x)
    if kind == "sum":
        return lax.reduce(x, _const(0, d), lax.add, tuple(axes))
    if kind == "prod":
        return lax.reduce(x, _const(1, d), lax.mul, tuple(axes))
    if kind == "max":
        low = -np.inf if _floating(d) else (False if d == np.bool_ else np.iinfo(d).min)
        return lax.reduce(x, _const(low, d), lax.max, tuple(axes))
    high = np.inf if _floating(d) else (True if d == np.bool_ else np.iinfo(d).max)
    return lax.reduce(x, _const(high, d), lax.min, tuple(axes))


def _keep(x: Any, shape: Sequence[int], axes: Sequence[int]) -> Any:
    return jnp.reshape(x, [1 if a in axes else n for a, n in enumerate(shape)])


@_rule("GlobalAveragePool", "GlobalMaxPool")
def _global_pool(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axes = list(range(2, len(shape)))
    spatial = list(shape[2:])
    if call.node.op_type == "GlobalMaxPool":
        return _pool(call, x, "max", spatial, [1] * len(spatial), [1] * len(spatial),
                     [(0, 0)] * len(spatial),
                     lambda z: _keep(_reduce(z, axes, "max"), shape, axes))
    return _pool(call, x, "avg_exclude_pad", spatial, [1] * len(spatial), [1] * len(spatial),
                 [(0, 0)] * len(spatial),
                 lambda z: _keep(lax.div(_reduce(z, axes, "sum"),
                                         _const(math.prod(spatial), _dtype(z))), shape, axes))


# Reductions, by the schema's function bodies: the mean divides the row-major sum by the entry
# count, L1 is the sum of |x|, L2 the root of the sum of x * x and LogSum the log of the sum.
# LogSumExp is m + log(sum(exp(x - m))) with m the largest finite entry of the fiber (0 where it
# has none), as onnxruntime and onnx.reference shift it, so a large entry does not overflow exp:
# the log of the sum of exp(x) over the reals, -inf for a fiber of -inf entries.
_REDUCTION_OPS = ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1",
                  "ReduceL2", "ReduceSumSquare", "ReduceLogSum", "ReduceLogSumExp")


@_rule(*_REDUCTION_OPS, numbers=(1,))
def _reduction(call: _Call) -> Any:
    op = call.node.op_type
    x = call.value(0)
    shape = _shape(x)
    from_input = call.opset >= (13 if op == "ReduceSum" else 18)
    axes = call.number(1) if from_input else None
    if axes is not None and call.attr("axes") is not None:
        raise call.fail("axes given both as attribute and input")
    if axes is None:
        axes = call.attr("axes")
    axes = [] if axes is None else [int(a) for a in np.asarray(axes).reshape(-1)]
    if not axes:
        if call.attr("noop_with_empty_axes", 0):
            # The identity reduction keeps every entry, and the composite reductions still take
            # their elementwise steps, as their schemas' function bodies and onnx.reference do:
            # ReduceSumSquare squares, ReduceL1 takes magnitudes, ReduceL2 the root of the
            # square and ReduceLogSum the log. ReduceLogSumExp of one entry is the entry, as its
            # shifted form below gives it.
            return {"ReduceL1": lambda: lax.abs(x), "ReduceL2": lambda: lax.sqrt(lax.mul(x, x)),
                    "ReduceSumSquare": lambda: lax.mul(x, x),
                    "ReduceLogSum": lambda: lax.log(x)}.get(op, lambda: x)()
        axes = list(range(len(shape)))
    axes = sorted(_axis(call, a, len(shape)) for a in axes)
    if len(set(axes)) != len(axes):
        raise call.fail(f"duplicate reduction axes {axes}")
    count = math.prod(shape[a] for a in axes)
    kind = {"ReduceMax": "max", "ReduceMin": "min", "ReduceProd": "prod"}.get(op, "sum")
    rest = math.prod(n for a, n in enumerate(shape) if a not in axes)
    if op == "ReduceMean" and count == 0 and rest != 0:
        raise call.fail("a mean over an empty fiber is refused: ONNX leaves it undefined")
    if op in ("ReduceMax", "ReduceMin") and count == 0 and rest != 0:
        raise call.fail("a maximum or minimum over no entries is refused")
    if op == "ReduceLogSumExp":
        d = _dtype(x)
        finite = lax.select(lax.eq(lax.abs(x), _const(np.inf, d)),
                            jnp.full(shape, -np.inf, d), x)
        top = _reduce(finite, axes, "max") if count else jnp.full(
            [n for a, n in enumerate(shape) if a not in axes], -np.inf, d)
        shift = lax.select(lax.eq(top, _const(-np.inf, d)), jnp.zeros_like(top), top)
        spread = jnp.broadcast_to(_keep(shift, shape, axes), shape)
        y = lax.add(lax.log(_reduce(lax.exp(lax.sub(x, spread)), axes, "sum")), shift)
        return _keep(y, shape, axes) if call.attr("keepdims", 1) else y
    operand = {"ReduceL1": lambda: lax.abs(x), "ReduceL2": lambda: lax.mul(x, x),
               "ReduceSumSquare": lambda: lax.mul(x, x)}.get(op, lambda: x)()
    y = _reduce(operand, axes, kind)
    if op == "ReduceMean":
        y = lax.div(y, _const(count, _dtype(x)))
    elif op == "ReduceL2":
        y = lax.sqrt(y)
    elif op == "ReduceLogSum":
        y = lax.log(y)
    return _keep(y, shape, axes) if call.attr("keepdims", 1) else y


@_rule("ArgMax", "ArgMin")
def _arg(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", 0), len(shape))
    f = lax.argmax if call.node.op_type == "ArgMax" else lax.argmin
    if call.attr("select_last_index", 0):
        index = lax.sub(_const(shape[axis] - 1, np.int64),
                        f(lax.rev(x, (axis,)), axis, np.int64))
    else:
        index = f(x, axis, np.int64)
    return _keep(index, shape, [axis]) if call.attr("keepdims", 1) else index


# Normalization and attention-style composites.

@_rule("Softmax", "LogSoftmax")
def _softmax(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    log = call.node.op_type == "LogSoftmax"

    def body(z: Any, axis: int) -> Any:
        # The schema's body: z - ReduceMax(z), Exp, then Div by (or, for LogSoftmax, Sub the
        # Log of) the ReduceSum.
        centered = lax.sub(z, jnp.broadcast_to(_keep(_reduce(z, [axis], "max"), _shape(z),
                                                     [axis]), _shape(z)))
        e = lax.exp(centered)
        total = jnp.broadcast_to(_keep(_reduce(e, [axis], "sum"), _shape(z), [axis]), _shape(z))
        return lax.sub(centered, lax.log(total)) if log else lax.div(e, total)

    def bound(z: Any, axis: int) -> Any:
        # The IR's softmax or log-softmax along the axis (`Op.softmax`, `Op.logSoftmax`), whose
        # meaning is the body; the body itself for other element types.
        if not _floating(_dtype(z)):
            return body(z, axis)
        return _jaxpr.ir_operator("logSoftmax" if log else "softmax",
                                  [{"shape": list(_shape(z))}, {"nat": axis}],
                                  lambda v: body(v, axis), z)
    if call.opset >= 13:
        return bound(x, _axis(call, call.attr("axis"), len(shape)))
    # Below opset 13 the input is coerced to [prod(d < axis), prod(d >= axis)].
    axis = _axis(call, call.attr("axis"), len(shape))
    rows = jnp.reshape(x, (math.prod(shape[:axis]), math.prod(shape[axis:])))
    return jnp.reshape(bound(rows, 1), shape)


@_rule("BatchNormalization", buffers=(3, 4))
def _batch_norm(call: _Call) -> Any:
    # Inference: (x - mean) / sqrt(var + epsilon) * scale + bias, per channel of axis 1.
    if call.attr("training_mode", 0):
        raise call.fail("training_mode=1 computes batch statistics; export the model in "
                        "inference mode")
    if call.opset < 7 and not call.attr("is_test", 0):
        raise call.fail("is_test=0 is not supported")
    if call.opset < 9 and not call.attr("spatial", 1):
        raise call.fail("spatial=0 is not supported")
    x, scale, bias, mean, var = (call.value(i) for i in range(5))
    shape = _shape(x)
    if len(shape) < 2:
        raise call.fail(f"expected input rank at least 2, got {shape}")
    d = _dtype(x)

    def spread(v: Any) -> Any:
        if _shape(v) != (shape[1],):
            raise call.fail(f"per-channel tensors must have shape [{shape[1]}], got {_shape(v)}")
        return jnp.broadcast_to(jnp.reshape(v, (1, shape[1]) + (1,) * (len(shape) - 2)), shape)
    epsilon = _const(np.float32(call.attr("epsilon", np.float32(1e-5))), d)
    root = lax.sqrt(lax.add(var, jnp.broadcast_to(epsilon, _shape(var))))
    normalized = lax.div(lax.sub(x, spread(mean)), spread(root))
    return lax.add(lax.mul(normalized, spread(scale)), spread(bias))


def _stash(call: _Call, x: Any) -> np.dtype:
    """The element type a normalization computes in: binary32 for ``stash_type=1`` (the
    default), the input's for a stash type equal to it."""
    stash = _element(call.attr("stash_type", 1), call.name)
    if stash != np.float32 and stash != _dtype(x):
        raise call.fail(f"stash_type {stash} is neither binary32 nor the input's type")
    return stash


@_rule("LayerNormalization")
def _layer_norm(call: _Call) -> Any:
    # The schema's body: Mean, D = X - Mean, Var = mean of D * D, InvStdDev = Reciprocal(Sqrt(
    # Var + epsilon)), Normalized = D * InvStdDev, at the stash type, then cast back and
    # Normalized * Scale + B.
    x, scale = call.value(0), call.value(1)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", -1), len(shape))
    axes = list(range(axis, len(shape)))
    stash = _stash(call, x)
    z = lax.convert_element_type(x, stash)
    count = _const(math.prod(shape[axis:]), stash)
    mean = _keep(lax.div(_reduce(z, axes, "sum"), count), shape, axes)
    deviation = lax.sub(z, jnp.broadcast_to(mean, shape))
    var = _keep(lax.div(_reduce(lax.mul(deviation, deviation), axes, "sum"), count), shape, axes)
    epsilon = _const(np.float32(call.attr("epsilon", np.float32(1e-5))), stash)
    inv = lax.div(_const(1, stash), lax.sqrt(lax.add(var, jnp.broadcast_to(epsilon,
                                                                           _shape(var)))))
    normalized = lax.convert_element_type(lax.mul(deviation, jnp.broadcast_to(inv, shape)),
                                          _dtype(x))
    y = lax.mul(normalized, jnp.broadcast_to(scale, shape))
    if call.has(2):
        y = lax.add(y, jnp.broadcast_to(call.value(2), shape))
    return [y, mean, inv][:call.outputs()]


@_rule("RMSNormalization")
def _rms_norm(call: _Call) -> Any:
    x, scale = call.value(0), call.value(1)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", -1), len(shape))
    axes = list(range(axis, len(shape)))
    stash = _stash(call, x)
    z = lax.convert_element_type(x, stash)
    count = _const(math.prod(shape[axis:]), stash)
    mean = _keep(lax.div(_reduce(lax.mul(z, z), axes, "sum"), count), shape, axes)
    epsilon = _const(np.float32(call.attr("epsilon", np.float32(1e-5))), stash)
    root = lax.sqrt(lax.add(mean, jnp.broadcast_to(epsilon, _shape(mean))))
    normalized = lax.convert_element_type(lax.div(z, jnp.broadcast_to(root, shape)), _dtype(x))
    return lax.mul(normalized, jnp.broadcast_to(scale, shape))


@_rule("InstanceNormalization")
def _instance_norm(call: _Call) -> Any:
    # scale * (x - mean) / sqrt(variance + epsilon) + B over the spatial axes of each N, C.
    x, scale, bias = call.value(0), call.value(1), call.value(2)
    shape = _shape(x)
    axes = list(range(2, len(shape)))
    d = _dtype(x)
    count = _const(math.prod(shape[2:]), d)
    mean = jnp.broadcast_to(_keep(lax.div(_reduce(x, axes, "sum"), count), shape, axes), shape)
    deviation = lax.sub(x, mean)
    var = _keep(lax.div(_reduce(lax.mul(deviation, deviation), axes, "sum"), count), shape, axes)
    epsilon = _const(np.float32(call.attr("epsilon", np.float32(1e-5))), d)
    root = jnp.broadcast_to(lax.sqrt(lax.add(var, jnp.broadcast_to(epsilon, _shape(var)))),
                            shape)
    channel = (1, shape[1]) + (1,) * (len(shape) - 2)
    return lax.add(lax.mul(jnp.broadcast_to(jnp.reshape(scale, channel), shape),
                           lax.div(deviation, root)),
                   jnp.broadcast_to(jnp.reshape(bias, channel), shape))


@_rule("GroupNormalization")
def _group_norm(call: _Call) -> Any:
    # Opset 21: scale and bias per channel; opset 18: per group.
    x, scale, bias = call.value(0), call.value(1), call.value(2)
    shape = _shape(x)
    groups = int(call.attr("num_groups"))
    if shape[1] % groups:
        raise call.fail(f"{shape[1]} channels are not divisible by {groups} groups")
    stash = _stash(call, x) if call.opset >= 21 else _dtype(x)
    grouped = (shape[0], groups, -1)
    z = jnp.reshape(lax.convert_element_type(x, stash), grouped)
    zs = _shape(z)
    count = _const(zs[2], stash)
    mean = jnp.broadcast_to(_keep(lax.div(_reduce(z, [2], "sum"), count), zs, [2]), zs)
    deviation = lax.sub(z, mean)
    var = _keep(lax.div(_reduce(lax.mul(deviation, deviation), [2], "sum"), count), zs, [2])
    epsilon = _const(np.float32(call.attr("epsilon", np.float32(1e-5))), stash)
    root = jnp.broadcast_to(lax.sqrt(lax.add(var, jnp.broadcast_to(epsilon, _shape(var)))), zs)
    normalized = jnp.reshape(lax.convert_element_type(lax.div(deviation, root), _dtype(x)),
                             shape)
    if call.opset < 21:
        per = shape[1] // groups
        scale, bias = jnp.repeat(scale, per), jnp.repeat(bias, per)
    channel = (1, shape[1]) + (1,) * (len(shape) - 2)
    return lax.add(lax.mul(normalized, jnp.broadcast_to(jnp.reshape(scale, channel), shape)),
                   jnp.broadcast_to(jnp.reshape(bias, channel), shape))


# Shapes and data movement. These are exact, so known operands fold at import.

@_rule("Shape", moves=True)
def _shape_of(call: _Call) -> Any:
    shape = _shape(call.value(0))
    start, end = call.attr("start", 0), call.attr("end")
    return np.asarray(shape[start:end] if end is not None else shape[start:], np.int64)


@_rule("Size", moves=True)
def _size(call: _Call) -> Any:
    return np.asarray(math.prod(_shape(call.value(0))), np.int64)


@_rule("Reshape", numbers=(1,), moves=True)
def _reshape(call: _Call) -> Any:
    x = call.value(0)
    if call.opset < 5:
        target = call.ints("shape")
    else:
        target = [int(v) for v in call.number(1).reshape(-1)]
    allowzero = call.opset >= 14 and call.attr("allowzero", 0)
    shape = _shape(x)
    target = [shape[i] if v == 0 and not allowzero else v for i, v in enumerate(target)]
    if target.count(-1) > 1:
        raise call.fail(f"more than one -1 in {target}")
    if -1 in target:
        known = math.prod(v for v in target if v != -1)
        target[target.index(-1)] = math.prod(shape) // known if known else 0
    if math.prod(target) != math.prod(shape):
        raise call.fail(f"{shape} has {math.prod(shape)} entries, {target} has "
                        f"{math.prod(target)}")
    return jnp.reshape(x, target)


@_rule("Flatten", moves=True)
def _flatten(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", 1), len(shape), allow_rank=True)
    return jnp.reshape(x, (math.prod(shape[:axis]), math.prod(shape[axis:])))


@_rule("Transpose", moves=True)
def _transpose(call: _Call) -> Any:
    x = call.value(0)
    perm = call.ints("perm")
    rank = len(_shape(x))
    perm = list(reversed(range(rank))) if perm is None else perm
    if sorted(perm) != list(range(rank)):
        raise call.fail(f"{perm} is not a permutation of {rank} axes")
    return jnp.transpose(x, perm)


def _axes_operand(call: _Call, index: int) -> list[int] | None:
    if call.opset >= 13:
        axes = call.number(index)
        return None if axes is None else [int(a) for a in axes.reshape(-1)]
    return call.ints("axes")


@_rule("Squeeze", numbers=(1,), moves=True)
def _squeeze(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axes = _axes_operand(call, 1)
    axes = [a for a, n in enumerate(shape) if n == 1] if axes is None else \
        [_axis(call, a, len(shape)) for a in axes]
    if any(shape[a] != 1 for a in axes):
        raise call.fail(f"axes {axes} of {shape} do not all have extent 1")
    return jnp.reshape(x, [n for a, n in enumerate(shape) if a not in axes])


@_rule("Unsqueeze", numbers=(1,), moves=True)
def _unsqueeze(call: _Call) -> Any:
    x = call.value(0)
    shape = list(_shape(x))
    axes = _axes_operand(call, 1)
    rank = len(shape) + len(axes)
    axes = sorted(_axis(call, a, rank) for a in axes)
    for a in axes:
        shape.insert(a, 1)
    return jnp.reshape(x, shape)


@_rule("Concat", moves=True)
def _concat(call: _Call) -> Any:
    xs = [call.value(i) for i in range(len(call.values)) if call.has(i)]
    rank = len(_shape(xs[0]))
    axis = _axis(call, call.attr("axis", 1 if call.opset < 4 else 0), rank)
    if any(_dtype(x) != _dtype(xs[0]) for x in xs):
        raise call.fail("operands of different element types")
    return jnp.concatenate(xs, axis=axis)


@_rule("Split", numbers=(1,), moves=True)
def _split(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", 0), len(shape))
    n = call.outputs()
    if call.opset >= 13:
        sizes = call.number(1)
        sizes = None if sizes is None else [int(v) for v in sizes.reshape(-1)]
    else:
        sizes = call.ints("split")
    count = call.attr("num_outputs")
    if sizes is not None and count is not None:
        raise call.fail("both split and num_outputs are given")
    if sizes is None and call.opset >= 18:
        # From opset 18 num_outputs is required: parts of ceil(extent / n), the last smaller,
        # possibly empty (4 into 3: [2, 2, 0]), as onnxruntime and onnx.reference split. Where the
        # first n - 1 parts already exceed the extent (7 into 5: four parts of 2) the last part
        # would be negative: onnxruntime refuses ("Split sizes would produce a negative final
        # split"), and so does the import; onnx.reference empties the parts past the extent
        # ([2, 2, 2, 1, 0]).
        if count is None:
            raise call.fail("neither split nor num_outputs is given")
        if count != n:
            raise call.fail(f"num_outputs={count} for {n} outputs")
        chunk = -(-shape[axis] // n)
        last = shape[axis] - chunk * (n - 1)
        if last < 0:
            raise call.fail(f"num_outputs={n} on extent {shape[axis]}: {n - 1} parts of {chunk} "
                            f"leave {last} entries for the last")
        sizes = [chunk] * (n - 1) + [last]
    elif sizes is None:
        # Below opset 18 the parts are equal, so the outputs must divide the extent.
        if shape[axis] % n:
            raise call.fail(f"extent {shape[axis]} is not split evenly into {n} outputs")
        sizes = [shape[axis] // n] * n
    if len(sizes) != n or sum(sizes) != shape[axis] or min(sizes) < 0:
        raise call.fail(f"sizes {sizes} do not split extent {shape[axis]} into {n} parts")
    starts = np.cumsum([0] + sizes[:-1])
    return [lax.slice_in_dim(x, int(s), int(s) + k, axis=axis) for s, k in zip(starts, sizes)]


@_rule("Slice", numbers=(1, 2, 3, 4), moves=True)
def _slice(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    if call.opset < 10:
        starts, ends, axes, steps = call.ints("starts"), call.ints("ends"), call.ints("axes"), None
    else:
        starts, ends = (list(call.number(i).reshape(-1)) for i in (1, 2))
        axes = call.number(3)
        steps = call.number(4)
        axes = None if axes is None else list(axes.reshape(-1))
        steps = None if steps is None else list(steps.reshape(-1))
    axes = list(range(len(starts))) if axes is None else axes
    steps = [1] * len(starts) if steps is None else steps
    if not len(starts) == len(ends) == len(axes) == len(steps):
        raise call.fail("starts, ends, axes and steps have different lengths")
    index = [slice(None)] * len(shape)
    seen = set()
    for start, end, axis, step in zip(starts, ends, axes, steps):
        axis = _axis(call, axis, len(shape))
        if axis in seen:
            raise call.fail(f"axis {axis} is sliced twice")
        seen.add(axis)
        n, start, end, step = shape[axis], int(start), int(end), int(step)
        if step == 0:
            raise call.fail("a step of 0")
        # The schema (Slice-13): n is added to a negative start or end; then a positive step
        # clamps both to [0, n], and a negative one the start to [0, n - 1] and the end to
        # [-1, n - 1], -1 meaning before the first entry.
        start, end = start + n if start < 0 else start, end + n if end < 0 else end
        if step > 0:
            start, end = min(max(start, 0), n), min(max(end, 0), n)
        else:
            start, end = min(max(start, 0), n - 1), min(max(end, -1), n - 1)
        # A step of magnitude n or more reads the start alone, as the step of magnitude n does:
        # indexing takes that one, so no step (INT64_MIN, whose negation int64 lacks) overflows.
        step = max(-max(n, 1), min(step, max(n, 1)))
        if step < 0 and (n == 0 or start <= end):
            index[axis] = slice(0, 0)
        else:
            index[axis] = slice(start, None if end == -1 else end, step)
    return x[tuple(index)]


# Indexing. Every Gather and Scatter operator is the IR's `gather` or `scatter` at int64 index
# tuples (`Op.gather`, `Op.scatter`): ONNX counts a negative index from the end, and an index
# outside [-n, n) is an error of the schema (onnxruntime raises). Indices known at import are
# checked then; the others are checked when the program runs, by the IR's conversion of the words
# to bounded indices (`Op.decodeIndex`, whose value check fails outside the bound), so no index is
# clamped.

def _indices(call: _Call, indices: Any, n: int) -> Any:
    """``indices`` (any integer type) as int64 with ``n`` added to each negative one; refused at
    import where one known there lies outside ``[-n, n)``."""
    if _dtype(indices).kind not in "iu":
        raise call.fail(f"indices of element type {_dtype(indices)}")
    if not _traced(indices):
        held = np.asarray(indices).astype(np.int64)
        if held.size and (held.min() < -n or held.max() >= n):
            bad = held[(held < -n) | (held >= n)].reshape(-1)[0]
            raise call.fail(f"index {int(bad)} is outside [-{n}, {n})")
        return np.where(held < 0, held + n, held)
    held = lax.convert_element_type(indices, np.int64)
    return lax.select(lax.lt(held, _const(0, np.int64)), lax.add(held, _const(n, np.int64)), held)


def _element_field(dtype: Any) -> Any:
    """The `Op.Element` record field of values of ``dtype``."""
    d = np.dtype(dtype)
    if _floating(d):
        return "scalar"
    if d == np.bool_:
        return "bool"
    return {"integer": {"signed": d.kind == "i", "width": 8 * d.itemsize}}


def _tuples(parts: Sequence[Any]) -> Any:
    """Index tuples from their components, all of one shape ``t``: the tensor of shape ``t``
    itself for one component, else of shape ``t + [len(parts)]`` (`Port.irShape`)."""
    if len(parts) == 1:
        return parts[0]
    if all(not _traced(p) for p in parts):
        return np.stack([np.asarray(p) for p in parts], axis=-1)
    return jnp.stack(parts, axis=-1)


def _read(x: Any, parts: Sequence[Any], dims: Sequence[int], positions: Sequence[int],
          pairs: Sequence[tuple[int, int]] = ()) -> Any:
    """`Op.gather`: ``x`` read along ``dims`` at the components ``parts`` (each of shape
    ``positions``), along each batch pair ``(a, b)`` at the position's coordinate ``b``, and
    whole along its other axes, which follow the position axes in order."""
    shape = _shape(x)
    batch = {a: b for a, b in pairs}
    rest = [a for a in range(len(shape)) if a not in dims and a not in batch]
    lead = len(positions)
    full = list(positions) + [shape[a] for a in rest]

    def meaning(z: Any, at: Any) -> Any:
        components = [at] if len(dims) == 1 else [at[..., j] for j in range(len(dims))]
        index = []
        for a in range(len(shape)):
            view = [1] * len(full)
            if a in dims:
                index.append(jnp.reshape(components[dims.index(a)], list(positions) +
                                         [1] * len(rest)))
                continue
            if a in batch:
                view[batch[a]] = positions[batch[a]]
            else:
                view[lead + rest.index(a)] = shape[a]
            index.append(jnp.reshape(jnp.arange(shape[a]), view))
        return jnp.asarray(z)[tuple(index)]
    fields = [{"shape": list(shape)}, {"shape": list(positions)}, {"nats": list(dims)},
              {"pairs": [list(p) for p in pairs]}, {"element": _element_field(_dtype(x))}]
    return _jaxpr.ir_operator("gather", fields, meaning, x, _tuples(parts))


@_rule("Gather", moves=True)
def _gather(call: _Call) -> Any:
    # data[..., indices, ...] along axis: the IR's gather along that axis puts the index axes
    # first, so the axes before `axis` move back in front.
    x, indices = call.value(0), call.value(1)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", 0), len(shape))
    positions = _shape(indices)
    y = _read(x, [_indices(call, indices, shape[axis])], [axis], positions)
    lead = len(positions)
    order = list(range(lead, lead + axis)) + list(range(lead)) + \
        list(range(lead + axis, len(_shape(y))))
    return y if order == list(range(len(order))) else jnp.transpose(y, order)


def _grid(call: _Call, indices: Any, shape: Sequence[int], axis: int) -> list[Any]:
    """The index tuples of GatherElements and ScatterElements: each position's own coordinates,
    with the index (counted from the end where negative) along ``axis``."""
    positions = _shape(indices)
    parts = [np.broadcast_to(np.arange(n).reshape([n if j == a else 1 for j in
                                                   range(len(positions))]), positions)
             for a, n in enumerate(positions)]
    parts[axis] = _indices(call, indices, shape[axis])
    return parts


@_rule("GatherElements", moves=True)
def _gather_elements(call: _Call) -> Any:
    x, indices = call.value(0), call.value(1)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", 0), len(shape))
    if len(_shape(indices)) != len(shape):
        raise call.fail(f"indices of rank {len(_shape(indices))} for data of rank {len(shape)}")
    if any(m > n for a, (m, n) in enumerate(zip(_shape(indices), shape)) if a != axis):
        raise call.fail(f"indices {_shape(indices)} exceed data {shape} off axis {axis}")
    return _read(x, _grid(call, indices, shape, axis), list(range(len(shape))), _shape(indices))


def _nd(call: _Call, x: Any, indices: Any, batch: int) -> tuple[list[Any], list[int]]:
    """The components and axes of the index tuples of GatherND and ScatterND: the last axis of
    ``indices`` indexes the axes of ``x`` after the ``batch`` leading ones."""
    shape, positions = _shape(x), _shape(indices)
    depth = positions[-1] if positions else 0
    if not positions or depth < 1 or batch + depth > len(shape):
        raise call.fail(f"indices {positions} do not index data {shape} after {batch} batch axes")
    if positions[:batch] != shape[:batch]:
        raise call.fail(f"batch axes {positions[:batch]} are not the data's {shape[:batch]}")
    dims = list(range(batch, batch + depth))
    parts = [_indices(call, indices[..., k], shape[a]) for k, a in enumerate(dims)]
    return parts, dims


@_rule("GatherND", moves=True)
def _gather_nd(call: _Call) -> Any:
    x, indices = call.value(0), call.value(1)
    batch = int(call.attr("batch_dims", 0))
    parts, dims = _nd(call, x, indices, batch)
    return _read(x, parts, dims, _shape(indices)[:-1], [(a, a) for a in range(batch)])


def _write(call: _Call, x: Any, parts: Sequence[Any], dims: Sequence[int],
           positions: Sequence[int], updates: Any) -> Any:
    """`Op.scatter`: ``x`` with the update of each position written along ``dims`` at its index
    tuple, the updates applied in row-major order of the positions, replaced or combined by the
    node's ``reduction``."""
    reduction = call.attr("reduction", "none")
    rules = {"none": ("replace", "set"), "add": ("sum", "add"), "mul": ("prod", "multiply"),
             "max": ("max", "max"), "min": ("min", "min")}
    if reduction not in rules:
        raise call.fail(f"reduction={reduction!r} is not a reduction of the schema")
    shape = _shape(x)
    expected = list(positions) + [n for a, n in enumerate(shape) if a not in dims]
    if list(_shape(updates)) != expected:
        raise call.fail(f"updates of shape {list(_shape(updates))}, not {expected}")
    if _dtype(updates) != _dtype(x):
        raise call.fail("updates of another element type")
    code, method = rules[reduction]

    def meaning(z: Any, at: Any, u: Any) -> Any:
        components = [at] if len(dims) == 1 else [at[..., j] for j in range(len(dims))]
        index = tuple(components[dims.index(a)] if a in dims else slice(None)
                      for a in range(len(shape)))
        return getattr(jnp.asarray(z).at[index], method)(u)
    fields = [{"shape": list(shape)}, {"shape": list(positions)},
              {"code": ["scatter", code]}, {"nats": list(dims)},
              {"element": _element_field(_dtype(x))}]
    return _jaxpr.ir_operator("scatter", fields, meaning, x, _tuples(parts), updates)


@_rule("ScatterND")
def _scatter_nd(call: _Call) -> Any:
    x, indices, updates = call.value(0), call.value(1), call.value(2)
    parts, dims = _nd(call, x, indices, 0)
    return _write(call, x, parts, dims, _shape(indices)[:-1], updates)


@_rule("ScatterElements", "Scatter")
def _scatter_elements(call: _Call) -> Any:
    x, indices, updates = call.value(0), call.value(1), call.value(2)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", 0), len(shape))
    if len(_shape(indices)) != len(shape) or _shape(updates) != _shape(indices):
        raise call.fail(f"indices {_shape(indices)} and updates {_shape(updates)} for data "
                        f"{shape}")
    return _write(call, x, _grid(call, indices, shape, axis), list(range(len(shape))),
                  _shape(indices), updates)


@_rule("Expand", numbers=(1,), moves=True)
def _expand(call: _Call) -> Any:
    x = call.value(0)
    target = [int(v) for v in call.number(1).reshape(-1)]
    try:
        shape = np.broadcast_shapes(_shape(x), tuple(target))
    except ValueError as error:
        raise call.fail(f"{_shape(x)} does not broadcast with {target}") from error
    return jnp.broadcast_to(x, shape)


@_rule("Tile", numbers=(1,), moves=True)
def _tile(call: _Call) -> Any:
    return jnp.tile(call.value(0), [int(v) for v in call.number(1).reshape(-1)])


@_rule("Pad", numbers=(1, 3), moves=True)
def _pad(call: _Call) -> Any:
    x = call.value(0)
    rank = len(_shape(x))
    mode = call.attr("mode", "constant")
    if call.opset < 11:
        pads, value = call.ints("pads"), _const(call.attr("value", 0.0), _dtype(x))
        axes = list(range(rank))
    else:
        pads = [int(v) for v in call.number(1).reshape(-1)]
        value = call.values[2] if call.has(2) else _const(0, _dtype(x))
        axes = call.number(3)
        axes = list(range(rank)) if axes is None else \
            [_axis(call, a, rank) for a in axes.reshape(-1)]
    if len(pads) != 2 * len(axes):
        raise call.fail(f"{len(pads)} pad entries for {len(axes)} axes")
    widths = [(0, 0)] * rank
    for j, a in enumerate(axes):
        widths[a] = (pads[j], pads[len(axes) + j])
    if mode == "constant":
        return lax.pad(x, jnp.reshape(value, ()).astype(_dtype(x)),
                       [(lo, hi, 0) for lo, hi in widths])
    if any(lo < 0 or hi < 0 for lo, hi in widths):
        raise call.fail(f"negative padding in mode {mode!r}")
    if mode not in ("reflect", "edge", "wrap"):
        raise call.fail(f"mode={mode!r} is not a mode of the schema")
    shape = _shape(x)
    if mode == "reflect" and any(max(lo, hi) >= n for (lo, hi), n in zip(widths, shape)
                                 if lo or hi):
        raise call.fail(f"reflect pads {widths} are not below the extents {list(shape)}")
    if mode in ("edge", "wrap") and any((lo or hi) and n == 0 for (lo, hi), n in zip(widths, shape)):
        raise call.fail(f"mode {mode!r} pads an empty axis")
    return jnp.pad(x, widths, mode={"reflect": "reflect", "edge": "edge", "wrap": "wrap"}[mode])


@_rule("ConstantOfShape", numbers=(0,), moves=True)
def _constant_of_shape(call: _Call) -> Any:
    shape = [int(v) for v in call.number(0).reshape(-1)]
    value = call.attr("value")
    fill = np.zeros(1, np.float32) if value is None else numpy_helper.to_array(value)
    return np.full(shape, fill.reshape(-1)[0], dtype=fill.dtype)


@_rule("Constant", moves=True)
def _constant(call: _Call) -> Any:
    for name in ("value", "value_float", "value_floats", "value_int", "value_ints"):
        value = call.attr(name)
        if value is None:
            continue
        if name == "value":
            return numpy_helper.to_array(value)
        return np.asarray(value, np.float32 if "float" in name else np.int64)
    raise call.fail("only value, value_float(s) and value_int(s) constants are imported")


@_rule("Range", numbers=(0, 1, 2), moves=True)
def _range(call: _Call) -> Any:
    start, limit, delta = (call.number(i) for i in range(3))
    d = _dtype(start)
    if np.dtype(d).kind in "iu":
        # The count in exact integers: a binary64 difference would round endpoints past 2^53.
        a, b, step = (int(np.asarray(v).reshape(())) for v in (start, limit, delta))
        count = max(-((a - b) // step), 0)
    else:
        count = max(int(math.ceil((float(limit) - float(start)) / float(delta))), 0)
    # The schema's start + i * delta in the element type; from opset 27 a binary16 or bfloat16
    # range computes in binary32 with stash_type 1, its default, and rounds once at the end.
    narrow = d in (np.float16, _ELEMENTS[onnx.TensorProto.BFLOAT16])
    w = np.dtype(np.float32) if call.opset >= 27 and narrow and call.attr("stash_type", 1) else d
    return (start.astype(w) + np.arange(count).astype(w) * delta.astype(w)).astype(d)


@_rule("Trilu", numbers=(1,), moves=True)
def _trilu(call: _Call) -> Any:
    x = call.value(0)
    k = int(np.asarray(call.number(1, np.asarray(0))).reshape(()))
    return jnp.triu(x, k) if call.attr("upper", 1) else jnp.tril(x, k)


@_rule("CumSum", numbers=(1,))
def _cumsum(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axis = _axis(call, int(np.asarray(call.number(1)).reshape(())), len(shape))
    reverse = bool(call.attr("reverse", 0))
    y = lax.cumsum(x, axis, reverse=reverse)
    if call.attr("exclusive", 0):
        zeros = jnp.zeros_like(lax.slice_in_dim(x, 0, 1, axis=axis))
        y = jnp.concatenate([lax.slice_in_dim(y, 1, shape[axis], axis=axis), zeros]
                            if reverse else
                            [zeros, lax.slice_in_dim(y, 0, shape[axis] - 1, axis=axis)],
                            axis=axis)
    return y


@_rule("TopK", numbers=(1,))
def _top_k(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    axis = _axis(call, call.attr("axis", -1), len(shape))
    k = int(np.asarray(call.number(1) if call.opset >= 10 else call.attr("k")).reshape(-1)[0])
    if not call.attr("largest", 1):
        raise call.fail("largest=0 is not imported")
    if not 0 <= k <= shape[axis]:
        raise call.fail(f"k={k} is outside [0, {shape[axis]}]")
    moved = jnp.moveaxis(x, axis, -1)
    values, indices = lax.top_k(moved, k)
    return [jnp.moveaxis(values, -1, axis),
            jnp.moveaxis(lax.convert_element_type(indices, np.int64), -1, axis)]


@_rule("OneHot", numbers=(1,))
def _one_hot(call: _Call) -> Any:
    indices, values = call.value(0), call.value(2)
    depth = int(np.asarray(call.number(1)).reshape(-1)[0])
    rank = len(_shape(indices)) + 1
    axis = _axis(call, call.attr("axis", -1), rank)
    # An index outside [-depth, depth) gives a row of off values (the schema), so none is
    # refused: n is added to a negative one, and one still outside matches no position.
    indices = lax.convert_element_type(indices, np.int64)
    indices = lax.select(lax.lt(indices, _const(0, np.int64)),
                         lax.add(indices, _const(depth, np.int64)), indices)
    shape = list(_shape(indices))
    shape.insert(axis, depth)
    positions = lax.broadcasted_iota(np.int64, shape, axis)
    hot = lax.eq(positions, jnp.broadcast_to(jnp.expand_dims(indices, axis), shape))
    off, on = values[0], values[1]
    return lax.select(hot, jnp.broadcast_to(on, shape), jnp.broadcast_to(off, shape))


@_rule("Einsum")
def _einsum(call: _Call) -> Any:
    xs = [call.value(i) for i in range(len(call.values)) if call.has(i)]
    return jnp.einsum(call.attr("equation"), *xs)


@_rule("DepthToSpace", moves=True)
def _depth_to_space(call: _Call) -> Any:
    x = call.value(0)
    n, c, h, w = _shape(x)
    b = int(call.attr("blocksize"))
    if call.attr("mode", "DCR") == "DCR":
        y = jnp.transpose(jnp.reshape(x, (n, b, b, c // (b * b), h, w)), (0, 3, 4, 1, 5, 2))
    else:
        y = jnp.transpose(jnp.reshape(x, (n, c // (b * b), b, b, h, w)), (0, 1, 4, 2, 5, 3))
    return jnp.reshape(y, (n, c // (b * b), h * b, w * b))


@_rule("SpaceToDepth", moves=True)
def _space_to_depth(call: _Call) -> Any:
    x = call.value(0)
    n, c, h, w = _shape(x)
    b = int(call.attr("blocksize"))
    y = jnp.transpose(jnp.reshape(x, (n, c, h // b, b, w // b, b)), (0, 3, 5, 1, 2, 4))
    return jnp.reshape(y, (n, c * b * b, h // b, w // b))


# Resize and Upsample, separable along each resized axis as onnx.reference computes them: each
# output position of an axis reads a few input positions (taps) with weights, both computed at
# import from the schema's coordinate transformation in binary64 (``_onnx_resize``, which also
# computes the output extents). Nearest reads the one tap of weight 1 (an exact gather); linear
# and cubic, with or without antialiasing, add the products of the gathered taps and their
# weights, rounded at the element type. Taps beyond the input read its edge; tf_crop_and_resize
# writes extrapolation_value where the source lies outside.

def _along(x: Any, axis: int, positions: np.ndarray) -> Any:
    """``x`` read at the constant ``positions`` along ``axis`` (`Op.gather`), the axis kept in
    place."""
    y = _read(x, [positions.astype(np.int64)], [axis], [len(positions)])
    return jnp.moveaxis(y, 0, axis) if axis else y


def _resized(call: _Call, x: Any, mode: str, transform: str, out: Sequence[int],
             scales: Sequence[float], roi: Sequence[tuple[float, float]] | None) -> Any:
    if mode not in ("nearest", "linear", "cubic"):
        raise call.fail(f"mode={mode!r} is not a mode of the schema")
    if mode == "nearest" and call.attr("antialias", 0):
        raise call.fail("antialias is not defined for nearest")
    d = _dtype(x)
    if not _floating(d) and mode != "nearest":
        raise call.fail(f"{mode} interpolation of {d} values is not imported")
    for axis, (n, m, scale) in enumerate(zip(_shape(x), out, scales)):
        window = None if roi is None else roi[axis]
        if m == n and math.isclose(scale, 1.0) and (window is None or (
                math.isclose(window[0], 0.0) and math.isclose(window[1], 1.0))):
            continue
        if m == 0:
            # No output entry reads a tap: the axis is empty, as onnxruntime returns it.
            x = lax.slice_in_dim(x, 0, 0, axis=axis)
            continue
        if n == 0:
            raise call.fail(f"axis {axis} resizes {n} entries to {m}")
        positions, weights, outside = _geometry.taps(call, mode, transform, n, m, scale, window)
        if mode == "nearest":
            x = _along(x, axis, positions[np.arange(m), np.argmax(weights, axis=1)])
        else:
            view = [1] * len(_shape(x))
            view[axis] = m
            total = None
            for t in range(weights.shape[1]):
                if not weights[:, t].any():
                    continue
                gathered = _along(x, axis, positions[:, t])
                w = jnp.broadcast_to(weights[:, t].astype(d).reshape(view), _shape(gathered))
                term = lax.mul(gathered, w)
                total = term if total is None else lax.add(total, term)
            x = total
        if outside is not None and outside.any():
            view = [1] * len(_shape(x))
            view[axis] = m
            fill = jnp.broadcast_to(_const(call.attr("extrapolation_value", 0.0), d), _shape(x))
            x = lax.select(jnp.broadcast_to(outside.reshape(view), _shape(x)), fill, x)
    return x


@_rule("Resize", numbers=(1, 2, 3))
def _resize(call: _Call) -> Any:
    x = call.value(0)
    shape = _shape(x)
    rank = len(shape)
    if call.opset < 11:
        scales, sizes, roi = call.number(1), None, None
        transform, nearest = "asymmetric", "simple"
    else:
        roi = call.number(1) if call.has(1) else None
        scales = call.number(2) if call.has(2) else None
        sizes = call.number(3) if call.has(3) else None
        transform = call.attr("coordinate_transformation_mode", "half_pixel")
        nearest = call.attr("nearest_mode", "round_prefer_floor")
    if call.opset < 11:
        call.attributes["nearest_mode"] = nearest
    scales = None if scales is None or not np.size(scales) else \
        [float(v) for v in np.asarray(scales).reshape(-1)]
    sizes = None if sizes is None or not np.size(sizes) else \
        [int(v) for v in np.asarray(sizes).reshape(-1)]
    if (scales is None) == (sizes is None):
        raise call.fail("exactly one of scales and sizes is given")
    axes = call.ints("axes")
    axes = list(range(rank)) if axes is None else [_axis(call, a, rank) for a in axes]
    if len(set(axes)) != len(axes):
        raise call.fail(f"duplicate axes {axes}")
    given = scales if scales is not None else sizes
    if len(given) != len(axes):
        raise call.fail(f"{len(given)} scales or sizes for {len(axes)} axes")
    roi_pairs = None
    if roi is not None and np.size(roi):
        values = [float(v) for v in np.asarray(roi).reshape(-1)]
        if len(values) != 2 * len(axes):
            raise call.fail(f"roi of {len(values)} entries for {len(axes)} axes")
        roi_pairs = [(0.0, 1.0)] * rank
        for j, a in enumerate(axes):
            roi_pairs[a] = (values[j], values[len(axes) + j])
    if transform == "tf_crop_and_resize" and roi_pairs is None:
        raise call.fail("tf_crop_and_resize needs roi")
    factors, out = [1.0] * rank, list(shape)
    if scales is not None:
        if any(v <= 0 for v in scales):
            raise call.fail(f"scales {scales} are not positive")
        for a, v in zip(axes, scales):
            out[a], factors[a] = _geometry.extent(call, a, shape[a],
                                                  _geometry.scaled_extents(call, shape[a], v))
    else:
        if any(v < 0 for v in sizes):
            raise call.fail(f"sizes {sizes} are negative")
        policy = call.attr("keep_aspect_ratio_policy", "stretch")
        for a, v in zip(axes, sizes):
            factors[a], out[a] = (v / shape[a] if shape[a] else 1.0), v
        if policy != "stretch":
            if policy not in ("not_larger", "not_smaller"):
                raise call.fail(f"keep_aspect_ratio_policy={policy!r} is not a policy of the "
                                "schema")
            # The ratios size / extent, their least or greatest, and each extent that ratio
            # times the extent rounded half up: onnxruntime's in binary32 (std::round), first,
            # and onnx.reference's in binary64; the coordinates divide by the rule's ratio.
            pick = min if policy == "not_larger" else max
            runtime = pick(np.float32(np.float32(v) / np.float32(shape[a])) if shape[a] else
                           np.float32(1) for a, v in zip(axes, sizes))
            reference = pick(v / shape[a] if shape[a] else 1.0 for a, v in zip(axes, sizes))
            for a in axes:
                ours = int(math.floor(float(np.float32(runtime * np.float32(shape[a]))) + 0.5))
                theirs = int(reference * shape[a] + 0.5)
                out[a], factors[a] = _geometry.extent(call, a, shape[a], [
                    ("onnxruntime", range(ours, ours + 1), float(runtime)),
                    ("onnx.reference", range(theirs, theirs + 1), reference)])
    return _resized(call, x, call.attr("mode", "nearest"), transform, out, factors, roi_pairs)


@_rule("Upsample", numbers=(1,))
def _upsample(call: _Call) -> Any:
    # Opsets 7 to 9 (deprecated from 10): Resize-10's asymmetric coordinates with the scales of
    # every axis, an attribute at opset 7 and an input from opset 9.
    x = call.value(0)
    scales = call.attr("scales") if call.opset < 9 else call.number(1)
    if scales is None:
        raise call.fail("scales are missing")
    factors = [float(v) for v in np.asarray(scales).reshape(-1)]
    if len(factors) != len(_shape(x)) or any(v < 1 for v in factors):
        raise call.fail(f"scales {factors} are not one factor of at least 1 per axis")
    call.attributes["nearest_mode"] = "simple"
    mode = {"bilinear": "linear", "trilinear": "linear"}.get(call.attr("mode", "nearest"),
                                                             call.attr("mode", "nearest"))
    out, factors = map(list, zip(*[
        _geometry.extent(call, a, n, _geometry.scaled_extents(call, n, v))
        for a, (n, v) in enumerate(zip(_shape(x), factors))]))
    return _resized(call, x, mode, "asymmetric", out, factors, None)


class _Graph:
    """The translation of an ONNX model: its graph inputs with their static shapes, its
    parameters and its constants, and ``run``, which computes its outputs from the values of the
    graph inputs and the parameters."""

    def __init__(self, model: onnx.ModelProto, shapes: Mapping[str, Sequence[int]] | None,
                 dims: Mapping[str, int] | None, bind_defaults: bool):
        self.model = model
        self.opsets = {entry.domain: int(entry.version) for entry in model.opset_import}
        if not any(d in self.opsets for d in _DOMAINS):
            raise Unsupported("ONNX import: the model does not import the default operator set")
        # Model-local functions by domain, name and overload (IR 10), as nodes call them.
        self.functions = {(f.domain, f.name, getattr(f, "overload", "")): f
                          for f in model.functions}
        graph = model.graph
        initializers = {init.name: init for init in graph.initializer}
        defaults = [x.name for x in graph.input if x.name in initializers]
        if defaults and not bind_defaults:
            raise Unsupported(f"ONNX import: inputs {', '.join(defaults)} have initializer "
                              "defaults, which the document cannot hold: bind_defaults "
                              "(--bind-defaults) binds them to their defaults")
        self.defaults = set(defaults)
        shapes, dims = dict(shapes or {}), dict(dims or {})
        self.inputs: list[tuple[str, jax.ShapeDtypeStruct]] = []
        for value in graph.input:
            if value.name in initializers:
                continue
            if not value.type.HasField("tensor_type"):
                raise Unsupported(f"ONNX import: input {value.name} is not a tensor")
            dtype = _element(value.type.tensor_type.elem_type, f"input {value.name}")
            declared = [d.dim_value if d.HasField("dim_value") else dims.get(d.dim_param)
                        for d in value.type.tensor_type.shape.dim]
            shape = shapes.pop(value.name, None)
            if shape is None:
                if any(d is None for d in declared):
                    raise Unsupported(f"ONNX import: input {value.name} has the symbolic shape "
                                      f"{_dims(value)}; give its shape (shapes, --shape) or the "
                                      "sizes of its dimensions (dims, --dim)")
                shape = declared
            elif len(shape) != len(declared) or any(
                    d is not None and int(d) != int(s) for d, s in zip(declared, shape)):
                raise Unsupported(f"ONNX import: shape {list(shape)} for input {value.name} of "
                                  f"shape {_dims(value)}")
            self.inputs.append((value.name, jax.ShapeDtypeStruct(tuple(int(s) for s in shape),
                                                                 dtype)))
        if shapes:
            raise Unsupported(f"ONNX import: shapes for names that are not graph inputs: "
                              f"{', '.join(shapes)}")
        self.constants = {name: numpy_helper.to_array(init) for name, init in
                          initializers.items()}
        for name, array in self.constants.items():
            _element(initializers[name].data_type, f"initializer {name}")
        self.declared = _declarations(graph.value_info, graph.output, graph.node)
        reads = self._reads(graph)
        data = {name for name, kinds in reads.items() if kinds - {"number"}}
        self.parameters = [name for name in initializers
                           if name in data and _floating(self.constants[name].dtype)]
        self.roles = {name: "buffer" if reads[name] == {"buffer"} else "trainable"
                      for name in self.parameters}
        self.sources: list[tuple[str, str, str]] = []

    def _reads(self, graph: onnx.GraphProto) -> dict[str, set[str]]:
        """How the nodes of ``graph`` and its subgraphs read each name: as a ``number``, as
        running statistics (``buffer``) or as ``data``. A graph output is read as data. An
        operand of a model-local function is read as its body reads the matching input of the
        function, through any functions the body calls."""
        reads: dict[str, set[str]] = {}
        formals: dict[tuple[str, str, str], list[set[str]]] = {}

        def function_reads(key: tuple[str, str, str], calling: frozenset) -> list[set[str]]:
            # The kinds each input of the function is read as in its body (ONNX forbids a
            # function that calls itself, directly or not).
            if key in calling:
                raise Unsupported(f"ONNX import: the model-local function {key[1]!r} calls "
                                  "itself")
            if key not in formals:
                function = self.functions[key]
                inner: dict[str, set[str]] = {}
                visit(function.node, (), inner, calling | {key})
                for output in function.output:
                    inner.setdefault(output, set()).add("data")
                formals[key] = [inner.get(name, set()) for name in function.input]
            return formals[key]

        def visit(nodes: Sequence[onnx.NodeProto], outputs: Sequence[Any],
                  into: dict[str, set[str]], calling: frozenset) -> None:
            for node in nodes:
                if _called(node) in self.functions:
                    for name, kinds in zip(node.input, function_reads(_called(node), calling)):
                        if name:
                            into.setdefault(name, set()).update(kinds)
                    continue
                rule = _RULES.get(node.op_type) if node.domain in _DOMAINS else None
                for i, name in enumerate(node.input):
                    kind = ("number" if rule and i in rule.numbers else
                            "buffer" if rule and i in rule.buffers else "data")
                    into.setdefault(name, set()).add(kind)
                for attribute in node.attribute:
                    for sub in [attribute.g] if attribute.HasField("g") else attribute.graphs:
                        visit(sub.node, sub.output, into, calling)
            for output in outputs:
                into.setdefault(output.name, set()).add("data")
        visit(graph.node, graph.output, reads, frozenset())
        return reads

    def arguments(self) -> list[jax.ShapeDtypeStruct]:
        return [kind for _, kind in self.inputs] + [
            jax.ShapeDtypeStruct(self.constants[name].shape, self.constants[name].dtype)
            for name in self.parameters]

    def run(self, *values: Any) -> list[Any]:
        """The graph's outputs from the values of its inputs and parameters, in order."""
        env: dict[str, Any] = {}
        # A parameter is an argument of the program, not a value known at import: its initializer
        # is only its initial value, so nothing is folded from it and no If is decided by it.
        known: dict[str, np.ndarray] = {name: value for name, value in self.constants.items()
                                        if name not in self.roles}
        names = [name for name, _ in self.inputs] + self.parameters
        if len(values) != len(names):
            raise TypeError(f"{len(values)} values for {len(names)} inputs and parameters")
        for name, constant in self.constants.items():
            env[name] = constant
        for name, value in zip(names, values):
            env[name] = value
        self.sources = []
        self._nodes(self.model.graph.node, env, known, self.opsets)
        outputs = []
        for value in self.model.graph.output:
            if value.name not in env:
                raise Unsupported(f"ONNX import: graph output {value.name} is not computed")
            result = env[value.name]
            _check_type(value, result)
            outputs.append(result)
        return outputs

    def _nodes(self, nodes: Sequence[onnx.NodeProto], env: dict[str, Any],
               known: dict[str, np.ndarray], opsets: Mapping[str, int],
               attributes: Mapping[str, Any] | None = None) -> None:
        for node in nodes:
            self._node(node, env, known, opsets, attributes or {})

    def _node(self, node: onnx.NodeProto, env: dict[str, Any], known: dict[str, np.ndarray],
              opsets: Mapping[str, int], outer: Mapping[str, Any]) -> None:
        missing = [name for name in node.input if name and name not in env]
        if missing:
            raise Unsupported(f"ONNX import: {node.op_type} node {node.name!r} reads "
                              f"{', '.join(missing)}, which no earlier node computes")
        attributes = {}
        for attribute in node.attribute:
            if attribute.ref_attr_name:
                if attribute.ref_attr_name in outer:
                    attributes[attribute.name] = outer[attribute.ref_attr_name]
                continue
            attributes[attribute.name] = helper.get_attribute_value(attribute)
        if _called(node) in self.functions:
            return self._function(node, env, known, attributes)
        version = next((opsets[d] for d in ((node.domain,) if node.domain else _DOMAINS)
                        if d in opsets), None)
        if node.domain not in _DOMAINS:
            raise Unsupported(f"ONNX import: operator {node.op_type} of domain {node.domain!r} "
                              f"(opset {version}) at node {node.name!r} has no rule; only the "
                              "default domain's operators are imported")
        if node.op_type == "If":
            return self._if(node, env, known, opsets, attributes, version, outer)
        rule = _RULES.get(node.op_type)
        if rule is None:
            raise Unsupported(f"ONNX import: operator {node.op_type} (opset {version}) at node "
                              f"{node.name!r} has no rule")
        values = [env[name] if name else None for name in node.input]
        held = [known.get(name) if name else None for name in node.input]
        declarations = [self.declared.get(name) for name in node.output]
        call = _Call(node, version, values, held, attributes, declarations)
        index = len(self.sources)
        self.sources.append((node.op_type, node.name, node.output[0] if node.output else ""))
        given = [v for v in values if v is not None]
        # Each operand's value at import: itself where it is no traced value, else its known
        # value (a traced result of floating arithmetic on known operands), else None.
        constants = [None if v is None else h if _traced(v) else v
                     for v, h in zip(values, held)]
        if all(not _traced(v) for v in given) and (
                rule.moves or not any(_floating(_dtype(v)) for v in given)):
            with jax.ensure_compile_time_eval():
                outputs = [np.asarray(y) for y in _list(rule.run(call))]
            folded = outputs
        else:
            with jax.named_scope(f"onnx{index}"):
                outputs = _list(rule.run(call))
            folded = None
            if all(c is not None for v, c in zip(values, constants) if v is not None):
                # Every operand is known: the rule at their values, at import, whatever it
                # computes (a Cast or Concat of a known floating result included).
                at_import = _Call(node, version, constants, held, dict(attributes),
                                  declarations)
                with jax.ensure_compile_time_eval():
                    folded = [np.asarray(y) for y in _list(rule.run(at_import))]
        if len(outputs) < len([o for o in node.output if o]):
            raise call.fail(f"the rule computes {len(outputs)} of {len(node.output)} outputs")
        for i, name in enumerate(node.output):
            if not name:
                continue
            env[name] = outputs[i]
            # A result that is no traced value (a shape, say) is known whatever the operands.
            if not _traced(outputs[i]):
                known[name] = np.asarray(outputs[i])
            elif folded is not None:
                known[name] = folded[i]
            else:
                known.pop(name, None)

    def _function(self, node: onnx.NodeProto, env: dict[str, Any], known: dict[str, np.ndarray],
                  attributes: Mapping[str, Any]) -> None:
        # A model-local function: its nodes in a scope of their own, its inputs bound to the
        # node's operands and its attribute references to the node's attributes (or defaults).
        function = self.functions[_called(node)]
        scope: dict[str, Any] = {}
        held: dict[str, np.ndarray] = {}
        for formal, actual in zip(function.input, node.input):
            if actual:
                scope[formal] = env[actual]
                if actual in known:
                    held[formal] = known[actual]
        bound = {a.name: helper.get_attribute_value(a) for a in function.attribute_proto}
        bound.update(attributes)
        opsets = dict(self.opsets)
        opsets.update({entry.domain: int(entry.version) for entry in function.opset_import})
        outer, self.declared = self.declared, _declarations(function.value_info, (),
                                                            function.node)
        try:
            self._nodes(function.node, scope, held, opsets, bound)
        finally:
            self.declared = outer
        for formal, actual in zip(function.output, node.output):
            if actual:
                env[actual] = scope[formal]
                if formal in held:
                    known[actual] = held[formal]
                else:
                    known.pop(actual, None)

    def _if(self, node: onnx.NodeProto, env: dict[str, Any], known: dict[str, np.ndarray],
            opsets: Mapping[str, int], attributes: Mapping[str, Any], version: int | None,
            outer: Mapping[str, Any]) -> None:
        # An If whose condition is known at import is its branch, run in the enclosing scope,
        # whose attribute bindings (those of a model-local function) the branch's nodes read.
        if node.input[0] not in known:
            raise Unsupported(f"ONNX import: If node {node.name!r} (opset {version}) has a "
                              "condition that depends on a graph input or a parameter; only an "
                              "If decided at import is imported")
        branch = attributes["then_branch" if bool(np.asarray(known[node.input[0]]).reshape(()))
                            else "else_branch"]
        if len(branch.initializer) or len(branch.sparse_initializer):
            raise Unsupported(f"ONNX import: If node {node.name!r} (opset {version}): the "
                              "selected branch has initializers of its own, which the importer "
                              "does not read")
        scope, held = dict(env), dict(known)
        self._nodes(branch.node, scope, held, opsets, outer)
        for value, name in zip(branch.output, node.output):
            env[name] = scope[value.name]
            if value.name in held:
                known[name] = held[value.name]
            else:
                known.pop(name, None)


def _called(node: onnx.NodeProto) -> tuple[str, str, str]:
    """The key of the model-local function a node calls: its domain, operator and overload."""
    return (node.domain, node.op_type, getattr(node, "overload", ""))


def _declarations(*groups: Sequence[Any]) -> dict[str, list[int | None]]:
    """The declared dimensions (``None`` for a symbolic one) of every tensor with a shape among
    the value infos of ``groups``, by name, and of the ``value_info`` entries and outputs of the
    subgraphs of the nodes among them, whose names the model keeps distinct."""
    declared: dict[str, list[int | None]] = {}
    for group in groups:
        for item in group:
            if isinstance(item, onnx.NodeProto):
                for attribute in item.attribute:
                    for sub in [attribute.g] if attribute.HasField("g") else attribute.graphs:
                        declared.update(_declarations(sub.value_info, sub.output, sub.node))
            elif item.type.HasField("tensor_type") and item.type.tensor_type.HasField("shape"):
                declared[item.name] = [d.dim_value if d.HasField("dim_value") else None
                                       for d in item.type.tensor_type.shape.dim]
    return declared


def _dims(value: onnx.ValueInfoProto) -> list[Any]:
    return [d.dim_value if d.HasField("dim_value") else d.dim_param or "?"
            for d in value.type.tensor_type.shape.dim]


def _list(outputs: Any) -> list[Any]:
    return list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]


def _check_type(value: onnx.ValueInfoProto, result: Any) -> None:
    """Refuse a computed graph output whose element type or static dimensions differ from the
    graph's declaration."""
    if not value.type.HasField("tensor_type"):
        raise Unsupported(f"ONNX import: output {value.name} is not a tensor")
    tensor = value.type.tensor_type
    dtype = _element(tensor.elem_type, f"output {value.name}")
    if _dtype(result) != dtype:
        raise Unsupported(f"ONNX import: output {value.name} is declared {dtype}, the import "
                          f"computes {_dtype(result)}")
    if tensor.HasField("shape"):
        declared = [d.dim_value if d.HasField("dim_value") else None for d in tensor.shape.dim]
        shape = _shape(result)
        if len(declared) != len(shape) or any(d is not None and d != s
                                              for d, s in zip(declared, shape)):
            raise Unsupported(f"ONNX import: output {value.name} is declared {_dims(value)}, the "
                              f"import computes {list(shape)}")


def load(model: str | Path | onnx.ModelProto) -> onnx.ModelProto:
    """The model at ``model`` (a path) or ``model`` itself, checked by ``onnx.checker``."""
    proto = model if isinstance(model, onnx.ModelProto) else onnx.load(str(model))
    if isinstance(model, onnx.ModelProto) or proto.ByteSize() < 2 ** 31 - 1:
        onnx.checker.check_model(proto, full_check=False)
    else:
        onnx.checker.check_model(str(model))
    return proto


def function(model: str | Path | onnx.ModelProto, *, shapes: Mapping[str, Sequence[int]] | None
             = None, dims: Mapping[str, int] | None = None,
             bind_defaults: bool = False) -> Callable[..., tuple[Any, ...]]:
    """The graph of ``model`` as a Python function of ``jax`` arrays, the graph inputs then the
    parameters, that returns the tuple of its outputs, run with 64-bit types on.
    ``.arguments`` holds their shapes and element types, ``.graph`` the translation
    (``_Graph``: ``inputs``, ``parameters``, ``roles``, ``constants``)."""
    graph = _Graph(load(model), shapes, dims, bind_defaults)

    def run(*values: Any) -> tuple[Any, ...]:
        with jax.enable_x64(True):
            return tuple(graph.run(*values))

    run.arguments, run.graph = graph.arguments(), graph
    return run


def trace(run: Callable[..., tuple[Any, ...]]) -> Any:
    """The closed Jaxpr of ``run``, a ``function``, at its argument types, with 64-bit types on,
    without the equations whose results no output reads and that have no effect: the traced
    copies of values known at import that the rules read only as numbers (the Floor and Cast of
    sizes computed from constants, say), as JAX's own dead-code rule drops them
    (``_default_dce_rule``). A call is kept whole where one of its results is read."""
    with jax.enable_x64(True):
        closed = jax.make_jaxpr(run)(*run.arguments)
    atom = jax.extend.core.Literal
    live = {v for v in closed.jaxpr.outvars if not isinstance(v, atom)}
    kept = []
    for equation in reversed(closed.jaxpr.eqns):
        if equation.effects or any(v in live for v in equation.outvars):
            kept.append(equation)
            live.update(v for v in equation.invars if not isinstance(v, atom))
    return closed.replace(jaxpr=closed.jaxpr.replace(eqns=kept[::-1]))


def _scopes(closed: Any) -> list[int | None]:
    """The ONNX node (by its position in ``_Graph.sources``) of each primitive of ``closed``, in
    the order in which ``torchlean.jaxpr`` counts them (``primitive_index``): calls are entered,
    and each other equation is one primitive."""
    scopes: list[int | None] = []

    def visit(jaxpr: Any, outer: int | None) -> None:
        for equation in jaxpr.eqns:
            stack = str(equation.source_info.name_stack)
            scope = outer
            for part in stack.split("/"):
                if part.startswith("onnx") and part[4:].isdigit():
                    scope = int(part[4:])
            name = equation.primitive.name
            if name in _jaxpr._CALLS:
                body = call_body(equation)
                visit(getattr(body, "jaxpr", body), scope)
            else:
                scopes.append(scope)
    visit(closed.jaxpr, None)
    return scopes


def lower(model: str | Path | onnx.ModelProto, checker: str | Path | Sequence[str] | None = None,
          *, shapes: Mapping[str, Sequence[int]] | None = None,
          dims: Mapping[str, int] | None = None, bind_defaults: bool = False,
          state_file: str | Path | None = None) -> dict[str, Any]:
    """The capture document of ``model``, with the frontend ``"onnx"``: ``torchlean.jaxpr.lower``
    of ``trace(function(model))``, without the fields that relate its steps to a Jaxpr, with the
    ``"state"`` and ``"sources"`` that the module docstring describes. ``checker`` is as in
    ``torchlean.jaxpr.lower``; ``state_file`` writes the state's words there instead of into
    the document."""
    return _lower(function(model, shapes=shapes, dims=dims, bind_defaults=bind_defaults),
                  checker, state_file)


def _lower(run: Callable[..., tuple[Any, ...]], checker: Any,
           state_file: str | Path | None) -> dict[str, Any]:
    graph = run.graph
    try:
        closed = trace(run)
    except Unsupported:
        raise
    except (TypeError, ValueError) as error:
        raise Unsupported(f"ONNX import: {error}") from error
    with jax.enable_x64(True):
        document = _jaxpr.lower(closed, checker)
    if "flow" in document["artifact"]:
        raise Unsupported("ONNX import: the program has control flow, which the import does not "
                          "write")
    scopes, primitives = _scopes(closed), document.pop("primitive_index")
    for key in ("reference_execution", "jit_computations", "computation"):
        document.pop(key, None)
    document["frontend"] = "onnx"
    names = [name for name, _ in graph.inputs] + graph.parameters
    sources: list[list[Any]] = []
    for step in document["artifact"]["nodes"]:
        if "input" in step:
            index = step["input"]["index"]
            kind = "input" if index < len(graph.inputs) else \
                ("default" if names[index] in graph.defaults else "initializer")
            sources.append([kind, None, names[index]])
            continue
        primitive = primitives[len(sources)]
        scope = scopes[primitive] if primitive is not None and primitive < len(scopes) else None
        sources.append(list(graph.sources[scope]) if scope is not None else
                       ["constant", None, None])
    document["sources"] = sources
    document["onnx"] = dict(inputs=[name for name, _ in graph.inputs],
                            outputs=[value.name for value in graph.model.graph.output],
                            opsets=graph.opsets, producer=graph.model.producer_name)
    state, words = [], []
    offset = 0
    with jax.enable_x64(True):
        for position, name in enumerate(graph.parameters, start=len(graph.inputs)):
            value = _jaxpr.encode(graph.constants[name])
            entry = dict(input=position, name=name, role=graph.roles[name])
            if state_file is None:
                entry["value"] = value
            else:
                entry.update(dtype=value["dtype"], shape=value["shape"], offset=offset,
                             count=len(value["bits"]))
                words.append(np.asarray(graph.constants[name]).reshape(-1))
                offset += len(value["bits"])
            state.append(entry)
    document["state"] = state
    if state_file is not None:
        document["state_file"] = str(state_file)
        with open(state_file, "wb") as out:
            for array in words:
                # Each entry's words, little-endian, 64 bits wide: one width for every type.
                unsigned = array.view({1: np.uint8, 2: np.uint16, 4: np.uint32,
                                       8: np.uint64}[array.itemsize])
                out.write(unsigned.astype("<u8").tobytes())
    return document


def capture(model: str | Path | onnx.ModelProto, *arguments: Any,
            outputs: Sequence[Any] | None = None,
            checker: str | Path | Sequence[str] | None = None, **options: Any) -> dict[str, Any]:
    """``lower(model, checker, **options)`` with ``arguments``, arrays for the graph inputs, and
    the ``outputs`` that a run of the model gave for them, which ``torchlean.verify`` and the
    checker read. The document's ``"arguments"`` are the graph inputs, then each parameter's
    value, in the order of the program's inputs."""
    state_file = options.pop("state_file", None)
    run = function(model, **options)
    document = _lower(run, checker, state_file)
    graph = run.graph
    if len(arguments) != len(graph.inputs):
        raise TypeError(f"{len(arguments)} arguments for the graph inputs "
                        f"{[name for name, _ in graph.inputs]}")
    with jax.enable_x64(True):
        values = [np.asarray(a) for a in arguments] + [graph.constants[n]
                                                       for n in graph.parameters]
        document["arguments"] = [_jaxpr.encode(v) for v in values]
        if outputs is not None:
            document["reference_outputs"] = [_jaxpr.encode(np.asarray(y)) for y in outputs]
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Import an ONNX model as a TorchLean capture "
                                                 "document")
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--shape", action="append", default=[],
                        help="NAME=D0,D1,...: the static shape of a graph input")
    parser.add_argument("--dim", action="append", default=[],
                        help="NAME=N: the size of a symbolic dimension")
    parser.add_argument("--bind-defaults", action="store_true",
                        help="bind each graph input that has an initializer default to it")
    parser.add_argument("--state-file", help="write the parameters' words to this file")
    args = parser.parse_args()

    def pair(text: str) -> tuple[str, str]:
        name, sep, value = text.rpartition("=")
        if not sep:
            parser.error(f"expected NAME=VALUE, got {text!r}")
        return name, value
    shapes = {name: [int(d) for d in value.split(",") if d] for name, value in map(pair, args.shape)}
    dims = {name: int(value) for name, value in map(pair, args.dim)}
    document = lower(args.model, shapes=shapes, dims=dims, bind_defaults=args.bind_defaults,
                     state_file=args.state_file)
    Path(args.out).write_text(json.dumps(document, allow_nan=False))


if __name__ == "__main__":
    main()
