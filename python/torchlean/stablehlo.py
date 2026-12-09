"""Import a StableHLO module into TorchLean's IR.

JAX, TensorFlow and PyTorch (through torch_xla) can all emit a computation as a StableHLO module,
and this importer accepts any of them. It is an ordinary compiler pipeline that reuses the Jaxpr
importer for everything after the first stage:

1. Parsing. The module is MLIR text or bytecode, plain or a portable artifact, and is parsed with
   JAX's MLIR bindings (``parse``).
2. Operation and region translation. ``function(module)`` turns the module into a Python function
   of ``jax.lax`` calls, one or a few per operation, each chosen so that its semantics agree with
   the StableHLO specification. Regions become Python functions. ``func.call``, ``composite`` and
   ``async_start`` are inlined from their bodies, ``async_done`` returns the body's values, and a
   recursive call is rejected.
3. Tracing. ``jax.make_jaxpr`` traces that function into a Jaxpr of JAX primitives (``trace``).
4. Lowering. ``torchlean.jaxpr.lower`` lowers the Jaxpr to TorchLean's typed IR. So one table,
   the Jaxpr importer's, maps operations to IR records, and an operation that it does not support
   for some operands is rejected here with the same reason, under the StableHLO operation's name.
5. Checking in Lean. ``lower(module, checker)`` returns the capture document of the function
   ``main`` (or ``name``), and ``Capture.check`` and ``torchlean.verify`` read it like any other.
   Lean type checks the program and runs it with the operator semantics shared by every frontend,
   and formal reasoning about it starts from that program.

Each result's element type and shape is checked against the module's own types. Element types
come from the tensor types, constants keep their bit representation, and ``dot_general`` and
``convolution`` keep their dimension numbers, precision and result type. Because the importer
parses with JAX's MLIR bindings and reads a few names of JAX's private modules (``_private``), it
needs JAX (it is checked with 0.12.1) whatever framework wrote the module.

The output is a checked IR program, not a verified translation. Lean checks that the imported
program is well typed and that its payload matches it, but nothing proves that it computes what
the StableHLO module computes. The recorded modules of ``scripts/checks/stablehlo/`` are compared
bit for bit with their producers' outputs on XLA's CPU backend, at their recorded arguments only.

Where the specification and ``jax.lax`` differ, the import follows the specification:

- ``gather``, ``dynamic_slice`` and ``dynamic_update_slice`` clamp their start indices, where
  ``jax.lax`` counts a negative start from the end. These and ``scatter`` read uint64 start
  indices, which ``torchlean.jaxpr`` does not support, as int64, and a start beyond the int64
  range as the largest int64, which lies past the end of every operand (``_signed``).
- ``scatter`` writes each update entry whose index lies inside the operand and skips the others,
  entry by entry. XLA instead skips the whole window of a start index that lies partly outside.
- ``case`` runs its last branch for an out-of-range index, where ``lax.switch`` clamps the index.
- ``compare`` follows its ``compare_type``, ``WEAKORDER`` included (``_weak``), and orders complex
  numbers lexicographically by (real, imaginary) part, which ``jax.lax`` does not order.
- ``power`` of integers is the specification's wrapping product (``_Module._power``).
- ``add``, ``multiply``, ``maximum``, ``minimum`` and ``clamp`` of Booleans, and the ``reduce`` and
  ``scatter`` bodies built from them, are the specification's Boolean or and and (``_BOOLEAN``).
- ``real`` and ``imag`` of a float are the float and 0, and ``convert`` from a complex type to
  another type discards the imaginary part.
- ``sort`` orders by the keys its comparator compares (``_Module._sort``).
- ``broadcast_in_dim`` accepts its broadcast dimensions in any order: the operand is transposed so
  that they are increasing, as ``torchlean.jaxpr`` requires.
- ``dynamic_gather``, ``dynamic_pad``, ``dynamic_conv`` and ``real_dynamic_slice`` are imported as
  their static forms when the operands that determine their window, padding or bounds are
  constants, and rejected otherwise.
- ``convolution`` pads its input itself, with zeros between and around its entries as the
  specification does, reverses its kernel where the specification reverses each window of its
  input, and convolves each batch group separately (``_Module._convolution``). ``torchlean.jaxpr``
  does not support input dilation, negative padding or batch groups.
- ``rng_bit_generator`` produces XLA's bits for any output type of 8 to 64 bits and, for ``PHILOX``
  and ``DEFAULT``, from a state of three words, where ``jax.lax`` takes unsigned types and two
  words (``_Module._rng_bit_generator``).
- ``bitcast_convert`` between widths splits or joins words little-endian, lowest part first, as
  in the specification's example (``_Module._bitcast_convert``); ``torchlean.jaxpr`` does not
  support it.
- The inputs and init values of a ``reduce``, ``reduce_window``, ``scatter`` or
  ``select_and_scatter`` whose body computes in a wider type, as the specification allows
  (``is_promotable``), are first converted to that type (``_promoted``), where ``jax.lax`` takes a
  single type.
- A ``reduce`` whose body is a single ``add``, ``multiply``, ``maximum``, ``minimum``, ``or`` or
  ``and`` of its two arguments, with that operator's identity as init value, becomes ``jax.lax``'s
  reduction for that operator. Complex products, maxima and minima are the exception, since their
  import does not fold from the identity (``_Module.monoid``); they, and every other ``reduce``,
  are folded from the init values. A ``reduce`` over an empty dimension returns its init values
  whatever its body, though the body is still traced, whereas ``torchlean.jaxpr`` rejects a maximum
  or minimum over no entries. The IR runs every reduction as a row-major left fold that uses the
  init value once.
- ``torch_index_select``, which the specification lists without a section, is the gather of
  PyTorch's ``index_select``, and its execution fails at an index outside the operand
  (``_Module._torch_index_select``).
- ``cholesky`` reads the lower triangle of its operand for a lower factor and the upper triangle
  for an upper factor, as XLA does.

The specification leaves the association order of a reduction to the backend: any full binary
tree over the entries in order, with the init value at positions, and as many times, as the backend
chooses. TorchLean's error bound for an ordered sum (``IEEE754.abs_fold_add_sub_le``) holds for
every order that covers the entries, with the init value and each entry exactly once
(``Tensor.ReduceOrder.Covers``); the order of a given tree is ``ReduceOrder.ofTree``. The bound is
for sums only, in an IEEE format with correctly rounded addition (``Configured.Spec.add``), and it
assumes that the sum computed in that order is finite, which a finite exact sum does not imply for
every order. Its constant grows with the depth of the tree. So a bound can be stated for the tree a
backend actually used, as recorded by ``TorchLean.Reveal``, provided that tree contains the init
value once. A theorem about the imported program itself is about its left fold.

Annotations that do not change values are ignored: attributes the importer does not read;
``optimization_barrier``; the custom calls in ``_ANNOTATIONS``, which only annotate their single
operand and return it, provided they have no side effect and call no function; and operations with
one operand and a result of the same type, in the dialects that JAX loads, whose names are those of
the primitives that ``torchlean.jaxpr`` treats as the identity (``jaxpr._IDENTITIES``), which JAX
lowers to them. Every other operation is either translated or rejected with its name and the
reason; none is dropped. A quantized type is rejected during parsing, under the name of
the operation that takes it. python/README.md lists, for each operation of the specification, the
IR operators it is imported as or the reason it is not supported.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import functools
import importlib
import math
import re
from pathlib import Path
from typing import Any, Callable

import jax
from jax import lax
import numpy as np

from . import _flow, _jax_random
from .jaxpr import _IDENTITIES, Unsupported, _dtype, lower as _lower_jaxpr

# The elementwise operations, each the jax.lax function of its name but for these renamings.
_RENAMED = {"subtract": "sub", "multiply": "mul", "divide": "div", "maximum": "max",
            "minimum": "min", "negate": "neg", "exponential": "exp",
            "exponential_minus_one": "expm1", "log_plus_one": "log1p", "cosine": "cos",
            "sine": "sin", "remainder": "rem", "popcnt": "population_count",
            "count_leading_zeros": "clz", "and": "bitwise_and", "or": "bitwise_or",
            "xor": "bitwise_xor", "not": "bitwise_not", "next_after": "nextafter"}
_ELEMENTWISE = ("abs", "add", "and", "atan2", "cbrt", "ceil", "clamp", "complex", "cosine",
                "count_leading_zeros", "divide", "exp2", "exponential", "exponential_minus_one",
                "floor", "fma", "imag", "is_finite", "log", "log2", "log_plus_one", "logistic",
                "maximum", "minimum", "multiply", "negate", "not", "or", "popcnt", "real",
                "remainder", "rsqrt", "select", "shift_left", "shift_right_arithmetic",
                "shift_right_logical", "sign", "sine", "sqrt", "subtract", "tan", "tanh", "xor")
_CHLO = ("acos", "acosh", "asin", "asinh", "atan", "atanh", "bessel_i1e", "conj", "cosh",
         "digamma", "erf", "erfc", "erf_inv", "lgamma", "mulhi", "next_after", "polygamma",
         "sinh", "square", "tan", "zeta")
# Boolean add, multiply, maximum, minimum and clamp, as the spec defines them.
_BOOLEAN = {"add": lax.bitwise_or, "multiply": lax.bitwise_and, "maximum": lax.bitwise_or,
            "minimum": lax.bitwise_and,
            "clamp": lambda low, x, high: lax.bitwise_and(lax.bitwise_or(x, low), high)}
# The elementwise operations on complex numbers that the import does not support, and why.
_COMPLEX_REFUSED = {"cbrt": "no TorchLean operator computes the cube root of complex numbers",
                    "remainder": "the spec does not define the remainder of complex numbers"}
# The targets of custom calls that only annotate their one operand, which they return unchanged:
# its placement or its layout.
_ANNOTATIONS = ("annotate_device_placement", "MoveToHost", "MoveToDevice", "LayoutConstraint")
_RUNTIME = "the runtime that runs the module sets or takes its values"
_REFUSED = {
    "after_all": "a token holds no value", "create_token": "a token holds no value",
    **{name: _RUNTIME for name in ("infeed", "outfeed", "recv", "send")},
}
# The bodies of reductions and scatters that are one operator of their two arguments.
_MONOIDS = {"add": lax.add, "multiply": lax.mul, "maximum": lax.max, "minimum": lax.min,
            "or": lax.bitwise_or, "and": lax.bitwise_and}
_SCATTERS = {"add": lax.scatter_add, "subtract": lax.scatter_sub, "multiply": lax.scatter_mul,
             "maximum": lax.scatter_max, "minimum": lax.scatter_min}
# Boolean or and and, the scatters of maximum and minimum, and so add and multiply, which are or
# and and of Booleans; jax.lax has no bitwise scatter.
_BOOLEAN_SCATTERS = {"or": lax.scatter_max, "and": lax.scatter_min, "add": lax.scatter_max,
                     "multiply": lax.scatter_min}


def _context() -> Any:
    from jax.interpreters import mlir
    return mlir.make_ir_context()


def _ir() -> Any:
    from jax.extend.mlir import ir
    return ir


def _hlo() -> Any:
    from jax.extend.mlir.dialects import stablehlo
    return stablehlo


def _private(module: str, name: str) -> Any:
    """``name`` of JAX's private module ``module``, which JAX may change in any release; where the
    installed JAX lacks it, the import is rejected with an error that names JAX's version."""
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise Unsupported(f"StableHLO import: JAX {jax.__version__} has no {module}.{name}, which "
                          "the import reads (it is checked with JAX 0.12.1)") from error


@functools.cache
def _elements() -> dict[str, np.dtype]:
    """The NumPy element type of each MLIR element type that JAX has one for, by its name, which
    is the same in every context."""
    types = _private("jax._src.interpreters.mlir", "_dtype_to_ir_type")
    with _context():
        return {str(make()): dtype for dtype, make in reversed(types.items())
                if dtype != jax.dtypes.float0}


@functools.cache
def _has_element_type(dtype: np.dtype) -> bool:
    """Whether TorchLean has an element type for ``dtype``, as the Jaxpr import reads it."""
    try:
        _dtype(jax.core.ShapedArray((), dtype))
    except Unsupported:
        return False
    return True


@functools.cache
def _rng_normal() -> Any:
    """The primitive ``rng_normal`` of a mean and a standard deviation and the static ``shape``,
    which ``torchlean.jaxpr`` lowers to TorchLean's normal draw; jax.lax has no such operation."""
    from jax.extend.core import Primitive
    primitive = Primitive("rng_normal")
    primitive.def_abstract_eval(
        lambda mean, deviation, *, shape: jax.core.ShapedArray(shape, mean.dtype))
    return primitive


@functools.cache
def _checked() -> Any:
    """The primitive ``checked`` of a value and a Boolean scalar ``failing``: the value, which
    ``torchlean.jaxpr`` lowers to a read whose range check fails at execution where ``failing``
    holds; on arrays it raises there."""
    from jax.extend.core import Primitive

    def run(x: Any, failing: Any) -> Any:
        if bool(failing):
            raise ValueError("an index lies outside the operand")
        return x

    primitive = Primitive("checked")
    primitive.def_impl(run)
    primitive.def_abstract_eval(lambda x, failing: x)
    return primitive


def parse(module: str | bytes, context: Any = None) -> Any:
    """The MLIR module of ``module``: its text, its bytecode or a StableHLO portable artifact."""
    ir = _ir()
    if context is None:
        # An operation of a dialect that JAX does not load still parses, and is rejected by
        # name later.
        context = _context()
        context.allow_unregistered_dialects = True
    if isinstance(module, bytes):
        try:
            module = _hlo().deserialize_portable_artifact_str(module)
        except Exception:  # plain bytecode, which the parser reads
            pass
    try:
        return ir.Module.parse(module, context=context)
    except Exception as error:
        message = str(error)
        if "quantized" in message or isinstance(module, str) and "!quant." in module:
            # A quantized type parses as a type of an unregistered dialect, which the verifier of
            # the operation that takes it rejects.
            operation = re.search(r"'(\w+\.\w+)' op\b", message)
            raise Unsupported(f"StableHLO import: {operation[1] + ': ' if operation else ''}a "
                              "quantized type is refused: JAX's MLIR bindings parse no quantized "
                              "type, and no TorchLean element type is quantized") from error
        raise Unsupported(f"StableHLO import: the module does not parse: {message}") from error


def _type(value_type: Any, what: str) -> jax.ShapeDtypeStruct | tuple[Any, ...]:
    """The shape and element type of a tensor type, or the tuple of them for a tuple type. A
    future's values are checked where ``async_done`` returns them."""
    ir = _ir()
    if isinstance(value_type, ir.TupleType):
        return tuple(_type(value_type.get_type(i), what)
                     for i in range(value_type.num_types))
    if str(value_type).startswith("!stablehlo.future<"):
        return ()
    if not isinstance(value_type, ir.RankedTensorType):
        raise Unsupported(f"{what}: the type {value_type} is not a ranked tensor type")
    if not value_type.has_static_shape:
        raise Unsupported(f"{what}: the type {value_type} has a dynamic dimension")
    element = str(value_type.element_type)
    if element not in _elements() or not _has_element_type(_elements()[element]):
        raise Unsupported(f"{what}: the element type {element} has no TorchLean element type")
    return jax.ShapeDtypeStruct(tuple(value_type.shape), _elements()[element])


def _attribute(op: Any, name: str, default: Any = None) -> Any:
    """The Python value of the attribute ``name`` of ``op``: integers, Booleans, floats, strings,
    lists of them, or the name of an enumeration; ``default`` where it is absent."""
    ir = _ir()
    if name not in op.attributes:
        return default
    attribute = op.attributes[name]
    if isinstance(attribute, (ir.DenseI64ArrayAttr, ir.DenseBoolArrayAttr, ir.DenseI32ArrayAttr)):
        return list(attribute)
    if isinstance(attribute, ir.DenseIntElementsAttr):
        return np.array(attribute).tolist()
    if isinstance(attribute, ir.ArrayAttr):
        return [_value(element) for element in attribute]
    return _value(attribute)


def _value(attribute: Any) -> Any:
    ir = _ir()
    if isinstance(attribute, (ir.BoolAttr, ir.IntegerAttr, ir.FloatAttr, ir.StringAttr,
                              ir.FlatSymbolRefAttr)):
        return attribute.value
    # An enumeration of the dialect, printed `#stablehlo<comparison_direction EQ>`.
    enumeration = re.fullmatch(r"#stablehlo<\w+ (\w+)>", str(attribute))
    return enumeration[1] if enumeration else attribute


def constant(op: Any, aval: jax.ShapeDtypeStruct) -> np.ndarray:
    """The value of the ``dense`` elements attribute of the constant ``op`` of type ``aval``,
    word for word.

    MLIR returns the NumPy array for most element types, and ``_parsed`` reads the others from
    the attribute's text. The value is encoded again with JAX's encoder and compared with the
    attribute, so a value that is not read exactly is rejected."""
    encode = _private("jax._src.interpreters.mlir", "_numpy_array_attribute")
    dtype = np.dtype(aval.dtype)
    try:
        attribute = op.attributes["value"]
        value, text = np.array(attribute), str(attribute)
    except TypeError:  # complex element types, which MLIR's Python attributes do not cast
        value, text = None, str(op).partition("stablehlo.constant ")[2].strip()
    if value is None or value.dtype != dtype:
        value = _parsed(text, dtype)
    value = np.broadcast_to(value.reshape(() if value.size == 1 else aval.shape), aval.shape)
    with op.context, _ir().Location.unknown():
        if str(encode(value)) != text:
            raise Unsupported(f"stablehlo.constant: {text[:80]} is not read exactly")
    return np.array(value)


def _parsed(text: str, dtype: np.dtype) -> np.ndarray:
    """The elements of the text of a ``dense`` attribute: a hexadecimal string of the little-endian
    words, or a list (or one splat element) of decimals, which MLIR prints only where they read
    back exactly, ``true`` and ``false``, hexadecimal words, and complex pairs."""
    if not text.startswith("dense<"):
        raise Unsupported(f"stablehlo.constant: {text[:80]} is not a dense elements attribute")
    body = text[text.index("<") + 1:text.rindex("> : ")]
    if body.startswith('"0x'):
        return np.frombuffer(bytes.fromhex(body[3:-1]), dtype)
    part = np.real(np.zeros((), dtype)).dtype

    def scalar(token: str) -> Any:
        if token in ("true", "false"):
            return token == "true"
        if token.startswith("0x"):
            return np.asarray(int(token, 16), f"u{part.itemsize}").view(part)
        return np.asarray(float(token) if part.kind in "fV" else int(token)).astype(part)

    tokens = re.findall(r"\(([^,()]+),([^,()]+)\)|([^\s\[\](),]+)", body)
    if not np.issubdtype(dtype, np.complexfloating):
        return np.array([scalar(z) for _, _, z in tokens], dtype)
    # The parts are set apart, as ``x + 1j * y`` loses the sign of a zero ``y`` and makes ``x`` NaN
    # where ``y`` is infinite or NaN.
    value = np.empty(len(tokens), dtype)
    value.real = [scalar(x.strip()) for x, _, _ in tokens]
    value.imag = [scalar(y.strip()) for _, y, _ in tokens]
    return value


def _constants(op: Any, values: Sequence[Any], what: str) -> list[Any]:
    """The lists of the constant operands ``values`` of a dynamic ``op``, which is imported as its
    static form at them; where one is computed at run time, the shape or the operation is
    dynamic."""
    if not all(isinstance(value, np.ndarray) for value in values):
        raise Unsupported(f"{op.operation.name}: an operand that gives {what} is computed at "
                          "run time, which is not imported")
    return [value.tolist() for value in values]


def _one_shape(values: Sequence[Any]) -> list[Any]:
    """The operands of an elementwise operation at one shape: a 0-d operand is broadcast to the
    others' shape, as the spec lets ``select`` take a 0-d predicate and ``clamp`` 0-d bounds."""
    shapes = {np.shape(value) for value in values} - {()}
    if len(shapes) != 1:
        return list(values)
    (shape,) = shapes
    return [lax.broadcast(value, shape) if np.shape(value) == () else value for value in values]


def _promoted(values: Sequence[Any], types: Sequence[Any]) -> list[Any]:
    """``values`` converted to the element types of ``types``, which may be wider: the spec lets the
    body of a reduction compute in a type its inputs promote to (``is_promotable``)."""
    return [value if np.dtype(jax.typeof(value).dtype) == np.dtype(kind.dtype) else
            lax.convert_element_type(value, kind.dtype) for value, kind in zip(values, types)]


def _signed(indices: Any) -> Any:
    """Indices of uint64 as int64, those beyond its range clamped to its greatest value, which lies
    past the end of every operand, as they do; indices of other types unchanged."""
    if np.dtype(jax.typeof(indices).dtype) != np.uint64:
        return indices
    return lax.convert_element_type(
        lax.min(indices, np.asarray(np.iinfo(np.int64).max, np.uint64)), np.int64)


def _weak(direction: str, x: Any, y: Any) -> Any:
    """The comparison ``direction`` of ``x`` and ``y`` in the spec's weak order of floats, where
    -0 and +0 are equal and every NaN is equal to every other and above +inf."""
    if direction in ("GT", "GE"):
        return _weak({"GT": "LT", "GE": "LE"}[direction], y, x)
    x_nan, y_nan = lax.ne(x, x), lax.ne(y, y)
    equal = lax.bitwise_or(lax.eq(x, y), lax.bitwise_and(x_nan, y_nan))
    less = lax.bitwise_and(lax.bitwise_not(x_nan), lax.bitwise_or(y_nan, lax.lt(x, y)))
    return {"EQ": equal, "NE": lax.bitwise_not(equal), "LT": less,
            "LE": lax.bitwise_or(less, equal)}[direction]


def _operator(block: Any) -> str | None:
    """The name of the operator of a body ``block`` that returns one operation of its two
    arguments: in either order, as the operators of ``_MONOIDS`` and ``_SCATTERS`` commute, but
    for ``subtract``, of the first argument less the second. ``None`` for any other body."""
    body, arguments = list(block.operations), list(block.arguments)
    if len(arguments) != 2 or len(body) != 2 or len(body[1].operands) != 1 or \
            body[1].operands[0] != body[0].results[0]:
        return None
    short = body[0].operation.name.removeprefix("stablehlo.")
    operands = list(body[0].operands)
    if operands == arguments or short != "subtract" and operands == arguments[::-1]:
        return short
    return None


class _Module:
    """The functions of one parsed module, run on ``jax`` values by ``call``."""

    def __init__(self, module: Any):
        self.module, self.context = module, module.context  # the operations live while it does
        self.functions = {_attribute(op, "sym_name"): op for op in module.body.operations
                          if op.operation.name == "func.func"}
        self.calls: list[str] = []  # the functions being run, the outermost first

    def signature(self, name: str) -> tuple[list[Any], list[Any]]:
        """The argument and result types of the function ``name``."""
        ir = _ir()
        if name not in self.functions:
            raise Unsupported(f"StableHLO import: the module has no function @{name}")
        kind = ir.FunctionType(ir.TypeAttr(self.functions[name].attributes["function_type"]).value)
        return ([_type(t, f"@{name}") for t in kind.inputs],
                [_type(t, f"@{name}") for t in kind.results])

    def call(self, name: str, *arguments: Any) -> list[Any]:
        if len(arguments) != len(self.signature(name)[0]):
            raise TypeError(f"@{name} takes {len(self.signature(name)[0])} arguments, "
                            f"not {len(arguments)}")
        if name in self.calls:
            cycle = " -> ".join(f"@{f}" for f in [*self.calls[self.calls.index(name):], name])
            # Raised in the trace, which names the import.
            raise Unsupported(f"a recursive call ({cycle}) is not imported, as the import runs "
                              "each call in place")
        body = self.functions[name].regions[0].blocks
        if not len(body):
            raise Unsupported(f"func.call @{name}: the function has no body in the module")
        self.calls.append(name)
        try:
            return self.block(body[0], arguments, {})
        finally:
            self.calls.pop()

    def block(self, block: Any, arguments: Sequence[Any], outer: dict[Any, Any]) -> list[Any]:
        """The values that ``block`` returns given ``arguments``, reading the values of enclosing
        regions from ``outer``."""
        env = dict(outer)
        env.update(zip(block.arguments, arguments))
        for op in block.operations:
            name = op.operation.name
            operands = [env[value] for value in op.operation.operands]
            if name in ("func.return", "stablehlo.return"):
                return operands
            with jax.named_scope(name):
                try:
                    results = self.operation(op, name, operands, env)
                except Unsupported:
                    raise
                except (TypeError, ValueError, NotImplementedError) as error:
                    raise Unsupported(f"{name}: {error}") from error
            if len(results) != len(op.results):
                raise Unsupported(f"{name}: the import gives {len(results)} results, the "
                                  f"operation {len(op.results)}")
            for result, value in zip(op.results, results):
                expected = _type(result.type, name)
                if not isinstance(expected, tuple) and (
                        np.shape(value) != expected.shape
                        or np.dtype(jax.typeof(value).dtype) != np.dtype(expected.dtype)):
                    raise Unsupported(f"{name}: the import gives {jax.typeof(value).str_short()}, "
                                      f"the module {result.type}")
                env[result] = value
        raise Unsupported("StableHLO import: a block without a return")

    def region(self, op: Any, index: int, env: dict[Any, Any]) -> Callable[..., list[Any]]:
        """The region ``index`` of ``op`` as a function of its block's arguments."""
        block = op.regions[index].blocks[0]
        return lambda *arguments: self.block(block, arguments, env)

    def operation(self, op: Any, name: str, xs: list[Any], env: dict[Any, Any]) -> list[Any]:
        dialect, _, short = name.partition(".")
        if dialect == "chlo" and short in _CHLO:
            return [getattr(lax, _RENAMED.get(short, short))(*_one_shape(xs))]
        if dialect == "chlo" and short == "top_k":
            return list(lax.top_k(xs[0], _attribute(op, "k")))
        if name == "func.call":
            return self.call(_attribute(op, "callee"), *xs)
        if dialect not in ("stablehlo", "func") and short in _IDENTITIES and not op.regions and \
                op.context.is_registered_operation(name) and \
                len(xs) == len(op.results) == 1 and op.results[0].type == op.operands[0].type:
            # JAX lowers some of the primitives that the Jaxpr import reads as the identity to the
            # operations of the dialects it loads that have their names, which annotate their
            # operand. An operation that JAX's context does not register, of a dialect it does not
            # load, is rejected below.
            return xs
        if dialect != "stablehlo":
            raise Unsupported(f"{name}: an operation of the {dialect} dialect is not imported")
        if short in _REFUSED:
            raise Unsupported(f"{name}: {_REFUSED[short]}")
        accuracy = op.attributes["result_accuracy"] if "result_accuracy" in op.attributes else None
        if accuracy is not None and "DEFAULT" not in str(accuracy):
            raise Unsupported(f"{name}: an accuracy request is not imported")
        if short in _ELEMENTWISE:
            xs = _one_shape(xs)
            dtype = np.dtype(jax.typeof(xs[-1]).dtype)
            if short in _BOOLEAN and dtype == np.bool_:
                return [_BOOLEAN[short](*xs)]
            if np.issubdtype(dtype, np.complexfloating) and short in _COMPLEX_REFUSED:
                raise Unsupported(f"{name}: {_COMPLEX_REFUSED[short]}")
            if short in ("real", "imag") and not np.issubdtype(dtype, np.complexfloating):
                # The spec's real part of a float is the float, and its imaginary part 0.
                return [xs[0] if short == "real" else lax.full_like(xs[0], 0)]
            return [getattr(lax, _RENAMED.get(short, short))(*xs)]
        rule = getattr(self, "_" + short, None)
        if rule is None:
            raise Unsupported(f"{name}: no TorchLean operator computes it")
        values = rule(op, xs, [_type(r.type, name) for r in op.results], env)
        return list(values) if isinstance(values, (list, tuple)) else [values]

    # The operations by their names, each given the operation, its operands, its result types and
    # the values of its enclosing regions.

    def _constant(self, op, xs, results, env):
        return constant(op, results[0])

    def _iota(self, op, xs, results, env):
        return lax.broadcasted_iota(results[0].dtype, results[0].shape,
                                    _attribute(op, "iota_dimension"))

    def _dynamic_iota(self, op, xs, results, env):
        return self._iota(op, xs, results, env)

    def _convert(self, op, xs, results, env):
        x = xs[0]
        if np.issubdtype(jax.typeof(x).dtype, np.complexfloating) and \
                not np.issubdtype(results[0].dtype, np.complexfloating):
            x = lax.real(x)  # the spec ignores the imaginary part
        return lax.convert_element_type(x, results[0].dtype)

    def _bitcast_convert(self, op, xs, results, env):
        x, dtype = xs[0], results[0].dtype
        source = jax.typeof(x).dtype
        # The bits of each type, a Boolean's one as in the spec.
        width, new = (1 if np.dtype(t).kind == "b" else jax.dtypes.itemsize_bits(t)
                      for t in (source, dtype))
        if width == new:
            return lax.bitcast_convert_type(x, dtype)
        if any(np.dtype(t).kind in "bc" or w < 8 for t, w in ((source, width), (dtype, new))):
            raise Unsupported("stablehlo.bitcast_convert: across widths only integer and float "
                              "types of 8 to 64 bits are imported")
        # The spec's example splits a word into its parts and joins them little-endian, the first
        # part the lowest, as XLA lays them out: the unsigned words, shifted and masked.
        words = lax.bitcast_convert_type(x, np.dtype(f"uint{width}"))
        if new > width:
            wide, last = np.dtype(f"uint{new}"), np.ndim(x) - 1
            parts = [lax.shift_left(lax.convert_element_type(
                lax.index_in_dim(words, j, last, keepdims=False), wide), np.array(width * j, wide))
                for j in range(new // width)]
            return lax.bitcast_convert_type(functools.reduce(lax.bitwise_or, parts), dtype)
        narrow, mask = np.dtype(f"uint{new}"), np.array(2 ** new - 1, words.dtype)
        parts = [lax.convert_element_type(lax.bitwise_and(lax.shift_right_logical(
            words, np.array(new * j, words.dtype)), mask), narrow) for j in range(width // new)]
        return lax.bitcast_convert_type(
            lax.concatenate([lax.expand_dims(p, (np.ndim(x),)) for p in parts], np.ndim(x)), dtype)

    def _reshape(self, op, xs, results, env):
        return lax.reshape(xs[0], results[0].shape)

    def _dynamic_reshape(self, op, xs, results, env):
        return lax.reshape(xs[0], results[0].shape)

    def _broadcast_in_dim(self, op, xs, results, env):
        # The spec places each operand dimension at its broadcast dimension in any order, and
        # ``torchlean.jaxpr`` in increasing order, so the operand is transposed to that order.
        x, dims = xs[0], list(_attribute(op, "broadcast_dimensions"))
        if dims != sorted(dims):
            x = lax.transpose(x, sorted(range(len(dims)), key=dims.__getitem__))
        return lax.broadcast_in_dim(x, results[0].shape, sorted(dims))

    def _dynamic_broadcast_in_dim(self, op, xs, results, env):
        return self._broadcast_in_dim(op, xs, results, env)

    def _broadcast(self, op, xs, results, env):
        return lax.broadcast(xs[0], _attribute(op, "broadcast_sizes"))

    def _transpose(self, op, xs, results, env):
        return lax.transpose(xs[0], _attribute(op, "permutation"))

    def _reverse(self, op, xs, results, env):
        return lax.rev(xs[0], _attribute(op, "dimensions"))

    def _slice(self, op, xs, results, env):
        return lax.slice(xs[0], _attribute(op, "start_indices"), _attribute(op, "limit_indices"),
                         _attribute(op, "strides"))

    def _real_dynamic_slice(self, op, xs, results, env):
        return lax.slice(xs[0], *_constants(op, xs[1:], "its bounds"))

    def _concatenate(self, op, xs, results, env):
        return lax.concatenate(xs, _attribute(op, "dimension"))

    def _pad(self, op, xs, results, env):
        return lax.pad(xs[0], xs[1], list(zip(_attribute(op, "edge_padding_low"),
                                              _attribute(op, "edge_padding_high"),
                                              _attribute(op, "interior_padding"))))

    def _dynamic_pad(self, op, xs, results, env):
        low, high, interior = _constants(op, xs[2:], "its padding")
        return lax.pad(xs[0], xs[1], list(zip(low, high, interior)))

    # The spec clamps each start into the operand; JAX's own reading of a negative start from
    # the end is turned off.
    def _dynamic_slice(self, op, xs, results, env):
        return lax.dynamic_slice(xs[0], [_signed(x) for x in xs[1:]],
                                 _attribute(op, "slice_sizes"), allow_negative_indices=False)

    def _dynamic_update_slice(self, op, xs, results, env):
        return lax.dynamic_update_slice(xs[0], xs[1], [_signed(x) for x in xs[2:]],
                                        allow_negative_indices=False)

    def _set_dimension_size(self, op, xs, results, env):
        # The identity at the static size; any other size makes the dimension dynamic.
        size = np.shape(xs[0])[_attribute(op, "dimension")]
        if not isinstance(xs[1], np.ndarray) or xs[1] != size:
            raise Unsupported("stablehlo.set_dimension_size: a size other than the static "
                              f"{size} makes the dimension dynamic, which is not imported")
        return xs[0]

    def _get_dimension_size(self, op, xs, results, env):
        return np.asarray(np.shape(xs[0])[_attribute(op, "dimension")], np.int32)

    def _reduce_precision(self, op, xs, results, env):
        return lax.reduce_precision(xs[0], _attribute(op, "exponent_bits"),
                                    _attribute(op, "mantissa_bits"))

    def _round_nearest_afz(self, op, xs, results, env):
        return lax.round(xs[0], lax.RoundingMethod.AWAY_FROM_ZERO)

    def _round_nearest_even(self, op, xs, results, env):
        return lax.round(xs[0], lax.RoundingMethod.TO_NEAREST_EVEN)

    def _optimization_barrier(self, op, xs, results, env):
        return xs

    def _tuple(self, op, xs, results, env):
        return [tuple(xs)]

    def _get_tuple_element(self, op, xs, results, env):
        return [xs[0][_attribute(op, "index")]]

    def _composite(self, op, xs, results, env):
        return self.call(_attribute(op, "decomposition"), *xs)

    # A future holds the values of the body, which async_done gives.
    def _async_start(self, op, xs, results, env):
        return [tuple(self.region(op, 0, env)(*xs))]

    def _async_done(self, op, xs, results, env):
        return list(xs[0])

    def _custom_call(self, op, xs, results, env):
        target = _attribute(op, "call_target_name")
        if target in _ANNOTATIONS and len(xs) == len(results) == 1:
            if _attribute(op, "has_side_effect", False):
                raise Unsupported(f"stablehlo.custom_call @{target}: a call with a side effect is "
                                  "not imported")
            if _attribute(op, "called_computations", []):
                raise Unsupported(f"stablehlo.custom_call @{target}: a call that calls functions "
                                  "is not imported")
            return xs
        raise Unsupported(f"stablehlo.custom_call @{target}: it calls code outside the module")

    def _power(self, op, xs, results, env):
        """``lax.pow``, or of integers the spec's power: the product of ``|y|`` factors ``x``,
        wrapping, by repeated squaring over the exponent's bits, and for a negative exponent 0
        unless ``|x|`` is 1."""
        x, y = _one_shape(xs)
        dtype = np.dtype(jax.typeof(x).dtype)
        if not jax.numpy.issubdtype(dtype, jax.numpy.integer):
            return lax.pow(x, y)
        zero, one = lax.full_like(y, 0), lax.full_like(y, 1)
        negative = lax.lt(y, zero)
        exponent = lax.select(negative, lax.neg(y), y)
        result, square = lax.full_like(x, 1), x
        for _ in range(8 * dtype.itemsize):
            odd = lax.ne(lax.bitwise_and(exponent, one), zero)
            result = lax.select(odd, lax.mul(result, square), result)
            square = lax.mul(square, square)
            exponent = lax.shift_right_logical(exponent, one)
        if dtype.kind == "u":
            return result
        return lax.select(lax.bitwise_and(negative, lax.ne(lax.abs(x), lax.full_like(x, 1))),
                          lax.full_like(x, 0), result)

    def _compare(self, op, xs, results, env):
        x, y = _one_shape(xs)
        direction, order = _attribute(op, "comparison_direction"), _attribute(op, "compare_type")
        if np.issubdtype(x.dtype, np.complexfloating):
            if order not in (None, "FLOAT"):
                raise Unsupported(f"stablehlo.compare: a {order} comparison of complex numbers, "
                                  "which the spec compares with FLOAT only")
            if direction not in ("EQ", "NE"):
                # The spec orders complex numbers by their (real, imaginary) pairs.
                strict = lax.lt if direction in ("LT", "LE") else lax.gt
                x_real, y_real = lax.real(x), lax.real(y)
                return lax.bitwise_or(strict(x_real, y_real), lax.bitwise_and(
                    lax.eq(x_real, y_real),
                    getattr(lax, direction.lower())(lax.imag(x), lax.imag(y))))
        if order == "TOTALORDER":
            total = {name: _private("jax._src.lax.lax", f"{name}_to_p")
                     for name in ("eq", "lt", "le")}
            if direction == "NE":
                return lax.bitwise_not(total["eq"].bind(x, y))
            primitive = total[{"EQ": "eq", "LT": "lt", "LE": "le", "GT": "lt",
                               "GE": "le"}[direction]]
            return primitive.bind(*((y, x) if direction in ("GT", "GE") else (x, y)))
        if order == "WEAKORDER":
            return _weak(direction, x, y)
        return getattr(lax, direction.lower())(x, y)

    def _precision(self, op):
        names = _attribute(op, "precision_config") or []
        if all(name == "DEFAULT" for name in names):
            return None
        return tuple(lax.Precision[name] for name in names)

    def _dot_general(self, op, xs, results, env):
        if "algorithm" in op.attributes:
            raise Unsupported("stablehlo.dot_general: a dot algorithm is not imported")
        numbers = _hlo().DotDimensionNumbers(op.attributes["dot_dimension_numbers"])
        return lax.dot_general(
            *xs, ((numbers.lhs_contracting_dimensions, numbers.rhs_contracting_dimensions),
                  (numbers.lhs_batching_dimensions, numbers.rhs_batching_dimensions)),
            precision=self._precision(op), preferred_element_type=results[0].dtype)

    def _dot(self, op, xs, results, env):
        return lax.dot_general(*xs, (([np.ndim(xs[0]) - 1], [0]), ([], [])),
                               precision=self._precision(op),
                               preferred_element_type=results[0].dtype)

    def _einsum(self, op, xs, results, env):
        import jax.numpy as jnp
        return jnp.einsum(_attribute(op, "einsum_config"), *xs,
                          preferred_element_type=results[0].dtype)

    def _unary_einsum(self, op, xs, results, env):
        return self._einsum(op, xs, results, env)

    def _dynamic_conv(self, op, xs, results, env):
        (padding,) = _constants(op, xs[2:], "its padding")
        return self._convolution(op, xs[:2], results, env, padding)

    def _convolution(self, op, xs, results, env, padding=None):
        numbers = _hlo().ConvDimensionNumbers(op.attributes["dimension_numbers"])
        lhs, rhs = xs
        reversal = _attribute(op, "window_reversal") or []
        if any(reversal):
            # The spec reverses each window of the input along these dimensions before its dot
            # product with the kernel, which is the product of the window and the reversed kernel.
            rhs = lax.rev(rhs, [axis for axis, flag in
                                zip(numbers.kernel_spatial_dimensions, reversal) if flag])
        rank = np.ndim(lhs)
        padding = _attribute(op, "padding") if padding is None else padding
        pairs = ([tuple(pair) for pair in np.reshape(padding, (-1, 2)).tolist()]
                 if padding is not None else [(0, 0)] * (rank - 2))
        dilation = _attribute(op, "lhs_dilation") or [1] * (rank - 2)
        if any(d != 1 for d in dilation) or any(low < 0 or high < 0 for low, high in pairs):
            # The spec pads the input before its dot products: zeros between its entries (the
            # input dilation) and at its ends, a negative amount cropping it.
            config = [(0, 0, 0)] * rank
            for axis, (low, high), d in zip(numbers.input_spatial_dimensions, pairs, dilation):
                config[axis] = (min(low, 0), min(high, 0), d - 1)
            lhs = lax.pad(lhs, np.zeros((), jax.typeof(lhs).dtype), config)
            pairs = [(max(low, 0), max(high, 0)) for low, high in pairs]
            dilation = [1] * (rank - 2)

        def convolve(lhs: Any, rhs: Any, batch_groups: int) -> Any:
            return lax.conv_general_dilated(
                lhs, rhs, _attribute(op, "window_strides", [1] * (rank - 2)), pairs, dilation,
                _attribute(op, "rhs_dilation"), lax.ConvDimensionNumbers(
                    (numbers.input_batch_dimension, numbers.input_feature_dimension,
                     *numbers.input_spatial_dimensions),
                    (numbers.kernel_output_feature_dimension,
                     numbers.kernel_input_feature_dimension, *numbers.kernel_spatial_dimensions),
                    (numbers.output_batch_dimension, numbers.output_feature_dimension,
                     *numbers.output_spatial_dimensions)),
                _attribute(op, "feature_group_count", 1), batch_groups,
                precision=self._precision(op), preferred_element_type=results[0].dtype)

        groups = _attribute(op, "batch_group_count", 1)
        if groups == 1:
            return convolve(lhs, rhs, 1)
        # The spec's batch groups: the convolutions of each group of the batch with its group of
        # the output features, joined along the output features.
        batch = np.shape(lhs)[numbers.input_batch_dimension] // groups
        features = np.shape(rhs)[numbers.kernel_output_feature_dimension] // groups
        return lax.concatenate([convolve(
            lax.slice_in_dim(lhs, g * batch, (g + 1) * batch, axis=numbers.input_batch_dimension),
            lax.slice_in_dim(rhs, g * features, (g + 1) * features,
                             axis=numbers.kernel_output_feature_dimension), 1)
            for g in range(groups)], numbers.output_feature_dimension)

    def _dynamic_gather(self, op, xs, results, env):
        (sizes,) = _constants(op, xs[2:], "its slice sizes")
        return self._gather(op, xs[:2], results, env, sizes)

    def _gather(self, op, xs, results, env, sizes=None):
        numbers = _hlo().GatherDimensionNumbers(op.attributes["dimension_numbers"])
        operand, indices = xs[0], _signed(xs[1])
        vector, rank = numbers.index_vector_dim, np.ndim(indices)
        batching = [d - (d > vector) for d in numbers.start_indices_batching_dims]
        indices = lax.expand_dims(indices, [rank]) if vector == rank else \
            jax.numpy.moveaxis(indices, vector, -1)
        return lax.gather(
            operand, indices,
            lax.GatherDimensionNumbers(
                tuple(numbers.offset_dims), tuple(numbers.collapsed_slice_dims),
                tuple(numbers.start_index_map), tuple(numbers.operand_batching_dims),
                tuple(batching)),
            tuple(_attribute(op, "slice_sizes") if sizes is None else sizes),
            indices_are_sorted=bool(_attribute(op, "indices_are_sorted", False)),
            mode=lax.GatherScatterMode.CLIP)

    def _torch_index_select(self, op, xs, results, env):
        """The entries of the operand at the indices along ``dim``, for each index of the first
        ``batch_dims`` dimensions, which the operand and the indices share, as PyTorch's
        ``index_select`` reads them: a gather. The op has no section in the spec, so an index
        outside the operand is not defined, and execution fails there (``_checked``)."""
        operand, index = xs
        dim, batch = _attribute(op, "dim"), _attribute(op, "batch_dims", 0)
        if not 0 <= batch <= dim < np.ndim(operand) or batch > np.ndim(index):
            raise Unsupported("stablehlo.torch_index_select: only 0 <= batch_dims <= dim below "
                              "the operand's rank, and batch_dims at most the indices' rank, are "
                              "imported")
        wide = lax.convert_element_type(index, np.int64)
        extent = np.shape(operand)[dim]
        failing = jax.numpy.any(lax.bitwise_or(lax.lt(wide, lax.full_like(wide, 0)),
                                               lax.ge(wide, lax.full_like(wide, extent))))
        index = _checked().bind(index, failing)
        select = functools.partial(jax.numpy.take, axis=dim - batch, mode="clip")
        for _ in range(batch):
            select = jax.vmap(select)
        return select(operand, index)

    def _scatter(self, op, xs, results, env):
        """One update rule of two arguments (``_update``) applied at the index of each update
        entry that the spec computes, entry by entry: a scatter of single entries that drops an
        index outside the operand."""
        if len(results) != 1:
            raise Unsupported("stablehlo.scatter: a scatter of several inputs is not imported")
        operand, indices, updates = xs
        operand, updates = _promoted([operand, updates], [results[0]] * 2)
        numbers = _hlo().ScatterDimensionNumbers(op.attributes["scatter_dimension_numbers"])
        vector, shape = numbers.index_vector_dim, np.shape(updates)
        # A start beyond the int64 range lies outside the operand, and so does the largest int64
        # with any window offset added, which wraps to a negative index.
        indices = lax.convert_element_type(_signed(indices), np.int64)
        if vector == np.ndim(indices):
            indices = lax.expand_dims(indices, [vector])
        window = list(numbers.update_window_dims)
        scattered = [d for d in range(len(shape)) if d not in window]
        skipped = {*numbers.inserted_window_dims, *numbers.input_batching_dims}
        offsets = iter(window)
        columns = []
        for d in range(np.ndim(operand)):
            column = lax.full(shape, 0, np.int64)
            if d in numbers.scattered_dims_to_operand_dims:
                k = list(numbers.scattered_dims_to_operand_dims).index(d)
                start = lax.index_in_dim(indices, k, vector, keepdims=False)
                column = column + lax.broadcast_in_dim(start, shape, scattered)
            if d in numbers.input_batching_dims:
                batch = numbers.scatter_indices_batching_dims[
                    list(numbers.input_batching_dims).index(d)]
                column = column + lax.broadcasted_iota(np.int64, shape,
                                                       scattered[batch - (batch > vector)])
            if d not in skipped:
                column = column + lax.broadcasted_iota(np.int64, shape, next(offsets))
            columns.append(lax.expand_dims(column, [len(shape)]))
        points = lax.concatenate(columns, len(shape))
        rank = np.ndim(operand)
        scatter = self.update(op, np.dtype(jax.typeof(operand).dtype))
        return scatter(operand, points, updates,
                       lax.ScatterDimensionNumbers((), tuple(range(rank)), tuple(range(rank))),
                       unique_indices=bool(_attribute(op, "unique_indices", False)),
                       mode=lax.GatherScatterMode.FILL_OR_DROP)

    def update(self, op: Any, dtype: np.dtype) -> Callable[..., Any]:
        """The ``jax.lax`` scatter of a scatter's update computation on entries of ``dtype``:
        ``lax.scatter`` for a body that only returns its second argument, and the scatter of the
        operator for a body that is one of ``_SCATTERS`` of its two arguments, ``subtract`` of the
        second from the first, or of Booleans one of ``_BOOLEAN_SCATTERS``."""
        block = op.regions[0].blocks[0]
        body = list(block.operations)
        returned = body[-1].operands[0]
        if len(body) == 1 and returned == block.arguments[1]:
            return lax.scatter
        short = _operator(block)
        rules = {**_SCATTERS, **(_BOOLEAN_SCATTERS if dtype == np.bool_ else {})}
        if short in rules:
            return rules[short]
        if len(body) == 2 and short in ("or", "and") and dtype != np.bool_:
            raise Unsupported(f"stablehlo.scatter: an update computation that is the {short} of "
                              f"integers is not imported, as jax.lax has no bitwise scatter")
        raise Unsupported("stablehlo.scatter: only an update computation that returns the update "
                          "or is one add, multiply, maximum or minimum of its two arguments, an "
                          "or or and of Booleans, or the update subtracted from the operand, is "
                          "imported")

    def closed(self, op: Any, index: int, env: dict[Any, Any]) -> Callable[..., list[Any]]:
        """The region ``index`` of the reduction ``op`` as a function (``region``). It is
        rejected when it reads a value defined outside it other than a constant, since ``jax.lax``
        reduces with a body that reads only its arguments and constants."""
        inner, read = set(), []

        def walk(block: Any) -> None:
            inner.update(block.arguments)
            for o in block.operations:
                read.extend(o.operands)
                inner.update(o.results)
                for region in o.regions:
                    for nested in region.blocks:
                        walk(nested)

        walk(op.regions[index].blocks[0])
        if any(value not in inner and not isinstance(env.get(value), np.ndarray)
               for value in read):
            raise Unsupported(f"{op.operation.name}: a body that reads a value defined outside it, "
                              "other than a constant, is not imported, as jax.lax reduces with a "
                              "body of its arguments and constants")
        return self.region(op, index, env)

    def monoid(self, op: Any, index: int, env: dict[Any, Any],
               inits: Sequence[Any]) -> Callable[..., Any]:
        """The body of a reduction from ``inits``: the ``jax.lax`` operator of a body that is one
        of ``_MONOIDS`` of its two arguments, which ``jax.lax`` reads as its own reduction where
        its init value is that reduction's own, or the region as a function of the two tuples of
        arguments. ``jax.lax`` reads an ``add`` from a constant -0 as its sum, which starts at +0,
        so such an ``add`` is given as a function of its own, which ``jax.lax`` folds from -0.
        The import of ``jax.lax``'s product, maximum and minimum of complex numbers folds from the
        first entry, which differs from a fold from ``1`` in the sign of a zero part, so these are
        functions of their own too. Of Booleans, ``add`` and ``multiply`` are ``or`` and ``and``
        (``_BOOLEAN``)."""
        block = op.regions[index].blocks[0]
        short = _operator(block)
        if short in _MONOIDS:
            dtype = np.dtype(jax.typeof(inits[0]).dtype)
            if short in _BOOLEAN and dtype == np.bool_:
                return _BOOLEAN[short]
            if short == "add" and any(isinstance(x, np.ndarray) and any(x.tobytes())
                                      for x in inits) or \
                    short != "add" and np.issubdtype(dtype, np.complexfloating):
                return lambda x, y: _MONOIDS[short](x, y)
            return _MONOIDS[short]
        region = self.closed(op, index, env)
        if len(block.arguments) == 2:
            return lambda x, y: region(x, y)[0]
        return lambda xs, ys: tuple(region(*xs, *ys))

    def _reduce(self, op, xs, results, env):
        half, dimensions = len(xs) // 2, _attribute(op, "dimensions")
        xs = _promoted(xs, results * 2)
        body = self.monoid(op, 0, env, xs[half:])
        if any(np.shape(xs[0])[d] == 0 for d in dimensions):
            # Each result entry reduces no entries, so it is the init value whatever the body.
            # The body is still traced, so that an operation in it that is not imported is
            # rejected.
            inits = [jax.ShapeDtypeStruct((), jax.typeof(x).dtype) for x in xs[half:]]
            jax.eval_shape(body, *(inits * 2 if half == 1 else [tuple(inits)] * 2))
            return [lax.broadcast(init, result.shape) for init, result in zip(xs[half:], results)]
        if half == 1:
            return lax.reduce(xs[0], xs[1], body, dimensions)
        return lax.reduce(tuple(xs[:half]), tuple(xs[half:]), body, dimensions)

    def _reduce_window(self, op, xs, results, env):
        half, rank = len(xs) // 2, np.ndim(xs[0])
        xs = _promoted(xs, results * 2)
        body = self.monoid(op, 0, env, xs[half:])
        padding = _attribute(op, "padding")
        operands, inits = (xs[0], xs[1]) if half == 1 else (tuple(xs[:half]), tuple(xs[half:]))
        return lax.reduce_window(
            operands, inits, body, _attribute(op, "window_dimensions"),
            _attribute(op, "window_strides", [1] * rank),
            [tuple(pair) for pair in np.reshape(padding, (-1, 2)).tolist()]
            if padding is not None else [(0, 0)] * rank,
            _attribute(op, "base_dilations", [1] * rank),
            _attribute(op, "window_dilations", [1] * rank))

    def _select_and_scatter(self, op, xs, results, env):
        _select_and_scatter = _private("jax._src.lax.windowed_reductions", "_select_and_scatter")
        operand, source, init = xs
        rank, kind = np.ndim(operand), jax.typeof(operand).dtype
        select, scatter = self.closed(op, 0, env), self.closed(op, 1, env)
        padding = _attribute(op, "padding")
        if np.dtype(kind) != np.dtype(results[0].dtype):
            # ``jax.lax`` selects in the type it scatters in. When the source promotes to a wider
            # type, the operand is promoted too, and the selection reads its entries narrowed back
            # to their own type, which recovers them exactly.
            operand, source, init = _promoted([operand, source, init], [results[0]] * 3)
            narrow = select
            select = lambda x, y: narrow(lax.convert_element_type(x, kind),
                                         lax.convert_element_type(y, kind))
        return _select_and_scatter(
            operand, lambda x, y: select(x, y)[0], _attribute(op, "window_dimensions"),
            _attribute(op, "window_strides", [1] * rank),
            [tuple(pair) for pair in np.reshape(padding, (-1, 2)).tolist()]
            if padding is not None else [(0, 0)] * rank,
            source, init, lambda x, y: scatter(x, y)[0])

    def _map(self, op, xs, results, env):
        body = self.region(op, 0, env)
        function = lambda *scalars: body(*scalars)[0]
        for _ in range(np.ndim(xs[0])):
            function = jax.vmap(function)
        return function(*xs)

    def _while(self, op, xs, results, env):
        test, step = self.region(op, 0, env), self.region(op, 1, env)
        return lax.while_loop(lambda carry: test(*carry)[0], lambda carry: tuple(step(*carry)),
                              tuple(xs))

    def _if(self, op, xs, results, env):
        true, false = self.region(op, 0, env), self.region(op, 1, env)
        return lax.cond(xs[0], lambda: tuple(true()), lambda: tuple(false()))

    def _case(self, op, xs, results, env):
        count = len(op.regions)
        index = xs[0]
        last = np.asarray(count - 1, np.dtype(jax.typeof(index).dtype))
        index = lax.select(lax.bitwise_or(lax.lt(index, np.zeros_like(last)),
                                          lax.gt(index, last)), last, index)
        return lax.switch(index, [lambda i=i: tuple(self.region(op, i, env)())
                                  for i in range(count)])

    def _sort(self, op, xs, results, env):
        """``lax.sort`` of the operands by the keys that the comparator compares, stable.

        The comparator is read as a chain of comparisons, ``compare LT`` or ``GT`` or
        ``or(compare, and(compare EQ, rest))`` with the ``EQ`` of the same two values, each of
        a function of the left arguments ``lhs_i`` against the same function of the right ones
        ``rhs_i``. That function of the operands is a key, ascending for ``LT`` and descending
        for ``GT`` (or the other way where the right arguments are on the left), the first one
        primary. A ``TOTALORDER`` floating key is sorted as the integers of its words that have
        the total order, and a ``WEAKORDER`` one so after each NaN is made the positive quiet NaN
        and ``-0`` is made ``+0``. In a format without ``-0`` such a key is sorted as binary32,
        its one NaN as ``+inf``, above every number, as ``compare`` places it. A ``FLOAT``
        comparison of floats is rejected, as is one of complex numbers, which the spec compares
        with ``FLOAT`` only: that comparison does not order NaN, so it does not order keys that
        hold one, and the spec's result then depends on the algorithm. An unstable sort is
        imported as stable, which is one of the orders the spec allows. A ``GE`` or ``LE``
        comparison holds of equal keys both ways, so the spec does not determine the order of
        their entries (XLA and the reference interpreter produce different ones), and it is
        rejected. Any other
        comparator is rejected, as is one that computes a value its comparisons do not read."""
        block = op.regions[0].blocks[0]
        arguments = {value: i for i, value in enumerate(block.arguments)}
        producers = {result: o for o in block.operations for result in o.results}
        reached = set()  # the results that the chain of comparisons reads

        def comparison(value, directions=("LT", "GT")):
            o = producers.get(value)
            if o is None or o.operation.name != "stablehlo.compare":
                return None
            direction = _attribute(o, "comparison_direction")
            if directions == ("LT", "GT") and direction in ("GE", "LE"):
                raise Unsupported(f"stablehlo.sort: a {direction} comparison holds of equal keys "
                                  "both ways, so the spec does not determine the order of their "
                                  "entries, which is not imported")
            return o if direction in directions else None

        def chain(value):
            last = comparison(value)
            if last is not None:
                reached.add(value)
                return [last]
            o = producers.get(value)
            if o is not None and o.operation.name == "stablehlo.or":
                for first, rest in (o.operands, reversed(list(o.operands))):
                    first_value, first, both = first, comparison(first), producers.get(rest)
                    if first is None or both is None or both.operation.name != "stablehlo.and":
                        continue
                    for equal_value, tail in (both.operands, reversed(list(both.operands))):
                        equal = comparison(equal_value, ("EQ",))
                        if equal is not None and list(equal.operands) == list(first.operands) \
                                and _attribute(equal, "compare_type") == \
                                _attribute(first, "compare_type"):
                            reached.update((value, first_value, rest, equal_value))
                            return [first, *chain(tail)]
            raise Unsupported("stablehlo.sort: the comparator is not a chain of comparisons of "
                              "one function of the left arguments with the same function of the "
                              "right ones")

        def signature(value, side):
            # The value as a function of the arguments of one side: None where it reads the
            # other side's or is computed by an operation with regions, which can read either.
            if value in arguments:
                i = arguments[value]
                return ("argument", i // 2) if i % 2 == side else None
            o = producers.get(value)
            if o is None:
                return ("outer", value)
            reached.add(value)
            parts = [signature(operand, side) for operand in o.operands]
            if None in parts or len(o.regions):
                return None
            return (o.operation.name, list(o.results).index(value), str(value.type), tuple(parts),
                    tuple(sorted((name, str(o.attributes[name])) for name in o.attributes)))

        def evaluate(value):
            # The function of the left arguments at each entry of the operands: evaluated at
            # their entries, the 0-d values the comparator reads, and mapped over every dimension.
            def at(*entries):
                values = {v: entries[i // 2] for v, i in arguments.items() if i % 2 == 0}

                def read(v):
                    if v not in values:
                        if v in env:
                            return env[v]
                        o = producers[v]
                        for result, x in zip(o.results, self.operation(
                                o, o.operation.name, [read(u) for u in o.operands], env)):
                            values[result] = x
                    return values[v]

                return read(value)

            for _ in range(np.ndim(xs[0])):
                at = jax.vmap(at)
            return at(*xs)

        keys = []
        for compare in chain(block.operations[len(block.operations) - 1].operands[0]):
            left, right = compare.operands
            direction = _attribute(compare, "comparison_direction")
            if signature(left, 0) is not None and signature(left, 0) == signature(right, 1):
                key, descending = evaluate(left), direction == "GT"
            elif signature(right, 0) is not None and signature(right, 0) == signature(left, 1):
                key, descending = evaluate(right), direction == "LT"
            else:
                raise Unsupported("stablehlo.sort: a comparison of the comparator does not "
                                  "compare one function of the left arguments with the same "
                                  "function of the right ones")
            key = lax.broadcast(key, np.shape(xs[0])) if np.shape(key) == () else key
            dtype = np.dtype(jax.typeof(key).dtype)
            floating = jax.numpy.issubdtype(dtype, jax.numpy.floating)
            order = _attribute(compare, "compare_type")
            if jax.numpy.issubdtype(dtype, jax.numpy.complexfloating) or \
                    floating and order not in ("TOTALORDER", "WEAKORDER"):
                raise Unsupported("stablehlo.sort: a FLOAT comparison of floats orders no NaN, "
                                  "and the spec compares complex numbers with FLOAT only, so the "
                                  "order of keys that hold one is not imported")
            negative_zero = not dtype.name.endswith(("fnuz", "fnu"))
            if floating and order == "WEAKORDER" and negative_zero:
                key = lax.select(lax.ne(key, key), lax.full_like(key, np.nan),
                                 lax.select(lax.eq(key, lax.full_like(key, 0)),
                                            lax.full_like(key, 0), key))
            if floating:
                if not negative_zero:
                    # Its numbers in binary32, which holds them, and its NaN above them.
                    key = lax.convert_element_type(key, np.float32)
                    key = lax.select(lax.ne(key, key), lax.full_like(key, np.inf), key)
                else:
                    words = lax.bitcast_convert_type(key, np.dtype(f"i{dtype.itemsize}"))
                    key = lax.select(lax.lt(words, lax.full_like(words, 0)),
                                     lax.bitwise_xor(words, lax.full_like(words, np.iinfo(
                                         np.dtype(jax.typeof(words).dtype)).max)), words)
                    floating = False
            if descending:
                key = lax.neg(key) if floating else lax.bitwise_not(key)
            keys.append(key)
        if not all(any(result in reached for result in o.results)
                   for o in list(block.operations)[:-1]):
            raise Unsupported("stablehlo.sort: the comparator computes a value that its "
                              "comparisons do not read")
        dimension = _attribute(op, "dimension", -1) % np.ndim(xs[0])
        return lax.sort((*keys, *xs), dimension=dimension, is_stable=True,
                        num_keys=len(keys))[len(keys):]

    def _batch_norm(self, op, operand):
        """The epsilon, element count, sum, mean and broadcast of ``batch_norm_*``, as the spec's
        decomposition computes them."""
        dtype, rank = np.dtype(jax.typeof(operand).dtype), np.ndim(operand)
        feature = _attribute(op, "feature_index")
        count = np.asarray(math.prod(n for i, n in enumerate(np.shape(operand)) if i != feature),
                           dtype)

        def total(x):
            return lax.reduce(x, np.zeros((), dtype), lax.add,
                              [i for i in range(rank) if i != feature])

        def average(x):
            summed = total(x)
            return lax.div(summed, lax.full(np.shape(summed), count))

        def spread(x):
            return lax.broadcast_in_dim(x, np.shape(operand), [feature])

        return np.asarray(_attribute(op, "epsilon"), dtype), count, total, average, spread

    def _batch_norm_inference(self, op, xs, results, env):
        operand, scale, offset, mean, variance = xs
        epsilon, _, _, _, spread = self._batch_norm(op, operand)
        normalized = lax.div(lax.sub(operand, spread(mean)),
                             lax.sqrt(lax.add(spread(variance), lax.full_like(operand, epsilon))))
        return lax.add(lax.mul(spread(scale), normalized), spread(offset))

    def _batch_norm_training(self, op, xs, results, env):
        operand, scale, offset = xs
        _, _, _, average, spread = self._batch_norm(op, operand)
        mean = average(operand)
        centered = lax.sub(operand, spread(mean))
        variance = average(lax.mul(centered, centered))
        return [self._batch_norm_inference(op, [operand, scale, offset, mean, variance], results,
                                           env), mean, variance]

    def _batch_norm_grad(self, op, xs, results, env):
        operand, scale, mean, variance, grad = xs
        epsilon, count, total, _, spread = self._batch_norm(op, operand)
        epsilon = lax.full_like(operand, epsilon)
        centered = lax.sub(operand, spread(mean))
        deviation = lax.sqrt(lax.add(spread(variance), epsilon))
        normalized = lax.div(centered, deviation)
        elements = lax.full_like(operand, count)
        summed = total(grad)
        i1 = lax.mul(grad, elements)
        i2 = spread(summed)
        i3 = spread(total(lax.mul(grad, centered)))
        i5 = lax.div(lax.mul(i3, centered), lax.add(spread(variance), epsilon))
        i6 = lax.sub(lax.sub(i1, i2), i5)
        return [lax.mul(lax.div(lax.div(spread(scale), deviation), elements), i6),
                total(lax.mul(grad, normalized)), summed]

    def _cholesky(self, op, xs, results, env):
        """``lax.linalg.cholesky``, which reads the lower triangle of its operand. The upper factor
        is the conjugate transpose of the lower factor of the operand's conjugate transpose, so it
        reads the upper triangle, as XLA does. The spec defines the factor of a Hermitian matrix
        only, whose two triangles give the same factor."""

        def adjoint(matrix: Any) -> Any:
            matrix = jax.numpy.swapaxes(matrix, -1, -2)
            return lax.conj(matrix) if jax.numpy.iscomplexobj(matrix) else matrix

        if _attribute(op, "lower", False):
            return lax.linalg.cholesky(xs[0], symmetrize_input=False)
        return adjoint(lax.linalg.cholesky(adjoint(xs[0]), symmetrize_input=False))

    def _triangular_solve(self, op, xs, results, env):
        transpose = _attribute(op, "transpose_a")
        return lax.linalg.triangular_solve(
            *xs, left_side=_attribute(op, "left_side"), lower=_attribute(op, "lower"),
            unit_diagonal=_attribute(op, "unit_diagonal"),
            transpose_a=transpose != "NO_TRANSPOSE", conjugate_a=transpose == "ADJOINT")

    def _fft(self, op, xs, results, env):
        return lax.fft(xs[0], lax.FftType[_attribute(op, "fft_type")],
                       tuple(_attribute(op, "fft_length")))

    def _rng(self, op, xs, results, env):
        # The spec leaves the generator to the implementation: TorchLean's, as for rng_uniform.
        if _attribute(op, "rng_distribution") == "NORMAL":
            return _rng_normal().bind(xs[0], xs[1], shape=tuple(results[0].shape))
        return lax.rng_uniform(xs[0], xs[1], results[0].shape)

    def _rng_bit_generator(self, op, xs, results, env):
        algorithm = lax.RandomAlgorithm[f"RNG_{_attribute(op, 'rng_algorithm')}"]
        dtype, width = results[1].dtype, jax.dtypes.itemsize_bits(results[1].dtype)
        if width < 8:
            raise Unsupported(f"stablehlo.rng_bit_generator: random bits of {width}-bit "
                              f"elements ({dtype}) are not imported")
        # The spec fills the output with random bits: those of the unsigned type of its width,
        # as XLA draws them.
        unsigned = np.dtype(f"uint{width}")
        if xs[0].size * xs[0].dtype.itemsize == 16:
            # A state of two 64-bit words, the one jax.lax lowers: the trace keeps the primitive,
            # which XLA compiles as RngBitGenerator.
            state, bits = lax.rng_bit_generator(xs[0], results[1].shape, dtype=unsigned,
                                                algorithm=algorithm)
        else:
            # Any other state goes through XLA's expansion of the algorithm. PHILOX and DEFAULT
            # take a state of three 64-bit words there, and any other state is rejected
            # (`_jax_random.rng_bits`) before JAX reads it.
            state, bits = _jax_random.rng_bits(xs[0], shape=tuple(results[1].shape),
                                               dtype=unsigned, algorithm=algorithm)
        return state, bits if dtype == unsigned else lax.bitcast_convert_type(bits, dtype)


def function(module: str | bytes | Any, name: str = "main") -> Callable[..., tuple[Any, ...]]:
    """The function ``name`` of ``module`` (its text, bytecode, portable artifact or parsed MLIR
    module) as a Python function of ``jax`` arrays that returns the tuple of its results, run
    with 64-bit types on, as ``trace`` traces it. ``function(module).arguments`` holds the shapes
    and element types of its arguments, and an argument of another type is rejected: a ``jax``
    array of a 64-bit type made with 64-bit types off holds 32-bit elements, so pass a NumPy array
    or make it under ``jax.enable_x64``. Use ``trace`` for a module that uses the
    TorchLean-specific ``NORMAL`` draw of ``rng`` (``_rng_normal``)."""
    parsed = parse(module) if isinstance(module, (str, bytes)) else module
    program = _Module(parsed)
    arguments, _ = program.signature(name)

    def run(*values: Any) -> tuple[Any, ...]:
        with jax.enable_x64(True):
            for value, kind in _typed(values, arguments, f"@{name} arguments"):
                aval = jax.typeof(value)
                _check(aval.shape, aval.dtype, kind, f"@{name} arguments")
            return tuple(program.call(name, *values))

    run.arguments = arguments
    return run


def trace(module: str | bytes | Any, name: str = "main") -> Any:
    """The closed Jaxpr of ``function(module, name)`` at its argument types, traced with 64-bit
    types on."""
    run = function(module, name)
    with jax.enable_x64(True):
        try:
            return jax.make_jaxpr(run)(*run.arguments)
        except Unsupported as error:
            raise Unsupported(f"StableHLO import: {error}") from error


def lower(module: str | bytes | Any, checker: str | Path | Sequence[str] | None = None,
          fuel: int = _flow.FUEL, *, name: str = "main") -> dict[str, Any]:
    """The capture document of the function ``name`` of ``module``, with the frontend
    ``"stablehlo"``: ``torchlean.jaxpr.lower`` of ``trace(module, name)``, without the fields
    that relate its steps to a Jaxpr. ``checker`` and ``fuel`` are as in
    ``torchlean.jaxpr.lower``."""
    closed = trace(module, name)
    if not closed.jaxpr.invars:
        raise Unsupported(f"StableHLO import: @{name} has no arguments, and the import, as the "
                          "Jaxpr import, needs at least one")
    if not closed.jaxpr.outvars:
        raise Unsupported(f"StableHLO import: @{name} has no results, and the import, as the "
                          "Jaxpr import, needs at least one")
    with jax.enable_x64(True):
        try:
            document = _lower_jaxpr(closed, checker, fuel)
        except Unsupported as error:
            raise Unsupported(f"StableHLO import: {_operation(error)}{error}") from error
    for key in ("reference_execution", "jit_computations", "computation", "primitive_index"):
        document.pop(key, None)
    document["frontend"] = "stablehlo"
    return document


def _operation(error: Unsupported) -> str:
    """The StableHLO operation that ``error`` rejected, as a prefix for its message: the
    innermost operation name in the scopes of the rejected equations."""
    for equation in getattr(error, "equations", ()):
        names = [part for part in str(equation.source_info.name_stack).split("/")
                 if part.partition(".")[0] in ("stablehlo", "chlo", "func")]
        if names:
            return f"{names[-1]}: "
    return ""


def capture(module: str | bytes | Any, *arguments: Any, outputs: Sequence[Any] | None = None,
            checker: str | Path | Sequence[str] | None = None, fuel: int = _flow.FUEL,
            name: str = "main") -> dict[str, Any]:
    """``lower(module)`` with ``arguments``, arrays of the function's argument types, and the
    ``outputs`` that a run of the module gave for them, which ``torchlean.verify`` reads for its
    ``execute`` and ``compare`` checks. The value of a tuple type is the tuple of its values; the
    document lists the arrays of all of them in order, as the import takes them."""
    from .jaxpr import encode
    parsed = parse(module) if isinstance(module, (str, bytes)) else module
    inputs, results = _Module(parsed).signature(name)
    arguments = _leaves(arguments, inputs, f"@{name} arguments")
    if outputs is not None:
        outputs = _leaves(outputs, results, f"@{name} outputs")
    document = lower(parsed, checker, fuel, name=name)
    with jax.enable_x64(True):
        document["arguments"] = [encode(value) for value in arguments]
        if outputs is not None:
            document["reference_outputs"] = [encode(value) for value in outputs]
    return document


def _leaves(values: Sequence[Any], types: Sequence[Any], what: str) -> list[np.ndarray]:
    """The arrays of ``values``, of the types ``types`` (``_type``), in order, each checked against
    its type: a tuple type's value is the tuple of its values."""
    arrays = []
    for value, kind in _typed(values, types, what):
        array = np.asarray(value)
        _check(array.shape, array.dtype, kind, what)
        arrays.append(array)
    return arrays


def _typed(values: Sequence[Any], types: Sequence[Any],
           what: str) -> Iterator[tuple[Any, Any]]:
    """Each value of ``values`` with its type of ``types`` (``_type``), in order: a tuple type's
    value is the tuple of its values."""
    if len(values) != len(types):
        raise TypeError(f"{what}: {len(values)} given, where the function has {len(types)}")
    for value, kind in zip(values, types):
        if not isinstance(kind, tuple):
            yield value, kind
        elif isinstance(value, (tuple, list)):
            yield from _typed(value, kind, what)
        else:
            raise TypeError(f"{what}: a value of a tuple type is the tuple of its values")


def _check(shape: tuple[int, ...], dtype: Any, kind: Any, what: str) -> None:
    """Refuse an array of ``shape`` and ``dtype`` where the type ``kind`` (``_type``) is."""
    if tuple(shape) != kind.shape or np.dtype(dtype) != np.dtype(kind.dtype):
        raise TypeError(f"{what}: an array of shape {tuple(shape)} and type {np.dtype(dtype)}, "
                        f"where the type is of shape {kind.shape} and type "
                        f"{np.dtype(kind.dtype)}")
