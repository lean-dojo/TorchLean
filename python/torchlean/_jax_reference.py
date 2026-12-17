"""Reference execution and capture-time loop analysis for the JAX importer.

The module does three things:

- ``references`` runs the function and computes the reference fields of the capture document that
  ``torchlean.jaxpr.export`` writes for the same function and examples.
- ``evaluate`` is an interpreter for closed Jaxprs that dispatches one primitive at a time, as
  eager JAX does outside ``jax.jit``. Its outputs therefore carry none of the rewrites that
  ``jax.jit`` applies across primitives.
- ``trips`` computes the trip count of a ``while`` loop at capture time, so that the importer can
  unroll it. This succeeds when the values that decide the loop are known by constant folding
  (``known_value``) and XLA computes every primitive involved exactly as the IR does (``exact``).

``torchlean.jaxpr`` re-exports ``references`` and ``evaluate`` and uses the rest internally.
Because that module imports this one, the functions here import the importer's tables and helpers
from ``torchlean.jaxpr`` when they run, which avoids an import cycle.
"""

from __future__ import annotations

import collections
from typing import Any, Callable

import jax
import numpy as np

# The primitives that constant folding (``known_value``) evaluates on integer and Boolean values:
# shape operations, comparisons, selections, and integer arithmetic, which XLA computes with
# wraparound at the word width.
_FOLDED = frozenset({"squeeze", "reshape", "broadcast_in_dim", "slice", "concatenate",
                     "convert_element_type", "add", "sub", "mul", "neg", "max", "min", "select_n",
                     "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"})
_EXACT = frozenset({"bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
                    "uint64"})
# The primitives that only move their operand's bits, or flip sign bits (IEEE 754-2019 5.5.1),
# at every type. XLA's results for them are bit-exact, so ``moved`` lets constant folding use them
# for the constant kernel of a convolution.
_MOVED = frozenset({"squeeze", "reshape", "broadcast_in_dim", "transpose", "rev", "slice",
                    "concatenate", "neg", "conj"})
# The unrolling budget: the total number of while-loop iterations, nested loops included, that
# one import may unroll.
_WHILE_TRIPS = 1 << 16


def _closed(body: Any) -> Any:
    """A call body as a closed Jaxpr (an open one is closed with no constants)."""
    from jax.extend.core import ClosedJaxpr
    return body if hasattr(body, "consts") else ClosedJaxpr(body, ())


def call_body(equation: Any) -> Any:
    """The closed Jaxpr of the body of a call equation (``_CALLS``). For a high-level primitive
    (``call_hi_primitive``) this is the Jaxpr of its ``expand``, which JAX evaluates and lowers in
    place of the primitive."""
    from .jaxpr import _CALLS

    held = equation.params[_CALLS[equation.primitive.name]]
    if not hasattr(held, "expand"):
        return _closed(held)

    def expanded(*flat: Any) -> list[Any]:
        return jax.tree_util.tree_leaves(
            held.expand(*jax.tree_util.tree_unflatten(held.in_tree, flat)))
    return jax.make_jaxpr(expanded)(*held.in_avals_flat)


def _calls_jit(jaxpr: Any) -> bool:
    from .jaxpr import _COMPILED, _TRANSPARENT

    for equation in jaxpr.eqns:
        name = equation.primitive.name
        if name in _COMPILED:
            return True
        if name in _TRANSPARENT and _calls_jit(call_body(equation).jaxpr):
            return True
    return False


def evaluate(closed_jaxpr: Any, *arguments: Any) -> list[Any]:
    """Interpret a closed Jaxpr one primitive at a time, descending into nested ``jax.jit``
    calls, the selected branch of each ``cond`` and every iteration of each ``scan`` and
    ``while`` loop.

    Each primitive is dispatched separately, so XLA compiles it as its own computation, as eager
    JAX does outside ``jax.jit``, and no rewrite spans two primitives. The captured dtypes
    are preserved even if a local ``jax.enable_x64`` context has ended since tracing.
    """
    with jax.enable_x64():
        return _evaluate(closed_jaxpr, list(arguments), closed_jaxpr.jaxpr.eqns)


def _evaluate(closed_jaxpr: Any, arguments: list[Any], equations: list[Any]) -> list[Any]:
    """Interpret ``equations``, all of the equations of ``closed_jaxpr`` or a subsequence of
    them in order, on ``arguments`` as ``evaluate`` does, and return the Jaxpr's outputs. An
    output that those equations do not compute is None."""
    from .jaxpr import _CALLS

    jaxpr = closed_jaxpr.jaxpr
    env: dict[Any, Any] = dict(zip(jaxpr.constvars, closed_jaxpr.consts))
    env.update((var, jax.numpy.asarray(value, dtype=var.aval.dtype) if value is not None else None)
               for var, value in zip(jaxpr.invars, arguments))

    def read(atom: Any) -> Any:
        return (jax.numpy.asarray(atom.val, dtype=atom.aval.dtype) if hasattr(atom, "val")
                else env.get(atom))

    for equation in equations:
        name = equation.primitive.name
        operands = [read(atom) for atom in equation.invars]
        if name in _CALLS:
            outputs = evaluate(call_body(equation), *operands)
        elif name == "cond":
            # The branch that StableHLO's `case` selects (the last one for an out-of-range
            # index), one primitive at a time.
            branches, index = equation.params["branches"], int(operands[0])
            outputs = evaluate(branches[index if 0 <= index < len(branches) else -1],
                               *operands[1:])
        elif name == "scan":
            # The body once per iteration, one primitive at a time, as lax.scan's reference
            # implementation loops over it.
            params = equation.params
            fixed, carry, scanned = map(list, params["ft_in"].update(operands).unpack())
            pieces: list[list[Any]] = [[] for _ in equation.outvars[len(carry):]]
            for i in reversed(range(params["length"])) if params["reverse"] else \
                    range(params["length"]):
                carry, ys = map(list, params["ft_out"].update(evaluate(
                    _closed(params["jaxpr"]), *fixed, *carry,
                    *[jax.numpy.asarray(x)[i] for x in scanned])).unpack())
                for stacked, y in zip(pieces, ys, strict=True):
                    stacked.append(y)
            outputs = [*carry, *[jax.numpy.stack(stacked[::-1] if params["reverse"] else stacked)
                                 if stacked else jax.numpy.zeros(var.aval.shape, var.aval.dtype)
                                 for stacked, var in zip(pieces, equation.outvars[len(carry):])]]
        elif name == "while" and equation.params["cond_jaxpr"].out_avals[0].shape:
            # A predicate on an array: evaluate the equivalent loop with a scalar predicate
            # that JAX lowers it to.
            from .jaxpr import _tested_once
            outputs = evaluate(jax.make_jaxpr(_tested_once(equation))(*[
                jax.ShapeDtypeStruct(atom.aval.shape, atom.aval.dtype)
                for atom in equation.invars]), *operands)
        elif name == "while":
            # The predicate and the body in turn, one primitive at a time.
            params = equation.params
            split = params["cond_nconsts"]
            start = split + params["body_nconsts"]
            outputs = operands[start:]
            while bool(evaluate(params["cond_jaxpr"], *operands[:split], *outputs)[0]):
                outputs = evaluate(params["body_jaxpr"], *operands[split:start], *outputs)
        else:
            outputs = equation.primitive.bind(*operands, **equation.params)
            if not equation.primitive.multiple_results:
                outputs = [outputs]
        env.update(zip(equation.outvars, outputs))
    return [read(atom) for atom in jaxpr.outvars]


def _reads(jaxpr: Any, wanted: list[bool]) -> tuple[list[bool], list[Any]]:
    """The backward slice of the open Jaxpr ``jaxpr`` from its ``wanted`` outputs: a mask of
    the inputs they depend on, and the equations they depend on, in order. An equation is kept
    when one of its outputs is live, and then all of its operands become live."""
    live = {atom for atom, read in zip(jaxpr.outvars, wanted, strict=True)
            if read and not hasattr(atom, "val")}
    kept = []
    for equation in reversed(jaxpr.eqns):
        if any(var in live for var in equation.outvars):
            kept.append(equation)
            live.update(atom for atom in equation.invars if not hasattr(atom, "val"))
    return [var in live for var in jaxpr.invars], kept[::-1]


def foldable(equation: Any) -> bool:
    """Whether constant folding (``known_value``) may evaluate ``equation``: a primitive of
    ``_FOLDED`` with a single result, whose operands and result are integer or Boolean."""
    return equation.primitive.name in _FOLDED and len(equation.outvars) == 1 and all(
        str(atom.aval.dtype) in _EXACT for atom in [*equation.invars, *equation.outvars])


def moved(equation: Any) -> bool:
    """Whether constant folding may evaluate ``equation`` while building a convolution's
    constant kernel (``_Builder.fixed``): a primitive of ``_MOVED`` with a single result of any
    type except a PRNG key, whose data the random-number import (``_jax_random``) handles
    itself."""
    from ._jax_random import keyed
    return equation.primitive.name in _MOVED and len(equation.outvars) == 1 and not keyed(
        equation.outvars[0].aval)


def exact(equation: Any) -> bool:
    """Whether XLA computes the results of ``equation`` exactly as the IR does: ``foldable``
    admits it, or it is a call whose body consists of exact equations. Integer arithmetic with
    wraparound, comparisons, selections and shape operations have a single correct result, so
    XLA and the IR agree on them. Floating-point arithmetic does not: XLA's CPU code flushes
    subnormals to zero and may replace a division by a multiplication by the reciprocal, where
    the IR rounds as IEEE 754 specifies. ``cond``, ``scan`` and ``while`` are never exact, so
    ``trips`` never runs a nested loop."""
    from .jaxpr import _CALLS

    name = equation.primitive.name
    if name in _CALLS:
        return all(exact(inner) for inner in call_body(equation).jaxpr.eqns)
    return foldable(equation)


def known_value(index: int, known: dict[int, Any],
                producers: dict[int, tuple[Any, list[int]]]) -> Any:
    """Constant folding: the value of the importer's node ``index`` at capture time, or None if
    it is not known.

    A node's value is known if it is in ``known`` (a constant), or if it is the result of an
    equation in ``producers`` whose operand values are all known. JAX evaluates that equation and
    the result is cached in ``known``. The importer's producers are the equations that
    ``foldable`` admits, plus, for a convolution's kernel, those that ``moved`` admits. The
    traversal uses an explicit stack and visits operands first instead of recursing, so that a
    dependency chain as long as the counter of a loop of ``_WHILE_TRIPS`` iterations can be
    folded."""
    pending, entered = [index], set()
    while pending:
        node = pending.pop()
        if node in known or node not in producers:
            continue
        equation, parents = producers[node]
        if node not in entered:
            # Push the node back so that it is evaluated after its operands. An operand that
            # has already been entered is not pushed again.
            entered.add(node)
            pending.append(node)
            pending.extend(parent for parent in parents if parent not in entered)
            continue
        values = [known.get(parent) for parent in parents]
        if all(value is not None for value in values):
            with jax.enable_x64(), jax.ensure_compile_time_eval():
                known[node] = np.asarray(equation.primitive.bind(*values, **equation.params))
    return known.get(index)


def unknowns(index: int, known: dict[int, Any],
             producers: dict[int, tuple[Any, list[int]]]) -> frozenset[int]:
    """The nodes at which ``known_value``'s folding of node ``index`` through ``producers``
    stops for lack of a value: the reachable nodes that are neither known nor produced by an
    equation. The set is empty when the value of ``index`` is known, and that value becomes known
    once all of these nodes are."""
    stops, pending, seen = set(), [index], set()
    while pending:
        node = pending.pop()
        if node in seen or node in known:
            continue
        seen.add(node)
        if node in producers:
            pending.extend(producers[node][1])
        else:
            stops.add(node)
    return frozenset(stops)


def tested(equation: Any) -> tuple[list[bool], list[Any], list[Any]]:
    """The operands of the ``while`` equation ``equation`` that determine its trip count, as a
    mask over its operands, and the equations of its predicate and of its body that compute from
    them. The analysis starts from the constants and carried values that the predicate reads,
    then adds the body's constants and carried values that compute those carried values, until it
    reaches a fixed point."""
    params = equation.params
    test, step = params["cond_jaxpr"], params["body_jaxpr"]
    split = params["cond_nconsts"]
    start = split + params["body_nconsts"]
    # `decided` marks the carried values the predicate depends on, extended through the body
    # until it reaches a fixed point.
    predicate, test_equations = _reads(test.jaxpr, [True])
    decided = predicate[split:]
    while True:
        read, step_equations = _reads(step.jaxpr, decided)
        wider = [a or b for a, b in zip(decided, read[start - split:], strict=True)]
        if wider == decided:
            break
        decided = wider
    return [*predicate[:split], *read[:start - split], *decided], test_equations, step_equations


def trips(equation: Any, known: list[Any], limit: int) -> int | None:
    """The trip count of the ``while`` equation ``equation``, counted up to ``limit + 1``, or
    None if the capture-time values cannot decide it.

    ``known`` holds the capture-time values of the operands, None where a value is unknown. Every
    operand that determines the trip count (``tested``) must be known, and every equation of the
    predicate and of the body slice that computes those operands must be ``exact``, so that the
    count is the one the IR's arithmetic gives. The predicate and the body slice then run
    alternately, one primitive at a time as in ``evaluate``, until the predicate is false or the
    count exceeds ``limit``, the import's remaining share of ``_WHILE_TRIPS``."""
    params = equation.params
    test, step = params["cond_jaxpr"], params["body_jaxpr"]
    split = params["cond_nconsts"]
    start = split + params["body_nconsts"]
    needed, test_equations, step_equations = tested(equation)
    if any(need and value is None for need, value in zip(needed, known, strict=True)):
        return None
    if not all(exact(equation) for equation in [*test_equations, *step_equations]):
        return None
    # Run the loop on the deciding operands only; the others stay None.
    values = [value if need else None for need, value in zip(needed, known)]
    state, count = values[start:], 0
    with jax.enable_x64(), jax.ensure_compile_time_eval():
        while bool(_evaluate(test, [*values[:split], *state], test_equations)[0]):
            count += 1
            if count > limit:
                break
            state = _evaluate(step, [*values[split:start], *state], step_equations)
    return count


def _transfers(jaxpr: Any) -> bool:
    # Whether the function transfers a value to an explicit device, in the Jaxpr or in a nested
    # body. A function that computes on a GPU and returns ``jax.device_put(y, cpu)`` has its
    # output on the CPU, even though its ``platform_index`` branches selected the GPU's.
    from .jaxpr import _CALLS

    for equation in jaxpr.eqns:
        name = equation.primitive.name
        targets = equation.params["devices"] if name == "device_put" else ()
        if any(target is not None for target in targets):
            return True
        bodies = [call_body(equation).jaxpr] if name in _CALLS else [
            getattr(held, "jaxpr", held) for value in equation.params.values()
            for held in (value if isinstance(value, (tuple, list)) else (value,))]
        if any(hasattr(body, "eqns") and _transfers(body) for body in bodies):
            return True
    return False


def _platform(values: list[Any]) -> str:
    # The platform of the devices' client, as the lowering reads it. ``device.platform`` is
    # ``gpu`` on both CUDA and ROCm, and ``canonicalize_platform`` resolves ``gpu`` to the first
    # registered GPU backend, not necessarily the device's.
    platforms = {getattr(device.client, "_raw_platform", device.client.platform) for value in values
                 if hasattr(value, "devices") for device in value.devices()}
    return ",".join(sorted(platforms)) if platforms else "unknown"


def references(function: Callable[..., Any], *examples: Any) -> dict[str, Any]:
    """The reference outputs of ``function(*examples)``, with how they were computed.

    ``reference_outputs`` holds the bit representations of the outputs and ``jaxlib_version`` the
    version of jaxlib. ``reference_platform`` is the platform of the devices that computed the
    outputs, under the name that a ``platform_index`` compares with its branches' names: ``"cpu"``
    for XLA's CPU backend and ``"cuda"`` or ``"rocm"`` for a GPU. It is ``"unknown"`` when no
    output is on a device or the function transfers a value with ``jax.device_put``;
    ``Capture.check`` does not run or compare such a document. When ``jax.jit`` compiles any part
    of the function, or the function contains a ``cond``, ``scan`` or ``while`` loop, which XLA
    compiles as a whole, the result also holds ``eager_reference_outputs``: the outputs of
    ``evaluate``, computed one primitive at a time without ``jax.jit``'s rewrites, and the
    platforms of those outputs are included in ``reference_platform``. Merge the result into the
    document that ``export`` writes for the same function and examples.

    The examples and the output leaves are taken as JAX arrays (``canonical``), so a NumPy float64
    leaf is the float32 value the trace computes when 64-bit mode is off. An output whose element
    type or shape differs from its traced output's is rejected with ``Unsupported``.

    JAX's pytrees sort the keys of a dictionary, so ``canonical`` and the trace see a dictionary
    argument in key order. When an argument holds a dictionary whose insertion order differs, the
    function is also called on the arguments in their original order, and a function whose result
    depends on that order is rejected with ``Unsupported``: its trace computes something else than
    the call it was captured from.
    """
    from .jaxpr import canonical

    arguments = list(examples)
    examples = canonical(examples)
    result = function(*examples)
    check_dictionary_order(function, arguments, result)
    return reference_outputs(jax.make_jaxpr(function)(*examples), examples, result)


def check_dictionary_order(function: Any, arguments: list[Any], result: Any,
                           leaf: Callable[[Any], Any] | None = None) -> None:
    """Reject ``function`` with ``Unsupported`` when ``arguments`` hold a dictionary that JAX's
    pytrees sort (a ``dict`` or a ``defaultdict``, in any pytree container) whose insertion order
    is not its sorted key order, and ``function`` called on them in their insertion order gives
    other output words than ``result``, its output on the arguments as the pytrees order them,
    which is what a trace computes. ``leaf`` maps each leaf for that call (default: ``jnp.asarray``,
    as ``canonical`` does). ``references`` and the JAX path of ``torchlean.verify`` and
    ``torchlean.export`` call it before they record a trace."""
    import jax.numpy as jnp
    from .jaxpr import Unsupported, canonical, encode

    if not any(_reorders(value) for value in arguments):
        return
    convert = leaf or jnp.asarray
    ordered = [_in_order(value, convert) for value in arguments]
    original = canonical(jax.tree.leaves(function(*ordered)))
    if [encode(v) for v in original] != [encode(v) for v in canonical(jax.tree.leaves(result))]:
        raise Unsupported("the function depends on the insertion order of a dictionary "
                          "argument, which JAX's pytrees sort, so its trace computes a "
                          "different result")


def _sorted_by_pytrees(value: Any) -> bool:
    """Whether JAX's pytrees flatten ``value`` in sorted key order: a ``dict`` or a
    ``defaultdict`` (an ``OrderedDict`` keeps its order)."""
    return type(value) in (dict, collections.defaultdict)


def _children(value: Any) -> tuple[list[Any], Any] | None:
    """The children of a pytree node and its tree definition, or ``None`` at a leaf."""
    children, definition = jax.tree_util.tree_flatten(value, is_leaf=lambda x: x is not value)
    if definition.num_nodes == 1 and definition.num_leaves == 1:
        return None
    return children, definition


def _in_order(value: Any, leaf: Callable[[Any], Any]) -> Any:
    """``value`` with ``leaf`` applied to every leaf, each dictionary that the pytrees sort kept in
    its insertion order, and every other container rebuilt by its pytree definition."""
    if _sorted_by_pytrees(value):
        items = {key: _in_order(item, leaf) for key, item in value.items()}
        if type(value) is dict:
            return items
        return collections.defaultdict(value.default_factory, items)
    node = _children(value)
    if node is None:
        return leaf(value)
    children, definition = node
    return jax.tree_util.tree_unflatten(definition, [_in_order(c, leaf) for c in children])


def _reorders(value: Any) -> bool:
    """Whether ``value`` holds, in any pytree container, a dictionary that the pytrees sort whose
    insertion order is not its sorted key order."""
    if _sorted_by_pytrees(value):
        keys = list(value)
        try:
            unsorted = keys != sorted(keys)
        except TypeError:
            unsorted = True
        return unsorted or any(_reorders(item) for item in value.values())
    node = _children(value)
    return node is not None and any(_reorders(child) for child in node[0])


def reference_outputs(closed: Any, examples: list[Any], result: Any) -> dict[str, Any]:
    """Record the frontend result and, for compiled regions, replay the same captured Jaxpr."""
    import jaxlib

    from .jaxpr import Unsupported, _dtype, _shape, canonical, encode

    outputs = canonical(jax.tree.leaves(result))
    traced = closed.jaxpr.outvars
    if len(outputs) != len(traced):
        raise Unsupported(f"the function returns {len(outputs)} tensors, its trace {len(traced)}")
    for i, (value, var) in enumerate(zip(outputs, traced)):
        if _dtype(value) != _dtype(var.aval) or _shape(value) != _shape(var.aval):
            raise Unsupported(f"reference output {i} is {_dtype(value)} {_shape(value)}, "
                              f"the traced output is {_dtype(var.aval)} {_shape(var.aval)}")
    record: dict[str, Any] = dict(reference_outputs=[encode(value) for value in outputs],
                                  jaxlib_version=jaxlib.__version__)
    computed = list(outputs)
    if _calls_jit(closed.jaxpr):
        eager = canonical(evaluate(closed, *examples))
        record["eager_reference_outputs"] = [encode(value) for value in eager]
        computed += eager
    record["reference_platform"] = "unknown" if _transfers(closed.jaxpr) else _platform(computed)
    return record
