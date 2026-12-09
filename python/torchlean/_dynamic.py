"""Make static the sizes and numbers that a torch.export program reads from its data at run time.

torch.export writes a size known only at run time, the count of the nonzero entries of a tensor
(`nonzero`, `masked_select`, an index by a Boolean mask) or an integer that `.item()` reads and the
program uses as a size, as an unbacked symbol: the node computing it binds it
(`node.meta['unbacked_bindings']`), it has a range (`shape_env.var_to_range`, from the tensor's
number of entries or the program's `torch._check` calls), and each condition on it that
torch.export leaves to the run is an `aten._assert_scalar` of the program. A number that `.item()`
reads and the program uses only as a number is a symbol too (PyTorch 2.13).

Lean's blocks have fixed shapes, so `rewrite` turns the graph into one without symbols, which the
capture then lowers like any other:

* A number read by `.item()` is its tensor reshaped to `[]`, detached, and converted to the type of
  the Python number, binary64 for a float, int64 for an integer and Boolean for a Boolean, and the
  Python arithmetic on it is arithmetic on that tensor, in that type, as Python computes it. A
  division or remainder by zero fails with Python's message (`checked`). So do an integer result
  outside int64, where Python's integers are exact and int64 wraps, and an integer that is not a
  binary64 number in a true division of integers or a comparison with a float, which Python
  computes exactly and ATen after rounding the integer to binary64.
* A size is the index of a `select`, which `_hop` reads as Lean's `Flow.cond`: its branch `k` is
  the rest of the graph, the nodes that read the size (`_held`), specialized to the value
  `lo + k`, for every value of the range `[lo, hi]`. A branch has fixed shapes: the operators that
  produce the size compute their result at that count (`_counted`) from existing operators, and
  the branch's conditions on the size are folded. The index is the count of nonzero entries, or
  the integer, minus `lo`, after the conditions that bound it, which run as `checked` steps
  (Lean's `Program.Step.assert`) with torch.export's messages. A size without bounds, or more
  than `BRANCHES` branches in a capture, is rejected.
* A condition left to the run, on a number or false at a branch's count, gates the graph's first
  result (`checked`), so that the program fails with torch.export's message where it fails.
"""

from __future__ import annotations

import operator

import sympy
import torch
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils import _pytree

from ._fx import _is_op

# The most branches that the sizes of one capture give, over all of its graphs.
BRANCHES = 1 << 10
_MADE = [0]

_ITEMS = ('aten.item.default', 'aten._local_scalar_dense.default')
_COUNTS = ('aten.nonzero.default', 'aten.masked_select.default', 'aten.index.Tensor')
_ASSERT = ('aten._assert_scalar.default',)
_CONSTRAINTS = ('aten.sym_constrain_range_for_size.default', 'aten.sym_constrain_range.default')
_SYMBOLS = (torch.SymInt, torch.SymFloat, torch.SymBool)
# The comparison of a bound `symbol R c` and whether it holds on all of `[a, b]`.
_BOUNDS = {sympy.GreaterThan: ('ge', lambda a, b, c: a >= c),
           sympy.StrictGreaterThan: ('gt', lambda a, b, c: a > c),
           sympy.LessThan: ('le', lambda a, b, c: b <= c),
           sympy.StrictLessThan: ('lt', lambda a, b, c: b < c),
           sympy.Equality: ('eq', lambda a, b, c: a == b == c),
           sympy.Unequality: ('ne', lambda a, b, c: not a <= c <= b)}
_aten = torch.ops.aten


def select(index, branches, operands):
    """The target of a `select` node: the results of the graph `branches[index]` at `operands`,
    an index outside the branches selecting the last one, as Lean's `Flow.cond`. The capture
    reads it (`_hop`); it is never run."""
    raise NotImplementedError('a select is read by the TorchLean capture, not run')


def checked(holds, value, message):
    """The target of a run-time check: `value` where the Boolean scalar `holds` is true, and a
    failure with `message` where it is false, as Lean's `Program.Step.assert`. The capture reads
    it; it is never run."""
    raise NotImplementedError('a check is read by the TorchLean capture, not run')


def _value(node):
    return node.meta.get('val') if isinstance(node, torch.fx.Node) else node


def _call(graph, mode, target, *args, **kwargs):
    # A new node of `graph` that calls `target`, with its value metadata computed from its
    # operands' values.
    node = graph.call_function(target, args, kwargs)
    if target is checked:
        node.meta['val'] = _value(args[1])
        return node
    values, keywords = torch.fx.node.map_arg((args, kwargs), _value)
    with mode:
        node.meta['val'] = target(*values, **keywords)
    return node


def _python_dtype(value):
    # The dtype that holds a Python number of the type of `value` (`_numbers`).
    if isinstance(value, torch.SymFloat):
        return torch.float64
    return torch.bool if isinstance(value, torch.SymBool) else torch.int64


def _symbols(value):
    return set().union(*(free_unbacked_symbols(leaf) for leaf in _pytree.tree_leaves(value)
                         if isinstance(leaf, (torch.Tensor, *_SYMBOLS))))


def _sizes(graph):
    # The symbols of the shapes of the graph's tensors.
    return set().union(*(free_unbacked_symbols(leaf) for node in graph.nodes
                         for leaf in _pytree.tree_leaves(node.meta.get('val'))
                         if isinstance(leaf, torch.Tensor)))


def _numbers(graph, sizes, mode):
    # Replace each `.item()` that is not used as a size by its tensor reshaped to [] and
    # converted to the type of its Python number, and every symbolic number computed from one by
    # a scalar tensor of its type, which the capture lowers as tensor arithmetic.
    numbers, made = set(), set()
    for node in list(graph.nodes):
        bound = set(node.meta.get('unbacked_bindings', ()))
        if not _is_op(node, _ITEMS) or bound & sizes:
            continue
        numbers |= bound
        with graph.inserting_before(node):
            shaped = _call(graph, mode, _aten.reshape.default, node.args[0], [])
            if _value(shaped).dtype.is_floating_point:
                # The Python number has no gradient edge to the tensor it was read from.
                shaped = _call(graph, mode, _aten.detach.default, shaped)
            number = _call(graph, mode, _aten._to_copy.default, shaped,
                           dtype=_python_dtype(node.meta['val']))
        node.replace_all_uses_with(number)
        graph.erase_node(node)
        made.add(number)
    for node in list(graph.nodes):
        value = node.meta.get('val')
        if isinstance(value, _SYMBOLS) and free_unbacked_symbols(value) & numbers:
            made.add(_arithmetic(graph, mode, node))
        elif node.op == 'call_function' and isinstance(node.target, torch._ops.OpOverload):
            schema = node.target._schema.arguments
            for position, source in enumerate(node.args):
                if position < len(schema) and source in made and \
                        not str(schema[position].type).startswith('Tensor'):
                    raise NotImplementedError(f'{node.target}: a number read by .item() as an '
                                              'argument that is not a tensor is not imported')


# Python's arithmetic on numbers as ATen's on scalar tensors of their types (`_python_dtype`):
# int64 and binary64 promote as int and float do, true division is in binary64, floor division
# and the remainder of ATen's floor rounding are Python's, & and | are bitwise, as Python's, and a
# division or remainder fails at a zero divisor, as Python's (`_DIVISIONS`). An int64 result that
# wraps (`_WRAPPING`, `_within`) and an integer that ATen rounds to binary64 where Python reads it
# exactly (`_exact`) fail.
_ARITHMETIC = {operator.add: _aten.add.Tensor, operator.sub: _aten.sub.Tensor,
               operator.mul: _aten.mul.Tensor, operator.truediv: _aten.div.Tensor,
               operator.mod: _aten.remainder.Tensor, operator.pow: _aten.pow.Tensor_Tensor,
               operator.ge: _aten.ge.Tensor, operator.gt: _aten.gt.Tensor,
               operator.le: _aten.le.Tensor, operator.lt: _aten.lt.Tensor,
               operator.eq: _aten.eq.Tensor, operator.ne: _aten.ne.Tensor,
               operator.and_: _aten.bitwise_and.Tensor, operator.or_: _aten.bitwise_or.Tensor,
               torch.sym_max: _aten.maximum.default, torch.sym_min: _aten.minimum.default}
_UNARY = {operator.neg: _aten.neg.default, operator.abs: _aten.abs.default,
          operator.not_: _aten.logical_not.default, torch.sym_not: _aten.logical_not.default}
_DIVISIONS = (operator.truediv, operator.floordiv, operator.mod)
_COMPARISONS = (operator.ge, operator.gt, operator.le, operator.lt, operator.eq, operator.ne)
# The integer operators whose int64 result can wrap where Python's integer is outside int64.
_WRAPPING = (operator.add, operator.sub, operator.mul, operator.floordiv, operator.pow,
             operator.neg)
# The least int64.
_MIN = -(1 << 63)


def _zero_division(target, first, second):
    # The message of the ZeroDivisionError that Python's `target` raises at a zero divisor, for
    # operands of the dtypes of the scalar tensors `first` and `second`.
    one, zero = (float(n) if _value(x).dtype.is_floating_point else n
                 for x, n in ((first, 1), (second, 0)))
    try:
        target(one, zero)
    except ZeroDivisionError as error:
        return str(error)
    raise AssertionError(f'{target} at a zero divisor does not fail')


def _exact(graph, mode, number):
    # A Boolean scalar node that holds where the int64 scalar tensor `number` is a binary64
    # number: its rounding to binary64 is below 2^63 and converts back to it.
    rounded = _call(graph, mode, _aten._to_copy.default, number, dtype=torch.float64)
    below = _call(graph, mode, _aten.lt.Scalar, rounded, 2.0 ** 63)
    zero = _call(graph, mode, _aten.full.default, [], 0.0, dtype=torch.float64)
    back = _call(graph, mode, _aten._to_copy.default,
                 _call(graph, mode, _aten.where.self, below, rounded, zero), dtype=torch.int64)
    return _call(graph, mode, _aten.bitwise_and.Tensor, below,
                 _call(graph, mode, _aten.eq.Tensor, back, number))


def _within(graph, mode, target, args, result):
    # A Boolean scalar node that holds where `result`, the int64 result of the `_WRAPPING`
    # operator `target` at the int64 scalar tensors `args`, which int64 arithmetic gives modulo
    # 2^64, is Python's integer.
    def call(op, *sources, **kwargs):
        return _call(graph, mode, op, *sources, **kwargs)

    first = args[0]
    if target is operator.neg:
        return call(_aten.ne.Scalar, first, _MIN)
    second = args[1]
    if target is operator.floordiv:
        return call(_aten.bitwise_or.Tensor, call(_aten.ne.Scalar, first, _MIN),
                    call(_aten.ne.Scalar, second, -1))
    if target in (operator.add, operator.sub):
        # A sum overflows where its operands have one sign and it the other, a difference where
        # its operands differ in sign and it has the second's.
        flips = call(_aten.bitwise_xor.Tensor, second if target is operator.add else first,
                     result)
        other = call(_aten.bitwise_xor.Tensor, first, result if target is operator.add else second)
        return call(_aten.ge.Scalar, call(_aten.bitwise_and.Tensor, flips, other), 0)
    if target is operator.mul:
        # A product by a factor other than 0 and -1 is exact where dividing it by the factor gives
        # the other factor back, and one by -1 where the other factor is not -2^63.
        zero = call(_aten.eq.Scalar, first, 0)
        minus = call(_aten.eq.Scalar, first, -1)
        one = call(_aten.full.default, [], 1, dtype=torch.int64)
        factor = call(_aten.where.self, call(_aten.bitwise_or.Tensor, zero, minus), one, first)
        quotient = call(_aten.div.Tensor_mode, result, factor, rounding_mode='trunc')
        return call(_aten.bitwise_or.Tensor, zero,
                    call(_aten.where.self, minus, call(_aten.ne.Scalar, second, _MIN),
                         call(_aten.eq.Tensor, quotient, second)))
    # A power is exact where the binary64 power, within a few roundings of Python's, is below
    # 2^62 in magnitude, or below 3 * 2^62 with the sign of the int64 power: a power from 2^63 to
    # 2^64 in magnitude wraps to the other sign.
    power = call(_aten.pow.Tensor_Tensor,
                 *[call(_aten._to_copy.default, x, dtype=torch.float64) for x in args])
    size = call(_aten.abs.default, power)
    signs = call(_aten.where.self, call(_aten.lt.Scalar, result, 0),
                 call(_aten.lt.Scalar, power, 0), call(_aten.ge.Scalar, power, 0))
    return call(_aten.bitwise_or.Tensor, call(_aten.lt.Scalar, size, 2.0 ** 62),
                call(_aten.bitwise_and.Tensor, call(_aten.lt.Scalar, size, 3.0 * 2.0 ** 62), signs))


def _arithmetic(graph, mode, node):
    # The Python arithmetic `node` on numbers read by `.item()` as ATen arithmetic on scalar
    # tensors, which replaces it: a Python number or symbolic size that it reads is a scalar
    # tensor of its type, and the result, which this gives, one of the type of the node's number.
    dtype = _python_dtype(node.meta['val'])
    with graph.inserting_before(node):
        def tensor(source):
            if isinstance(source, torch.fx.Node) and \
                    isinstance(_value(source), torch.Tensor):
                return source
            kind = _python_dtype(_value(source)) if isinstance(_value(source), _SYMBOLS) else \
                torch.bool if isinstance(source, bool) else \
                torch.int64 if isinstance(source, int) else torch.float64
            return _call(graph, mode, _aten.full.default, [], source, dtype=kind)

        def to(source, kind):
            return source if _value(source).dtype == kind else \
                _call(graph, mode, _aten._to_copy.default, source, dtype=kind)

        if node.kwargs:
            raise NotImplementedError(f'{node.target} of a number read by .item() with keywords')
        target, args = node.target, [tensor(source) for source in node.args]
        kinds = [_value(source).dtype for source in args]
        # The integers that Python divides or compares exactly and ATen after rounding them to
        # binary64: the int64 operands of a true division without a float or of a comparison with
        # one, other than constants that binary64 holds, and the integer of a comparison operand
        # that is its `sym_float`, which torch.export writes for a comparison with a float.
        rounded = [x for x, source, kind in zip(args, node.args, kinds) if kind == torch.int64 and
                   (isinstance(source, torch.fx.Node) or float(source) != source)] \
            if target is operator.truediv and torch.float64 not in kinds or \
            target in _COMPARISONS and torch.float64 in kinds else []
        if target in _COMPARISONS:
            rounded += [x.meta['torchlean_integer'] for x in args if 'torchlean_integer' in x.meta]
        if target in _UNARY and len(args) == 1:
            result = _call(graph, mode, _UNARY[target], *args)
        elif target in (torch.sym_float, torch.sym_int, torch.sym_ite) or \
                target is operator.floordiv or target in _ARITHMETIC and len(args) == 2:
            message = _zero_division(target, *args) if target in _DIVISIONS else None
            if target is operator.truediv:
                args = [to(source, torch.float64) for source in args]
            if target is torch.sym_ite:
                result = _call(graph, mode, _aten.where.self, *args)
            elif target is operator.floordiv:
                result = _call(graph, mode, _aten.div.Tensor_mode, *args, rounding_mode='floor')
            elif target in (torch.sym_float, torch.sym_int):
                result = args[0]
            else:
                result = _call(graph, mode, _ARITHMETIC[target], *args)
            if message is not None:
                holds = _call(graph, mode, _aten.ne.Scalar, args[1], 0)
                result = _call(graph, mode, checked, holds, result, message)
        else:
            raise NotImplementedError(f'{node.target} of a number read by .item() is not '
                                      'imported')
        if target in _WRAPPING and dtype == torch.int64 and _value(result).dtype == torch.int64:
            holds = _within(graph, mode, target, args, result)
            result = _call(graph, mode, checked, holds, result,
                           f'{target.__name__}: the integer result is outside int64, which holds '
                           'the integers read by .item()')
        for number in rounded:
            verb = 'divides' if target is operator.truediv else 'compares'
            result = _call(graph, mode, checked, _exact(graph, mode, number), result,
                           f'{target.__name__}: an integer operand is not a binary64 number, and '
                           f'Python {verb} it exactly')
        result = to(result, dtype)
        if target is torch.sym_float and kinds[0] == torch.int64:
            result.meta['torchlean_integer'] = args[0]
    node.replace_all_uses_with(result)
    graph.erase_node(node)
    return result


def _held(graph, binding):
    # The nodes of a branch of the size that `binding` binds, in order: `binding`, every node that
    # reads one of them, and every node with a symbol that one of them reads, so that a branch
    # reads no symbolic value of the graph; then the output.
    held, order = {binding}, list(graph.nodes)
    grown = True
    while grown:
        grown = False
        for node in order:
            if node not in held and node.op != 'output' and \
                    any(source in held for source in node.all_input_nodes):
                held.add(node)
                grown = True
        for node in list(held):
            for source in node.all_input_nodes:
                if source not in held and source.op != 'get_attr' and _symbols(_value(source)):
                    held.add(source)
                    grown = True
    return [node for node in order if node in held or node.op == 'output']


def _at(value, sub, mode):
    # The value `value` of a node with the symbols of `sub` replaced by their values.
    if isinstance(value, _SYMBOLS):
        expr = value.node.expr.xreplace(sub)
        if expr == value.node.expr:
            return value
        if expr.free_symbols:
            raise NotImplementedError('a number of two run-time sizes')
        kind = type(value)
        return bool(expr) if kind is torch.SymBool else int(expr) if kind is torch.SymInt \
            else float(expr)
    if isinstance(value, torch.Tensor):
        if not free_unbacked_symbols(value) & set(sub):
            return value
        def size(extent):
            extent = _at(extent, sub, mode)
            if not isinstance(extent, int):
                raise NotImplementedError('a shape of two run-time sizes')
            return extent
        with mode:
            return torch.empty_strided([size(n) for n in value.shape],
                                       [size(n) for n in value.stride()],
                                       dtype=value.dtype, device=value.device)
    if isinstance(value, (tuple, list)):
        return type(value)(_at(part, sub, mode) for part in value)
    return value


def _nonzero(graph, mode, mask):
    # The rows of `nonzero(mask)` for the Boolean `mask` of `n` entries, at every count: an int64
    # matrix of `n + 1` rows into which each nonzero entry's coordinates are scattered at the
    # number of nonzero entries before it and every other entry's at row `n`, so that its first
    # `count` rows are `nonzero(mask)` where `count` entries are nonzero.
    extents = [int(n) for n in _value(mask).shape]
    if not extents:
        raise NotImplementedError('nonzero of a tensor without axes')
    rank, entries = len(extents), _value(mask).numel()
    flat = _call(graph, mode, _aten.reshape.default, mask, [entries])
    # The running count in binary64, exact below 2^53 entries, as the IR's cumulative sums are of
    # floating-point values.
    ones = _call(graph, mode, _aten._to_copy.default, flat, dtype=torch.float64)
    before = _call(graph, mode, _aten._to_copy.default,
                   _call(graph, mode, _aten.sub.Tensor,
                         _call(graph, mode, _aten.cumsum.default, ones, 0), 1),
                   dtype=torch.int64)
    spare = _call(graph, mode, _aten.full.default, [], entries, dtype=torch.int64)
    rows = _call(graph, mode, _aten.where.self, flat, before, spare)
    index = _call(graph, mode, _aten.expand.default,
                  _call(graph, mode, _aten.reshape.default, rows, [entries, 1]),
                  [entries, rank])
    columns = []
    for axis, extent in enumerate(extents):
        line = _call(graph, mode, _aten.arange.default, extent, dtype=torch.int64)
        if rank > 1:
            line = _call(graph, mode, _aten.expand.default,
                         _call(graph, mode, _aten.reshape.default, line,
                               [extent if k == axis else 1 for k in range(rank)]), extents)
        columns.append(_call(graph, mode, _aten.reshape.default, line, [entries, 1]))
    coordinates = columns[0] if rank == 1 else \
        _call(graph, mode, _aten.cat.default, columns, 1)
    buffer = _call(graph, mode, _aten.full.default, [entries + 1, rank], 0, dtype=torch.int64)
    return _call(graph, mode, _aten.scatter.src, buffer, 0, index, coordinates)


def _mask_at(node):
    # The position of the one Boolean or uint8 mask of the index.Tensor `node`, whose other
    # indices are None, else None.
    masks = [position for position, index in enumerate(node.args[1])
             if index is not None and _value(index).dtype in (torch.bool, torch.uint8)]
    if not masks:
        return None
    if len(masks) > 1 or sum(index is not None for index in node.args[1]) > 1:
        raise NotImplementedError('index.Tensor: a Boolean mask with other index tensors')
    return masks[0]


def _prepared(graph, mode, binding):
    # For the operator `binding` of a count of nonzero entries, the nodes of `graph` that its
    # branches read: its Boolean mask, at the shape of its result's entries, the rows of
    # `_nonzero` of that mask, and for masked_select its source at that shape.
    if _is_op(binding, ('aten.nonzero.default',)):
        source, mask = None, binding.args[0]
    elif _is_op(binding, ('aten.masked_select.default',)):
        source, mask = binding.args
        shape = list(torch.broadcast_shapes(_value(source).shape, _value(mask).shape))
        source, mask = [value if list(_value(value).shape) == shape else
                        _call(graph, mode, _aten.expand.default, value, shape)
                        for value in (source, mask)]
    else:
        source, mask = None, binding.args[1][_mask_at(binding)]
    if _value(mask).dtype != torch.bool:
        mask = _call(graph, mode, _aten.ne.Scalar, mask, 0)
    return [mask, _nonzero(graph, mode, mask)] + ([source] if source is not None else [])


def _counted(graph, mode, node, args, count, rows, source=None):
    # The result of the operator `node` of a count of nonzero entries at `args` where the count
    # is `count`, from the rows `rows` of `_nonzero` and the source `source` of `_prepared`.
    rows = _call(graph, mode, _aten.slice.Tensor, rows, 0, 0, count)
    if _is_op(node, ('aten.nonzero.default',)):
        return rows
    columns = [_call(graph, mode, _aten.select.int, rows, 1, axis)
               for axis in range(_value(rows).shape[1])]
    if _is_op(node, ('aten.masked_select.default',)):
        return _call(graph, mode, _aten.index.Tensor, source, columns)
    position = _mask_at(node)
    indices = list(args[1])
    return _call(graph, mode, _aten.index.Tensor, args[0],
                 indices[:position] + columns + indices[position + 1:])


def _counter(graph, mode, binding, prepared):
    # The run-time value of the size that `binding` binds, an int64 scalar node of `graph`, and
    # the interval that holds every value it can take; a count of nonzero entries is that of the
    # mask of `_prepared`.
    if _is_op(binding, _ITEMS):
        source = _value(binding.args[0])
        if source.dtype.is_floating_point or source.dtype.is_complex:
            raise NotImplementedError('a size read by .item() from a tensor that is not integer')
        shaped = _call(graph, mode, _aten.reshape.default, binding.args[0], [])
        number = _call(graph, mode, _aten._to_copy.default, shaped, dtype=torch.int64)
        if source.dtype == torch.bool:
            return number, (0, 1)
        info = torch.iinfo(source.dtype)
        return number, (info.min, info.max)
    mask = prepared[0]
    # The count in binary64, exact below 2^53 entries, as the IR's sums are of floating-point
    # values.
    ones = _call(graph, mode, _aten._to_copy.default, mask, dtype=torch.float64)
    count = _call(graph, mode, _aten._to_copy.default,
                  _call(graph, mode, _aten.sum.default, ones), dtype=torch.int64)
    return count, (0, _value(mask).numel())


def _bound(node, symbol):
    # The comparison `symbol R c` that the `_assert_scalar` node `node` checks, as (R, c), else
    # None.
    condition = _value(node.args[0])
    if not isinstance(condition, torch.SymBool):
        return None
    expr = condition.node.expr
    if type(expr) not in _BOUNDS or expr.lhs != symbol or not expr.rhs.is_Integer:
        return None
    return type(expr), int(expr.rhs)


def _specialize(graph, mode, binding, symbol):
    # Replace the nodes of `_held(graph, binding)` by a `select` over their branches at each
    # value of the range of `symbol`.
    value = _value(binding)
    environment = value.fake_mode.shape_env if isinstance(value, torch.Tensor) else \
        value.node.shape_env
    span = environment.var_to_range[symbol]
    if not (span.lower.is_integer and span.upper.is_integer):
        raise NotImplementedError(f'{binding.target}: a run-time size without bounds; bound it '
                                  'with torch._check')
    lo, hi = int(span.lower), int(span.upper)
    if not (_is_op(binding, _ITEMS) or _is_op(binding, _COUNTS[:2]) or
            _is_op(binding, _COUNTS[2:]) and _mask_at(binding) is not None) or \
            len(binding.meta['unbacked_bindings']) != 1:
        raise NotImplementedError(f'{binding.target}: a run-time size of this operator is not '
                                  'imported')
    prepared = []
    if not _is_op(binding, _ITEMS):
        with graph.inserting_before(binding):
            prepared = _prepared(graph, mode, binding)
    held = _held(graph, binding)
    output = held[-1]
    # The select returns every result of the graph, in order, so that its results are the
    # program's. No block after it then reads a result whose shape differs between branches,
    # which Lean's `Flow.types` would reject.
    leaves, spec = _pytree.tree_flatten(output.args)
    kept = set(held)
    results = [leaf for leaf in leaves if isinstance(leaf, torch.fx.Node)]
    operands = list(dict.fromkeys([source for node in held[:-1] for source in node.all_input_nodes
                                   if source not in kept and source.op != 'get_attr'] +
                                  [leaf for leaf in results if leaf not in kept] +
                                  prepared[1:]))
    # The graphs of the selects that the branches copy, once in each.
    nested = sum(node.meta.get('torchlean_branches', 0) for node in held)
    made = (hi - lo + 1) * (1 + nested)
    if _MADE[0] + made - nested > BRANCHES:
        raise NotImplementedError(f'{binding.target}: run-time sizes of more than {BRANCHES} '
                                  'graphs in one capture')
    owner = graph.owning_module
    branches = []
    for count in range(lo, hi + 1):
        branches.append(_branch(owner, held[:-1], operands, results, binding, symbol, count,
                                mode, prepared[1:]))
    _MADE[0] += made - nested
    with graph.inserting_before(output):
        number, (a, b) = _counter(graph, mode, binding, prepared)
        # The bounds that torch.export checks, with its messages, where some value of the size
        # fails them, then the range itself where they leave it open.
        for node in held:
            bound = _bound(node, symbol) if _is_op(node, _ASSERT) else None
            if bound is None or _BOUNDS[bound[0]][1](a, b, bound[1]):
                continue
            name, c = _BOUNDS[bound[0]][0], bound[1]
            holds = _call(graph, mode, getattr(_aten, name).Scalar, number, c)
            number = _call(graph, mode, checked, holds, number, str(node.args[1]))
            a, b = (max(a, c + (name == 'gt')), b) if name in ('ge', 'gt') else \
                (a, min(b, c - (name == 'lt'))) if name in ('le', 'lt') else \
                (c, c) if name == 'eq' else (a, b)
        if a < lo or b > hi:
            for name, c in (('ge', lo), ('le', hi)):
                holds = _call(graph, mode, getattr(_aten, name).Scalar, number, c)
                number = _call(graph, mode, checked, holds, number,
                               f'Runtime assertion failed: {symbol} of {binding.name} is outside '
                               f'its range [{lo}, {hi}]')
        index = _call(graph, mode, _aten.sub.Tensor, number, lo) if lo else number
        names = []
        for branch in branches:
            names.append(f'_torchlean_size{_MADE[0]}_{len(names)}')
            owner.register_module(names[-1], branch)
        chosen = graph.call_function(select, (index, tuple(graph.get_attr(name) for name in names),
                                              tuple(operands)))
        chosen.meta['torchlean_branches'] = made
        parts = []
        for position, result in enumerate(results):
            parts.append(graph.call_function(operator.getitem, (chosen, position)))
            if not _symbols(_value(result)):
                parts[-1].meta['val'] = _value(result)
    parts = iter(parts)
    output.args = _pytree.tree_unflatten([next(parts) if isinstance(leaf, torch.fx.Node) else leaf
                                          for leaf in leaves], spec)
    for node in reversed(held[:-1]):
        graph.erase_node(node)


def _branch(owner, held, operands, results, binding, symbol, count, mode, prepared):
    # The graph module of the nodes `held` where `symbol` is `count`: placeholders for
    # `operands`, then copies of the nodes with their values at `count`, a node whose value is
    # then a number replaced by it, a condition that then holds dropped and `binding` given by
    # `_counted` from the operands `prepared` of `_prepared`, and the output `results`.
    sub = {symbol: sympy.Integer(count)}
    graph, root, copies = torch.fx.Graph(), {}, {}
    for operand in operands:
        copies[operand] = graph.placeholder(operand.name)
        copies[operand].meta = dict(operand.meta)

    def read(source):
        if source not in copies:
            # A get_attr of a tensor or of a control-flow graph, read at the count.
            attribute = owner
            for part in str(source.target).split('.'):
                attribute = getattr(attribute, part)
            if isinstance(attribute, torch.fx.GraphModule):
                attribute = _module_at(attribute, sub, mode)
            root[source.target] = attribute
            copies[source] = graph.get_attr(source.target)
            copies[source].meta = dict(source.meta)
        return copies[source]

    for node in held:
        value = _at(node.meta.get('val'), sub, mode)
        args, kwargs = torch.fx.node.map_arg((node.args, node.kwargs), read)
        if isinstance(node.meta.get('val'), _SYMBOLS) and not isinstance(value, _SYMBOLS):
            copies[node] = value
            continue
        if _is_op(node, _ASSERT) and args[0] is True or _is_op(node, _CONSTRAINTS):
            continue
        if node is binding and not _is_op(node, _ITEMS):
            copies[node] = _counted(graph, mode, node, args, count,
                                    *[copies[piece] for piece in prepared])
            continue
        copy = graph.create_node(node.op, node.target, args, kwargs, node.name)
        copy.meta = dict(node.meta, val=value)
        bindings = {key: path for key, path in node.meta.get('unbacked_bindings', {}).items()
                    if key != symbol}
        copy.meta.pop('unbacked_bindings', None)
        if bindings:
            copy.meta['unbacked_bindings'] = bindings
        copies[node] = copy
    graph.output(tuple(copies[result] for result in results))
    return torch.fx.GraphModule(root, graph)


def _module_at(module, sub, mode):
    # A copy of the control-flow graph `module` with the symbols of `sub` at their values.
    graph, root, copies = torch.fx.Graph(), {}, {}
    for node in module.graph.nodes:
        if node.op == 'get_attr':
            attribute = getattr(module, str(node.target))
            root[node.target] = _module_at(attribute, sub, mode) \
                if isinstance(attribute, torch.fx.GraphModule) else attribute
        value = _at(node.meta.get('val'), sub, mode)
        if isinstance(node.meta.get('val'), _SYMBOLS) and not isinstance(value, _SYMBOLS):
            copies[node] = value
            continue
        copy = graph.node_copy(node, lambda source: copies[source])
        copy.meta['val'] = value
        copies[node] = copy
    return torch.fx.GraphModule(root, graph)


def _gate(graph, mode, sizes):
    # Each condition left to the run that reads none of the sizes `sizes` gates the graph's first
    # result; one on a size is the select's (`_specialize`).
    output = next(node for node in graph.nodes if node.op == 'output')
    for node in list(graph.nodes):
        if _is_op(node, _CONSTRAINTS) and not _symbols(_value(node.args[0])) & sizes:
            graph.erase_node(node)
        if not _is_op(node, _ASSERT) or _symbols(_value(node.args[0])) & sizes:
            continue
        holds, message = node.args[0], str(node.args[1])
        graph.erase_node(node)
        if holds is True:
            continue
        leaves, spec = _pytree.tree_flatten(output.args)
        first = next((k for k, leaf in enumerate(leaves) if isinstance(leaf, torch.fx.Node)), None)
        if first is None:
            raise NotImplementedError('a run-time check of a graph without results')
        with graph.inserting_before(output):
            if not isinstance(holds, torch.fx.Node):
                holds = _call(graph, mode, _aten.full.default, [], bool(holds), dtype=torch.bool)
            leaves[first] = _call(graph, mode, checked, holds, leaves[first], message)
        output.args = _pytree.tree_unflatten(leaves, spec)


def rewrite(graph):
    """Rewrite the torch.export graph `graph` in place into one without run-time sizes or
    numbers, as the module docstring describes. A graph without them is left unchanged."""
    from torch._guards import detect_fake_mode

    if not any(node.meta.get('unbacked_bindings') or _is_op(node, _ASSERT + _CONSTRAINTS)
               for node in graph.nodes):
        return
    mode = detect_fake_mode([value for node in graph.nodes
                             for value in _pytree.tree_leaves(node.meta.get('val'))
                             if isinstance(value, torch.Tensor)])
    if mode is None:
        raise NotImplementedError('a run-time size or number without fake values')
    _numbers(graph, _sizes(graph), mode)
    _gate(graph, mode, _sizes(graph))
    while True:
        sizes = _sizes(graph)
        binding = next((node for node in graph.nodes
                        if set(node.meta.get('unbacked_bindings', ())) & sizes), None)
        if binding is None:
            break
        symbol = next(iter(set(binding.meta['unbacked_bindings']) & sizes))
        _specialize(graph, mode, binding, symbol)
    _gate(graph, mode, set())
