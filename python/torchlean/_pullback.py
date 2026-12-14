"""ATen's backward operators, read as the pullbacks of their forward operators.

PyTorch's autograd formulas (torchgen's `derivatives.yaml`, in the torch wheel) give the derivative
of a forward operator F by a call of a backward operator B on F's arguments, its results and the
cotangents of its results. `convolution`'s formula for `input, weight, bias` is
`convolution_backward(grad, input, weight, bias->sym_sizes(), stride, padding, dilation,
transposed, output_padding, groups, grad_input_mask)`. So a captured call of B is that derivative:
the pullback of F at the arguments the formula reads off B's, applied to B's cotangents. One rule
serves every backward operator the file names.

`rewrite(graph)` replaces each call of such a B by a call F' of F and one `pullback` node per
result of B that the graph reads. F''s arguments are those the formula determines:

* an argument of F that the formula passes to B is B's argument there;
* a result of F (`result1`, the means of `native_layer_norm`) must be that result of a call of F in
  the graph, read through aliases and `detach`, or the call itself where F has one Tensor result
  (`sigmoid`), whose other arguments (`eps`) F' takes, and that call's arguments must agree with
  B's. The call may be of F's functional variant (`_native_batch_norm_legit_functional`), which is
  then F', and B may read an argument F writes (running statistics) at a later value of it, a
  result of that or a later functional call;
* a tensor that the formula reads only by its sizes (`bias->sym_sizes()`, `weight.sym_size(0)`)
  or not at all is zero, of those sizes or of B's result at its position, or absent where B has no
  result there and F allows it. An optional one read only by its sizes is absent when the
  formula's output mask (`grad_input_mask`) leaves its own result out, as for a convolution
  without a bias, whose sizes are `[0]`; `Tensor()` in a formula is an absent tensor;
* any other argument the formula leaves open takes F's default, or, for an integer list of fixed
  length (`_adaptive_avg_pool2d`'s `output_size`), the one window of the cotangent's shape at which
  F's result has the cotangent's shape, or, for a number without a default (`threshold`'s
  `value`), 0. B's value cannot depend on an argument it does not read.

A formula argument of another form (an arithmetic expression, a literal B's argument does not
equal) keeps that formula from applying. F''s differentiated tensors are read through
`aten.alias`, so a convolution or a normalization reads them as operands rather than as payload
words. A `pullback` node reads F''s results, its differentiated inputs and the cotangents; the
artifact writes the IR's pullback steps of the steps between them in reverse
(`_artifact._pullbacks`), so the derivative is that of TorchLean's operators, whose rules are the
reference, not ATen's kernels.

ATen's `embedding_dense_backward` is `embedding_backward` at `sparse=False`, which calls it
(Embedding.cpp). Its formula scales and drops rows by `padding_idx` and `scale_grad_by_freq`,
which is not the derivative of `embedding`'s value, so a call with either is rejected.
"""

from __future__ import annotations

import functools
import operator
import re
from pathlib import Path

import torch

from ._fx import _is_getitem, _node_shape, _target_name

# Backward operators that are another backward operator at fixed arguments.
_SPECIALIZED = {'aten.embedding_dense_backward.default': ('aten.embedding_backward.default',
                                                          {'sparse': False})}
# Operators whose result is their first operand's value. `detach` cuts autograd's edge, not the
# value: a joint graph reads a forward call's saved statistics through it.
_ALIASES = ('aten.alias.default', 'aten.clone.default', 'aten.lift_fresh_copy.default',
            'aten.detach.default')


def _versions(value):
    # `value` and the earlier values of the argument it is the new value of, back through calls of
    # functional variants (`_functional`): result j of one past F's results is the new value of
    # F's j-th written argument.
    found = [value]
    while True:
        value = _root(value)
        if not (isinstance(value, torch.fx.Node) and _is_getitem(value) and
                isinstance(value.args[0], torch.fx.Node) and
                isinstance(value.args[0].target, torch._ops.OpOverload)):
            return found
        call, j = value.args
        name = call.target._schema.name.split('::')[-1]
        if not name.endswith('_functional'):
            return found
        base = getattr(torch.ops.aten, name.removesuffix('_functional'), None)
        overload = call.target._overloadname
        if base is None or overload not in base.overloads():
            return found
        schema = getattr(base, overload)._schema
        written = [k for k, a in enumerate(schema.arguments)
                   if a.alias_info is not None and a.alias_info.is_write]
        position = j - len(schema.returns)
        if not 0 <= position < len(written):
            return found
        value = _bound(call, call.target._schema)[schema.arguments[written[position]].name]
        found.append(value)


def _functional(forward):
    # The functional variant torch's functionalization writes for an F that writes to its
    # arguments (`_native_batch_norm_legit_functional` of `_native_batch_norm_legit`): F's
    # arguments, F's results, then the written arguments' new values in order. None for an F that
    # writes nothing or has no such variant.
    if not any(a.alias_info is not None and a.alias_info.is_write
               for a in forward._schema.arguments):
        return None
    packet = getattr(torch.ops.aten, forward._schema.name.split('::')[-1] + '_functional', None)
    overload = forward._overloadname
    return getattr(packet, overload, None) if packet is not None and \
        overload in packet.overloads() else None


def pullback(outputs, inputs, cotangents, input=0):
    """The marker of the pullback that `rewrite` writes: the derivative of the values `outputs`
    by the input `inputs[input]` along `cotangents`, one per output. It is lowered, never run."""
    raise RuntimeError('torchlean: a pullback marker is lowered by the capture, not run')


def kind(node):
    """The internal node of a `pullback` marker."""
    outputs, inputs, cotangents = node.args
    return {'kind': 'custom', 'primitive': 'pullback', 'outputs': len(outputs),
            'inputs': len(inputs), 'input': int(node.kwargs.get('input', 0))}


def _matching(text, start):
    # The index of the bracket that closes the one at `start`.
    depth = 0
    for k in range(start, len(text)):
        if text[k] in '([{':
            depth += 1
        elif text[k] in ')]}':
            depth -= 1
            if depth == 0:
                return k
    raise ValueError(f'unbalanced formula: {text}')


def _split(text):
    # The comma-separated parts of `text` outside brackets.
    parts, depth, start = [], 0, 0
    for k, c in enumerate(text):
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif c == ',' and depth == 0:
            parts.append(text[start:k])
            start = k + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _ternary(text):
    # (condition, then, else) of a conditional expression outside brackets, or None.
    depth, question, nested = 0, None, 0
    for k, c in enumerate(text):
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif depth == 0 and c == '?':
            if question is None:
                question = k
            else:
                nested += 1
        elif depth == 0 and c == ':' and question is not None and \
                text[k - 1] != ':' and text[k + 1:k + 2] != ':':
            if nested == 0:
                return text[:question].strip(), text[question + 1:k].strip(), \
                    text[k + 1:].strip()
            nested -= 1
    return None


def _expression(text, names):
    """What a formula's argument of B reads: ('cotangent', k), ('argument', name), ('result', k),
    ('sizes', name), ('size', name, k), ('mask',), ('literal', value) or ('opaque', text)."""
    text = re.sub(r'/\*.*?\*/', '', text).strip()
    split = _ternary(text)
    if split is not None:
        condition, yes, no = split
        if re.fullmatch(r'grads?(\[\d+\])?\.defined\(\)', condition):
            return _expression(yes, names)
        chosen = _expression(yes, names)
        return chosen if chosen == _expression(no, names) else ('opaque', text)
    while text.startswith('(') and _matching(text, 0) == len(text) - 1:
        text = text[1:-1].strip()
    # x.contiguous(format) is x.
    for found in re.finditer(r'\.contiguous\(', text):
        prefix = text[:found.start()]
        if sum(prefix.count(c) for c in '([{') == sum(prefix.count(c) for c in ')]}') and \
                _matching(text, found.end() - 1) == len(text) - 1:
            return _expression(prefix, names)
    if text == 'grad':
        return ('cotangent', 0)
    if text == 'grad_input_mask':
        return ('mask',)
    if text in names:
        return ('argument', text)
    if match := re.fullmatch(r'grads\[(\d+)\]', text):
        return ('cotangent', int(match[1]))
    if match := re.fullmatch(r'result(\d*)', text):
        return ('result', int(match[1] or 0))
    if (match := re.fullmatch(r'(\w+)(?:->|\.)sym_sizes\(\)', text)) and match[1] in names:
        return ('sizes', match[1])
    if (match := re.fullmatch(r'(\w+)(?:->|\.)sym_size\((\d+)\)', text)) and match[1] in names:
        return ('size', match[1], int(match[2]))
    if text in ('true', 'false'):
        return ('literal', text == 'true')
    if text == 'Tensor()':
        # An undefined tensor: B's optional tensor argument is absent.
        return ('literal', None)
    if re.fullmatch(r'-?\d+', text):
        return ('literal', int(text))
    if match := re.fullmatch(r'\{\{([-\d,\s]*)\}\}', text):
        return ('literal', [int(v) for v in _split(match[1])])
    return ('opaque', text)


def _values(text):
    # The expressions a formula's value is, through its conditionals, whose branches give one
    # value computed two ways or an undefined one.
    text = re.sub(r'/\*.*?\*/', '', text).strip()
    while text.startswith('(') and _matching(text, 0) == len(text) - 1:
        text = text[1:-1].strip()
    split = _ternary(text)
    return [text] if split is None else _values(split[1]) + _values(split[2])


def _calls(formula):
    # (operator name, argument texts) of each value of a formula that is one call of an ATen
    # operator, `at::` or not, whose name without `_symint` has a default overload.
    found = []
    for value in _values(formula):
        match = re.match(r'(?:at::)?([A-Za-z_]\w*)\s*\(', value)
        if match is None or _matching(value, match.end() - 1) != len(value) - 1:
            continue
        name = match[1].removesuffix('_symint')
        packet = getattr(torch.ops.aten, name, None)
        if packet is not None and 'default' in packet.overloads():
            found.append((name, _split(value[match.end():-1])))
    return found


@functools.cache
def formulas():
    """{backward operator: [(forward overload, differentiated names, argument expressions)]} of
    `derivatives.yaml`, in the file's order."""
    import torchgen
    import yaml

    path = Path(torchgen.__file__).parent / 'packaged' / 'autograd' / 'derivatives.yaml'
    with open(path) as source:
        entries = yaml.load(source, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    found = {}
    for entry in entries:
        name, _, overload = entry['name'].split('(', 1)[0].partition('.')
        packet = getattr(torch.ops.aten, name, None)
        if packet is None or (overload or 'default') not in packet.overloads():
            continue
        forward = getattr(packet, overload or 'default')
        names = {argument.name for argument in forward._schema.arguments}
        for key, formula in entry.items():
            if not isinstance(formula, str) or key in ('name', 'output_differentiability') or \
                    key.startswith('result'):
                continue
            differentiated = [part.strip() for part in key.split(',')]
            if not all(part in names for part in differentiated):
                continue
            for callee, arguments in _calls(formula):
                found.setdefault(f'aten.{callee}.default', []).append(
                    (forward, differentiated, [_expression(a, names) for a in arguments]))
    return found


def _root(value):
    # A value read through aliases.
    while isinstance(value, torch.fx.Node) and value.op == 'call_function' and \
            _target_name(value.target) in _ALIASES:
        value = value.args[0]
    return value


def _same(a, b):
    if isinstance(a, torch.fx.Node) or isinstance(b, torch.fx.Node):
        return _root(a) is _root(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def _overload(name):
    # The ATen overload `aten.<operator>.<overload>`.
    _, packet, overload = name.split('.')
    return getattr(getattr(torch.ops.aten, packet), overload)


def _bound(node, schema):
    # {argument: value} of a call of the schema, defaults included.
    values = {}
    for k, argument in enumerate(schema.arguments):
        if k < len(node.args) and not argument.kwarg_only:
            values[argument.name] = node.args[k]
        elif argument.name in node.kwargs:
            values[argument.name] = node.kwargs[argument.name]
        elif argument.has_default_value():
            values[argument.name] = argument.default_value
        else:
            raise NotImplementedError(f'{_target_name(node.target)}: no argument {argument.name}')
    return values


def _value(node):
    return node.meta.get('val', node.meta.get('tensor_meta'))


class _Zeros:
    # A zero tensor of a shape and dtype that F' reads, made by `_forward`.
    def __init__(self, shape, dtype):
        self.shape, self.dtype = [int(n) for n in shape], dtype


class _Windows:
    # An integer list the formula leaves open: one of `choices`.
    def __init__(self, choices):
        self.choices = choices


def _fake(target, args, kwargs):
    # The value of `target` at fake tensors of its operands' shapes and dtypes.
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils import _pytree

    with FakeTensorMode():
        def fake(leaf):
            if isinstance(leaf, torch.fx.Node):
                value = _value(leaf)
                return torch.empty([int(n) for n in value.shape], dtype=value.dtype)
            if isinstance(leaf, _Zeros):
                return torch.zeros(leaf.shape, dtype=leaf.dtype)
            return leaf
        args, kwargs = _pytree.tree_map(fake, (args, kwargs))
        return target(*args, **kwargs)


def _results(value):
    return list(value) if isinstance(value, (tuple, list)) else [value]


def _is_tensor(argument):
    held = argument.type
    if isinstance(held, torch.OptionalType):
        held = held.getElementType()
    return isinstance(held, torch.TensorType)


def _call(schema, values):
    # The positional and keyword arguments of a call of the schema.
    return (tuple(values[a.name] for a in schema.arguments if not a.kwarg_only),
            {a.name: values[a.name] for a in schema.arguments if a.kwarg_only})


def _resolve(names, outputs, bound, forward, differentiated, expressions):
    """F's arguments and the cotangent of each result of F for a call of B with the arguments
    `names` bound to `bound` and the results `outputs`, None where a literal of the formula
    differs, or the reason the formula does not apply."""
    if len(expressions) > len(names):
        return f'its formula passes {len(expressions)} arguments'
    arguments, cotangents, results, sizes, size, mask = {}, {}, {}, {}, [], None
    for name, expression in zip(names, expressions):
        given, tag = bound[name], expression[0]
        if tag == 'opaque':
            return f'its formula passes {expression[1]}'
        if tag == 'literal' and not _same(given, expression[1]):
            return None
        if tag == 'cotangent':
            cotangents[expression[1]] = given
        elif tag == 'argument':
            if expression[1] in arguments and not _same(arguments[expression[1]], given):
                return f'its arguments give {expression[1]} two values'
            arguments[expression[1]] = given
        elif tag == 'result':
            results[expression[1]] = given
        elif tag == 'sizes':
            sizes[expression[1]] = given
        elif tag == 'size':
            size.append((expression[1], expression[2], given))
        elif tag == 'mask':
            mask = given
    if not cotangents or not all(isinstance(c, torch.fx.Node) for c in cotangents.values()):
        return 'its cotangents are not tensors'
    schema = forward._schema
    if results:
        # The result of a call of an F with one Tensor result is the call, and result k of any
        # other F's call is getitem(call, k), read through aliases. The call may be of F's
        # functional variant, which then is F': its results start with F's.
        single = len(schema.returns) == 1 and isinstance(schema.returns[0].type, torch.TensorType)
        functional = _functional(forward)
        calls = set()
        for k, given in results.items():
            given = _root(given)
            call = given if single and k == 0 else given.args[0] if \
                isinstance(given, torch.fx.Node) and _is_getitem(given) and given.args[1] == k \
                else None
            if not (isinstance(call, torch.fx.Node) and call.target in (forward, functional)):
                return f'its result {k} is not result {k} of a call of {forward}'
            calls.add(call)
        if len(calls) != 1:
            return f'its results are those of several calls of {forward}'
        call = calls.pop()
        forward = call.target
        call = _bound(call, forward._schema)
        for name, given in arguments.items():
            # B may read an argument that F writes (batch norm's running statistics) at a later
            # value of it, a result of this or a later call of a functional variant.
            if not any(_same(value, call[name]) for value in _versions(given)):
                return f'its {name} is not that of the call of {forward} whose results it reads'
            arguments[name] = call[name]
        arguments = {**call, **arguments}
        schema = forward._schema
    dtype = _value(cotangents[min(cotangents)]).dtype
    for argument in schema.arguments:
        name = argument.name
        if name in arguments:
            continue
        if _is_tensor(argument):
            at = differentiated.index(name) if name in differentiated else None
            if name in sizes and isinstance(argument.type, torch.OptionalType) and \
                    mask is not None and at is not None and at < len(mask) and not mask[at]:
                # Read by its sizes only and its own derivative masked out: B's value does not
                # depend on it, and it may be absent (the sizes `[0]` of a convolution without
                # a bias), so F' takes none.
                shape = None
            elif name in sizes:
                shape = sizes[name]
            elif at is not None and at < len(outputs) and outputs[at] is not None:
                shape = list(outputs[at].shape)
            else:
                shape = None
            if shape is not None:
                arguments[name] = _Zeros(shape, dtype)
            elif isinstance(argument.type, torch.OptionalType):
                arguments[name] = None
            else:
                return f'its formula leaves the tensor {name} open'
        elif argument.has_default_value():
            arguments[name] = argument.default_value
        elif getattr(argument, 'N', None) and 0 in cotangents:
            extents, count = _node_shape(cotangents[0]), int(argument.N)
            arguments[name] = _Windows([extents[k:k + count]
                                        for k in range(len(extents) - count + 1)])
        elif isinstance(argument.type, torch.NumberType):
            # A number without a default (threshold's `value`, which threshold_backward does not
            # read): B's value does not depend on it, so F' takes 0.
            arguments[name] = 0
        else:
            return f'its formula leaves {name} open'
    for name, k, given in size:
        held = arguments.get(name)
        extents = held.shape if isinstance(held, _Zeros) else \
            _node_shape(held) if isinstance(held, torch.fx.Node) else None
        if extents is None or len(extents) <= k or extents[k] != given:
            return f'its size {given} is not extent {k} of {name}'
    return arguments, cotangents, forward


def _fits(forward, values, cotangents):
    # Whether F at `values` gives results of the cotangents' shapes and dtypes.
    try:
        results = _results(_fake(forward, *_call(forward._schema, values)))
    except Exception:
        return False
    return all(k < len(results) and list(results[k].shape) == _node_shape(c) and
               results[k].dtype == _value(c).dtype for k, c in cotangents.items())


def _chosen(name, forward, arguments, cotangents):
    # F's arguments with each open integer list the one of its windows that fits.
    values = dict(arguments)
    for key, held in arguments.items():
        if isinstance(held, _Windows):
            fits = []
            for window in held.choices:
                window = [int(n) for n in window]
                if _fits(forward, {**values, key: window}, cotangents) and window not in fits:
                    fits.append(window)
            if len(fits) != 1:
                raise NotImplementedError(f'{name}: no one {key} gives F the shape of the '
                                          'cotangent')
            values[key] = fits[0]
    if not _fits(forward, values, cotangents):
        raise NotImplementedError(f"{name}: {forward} at its arguments does not give the "
                                  "cotangents' shapes")
    return values


def _replace(graph, node):
    # Replace the call `node` of a backward operator by F' and pullback markers.
    name = _target_name(node.target)
    callee, fixed = _SPECIALIZED.get(name, (name, {}))
    schema = _overload(callee)._schema
    names = [argument.name for argument in schema.arguments]
    bound = {**dict(zip(names, _bound(node, node.target._schema).values())), **fixed}
    if callee == 'aten.embedding_backward.default' and (bound['padding_idx'] >= 0 or
                                                        bound['scale_grad_by_freq']):
        raise NotImplementedError(f'{name} with a padding_idx or scale_grad_by_freq: its '
                                  "formula is not the derivative of embedding's value")
    outputs, reasons = _results(_value(node)), []
    for forward, differentiated, expressions in formulas().get(callee, []):
        resolved = _resolve(names, outputs, bound, forward, differentiated, expressions)
        if isinstance(resolved, tuple):
            break
        if resolved is not None:
            reasons.append(f'as the derivative of {forward}, {resolved}')
    else:
        raise NotImplementedError(f'{name} is not imported: ' +
                                  ('; '.join(reasons) or 'no formula of derivatives.yaml applies'))
    arguments, cotangents, forward = resolved
    values = _chosen(name, forward, arguments, cotangents)
    with graph.inserting_before(node):
        inputs = []
        for key, held in list(values.items()):
            if isinstance(held, _Zeros):
                zeros = graph.call_function(torch.ops.aten.zeros.default, (held.shape,),
                                            {'dtype': held.dtype, 'device': torch.device('cpu')})
                zeros.meta['val'] = _fake(torch.ops.aten.zeros.default, zeros.args, zeros.kwargs)
                values[key] = zeros
        for wrt in differentiated:
            if isinstance(values[wrt], torch.fx.Node):
                alias = graph.call_function(torch.ops.aten.alias.default, (values[wrt],))
                alias.meta['val'] = _value(values[wrt])
                values[wrt] = alias
                inputs.append(wrt)
        if len({_root(values[wrt]) for wrt in inputs}) != len(inputs):
            raise NotImplementedError(f'{name}: two differentiated inputs are one value')
        args, kwargs = _call(forward._schema, values)
        value = graph.call_function(forward, args, kwargs)
        value.meta['val'] = _fake(forward, args, kwargs)
        order = sorted(cotangents)
        results = []
        for k in order:
            if isinstance(value.meta['val'], (tuple, list)):
                result = graph.call_function(operator.getitem, (value, k))
                result.meta['val'] = value.meta['val'][k]
                results.append(result)
            elif k == 0:
                results.append(value)
            else:
                raise NotImplementedError(f'{name}: a cotangent of result {k} of {forward}')
    marks = {}

    def mark(position, before):
        # The pullback node of B's result `position`, the derivative by that input of F.
        wrt = differentiated[position] if position < len(differentiated) else None
        if wrt not in inputs:
            raise NotImplementedError(f'{name}: its result {position} is read, a derivative by '
                                      f'{wrt}, which the call does not take')
        if position not in marks:
            with graph.inserting_before(before):
                marks[position] = graph.call_function(
                    pullback, (tuple(results), tuple(values[w] for w in inputs),
                               tuple(cotangents[k] for k in order)),
                    {'input': inputs.index(wrt)})
            marks[position].meta['val'] = _value(values[wrt])
        return marks[position]

    if isinstance(_value(node), (tuple, list)):
        for user in list(node.users):
            if not (_is_getitem(user) and isinstance(user.args[1], int)):
                raise NotImplementedError(f'{name} is read other than by its results')
            if user.users:
                user.replace_all_uses_with(mark(user.args[1], user))
            graph.erase_node(user)
    elif node.users:
        node.replace_all_uses_with(mark(0, node))
    sources = list(node.all_input_nodes)
    graph.erase_node(node)
    # The results of the forward call that B read, and that call, once nothing else reads them.
    for source in sources:
        if _is_getitem(source) and not source.users:
            producer = source.args[0]
            graph.erase_node(source)
            if isinstance(producer, torch.fx.Node) and not producer.users:
                graph.erase_node(producer)
        elif source.target is forward and not source.users:
            graph.erase_node(source)


def rewrite(graph, lowered):
    """Replace every call of a backward operator of `formulas()` in `graph` that the capture does
    not lower itself (`lowered(node)` is false) by the pullback of its forward operator."""
    for node in list(graph.nodes):
        if node.op == 'call_function' and isinstance(node.target, torch._ops.OpOverload) and \
                _SPECIALIZED.get(_target_name(node.target), (_target_name(node.target),))[0] \
                in formulas() and not lowered(node):
            _replace(graph, node)
