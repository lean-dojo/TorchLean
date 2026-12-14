"""Capture a PyTorch model's graph: torch.export's graph when it lowers, else FX's symbolic trace.

The capture's state is module-level (`_fx._TENSOR_VALUES`, the caller's checker `_fx._CHECKER`
and the tables of `_structure`). `_capture_state` locks those tables during lowering and
releases their tensors as soon as the capture finishes.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading

import torch

from . import _dynamic, _hop, _pullback
from ._bind import bind_arguments
from ._emit import _UnsupportedOperator, _lower_kind
from ._fx import (_CHECKER, _CONVERSIONS, _TENSOR_VALUES, _is_getitem, _is_op, _node_dtype,
                  _target_name, _top_k_mask, _tuple_shapes_of_node, _zeros_like)
from ._pointwise import _reflected_division
from ._structure import (_DROPOUT_MASKS, _FOLDED, _IN_PLACE_WRITES, _RESULTS, _UninitializedRead,
                         _complex_dtype, _complex_reader, _complex_value, _component_producer,
                         _fresh_destination, _mutates, _project_results, _projection,
                         _read_signature)


def _routing_helpers(graph):
    masks = [node for node in graph.nodes if _top_k_mask(node) is not None]
    helpers = set()
    for mask in masks:
        base, index = mask.args[0], mask.args[2]
        topk = index.args[0]
        helpers |= {base, index, topk} | {user for user in topk.users if _is_getitem(user) and not user.users}
    allowed = set(masks) | helpers
    for helper in helpers:
        if any(user not in allowed for user in helper.users):
            raise NotImplementedError('torch.topk values, or zeros shared with other operations, are outside the TorchLean routing idiom')
    # The reciprocal of torch.export's s / x belongs to the division its product lowers.
    helpers |= {node.args[0] for node in graph.nodes if _reflected_division(node) is not None}
    return helpers


def _metadata_constraint(node):
    if not _is_op(node, ('aten._assert_tensor_metadata.default',)): return None
    # The core form passes size, stride and dtype positionally, size and stride None.
    extra = node.args[1:]
    if not node.args or len(extra) > 3 or any(item is not None for item in extra[:2]) or set(node.kwargs) - {'dtype', 'device', 'layout'}:
        raise NotImplementedError('unsupported tensor metadata assertion')
    kwargs = dict(node.kwargs)
    if len(extra) > 2 and extra[2] is not None: kwargs['dtype'] = extra[2]
    dtype = kwargs.get('dtype')
    value = node.args[0].meta.get('val', node.args[0].meta.get('tensor_meta'))
    if dtype is not None and dtype != getattr(value, 'dtype', None):
        raise NotImplementedError('metadata assertion conflicts with the captured dtype')
    return {'value': node.args[0].name,
            **{key: str(value) for key, value in kwargs.items()}}


def _composite(node):
    # Whether eager PyTorch runs `node` as a composite of other ATen operators on the CPU: an
    # operator with a CompositeImplicitAutograd kernel and no CPU or CompositeExplicitAutograd
    # kernel, as the CPU then runs that kernel (rules 1 to 2.3 of resolve_key in PyTorch 2.13's
    # torch/_ops.py, the dispatcher's computeDispatchTableEntry), or torch.functional.einsum
    # under FX. torch.einsum is one (aten/src/ATen/native/Linear.cpp): it contracts in pairs with
    # bmm in the order of its `path`, opt_einsum's from three operands on when opt_einsum is
    # available, else left to right (the PyTorch 2.13 docstring of torch.einsum). Only a
    # composite with a tensor result is expanded: `item` has one too, returning a number, and
    # stays rejected.
    # FX can keep these composites under their public Python names.
    if _is_op(node, (), (torch.functional.einsum, torch.take_along_dim, torch.square),
              ('take_along_dim', 'square')):
        return True
    if node.op != 'call_function':
        return False
    if not isinstance(node.target, torch._ops.OpOverload):
        return False
    value = node.meta.get('val', node.meta.get('tensor_meta'))
    if not (hasattr(value, 'shape') and hasattr(value, 'dtype')):
        return False
    has = lambda key: torch._C._dispatch_has_kernel_for_dispatch_key(node.target.name(), key)
    return has('CompositeImplicitAutograd') and not any(
        has(key) for key in ('CPU', 'CompositeExplicitAutograd',
                             'CompositeExplicitAutogradNonFunctional'))


def _inline_composite(graph, node):
    # Replace the composite `node` (_composite) by the ATen operators eager PyTorch runs for it,
    # traced at fake CPU tensors of its operands' shapes and dtypes with its other arguments, which
    # the capture then reads one by one. A composite that reads a tensor constant or returns other
    # than one tensor is rejected.
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils import _pytree

    name = _target_name(node.target)
    target = getattr(torch.Tensor, node.target) if node.op == 'call_method' else node.target
    leaves, spec = _pytree.tree_flatten((node.args, node.kwargs))
    positions = [index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.fx.Node)]
    values = [leaves[index].meta.get('val', leaves[index].meta.get('tensor_meta'))
              for index in positions]
    if not all(hasattr(value, 'shape') and hasattr(value, 'dtype') for value in values):
        raise NotImplementedError(f'{name}: a composite needs tensor operands')

    def composite(*tensors):
        filled = list(leaves)
        for index, tensor in zip(positions, tensors):
            filled[index] = tensor
        args, kwargs = _pytree.tree_unflatten(filled, spec)
        return target(*args, **kwargs)

    with FakeTensorMode():
        operands = [torch.empty([int(n) for n in value.shape], dtype=value.dtype)
                    for value in values]
    traced = make_fx(composite)(*operands).graph
    steps = list(traced.nodes)
    if any(step.op == 'get_attr' for step in steps) or \
            not isinstance(steps[-1].args[0], torch.fx.Node):
        raise NotImplementedError(f'{name}: its composite reads a tensor constant or returns '
                                  'other than one tensor')
    placeholders = [step for step in steps if step.op == 'placeholder']
    with graph.inserting_before(node):
        result = graph.graph_copy(traced, dict(zip(placeholders,
                                                   (leaves[index] for index in positions))))
    node.replace_all_uses_with(result)
    graph.erase_node(node)


def _predispatch(node, suffix):
    # Whether `node` calls the function of torch._functorch.predispatch whose name ends in `suffix`.
    target = node.target if node.op == 'call_function' else None
    return getattr(target, '__module__', None) == 'torch._functorch.predispatch' and \
        getattr(target, '__name__', '').endswith(suffix)


def _transform_regions(graph):
    # The node lists that `_inline_transforms` replaces, in graph order: each outermost functorch
    # transform level torch.export records (`torch.vmap`'s `_vmap_increment_nesting` ...
    # `_vmap_decrement_nesting`, `torch.func.jvp`'s `_jvp_...`), and each `flat_apply` outside
    # one. A level that is never closed is refused.
    flat_apply = getattr(torch.ops.higher_order, 'flat_apply', None)
    regions, depth, open_ = [], 0, None
    for node in graph.nodes:
        if _predispatch(node, '_increment_nesting'):
            open_ = open_ if depth else []
            depth += 1
        if depth:
            open_.append(node)
            if _predispatch(node, '_decrement_nesting'):
                depth -= 1
                if not depth:
                    regions.append(open_)
        elif flat_apply is not None and node.op == 'call_function' and node.target is flat_apply:
            regions.append([node])
    if depth:
        raise NotImplementedError(f'{_target_name(open_[0].target)}: a functorch transform level '
                                  'that torch.export does not close')
    return regions


def _dual_level_open():
    # Whether a forward-AD dual level is open. PyTorch keeps at most one (entering a second raises
    # "Nested forward mode AD is not supported") and has no query, so enter one and leave it.
    try:
        level = torch._C._enter_dual_level()
    except RuntimeError:
        return True
    torch._C._exit_dual_level(level=level)
    return False


def _flags():
    # The (read, write) pairs of the calling thread's PyTorch flags that a trace can change: grad
    # and forward grad modes, the torch-function state, functorch's in-place and single-level
    # switches, autocast (enabled and dtype per device type, its cache) and the saved-tensor hooks
    # switch. Each is thread-local, so writing it back cannot undo another thread's setting. The
    # process-wide ones (the default dtype, functorch's vmap fallback switch) are not here: a
    # capture cannot tell its own change of one from another thread's, so it leaves them as they
    # are, as running the model eagerly would.
    functorch, autograd = torch._C._functorch, torch._C._autograd

    def hooks(enabled):
        if enabled:
            autograd._saved_tensors_hooks_enable()
        else:
            autograd._saved_tensors_hooks_disable(
                autograd._saved_tensors_hooks_get_disabled_error_message() or '')

    pairs = [(torch.is_grad_enabled, torch._C._set_grad_enabled),
             (torch._C._is_fwd_grad_enabled, torch._C._set_fwd_grad_enabled),
             (torch._C._get_torch_function_state, torch._C._set_torch_function_state),
             (functorch.get_inplace_requires_grad_allowed,
              functorch.set_inplace_requires_grad_allowed),
             (functorch.get_single_level_autograd_function_allowed,
              functorch.set_single_level_autograd_function_allowed),
             (torch.is_autocast_cache_enabled, torch.set_autocast_cache_enabled),
             (autograd._saved_tensors_hooks_is_enabled, hooks)]
    for device in torch._C._autocast_supported_devices():
        pairs += [(lambda d=device: torch.is_autocast_enabled(d),
                   lambda on, d=device: torch.set_autocast_enabled(d, on)),
                  (lambda d=device: torch.get_autocast_dtype(d),
                   lambda dtype, d=device: torch.set_autocast_dtype(d, dtype))]
    return pairs


@contextmanager
def _torch_state():
    """Run a capture, then put back every piece of process state that PyTorch's tracing changes.

    torch.export and the capture's own traces (`_inline_transforms`, `_inline_composite`) run the
    model's functorch transforms and modes for real. When one fails, or a refused region's trace
    stops between its enter and exit calls, it can leave state behind: the 2.17 nightly records
    `torch.func.jacfwd`'s `_enter_dual_level` in the graph, so a failed trace of a hessian left a
    forward-AD level open, and the process's next `torch.func.hessian`, `torch.export.export` or
    capture raised "Nested forward mode AD is not supported". On exit, successful or not, this
    closes the functorch transform levels, torch dispatch, pre-dispatch and torch-function modes
    opened inside, and a dual level opened inside (with forward_ad's record of its level), then
    writes back each of the thread's flags of `_flags` that differs from its value on entry and the
    thread's included and excluded dispatch keys as they were on entry. Process-wide settings, such
    as the default dtype, are left as they are: another thread may have changed them.
    """
    import torch.autograd.forward_ad as forward_ad
    from torch._ops import _len_torch_dispatch_stack_pre_dispatch, _pop_mode_from_pre_dispatch
    from torch.utils._python_dispatch import _pop_mode

    functorch = torch._C._functorch
    keys = list(torch._C.DispatchKey.__members__.values())
    levels = len(functorch.get_interpreter_stack() or ())
    dispatch_modes = torch._C._len_torch_dispatch_stack()
    pre_dispatch_modes = _len_torch_dispatch_stack_pre_dispatch()
    function_modes = torch._C._len_torch_function_stack()
    dual = _dual_level_open()
    level = forward_ad._current_level
    flags = [(read, write, read()) for read, write in _flags()]
    included = [torch._C._dispatch_tls_is_dispatch_key_included(key) for key in keys]
    excluded = [torch._C._dispatch_tls_is_dispatch_key_excluded(key) for key in keys]
    try:
        yield
    finally:
        while torch._C._len_torch_dispatch_stack() > dispatch_modes:
            _pop_mode()
        while _len_torch_dispatch_stack_pre_dispatch() > pre_dispatch_modes:
            _pop_mode_from_pre_dispatch()
        while torch._C._len_torch_function_stack() > function_modes:
            torch._C._pop_torch_function_stack()
        close = {'Vmap': functorch._vmap_decrement_nesting,
                 'Grad': functorch._grad_decrement_nesting,
                 'Jvp': functorch._jvp_decrement_nesting,
                 'Functionalize': functorch._func_decrement_nesting}
        while len(functorch.get_interpreter_stack() or ()) > levels:
            close[functorch.peek_interpreter_stack().key().name]()
        if not dual and _dual_level_open():
            torch._C._exit_dual_level(level=0)
            forward_ad._current_level = level
        # Only the thread's own flags (`_flags`), each written where it differs from its value on
        # entry.
        for read, write, value in flags:
            if read() != value:
                write(value)
        for key, include, exclude in zip(keys, included, excluded):
            if torch._C._dispatch_tls_is_dispatch_key_included(key) != include:
                torch._C._dispatch_tls_set_dispatch_key_included(key, include)
            if torch._C._dispatch_tls_is_dispatch_key_excluded(key) != exclude:
                torch._C._dispatch_tls_set_dispatch_key_excluded(key, exclude)


def _unwrapped(name, value):
    # `value`, unless it is a tensor that a functorch transform level still wraps (a batched or
    # grad-tracking tensor): torch.export lifts one as a constant for the input that
    # `torch.func.grad`, `jacrev` or `vjp` differentiates (the 2.17 nightly's `hessian` and
    # `vmap(grad(f))` too), and a trace can make one inside a level. Its value belongs to a level
    # that no longer runs, so the capture is refused.
    if isinstance(value, torch.Tensor) and torch._C._functorch.is_functorch_wrapped_tensor(value):
        raise NotImplementedError(f'{name}: a tensor constant that a functorch transform level '
                                  'still wraps (torch.export lifts the input that torch.func.grad '
                                  'differentiates as one)')
    return value


def _inline_transforms(graph):
    # Replace each region of `_transform_regions` by the ATen operators PyTorch runs for it, traced
    # by make_fx at fake tensors of its operands' shapes and dtypes. Inside a vmap level
    # torch.export records the batched program (`_add_batch_dim`, the operators at the per-example
    # shapes, `_remove_batch_dim`), and `flat_apply` a call of a pytree-flattened Python function
    # (the `ModIndex` of indexing under TransformGetItemToIndex, which reads a batched index),
    # neither of which is an ATen operator; the trace runs the batching rules, so its operators are
    # those of the whole batch, as `run_decompositions()` writes them. A tensor constant the trace
    # makes becomes a get_attr of the graph's module. A region that reads or returns other than
    # tensors is refused. `lazy_load_decompositions` (loads vmap's decompositions, reads and returns
    # nothing) is dropped.
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    for node in list(graph.nodes):
        if _predispatch(node, 'lazy_load_decompositions') and not node.users:
            graph.erase_node(node)
    regions = _transform_regions(graph)
    if regions and graph.owning_module is None:
        raise NotImplementedError('a functorch transform or flat_apply outside a graph module')
    for region in regions:
        inside = set(region)
        name = _target_name(region[0].target)
        inputs = list(dict.fromkeys(source for node in region for source in node.all_input_nodes
                                    if source not in inside and source.op != 'get_attr'))
        outputs = [node for node in region if any(user not in inside for user in node.users)]
        values = [source.meta.get('val') for source in inputs + outputs]
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise NotImplementedError(f'{name}: a functorch transform or flat_apply region that '
                                      'reads or returns other than tensors')
        local, copies = torch.fx.Graph(), {}
        for source in inputs:
            copies[source] = local.placeholder(source.name)
        for node in region:
            for source in node.all_input_nodes:
                if source.op == 'get_attr' and source not in copies:
                    copies[source] = local.get_attr(source.target)
            copies[node] = local.node_copy(node, lambda source: copies[source])
        local.output(tuple(copies[node] for node in outputs))
        # The trace makes real constants (a Python number a batching rule wraps) next to the
        # fake operands, which the fake mode then reads.
        with FakeTensorMode(allow_non_fake_inputs=True):
            operands = [torch.empty([int(n) for n in source.meta['val'].shape],
                                    dtype=source.meta['val'].dtype) for source in inputs]
        # The trace runs the region's transform levels for real; a failed one can stop inside
        # them, which the capture's `_torch_state` undoes.
        try:
            traced = make_fx(torch.fx.GraphModule(graph.owning_module, local))(*operands)
            # Batching rules can write in place (`squeeze_`); the region's operators are their
            # functional forms. The second trace runs outside the recorded levels, which name
            # their level numbers.
            traced = make_fx(torch.func.functionalize(traced))(*operands)
        except Exception as error:
            raise NotImplementedError(f'{name}: PyTorch does not trace this functorch transform '
                                      f'or flat_apply region: {type(error).__name__}: {error}') \
                from error
        for step in traced.graph.nodes:
            if step.op == 'get_attr':
                _unwrapped(f'{name}: constant {step.target}', getattr(traced, str(step.target)))
        placeholders = [step for step in traced.graph.nodes if step.op == 'placeholder']
        mapping = dict(zip(placeholders, inputs))
        with graph.inserting_before(region[0]):
            results = graph.graph_copy(traced.graph, mapping)
        for step in traced.graph.nodes:
            if step.op == 'get_attr':
                value = getattr(traced, str(step.target))
                copy = mapping[step]
                copy.target = f'_torchlean_{name.rsplit(".", 1)[-1]}_{copy.name}'
                setattr(graph.owning_module, copy.target, value)
                if isinstance(value, torch.Tensor):
                    _TENSOR_VALUES[copy.name] = value
        for node, result in zip(outputs, results):
            node.replace_all_uses_with(result)
        readers = [source for node in region for source in node.all_input_nodes
                   if source.op == 'get_attr' and source not in inside]
        for node in reversed(region):
            graph.erase_node(node)
        for source in dict.fromkeys(readers):
            if not source.users:
                graph.erase_node(source)


def _functional_writes(graph):
    # Read each in-place ATen write over a fresh destination (`add_` of an `arange`, as
    # transformers' masks write, `hardswish_` of a batch norm, as MobileNetV3 writes) as its
    # functional overload, under the conditions of `_fresh_destination`: the functional value is the
    # written one when nothing else reads the destination from then on. The writes with lowerings of
    # their own (`_IN_PLACE_WRITES`), a write whose functional overload has other arguments, and one
    # whose functional result has another dtype or shape (an in-place write keeps its destination's)
    # keep their node, which the capture then lowers or refuses.
    for node in graph.nodes:
        if node.op != 'call_function' or not isinstance(node.target, torch._ops.OpOverload) or \
                not _mutates(node) or _is_op(node, _IN_PLACE_WRITES):
            continue
        schema = node.target._schema
        written = [a for a in schema.arguments if a.alias_info is not None and
                   a.alias_info.is_write]
        name = schema.name.split('::')[-1]
        packet = getattr(torch.ops.aten, name[:-1], None) if name.endswith('_') else None
        overload = node.target._overloadname
        if len(written) != 1 or written[0] is not schema.arguments[0] or packet is None or \
                overload not in packet.overloads():
            continue
        functional = getattr(packet, overload)
        # The functional overload is a core or pointwise operator, or any other one that neither
        # may alias or mutate nor draws random numbers and returns a fresh tensor (`hardswish`,
        # which PyTorch tags neither core nor pointwise).
        if [a.name for a in functional._schema.arguments] != [a.name for a in schema.arguments] \
                or not (any(tag in functional.tags for tag in (torch.Tag.core, torch.Tag.pointwise))
                        or not any(tag in functional.tags
                                   for tag in (torch.Tag.maybe_aliasing_or_mutating,
                                               torch.Tag.nondeterministic_seeded))
                        and all(value.alias_info is None
                                for value in functional._schema.returns)):
            continue
        try:
            _fresh_destination(node)
            result = _pullback._fake(functional, node.args, node.kwargs)
        except Exception:
            continue
        value = node.meta.get('val')
        if isinstance(result, torch.Tensor) and isinstance(value, torch.Tensor) and \
                result.dtype == value.dtype and list(result.shape) == list(value.shape):
            node.target = functional


def _lowered(node, model):
    # Whether the capture lowers `node` directly, as the operator it is. A tuple-valued operator
    # counts when it is read through its components, and `zeros_like` lowers to a broadcast zero
    # (one with a `dtype` keyword is rejected later). Any other node counts unless `_lower_kind`
    # reports the operator as unsupported; a `NotImplementedError` about one particular use
    # still counts, so that use is rejected later with its own reason.
    #
    # `_pullback.rewrite` uses this predicate: an operator that is not lowered directly may be
    # ATen's backward operator for one that is, and is then replaced by that operator's pullback.
    # Derivative formulas create zeros with `zeros_like` (the formula for `bernoulli` is
    # `zeros_like(grad)`), so `zeros_like` always counts as lowered and is never replaced.
    if _component_producer(node) or _is_op(node, ('aten.zeros_like.default',)):
        return True
    if _tuple_shapes_of_node(node):
        return False
    try:
        _lower_kind(node, model)
    except _UnsupportedOperator:
        return False
    except NotImplementedError:
        pass
    return True


def _check_graph_operators(graph, model):
    # Validate and normalize `graph` in place; every capture runs this before lowering. Keyword
    # arguments are first renamed to their canonical names (`torch.cumsum(x, axis=0)` becomes
    # `dim=0`), since the lowerings read canonical keywords only. functorch transform levels and
    # `flat_apply` calls become the ATen operators they run (`_inline_transforms`). Backward
    # operators that the
    # capture does not lower directly are replaced by pullbacks (`_pullback.rewrite`), and sizes
    # or numbers that torch.export reads from the data at run time are made static
    # (`_dynamic.rewrite`). A composite operator without a lowering of its own is expanded into
    # the operators of its decomposition, and the check runs again on the expanded graph. The
    # subgraphs of a control-flow operator that may run (`_hop.selected`) are checked
    # recursively, each with its operands.
    mode_refusal = _mode_refusal(graph)
    if mode_refusal is not None:
        raise NotImplementedError(mode_refusal)
    _inline_transforms(graph)
    _functional_writes(graph)
    bind_arguments(graph)
    _pullback.rewrite(graph, lambda node: _lowered(node, model))
    _dynamic.rewrite(graph)
    helpers = _routing_helpers(graph)
    composites = []
    for node in graph.nodes:
        _check_float8(node)
        if node.op in ("placeholder", "get_attr") and _complex_value(node):
            raise NotImplementedError(f'unsupported PyTorch element type: '
                                      f'torch.{_complex_dtype(node)} of an input or constant')
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        if _hop.hop(node):
            for module, operands in _hop.selected(graph, node):
                with _hop.bound(module, operands):
                    _check_graph_operators(module.graph, model)
            continue
        if _is_getitem(node) and isinstance(node.args[0], torch.fx.Node) and \
                _hop.hop(node.args[0]):
            continue
        if node in helpers or _zeros_like(node): continue
        if _metadata_constraint(node) is not None: continue
        if _complex_value(node):
            for user in node.users:
                if not _complex_reader(user, node):
                    reader = 'an output' if user.op == 'output' else _target_name(user.target)
                    raise NotImplementedError(
                        f'{reader} of a complex value: a complex value is held in paired-real '
                        'form and read only by the complex operators')
        if _component_producer(node):
            if any(_projection(user) is None for user in node.users):
                raise NotImplementedError(f'{_target_name(node.target)} is used other than through its components')
            continue
        if _projection(node) is not None and not node.users: continue
        if _tuple_shapes_of_node(node):
            raise NotImplementedError(f"unsupported tuple-valued PyTorch op: {node.target}")
        elif node.op in ("call_function", "call_method", "call_module"):
            try:
                _lower_kind(node, model)
            except _UnsupportedOperator:
                if not _composite(node):
                    raise
                composites.append(node)
        else:
            raise NotImplementedError(f"unsupported FX node op: {node.op}")
    for node in composites:
        _inline_composite(graph, node)
    if composites:
        _check_graph_operators(graph, model)


# The operators that move the entries of a float8 value without reading them (`_check_float8`).
_FLOAT8_MOVEMENT = (('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default',
                     'aten.flatten.using_ints', 'aten.contiguous.default', 'aten.permute.default',
                     'aten.transpose.int', 'aten.t.default', 'aten.unsqueeze.default',
                     'aten.squeeze.dim', 'aten.squeeze.dims', 'aten.squeeze.default',
                     'aten.expand.default', 'aten.slice.Tensor', 'aten.clone.default'),
                    (torch.reshape, torch.flatten, torch.permute, torch.transpose, torch.t,
                     torch.unsqueeze, torch.squeeze, torch.clone),
                    ('view', 'reshape', 'flatten', 'contiguous', 'permute', 'transpose', 't',
                     'unsqueeze', 'squeeze', 'expand', 'clone'))


def _check_float8(node):
    # A float8 value (`_artifact._FLOAT8`) is an input, a constant, a conversion's result or a
    # movement of a float8 value (_FLOAT8_MOVEMENT), and only these, the outputs and metadata
    # assertions read it. The capture lowers no other operator at the four formats, and every
    # word of each converts exactly to binary16, bfloat16 and wider.
    if node.op == 'output':
        return
    try:
        dtype = _node_dtype(node)
    except NotImplementedError:
        return
    if not (isinstance(dtype, dict) and dtype['kind'] == 'binary'):
        return
    moves = lambda step: _is_op(step, *_CONVERSIONS) or _is_op(step, *_FLOAT8_MOVEMENT)
    if node.op not in ('placeholder', 'get_attr') and not moves(node):
        raise NotImplementedError(f'{_target_name(node.target)} of a float8 result: a float8 '
                                  'value is made only by a conversion or a movement')
    for user in node.users:
        if user.op != 'output' and not moves(user) and _metadata_constraint(user) is None:
            raise NotImplementedError(f'{_target_name(user.target)} of a float8 value: a float8 '
                                      'value is read only by conversions and movements')


_GRAD_MODE_REFUSAL = ('torch.export holds a grad-mode region (no_grad or enable_grad), which the '
                      'IR does not import and a symbolic trace would drop')
_AUTOCAST_REFUSAL = ('torch.export holds an autocast region, which the IR does not import and '
                     'a symbolic trace would drop, changing its precision choices')


def _from_grad_mode(node):
    # Whether the provenance of `node` (from_node: the nodes that PyTorch's passes replaced by it,
    # and theirs) holds a grad-mode block.
    sources = list(node.meta.get('from_node') or ())
    while sources:
        source = sources.pop()
        if getattr(source, 'target', None) == 'wrap_with_set_grad_enabled':
            return True
        sources.extend(getattr(source, 'from_node', None) or ())
    return False


def _mode_refusal(graph):
    # Refuse execution modes that an FX fallback would erase, including those inside an invoked
    # subgraph or a selected control-flow branch. Region bindings keep known predicates known.
    modes = (((torch._C._set_grad_enabled,
               getattr(torch.ops.higher_order, 'wrap_with_set_grad_enabled', None)),
              _GRAD_MODE_REFUSAL),
             ((torch.amp.autocast_mode._enter_autocast,
               getattr(torch.ops.higher_order, 'wrap_with_autocast', None)), _AUTOCAST_REFUSAL))
    for node in graph.nodes:
        if node.op == 'call_function':
            for marks, reason in modes:
                if any(node.target is mark for mark in marks):
                    return reason
            if _from_grad_mode(node):
                return _GRAD_MODE_REFUSAL
        if _hop.hop(node):
            for module, operands in _hop.selected(graph, node):
                with _hop.bound(module, operands):
                    reason = _mode_refusal(module.graph)
                    if reason is not None:
                        return reason
    return None


def _export_inputs(program):
    """Separate an exported program's tensor inputs from its parameters, buffers and constants."""
    from torch.export.graph_signature import ConstantArgument, TensorArgument

    names, lifted = [], {}
    for spec in program.graph_signature.input_specs:
        if spec.kind.name == 'USER_INPUT':
            if isinstance(spec.arg, TensorArgument):
                names.append(spec.arg.name)
            elif not isinstance(spec.arg, ConstantArgument):
                raise NotImplementedError("exported non-tensor dynamic inputs are unsupported")
        else:
            value = program.state_dict.get(spec.target, program.constants.get(spec.target))
            if isinstance(value, torch.Tensor):
                lifted[spec.arg.name] = _unwrapped(f'lifted constant {spec.target}', value)
    return names, lifted


# One capture at a time, since the capture's state is module-level.
_LOCK = threading.RLock()

# The dialect of the captured torch.export program, None for a symbolic trace. torch.export gives
# the TRAINING dialect, which keeps detach_, detach and grad-mode regions. A decomposed program
# (`run_decompositions()`, the ATEN dialect) drops detach_ with no trace, writes detach as alias
# (_structure._decomposed_detach) and inlines grad-mode regions (_from_grad_mode).
_DIALECT = [None]


def _reset(signature=None, checker=None):
    # Empty the capture's module state (the lifted tensors, the folded index constants, the
    # dropout masks, the nodes of tuple-valued operators and the count of the branches of run-time
    # sizes), read the buffers of the exported signature `signature` (None for FX) and record
    # `checker`. The capture's records follow its op table.
    _CHECKER[0] = checker
    _dynamic._MADE[0] = 0
    _DIALECT[0] = None
    _TENSOR_VALUES.clear()
    _FOLDED.clear()
    _DROPOUT_MASKS.clear()
    _RESULTS.clear()
    _read_signature(signature)


@contextmanager
def _capture_state(signature=None, checker=None):
    """Scope lifted tensors and folded nodes to one lowering, including failed captures, and
    restore the PyTorch state it changes (`_torch_state`)."""
    with _LOCK, _torch_state():
        try:
            _reset(signature, checker)
            yield
        finally:
            _reset()


def _capture(model, example, require_torch_export=False, prefer_torch_export=True):
    # The graph of `model` at `example` and its user input names: torch.export's graph when
    # `prefer_torch_export` holds and the graph lowers, else FX's symbolic trace. There is no
    # fallback to FX when `require_torch_export` is set or the graph has an unsupported execution
    # mode. The caller holds _LOCK until it has read the state.
    if require_torch_export and not prefer_torch_export:
        raise ValueError('require_torch_export needs prefer_torch_export')
    examples = (example,) if isinstance(example, torch.Tensor) else example
    if not isinstance(examples, tuple) or not examples or not all(
        isinstance(value, torch.Tensor) for value in examples):
        raise NotImplementedError('capture requires positional tensor arguments')
    if prefer_torch_export:
        mode_refusal = None
        try:
            # A failed attempt's state is undone before the FX trace runs the model.
            with _torch_state():
                ep = torch.export.export(model, examples)
                _read_signature(ep.graph_signature)
                names, lifted = _export_inputs(ep)
                _TENSOR_VALUES.update(lifted)
                mode_refusal = _mode_refusal(ep.graph)
                if mode_refusal is not None:
                    raise NotImplementedError(mode_refusal)
                _check_graph_operators(ep.graph, model)
                _DIALECT[0] = getattr(ep, 'dialect', None)
                return ep.graph, names
        except _UninitializedRead:
            raise
        except Exception:
            if require_torch_export or mode_refusal is not None:
                raise
    _reset()
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp
    gm = symbolic_trace(model)
    _project_results(gm.graph)
    gm.recompile()
    class CaptureShapeProp(ShapeProp):
        def run_node(self, node):
            value = super().run_node(node)
            if isinstance(value, torch.Tensor):
                node.meta['torchlean_device'] = value.device
            return value
    CaptureShapeProp(gm).propagate(*examples)
    _TENSOR_VALUES.update(_hop.tensor_attributes(gm.graph, gm))
    _check_graph_operators(gm.graph, model)
    return gm.graph, [node.name for node in gm.graph.nodes if node.op == 'placeholder']
