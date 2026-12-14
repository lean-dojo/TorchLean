"""The pointwise operators of a PyTorch graph as capture nodes.

`_pointwise_plan` names a call's operator, attributes and operands, Python scalars included.
`_emit_pointwise` appends the nodes PyTorch's CPU kernels compute: conversions to the common dtype
and, for binary16 and bfloat16, to binary32 (the opmath type), broadcasts and scalar constants.
The modes of gelu and div are the keyword values of the op table's entries (`_keyword`).
"""

from __future__ import annotations

import fractions
from functools import cache
import operator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._artifact import _float8, _integer
from ._fx import (_FLOATING, _INDEX_DTYPES, _REDUCED_FLOATS, _binary_payload, _broadcast_kind,
                  _constant, _dtype_of, _is_op, _node_dtype, _op_table, _torch_dtype)


_ARITHMETIC_KINDS = {'add': "add", 'sub': "sub", 'mul': "mul_elem"}

# The piecewise-linear activations that are compositions of IR operators (_emit_pointwise).
_PIECEWISE = ('hardsigmoid', 'hardswish', 'hardshrink', 'softshrink', 'threshold', 'prelu')

# ATen's SELU_ALPHA and SELU_SCALE (aten/src/ATen/native/Activation.cpp), in binary64.
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946

# Unary operators PyTorch's CPU kernels compute in the opmath type: a binary16 or bfloat16 operand
# in binary32, rounded once to the result dtype. An integer operand is converted to the result's
# floating dtype first, as PyTorch promotes it.
_OPMATH_UNARY = {
    'expm1': (('aten.expm1.default',), (torch.expm1, torch.special.expm1), ('expm1',)),
    'log1p': (('aten.log1p.default',), (torch.log1p, torch.special.log1p), ('log1p',)),
    'exp2': (('aten.exp2.default',), (torch.exp2, torch.special.exp2), ('exp2',)),
    'log2': (('aten.log2.default',), (torch.log2,), ('log2',)),
    'log10': (('aten.log10.default',), (torch.log10,), ('log10',)),
    'tan': (('aten.tan.default',), (torch.tan,), ('tan',)),
    'sinh': (('aten.sinh.default',), (torch.sinh,), ('sinh',)),
    'cosh': (('aten.cosh.default',), (torch.cosh,), ('cosh',)),
    'asinh': (('aten.asinh.default',), (torch.asinh, torch.arcsinh), ('asinh', 'arcsinh')),
    'acosh': (('aten.acosh.default',), (torch.acosh, torch.arccosh), ('acosh', 'arccosh')),
    'atanh': (('aten.atanh.default',), (torch.atanh, torch.arctanh), ('atanh', 'arctanh')),
    'asin': (('aten.asin.default',), (torch.asin, torch.arcsin), ('asin', 'arcsin')),
    'acos': (('aten.acos.default',), (torch.acos, torch.arccos), ('acos', 'arccos')),
    'atan': (('aten.atan.default',), (torch.atan, torch.arctan), ('atan', 'arctan')),
}

# Unary operators whose result is exact in the operand's floating format, computed there.
_EXACT_UNARY = {
    'floor': (('aten.floor.default',), (torch.floor,), ('floor',)),
    'ceil': (('aten.ceil.default',), (torch.ceil,), ('ceil',)),
    'round': (('aten.round.default', 'aten.round.decimals'), (torch.round,), ('round',)),
    'trunc': (('aten.trunc.default', 'aten.fix.default'), (torch.trunc, torch.fix),
              ('trunc', 'fix')),
    'frac': (('aten.frac.default',), (torch.frac,), ('frac',)),
    'sign': (('aten.sign.default',), (torch.sign,), ('sign',)),
}

# Binary operators computed in the opmath type and rounded once, after both operands are converted
# to the common dtype.
_OPMATH_BINARY = {
    'hypot': (('aten.hypot.default',), (torch.hypot,), ('hypot',)),
    'atan2': (('aten.atan2.default',), (torch.atan2, torch.arctan2), ('atan2', 'arctan2')),
    'remainder': (('aten.remainder.Tensor', 'aten.remainder.Scalar',
                   'aten.remainder.Scalar_Tensor'), (torch.remainder, operator.mod),
                  ('remainder',)),
}

# Comparisons and class predicates, computed exactly on floating operands of one dtype, and the
# logical operators, also on Boolean operands. Each result is Boolean.
_COMPARISONS = {'eq': ('eq',), 'ne': ('ne', 'not_equal'), 'lt': ('lt', 'less'),
                'le': ('le', 'less_equal'), 'gt': ('gt', 'greater'), 'ge': ('ge', 'greater_equal')}
_PREDICATES = ('isnan', 'isinf', 'isfinite')
_LOGICAL = {'and': operator.and_, 'or': operator.or_, 'xor': operator.xor}

# Binary operators whose result is exact in the common floating format, computed there.
_EXACT_BINARY = {
    'copysign': (('aten.copysign.Tensor', 'aten.copysign.Scalar'), (torch.copysign,),
                 ('copysign',)),
    'fmod': (('aten.fmod.Tensor', 'aten.fmod.Scalar'), (torch.fmod,), ('fmod',)),
    'fmax': (('aten.fmax.default',), (torch.fmax,), ('fmax',)),
    'fmin': (('aten.fmin.default',), (torch.fmin,), ('fmin',)),
    'nextafter': (('aten.nextafter.default',), (torch.nextafter,), ('nextafter',)),
}

# The shifts of integer operands. On integers, and, or, xor and not are bitwise operators too.
_SHIFTS = {
    'bitwise_left_shift': (('aten.bitwise_left_shift.Tensor',
                            'aten.bitwise_left_shift.Tensor_Scalar',
                            'aten.bitwise_left_shift.Scalar_Tensor', 'aten.__lshift__.Tensor',
                            'aten.__lshift__.Scalar'),
                           (torch.bitwise_left_shift, operator.lshift),
                           ('bitwise_left_shift', '__lshift__')),
    'bitwise_right_shift': (('aten.bitwise_right_shift.Tensor',
                             'aten.bitwise_right_shift.Tensor_Scalar',
                             'aten.bitwise_right_shift.Scalar_Tensor', 'aten.__rshift__.Tensor',
                             'aten.__rshift__.Scalar'),
                            (torch.bitwise_right_shift, operator.rshift),
                            ('bitwise_right_shift', '__rshift__')),
}
_BITWISE = ('bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_not', *_SHIFTS)


def _argument(node, position, *names):
    if len(node.args) > position:
        return node.args[position]
    for name in names:
        if name in node.kwargs:
            return node.kwargs[name]
    return None


def _reflected_division(node):
    # torch.export traces Python's s / x through Tensor.__rtruediv__, which PyTorch writes as
    # reciprocal(x) * s, and tags both nodes with that one call in meta['torch_fn']. The pair is
    # the true division s / x: return (s, x) at its product, None elsewhere. A user's own
    # x.reciprocal() * s carries its own tags and stays a reciprocal and a product, and a graph
    # without the tags is lowered as written.
    if node.op != 'call_function' or not _is_op(node, ('aten.mul.Tensor',)):
        return None
    call = node.meta.get('torch_fn')
    if not call or str(call[1]).rsplit('.', 1)[-1] not in ('__rdiv__', '__rtruediv__'):
        return None
    reciprocal, scalar = (list(node.args) + [None, None])[:2]
    if not isinstance(reciprocal, torch.fx.Node) or not isinstance(scalar, (bool, int, float)):
        return None
    if (not _is_op(reciprocal, ('aten.reciprocal.default',))
            or reciprocal.meta.get('torch_fn') != call or len(reciprocal.users) != 1):
        return None
    return scalar, reciprocal.args[0]


@cache
def _since_2_14():
    # Whether the captured PyTorch is 2.14 or later. Its clamps changed their gradients at a tie
    # (#191142: an input at a number bound receives nothing, and a tie with a tensor bound splits
    # the seed in halves), and its binary16 and bfloat16 softshrink rounds lambd to the dtype. The
    # capture runs in the process of the captured torch, so its version is torch.__version__. A
    # 2.14 nightly built before those changes is taken as 2.14.
    major, minor = (int(part) for part in torch.__version__.split('.')[:2])
    return (major, minor) >= (2, 14)


def _clamp_plan(value, low, high, hardtanh=False):
    # A clamp with the tie rule of the captured PyTorch (`Tensor.ClampTies`, measured on 2.13.0,
    # 2.14.1, 2.15.0 and 2.17.0.dev20261209). hardtanh and relu6 pass the seed strictly inside the
    # bounds at every version (`interior`, hardtanh_backward), and `0` at a NaN input, PyTorch's
    # value since 2.16 (up to 2.15 its scalar CPU loop gives the seed there and its vectorized loop
    # `0`). Up to 2.13 clamp, clip, clamp_min
    # and clamp_max pass it on the closed interval (`closed`, clamp_backward and the `x >= lo`
    # masks; with two tensor bounds `x < lo = hi` sends it nowhere there, which `closed` sends to
    # the lower bound). Since 2.14 a number bound gives the input nothing at a tie (`interior`),
    # and a tensor bound, one or two, splits an ordinary tie in halves and gives the input nothing
    # where x < lo or x > hi holds and the seed elsewhere, at a NaN operand too (`split`,
    # clamp_backward and clamp_backward_min_max at tensor bounds; with two bounds the upper one also
    # receives it at a NaN x with lo > hi).
    if low is None and high is None:
        raise NotImplementedError('clamp needs a bound')
    since_2_14 = _since_2_14()
    numbers = not isinstance(low, torch.fx.Node) and not isinstance(high, torch.fx.Node)
    ties = 'interior' if hardtanh else None if not since_2_14 else 'interior' if numbers \
        else 'split'
    if low is None or high is None:
        return {'op': 'clamp_min' if high is None else 'clamp_max', 'ties': ties,
                'operands': [value, high if low is None else low]}
    return {'op': 'clamp', 'ties': ties, 'operands': [value, low, high]}


def _rrelu_plan(lower, upper, training, operand):
    # rrelu in evaluation is leaky_relu at the slope (lower + upper) / 2, in binary64
    # (rrelu_with_noise); in training it draws a random slope for each entry.
    if training:
        raise NotImplementedError('rrelu in training draws a random slope for each entry')
    return {'op': 'leaky_relu', 'slope': (float(lower) + float(upper)) / 2, 'operands': [operand]}


def _no_inplace(node, position, name):
    if node.op == 'call_function' and not str(node.target).startswith('aten.') and \
            _argument(node, position, 'inplace'):
        raise NotImplementedError(f'in-place {name} mutation is outside the pure TorchLean graph '
                                  'contract')


def _elu_plan(alpha, scale, input_scale, operand):
    return {'op': 'elu', 'alpha': alpha, 'scale': scale, 'input_scale': input_scale,
            'operands': [operand]}


def _celu_plan(alpha, operand):
    # ATen's celu(self, alpha) is elu(self, alpha, 1, 1 / alpha), the quotient in binary64.
    if alpha == 0:
        raise NotImplementedError('PyTorch refuses celu with alpha = 0')
    return _elu_plan(alpha, 1.0, 1.0 / alpha, operand)


def _pointwise_plan(node, model=None):
    # The pointwise operator a call computes, with its attributes and operands, or None.
    reflected = _reflected_division(node)
    if reflected is not None:
        return {'op': 'div', 'rounding_mode': None, 'operands': list(reflected)}
    if node.op == 'call_module':
        mod = model.get_submodule(str(node.target)) if model is not None else None
        if isinstance(mod, nn.GELU):
            return {'op': 'gelu', 'approximate': mod.approximate, 'operands': [node.args[0]]}
        if isinstance(mod, (nn.ELU, nn.SELU, nn.CELU, nn.Hardtanh, nn.SiLU, nn.Hardsigmoid,
                            nn.Hardswish, nn.Threshold, nn.RReLU)) and mod.inplace:
            raise NotImplementedError(f'in-place {type(mod).__name__} mutation is outside the '
                                      'pure TorchLean graph contract')
        if isinstance(mod, nn.ELU):
            return _elu_plan(float(mod.alpha), 1.0, 1.0, node.args[0])
        if isinstance(mod, nn.SELU):
            return _elu_plan(_SELU_ALPHA, _SELU_SCALE, 1.0, node.args[0])
        if isinstance(mod, nn.CELU):
            return _celu_plan(float(mod.alpha), node.args[0])
        if isinstance(mod, nn.SiLU):
            return {'op': 'silu', 'operands': [node.args[0]]}
        if isinstance(mod, nn.Softplus):
            return {'op': 'softplus', 'beta': float(mod.beta), 'threshold': float(mod.threshold),
                    'operands': [node.args[0]]}
        if isinstance(mod, nn.Hardtanh):
            return _clamp_plan(node.args[0], mod.min_val, mod.max_val, hardtanh=True)
        if isinstance(mod, (nn.Hardsigmoid, nn.Hardswish)):
            return {'op': type(mod).__name__.lower(), 'operands': [node.args[0]]}
        if isinstance(mod, (nn.Hardshrink, nn.Softshrink)):
            return {'op': type(mod).__name__.lower(), 'lambd': float(mod.lambd),
                    'operands': [node.args[0]]}
        if isinstance(mod, nn.Threshold):
            return {'op': 'threshold', 'threshold': float(mod.threshold),
                    'value': float(mod.value), 'operands': [node.args[0]]}
        if isinstance(mod, nn.RReLU):
            return _rrelu_plan(mod.lower, mod.upper, mod.training, node.args[0])
        return None
    first = _argument(node, 0, 'input', 'self')
    second = _argument(node, 1, 'other')
    if _is_op(node, ('aten.neg.default',), (torch.neg, torch.negative, operator.neg),
              ('neg', 'negative')):
        return {'op': 'neg', 'operands': [first]}
    if _is_op(node, ('aten.rsqrt.default',), (torch.rsqrt,), ('rsqrt',)):
        return {'op': 'rsqrt', 'operands': [first]}
    if _is_op(node, ('aten.erf.default',), (torch.erf, torch.special.erf), ('erf',)):
        return {'op': 'erf', 'operands': [first]}
    if _is_op(node, ('aten.gelu.default',), (F.gelu,), ()):
        return {'op': 'gelu', 'approximate': node.kwargs.get('approximate', 'none'),
                'operands': [first]}
    if _is_op(node, ('aten.div.Tensor', 'aten.div.Scalar', 'aten.div.Tensor_mode',
                     'aten.div.Scalar_mode'),
              (torch.div, torch.divide, torch.true_divide, operator.truediv),
              ('div', 'divide', 'true_divide')):
        # FX records Python's s / x as operator.truediv(s, x): true division, though PyTorch's
        # Tensor.__rtruediv__ computes reciprocal(x) * s.
        return {'op': 'div', 'rounding_mode': node.kwargs.get('rounding_mode'),
                'operands': [first, second]}
    if _is_op(node, ('aten.floor_divide.default', 'aten.floor_divide.Scalar'),
              (torch.floor_divide, operator.floordiv),
              ('floor_divide',)):
        return {'op': 'div', 'rounding_mode': 'floor', 'operands': [first, second]}
    if _is_op(node, ('aten.pow.Tensor_Tensor', 'aten.pow.Tensor_Scalar', 'aten.pow.Scalar'),
              (torch.pow, operator.pow), ('pow',)):
        return {'op': 'pow', 'operands': [first, _argument(node, 1, 'exponent')]}
    if _is_op(node, ('aten.clamp_min.default', 'aten.clamp_min.Tensor'), (torch.clamp_min,),
              ('clamp_min',)):
        return _clamp_plan(first, _argument(node, 1, 'min'), None)
    if _is_op(node, ('aten.clamp_max.default', 'aten.clamp_max.Tensor'), (torch.clamp_max,),
              ('clamp_max',)):
        return _clamp_plan(first, None, _argument(node, 1, 'max'))
    for op, (aten, functions, methods) in (*_OPMATH_UNARY.items(), *_EXACT_UNARY.items()):
        if _is_op(node, aten, functions, methods):
            if op == 'round' and (_argument(node, 1, 'decimals') or 0) != 0:
                raise NotImplementedError('round with decimals scales by a power of ten, which '
                                          'is not one pointwise operator')
            return {'op': op, 'operands': [first]}
    for op, (aten, functions, methods) in (*_OPMATH_BINARY.items(), *_EXACT_BINARY.items()):
        if _is_op(node, aten, functions, methods):
            return {'op': op, 'operands': [first, second]}
    for op, names in _COMPARISONS.items():
        if _is_op(node, (f'aten.{op}.Tensor', f'aten.{op}.Scalar'),
                  (getattr(operator, op), *(getattr(torch, name) for name in names)), names):
            return {'op': 'boolean', 'kind': op, 'operands': [first, second]}
    for op in _PREDICATES:
        if _is_op(node, (f'aten.{op}.default',), (getattr(torch, op),), (op,)):
            return {'op': 'boolean', 'kind': op, 'operands': [first]}
    for op, python in _LOGICAL.items():
        if _is_op(node, (f'aten.logical_{op}.default',), (getattr(torch, f'logical_{op}'),),
                  (f'logical_{op}',)):
            return {'op': 'boolean', 'kind': f'logical_{op}', 'operands': [first, second]}
        if _is_op(node, (f'aten.bitwise_{op}.Tensor', f'aten.bitwise_{op}.Scalar',
                         f'aten.__{op}__.Tensor', f'aten.__{op}__.Scalar'),
                  (getattr(torch, f'bitwise_{op}'), python), (f'bitwise_{op}', f'__{op}__')):
            if isinstance(_node_dtype(node), dict):
                return {'op': f'bitwise_{op}', 'operands': [first, second]}
            return {'op': 'boolean', 'kind': f'logical_{op}', 'bitwise': True,
                    'operands': [first, second]}
    if _is_op(node, ('aten.logical_not.default',), (torch.logical_not,), ('logical_not',)):
        return {'op': 'boolean', 'kind': 'logical_not', 'operands': [first]}
    if _is_op(node, ('aten.bitwise_not.default',), (torch.bitwise_not, operator.invert),
              ('bitwise_not',)):
        if isinstance(_node_dtype(node), dict):
            return {'op': 'bitwise_not', 'operands': [first]}
        return {'op': 'boolean', 'kind': 'logical_not', 'bitwise': True, 'operands': [first]}
    for op, (aten, functions, methods) in _SHIFTS.items():
        if _is_op(node, aten, functions, methods):
            return {'op': op, 'operands': [first, second]}
    if _is_op(node, ('aten.where.self', 'aten.where.ScalarSelf', 'aten.where.ScalarOther',
                     'aten.where.Scalar'), (torch.where,), ()):
        return {'op': 'where', 'operands': [_argument(node, 0, 'condition'),
                                            _argument(node, 1, 'input', 'self'),
                                            _argument(node, 2, 'other')]}
    if _is_op(node, (), (), ('where',)):
        # Tensor.where(condition, other) selects self where the condition holds.
        return {'op': 'where', 'operands': [_argument(node, 1, 'condition'), first,
                                            _argument(node, 2, 'other')]}
    if _is_op(node, ('aten.masked_fill.Scalar', 'aten.masked_fill.Tensor'), (),
              ('masked_fill',)):
        # The value where the mask holds, converted to the result dtype as PyTorch does.
        return {'op': 'where', 'operands': [_argument(node, 1, 'mask'), _argument(node, 2, 'value'),
                                            first]}
    # The piecewise-linear activations, each a composition of IR operators (_emit_pointwise).
    for name in ('hardsigmoid', 'hardswish'):
        if _is_op(node, (f'aten.{name}.default',), (getattr(F, name),), ()):
            _no_inplace(node, 1, name)
            return {'op': name, 'operands': [first]}
    for name in ('hardshrink', 'softshrink'):
        if _is_op(node, (f'aten.{name}.default',), (getattr(F, name),),
                  (name,) if name == 'hardshrink' else ()):
            lambd = _argument(node, 1, 'lambd')
            return {'op': name, 'lambd': 0.5 if lambd is None else float(lambd),
                    'operands': [first]}
    if _is_op(node, ('aten.threshold.default',), (F.threshold, torch.threshold), ()):
        _no_inplace(node, 3, 'threshold')
        return {'op': 'threshold', 'threshold': float(_argument(node, 1, 'threshold')),
                'value': float(_argument(node, 2, 'value')), 'operands': [first]}
    if _is_op(node, ('aten.prelu.default', 'aten._prelu_kernel.default'), (F.prelu, torch.prelu),
              ('prelu',)):
        # prelu reads its weight along axis 1 of the input (all of it at rank 1), _prelu_kernel
        # broadcasts it as an operand.
        return {'op': 'prelu', 'channels': not _is_op(node, ('aten._prelu_kernel.default',)),
                'operands': [first, _argument(node, 1, 'weight')]}
    if _is_op(node, ('aten.relu6.default',), (F.relu6,), ()):
        # relu6 is hardtanh(x, 0, 6) (ATen's CompositeImplicit relu6), hardtanh_backward's rule.
        if node.target is F.relu6 and _argument(node, 1, 'inplace'):
            raise NotImplementedError('in-place relu6 mutation is outside the pure TorchLean '
                                      'graph contract')
        return _clamp_plan(first, 0.0, 6.0, hardtanh=True)
    if _is_op(node, ('aten.clamp.default', 'aten.clamp.Tensor', 'aten.clip.default',
                     'aten.clip.Tensor', 'aten.hardtanh.default'),
              (torch.clamp, torch.clip, F.hardtanh), ('clamp', 'clip')):
        hardtanh = _is_op(node, ('aten.hardtanh.default',), (F.hardtanh,), ())
        if node.target is F.hardtanh and _argument(node, 3, 'inplace'):
            raise NotImplementedError('in-place hardtanh mutation is outside the pure TorchLean '
                                      'graph contract')
        names = ('min_val', 'max_val') if hardtanh else ('min', 'max')
        low, high = _argument(node, 1, names[0]), _argument(node, 2, names[1])
        if hardtanh:
            low = -1.0 if low is None else low
            high = 1.0 if high is None else high
        return _clamp_plan(first, low, high, hardtanh=hardtanh)
    if _is_op(node, ('aten.elu.default',), (F.elu,), ()):
        # F.elu(input, alpha, inplace) and aten.elu(self, alpha, scale, input_scale).
        if node.target is F.elu:
            if _argument(node, 2, 'inplace'):
                raise NotImplementedError('in-place elu mutation is outside the pure TorchLean '
                                          'graph contract')
            names = ((1, 'alpha'),)
        else:
            names = ((1, 'alpha'), (2, 'scale'), (3, 'input_scale'))
        coefficients = [_argument(node, position, name) for position, name in names]
        alpha, scale, input_scale = [1.0 if value is None else float(value) for value in
                                     coefficients + [None] * (3 - len(coefficients))]
        return _elu_plan(alpha, scale, input_scale, first)
    if _is_op(node, ('aten.selu.default', 'aten.celu.default'), (F.selu, F.celu), ()):
        # ATen's selu is elu(self, SELU_ALPHA, SELU_SCALE); torch.export keeps selu and celu.
        selu = node.target is F.selu or str(node.target) == 'aten.selu.default'
        if (node.target is F.selu or node.target is F.celu) and _argument(
                node, 1 if selu else 2, 'inplace'):
            raise NotImplementedError(f"in-place {'selu' if selu else 'celu'} mutation is outside "
                                      'the pure TorchLean graph contract')
        if selu:
            return _elu_plan(_SELU_ALPHA, _SELU_SCALE, 1.0, first)
        alpha = _argument(node, 1, 'alpha')
        return _celu_plan(1.0 if alpha is None else float(alpha), first)
    if _is_op(node, ('aten.silu.default',), (F.silu,), ()):
        # The registered Op.silu. PyTorch 2.13's silu_kernel computes x / (1 + exp (-x)) instead,
        # a NaN at -inf where Op.silu returns the limit -0, and -0 once exp (-x) overflows, where
        # Op.silu keeps the tail: binary32 silu(-100) is about -3.72e-42.
        if node.target is F.silu and _argument(node, 1, 'inplace'):
            raise NotImplementedError('in-place silu mutation is outside the pure TorchLean '
                                      'graph contract')
        return {'op': 'silu', 'operands': [first]}
    if _is_op(node, ('aten.softplus.default',), (F.softplus,), ()):
        beta, threshold = _argument(node, 1, 'beta'), _argument(node, 2, 'threshold')
        return {'op': 'softplus', 'beta': 1.0 if beta is None else float(beta),
                'threshold': 20.0 if threshold is None else float(threshold),
                'operands': [first]}
    return None


def _boolean_operands(plan):
    # The dtype a comparison, class predicate or logical operator reads its operands in: the
    # tensors' one floating or integer dtype promoted with the Python scalars as PyTorch's
    # result_type does, or bool for the logical operators of Boolean tensors. An integer tensor
    # and a float scalar compare in the default float dtype. The CPU reference compares
    # integers by their values. It has no Boolean comparisons and no bitwise operators.
    kind, operands = plan['kind'], plan['operands']
    dtypes = [_node_dtype(value) for value in operands if isinstance(value, torch.fx.Node)]
    if any(dtype != dtypes[0] for dtype in dtypes):
        raise NotImplementedError(f'{kind} of operands of two dtypes is not imported')
    dtype = dtypes[0]
    if dtype == 'bool' and kind.startswith('logical') and len(dtypes) == len(operands):
        return dtype
    name = dtype if isinstance(dtype, str) else str(_torch_dtype(dtype)).removeprefix('torch.')
    if plan.get('bitwise'):
        raise NotImplementedError(f'a bitwise operator of {name} operands has no IR element rule')
    if dtype in _FLOATING:
        return dtype
    if not isinstance(dtype, dict) or kind in _PREDICATES:
        raise NotImplementedError(f'{kind} of {name} operands has no element rule in the CPU '
                                  'reference')
    common = _torch_dtype(dtype)
    for value in operands:
        if not isinstance(value, torch.fx.Node):
            common = torch.result_type(torch.empty(1, dtype=common), value)
    return _dtype_of(torch.empty(0, dtype=common))


def _keyword(name):
    # The keyword argument that selects among the op table's entries for the pointwise operator
    # `name`, and the values it has entries for, None for the entry without the keyword.
    entries = _op_table()['pointwise'][name]
    key = next(entry['keyword'][0] for entry in entries if entry['keyword'] is not None)
    return key, [None if entry['keyword'] is None else entry['keyword'][1] for entry in entries]


def _pointwise_kind(node, model=None):
    plan = _pointwise_plan(node, model)
    if plan is None:
        return None
    operands = plan['operands']
    if not any(isinstance(value, torch.fx.Node) for value in operands):
        raise NotImplementedError('a pointwise operation needs a tensor operand')
    for value in operands:
        if not isinstance(value, (torch.fx.Node, bool, int, float)):
            raise NotImplementedError(f'unsupported pointwise operand {value!r}')
    if plan['op'] == 'gelu' and plan['approximate'] not in _keyword('gelu')[1]:
        raise NotImplementedError(f"gelu has no approximate={plan['approximate']!r} mode")
    if plan['op'] == 'div' and plan['rounding_mode'] not in _keyword('div')[1]:
        raise NotImplementedError(f"div has no rounding_mode={plan['rounding_mode']!r}")
    dtype = _node_dtype(node)
    if ((plan['op'] in _EXACT_UNARY or plan['op'] in _EXACT_BINARY
         or plan['op'] in ('clamp', 'elu', 'softplus', 'silu', *_PIECEWISE))
            and dtype not in ('float64', 'float32', *_REDUCED_FLOATS)):
        raise NotImplementedError(f"{plan['op']} of a {dtype} tensor has no IR element rule")
    if plan['op'] == 'remainder' and dtype not in _FLOATING and dtype not in _INDEX_DTYPES:
        raise NotImplementedError(f"{plan['op']} of a {dtype} tensor has no IR element rule")
    if plan['op'] in _BITWISE and not isinstance(dtype, dict):
        raise NotImplementedError(f"{plan['op']} of a {dtype} tensor has no IR element rule")
    if plan['op'] == 'boolean':
        plan['common'] = _boolean_operands(plan)
    if plan['op'] == 'where':
        condition = operands[0]
        if not isinstance(condition, torch.fx.Node) or _node_dtype(condition) != 'bool':
            raise NotImplementedError('where and masked_fill need a Boolean condition')
        if dtype not in _FLOATING and dtype != 'bool' and not isinstance(dtype, dict):
            raise NotImplementedError(f'where of {dtype} values is not imported')
    if plan['op'] == 'pow' and not isinstance(operands[1], torch.fx.Node):
        exponent = operands[1]
        if isinstance(dtype, dict) and exponent < 0:
            raise NotImplementedError('PyTorch rejects negative integer powers of integers')
        if not isinstance(dtype, dict):
            # The exponent is kept at its value in the computation type (_emit_pointwise). An
            # exponent whose rounding there changes whether it is an integer, or which integer,
            # would change the power's sign or domain, so it is rejected.
            opmath = 'float32' if dtype in _REDUCED_FLOATS else dtype
            rounded = _scalar_tensor(exponent, opmath).item()
            if rounded != exponent and (float(rounded).is_integer()
                                        or float(exponent).is_integer()):
                raise NotImplementedError(f'pow exponent {exponent!r} is {rounded!r} in '
                                          f'{opmath}, another integer or an integer from a '
                                          'fraction')
    return {'kind': plan['op'], '_plan': plan}


def _append_node(nodes, entry):
    entry['id'] = len(nodes)
    nodes.append(entry)
    return entry['id']


# The element types whose every value lies in [-448, 448], which a conversion to float8_e4m3fn
# need not clamp (`_cast_to`).
_BELOW_448 = ('bool', {'kind': 'integer', 'signed': True, 'width': 8},
              {'kind': 'integer', 'signed': False, 'width': 8}, _float8('float8_e4m3fnuz'))


@cache
def _e4m3_saturates(source_device, target_device, non_blocking):
    # PyTorch releases and devices differ on overflow: either NaN or the largest finite value.
    # A compiler backend still has Dynamo's tracing context. Temporarily leave it and fake/proxy
    # dispatch, so the probe runs on the captured devices and adds no node to the user's graph.
    from torch._guards import tracing
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing

    try:
        with tracing(None), unset_fake_temporarily(), disable_proxy_modes_tracing():
            value = torch.tensor(float('inf'), dtype=torch.float32, device=source_device).to(
                device=target_device, dtype=torch.float8_e4m3fn,
                non_blocking=non_blocking).float().item()
    except (RuntimeError, AssertionError, NotImplementedError) as error:
        raise NotImplementedError('cannot establish float8 overflow behavior for '
                                  f'{source_device} to {target_device}') from error
    if value == 448:
        return True
    if value != value:
        return False
    raise NotImplementedError('unsupported float8 overflow behavior')


def _conversion_saturates(node):
    source = node.args[0]
    if _node_dtype(node) != _float8('float8_e4m3fn') or \
            _node_dtype(source) in (*_BELOW_448, _float8('float8_e4m3fn')):
        return False
    def device(value):
        return getattr(value.meta.get('val'), 'device', value.meta.get('torchlean_device'))
    source_device, target_device = device(source), device(node)
    if source_device is None or target_device is None:
        raise NotImplementedError('float8 conversion needs the captured source and target devices')
    non_blocking = node.kwargs.get('non_blocking', False)
    schema = getattr(node.target, '_schema', None)
    if schema is not None:
        for index, argument in enumerate(schema.arguments):
            if argument.name == 'non_blocking' and index < len(node.args):
                non_blocking = node.args[index]
    return _e4m3_saturates(str(source_device), str(target_device), bool(non_blocking))


def _cast_to(nodes, parent, dtype, *, saturate=False):
    # A conversion is one IR cast. To a floating type it rounds the exact value once, nearest even
    # (IEEE 754-2019 5.4.1, 5.4.2), also from an integer, Boolean or binary64 source to binary16 or
    # bfloat16, which c10::convert rounds twice, through binary32, and to a float8 format, which
    # c10 rounds through binary32 too. To an integer type a floating value
    # truncates toward zero, and an integer the type cannot hold is an execution error. An
    # integer value wraps modulo 2 ** width. A float8 value converts exactly to binary16,
    # bfloat16 and wider. A saturating conversion to float8_e4m3fn clamps the operand to
    # [-448, 448], which keeps a NaN, before it rounds once (_conversion_saturates): a
    # floating operand in its own type, an integer or another float8 one in binary32, which holds
    # its values in that range exactly and leaves the others outside it.
    source = nodes[parent]['dtype']
    if source == dtype:
        return parent
    if saturate and dtype == _float8('float8_e4m3fn') and source not in _BELOW_448:
        if source not in _FLOATING:
            parent = _cast_to(nodes, parent, 'float32')
            source = 'float32'
        bounds = [_broadcast_to(nodes, _scalar_constant(nodes, bound, source),
                                nodes[parent]['shape']) for bound in (-448, 448)]
        parent = _pointwise_node(nodes, {'kind': 'clamp'}, [parent, *bounds])
    rounding = 'towardZero' if _integer(dtype) is not None else 'nearestEven'
    return _append_node(nodes, {'kind': "custom", 'parents': [parent],
                                'shape': nodes[parent]['shape'], 'dtype': dtype,
                                'primitive': 'cast', 'rounding': rounding})


def _broadcast_to(nodes, parent, shape):
    source = nodes[parent]['shape']
    if source == shape:
        return parent
    return _append_node(nodes, {**_broadcast_kind(source, shape), 'parents': [parent],
                                'shape': shape, 'dtype': nodes[parent]['dtype']})


def _round_once(value, dtype):
    # The binary16 or bfloat16 value nearest the exact Python int or float `value`, ties to even,
    # an infinity from the overflow threshold on, a zero keeping its sign. This is IEEE 754-2019
    # rounding to the format, returned as a Python float, which holds the result exactly.
    if isinstance(value, float) and (value != value or value in (float('inf'), float('-inf'))
                                     or value == 0):
        return value
    precision, emin, emax = (11, -14, 15) if dtype == 'float16' else (8, -126, 127)
    exact = abs(fractions.Fraction(value))
    if exact == 0:
        return 0.0
    exponent = exact.numerator.bit_length() - exact.denominator.bit_length()
    if fractions.Fraction(2) ** exponent > exact:
        exponent -= 1
    quantum = fractions.Fraction(2) ** (max(exponent, emin) - precision + 1)
    rounded = round(exact / quantum) * quantum
    magnitude = float('inf') if rounded >= 2 ** (emax + 1) else float(rounded)
    return -magnitude if value < 0 else magnitude


def _scalar_tensor(value, dtype):
    # A Python number converted once to `dtype`. PyTorch wraps a bool as a Boolean, an int as
    # int64 (uint64 from 2 ** 63) and a float as binary64, and that value is rounded once. An
    # int beyond 2 ** 53 rounds once to binary32, not through binary64. Binary16 and bfloat16
    # receive the nearest value of their format (_round_once), which c10::convert misses by
    # rounding through binary32.
    if isinstance(value, bool):
        wrapped = torch.tensor(value, dtype=torch.bool)
    elif isinstance(value, int):
        if not -2 ** 63 <= value < 2 ** 64:
            raise NotImplementedError(f'PyTorch cannot wrap the Python int {value} as a scalar')
        wrapped = torch.tensor(value, dtype=torch.int64 if value < 2 ** 63 else torch.uint64)
    else:
        wrapped = torch.tensor(value, dtype=torch.float64)
    if dtype in _REDUCED_FLOATS:
        wrapped = torch.tensor(_round_once(value, dtype), dtype=torch.float64)
    return wrapped.to(_torch_dtype(dtype))


def _scalar_constant(nodes, value, dtype):
    return _append_node(nodes, {'parents': [], **_constant(_scalar_tensor(value, dtype))})


def _one_element(value, dtype):
    # Whether TensorIterator's is_scalar(2) holds for this right operand when the common dtype
    # is `dtype`: a Python scalar, a one-element tensor, or a view with stride 0 along every
    # dimension longer than one. Conversion to the common dtype copies a longer operand to
    # contiguous storage, so such a view qualifies only when it already has that dtype.
    if not isinstance(value, torch.fx.Node):
        return True
    meta = value.meta.get('val', value.meta.get('tensor_meta'))
    if not hasattr(meta, 'shape'):
        raise NotImplementedError('a binary operation needs the shapes of its operands')
    sizes = [int(size) for size in meta.shape]
    if all(size == 1 for size in sizes):
        return True
    strides = meta.stride() if callable(getattr(meta, 'stride', None)) else meta.stride
    return _dtype_of(meta) == dtype and all(
        size == 1 or int(step) == 0 for size, step in zip(sizes, strides))


def _arithmetic_kind(node, op, reflected=False):
    # `add`, `sub` or `mul`, and `rsub` as `sub` of its operands swapped (`reflected`). With two
    # tensor operands in the call's order this is the ordinary IR node. A Python scalar operand
    # becomes a constant: add and sub convert it to the result dtype. A binary16 or bfloat16
    # product with an operand that supplies one element and is not of the result dtype (a Python
    # scalar, or a one-element tensor of another dtype) multiplies by that operand's own value in
    # binary32 and rounds once. It does so on either side, so torch.mul(s, x) is x * s. ATen's
    # mul_kernel takes that path for the right operand only and converts a left one to the
    # tensor's dtype first (#199562).
    left, right = _argument(node, 0, 'input', 'self'), _argument(node, 1, 'other')
    if reflected:
        left, right = right, left
    scalars = [not isinstance(value, torch.fx.Node) for value in (left, right)]
    for value, scalar in zip((left, right), scalars):
        if scalar and not isinstance(value, (bool, int, float)):
            raise NotImplementedError(f'unsupported {op} operand {value!r}')
    if all(scalars):
        raise NotImplementedError(f'{op} needs a tensor operand')
    if _node_dtype(node) == 'bool' and op in ('add', 'mul') and not any(scalars):
        # PyTorch's add and mul of Boolean tensors are logical or and and.
        kind = 'logical_or' if op == 'add' else 'logical_and'
        return {'kind': kind, '_plan': {'op': 'boolean', 'kind': kind, 'common': 'bool',
                                        'operands': [left, right]}}
    dtype = _node_dtype(node)
    def single(value):
        return _one_element(value, dtype) and (
            not isinstance(value, torch.fx.Node) or _node_dtype(value) != dtype)
    reduced = op == 'mul' and dtype in _REDUCED_FLOATS
    if op == 'mul' and (scalars[0] and not scalars[1]
                        or reduced and single(left) and not single(right)):
        left, right = right, left
    wide = reduced and single(right)
    if not any(scalars) and not wide and not reflected:
        return {'kind': _ARITHMETIC_KINDS[op]}
    return {'kind': _ARITHMETIC_KINDS[op],
            '_plan': {'op': op, 'wide': wide, 'operands': [left, right]}}


def _pointwise_node(nodes, kind, parents):
    first = nodes[parents[0]]
    return _append_node(nodes, {**kind, 'parents': parents, 'shape': first['shape'],
                                'dtype': first['dtype']})


def _emit_piecewise(plan, nodes, node_to_id, operand, apply, other, where, shape, dtype,
                    opmath):
    # A piecewise-linear activation as the IR operators of PyTorch's CPU kernel, each rounded once
    # in the kernel's type, and its pullback as the kernel's backward: measured bit for bit on
    # torch 2.13.0, 2.14.1, 2.15.0 and 2.17.0.dev20261209 at binary64, binary32, binary16 and
    # bfloat16 (forward), and at every kink (gradient).
    op, x = plan['op'], plan['operands'][0]
    def compare(kind, left, right):
        return _append_node(nodes, {'kind': kind, 'shape': shape, 'parents': [left, right],
                                            'dtype': 'bool'})
    if op in ('hardsigmoid', 'hardswish'):
        # min(max(x + 3, 0), 6) / 6 and (x * min(max(x + 3, 0), 6)) / 6 in the opmath type, the
        # clamp at `ties = interior`: hardsigmoid_backward passes g / 6 where -3 < x < 3, and
        # hardswish_backward gives 0 at x <= -3, g at x >= 3 and g (x / 3 + 1 / 2) between, the
        # product rule through that clamp. At a NaN hardswish's pullback gives NaN, as the 2.17
        # nightly does, where 2.13 to 2.15 give g.
        value = operand(x, dtype, opmath)
        clamped = apply('clamp', [other('add', [value, operand(3, opmath)]), operand(0, opmath),
                                  operand(6, opmath)], **{_keyword('clamp')[0]: 'interior'})
        if op == 'hardswish':
            clamped = other('mul_elem', [value, clamped])
        return _cast_to(nodes, apply('div', [clamped, operand(6, opmath)]), dtype)
    if op in ('hardshrink', 'softshrink'):
        # +0 where -lambd <= x <= lambd, else x (hardshrink) or x - lambd where x > lambd and
        # x + lambd elsewhere (softshrink), so a NaN is outside and kept. Softshrink computes in
        # the opmath type, with lambd rounded to the dtype first since 2.14 and at its binary32
        # value up to 2.13. PyTorch's vectorized loops return +0 inside, and up to 2.15 its scalar
        # loop of binary16 and bfloat16 softshrink returns x * 0, -0 at a negative x. Both
        # backward kernels pass g outside [-lambd, lambd], at a NaN too up to 2.15, where the 2.17
        # nightly gives 0.
        lambd, work = plan['lambd'], dtype if op == 'hardshrink' else opmath
        value = operand(x, dtype, work)
        def bound(v):
            return operand(v, dtype, work) if _since_2_14() else operand(v, work)
        inside = _append_node(nodes, {
            'kind': 'logical_and', 'shape': shape, 'dtype': 'bool',
            'parents': [compare('ge', value, bound(-lambd)), compare('le', value, bound(lambd))]})
        outside = value
        if op == 'softshrink':
            outside = where(compare('gt', value, bound(lambd)),
                            other('sub', [value, bound(lambd)]),
                            other('add', [value, bound(lambd)]))
        return _cast_to(nodes, where(inside, operand(0, work), outside), dtype)
    value = operand(x, dtype)
    if op == 'threshold':
        # value where x <= threshold, else x, compared in the opmath type with the threshold at
        # its value there (a bfloat16 0.1 is above the threshold 0.1); threshold_backward passes
        # g where x > threshold. A NaN keeps x.
        below = compare('le', operand(x, dtype, opmath), operand(plan['threshold'], opmath))
        return where(below, operand(plan['value'], dtype), value)
    # prelu: x where x > 0, else weight * x, the weight along axis 1 (all of it at rank one);
    # its backward sends g or weight * g to x and x * g to the weight where x > 0 fails.
    weight = plan['operands'][1]
    if not isinstance(weight, torch.fx.Node):
        raise NotImplementedError('prelu needs a tensor weight')
    if weight not in node_to_id:
        raise NotImplementedError('pointwise operand has no tensor lowering')
    parent = _cast_to(nodes, node_to_id[weight], dtype)
    source = nodes[parent]['shape']
    if plan['channels'] and len(source) == 1 and len(shape) >= 2:
        if source[0] not in (1, shape[1]):
            raise NotImplementedError('prelu needs one weight or one for each channel')
        parent = _append_node(nodes, {'kind': 'broadcast', 'dims': [1], 'shape': shape,
                                              'parents': [parent], 'dtype': dtype})
    else:
        parent = _broadcast_to(nodes, parent, shape)
    return where(compare('gt', value, operand(0, dtype)), value, other('mul_elem', [parent, value]))


def _emit_pointwise(plan, nodes, node_to_id, shape, dtype):
    # Append the IR nodes of one pointwise call, conversion, or arithmetic with a Python scalar,
    # and return the last. Binary16 and bfloat16 compute rsqrt, erf, gelu, silu, pow, _OPMATH_UNARY
    # and _OPMATH_BINARY in binary32 (PyTorch's opmath type) and round once to the dtype, and
    # division and multiplication too when an operand supplies one element.
    op, operands = plan['op'], plan['operands']
    reduced = dtype in _REDUCED_FLOATS
    opmath = 'float32' if reduced else dtype
    def operand(value, *dtypes):
        # A tensor converted to each dtype in turn, or a Python scalar made at the first one.
        if isinstance(value, torch.fx.Node):
            parent = node_to_id.get(value)
            if parent is None:
                raise NotImplementedError('pointwise operand has no tensor lowering')
        else:
            parent = _scalar_constant(nodes, value, dtypes[0])
        for target in dtypes:
            parent = _cast_to(nodes, parent, target)
        return _broadcast_to(nodes, parent, shape)
    def apply(name, parents, **attributes):
        kind = {'kind': name}
        kind.update({key: value for key, value in attributes.items() if value is not None})
        return _pointwise_node(nodes, kind, parents)
    def other(kind, parents):
        return _pointwise_node(nodes, {'kind': kind}, parents)
    def where(condition, chosen, alternative):
        return _append_node(nodes, {'kind': 'where', 'shape': shape,
                                    'parents': [condition, chosen, alternative],
                                    'dtype': nodes[chosen]['dtype']})
    if op == 'convert':
        # A Python number (a scalar a batching rule wraps, traced as `_to_copy(1)`) is made at
        # the target dtype, once rounded as PyTorch wraps it.
        source = operands[0]
        parent = operand(source) if isinstance(source, torch.fx.Node) else operand(source, dtype)
        return _cast_to(nodes, parent, dtype, saturate=plan.get('saturate', False))
    if op == 'boolean':
        # Exact in the operands' dtype, to which a Python scalar converts as PyTorch converts it.
        parents = [operand(value, plan['common']) for value in operands]
        return _append_node(nodes, {'kind': plan['kind'], 'parents': parents,
                                    'shape': shape, 'dtype': 'bool'})
    if op == 'where':
        condition, chosen, alternative = operands
        return where(operand(condition, 'bool'), operand(chosen, dtype),
                     operand(alternative, dtype))
    if op == 'clamp':
        # clamp_scalar_kernel and clamp_kernel: minimum (maximum x lo) hi in the result dtype.
        return apply('clamp', [operand(value, dtype) for value in operands],
                     **{_keyword('clamp')[0]: plan['ties']})
    if op == 'elu':
        # elu_kernel: x * scale where x > 0, else expm1 (x * input_scale) * (alpha * scale),
        # binary16 and bfloat16 in binary32. That is Op.elu at alpha, scale and input_scale, frozen
        # scalars each converted once to the computation's format.
        x = operand(operands[0], dtype, opmath)
        payload = {}
        for name in ('alpha', 'scale', 'input_scale'):
            payload.update(_binary_payload(name, _scalar_tensor(plan[name], opmath)))
        result = _append_node(nodes, {'kind': "elu", 'parents': [x], 'shape': shape,
                                      'dtype': opmath, **payload})
        return _cast_to(nodes, result, dtype)
    if op == 'softplus':
        # The documented (1 / beta) * log (1 + exp (beta * x)), and x where x * beta > threshold,
        # where the documentation says the implementation reverts to the linear function: that is
        # Op.softplus at its linear tail, beta and the threshold frozen scalars each converted once
        # to the computation's format, binary16 and bfloat16 in binary32. PyTorch 2.13's
        # softplus_kernel computes log1p (exp (x * beta)) instead, inf once exp overflows below a
        # raised threshold, where Op.softplus keeps x: binary32 softplus(95, threshold=100) is inf
        # there and 95 here.
        x = operand(operands[0], dtype, opmath)
        payload = {}
        for name in ('beta', 'threshold'):
            payload.update(_binary_payload(name, _scalar_tensor(plan[name], opmath)))
        result = _append_node(nodes, {'kind': 'softplus', 'parents': [x], 'shape': shape,
                                      'dtype': opmath, **payload})
        return _cast_to(nodes, result, dtype)
    if op in _PIECEWISE:
        return _emit_piecewise(plan, nodes, node_to_id, operand, apply, other, where, shape,
                               dtype, opmath)
    if op in _ARITHMETIC_KINDS:
        left, right = operands
        if plan['wide']:
            # The reduced-float product: the tensor operand in the common dtype and the one
            # element's own value, both in binary32, the product rounded once.
            parents = [operand(left, dtype, opmath), operand(right, opmath)]
            return _cast_to(nodes, other(_ARITHMETIC_KINDS[op], parents), dtype)
        return other(_ARITHMETIC_KINDS[op], [operand(left, dtype), operand(right, dtype)])
    if op == 'neg':
        return apply('neg', [operand(operands[0], dtype)])
    if op in _BITWISE:
        # The operands converted to the result's integer dtype, as PyTorch promotes them, then
        # the IR's operator on their words. A right shift fills with the sign bit of a signed type
        # and with zeros of an unsigned one, as ATen's kernels do.
        if op == 'bitwise_right_shift':
            op = 'shift_right_arithmetic' if dtype['signed'] else 'shift_right_logical'
        return apply(op, [operand(value, dtype) for value in operands])
    if op in ('clamp_min', 'clamp_max', 'maximum', 'minimum'):
        # The IR's clamp_min and clamp_max, Op.clamp at the one bound below or above with the
        # plan's tie rule (`_clamp_plan`), or its maximum and minimum: the IEEE 754-2019 maximum
        # and minimum (-0 below +0, a NaN propagated) of the tensor and the scalar or tensor
        # bound. Both are converted to the result dtype, which clamp_min and clamp_max promote (an
        # int32 tensor with bound 0.5 is clamped in binary32), and broadcast. So
        # clamp_min(-0.0, 0) is +0.0 and clamp_max(0.0, -0.0) is -0.0, where PyTorch keeps the
        # tensor's zero.
        # An integer clamp has no gradient, and the IR's clamp_min and clamp_max are its maximum
        # and minimum there.
        parents = [operand(operands[0], dtype), operand(operands[1], dtype)]
        if op in ('maximum', 'minimum') and dtype in _FLOATING:
            return other('max_elem' if op == 'maximum' else 'min_elem', parents)
        name = {'maximum': 'clamp_min', 'minimum': 'clamp_max'}.get(op, op)
        ties = plan.get('ties')
        return apply(name, parents, **({} if ties is None else {_keyword(name)[0]: ties}))
    if op in ('rsqrt', 'erf', 'gelu', 'silu'):
        attributes = {_keyword('gelu')[0]: plan['approximate']} if op == 'gelu' else {}
        result = apply(op, [operand(operands[0], dtype, opmath)], **attributes)
        return _cast_to(nodes, result, dtype)
    if op in _OPMATH_UNARY:
        return _cast_to(nodes, apply(op, [operand(operands[0], dtype, opmath)]), dtype)
    if op == 'sign':
        # sign_kernel: 1 where x > 0, -1 where x < 0 and +0 elsewhere, at a NaN and at -0 too. The
        # IR's sign returns the NaN and keeps -0, so PyTorch's sign is this composition.
        x, zero = operand(operands[0], dtype), operand(0, dtype)
        def above(left, right):
            return _append_node(nodes, {'kind': 'gt', 'shape': shape,
                                        'parents': [left, right], 'dtype': 'bool'})
        return where(above(x, zero), operand(1, dtype),
                     where(above(zero, x), operand(-1, dtype), zero))
    if op in _EXACT_UNARY:
        return apply(op, [operand(operands[0], dtype)])
    if op in _OPMATH_BINARY:
        parents = [operand(value, dtype, opmath) for value in operands]
        return _cast_to(nodes, apply(op, parents), dtype)
    if op in _EXACT_BINARY:
        return apply(op, [operand(value, dtype) for value in operands])
    if op == 'div':
        # Division of the operands converted to the result dtype, rounded once (s / x included).
        # For binary16 and bfloat16 with an operand that supplies one element, on either side,
        # the operands are that element's own value and the other operand in the common dtype,
        # both in binary32. The quotient (and its rounding mode) is computed there and rounded to
        # the dtype. ATen's div kernels take that path for a one-element divisor only.
        # A floating `trunc` division truncates that rounded quotient (`10` at `(1, 0.1)` in
        # binary32), so it is `div` then `trunc`: the IR's `trunc` mode truncates the exact
        # quotient (`9`), which is PyTorch's integer division only.
        dividend, divisor = operands
        truncate = plan['rounding_mode'] == 'trunc' and dtype in _FLOATING
        mode = {_keyword('div')[0]: None if truncate else plan['rounding_mode']}
        def quotient(parents):
            result = apply('div', parents, **mode)
            return apply('trunc', [result]) if truncate else result
        if reduced and (_one_element(divisor, dtype) or _one_element(dividend, dtype)):
            parents = [operand(value, opmath) if _one_element(value, dtype)
                       else operand(value, dtype, opmath) for value in operands]
            return _cast_to(nodes, quotient(parents), dtype)
        return quotient([operand(dividend, dtype), operand(divisor, dtype)])
    base, exponent = operands
    if isinstance(exponent, torch.fx.Node):
        # pow.Tensor_Tensor: both operands in the common dtype, then in the opmath type. A
        # Python scalar base (pow.Scalar) keeps its own value in the opmath type, as a scalar
        # exponent does below. PyTorch rounds it to the tensor's dtype first and fills ones for
        # the base 1.
        first = (operand(base, dtype, opmath) if isinstance(base, torch.fx.Node)
                 else operand(base, opmath))
        result = apply('pow', [first, operand(exponent, dtype, opmath)])
        return _cast_to(nodes, result, dtype)
    # pow.Tensor_Scalar: x ** s with the exponent's own value, one pow for every exponent, 0 and
    # 1 included. A floating result is FloatLib's Model.pow in the opmath type (binary32 for
    # binary16, bfloat16 and binary32, binary64 for binary64) of x and the exponent, each rounded
    # once to that type, then rounded to the dtype. An integer result is the IR's integer power.
    # PyTorch fills ones for 0, copies for 1 and rounds a binary16 or bfloat16 exponent to the
    # dtype. In binary32, binary64 and bfloat16 it multiplies for 2, 3 and -2 and takes sqrt,
    # rsqrt and reciprocal for 0.5, -0.5 and -1, which differ from pow at -0 and -inf (binary16
    # calls its own pow).
    x = _cast_to(nodes, operand(base, dtype), opmath)
    return _cast_to(nodes, apply('pow', [x, operand(exponent, opmath)]), dtype)
