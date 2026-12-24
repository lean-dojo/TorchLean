/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Subprocess
public import TorchLean.NN.IR.Imported
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLeanTest.IR.Capture
public import TorchLeanTest.Harness

/-!
# ONNX import

The test builds small ONNX models in Python, imports each with `torchlean.onnx` (the command line
for the first, `lower` for the others; `capture` of the first must be `lower`'s document with the
graph input, the parameters and the reference outputs added), which reads Lean's operator table
(`TorchLean.IR.opTable`, written to the work directory when the test runs), and checks every
document in Lean (`check`): its artifact's JSON survives a decode and re-encode unchanged,
`IR.load` accepts it, its `"sources"` name every step, and the `"state"` entry of each floating
initializer that the graph reads as data holds the initializer's element type, shape and words.
Then the program runs under the reference runtime on the reference inputs followed by the state,
and its outputs are compared with the reference's.

* Binary32 models agree with `onnx.reference` within `1e-5` per entry (within `1e-4` where noted):
  Conv, BatchNorm and Softmax through the command line; every elementwise operator with broadcast
  and three-operand forms; matrix products, reductions, Flatten, Gemm and Reshape; grouped, strided,
  padded and dilated convolutions of a batch of two with batch normalization, then Softmax with
  opset 11's coercion; a convolution whose weight the graph computes from a second input. The
  families the importer added: activations (HardSwish, HardSigmoid, LeakyRelu, Elu, Selu, Celu,
  Softplus, Softsign, Mish, both GELUs, Erf, Clip, PRelu), normalizations (LayerNormalization,
  InstanceNormalization, GroupNormalization, LogSoftmax), pooling (MaxPool and AveragePool with
  padding, strides, dilations, `ceil_mode` and `count_include_pad`, the global pools), reductions
  (Max, Min, Prod, L1, L2, SumSquare, LogSum, LogSumExp, ArgMax), data movement (Slice with negative
  steps, Split, Squeeze, Unsqueeze, Expand, Tile, Pad in three modes, Gather, GatherElements,
  Where, Trilu, CumSum, Einsum, TopK, DepthToSpace), and the shape computations that fold at import
  (Shape, ConstantOfShape, Range, a Reshape to a computed shape, Gather and Concat of shapes, an If
  decided at import). Resize at every coordinate transformation, nearest rule and mode (cubic with
  `exclude_outside`, linear with antialiasing), Upsample at opset 9 and ConvTranspose with strides,
  asymmetric pads, output padding, dilation, groups, SAME_UPPER and `output_shape`, against
  `onnx.reference`; GatherND with a batch axis, ScatterND and ScatterElements at negative indices.
* The activations with an IR operator are that operator (`relu`, `leakyReLU`, `elu`, `softplus`,
  `gelu`, `clamp`, `erf`, `softmax`, `logSoftmax`), checked on the documents' records. At extreme
  inputs (`±1000`, `±100`, `±89`, `±1e-8`) softplus, Mish, the sigmoids, the ELU family and the
  rectifiers, softmax and
  log-softmax of logits `2e30` apart, and LogSumExp over large, infinite and `-inf` fibers agree
  within `1e-5` with each function's stable form in binary64 rounded to binary32. Slices with
  negative steps whose starts lie beyond either end follow the schema's clamp to `[0, n - 1]`
  word for word (a start below `-n` reads the first entry, as onnxruntime does, where
  `onnx.reference` reads none); steps of magnitude the extent or more read the start alone, on
  several axes at once (`INT64_MIN` beside `INT64_MAX`, `-2^40` and `-2^32`, word for word).
  Split at opset 18 makes ceil-sized parts, the last possibly empty (4 into 3 is `[2, 2, 0]`).
  Resize and Upsample take a declared output extent where onnxruntime's, `onnx.reference`'s or
  PyTorch's rule gives it (`resize_declared`: PyTorch's 63 rows for 15 at 4.2, which torch.onnx's
  dynamo exporter declares, against PyTorch's bilinear interpolation), and compute an undeclared
  one from binary32 scales as onnxruntime does (`5 * 1.4f` is `7`), against PyTorch's bilinear
  interpolation and `floor(y / scale)` rows for Upsample, whose output is declared at its rank
  only; the three rules are compared with their formulas on the decimal scale factors
  `k / 100`, `1 / k` and `k / 8` at extents up to 64. Sizes computed from a `Constant` by `Floor`,
  `Cast` and `Concat` are known at import (`known_sizes`, as the TorchScript exporter writes
  `recompute_scale_factor=True`). A ConvTranspose with stride `2^32` along an axis of one input
  entry runs in the importer's JAX function and in Lean, against PyTorch's transposed convolution
  at stride `(2, 1)` (`conv_transpose_wide`). GELU of both approximations takes its formula at
  `±∞` (a NaN at `-∞`), against PyTorch's in binary64. Attribute defaults are the schema's
  binary32 values: LeakyRelu, HardSigmoid and HardSwish at binary64 word for word, and Selu at
  opset 5 with Selu-1's.
* Sums and products at binary64, binary16 and bfloat16, BatchNorm's default epsilon at binary64,
  special values at binary32 and bfloat16, a binary64 initializer returned beside a binary32
  result, uint8 and int64 arithmetic, opset 6 broadcasting, Concat's default axis at opset 3, and a
  sum and a mean over two axes match bit for bit. IEEE maximum and minimum match up to NaN payloads.

The importer refuses an operator of a custom domain, an operator without a rule (`Hardmax`), an `If`
whose condition is a graph input, a shape that depends on a graph input, an empty mean, shapes that
opset 6 does not broadcast, BatchNorm with `is_test=0` at opset 6, a Gather index outside the axis
known at import, a Split at opset 13 whose outputs do not divide the extent, a Split at opset 18
whose last part would be negative (7 into 5), a Dropout below opset 7 without `is_test` (training
mode, the schema's default), a ConvTranspose output padding of at least `max(stride, dilation)`,
strides or dilations of Conv, ConvTranspose, MaxPool or AveragePool below 1 or not one per spatial
axis (eleven cases, by name, as onnxruntime refuses them at load),
a Resize whose output declares an extent that none of the three rules gives (64 rows for 15 at 4.2),
and a graph input with an initializer default unless asked to bind it to its default
(`input_default_bound`). A Gather
index outside the axis that only the run knows fails the run (`gather_at_run`). It accepts a square
root of any operand and BatchNorm with a negative variance.

A floating initializer read as data is a parameter, never a value known at import: a Clip bound
that a Mul also reads follows a new value of the parameter in the importer's function
(`clip_parameter`), and an `If` decided by a parameter is refused (`parameter_if`), as is one
decided at import whose selected branch has initializers of its own (`branch_initializer`).
Model-local functions are called by overload (`overloads`), an `If` inside one reads the function's
attribute bindings (`if_in_function`), an operand of one has the role its body reads it in
(`function_roles`: running statistics stay buffers, an unread argument is no parameter;
`function_number`: Resize scales stay numbers), the composite reductions keep their elementwise
steps at `noop_with_empty_axes` with no axes (`noop_*`, against the schemas' function bodies),
`pytorch_half_pixel` takes the coordinate `0` at an output of one entry (`resize_one_output`, the
schema's and onnxruntime's rule), and an int64 `Range` from `2^53` counts its entries in integers
(`range_int64`).

`castsAsModel` loads a program whose Cast of an int64 input is a conversion step as an imported
model (`IR.Imported.ofDocument`) and runs it under the checked interpreter at `Float`.

`trains` loads one imported CNN as an `nn.Layer` (`IR.Imported.layer`), checks that its forward pass
at `Float` matches onnxruntime's `onnx.reference` output within `1e-5`, and runs three SGD updates
with `Trainer.create` on the CPU, whose losses agree within `1e-5` with three SGD updates in PyTorch
from the same weights; its BatchNorm statistics are buffers, which the optimizer leaves unchanged.
`refusesCapability` checks that a program whose exact GELU reads `erf` is refused as a layer and
runs under the checked interpreter at `Float`.
These are tests of the importer on these models, not a proof that the translation preserves
semantics.
-/

public section

namespace TorchLeanTest.Interop.ONNX
open TorchLean

open Lean TorchLean.IR

private def workDir : System.FilePath := Subprocess.directory "onnx_bridge_check"

private def modelScript : String := r#"import json, math, sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import torchlean.onnx as bridge
from torchlean import _onnx_resize as geometry
from torchlean.jaxpr import Unsupported
work = Path(sys.argv[1])
manifest = []
F32 = TensorProto.FLOAT
def element_type(array):
    return helper.np_dtype_to_tensor_dtype(array.dtype)
def words(array):
    array = np.ascontiguousarray(array).reshape(-1)
    if array.dtype == np.bool_:
        return [int(w) for w in array]
    return [int(w) for w in array.view({1: np.uint8, 2: np.uint16, 4: np.uint32,
                                        8: np.uint64}[array.itemsize])]
def constant(name, value, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)
def node(op, inputs, output, **attributes):
    return helper.make_node(op, inputs, [output] if isinstance(output, str) else output,
                            **attributes)
def build(label, nodes, inputs, outputs, initializers, opset=17, defaults=(), strict=True):
    if any(s is None for s, _ in outputs.values()):
        # An output given without its shape takes the shape onnx.reference computes.
        unchecked = helper.make_model(helper.make_graph(nodes, label,
            [helper.make_tensor_value_info(n, element_type(x), x.shape)
             for n, x in inputs.items()],
            [helper.make_tensor_value_info(n, t, None) for n, (_, t) in outputs.items()],
            initializer=initializers), opset_imports=[helper.make_operatorsetid('', opset)])
        ys = ReferenceEvaluator(unchecked).run(None, inputs)
        outputs = {n: (list(np.shape(y)), t) for (n, (_, t)), y in zip(outputs.items(), ys)}
    graph = helper.make_graph(nodes, label,
        [helper.make_tensor_value_info(n, element_type(x), x.shape) for n, x in inputs.items()] +
        [helper.make_tensor_value_info(i.name, i.data_type, i.dims) for i in initializers
         if i.name in defaults],
        [helper.make_tensor_value_info(n, t, s) for n, (s, t) in outputs.items()],
        initializer=initializers)
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', opset)])
    onnx.checker.check_model(onnx_model, full_check=strict)
    return onnx_model
def model(label, nodes, inputs, outputs, initializers, opset=17, compare=1e-5, reference=None,
          write=True, strict=True, prebuilt=None):
    # Save the model, its document (unless the command line writes it) and its reference: each
    # input's words and ONNX element type, the outputs' words, shapes and element types, and the
    # name, words, shape and element type of each floating initializer the graph reads as data.
    # The outputs are onnx.reference's unless `reference` computes them from the inputs (where
    # onnx.reference departs from the ONNX schema; see the callers).
    # `prebuilt` is a model built elsewhere (with model-local functions, say), saved as it is.
    onnx_model = prebuilt or build(label, nodes, inputs, outputs, initializers, opset,
                                   strict=strict)
    onnx.save(onnx_model, work / (label + '.onnx'))
    ys = reference(**inputs) if reference else ReferenceEvaluator(onnx_model).run(None, inputs)
    parameters = bridge.function(onnx_model).graph.parameters
    (work / (label + '.reference.json')).write_text(json.dumps({
        'inputs': [words(x) for x in inputs.values()],
        'input_types': [element_type(x) for x in inputs.values()],
        'outputs': [words(np.asarray(y)) for y in ys], 'shapes': [list(np.shape(y)) for y in ys],
        'output_types': [t for (_, t) in outputs.values()],
        'constants': [{'name': i.name, 'words': words(numpy_helper.to_array(i)),
                       'shape': list(i.dims), 'type': i.data_type} for i in initializers
                      if i.name in parameters]}))
    if write:
        document = bridge.lower(onnx_model)
        (work / (label + '.json')).write_text(json.dumps(document, allow_nan=False))
    manifest.append({'label': label, 'compare': compare})
x = ((np.arange(18, dtype=np.float32) * 0.37) % 2.3 - 1.1).reshape(1, 2, 3, 3)
model('model', [node('Conv', ['x', 'weight', 'conv_bias'], 'conv'),
    node('BatchNormalization', ['conv', 'scale', 'bias', 'mean', 'var'], 'normalized',
         epsilon=0.01),
    node('Softmax', ['normalized'], 'y', axis=1)], {'x': x}, {'y': ([1, 3, 2, 2], F32)},
    [constant('weight', np.linspace(-0.4, 0.6, 24).reshape(3, 2, 2, 2)),
     constant('conv_bias', [-0.2, 0.1, 0.3]),
     constant('scale', [0.5, 1.2, 1.7]), constant('bias', [-0.1, 0.3, -0.2]),
     constant('mean', [0.2, -0.4, 0.1]), constant('var', [0.5, 0.25, 1.2])], write=False)
# `capture` is `lower` with the arguments (the graph input, then each parameter's value) and the
# outputs a run gave for them. The declared types name each traced variable by its Python id in
# their "origin", which differs between two traces, so the origins are compared with the ids left
# out.
first = onnx.load(work / 'model.onnx')
first_outputs = ReferenceEvaluator(first).run(None, {'x': x})
captured = bridge.capture(first, x, outputs=first_outputs)
lowered = bridge.lower(first)
def without_ids(document):
    import copy, re
    document = copy.deepcopy(document)
    for declared in document.get('declared_types', []):
        declared['origin'] = re.sub(r'id=[0-9]+', 'id=', declared['origin'])
    return document
assert without_ids({k: v for k, v in captured.items()
                    if k not in ('arguments', 'reference_outputs')}) == without_ids(lowered)
first_graph = bridge.function(first).graph
first_arguments = [x] + [first_graph.constants[n] for n in first_graph.parameters]
assert [(a['dtype'], a['shape'], a['bits']) for a in captured['arguments']] == [
    ('float32', list(np.shape(v)), words(np.asarray(v))) for v in first_arguments]
assert [(o['dtype'], o['shape'], o['bits']) for o in captured['reference_outputs']] == [
    ('float32', list(np.shape(y)), words(np.asarray(y))) for y in first_outputs]
# Every elementwise operator, a broadcast operand, Max of three operands, Concat and Transpose.
unary = ['Relu', 'Tanh', 'Sigmoid', 'Exp', 'Sin', 'Cos', 'Abs']
x = np.linspace(-1.1, 1.3, 6, dtype=np.float32).reshape(2, 3)
model('elementwise', [node(op, ['x'], op.lower()) for op in unary] + [
    node('Log', ['exp'], 'log'), node('Sqrt', ['abs'], 'sqrt'),
    node('Reciprocal', ['exp'], 'reciprocal'), node('Add', ['x', 'offset'], 'add'),
    node('Sub', ['relu', 'tanh'], 'sub'), node('Mul', ['sigmoid', 'sin'], 'mul'),
    node('Max', ['cos', 'abs', 'offset'], 'max'), node('Min', ['sqrt', 'reciprocal'], 'min'),
    node('Concat', [op.lower() for op in unary] + ['log', 'sqrt', 'reciprocal', 'add', 'sub',
         'mul', 'max', 'min'], 'joined', axis=0),
    node('Transpose', ['joined'], 'y')], {'x': x}, {'y': ([3, 30], F32)},
    [constant('offset', [0.25, -0.5, 1.0])])
# Matrix products with broadcast batches and vectors, the reductions, Flatten, Gemm, Reshape.
x = np.linspace(-1.0, 1.2, 24, dtype=np.float32).reshape(2, 3, 4)
model('tensor', [node('MatMul', ['x', 'w'], 'product'),
    node('MatMul', ['v', 'product'], 'left'), node('MatMul', ['product', 'u'], 'right'),
    node('Softmax', ['product'], 'softmax', axis=1),
    node('ReduceSum', ['softmax', 'axes02'], 'sum', keepdims=0),
    node('ReduceMean', ['product'], 'mean', axes=[2], keepdims=1),
    node('Sub', ['product', 'mean'], 'centered'),
    node('Flatten', ['centered'], 'rows', axis=2),
    node('Gemm', ['rows', 'b', 'c'], 'gemm', transB=1),
    node('Reshape', ['gemm', 'flat'], 'g'), node('Reshape', ['sum', 'flat'], 's'),
    node('Reshape', ['left', 'flat'], 'l'), node('Reshape', ['right', 'flat'], 'r'),
    node('Concat', ['g', 's', 'l', 'r'], 'y', axis=0)], {'x': x}, {'y': ([43], F32)},
    [constant('w', np.linspace(-0.5, 0.5, 20).reshape(4, 5)),
     constant('v', [0.3, -0.2, 0.9]), constant('u', [1.0, -1.0, 0.5, 0.25, 2.0]),
     constant('axes02', [0, 2], np.int64),
     constant('b', np.linspace(1.0, -1.0, 20).reshape(4, 5)), constant('c', [0.5]),
     constant('flat', [-1], np.int64)])
# A batch of two grouped, strided, dilated and padded convolutions, then batch normalization of
# the rank-4 result; the convolutions without bias before Softmax's coercion of opset 11, which
# onnx.reference skips (it normalizes along the axis only), so its reference follows the schema.
x = np.sin(np.arange(200, dtype=np.float32)).reshape(2, 4, 5, 5)
kernel = np.cos(np.arange(108)).reshape(6, 2, 3, 3).astype(np.float32)
conv = dict(group=2, strides=[2, 1], pads=[1, 1, 0, 1], dilations=[1, 2])
model('batched', [node('Conv', ['x', 'kernel', 'conv_bias'], 'conv', **conv),
    node('BatchNormalization', ['conv', 'scale', 'bias', 'mean', 'var'], 'y', epsilon=1e-3)],
    {'x': x}, {'y': ([2, 6, 2, 3], F32)},
    [constant('kernel', kernel), constant('conv_bias', np.linspace(-0.2, 0.3, 6)),
     constant('scale', np.linspace(0.5, 1.5, 6)), constant('bias', np.linspace(-0.3, 0.3, 6)),
     constant('mean', np.linspace(-0.1, 0.1, 6)), constant('var', np.linspace(0.2, 1.2, 6))])
def coerced_softmax(z):
    rows = z.reshape(z.shape[0], -1)
    e = np.exp(rows - rows.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).reshape(z.shape)
convolved = ReferenceEvaluator(build('conv', [node('Conv', ['x', 'kernel'], 'y', **conv)],
    {'x': x}, {'y': ([2, 6, 2, 3], F32)}, [constant('kernel', kernel)])).run(None, {'x': x})[0]
model('coerced', [node('Conv', ['x', 'kernel'], 'conv', **conv),
    node('Softmax', ['conv'], 'y', axis=1)], {'x': x}, {'y': ([2, 6, 2, 3], F32)},
    [constant('kernel', kernel)], opset=11,
    reference=lambda x: [coerced_softmax(convolved)])
# A convolution whose weight is computed in the graph from a second graph input.
w = np.cos(np.arange(36, dtype=np.float32)).reshape(2, 2, 3, 3)
model('computed', [node('Mul', ['w', 'half'], 'weight'),
    node('Conv', ['x', 'weight'], 'y', pads=[1, 1, 1, 1])],
    {'x': np.sin(np.arange(50, dtype=np.float32)).reshape(1, 2, 5, 5), 'w': w},
    {'y': ([1, 2, 5, 5], F32)}, [constant('half', [0.5])])
# Activations, each on the same vector, Erf and the exact GELU on FloatLib's erf among them.
x = np.linspace(-3.0, 3.0, 12, dtype=np.float32).reshape(3, 4)
activations = [('HardSwish', {}), ('HardSigmoid', {'alpha': 0.3, 'beta': 0.4}),
               ('LeakyRelu', {'alpha': 0.1}), ('Elu', {'alpha': 0.7}), ('Selu', {}),
               ('Celu', {'alpha': 1.3}), ('Softplus', {}), ('Softsign', {}), ('Mish', {}),
               ('Gelu', {'approximate': 'tanh'}), ('ThresholdedRelu', {'alpha': 0.5}),
               ('Gelu', {}), ('Erf', {}), ('Relu', {})]
model('activations', [node(op, ['x'], f'a{i}', **attrs) for i, (op, attrs) in
                      enumerate(activations)] +
      [node('Clip', ['x', 'low', 'high'], 'clip'), node('PRelu', ['x', 'slope'], 'prelu'),
       node('Concat', [f'a{i}' for i in range(len(activations))] + ['clip', 'prelu'], 'y',
            axis=0)], {'x': x}, {'y': ([48, 4], F32)},
      [constant('low', -1.5), constant('high', 2.0), constant('slope', [0.1, 0.2, 0.3, 0.4])],
      opset=20)
# Every activation with an IR operator is that operator, so it has the operator's rule, pullback
# (PyTorch's at a kink: ReLU's slope 0 at 0) and backend entries; Clip's known bounds are frozen
# scalars, not state.
tags = {n['op']['record']['tag'] for n in json.loads((work / 'activations.json').read_text())[
    'artifact']['nodes'] if 'op' in n}
assert {'relu', 'leakyReLU', 'elu', 'softplus', 'gelu', 'clamp', 'erf'} <= tags, tags
assert 'maximum' not in tags, tags
# Extreme inputs, where the naive formulas overflow or lose the result: softplus and Mish beyond
# exp's range in binary32 (88.7), the ELU family and the sigmoids at both ends, softmax and
# log-softmax of far-apart logits and LogSumExp over large, infinite and empty-valued fibers. The
# reference is each function's stable form in binary64, rounded to binary32 (onnx.reference
# computes Softplus as log(exp(x) + 1), infinite from 89 on).
big = np.array([-1000, -100, -89, -20, -1, -1e-8, 0, 1e-8, 1, 20, 88, 89, 100, 1000],
               dtype=np.float32)
def stable(x):
    x = x.astype(np.float64)
    softplus = np.logaddexp(x, 0.0)
    sigmoid = np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) /
                       (1 + np.exp(-np.abs(x))))
    # Selu's default attributes, binary32 values: gamma 1.05070102214813232421875, alpha
    # 1.67326319217681884765625.
    selu = 1.05070102214813232421875 * np.where(x > 0, x, 1.67326319217681884765625 * np.expm1(x))
    return np.concatenate([softplus, x * np.tanh(softplus), sigmoid,
                           np.where(x > 0, x, 0.7 * np.expm1(x)), selu,
                           np.where(x > 0, x, 1.3 * np.expm1(x / 1.3)),
                           np.where(x > 0, x, 0.1 * x), np.maximum(x, 0),
                           np.clip(0.2 * x + 0.5, 0, 1), x * np.clip(x / 6 + 0.5, 0, 1)])
rows = np.array([[-1e30, 1e30, 0.0], [100.0, 90.0, 89.0]], dtype=np.float32)
lse = np.array([[100.0, 90.0, 89.0], [-np.inf, -np.inf, -np.inf], [np.inf, 1.0, 2.0],
                [-1e30, 3.0, 1e30]], dtype=np.float32)
def stable_rows(x, lse):
    x, lse = x.astype(np.float64), lse.astype(np.float64)
    shifted = x - x.max(axis=1, keepdims=True)
    log_softmax = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    top = np.where(np.isinf(lse), -np.inf, lse).max(axis=1, keepdims=True)
    top = np.where(np.isinf(top), 0.0, top)
    with np.errstate(divide='ignore'):
        logsumexp = (np.log(np.exp(lse - top).sum(axis=1, keepdims=True)) + top).reshape(-1)
    return np.concatenate([np.exp(log_softmax).reshape(-1), log_softmax.reshape(-1), logsumexp])
model('extremes', [node(op, ['x'], f'e{i}', **attrs) for i, (op, attrs) in enumerate(
    [('Softplus', {}), ('Mish', {}), ('Sigmoid', {}), ('Elu', {'alpha': 0.7}), ('Selu', {}),
     ('Celu', {'alpha': 1.3}), ('LeakyRelu', {'alpha': 0.1}), ('Relu', {}), ('HardSigmoid', {}),
     ('HardSwish', {})])] +
    [node('Concat', [f'e{i}' for i in range(10)], 'y', axis=0)],
    {'x': big}, {'y': ([140], F32)}, [], opset=18, compare=1e-5,
    reference=lambda x: [stable(x).astype(np.float32)])
model('extreme_rows', [node('Softmax', ['x'], 's', axis=1), node('LogSoftmax', ['x'], 'l', axis=1),
    node('ReduceLogSumExp', ['lse', 'axis1'], 'r', keepdims=0),
    node('Flatten', ['s'], 'fs', axis=0), node('Flatten', ['l'], 'fl', axis=0),
    node('Unsqueeze', ['r', 'axis0'], 'fr'),
    node('Concat', ['fs', 'fl', 'fr'], 'y', axis=1)],
    {'x': rows, 'lse': lse}, {'y': ([1, 16], F32)},
    [constant('axis1', [1], np.int64), constant('axis0', [0], np.int64)], opset=18, compare=1e-5,
    reference=lambda x, lse: [stable_rows(x, lse).astype(np.float32).reshape(1, 16)])
# Softmax and LogSoftmax are the IR's own operators too.
tags = {n['op']['record']['tag'] for n in json.loads((work / 'extreme_rows.json').read_text())[
    'artifact']['nodes'] if 'op' in n}
assert {'softmax', 'logSoftmax'} <= tags, tags
# Slice: the schema clamps a negative step's start to [0, n - 1] (Slice-13), so a start below -n
# starts at the first entry, where onnx.reference returns nothing and onnxruntime the first entry;
# an empty range, steps of every sign and starts and ends beyond both ends.
x5 = np.arange(1, 6, dtype=np.float32)
x3 = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
model('slices', [node('Slice', ['x', 's0', 'e0', 'a0', 't0'], 'p'),
    node('Slice', ['x', 's1', 'e1', 'a0', 't0'], 'q'),
    node('Slice', ['x', 's2', 'e2', 'a0', 't2'], 'r'),
    node('Slice', ['w', 's3', 'e3', 'a3', 't3'], 'u'), node('Flatten', ['u'], 'fu', axis=0),
    node('Unsqueeze', ['p', 'axis0'], 'fp'), node('Unsqueeze', ['q', 'axis0'], 'fq'),
    node('Unsqueeze', ['r', 'axis0'], 'fr'),
    node('Concat', ['fp', 'fq', 'fr', 'fu'], 'y', axis=1)],
    {'x': x5, 'w': x3}, {'y': ([1, 18], F32)},
    [constant('s0', [-100], np.int64), constant('e0', [-200], np.int64),
     constant('a0', [0], np.int64), constant('t0', [-1], np.int64),
     constant('s1', [1], np.int64), constant('e1', [3], np.int64),
     constant('s2', [-100], np.int64), constant('e2', [100], np.int64),
     constant('t2', [1], np.int64),
     constant('s3', [10, -1, 4], np.int64), constant('e3', [-10, -100, 0], np.int64),
     constant('a3', [0, 1, 2], np.int64), constant('t3', [-1, -2, -3], np.int64),
     constant('axis0', [0], np.int64)], compare='words',
    reference=lambda x, w: [np.concatenate([x[0:1], x[1:1], x[0:5],
                                            w[2::-1, 3::-2, 4:0:-3].reshape(-1)]).reshape(1, 18)])
# Steps of magnitude the extent or more read the start alone, on several axes at once: INT64_MIN
# (whose negation int64 lacks) beside INT64_MAX, -2^40 and -2^32, at binary64.
least, most = -2 ** 63, 2 ** 63 - 1
x3542 = np.arange(3 * 5 * 4 * 2, dtype=np.float64).reshape(3, 5, 4, 2)
model('slice_extreme_steps', [node('Slice', ['x', 's', 'e', 'a', 't'], 'p'),
    node('Slice', ['x', 'v', 'w', 'a', 'u'], 'q'), node('Flatten', ['p'], 'fp', axis=0),
    node('Flatten', ['q'], 'fq', axis=0), node('Concat', ['fp', 'fq'], 'y', axis=1)],
    {'x': x3542}, {'y': ([1, 7], TensorProto.DOUBLE)},
    [constant('s', [0, 1, 3, -1], np.int64), constant('e', [most, most, least, least], np.int64),
     constant('a', [0, 1, 2, 3], np.int64), constant('t', [1, 2, least, least], np.int64),
     constant('v', [0, 4, 3, -1], np.int64), constant('w', [most, least, least, least], np.int64),
     constant('u', [most, -2 ** 40, least, -2 ** 32], np.int64)], opset=13, compare='words',
    reference=lambda x: [np.concatenate([x[:, 1::2, 3:4, 1:2].reshape(-1),
                                         x[0:1, 4:5, 3:4, 1:2].reshape(-1)]).reshape(1, 7)])
# Indexing at negative indices, GatherND with a batch axis, and ScatterND and ScatterElements.
x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
model('indexing', [node('Gather', ['x', 'i'], 'g', axis=1),
    node('GatherElements', ['x', 'j'], 'ge', axis=2),
    node('GatherND', ['x', 'k'], 'gn', batch_dims=1), node('GatherND', ['x', 'm'], 'gm'),
    node('ScatterND', ['x', 'n', 'u'], 'sn', reduction='add'),
    node('ScatterElements', ['x', 'o', 'v'], 'se', axis=1),
    node('Flatten', ['g'], 'f0', axis=0), node('Flatten', ['ge'], 'f1', axis=0),
    node('Flatten', ['gn'], 'f2', axis=0), node('Flatten', ['gm'], 'f3', axis=0),
    node('Flatten', ['sn'], 'f4', axis=0), node('Flatten', ['se'], 'f5', axis=0),
    node('Concat', [f'f{i}' for i in range(6)], 'y', axis=1)], {'x': x}, {'y': (None, F32)},
    [constant('i', [[-1, 0], [2, -3]], np.int64),
     constant('j', np.array([[[3, -1], [0, 2], [1, 1]]] * 2), np.int64),
     constant('k', [[[1, 3], [0, -1]], [[2, 2], [-3, 0]]], np.int64),
     constant('m', [[1, 2], [0, -1]], np.int64), constant('n', [[1, 2], [0, -1]], np.int64),
     constant('u', np.full((2, 4), 7.0)), constant('o', np.array([[[2, 0, -1, 1]]] * 2), np.int64),
     constant('v', np.full((2, 1, 4), -5.0))], opset=18, compare='words')
# Resize: separable taps at every coordinate transformation, nearest rule and interpolation mode;
# Upsample at opset 9; ConvTranspose with strides, asymmetric pads, output padding and dilation,
# with groups and SAME_UPPER, and with output_shape.
img = np.sin(np.arange(2 * 3 * 5 * 7, dtype=np.float32) * 0.37).reshape(2, 3, 5, 7)
resizes = [('linear', 'half_pixel', None, 'sizes', [2, 3, 11, 4], {}),
           ('linear', 'pytorch_half_pixel', None, 'scales', [1, 1, 2.0, 0.6], {}),
           ('linear', 'align_corners', None, 'sizes', [2, 3, 9, 13], {}),
           ('nearest', 'asymmetric', 'floor', 'scales', [1, 1, 2.0, 0.6], {}),
           ('nearest', 'half_pixel', 'round_prefer_ceil', 'sizes', [2, 3, 11, 4], {}),
           ('cubic', 'half_pixel', None, 'sizes', [2, 3, 11, 4], {'exclude_outside': 1}),
           ('linear', 'half_pixel', None, 'sizes', [2, 3, 2, 3], {'antialias': 1})]
resize_nodes, resize_inits = [], []
for r, (mode, transform, nearest, how, target, extra) in enumerate(resizes):
    attrs = dict(mode=mode, coordinate_transformation_mode=transform, **extra)
    if nearest:
        attrs['nearest_mode'] = nearest
    operands = ['x', '', f't{r}', ''] if how == 'scales' else ['x', '', '', f't{r}']
    resize_inits.append(constant(f't{r}', target, np.float32 if how == 'scales' else np.int64))
    resize_nodes += [node('Resize', operands, f'r{r}', **attrs),
                     node('Flatten', [f'r{r}'], f'f{r}', axis=0)]
model('resize', resize_nodes + [node('Concat', [f'f{r}' for r in range(len(resizes))], 'y',
                                     axis=1)],
      {'x': img}, {'y': (None, F32)}, resize_inits, opset=19, compare=1e-5)
model('upsample', [node('Upsample', ['x', 'scales'], 'y', mode='nearest')], {'x': img},
      {'y': ([2, 3, 10, 21], F32)}, [constant('scales', [1, 1, 2, 3])], opset=9, compare='words')
w = np.cos(np.arange(3 * 2 * 3 * 3, dtype=np.float32)).reshape(3, 2, 3, 3)
wg = np.cos(np.arange(4 * 3 * 2 * 3, dtype=np.float32)).reshape(4, 3, 2, 3)
xg = np.sin(np.arange(2 * 4 * 5 * 6, dtype=np.float32)).reshape(2, 4, 5, 6)
model('conv_transpose', [node('ConvTranspose', ['x', 'w', 'b'], 'y', strides=[2, 2],
                              pads=[1, 0, 0, 1], output_padding=[1, 0], dilations=[1, 2])],
    {'x': img}, {'y': (None, F32)}, [constant('w', w), constant('b', [0.1, -0.2])], compare=1e-4)
# onnx.reference does not run a grouped ConvTranspose, so PyTorch's transposed convolution
# without padding, cropped by the pads, is the reference: SAME_UPPER pads nothing here, and
# output_shape [9, 12] pads (1, 0) and (1, 0), the larger half first, as onnxruntime does.
import torch
def grouped(xg, crop):
    full = torch.nn.functional.conv_transpose2d(torch.tensor(xg, dtype=torch.float64),
        torch.tensor(wg, dtype=torch.float64), stride=crop[0], groups=2).numpy()
    (lo0, hi0), (lo1, hi1) = crop[1]
    return full[:, :, lo0:full.shape[2] - hi0, lo1:full.shape[3] - hi1].astype(np.float32)
model('conv_transpose_groups', [
    node('ConvTranspose', ['xg', 'wg'], 'c', strides=[2, 3], group=2, auto_pad='SAME_UPPER'),
    node('ConvTranspose', ['xg', 'wg'], 'd', strides=[2, 2], group=2, output_shape=[9, 12]),
    node('Flatten', ['c'], 'fc', axis=0), node('Flatten', ['d'], 'fd', axis=0),
    node('Concat', ['fc', 'fd'], 'y', axis=1)], {'xg': xg},
    {'y': ([1, 2 * 6 * 10 * 18 + 2 * 6 * 9 * 12], F32)}, [constant('wg', wg)], compare=1e-4,
    reference=lambda xg: [np.concatenate([
        grouped(xg, ([2, 3], [(0, 0), (0, 0)])).reshape(1, -1),
        grouped(xg, ([2, 2], [(1, 0), (1, 0)])).reshape(1, -1)], axis=1)])
# A transposed convolution whose stride of 2^32 lies along an axis of one input entry, where it
# only bounds the output padding: the rule passes it on clamped to the output padding plus one,
# so the importer's JAX function runs it (XLA stopped the process with SIGFPE at 2^32), and so
# does Lean. The reference is PyTorch's transposed convolution at stride (2, 1).
x1 = np.sin(np.arange(8, dtype=np.float32)).reshape(1, 2, 1, 4)
w1 = np.cos(np.arange(12, dtype=np.float32)).reshape(2, 3, 2, 1)
def transposed(x):
    return [torch.nn.functional.conv_transpose2d(torch.tensor(x, dtype=torch.float64),
        torch.tensor(w1, dtype=torch.float64), stride=(2, 1),
        output_padding=(1, 0)).numpy().astype(np.float32)]
model('conv_transpose_wide', [node('ConvTranspose', ['x', 'w'], 'y', strides=[2 ** 32, 1],
                                   output_padding=[1, 0])], {'x': x1}, {'y': ([1, 3, 3, 4], F32)},
      [constant('w', w1)], compare=1e-5, reference=transposed)
eager = bridge.function(work / 'conv_transpose_wide.onnx')(x1, w1)[0]
assert np.allclose(np.asarray(eager), transposed(x1)[0], atol=1e-5), np.asarray(eager)
# Split at opset 18 into ceil-sized parts, the last possibly empty: 4 into 3 is [2, 2, 0], as
# onnxruntime and onnx.reference split.
model('split18', [node('Split', ['x'], ['a', 'b'], num_outputs=2),
    node('Concat', ['b', 'a'], 'y', axis=0)], {'x': x5}, {'y': ([5], F32)}, [], opset=18,
    compare='words', reference=lambda x: [np.concatenate([x[3:], x[:3]])])
x4 = np.arange(1, 5, dtype=np.float32)
model('split18_empty', [node('Split', ['x'], ['a', 'b', 'c'], num_outputs=3),
    node('Concat', ['c', 'b', 'a'], 'y', axis=0)], {'x': x4}, {'y': ([4], F32), 'c': ([0], F32)},
    [], opset=18, compare='words',
    reference=lambda x: [np.concatenate([x[2:], x[:2]]), np.zeros(0, np.float32)])
# Resize and Upsample extents from binary32 scales as onnxruntime computes them: the product of
# the extent and the scale rounded in binary32, truncated. torch.onnx writes F.interpolate's
# scale_factor=(1.4, 0.7) on 5 x 7 as the scales [1, 1, 1.4f, 0.7f] and declares onnxruntime's
# [7, 4]; onnx.reference and ONNX shape inference multiply in binary64 and say 6 (so the model is
# checked without strict shape inference). The reference is PyTorch's bilinear interpolation, and
# for Upsample (nearest, floor) the rows floor(y / scale), with the output declared at its rank
# only, so the import's own extents are compared.
x57 = np.sin(np.arange(2 * 5 * 7, dtype=np.float32) * 0.41).reshape(1, 2, 5, 7)
def interpolated(x):
    return [torch.nn.functional.interpolate(torch.tensor(x, dtype=torch.float64),
        scale_factor=(1.4, 0.7), mode='bilinear', align_corners=False).numpy().astype(np.float32)]
model('resize_scales', [node('Resize', ['x', '', 'scales'], 'y', mode='linear',
                             coordinate_transformation_mode='pytorch_half_pixel')],
      {'x': x57}, {'y': ([1, 2, 7, 4], F32)}, [constant('scales', [1, 1, 1.4, 0.7])], opset=19,
      compare=1e-5, reference=interpolated, strict=False)
def floors(x, scales):
    rows = np.floor(np.arange(7) / np.float64(np.float32(scales[0]))).astype(np.int64)
    columns = np.floor(np.arange(7) / np.float64(np.float32(scales[1]))).astype(np.int64)
    return [x[:, :, rows][:, :, :, columns]]
model('upsample_scales', [node('Upsample', ['x', 'scales'], 'y', mode='nearest')], {'x': x57},
      {'y': (['n', 'c', 'h', 'w'], F32)}, [constant('scales', [1, 1, 1.4, 1.1])], opset=9,
      compare='words', reference=lambda x: floors(x, (1.4, 1.1)))
# A declared extent is taken where one of the three rules gives it: torch.onnx's dynamo exporter
# declares PyTorch's int(15 * 4.2) = 63 rows for F.interpolate(scale_factor=(4.2, 1.5)), where
# onnxruntime and onnx.reference compute 62 from the binary32 scale. The reference is PyTorch's
# bilinear interpolation in binary64.
x15 = np.cos(np.arange(2 * 15 * 6, dtype=np.float32) * 0.29).reshape(1, 2, 15, 6)
model('resize_declared', [node('Resize', ['x', '', 'scales'], 'y', mode='linear',
                               coordinate_transformation_mode='half_pixel')],
      {'x': x15}, {'y': ([1, 2, 63, 9], F32)}, [constant('scales', [1, 1, 4.2, 1.5])], opset=18,
      compare=1e-5, strict=False, reference=lambda x: [torch.nn.functional.interpolate(
          torch.tensor(x, dtype=torch.float64), scale_factor=(4.2, 1.5), mode='bilinear',
          align_corners=False).numpy().astype(np.float32)])
# The rules on a grid of decimal scale factors (k / 100, 1 / k, k / 8) at extents up
# to 64: onnxruntime's binary32 product is the first, onnx.reference's binary64 product of the
# binary32 scale the second, and PyTorch's int(n * s) of the decimal factor among the third's.
grid = sorted({k / 100 for k in range(1, 1001)} | {1 / k for k in range(2, 21)} |
              {k / 8 for k in range(1, 65)})
for n in range(1, 65):
    for s in grid:
        f = np.float32(s)
        (_, runtime, _), (_, reference, _), (_, pytorch, _) = geometry.scaled_extents(None, n, s)
        assert list(runtime) == [int(np.float32(np.float32(n) * f))], (n, s)
        assert list(reference) == [int(n * float(f))] and int(n * s) in pytorch, (n, s)
# Sizes that the graph computes from a Constant node by a floating operation and then a conversion
# and a concatenation, as the TorchScript exporter writes F.interpolate(recompute_scale_factor=
# True): every operand of the Cast and the Concat is known, so the sizes are known at import.
x34 = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
model('known_sizes', [node('Shape', ['x'], 'shape'),
    node('Slice', ['shape', 'zero', 'two'], 'leading'),
    node('Constant', [], 'spatial', value=constant('spatial', [6.4, 8.9])),
    node('Floor', ['spatial'], 'floored'),
    node('Cast', ['floored'], 'counts', to=TensorProto.INT64),
    node('Concat', ['leading', 'counts'], 'sizes', axis=0),
    node('Resize', ['x', '', '', 'sizes'], 'y', mode='nearest')], {'x': x34},
    {'y': ([1, 1, 6, 8], F32)}, [constant('zero', [0], np.int64), constant('two', [2], np.int64)],
    opset=13, compare='words')
# GELU of both approximations takes its formula at the infinities: +inf at +inf and NaN at -inf
# (-inf * 0), as PyTorch, onnxruntime and the schema's body give. The reference is PyTorch's GELU
# in binary64, rounded to binary32.
specials = np.array([-np.inf, np.inf, np.nan, -1e30, 1e30, -0.0, 0.0, -3.0, 3.0], np.float32)
def gelus(x):
    t = torch.tensor(x, dtype=torch.float64)
    return [np.concatenate([torch.nn.functional.gelu(t).numpy(),
        torch.nn.functional.gelu(t, approximate='tanh').numpy()]).astype(np.float32)]
model('gelu_infinities', [node('Gelu', ['x'], 'e'), node('Gelu', ['x'], 't', approximate='tanh'),
    node('Concat', ['e', 't'], 'y', axis=0)], {'x': specials}, {'y': ([18], F32)}, [], opset=20,
    compare=1e-5, reference=gelus)
# Attribute defaults are the schema's binary32 values, at binary64 data too: LeakyRelu's alpha
# 0.01f, HardSigmoid's 0.2f and HardSwish's body constant 1/6 as binary32, word for word.
x64 = np.array([-2.5, -1.0, 0.5, 3.0], dtype=np.float64)
def defaults64(x):
    a, h, w = (np.float64(np.float32(v)) for v in (0.01, 0.2, 1.0 / 6.0))
    return [np.concatenate([np.where(x > 0, x, x * a), np.clip(h * x + 0.5, 0.0, 1.0),
                            x * np.clip(w * x + 0.5, 0.0, 1.0)])]
model('defaults64', [node('LeakyRelu', ['x'], 'l'), node('HardSigmoid', ['x'], 'h'),
    node('HardSwish', ['x'], 'w'), node('Concat', ['l', 'h', 'w'], 'y', axis=0)], {'x': x64},
    {'y': ([12], TensorProto.DOUBLE)}, [], opset=18, compare='words', reference=defaults64)
# Selu-1's defaults (alpha 1.6732f, gamma 1.0507f), not Selu-6's.
xs = np.array([-3.0, -0.5, 0.5, 2.0], dtype=np.float32)
model('selu_v1', [node('Selu', ['x'], 'y')], {'x': xs}, {'y': ([4], F32)}, [], opset=5,
      compare=1e-6, reference=lambda x: [(np.float64(np.float32(1.0507)) * np.where(
          x > 0, x.astype(np.float64), np.float64(np.float32(1.6732)) * np.expm1(
              x.astype(np.float64)))).astype(np.float32)])
# A Gather at indices that are a graph input: an index outside the axis fails when the program
# runs, at the IR's conversion of the words to indices, as onnxruntime raises.
model('gather_at_run', [node('Gather', ['x', 'i'], 'y')], {'x': x5, 'i': np.array([1, 7])},
      {'y': ([2], F32)}, [], compare='fails', reference=lambda x, i: [np.zeros(2, np.float32)])
# A conversion of integer data in the program (Cast of an int64 mask, as in optimum's exports),
# loaded as an imported model and run under the checked interpreter.
mask = np.array([[1, 0, 1, 1]], dtype=np.int64)
model('cast_mask', [node('Cast', ['mask'], 'm', to=F32), node('Mul', ['x', 'm'], 'y')],
      {'x': np.array([[0.5, -1.5, 2.0, 3.25]], np.float32), 'mask': mask}, {'y': ([1, 4], F32)},
      [], compare=1e-6)
# Normalizations.
x = np.cos(np.arange(48, dtype=np.float32) * 0.7).reshape(2, 4, 6)
model('normalizations', [
    node('LayerNormalization', ['x', 'gamma', 'beta'], 'layer', axis=-1, epsilon=1e-3),
    node('InstanceNormalization', ['x', 'channel_scale', 'channel_bias'], 'instance',
         epsilon=1e-2),
    node('GroupNormalization', ['x', 'channel_scale', 'channel_bias'], 'group', num_groups=2),
    node('LogSoftmax', ['x'], 'logsoftmax', axis=1),
    node('Concat', ['layer', 'instance', 'group', 'logsoftmax'], 'y', axis=0)],
    {'x': x}, {'y': ([8, 4, 6], F32)},
    [constant('gamma', np.linspace(0.5, 1.5, 6)), constant('beta', np.linspace(-0.2, 0.2, 6)),
     constant('channel_scale', [1.0, 0.5, 2.0, 1.5]),
     constant('channel_bias', [0.0, 0.1, -0.1, 0.2])], opset=21, compare=1e-4)
# Pooling: padding, strides, dilations, ceil_mode and count_include_pad, and the global pools.
x = np.sin(np.arange(98, dtype=np.float32) * 1.3).reshape(2, 1, 7, 7)
model('pooling', [
    node('MaxPool', ['x'], 'max', kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
    node('MaxPool', ['x'], 'ceil', kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1),
    node('MaxPool', ['x'], 'dilated', kernel_shape=[2, 2], dilations=[2, 2]),
    node('AveragePool', ['x'], 'avg', kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
    node('AveragePool', ['x'], 'avg_pad', kernel_shape=[3, 3], strides=[2, 2],
         pads=[1, 1, 1, 1], count_include_pad=1),
    node('AveragePool', ['x'], 'avg_ceil', kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1),
    node('GlobalAveragePool', ['x'], 'gap'), node('GlobalMaxPool', ['x'], 'gmp'),
    node('Flatten', ['max'], 'f0'), node('Flatten', ['ceil'], 'f1'),
    node('Flatten', ['dilated'], 'f2'), node('Flatten', ['avg'], 'f3'),
    node('Flatten', ['avg_pad'], 'f4'), node('Flatten', ['avg_ceil'], 'f5'),
    node('Flatten', ['gap'], 'f6'), node('Flatten', ['gmp'], 'f7'),
    node('Concat', ['f0', 'f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7'], 'y', axis=1)],
    {'x': x}, {'y': ([2, 16 + 16 + 25 + 16 + 16 + 16 + 1 + 1], F32)}, [])
# Reductions over axes given as inputs (opset 18).
x = np.linspace(0.1, 2.4, 24, dtype=np.float32).reshape(2, 3, 4)
reductions = ['ReduceMax', 'ReduceMin', 'ReduceProd', 'ReduceL1', 'ReduceL2', 'ReduceSumSquare',
              'ReduceLogSum', 'ReduceLogSumExp']
model('reductions', [node(op, ['x', 'axes'], f'r{i}', keepdims=0)
                     for i, op in enumerate(reductions)] +
      [node('ArgMax', ['x'], 'argmax', axis=1, keepdims=0),
       node('Cast', ['argmax'], 'argmax_f', to=F32),
       node('Concat', [f'r{i}' for i in range(len(reductions))] + ['argmax_f'], 'y', axis=0)],
      {'x': x}, {'y': ([18, 4], F32)}, [constant('axes', [1], np.int64)], opset=18,
      compare=1e-4)
# Data movement and indexing.
x = np.arange(24, dtype=np.float32).reshape(2, 3, 4) * 0.5 - 3.0
model('movement', [
    node('Slice', ['x', 'starts', 'ends', 'slice_axes', 'steps'], 'sliced'),
    node('Split', ['x', 'split'], ['s0', 's1'], axis=2),
    node('Unsqueeze', ['s0', 'zero'], 'u'), node('Squeeze', ['u', 'zero'], 'q'),
    node('Expand', ['row', 'expand_shape'], 'expanded'),
    node('Tile', ['row', 'repeats'], 'tiled'),
    node('Pad', ['s1', 'pads', 'pad_value'], 'padded', mode='constant'),
    node('Pad', ['s1', 'pads'], 'reflected', mode='reflect'),
    node('Pad', ['s1', 'pads'], 'edged', mode='edge'),
    node('Gather', ['x', 'indices'], 'gathered', axis=1),
    node('GatherElements', ['x', 'elements'], 'elements_out', axis=2),
    node('Less', ['x', 'zero_f'], 'negative'), node('Where', ['negative', 'x', 'zero_f'], 'where'),
    node('Trilu', ['x'], 'upper', upper=1), node('CumSum', ['x', 'cum_axis'], 'cum', exclusive=1),
    node('Einsum', ['x', 'x'], 'gram', equation='bij,bkj->bik'),
    node('TopK', ['x', 'k'], ['top', 'top_index'], axis=-1),
    node('Cast', ['top_index'], 'top_index_f', to=F32),
    node('DepthToSpace', ['quad'], 'space', blocksize=2),
    node('Flatten', ['sliced'], 'f0', axis=0), node('Flatten', ['q'], 'f1', axis=0),
    node('Flatten', ['expanded'], 'f2', axis=0), node('Flatten', ['tiled'], 'f3', axis=0),
    node('Flatten', ['padded'], 'f4', axis=0), node('Flatten', ['reflected'], 'f5', axis=0),
    node('Flatten', ['edged'], 'f6', axis=0), node('Flatten', ['gathered'], 'f7', axis=0),
    node('Flatten', ['elements_out'], 'f8', axis=0), node('Flatten', ['where'], 'f9', axis=0),
    node('Flatten', ['upper'], 'f10', axis=0), node('Flatten', ['cum'], 'f11', axis=0),
    node('Flatten', ['gram'], 'f12', axis=0), node('Flatten', ['top'], 'f13', axis=0),
    node('Flatten', ['top_index_f'], 'f14', axis=0), node('Flatten', ['space'], 'f15', axis=0),
    node('Concat', [f'f{i}' for i in range(16)], 'y', axis=1)],
    {'x': x}, {'y': (None, F32)},
    [constant('starts', [2, 3], np.int64), constant('ends', [-10, 0], np.int64),
     constant('slice_axes', [1, 2], np.int64), constant('steps', [-1, -2], np.int64),
     constant('split', [2, 2], np.int64), constant('zero', [0], np.int64),
     constant('row', [[1.0, 2.0, 3.0]]), constant('expand_shape', [4, 3], np.int64),
     constant('repeats', [2, 2], np.int64), constant('pads', [0, 0, 1, 0, 0, 1], np.int64),
     constant('pad_value', 7.0), constant('indices', [[2, 0], [-1, 1]], np.int64),
     constant('elements', np.tile(np.array([3, 0, 1], np.int64), (2, 3, 1)), np.int64),
     constant('zero_f', 0.0), constant('cum_axis', 2, np.int64), constant('k', [2], np.int64),
     constant('quad', np.arange(16).reshape(1, 4, 2, 2))])
# Shape computations folded at import: the batch dimension from Shape, a Range of it, a
# ConstantOfShape, a Reshape to a shape concatenated from Gather of a Shape, and an If decided at
# import.
x = np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4)
then_graph = helper.make_graph([node('Neg', ['x'], 'branch')], 'then', [],
                               [helper.make_tensor_value_info('branch', F32, [3, 4])])
else_graph = helper.make_graph([node('Abs', ['x'], 'branch')], 'else', [],
                               [helper.make_tensor_value_info('branch', F32, [3, 4])])
model('folded_shapes', [
    node('Shape', ['x'], 'shape'), node('Gather', ['shape', 'zero'], 'rows', axis=0),
    node('Gather', ['shape', 'one'], 'columns', axis=0),
    node('Mul', ['rows', 'columns'], 'size'), node('Unsqueeze', ['size', 'axis0'], 'flat_shape'),
    node('Reshape', ['x', 'flat_shape'], 'flat'),
    node('Range', ['zero', 'size', 'one'], 'positions'),
    node('Cast', ['positions'], 'positions_f', to=F32), node('Add', ['flat', 'positions_f'], 'p'),
    node('ConstantOfShape', ['flat_shape'], 'ones', value=helper.make_tensor('v', F32, [1],
                                                                            [1.0])),
    node('Sub', ['p', 'ones'], 'q'),
    node('Greater', ['rows', 'one'], 'many'),
    node('If', ['many'], 'chosen', then_branch=then_graph, else_branch=else_graph),
    node('Flatten', ['chosen'], 'chosen_flat', axis=0), node('Squeeze', ['chosen_flat', 'axis0'],
                                                             'chosen_row'),
    node('Concat', ['q', 'chosen_row'], 'y', axis=0)],
    {'x': x}, {'y': ([24], F32)},
    [constant('zero', 0, np.int64), constant('one', 1, np.int64), constant('axis0', [0], np.int64)],
    compare='words')
# Exact words at binary64, binary16 and bfloat16: sums and products round once in the source
# format.
for label, dtype in [('double', np.float64), ('half', np.float16),
                     ('bfloat', helper.tensor_dtype_to_np_dtype(TensorProto.BFLOAT16))]:
    x = np.array([0.1, -2.5, 3.0e-5, 7.0], dtype=dtype)
    model(label, [node('Add', ['x', 'c'], 'sum'), node('Mul', ['sum', 'x'], 'y')], {'x': x},
          {'y': ([4], element_type(x))}, [constant('c', [0.2, 1.0 / 3.0, -1.0e-5, 65.0], dtype)],
          compare='words')
# Integer arithmetic wraps at its width, and integer division truncates toward zero.
for label, dtype in [('uint8', np.uint8), ('int64', np.int64)]:
    x = np.array([250, 7, 100, 3], dtype=dtype)
    model(label, [node('Add', ['x', 'c'], 'sum'), node('Div', ['sum', 'd'], 'y')], {'x': x},
          {'y': ([4], element_type(x))}, [constant('c', [10, 1, 200, 2], dtype),
                                          constant('d', [3, 2, 7, 2], dtype)],
          compare='words', reference=lambda x, dtype=dtype: [
              ((x + np.array([10, 1, 200, 2], dtype)).astype(dtype) //
               np.array([3, 2, 7, 2], dtype)).astype(dtype)])
# BatchNormalization's default epsilon is the binary32 attribute 1e-5f, at binary64 too: the
# normalizations with and without the explicit default agree word for word.
x = np.array([[1.0, 2.0], [3.0, -4.0]], dtype=np.float64).reshape(2, 2, 1)
bn = ['x', 'scale', 'bias', 'mean', 'var']
model('epsilon', [node('BatchNormalization', bn, 'default'),
    node('BatchNormalization', bn, 'explicit', epsilon=1e-5),
    node('Sub', ['default', 'explicit'], 'y')], {'x': x}, {'y': ([2, 2, 1], TensorProto.DOUBLE)},
    [constant('scale', [1.0, 1.0], np.float64), constant('bias', [0.0, 0.0], np.float64),
     constant('mean', [0.0, 0.0], np.float64), constant('var', [0.0, 0.0], np.float64)],
    compare='words')
# Signed zeros, a subnormal, infinities and NaN payloads survive in binary32 and bfloat16.
for label, dtype, bits in [('exceptional', np.float32, [0x80000000, 0x00000001, 0x7f800000,
                                                        0xff800000, 0x7fc00123, 0xffa00001]),
                           ('exceptional_bf16', helper.tensor_dtype_to_np_dtype(
                               TensorProto.BFLOAT16), [0x8000, 0x0001, 0x7f80, 0xff80, 0x7fc3,
                                                       0xffa1])]:
    word = {np.dtype(np.float32): np.uint32}.get(np.dtype(dtype), np.uint16)
    special = np.array(bits, dtype=word).view(dtype)
    x = np.array([1.5, -0.0], dtype=dtype)
    model(label, [node('Concat', ['x', 'special'], 'y', axis=0)], {'x': x},
          {'y': ([8], element_type(x))}, [numpy_helper.from_array(special, name='special')],
          compare='words', reference=lambda x, special=special: [np.concatenate([x, special])])
# Mixed element types: a binary32 result beside a binary64 initializer returned directly.
model('mixed', [node('Relu', ['x'], 'y')], {'x': np.array([-1.0, 2.0], dtype=np.float32)},
      {'y': ([2], F32), 'c': ([1], TensorProto.DOUBLE)},
      [constant('c', [1.0 + 2.0 ** -30], np.float64)], compare='words')
# Opset 6 broadcasting: B placed from `axis`, or along the trailing axes without it.
x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
model('opset6', [node('Add', ['x', 'b'], 'sum', broadcast=1, axis=0),
    node('Mul', ['sum', 'c'], 'y', broadcast=1)], {'x': x}, {'y': ([2, 2], F32)},
    [constant('b', [10.0, 20.0]), constant('c', [1.0, -1.0])], opset=6, compare='words',
    reference=lambda x: [(x + np.array([[10.0], [20.0]], dtype=np.float32)) *
                         np.array([[1.0, -1.0]], dtype=np.float32)])
# IEEE maximum and minimum: NaN wins, +0 is above -0, whatever the operand order.
def ieee(a, b, larger):
    if math.isnan(a) or math.isnan(b):
        return math.nan
    if a == b == 0 and larger:
        return 0.0 if math.copysign(1, a) > 0 or math.copysign(1, b) > 0 else -0.0
    if a == b == 0:
        return -0.0 if math.copysign(1, a) < 0 or math.copysign(1, b) < 0 else 0.0
    return max(a, b) if larger else min(a, b)
x = np.array([math.nan, -0.0, 0.0, 1.0, -1.0, 0.0], dtype=np.float32)
c = np.array([1.0, 0.0, -0.0, math.nan, -2.0, 0.0], dtype=np.float32)
model('extrema', [node('Max', ['x', 'c'], 'a'), node('Max', ['c', 'x'], 'b'),
    node('Min', ['x', 'c'], 'i'), node('Min', ['c', 'x'], 'j'),
    node('Concat', ['a', 'b', 'i', 'j'], 'y', axis=0)], {'x': x}, {'y': ([24], F32)},
    [numpy_helper.from_array(c, name='c')], compare='nan',
    reference=lambda x: [np.array([ieee(float(p), float(q), larger)
                                   for larger, (s, t) in [(True, (x, c)), (True, (c, x)),
                                                          (False, (x, c)), (False, (c, x))]
                                   for p, q in zip(s, t)], dtype=np.float32)])
# One fold over both axes and one division by the entry count, as onnx.reference computes the
# sum 1 and the mean 0.25: a chain over one axis at a time gives 0 for both.
model('folded', [node('ReduceSum', ['x', 'axes'], 'y', keepdims=0),
    node('ReduceMean', ['x'], 'm', axes=[0, 1], keepdims=0)],
      {'x': np.array([[2.0 ** 25, 1.0], [-2.0 ** 25, 1.0]], dtype=np.float32)},
      {'y': ([], F32), 'm': ([], F32)}, [constant('axes', [0, 1], np.int64)], compare='words')
# Concat's default axis is 1 before opset 4.
model('concat_v1', [node('Concat', ['x', 'x'], 'y')], {'x': np.array([[5.0]], dtype=np.float32)},
      {'y': ([1, 2], F32)}, [], opset=3, compare='words',
      reference=lambda x: [np.concatenate([x, x], axis=1)])
def check_case(label, nodes, *, dtype=TensorProto.FLOAT, shape=(1,), out_shape=None,
               initializers=(), domain=None, opset=17, output_dtype=None, error=None,
               defaults=(), bind_defaults=False, extra_inputs=()):
    # `defaults` names the initializers that are also graph inputs, so their defaults.
    graph = helper.make_graph(nodes, label,
        [helper.make_tensor_value_info('x', dtype, shape)] + list(extra_inputs) +
        [helper.make_tensor_value_info(i.name, i.data_type, i.dims) for i in initializers
         if i.name in defaults],
        [helper.make_tensor_value_info('y', output_dtype or dtype, out_shape or shape)],
        initializer=initializers)
    opsets = [helper.make_operatorsetid('', opset)]
    if domain: opsets.append(helper.make_operatorsetid(domain, 1))
    onnx_model = helper.make_model(graph, opset_imports=opsets)
    onnx.checker.check_model(onnx_model, full_check=True)
    try:
        document = bridge.lower(onnx_model, bind_defaults=bind_defaults)
    except Unsupported as exc:
        assert error and error in str(exc), (label, str(exc))
    else:
        assert error is None, label + ': unsupported semantics were accepted'
        (work / (label + '.json')).write_text(json.dumps(document, allow_nan=False))
        manifest.append({'label': label, 'compare': None})
        return document
check_case('raw_sqrt', [helper.make_node('Sqrt', ['x'], ['y'])])
check_case('gather_out_of_range', [helper.make_node('Gather', ['x', 'i'], ['y'])], shape=(5,),
           out_shape=(1,), initializers=[constant('i', [7], np.int64)],
           error='index 7 is outside [-5, 5)')
# Dropout below opset 7 without is_test is in training mode (the schema's default is_test = 0),
# which draws a random mask.
check_case('dropout_v6_default', [helper.make_node('Dropout', ['x'], ['y'])], shape=(3,),
           opset=6, error='training mode')
# A ConvTranspose output padding of at least max(stride, dilation), which onnxruntime and PyTorch
# refuse.
check_case('convt_output_padding', [helper.make_node('ConvTranspose', ['x', 'w'], ['y'],
    strides=[2], output_padding=[2])], shape=(1, 1, 3), out_shape=(1, 1, 8),
    initializers=[constant('w', np.ones((1, 1, 2)))], error='is not below max(stride, dilation)')
# Strides and dilations below 1, or not one per spatial axis, which the schema forbids and
# onnxruntime refuses at load ("Attribute strides must only contain positive values", "has
# incorrect size"): eight cases, a dilation of 0 along a kernel axis of one cell and two lists of
# another length, each refused at import, not written as a document that Lean's checker refuses,
# failed in JAX or XLA, or clamped or cut to the axes. The full check refuses these models too, so
# they are checked without it.
for label, op, attributes, x_shape, w_shape in [
        ('conv_stride_0', 'Conv', {'strides': [0, 1]}, (1, 2, 3, 5), (4, 2, 3, 1)),
        ('conv_dilation_0', 'Conv', {'dilations': [0, 1]}, (1, 2, 3, 5), (4, 2, 3, 1)),
        ('conv_stride_negative', 'Conv', {'strides': [-2, 1]}, (1, 2, 3, 5), (4, 2, 3, 1)),
        ('convt_stride_0', 'ConvTranspose', {'strides': [0, 1]}, (1, 2, 3, 4), (2, 3, 2, 1)),
        ('convt_dilation_0', 'ConvTranspose', {'dilations': [1, 0]}, (1, 2, 3, 4),
         (2, 3, 2, 2)),
        ('convt_stride_negative', 'ConvTranspose', {'strides': [-1, 1]}, (1, 2, 3, 4),
         (2, 3, 2, 1)),
        ('maxpool_stride_0', 'MaxPool', {'kernel_shape': [2, 2], 'strides': [0, 1]},
         (1, 2, 3, 7), None),
        ('avgpool_stride_negative', 'AveragePool', {'kernel_shape': [2, 2], 'strides': [1, -3]},
         (1, 2, 3, 7), None),
        ('conv_dilation_0_one_cell', 'Conv', {'dilations': [1, 0]}, (1, 2, 3, 5), (4, 2, 3, 1)),
        ('conv_strides_rank', 'Conv', {'strides': [2]}, (1, 2, 3, 5), (4, 2, 3, 1)),
        ('maxpool_dilations_rank', 'MaxPool', {'kernel_shape': [2, 2], 'dilations': [1, 1, 1]},
         (1, 2, 3, 7), None)]:
    name = 'strides' if 'strides' in attributes else 'dilations'
    malformed = helper.make_model(helper.make_graph(
        [helper.make_node(op, ['x', 'w'] if w_shape else ['x'], ['y'], **attributes)], label,
        [helper.make_tensor_value_info('x', F32, list(x_shape))],
        [helper.make_tensor_value_info('y', F32, ['n', 'c', 'h', 'w'])],
        [constant('w', np.ones(w_shape))] if w_shape else []),
        opset_imports=[helper.make_operatorsetid('', 17)])
    onnx.checker.check_model(malformed)
    try:
        bridge.lower(malformed)
    except Unsupported as exc:
        assert f'{name} {attributes[name]} are not 2 positive entries, one per spatial axis' in \
            str(exc), (label, str(exc))
    else:
        raise AssertionError(label + ': a malformed stride or dilation was accepted')
# Split at opset 18 whose first parts of ceil(7 / 5) = 2 leave a negative last part, which
# onnxruntime refuses ("Split sizes would produce a negative final split").
split75 = helper.make_model(helper.make_graph([helper.make_node('Split', ['x'],
    [f'y{i}' for i in range(5)], num_outputs=5)], 'split_negative',
    [helper.make_tensor_value_info('x', F32, [7])],
    [helper.make_tensor_value_info(f'y{i}', F32, [f'n{i}']) for i in range(5)]),
    opset_imports=[helper.make_operatorsetid('', 18)])
onnx.checker.check_model(split75)
try:
    bridge.lower(split75)
except Unsupported as exc:
    assert 'leave -1 entries for the last' in str(exc), str(exc)
else:
    raise AssertionError('split_negative: unsupported semantics were accepted')
# A Resize whose output declares an extent that none of the three rules gives (64 rows for 15 at
# 4.2, where onnxruntime and onnx.reference say 62 and PyTorch 62 or 63); shape inference says 62,
# so the model is checked without it.
wrong = helper.make_model(helper.make_graph([helper.make_node('Resize', ['x', '', 'scales'],
    ['y'], mode='linear')], 'resize_extent',
    [helper.make_tensor_value_info('x', F32, [1, 2, 15, 6])],
    [helper.make_tensor_value_info('y', F32, [1, 2, 64, 9])],
    [constant('scales', [1, 1, 4.2, 1.5])]), opset_imports=[helper.make_operatorsetid('', 18)])
onnx.checker.check_model(wrong)
try:
    bridge.lower(wrong)
except Unsupported as exc:
    assert 'is declared with 64 entries along axis 2, which no extent rule gives' in str(exc), \
        str(exc)
else:
    raise AssertionError('resize_extent: an extent that no rule gives was accepted')
# Split at opset 13 into outputs that do not divide the extent, which onnxruntime refuses ("The
# input is not evenly splittable"); shape inference does not check it, so the model is checked
# without it.
uneven = helper.make_model(helper.make_graph([helper.make_node('Split', ['x'], ['y', 'z'])],
    'split_uneven', [helper.make_tensor_value_info('x', F32, [5])],
    [helper.make_tensor_value_info('y', F32, [3]), helper.make_tensor_value_info('z', F32, [2])]),
    opset_imports=[helper.make_operatorsetid('', 13)])
onnx.checker.check_model(uneven)
try:
    bridge.lower(uneven)
except Unsupported as exc:
    assert 'is not split evenly into 2 outputs' in str(exc), str(exc)
else:
    raise AssertionError('split_uneven: unsupported semantics were accepted')
check_case('custom_add',
    [helper.make_node('Add', ['x', 'x'], ['y'], domain='custom.example')],
           domain='custom.example', error="domain 'custom.example'")
check_case('no_rule', [helper.make_node('Hardmax', ['x'], ['y'])],
           error='operator Hardmax (opset 17)')
check_case('dynamic_if', [helper.make_node('If', ['flag'], ['y'], then_branch=helper.make_graph(
        [helper.make_node('Neg', ['x'], ['b'])], 't', [],
        [helper.make_tensor_value_info('b', F32, [1])]),
    else_branch=helper.make_graph([helper.make_node('Abs', ['x'], ['b'])], 'e', [],
        [helper.make_tensor_value_info('b', F32, [1])]))],
    extra_inputs=[helper.make_tensor_value_info('flag', TensorProto.BOOL, [])],
    error='only an If decided at import')
check_case('dynamic_shape', [helper.make_node('Reshape', ['x', 'target'], ['y'])], shape=(2,),
    out_shape=(2,), extra_inputs=[helper.make_tensor_value_info('target', TensorProto.INT64,
                                                                [1])],
    error='not known at import')
check_case('empty_mean', [helper.make_node('ReduceMean', ['x'], ['y'], axes=[1], keepdims=0)],
           shape=(2, 0), out_shape=(2,), error='empty fiber')
check_case('negative_variance',
    [helper.make_node('BatchNormalization', ['x', 'scale', 'bias', 'mean', 'var'], ['y'])],
    shape=(1, 1), initializers=[constant('scale', [1]), constant('bias', [0]),
        constant('mean', [0]), constant('var', [-1])])
for is_test in (0, 1):
    check_case('batchnorm_is_test_' + str(is_test),
        [helper.make_node('BatchNormalization', ['x', 'scale', 'bias', 'mean', 'var'],
                          ['y'], is_test=is_test)], shape=(1, 1), opset=6,
        initializers=[constant('scale', [1]), constant('bias', [0]),
                      constant('mean', [0]), constant('var', [1])],
        error='is_test=0' if not is_test else None)
check_case('opset6_shapes', [helper.make_node('Add', ['x', 'b'], ['y'])], shape=(2, 2),
           opset=6, initializers=[constant('b', [1.0, 2.0])], error='broadcast is 0')
check_case('opset6_singleton', [helper.make_node('Add', ['x', 'b'], ['y'], broadcast=1, axis=0)],
           shape=(2, 3), opset=6, initializers=[constant('b', [[1.0], [2.0]])],
           error='neither one element')
check_case('opset6_extrema', [helper.make_node('Max', ['x', 'b'], ['y'])], shape=(2, 2),
           opset=6, initializers=[constant('b', [1.0, 2.0])], error='broadcasts from opset 8')
# An input with an initializer default is refused, and bound to its default only when asked.
check_case('input_default', [helper.make_node('Add', ['x', 'w'], ['y'])],
           initializers=[constant('w', [1.0])], defaults=('w',), error='initializer defaults')
bound = check_case('input_default_bound', [helper.make_node('Add', ['x', 'w'], ['y'])],
                   initializers=[constant('w', [1.0])], defaults=('w',), bind_defaults=True)
assert bound['sources'][:2] == [['input', None, 'x'], ['default', None, 'w']], bound['sources']
assert [entry['name'] for entry in bound['state']] == ['w'], bound['state']
# A floating initializer that a node reads as data is a parameter: nothing is folded at import from
# its initial value, so the program follows a new value of it (a Clip bound read also by a Mul),
# and an If decided by it is refused.
import jax
from onnx import AttributeProto
xs = np.array([-1.0, 0.25, 0.75, 3.0], dtype=np.float32)
def local_model(label, nodes, functions, reference, ir_version=None):
    # A model whose nodes call model-local functions, imported and run in Lean against `reference`.
    graph = helper.make_graph(nodes, label, [helper.make_tensor_value_info('x', F32, [4])],
                              [helper.make_tensor_value_info('y', F32, [4])])
    options = {'ir_version': ir_version} if ir_version else {}
    onnx_model = helper.make_model(graph, functions=functions, opset_imports=[
        helper.make_operatorsetid('', 17), helper.make_operatorsetid('local', 1)], **options)
    onnx.checker.check_model(onnx_model, full_check=True)
    model(label, None, {'x': xs}, {'y': ([4], F32)}, [], compare=1e-6,
          reference=lambda x: [reference(x)], prebuilt=onnx_model)
def run_at(run, *values):
    with jax.enable_x64(True):
        return np.asarray(jax.jit(run)(*values)[0])
clipped = build('clip_parameter', [node('Mul', ['x', 'alpha'], 'scaled'),
    node('Clip', ['scaled', '', 'alpha'], 'y')], {'x': xs}, {'y': ([4], F32)},
    [constant('alpha', 0.5)])
bridge.lower(clipped)
run = bridge.function(clipped)
assert run.graph.parameters == ['alpha'], run.graph.parameters
for alpha in (0.5, 2.0):
    got = run_at(run, xs, np.float32(alpha))
    assert np.array_equal(got, np.minimum(xs * np.float32(alpha), np.float32(alpha))), (alpha, got)
check_case('parameter_if', [node('Mul', ['x', 'w'], 'xw'), node('Greater', ['w', 'zero'], 'on'),
    helper.make_node('If', ['on'], ['y'], then_branch=helper.make_graph(
        [node('Identity', ['xw'], 'b')], 't', [], [helper.make_tensor_value_info('b', F32, [1])]),
    else_branch=helper.make_graph([node('Neg', ['xw'], 'b')], 'e', [],
        [helper.make_tensor_value_info('b', F32, [1])]))],
    initializers=[constant('w', [0.5]), constant('zero', [0.0])],
    error='only an If decided at import')
# An If decided at import whose selected branch has initializers of its own is refused.
check_case('branch_initializer', [helper.make_node('Constant', [], ['on'],
        value=numpy_helper.from_array(np.array(True))),
    helper.make_node('If', ['on'], ['y'], then_branch=helper.make_graph(
        [node('Add', ['x', 'k'], 'b')], 't', [], [helper.make_tensor_value_info('b', F32, [1])],
        initializer=[numpy_helper.from_array(np.array([1.0], np.float32), 'k')]),
    else_branch=helper.make_graph([node('Neg', ['x'], 'b')], 'e', [],
        [helper.make_tensor_value_info('b', F32, [1])]))],
    error='initializers of its own')
# Model-local functions are called by domain, name and overload (IR 10).
def overload(name, op):
    return helper.make_function('local', 'Act', ['a'], ['r'], [node(op, ['a'], 'r')],
                                [helper.make_operatorsetid('', 17)], overload=name)
first, second = node('Act', ['x'], 'h', domain='local'), node('Act', ['h'], 'y', domain='local')
first.overload, second.overload = 'negate', 'exponential'
local_model('overloads', [first, second],
            [overload('negate', 'Neg'), overload('exponential', 'Exp')], lambda x: np.exp(-x),
            ir_version=10)
# An If inside a model-local function reads the function's attribute bindings in its branch.
leaky = node('LeakyRelu', ['a'], 'b')
# The reference is written out: before onnx 1.22 (onnx/onnx#8009) `helper.make_attribute_ref`
# leaves `ref_attr_name` empty, which makes `alpha` an attribute without a value, read as 0.
leaky.attribute.append(AttributeProto(name='alpha', ref_attr_name='alpha',
                                      type=AttributeProto.FLOAT))
body = [helper.make_node('Constant', [], ['c'], value=numpy_helper.from_array(np.array(True))),
        helper.make_node('If', ['c'], ['r'],
            then_branch=helper.make_graph([leaky], 't', [],
                                          [helper.make_tensor_value_info('b', F32, None)]),
            else_branch=helper.make_graph([node('Identity', ['a'], 'b')], 'e', [],
                                          [helper.make_tensor_value_info('b', F32, None)]))]
local_model('if_in_function', [node('Leaky', ['x'], 'y', domain='local', alpha=0.25)],
    [helper.make_function('local', 'Leaky', ['a'], ['r'], body,
                          [helper.make_operatorsetid('', 17)], attributes=['alpha'])],
    lambda x: np.where(x >= 0, x, np.float32(0.25) * x))
# An operand of a model-local function is read as the function's body reads it: the running
# statistics that only its BatchNormalization reads are buffers, its scale and bias trainable,
# an argument the body never reads is no parameter, and Resize scales passed in stay numbers.
def function_model(label, call, function, x, out, initializers, opset):
    graph = helper.make_graph([call], label, [helper.make_tensor_value_info('x', F32, x.shape)],
                              [helper.make_tensor_value_info('y', F32, out)],
                              initializer=initializers)
    onnx_model = helper.make_model(graph, functions=[function], opset_imports=[
        helper.make_operatorsetid('', opset), helper.make_operatorsetid('local', 1)])
    onnx.checker.check_model(onnx_model, full_check=True)
    model(label, None, {'x': x}, {'y': (out, F32)}, initializers, compare=1e-6,
          prebuilt=onnx_model)
    return bridge.function(onnx_model).graph
xn = np.linspace(-1.0, 1.5, 6, dtype=np.float32).reshape(1, 3, 2)
roles = function_model('function_roles',
    node('Norm', ['x', 'scale', 'bias', 'mean', 'var', 'unused'], 'y', domain='local'),
    helper.make_function('local', 'Norm', ['a', 's', 'b', 'm', 'v', 'u'], ['r'],
        [node('BatchNormalization', ['a', 's', 'b', 'm', 'v'], 'r', epsilon=0.01)],
        [helper.make_operatorsetid('', 17)]), xn, [1, 3, 2],
    [constant('scale', [0.5, 1.2, 1.7]), constant('bias', [-0.1, 0.3, -0.2]),
     constant('mean', [0.2, -0.4, 0.1]), constant('var', [0.5, 0.25, 1.2]),
     constant('unused', [3.0])], 17).roles
assert roles == {'scale': 'trainable', 'bias': 'trainable', 'mean': 'buffer',
                 'var': 'buffer'}, roles
function_model('function_number', node('Up', ['x', 'scales'], 'y', domain='local'),
    helper.make_function('local', 'Up', ['a', 'f'], ['r'],
        [node('Resize', ['a', '', 'f'], 'r', mode='nearest')],
        [helper.make_operatorsetid('', 19)]), np.array([[[1.0, 2.0, 4.0]]], np.float32),
    [1, 1, 6], [constant('scales', [1.0, 1.0, 2.0])], 19)
# With noop_with_empty_axes and no axes, the composite reductions keep their elementwise steps.
for op, reference, x, compare in [
        ('ReduceSumSquare', lambda x: x * x, xs, 'words'), ('ReduceL1', np.abs, xs, 'words'),
        ('ReduceL2', lambda x: np.sqrt(x * x), xs, 'words'),
        ('ReduceLogSum', np.log, np.abs(xs) + 1, 1e-6),
        ('ReduceLogSumExp', lambda x: x, xs, 'words'), ('ReduceMean', lambda x: x, xs, 'words')]:
    model('noop_' + op, [node(op, ['x', 'axes'], 'y', noop_with_empty_axes=1)], {'x': x},
          {'y': ([4], F32)}, [constant('axes', np.zeros(0), np.int64)], opset=18,
          compare=compare, reference=lambda x, f=reference: [f(x)])
# pytorch_half_pixel takes the coordinate 0 at an output of one entry (the schema and
# onnxruntime; onnx.reference takes -0.5), so a cubic resize to one entry reads the first.
x16 = np.arange(16, dtype=np.float32).reshape(1, 1, 16)
model('resize_one_output', [node('Resize', ['x', '', '', 'sizes'], 'y', mode='cubic',
                                 coordinate_transformation_mode='pytorch_half_pixel')],
      {'x': x16}, {'y': ([1, 1, 1], F32)}, [constant('sizes', [1, 1, 1], np.int64)], opset=19,
      compare='words', reference=lambda x: [x[..., :1]])
# An int64 Range counts its entries in integers: from 2^53 to 2^53 + 1 is one entry, where
# binary64 endpoints would give none.
model('range_int64', [node('Range', ['start', 'limit', 'one'], 'r'),
    node('Sub', ['r', 'start'], 'd'), node('Cast', ['d'], 'c', to=F32),
    node('Add', ['x', 'c'], 'y')], {'x': np.array([0.5], np.float32)}, {'y': ([1], F32)},
    [constant('start', 2 ** 53, np.int64), constant('limit', 2 ** 53 + 1, np.int64),
     constant('one', 1, np.int64)], compare='words')
# A model to train: a convolution, batch normalization, a ReLU, a global average pool and a linear
# map, from a batch of four 1 x 4 x 4 images to the logits of three classes; its BatchNorm
# statistics are buffers. The reference is three SGD updates in PyTorch from the same weights.
import torch
rng = np.random.default_rng(0)
cnn_inits = dict(kernel=rng.normal(0, 0.3, (2, 1, 3, 3)), conv_bias=rng.normal(0, 0.1, 2),
                 scale=[1.0, 0.8], shift=[0.1, -0.1], mean=[0.05, -0.02], var=[0.9, 1.1],
                 weight=rng.normal(0, 0.5, (3, 2)), bias=[0.0, 0.1, -0.1])
cnn = build('cnn', [node('Conv', ['x', 'kernel', 'conv_bias'], 'c', pads=[1, 1, 1, 1]),
    node('BatchNormalization', ['c', 'scale', 'shift', 'mean', 'var'], 'n'),
    node('Relu', ['n'], 'r'), node('GlobalAveragePool', ['r'], 'g'),
    node('Flatten', ['g'], 'f'), node('Gemm', ['f', 'weight', 'bias'], 'y', transB=1)],
    {'x': np.zeros((4, 1, 4, 4), np.float32)}, {'y': ([4, 3], F32)},
    [constant(name, value) for name, value in cnn_inits.items()])
(work / 'cnn.json').write_text(json.dumps(bridge.lower(cnn), allow_nan=False))
images = rng.normal(0, 1, (3, 4, 1, 4, 4)).astype(np.float32)
labels = rng.integers(0, 3, (3, 4))
torch.set_default_dtype(torch.float64)
p = {name: torch.tensor(np.asarray(value, np.float32).astype(np.float64), requires_grad=True)
     for name, value in cnn_inits.items()}
def forward(x):
    c = torch.nn.functional.conv2d(x, p['kernel'], p['conv_bias'], padding=1)
    n = (c - p['mean'].detach().view(1, -1, 1, 1)) / torch.sqrt(
        p['var'].detach().view(1, -1, 1, 1) + np.float32(1e-5)) * p['scale'].view(1, -1, 1, 1) + \
        p['shift'].view(1, -1, 1, 1)
    return torch.relu(n).mean(dim=(2, 3)) @ p['weight'].T + p['bias']
first = ReferenceEvaluator(cnn).run(None, {'x': images[0]})[0]
losses = []
for step in range(3):
    batch = torch.tensor(images[step], dtype=torch.float64)
    loss = torch.nn.functional.cross_entropy(forward(batch), torch.tensor(labels[step]))
    losses.append(float(loss.detach()))
    for value in p.values():
        value.grad = None
    loss.backward()
    with torch.no_grad():
        for name in ('kernel', 'conv_bias', 'scale', 'shift', 'weight', 'bias'):
            p[name] -= 0.1 * p[name].grad
(work / 'cnn.reference.json').write_text(json.dumps({
    'images': images.astype(np.float64).reshape(3, -1).tolist(),
    'labels': labels.tolist(), 'first': first.astype(np.float64).reshape(-1).tolist(),
    'losses': losses}))
(work / 'manifest.json').write_text(json.dumps(manifest))
"#

/-- How an output entry is compared with its reference: bit for bit, bit for bit except that any
two binary32 NaNs agree, or as binary32 values within an absolute tolerance (equal words and any two
NaNs agree); or the run itself must fail. -/
private inductive Compare where
  | words
  | nanWords
  | within (tolerance : Float)
  | fails

/-- Whether the bit pattern `a` agrees with the reference bit pattern `b`. -/
private def Compare.isMatch (compare : Compare) (a b : Nat) : Bool :=
  let x := Float32.ofBits a.toUInt32
  let y := Float32.ofBits b.toUInt32
  match compare with
  | .words => a == b
  | .nanWords => a == b || (x.isNaN && y.isNaN)
  | .within tolerance =>
      a == b || (x.isNaN && y.isNaN) || Float.abs (x.toFloat - y.toFloat) ≤ tolerance
  | .fails => false

/-- The element type of an ONNX type code (`TensorProto.DataType`) the test uses. -/
private def elemType? : Nat → Option DType
  | 1 => some .float32
  | 2 => some (.integer false (some 8))
  | 7 => some (.integer true (some 64))
  | 10 => some .float16
  | 11 => some .float64
  | 16 => some .bfloat16
  | _ => none

/-- The comparison of a manifest entry, `none` for a document that is only loaded. -/
private def Compare.ofJson? : Json → Option (Option Compare)
  | .null => some none
  | .str "words" => some (some .words)
  | .str "nan" => some (some .nanWords)
  | .str "fails" => some (some .fails)
  | .num n => some (some (.within n.toFloat))
  | _ => none

/-- Validate the document `label`.

Every document: decoding its artifact's JSON and encoding it again gives the same JSON, `IR.load`
accepts it, and its `"sources"` have one entry per step.

With a comparison, also:
- each floating initializer that the graph reads as data has a `"state"` entry with its element
  type, shape and words;
- the program on the reference inputs followed by the state gives outputs with the reference
  element types and shapes, whose entries match the reference under `compare`. -/
private def check (label : String) (compare : Option Compare) : IO Unit := do
  let fail := fun (message : String) => IO.userError s!"ONNX import, {label}: {message}"
  let document ← Json.readFile (workDir / (label ++ ".json"))
  let json ← IO.ofExcept (document.getObjVal? "artifact")
  let artifact ← IO.ofExcept (Artifact.ofJson json)
  unless artifact.toJson.compress == json.compress do
    throw (fail "the JSON is not the JSON of its decoding")
  let (p, P) ← IO.ofExcept (IR.load document)
  let sources ← IO.ofExcept ((← IO.ofExcept (document.getObjVal? "sources")).getArr?)
  unless sources.size == p.nodes.size do throw (fail "the sources do not name every step")
  let some compare := compare | return
  let reference ← Json.readFile (workDir / (label ++ ".reference.json"))
  let inputs ← IO.ofExcept (reference.getObjValAs? (List (Array Nat)) "inputs")
  let inputTypes ← IO.ofExcept (reference.getObjValAs? (List Nat) "input_types")
  let outputs ← IO.ofExcept (reference.getObjValAs? (List (List Nat)) "outputs")
  let outputTypes ← IO.ofExcept (reference.getObjValAs? (List Nat) "output_types")
  let shapes ← IO.ofExcept (reference.getObjValAs? (List (List Nat)) "shapes")
  let constants ← IO.ofExcept (reference.getObjValAs? (List Json) "constants")
  let state ← IO.ofExcept ((← IO.ofExcept (document.getObjVal? "state")).getArr?)
  unless state.size == constants.length do throw (fail "the state is not the initializers")
  for c in constants do
    let name ← IO.ofExcept (c.getObjValAs? String "name")
    let words ← IO.ofExcept (c.getObjValAs? (Array Nat) "words")
    let shape ← IO.ofExcept (c.getObjValAs? (List Nat) "shape")
    let type ← IO.ofExcept (c.getObjValAs? Nat "type")
    let some entry := state.find? (·.getObjValAs? String "name" == .ok name)
      | throw (fail s!"no state entry holds the initializer {name}")
    let v ← IO.ofExcept (loadValue .reference (← IO.ofExcept (entry.getObjVal? "value")))
    unless v.type.scalar == elemType? type && v.type.port.shape == shape &&
        (Program.Value.words v).toOption.map (·.2.2) == some words do
      throw (fail s!"the state of {name} has another element type, shape or words")
  let args ← (inputs.zip inputTypes).zipIdx.mapM fun ((words, type), k) => do
    let some i := p.input? k | throw (fail s!"no input {k}")
    let some ⟨.node (.input _ port), _⟩ := p.nodes[i]? | throw (fail s!"input {k} is not a step")
    unless p.scalar i == elemType? type || (p.scalar i).isNone do
      throw (fail s!"input {k} has another element type")
    let t : Program.PortType := ⟨port, p.scalar i⟩
    pure (⟨t, ← IO.ofExcept (t.decode .reference words)⟩ : Program.Value .reference)
  let stateArgs ← state.mapM fun entry => do
    IO.ofExcept (loadValue .reference (← IO.ofExcept (entry.getObjVal? "value")))
  if let .fails := compare then
    match p.eval .reference P (args.toArray ++ stateArgs) with
    | .error _ => return
    | .ok _ => throw (fail "the run succeeded where the schema makes it an error")
  let (ys, _) ← IO.ofExcept (p.eval .reference P (args.toArray ++ stateArgs))
  unless ys.length == outputs.length && ys.length == shapes.length &&
      ys.length == outputTypes.length do
    throw (fail "the output count differs")
  for (((y, expected), shape), type) in ((ys.zip outputs).zip shapes).zip outputTypes do
    let some (dtype, _, words) := (Program.Value.words y).toOption
      | throw (fail "an output has no words")
    unless some dtype == elemType? type do throw (fail "an output has another element type")
    unless y.type.port.shape == shape do throw (fail "an output shape differs")
    let isMatch := if dtype == .float32 then compare.isMatch else (· == ·)
    unless words.size == expected.length &&
        (words.toList.zip expected).all fun (a, b) => isMatch a b do
      throw (fail "an output differs from the reference")

/-- The Float tensor of shape `s` holding `values`, or an error naming `what`. -/
private def tensorOf (what : String) (s : Shape) (values : Array Float) : IO (Tensor Float s) :=
  if h : values.size = Shape.size s then pure (Tensor.ofArray values h)
  else throw (IO.userError s!"ONNX import, cnn: {what} has {values.size} entries")

/-- The forward pass and three SGD updates of `trains`, on the imported CNN `model`. -/
private def trainsLayer (model : nn.Sequential [4, 1, 4, 4] [4, 3]) : IO Unit := do
  let fail := fun (message : String) => IO.userError s!"ONNX import, cnn: {message}"
  let reference ← Json.readFile (workDir / "cnn.reference.json")
  let images ← IO.ofExcept (reference.getObjValAs? (Array (Array Float)) "images")
  let labels ← IO.ofExcept (reference.getObjValAs? (Array (Array Nat)) "labels")
  let first ← IO.ofExcept (reference.getObjValAs? (Array Float) "first")
  let losses ← IO.ofExcept (reference.getObjValAs? (Array Float) "losses")
  let x0 ← tensorOf "an image batch" [4, 1, 4, 4] (images[0]?.getD #[])
  let y ← IO.ofExcept (nn.Sequential.functionalCall model (Init.Plan.value model.init) x0)
  unless (y.toArray.zip first).all (fun (a, b) => Float.abs (a - b) ≤ 1e-5) &&
      y.toArray.size == first.size do
    throw (fail "the forward pass differs from onnx.reference")
  let trainer : TorchLean.Trainer [4, 1, 4, 4] [4, 3] (.labels [4] [] 3) :=
    Trainer.create model
      { target := .labels [4] [] 3, objective := .crossEntropy 1,
        optimizer := optim.sgd { lr := 0.1 }, precision := .binary64 }
  let session ← trainer.open
  for step in [0:3] do
    let input ← tensorOf "an image batch" [4, 1, 4, 4] (images[step]?.getD #[])
    let some row := labels[step]? | throw (fail "no labels")
    let classes ← row.mapM fun c =>
      if h : c < 3 then pure (⟨c, h⟩ : Fin 3) else throw (fail "a label is not a class")
    let target ← if h : classes.size = Shape.size [4] then pure (Tensor.ofArray classes h)
      else throw (fail "a label batch has the wrong size")
    let loss ← session.step ({ input, target } : Sample.Supervised Float [4, 1, 4, 4] [4] (Fin 3))
      (loss := true)
    let some expected := losses[step]? | throw (fail "no reference loss")
    unless Float.abs (loss - expected) ≤ 1e-5 do
      throw (fail s!"update {step}: loss {loss}, PyTorch {expected}")

/-- The imported CNN as a layer: its forward pass at `Float` against `onnx.reference`, then three
SGD updates of `Trainer.create` on the CPU against PyTorch's, from the same weights. -/
private def trains : IO Unit := do
  let fail := fun (message : String) => IO.userError s!"ONNX import, cnn: {message}"
  let imported ← IO.ofExcept (Imported.ofDocument (← Json.readFile (workDir / "cnn.json")))
  unless imported.state.map (·.role) ==
      [.trainable, .trainable, .trainable, .trainable, .buffer, .buffer, .trainable, .trainable] ++
        (imported.state.drop 8).map (fun _ => StateRole.buffer) do
    throw (fail "the state roles are not the initializers' and the constants'")
  match imported.layer [4, 1, 4, 4] [4, 3] with
  | .error e => throw (fail e)
  | .ok layer => trainsLayer (nn.Sequential.fromLayer layer)

/-- The program of `gelu_infinities`, whose exact GELU reads `erf`, a capability of the scalar
(`Op.need`), is refused as a layer, which runs at every scalar without capabilities, and runs under
the checked interpreter at `Float`, which has `Erf`. -/
private def refusesCapability : IO Unit := do
  let fail := fun (message : String) => IO.userError s!"ONNX import, gelu_infinities: {message}"
  let imported ← IO.ofExcept
    (Imported.ofDocument (← Json.readFile (workDir / "gelu_infinities.json")))
  match imported.layer [9] [18] with
  | .ok _ => throw (fail "a layer was built from a program that needs Erf")
  | .error e =>
    unless (e.splitOn "needs a capability of the scalar").length > 1 do
      throw (fail s!"the layer was refused for another reason: {e}")
  let x : Tensor Float [9] := Tensor.ofFlatFn fun _ => 0.5
  let ys ← IO.ofExcept (imported.eval (α := Float) [⟨⟨.value, [9]⟩, x⟩] [])
  unless ys.length == 1 do throw (fail s!"{ys.length} outputs under the interpreter")

/-- The program of `cast_mask`, whose Cast of an int64 mask is a conversion step, as an imported
model (`Imported.ofDocument`, which reads the conversion as `Op.cast` of integer words) under the
checked interpreter at `Float`, against `onnx.reference`. -/
private def castsAsModel : IO Unit := do
  let fail := fun (message : String) => IO.userError s!"ONNX import, cast_mask: {message}"
  let imported ← IO.ofExcept (Imported.ofDocument (← Json.readFile (workDir / "cast_mask.json")))
  let x : Tensor Float [1, 4] :=
    Tensor.ofFlatFn fun i => (#[0.5, -1.5, 2.0, 3.25] : Array Float)[i.val]!
  let words : Tensor (BitVec 64) [1, 4] :=
    Tensor.ofFlatFn fun i => (#[1, 0, 1, 1] : Array (BitVec 64))[i.val]!
  let ys ← IO.ofExcept (imported.eval (α := Float)
    [⟨⟨.value, [1, 4]⟩, x⟩, ⟨⟨.integer true 64, [1, 4]⟩, words⟩] [])
  let some ⟨⟨.value, [1, 4]⟩, y⟩ := ys.head? | throw (fail "no value output of shape [1, 4]")
  unless (Tensor.toArray (y : Tensor Float [1, 4])) == #[0.5, -0.0, 2.0, 3.25] do
    throw (fail s!"the imported model computes {Tensor.toArray (y : Tensor Float [1, 4])}")

/-- A state file's words are read only within its bytes (`Imported.floatsOfBytes`): a scalar's one
word in no bytes, or the second word of two in eight bytes, is an error; one word in eight bytes is
read. -/
private def truncatedState : IO Unit := do
  let eight := ByteArray.mk (Array.replicate 8 0)
  unless (Imported.floatsOfBytes .float64 [] ByteArray.empty 0 1).toOption.isNone &&
      (Imported.floatsOfBytes .float32 [2] eight 0 2).toOption.isNone &&
      (Imported.floatsOfBytes .float64 [] eight 0 1).toOption.isSome do
    throw (IO.userError "ONNX import: a state read past the end of its bytes was accepted")

/-- Check the state reader's bounds, build the ONNX models, run the importer's command line, then
validate each document listed in the manifest, run the model with a conversion step and train the
imported CNN. -/
def run : IO Unit := do
  truncatedState
  let available ← Subprocess.pythonCanImport #["onnx", "numpy", "jax", "torch"]
  unless ← Harness.checkInteropDependency "onnx, numpy, jax, torch" available do
    IO.println "ONNX import: skipped (onnx, numpy, jax or torch is unavailable)"
    return
  IO.FS.createDirAll workDir
  let table := workDir / "op_table.json"
  IR.Capture.writeOpTable table
  let fixture := workDir / "make_model.py"
  IO.FS.writeFile fixture modelScript
  discard <| IR.Capture.runPython "ONNX fixture"
    #[fixture.toString, workDir.toString] table
  discard <| IR.Capture.runPython "ONNX importer"
    #["-m", "torchlean.onnx", (workDir / "model.onnx").toString, (workDir / "model.json").toString]
    table
  let document ← Json.readFile (workDir / "model.json")
  let sources ← IO.ofExcept ((← IO.ofExcept (document.getObjVal? "sources")).getArr?)
  unless sources[0]? == some (Json.arr #[.str "input", .null, .str "x"]) &&
      sources.any (· == Json.arr #[.str "Conv", .str "", .str "conv"]) do
    throw (IO.userError "ONNX import: the sources do not name each step's source")
  let entries ← IO.ofExcept ((← Json.readFile (workDir / "manifest.json")).getArr?)
  for entry in entries do
    let label ← IO.ofExcept (entry.getObjValAs? String "label")
    let some compare := Compare.ofJson? (entry.getObjValD "compare")
      | throw (IO.userError s!"ONNX import, {label}: unknown comparison")
    check label compare
  castsAsModel
  trains
  refusesCapability
  IO.println s!"ONNX import: {entries.size} documents ok, the imported CNN trains"

end TorchLeanTest.Interop.ONNX
