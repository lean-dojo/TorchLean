# ONNX import

`torchlean.onnx` (`python/torchlean/onnx.py`) imports an ONNX model into TorchLean's typed IR. Any
framework that exports ONNX reaches TorchLean this way: PyTorch through `torch.onnx`, Hugging Face
models through `torch.onnx` or optimum, PaddlePaddle through paddle2onnx, TensorFlow and Keras
through tf2onnx. The imported program is checked in Lean like every other capture, runs under the
reference runtime, and also loads as a model (`TorchLean.IR.Imported`) whose state is the ONNX
graph's initializers. A model of one value input and one value output without `erf` trains with
`Trainer.create` on the CPU and on CUDA ([below](#imported-programs-as-models) says why).

```bash
python3 -m torchlean.onnx model.onnx model.json                     # static shapes
python3 -m torchlean.onnx gpt2.onnx gpt2.json --dim batch=1 --dim sequence=8 \
    --state-file gpt2.state                                          # weights beside the JSON
scripts/lake.sh exe torchlean imported --document model.json --images x.npy \
    --out y.bin --device cuda
```

## How a model is imported

The importer has the shape of the StableHLO importer ([python/README.md](../python/README.md#stablehlo)):
ONNX operators become `jax.lax` calls, JAX traces them, and the Jaxpr importer lowers the trace.

1. **Reading.** `onnx.load` and `onnx.checker.check_model`. Every graph input gets a static shape:
   the model's own dimensions, or `shapes` (`--shape NAME=D0,D1,...`) for an input and `dims`
   (`--dim NAME=N`) for a symbolic dimension. A graph input that is also an initializer has a
   default value, which the document cannot hold; it is refused unless `bind_defaults`
   (`--bind-defaults`) makes it that initializer.
2. **Operator translation.** `function(model)` is the graph as a Python function of JAX arrays:
   one rule per ONNX operator (`_RULES`), each written from the operator's schema at the model's
   opset. Where the schema defines an operator by a function body (`LayerNormalization`, `Softmax`,
   `LogSoftmax`, `Gelu`, `HardSwish`, the `Reduce*` family, `Mean`), the rule computes that body,
   operator by operator. An attribute that a node leaves out takes the default of the operator's
   schema at the model's opset (`onnx.defs`), and a FLOAT default is the schema's binary32 value:
   `LeakyRelu`'s `alpha` is `0.01f` and `HardSigmoid`'s `0.2f` at binary64 data too, `Selu` below
   opset 6 has Selu-1's defaults (`1.6732f`, `1.0507f`), and `Dropout` below opset 7 is in
   training mode unless `is_test` says otherwise, and is then refused. The constants of a schema's
   body are its binary32 attributes as well (`HardSwish`'s `1/6`). Model-local functions are
   inlined, and an `If` whose condition is known at import is its branch.
3. **Folding at import.** A value that depends on no graph input and no parameter is known at
   import. Integer, Boolean and data-movement results of known operands are computed then
   (`jax.ensure_compile_time_eval`). So for the given input shapes `Shape`, `Size`,
   `ConstantOfShape`, `Range`, `Expand`, a `Reshape` to a computed shape, `Slice`, `Concat`,
   `Unsqueeze` and `Gather` on shapes, and `Cast` of them, fold to constants. Floating arithmetic of
   known operands stays in the program, so its rounding is the IR's, and is also computed at
   import, as is every operator whose operands are all known, whatever it computes: so sizes that
   the graph computes from constants by `Floor`, `Cast`, `Unsqueeze` and `Concat`, as the
   TorchScript exporter writes `F.interpolate(recompute_scale_factor=True)`, are known where a
   rule needs them as numbers.
4. **Tracing and lowering.** `jax.make_jaxpr` traces the function with 64-bit types on, the
   equations whose results no output reads are dropped (the traced copies of known values that
   the rules read only as numbers, JAX's own dead-code rule), and `torchlean.jaxpr.lower` lowers
   the trace. One table, the Jaxpr importer's, maps primitives to
   registered IR operators, so every ONNX operator means a composition of existing IR operators,
   and its meaning is the one [docs/IR.md](IR.md#jax-arithmetic) gives those operators. The
   importer adds no IR operator. Where the IR has an operator of an ONNX operator's meaning, the
   rule binds it with `torchlean.jaxpr.ir_operator`, whose JAX meaning is the schema's formula, so
   the program holds that operator with its own rule, pullback and backend entries: `Relu` is
   `Op.relu` (slope 0 at 0, PyTorch's), `LeakyRelu` `Op.leakyReLU`, `Elu`, `Selu` and `Celu`
   `Op.elu` at their scales (the negative slope at 0, as PyTorch's `elu_backward`), `Softplus`
   (and the softplus inside `Mish`) `Op.softplus`, which neither overflows above 88.7 in binary32
   nor loses the small values below 0, `Gelu` `Op.gelu` of its approximation (which takes its
   formula at the infinities too: `+∞` at `+∞` and a NaN at `-∞`, as onnxruntime, PyTorch and the
   schema's body give), `Clip` with bounds
   known at import and `HardSigmoid` `Op.clamp` with frozen bounds (the slope 1 strictly between
   them), `Softmax` and `LogSoftmax` `Op.softmax` and `Op.logSoftmax` along their axis (below opset
13 the two axes of the coerced input), pooling `Op.pool` (where the padding is at most half the
kernel, as its window requires),
   floating matrix products `Op.matmul`, `ConvTranspose` `Op.convTranspose`, and every Gather and
   Scatter operator `Op.gather` or `Op.scatter` at int64 index tuples. The codes of the records
   (pool kinds, clamp bounds and tie rules, GELU approximations, scatter rules) are read from the
   op table (`{"code": [group, name]}` fields). A reduction over several axes moves them last and
   merges them, so it is one reduction over one axis, the same left fold.

Nothing is approximated silently. An operator without a rule is refused by name with its domain
and opset (`operator Hardmax (opset 17) at node 'h' has no rule`), as is an operator of another
domain (`com.microsoft`, a custom domain), an attribute or mode that its rule does not implement,
and an operand that a rule needs as a number (a shape, axes, pads, `k`, a `Range` bound, scales)
when that operand depends on a graph input or a parameter. An output whose computed element type
or static dimension differs from the graph's declaration is refused. The error conditions of the
schemas are errors: a Gather, GatherElements, GatherND, ScatterND or ScatterElements index outside
`[-n, n)` known at import is refused, and one that only the run knows fails the run at the IR's
conversion of the words to bounded indices (`Op.decodeIndex`), as onnxruntime raises; a Split below
opset 18 whose outputs do not divide the extent, a Split at opset 18 without `num_outputs` or with
both `split` and `num_outputs`, or whose `n - 1` parts of `ceil(extent / n)` leave a negative last
part (7 into 5, which onnxruntime refuses and `onnx.reference` splits as `[2, 2, 2, 1, 0]`; 4 into
3 is `[2, 2, 0]`, the last part empty), a TopK whose `k` exceeds the axis, a reflect Pad at least
as wide as the axis, a Slice that names an axis twice, a Resize with both or neither of scales and
sizes, strides or dilations of a convolution or pool that are not one positive entry per spatial
axis (below), and a ConvTranspose whose `output_padding` is at least `max(stride, dilation)` along
an axis (onnxruntime and PyTorch refuse it) are refused.

## The document

`lower(model)` returns a capture document with the frontend `"onnx"`, which `IR.load`,
`IR.Imported.ofDocument`, `Capture.check` and `torchlean.verify` read. `capture(model, *inputs,
outputs=...)` also records arguments and reference outputs.

- **Inputs.** The program's inputs are the graph inputs in the graph's order, then the
  parameters: every floating initializer that some node reads as data, in the order of the graph's
  initializers. An initializer that nodes read only as a number (a shape, a bound) stays a
  constant of the import.
- **`"state"`.** One entry per parameter: its name, its input position, its role and its value
  (element type, shape and words, as the Jaxpr importer writes tensors). The role is `"buffer"`
  for an initializer that only `BatchNormalization` reads, as its running mean or variance, and
  `"trainable"` otherwise. With `state_file` (`--state-file`) the words go to a file of 64-bit
  little-endian words and each entry gives its `"offset"` and `"count"`, for models whose weights
  would not fit in JSON numbers (GPT-2's 124 million).
- **`"sources"`.** The ONNX source of each step: `["input", null, name]`,
  `["initializer", null, name]`, `["default", null, name]` for a bound default,
  `[op_type, node_name, output_name]` for a step of a node's rule, `["constant", null, null]` for
  a constant that no rule wrote.
- **`"onnx"`.** The graph's input and output names, its opsets and its producer.

## Operators

The rules cover the default domain's operators that the exports of torchvision, Hugging Face
transformers, paddle2onnx and tf2onnx use for the models below, and their neighbours, at opsets 1 to
27 (the latest of onnx 1.22) where the schema's meaning is the same. Where an opset changed an
operator, the rule follows each version: binary operators broadcast as NumPy from opset 7 and by
`broadcast` and `axis` below; `Max`, `Min`, `Sum` and `Mean` broadcast from opset 8; `Softmax` and
`LogSoftmax` below opset 13 coerce the input to two axes; `Concat`'s default axis is 1 below opset
4; `ReduceSum` takes its axes as an input from opset 13 and the other reductions from opset 18;
`Squeeze`, `Unsqueeze` and `Split` take theirs from opset 13; `Clip` takes its bounds from opset 11,
`Pad` its pads from opset 11, `Slice` its starts from opset 10; `BatchNormalization` below opset 7
needs `is_test`, below opset 9 `spatial`; `GroupNormalization` scales per group at opset 18 and per
channel at 21; `Range` of binary16 or bfloat16 computes in binary32 from opset 27.

| Family | Operators | Meaning |
| --- | --- | --- |
| Elementwise | `Abs`, `Neg`, `Exp`, `Log`, `Sqrt`, `Reciprocal`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Tanh`, `Sigmoid`, `Erf`, `Floor`, `Ceil`, `Round`, `Sign`, `Not`, `IsNaN`, `IsInf`, `BitwiseNot` | the `lax` primitive of the same name; `Reciprocal` is `1 / x`, `Round` ties to even |
| Activations | `Relu`, `LeakyRelu`, `PRelu`, `Elu`, `Selu`, `Celu`, `Softplus`, `Softsign`, `ThresholdedRelu`, `HardSigmoid`, `HardSwish`, `Mish`, `Gelu` (both approximations), `Shrink`, `Clip` | the IR operator of the same meaning where there is one (above), else the schema's formula; attributes rounded to the operand's type; `Celu`'s input scale `1 / alpha` is rounded once, as PyTorch's `celu` computes it |
| Binary | `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Mod`, `And`, `Or`, `Xor`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `Equal`, `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual`, `Where`, `Max`, `Min`, `Sum`, `Mean` | IEEE arithmetic for floats; integer `Div` truncates toward zero and `Mod` takes the divisor's sign (`fmod=1`: the dividend's); integer arithmetic wraps at its width |
| Conversions | `Cast`, `CastLike`, `Identity`, `Dropout` (inference) | `lax.convert_element_type`; to Booleans the schema's nonzero test (`x != 0`, so NaN is true); `Dropout` in training mode is refused |
| Contractions | `MatMul`, `Gemm`, `Conv`, `ConvTranspose`, `Einsum` | NumPy's matmul; `Gemm` with `alpha`, `beta`, `transA`, `transB`; `Conv` of any rank with groups, strides, dilations, explicit and automatic padding; `ConvTranspose` of any rank with groups, strides, dilations, output padding and the pads of `pads`, `auto_pad` or `output_shape` (the schema's total padding, the smaller half first at SAME_UPPER and last otherwise, as onnxruntime splits it); strides and dilations are clamped where they are not read before the JAX function or the IR's record sees them (below) |
| Pooling | `MaxPool`, `AveragePool`, `GlobalAveragePool`, `GlobalMaxPool` | windowed maxima and sums with padding, strides, dilations, `ceil_mode`; the average divides by the entries a window covers (the padding's with `count_include_pad`, never `ceil_mode`'s); strides and dilations clamped as for `Conv` |
| Normalization | `BatchNormalization` (inference), `LayerNormalization`, `RMSNormalization`, `InstanceNormalization`, `GroupNormalization`, `Softmax`, `LogSoftmax` | the schema's bodies, at the stash type where the schema has one; `Softmax` and `LogSoftmax` are the IR's operators of that meaning (above) |
| Reductions | `ReduceSum`, `ReduceMean`, `ReduceMax`, `ReduceMin`, `ReduceProd`, `ReduceL1`, `ReduceL2`, `ReduceSumSquare`, `ReduceLogSum`, `ReduceLogSumExp`, `ArgMax`, `ArgMin` | one row-major fold over all reduced axes; the mean divides by the count once; `ReduceLogSumExp` is `m + log(sum(exp(x - m)))` with `m` the largest finite entry (0 where there is none), so it overflows only where the result does; a mean, maximum or minimum over no entries is refused |
| Shapes | `Shape`, `Size`, `Reshape`, `Flatten`, `Transpose`, `Squeeze`, `Unsqueeze`, `Concat`, `Split`, `Slice`, `Expand`, `Tile`, `Pad` (constant, reflect, edge, wrap), `ConstantOfShape`, `Constant`, `Range`, `Trilu`, `DepthToSpace`, `SpaceToDepth` | data movement; shapes, axes and pads must be known at import; `Slice` clamps as Slice-13 does (a negative step's start to `[0, n - 1]` and end to `[-1, n - 1]`), and a step of magnitude `n` or more, which reads the start alone, is taken as `±n` on every axis (so `INT64_MIN`, whose negation int64 lacks, slices like any other step) |
| Resizing | `Resize` (opsets 10 to 19), `Upsample` (7 to 9) | output extents, coordinates and taps as in [Resize](#resize) below |
| Indexing | `Gather`, `GatherElements`, `GatherND` (any `batch_dims`), `ScatterND`, `ScatterElements`, `OneHot`, `TopK` (`largest = 1`), `CumSum` | negative indices count from the end; an index outside `[-n, n)` is an error (above); `OneHot` gives a row of off values there, as its schema says |
| Control | `If` | the branch of a condition known at import |

Strides and dilations are one positive entry per spatial axis, as the schema requires. Others
(`[0, 1]`, `[-2, 1]`, a list of another length, a dilation of 0 even along a kernel axis of one
cell) are refused by name at import ("strides [0, 1] are not 2 positive entries, one per spatial
axis"), as onnxruntime refuses them at load, before any backend sees them. Those that are not read
are clamped in the rule, before the importer's JAX function and the IR's record see them: for
`Conv`, `MaxPool` and `AveragePool` a dilation along an axis whose kernel has one cell is 1, and a
stride above `n + low + high + e + 1` (`e` the dilated kernel extent) is that bound, at and above
which the axis has the same windows in floor and ceil mode; for `ConvTranspose` the stride along
an axis of one input entry, and the dilation along an axis whose kernel has one cell, is at most
the output padding plus one, which keeps the output extents and whether the output padding lies
below `max(stride, dilation)`. So an attribute of `2^32` or more along such an axis runs
everywhere (XLA's CPU backend stopped the process with SIGFPE at a two-dimensional
`ConvTranspose` stride of `2^32`). The CUDA entries apply the same rule to the programs of every
frontend (`windowed` and `transposedWindowed` in `TorchLean/NN/LibTorch/Kernel.lean`).

### Resize

- **Output extents.** There are three rules, each the product of the extent and the scale,
  truncated. onnxruntime's (`UpsampleBase`) converts the extent to binary32 and multiplies by the
  binary32 scale, rounded once in binary32. `onnx.reference`'s and ONNX shape inference's is the
  product in binary64. PyTorch's (`F.interpolate`, ATen's `compute_output_size`, which torch.onnx's
  dynamo exporter declares) is the extent times the binary64 scale factor in binary64, for any
  factor whose binary32 rounding is the file's scale. Where the product lies within rounding of an
  integer they differ by one: `15 * 4.2` is `62` in onnxruntime and `onnx.reference` and `63` in
  PyTorch, and `5 * 1.4f` is `7` in onnxruntime and PyTorch and `6` in `onnx.reference`. On the
  extents 1 to 1024 and 1,045 decimal factors, PyTorch and onnxruntime differ on 3,386 of 1,070,080
  pairs.
- **Which extent.** Where the node's output declares its extent (a graph output or a `value_info`
  entry), the import takes that extent if one of the three rules gives it and refuses it
  otherwise. Where it declares none, it takes onnxruntime's.
- **Coordinates.** They divide by the node's scale at whichever extent. PyTorch divides by its
  binary64 factor, which the file holds rounded to binary32, so at PyTorch's extent the values
  differ from PyTorch's by that rounding. On 738 pairs where its extent is not onnxruntime's, at
  extents up to 1024, nearest reads a neighbouring entry at one row of 3 models, and linear agrees
  within `6.7e-5` on values in `[-1, 1]`.
- **`keep_aspect_ratio_policy`.** The import takes the ratios `size / extent`, their least or
  greatest, and each extent that ratio times the extent rounded half up, by onnxruntime's rule in
  binary32 (half away from zero) or `onnx.reference`'s in binary64, chosen in the same way. The
  coordinates divide by that rule's ratio, and an extent of 0 is an empty axis.
- **Taps.** Each resized axis is resized separately, as `onnx.reference` computes it: each output
  position reads the input at the taps of its source coordinate, at every
  `coordinate_transformation_mode`. The weights are those of `nearest` (every `nearest_mode`;
  Resize-10 and Upsample take onnxruntime's rule, floor upsampling and ceil downsampling), `linear`
  or `cubic` (`cubic_coeff_a`, `exclude_outside`), with or without `antialias`, and the import
  reads `axes`, `keep_aspect_ratio_policy`, `tf_crop_and_resize`'s `roi` and
  `extrapolation_value`. Coordinates and weights are computed in binary64 at import, and the
  gathers and the weighted sums are in the program. An axis kept at its extent and scale stays as
  it is, as `onnx.reference` keeps it in every mode, `tf_half_pixel_for_nn` included.
- **Coordinates near an integer.** Where a source coordinate lies within rounding of an integer,
  its floor depends on the precision it is computed in. With scales `[1, 1, 2, 0.6]` the
  coordinate `3 / 0.6` is `4.9999998` in binary64 (floor 4, as `onnx.reference`) and `5` in
  binary32 (onnxruntime), so nearest can read the neighbouring entry there. The weights of linear
  and cubic are continuous in the coordinate and differ by that rounding only. Sizes, and scales
  whose coordinates are exact, agree with both.

Refused with the operator's name and opset: every other operator, among them `Loop`, `Scan`, an
`If` on a run-time condition, `LSTM`, `GRU`, `RNN`,
the quantized operators (`QuantizeLinear`, `QLinearConv`, `MatMulInteger`), sequence and
optional operators, `NonZero`, `Unique`, `Hardmax`, `LpNormalization` and the `Attention` and
`RotaryEmbedding` operators of opset 23; every operator outside the default domain; string,
complex and 4-bit tensors.

Imported, checked and run by the reference runtime (`torchlean.verify`), but refused by name on
another path:

- **On CUDA.** `ScatterND` and `ScatterElements` with `reduction="mul"` (`Op.scatter
  (.reduce .prod)`): "no CUDA table implements it". The replacing scatters (no reduction) and
  `add`, `max` and `min` have CUDA entries, and so has `CumSum` (`Op.cumsum`, a left fold from
  `+0`). A reduction or mean over several axes that the Jaxpr importer writes directly has none
  either; the ONNX rules merge the axes into one.
- **Under `torchlean imported` and `IR.Imported`.** A conversion to an integer port: a `Cast` to
  an integer type (an int32 graph input cast to int64 for a `Gather`, int64 to int32) and `TopK`,
  whose index output is a conversion to int64, are refused at load ("a conversion to a
  `Port.Kind.integer true 64` port is not a model's"), since an imported model runs every step at
  one scalar. `torchlean imported` also writes value outputs only.

## Where the import and the references differ

Each of these follows the schema (or, where noted, an IR operator's convention) and was measured
against onnxruntime 1.32 (CPU provider) and `onnx.reference`; none changes a
model's values beyond the entries named.

- **Slice to `INT64_MAX` with a negative step.** Slice-13 clamps the end to `n - 1`, so a start at
  or below it reads nothing, as `onnx.reference` and the import compute; onnxruntime reads
  `INT64_MAX` as "through the first entry" (numpy's `None`) and returns numpy's `x[start::step]`,
  `ceil((start + 1) / |step|)` entries for a start in `[0, n)`: from start 2 of 5 entries, 3 at
  step -1, 2 at step -2 and 1 at step -3 or below. It was the only difference from onnxruntime in
  1,683 slices of every bound from `INT64_MIN` to `INT64_MAX` at steps up to `2^63` in magnitude.
- **Resize to a size of 0 under `keep_aspect_ratio_policy="not_larger"`.** The least ratio is 0,
  so every resized axis is empty (`[1, 1, 0, 0]`), as the schema's formula gives and the import
  returns; onnxruntime refuses it ("Scale value should be greater than 0").
- **Signed zeros of the IR's activations.** `Selu` and `Celu` at `-0` give `-0` (`Op.elu` computes
  `expm1(-0) = -0`, as PyTorch and `onnx.reference` do), and `Elu(alpha=0.5)` and
  `Celu(alpha=2)` at `-1.4e-45` give `-0` (`expm1` of the least subnormal, scaled and rounded),
  where onnxruntime, computing `exp(x) - 1`, gives `+0`. `Relu` at `-0` gives `+0` (`Op.relu`)
  and `Clip(0, 6)` at `-0` gives `+0` (`Op.clamp` returns the bound), where onnxruntime returns
  `-0`. `LeakyRelu` with a negative `alpha` takes its negative branch at `±0` (`Op.leakyReLU`
  tests `x > 0`, as PyTorch's `leaky_relu`), so its zeros have the opposite signs of
  onnxruntime's, which returns `x` there as the schema's `x >= 0` branch says. The checker and the
  CUDA entries agree on each.
- **Binary64 normalizations and `stash_type`.** At binary64 data, `LayerNormalization`,
  `GroupNormalization` (opset 21) and `RMSNormalization` keep the schema's default
  `stash_type = 1`, so their bodies compute the statistics in binary32, and Lean's checker does
  (word for word with GroupNormalization-21's body evaluated with a binary32 stash). onnxruntime
  and `onnx.reference` compute them in binary64: `LayerNormalization` differs by `1.1e-5` relative
  on a row whose deviations are `2e-3` around 1. Under `torchlean imported` at binary64 a
  conversion between two value types is the identity at the session's scalar
  ([below](#imported-programs-as-models)), so the stash casts vanish there: on CUDA that document
  matches onnxruntime within `3e-14` and differs from the checker by `6.2e-6`.
- **Where a reference departs from the schema.** onnxruntime's `GroupNormalization` is `3.5e-3`
  off the schema's body at both precisions, its binary64 `Shrink` rounds through binary32, its
  binary32 `Elu`, `Selu` and `Celu` compute `exp(x) - 1`, its `Sigmoid` flushes results below
  `1e-38` to 0, and its `Mish` gives `-0` at `-104`; it also refuses some `ConvTranspose` output
  paddings below `max(stride, dilation)` by a second shape check ("Computed output shape is
  inconsistent": stride 1 with dilation 2 and padding 1, stride 2 with dilation 3 and padding 2,
  stride 1 with dilation 3 and padding 2), which PyTorch and the import accept and agree on within
  `4.8e-7`. `onnx.reference`'s binary64 cubic `Resize` is `2.2e-6` off the schema's formula, where
  the import is within `6.7e-15`, and its binary64 `Gelu` at `-6` gives `-0` (the value is
  `-5.92e-9`). The source coordinates of `Resize` are binary64 here and binary32 in onnxruntime
  (the Resizing row above).

## Imported programs as models

`TorchLean.IR.Imported` (`TorchLean/NN/IR/Imported.lean`) is general: it reads any capture document
whose program's steps are operator-graph nodes and conversions, from any frontend, with the
`"state"` entries saying which inputs are state. A conversion of Boolean, index or integer entries
to a value becomes `Op.cast` from that source (optimum's int64 attention mask cast to binary32,
say), and a conversion between two value ports is the identity at the session's scalar, since every
step runs at that one scalar (below); a call, platform, pullback or assertion step is refused.
`Imported.ofDocument` renumbers the graph's inputs so that the data inputs come first, then the
listed state, then one buffer per constant of a value, frozen or detached port, so the graph holds
only Boolean, integer and index constants and runs at every scalar. `Imported.run` replays the graph
through any interpreter of the `Ops` interface (`IR.Replay`): the checked pure interpreter, the
eager CPU tape and the eager CUDA tape record every node, and the session's reverse sweep
differentiates it. `Imported.layer σ τ` is the `nn.Layer` of a program with one data input, a value
of shape `σ`, and one output of shape `τ`; its state, roles and initial values are the imported
ones. So

```lean
let imported ← IO.ofExcept (IR.Imported.ofDocument document stateWords)
match imported.layer [32, 3, 32, 32] [32, 10] with
| .error e => throw (IO.userError e)
| .ok layer =>
  let trainer := Trainer.create (nn.Sequential.fromLayer layer)
    { target := .labels [32] [] 10, objective := .crossEntropy 1,
      optimizer := optim.sgd { lr := 0.01 }, backend := .maintained .cuda }
  let session ← trainer.open
  for sample in samples do
    discard <| session.step sample
```

trains an imported classifier on the minibatches `samples`, and `torchlean imported` does this
from the command line (`TorchLeanExamples/Interop/Imported.lean`). With `--inputs` it runs a model
of any data inputs (token ids, masks) under the checked pure interpreter on the CPU or through a
CUDA session (`--device cuda`, binary32 or binary64). Each input is an NPY file of the input's
shape. The runner stages its entries as binary64, so it refuses an integer of magnitude `2^53` or
more. The layer runs every step at the session's scalar, not at each step's own element type: a
binary32 program trained at binary64 computes in binary64.

An operator that needs a capability of the scalar (`Op.need`: `erf` and the exact GELU need `Erf`)
runs where the caller passes the scalar's capability record. `Imported.eval` and the `--inputs`
sessions do. `Imported.layer` cannot, since a layer's forward pass is generic in the scalar
(`nn.Layer.forward`). So a program with `erf` (BERT, ViT) is refused when `Imported.layer` builds
the layer, with the node that needs the capability, and runs through `--inputs` instead. A custom
operator is an error of the replay, and nothing relates `Imported.run` to `Program.eval` by a
theorem. The optimizer leaves buffers unchanged, so `BatchNormalization`'s statistics stay those of
the export, as in PyTorch's evaluation mode.

## What is checked

The unit test (`TorchLeanTest/Interop/ONNX.lean`) imports 62 small models, loads each in Lean and
runs 57 of them in Lean's reference runtime against `onnx.reference` (or, where `onnx.reference`
departs from the schema, the schema's formula in binary64 or PyTorch): within `1e-5` per entry for
binary32 models (`1e-4` for the normalization, reduction and transposed-convolution models), bit for
bit for binary64, binary16, bfloat16, special values, integer arithmetic, folded shapes, slices,
indexing, opset 6 broadcasting and the two-axis sum and mean; one run (`gather_at_run`) must fail.
It checks that each activation with an IR operator is that operator, the refusals listed in its
docstring, runs a program with a conversion of an int64 input as an imported model, and trains an
imported CNN with `Trainer.create` for three SGD updates, whose losses agree with PyTorch's within
`1e-5`. It checks the three Resize extent rules against their formulas on the decimal scale
factors `k / 100`, `1 / k` and `k / 8` at extents up to 64, a declared PyTorch extent against
PyTorch's interpolation, sizes computed from a `Constant` by `Floor`, `Cast` and `Concat`, slices
with steps from `INT64_MIN` to `INT64_MAX` on four axes, and a transposed convolution with stride
`2^32` run by the importer's JAX function and by Lean. The CUDA entries the imports reach
(strided slices, also with steps of `2^32` and more, padding, concatenation of any number of
inputs, cumulative sums, contractions, powers, `erf`, the exact GELU, casts of index and integer
data) are compared with the CPU rules by
`TorchLeanTest/CUDA/Layout.lean`, the replacing scatters by `TorchLeanTest/CUDA/Indexing.lean`, and
convolutions, transposed convolutions and pools whose strides and dilations of `2^32` are not read
(one window, one input entry, one kernel cell), which the CUDA entries clamp before their native
calls, by `TorchLeanTest/CUDA/Graph.lean`. The Resize extents, Split's parts, ConvTranspose's
refusal and the binary32 defaults are also compared with onnxruntime 1.32 on 464 cases outside the
suite. These are tests of the importer on these models and inputs. The importer
is Python, outside Lean's proofs, and no theorem says that the imported program computes what the
ONNX graph computes.

Measurements on exported models are in [the results below](#exported-models).

## Exported models

Measured on 2026-12-11, one seeded input per
model, CPU onnxruntime 1.32 as the ONNX reference. "Importer" is the importer's JAX function run
eagerly (XLA's CPU backend), before Lean; the TorchLean columns are the imported program run in
Lean through `torchlean imported --inputs`: on a CUDA session in binary32 (`--device cuda`, an
A100), or under the checked pure interpreter in binary64 on the CPU. Differences are the largest
absolute difference over the first output. Every row is one model and one input.

| Model | Exporter | IR steps, state tensors (entries) | Importer vs onnxruntime | TorchLean CUDA binary32 vs onnxruntime | TorchLean CPU binary64 vs onnxruntime |
| --- | --- | --- | --- | --- | --- |
| torchvision ResNet-18 (ImageNet weights) | torch.onnx 2.13, opset 18 | 180, 42 (11.7M) | 3.6e-6 | 3.3e-6 | - |
| torchvision MobileNetV3-small (ImageNet weights) | torch.onnx, opset 18 | 729, 108 (2.5M) | 5.7e-6 | 6.9e-6 | - |
| torchvision ViT-B/16 (ImageNet weights), exact GELU | torch.onnx, opset 18 | 1519, 156 (86.6M) | 7.2e-6 | 3.3e-6 | - |
| Hugging Face BERT-base, last hidden state, exact GELU | torch.onnx, opset 18 | 1383, 202 (108.9M) | 1.2e-5 | 6.7e-6 | 5.1e-6 (339 s) |
| Hugging Face GPT-2 small, logits up to 155 | torch.onnx, opset 18 | 1494, 156 (124.4M) | 1.7e-4 | 2.4e-4 (relative 1.8e-6) | - |
| BERT-base, dynamic axes at 1 x 8, exact GELU | optimum 2.1, opset 17 | 1534, 197 (108.9M) | 7.6e-6 | 4.8e-6 | - |
| GPT-2 small, dynamic axes at 1 x 8, an int64 mask cast to binary32 and to Booleans | optimum 2.1, opset 17 | 1746, 149 (163.0M) | 1.7e-4 | 2.3e-4 (relative 2.1e-6) | 9.8e-5 (331 s) |
| PaddlePaddle ResNet-18 (ImageNet weights) | paddle2onnx 2.1, opset 13 | 494, 102 (11.7M) | 6.2e-6 | 4.8e-6 | - |
| PaddlePaddle MobileNetV2 (ImageNet weights) | paddle2onnx 2.1, opset 13 | 1319, 262 (3.5M) | 8.6e-6 | 1.2e-5 | - |
| Keras MobileNetV2 (ImageNet weights, 96 x 96, softmax), explicit `Pad` | tf2onnx 1.17, opset 17 | 531, 123 (3.5M) | 1.9e-7 | 8.8e-7 | 6.5e-7 (86 s) |
| torchvision LRASPP MobileNetV3-Large, 224 x 224, bilinear Resize | torch.onnx, opset 18 | 643, 68 (3.2M) | 2.2e-8 | 2.2e-8 | 1.5e-8 (507 s) |
| torchvision DeepLabV3 MobileNetV3-Large, 224 x 224, bilinear Resize | torch.onnx, opset 18 | 654, 71 (11.0M) | 3.7e-9 | 3.7e-9 | - |
| U-Net with ConvTranspose upsampling, 64 x 64 | torch.onnx, opset 18 | 98, 26 (29.5K) | 3.0e-8 | 3.0e-8 | 2.1e-8 (92 s) |

LRASPP and DeepLabV3 have torchvision's random initialization (outputs below 0.09), and the U-Net
is a small random model. DeepLabV3's largest entry differs from onnxruntime's by one binary32 ulp
among near-equal entries, and the class chosen at every pixel agrees. The importer refuses no
operator of these models, and every one runs on CUDA. The binary64 interpreter on the CPU is slow
on the large vision models, so those rows are measured on CUDA only. The step counts are those of
the program before the importer drops the equations that no output reads (above); of optimum's
GPT-2 exported at 2 x 6 (not a row here), 12 of 1,747 steps are such equations.

Training: torchvision's ResNet-18 (10 classes, seed 0), exported in evaluation mode (the exporter
folds each BatchNorm into its convolution), imported and trained by `torchlean imported --labels`
for 100 SGD updates (learning rate 0.01, batch 32) on CIFAR-10 batches on CUDA in binary32, against
PyTorch 2.13 training the same fused network from the same weights on the same batches on CUDA
(TF32 off). The first-batch logits differ by at most 1.2e-7, and the first five losses agree to the
digits TorchLean prints (2.365236, 2.382915, 2.329010, 2.270628, 2.325770). Over the first ten
updates the losses differ by at most 2.9e-5; over the 100 they differ by up to 0.059 (2.1910 and
2.1963 at the last). That later gap is larger than PyTorch's own binary32 runs differ from each
other, and its cause, in TorchLean's binary32 training on CUDA rather than in the import, is open.
A TorchLean update took about 14 ms.
