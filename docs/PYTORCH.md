# PyTorch interoperability

This page is the reference for moving models between PyTorch and TorchLean: how the Python package
`python/torchlean` captures a PyTorch graph, what each captured operator means in the IR, the ONNX
reader, the Lean code that writes PyTorch modules, and the readers of `state_dict`s. The
[PyTorch README](../TorchLean/NN/PyTorch/README.md) has an example, and [the IR reference](IR.md)
describes the IR that the captures write.

Decorated Python models keep PyTorch's execution and autograd. The imported artifact has Lean
semantics, but its checks do not establish that the capture matches the Python source or that
PyTorch's kernels implement those semantics.

## Semantic correspondence

The interchange has results of four kinds, and a claim about an imported model should say which it
uses.

- Proved in Lean: the round trip of the codec of operator records (`Op.decode_encode`, under
  [Wire records](#wire-records)) and of artifacts (`TorchLean.IR.Artifact.ofJson_toJson`); that a
  loaded program passes `Program.check .reference` and its payload `Payload.check`
  (`TorchLean.IR.load_ok`, and `TorchLean.IR.loadFlow_ok` for every block of a flow); that the
  program gives each value of the document's `declared_types` the element type and shape that the
  capture recorded (`TorchLean.IR.load_declared`); and the round trips of `state_dict` documents
  (`readState_writeState`, `loadStateDict_stateDict`).
- Checked when a document is loaded or verified: the declared types, which `TorchLean.IR.load` and
  `TorchLean.IR.loadFlow` compare with the program, and, with `torchlean.verify`, a run of the
  program at supplied arguments on the reference runtime and its comparison with PyTorch's
  reference outputs.
- Measured: the agreements with PyTorch's kernels marked "(measured)" below were observed on the
  inputs that were run. No theorem extends them to other inputs.
- Not covered: no theorem says that a capture translates the Python program, or that PyTorch's
  kernels compute the IR's semantics. The sections below state where the IR's meaning is known to
  differ from PyTorch's kernels. The constraints that a capture records (`capture_constraints`) are
  reported as not checked.

## Capture

From the repository root,

```bash
PYTHONPATH=python python3 -m torchlean.export model.py Net graph.json --example-shape 1,4
```

builds the model with the zero-argument constructor `Net` of `model.py` in evaluation mode,
captures it at a `torch.randn` example of shape `[1, 4]` and writes its capture document to
`graph.json`. With `--require-torch-export` the command fails where the capture would fall back to
FX. From Python, `torchlean.export.export_torchlean_graph_json(model, example, path)` writes the
same document and returns it.

The lowering reads graphs in `torch.export`'s default form and in core ATen after
`run_decompositions()`. `torchlean.export` takes the model's `torch.export` graph when every node of
it lowers and FX's symbolic trace otherwise, and with `prefer_torch_export=False` it skips
`torch.export`. `torchlean.verify` captures the `torch.export` graph and checks it, and
`@torchlean.compile` lowers the graph that `torch.compile` hands its backend. A `torch.export` graph
that sets grad mode (`no_grad` or `enable_grad`) or autocast is refused, including inside nested
regions. `torchlean.export` does not fall back to a symbolic trace there, since it would drop the
mode. A mode that PyTorch's exporter erases before capture cannot be recovered from its graph;
the checks therefore make no claim that the source's gradient choices were preserved. Capture also
checks node provenance for grad-mode regions in core ATen decompositions.

The modules of `python/torchlean` split the work:

- `_fx` reads the dtypes, shapes, operator names and parameter payloads of FX nodes.
- `_bind.bind_arguments` gives every call's keywords PyTorch's parameter names, once per graph and
  before any lowering reads them. PyTorch's parser accepts NumPy's `axis`, `keepdims`, `x`, `a`,
  `x1` and `x2` for `dim`, `keepdim`, `input` and `other`, so `torch.sum(x, axis=1, keepdims=True)`
  is `torch.sum(x, dim=1, keepdim=True)`. A call with keywords is refused when it gives one
  parameter twice, or when its arguments bind to no overload or to overloads that name them
  differently.
- `_pointwise` plans the pointwise operators with their Python scalar operands and expands the
  plans into capture nodes.
- `_structure` plans indexing, scatters, statistics, random draws and buffer updates.
- `_emit` gives each call its node kind and expands the structural plans into capture nodes.
- `_graph` chooses the graph and resets the module state that a capture fills, one capture at a
  time.
- `_artifact.lower` writes the capture nodes as the steps of a typed artifact of format
  `torchlean.ir` (`TorchLean.IR.Artifact`): inputs, constants with their words, casts and registered
  operators, each step at its element type. The JAX capture (`jaxpr.py`) calls it too.
- `_hop` lowers the control-flow operators that torch.export records, `torch.cond`, `while_loop`
  and `map`, to the IR's flows, unrolls a `map` whose body draws (`_hop.draws`) and inlines
  `invoke_subgraph`
  ([IR reference](IR.md#frontend-lowering)). `_flow.lower` then writes the capture nodes as a
  flow artifact (`TorchLean.IR.FlowArtifact`) whose blocks are typed artifacts, as for JAX.
- `_dynamic.rewrite` gives a graph that reads a size or a number from data a graph without symbols,
  a selection over the values of each size (below).
- `export` writes the document
  `{"artifact", "frontend": "pytorch", "capture_constraints", "declared_types"}`.
  `declared_types` gives each lowered tensor value's step output, in its block for a flow artifact,
  and the element type and shape that FX's metadata records for it, and `TorchLean.IR.loadFlow`
  refuses a program that gives one of them another type. `torchlean.verify` adds the
  `"arguments"` for an execution and the `"reference_outputs"` for a comparison.

The facts that the capture shares with Lean come from Lean's op table (`TorchLean.IR.opTable`,
`TorchLean/NN/IR/Table.lean`), which `torchlean._table.op_table()` reads and keeps until its source
changes. It reads the file `$TORCHLEAN_OP_TABLE` when that variable is set, else the table that the
default checker of `torchlean.verify` writes: `$TORCHLEAN_VERIFY ir --op-table`, the native
binding's `op_table`, or the repository's `.lake/build/bin/verify ir --op-table`. The table gives
the format name, the record version, the JSON of each element type, the codec's codes (the bitcast
word and cast source codes among them) and the steps of every pointwise operator at each operand and
result type.

A PyTorch model can also come in through StableHLO. With PyTorch 2.8.0 and torch_xla 2.8.0,
`torch_xla.stablehlo.exported_program_to_stablehlo(torch.export.export(model, args)).get_stablehlo_text("forward")`,
with `PJRT_DEVICE=CPU`, writes the module, and `torchlean.stablehlo` imports it
([python/README.md](../python/README.md#stablehlo)). The importer parses with JAX's MLIR bindings,
so it needs JAX whichever framework wrote the module. It follows the StableHLO spec, so the
imported program has the spec's meaning of the operations that torch_xla wrote, not the ATen
meanings listed under [Captured operators](#captured-operators).

## ONNX

`python3 -m torchlean.onnx MODEL.onnx OUT.json` (`python/torchlean/onnx.py`) reads a static ONNX
graph and writes it as a typed artifact (`TorchLean.IR.Artifact`) of registered operators. Each step
runs at the floating element type (binary16, bfloat16, binary32 or binary64) of the ONNX value it
computes, and each initializer the graph reads as data is a constant holding its own words.
Broadcasting becomes `Op.broadcast` steps, by each operator's ONNX version (NumPy's, or `broadcast`
and `axis` below opset 7). With `--sources SOURCES.json` it also writes the ONNX source of each
step. `Conv` is one `Op.conv` with its groups and every leading axis, and inference
`BatchNormalization` is `(x - mean) / sqrt(var + epsilon) * scale + bias` in that order. A
`ReduceSum` or `ReduceMean` is one reduction over all its axes (a row-major fold in the element
type), and `Softmax` below opset 13 keeps ONNX's coercion to two axes. Its format name, record
version, codes and element types come from Lean's op table (`op_table()`). Lean reads the result
with `Artifact.ofJson`, `Artifact.load` and `Program.eval`, a replay in the source precision.
`torchlean.onnx` rejects integer and Boolean data, nodes mixing element types, a mean over an empty
fiber, custom operator domains and a graph input with an initializer default, which the artifact
cannot hold, unless `--bind-defaults` binds it to its default (a constant step). Integer shape and
reduction-axis initializers remain metadata. Square roots, BatchNorm's included, are IEEE's root at
every operand, `Op.sqrt` at `.unclamped`.

## Export

`TorchLean/NN/PyTorch/Export.lean` and `TorchLean/NN/PyTorch/Export/IR.lean` write PyTorch code.

- `Export.lean` holds the string helpers the exporter shares: the Python literals of Booleans,
  shapes, floats and tensors, joined lines and indentation.
- `Export/IR.lean` is the general model code path: it writes an operator graph with its
  payload (`TorchLean.IR.LoweredGraph`) as a standalone PyTorch module (`PyTorch.emit`). Its
  `nn.Parameter`s are the trainable slots of the model's state that the lowered graph lists
  (`LoweredGraph.state`, which `IR.lowerForward` fills from the model's `requiresGrad` flags), one
  attribute per slot however often it is read, and every other constant is a buffer.

`Export/IR.lean` writes an operator with a PyTorch function as one call of it, by its
`TorchLean.Op` constructor: the inputs in port order and the attributes as PyTorch's keywords
(`dim`, `dims`, `shape`, `rounding_mode`). Its layer and batch normalizations are the first pass
of `Tensor.layerNorm` and `Tensor.batchNorm`: with running statistics the centered input divided by
the IEEE root of the running variance plus epsilon, NaN in a channel where that sum is negative, as
in PyTorch, and with batch statistics each centered channel divided by its scale and by the root of
the mean of its squared scaled entries plus the scaled epsilon. They have none of the fallbacks
that TorchLean takes where that pass is not finite, and PyTorch's kernels compute them, so they are
written only at `nativeKernels := true`: in binary64 the channel `[M, M, -M]` of the largest finite
`M` at epsilon `1` gives NaN, where `Tensor.batchNorm` gives about `[0.71, 0.71, -1.41]`, and a
running variance and epsilon of `2^1023` give the input `2^512` the value `0`, where
`BatchNorm.runningStd` is `2^512` and the value is `1`. It has its own code for graph inputs,
constants and random draws, for the parameters of `linear`, convolution and the normalizations,
and for layouts PyTorch has no one call for (pooling, `gather`, `scatter`, `slice`, `pad`,
`broadcast`, `contract`, `broadcastedIota`). The reductions have their own code too:
PyTorch names each `reduce` operation separately and reads an empty axis list as every axis, and a
product over axes is a loop over each fiber in row-major order, which `torch.prod` would regroup.
So do the IR's own formulas (sigmoid, SiLU, softplus, GELU, `safeLogSoftplus`, the clamped `sqrt`,
the masked softmax, `topkMask`). The tuple results of `cummax`, `cummin`, `sort` (a stable sort) and
`topk` (the stable sort's first `k`) have their own code as well, which keeps their index outputs.
The GELU formula calls `torch.nn.functional.gelu` with its `approximate`. SiLU and GELU return their
limits, `+∞` at `+∞` and `-0` at `-∞`, and evaluate their formula at zero there, so that no autograd
slope is a NaN. The emitted slope at `-∞` is then `+0`, where the operator's derivative gives `-0`.
Softplus at `beta = 0` takes its value from a detached formula, so its slope is the operator's `0`
there. At an infinite `beta` its slope is a NaN, where the operator's is the sigmoid of
`x * beta`. Autograd divides the cotangent `g` by `beta` first, so the gradient is infinite where
that quotient overflows: in binary64 at `x = 0`, `beta = 1/2` and `g = 2^1023` it is `+∞` and the
operator's pullback `2^1022`, and at `x = 1` and `g = 1` it is infinite at every
`0 < |beta| ≤ 2^-1024`.
The extrema and `relu` give a zero result IEEE 754-2019's sign, and `fmax` and `fmin` select the
operand that `Context.isFmaxFirst` and `Context.isFminFirst` name, so the gradient goes to it as the
pullbacks send it, where `torch.fmax` and `torch.fmin` send it to the first operand at a tie of
opposite zeros. A mean over an empty fiber and the mean squared error of empty inputs are `+0`. A
random node reads the draws `TorchLean.Random.uniform` makes for its key from a buffer that `emit`
writes, and a broadcast iota its indices from a buffer, so they follow the module to its device. A
normalization's epsilon is written as a literal unless its constant has an attribute: one that reads
a slot of the model's state is that slot's attribute, so loading the state changes it. A truncating
division floors the exact quotient `|a| / |b|` and takes the sign of `a / b`, as the operator does,
since `rounding_mode='trunc'` truncates the rounded quotient: `10` at `(1, 0.1)`, where the operator
gives `9`. A flip names each axis once, as `Tensor.flip` reverses an axis named twice once and
`torch.flip` refuses it. `torch.frexp` is written only at `nativeKernels := true`, as its autograd
gradient divides by the exponent's power of two computed in binary32, which overflows or underflows
where the pullback's `ldexp` does not. A layer normalization over no axes or over an empty axis is
refused, as is a batch normalization with batch statistics without an axis besides the channel
axis or with an empty one, as PyTorch reads no axes as every axis and takes no extremum of an empty
axis. So are input nodes that read one argument at ports no one tensor reads at, where `Graph.eval`
fails too, and a class name that the module uses otherwise, such as `_MulDiv`, which it defines, or
`super`, which it
calls. The training script takes no step where the loss has no path to a parameter. A reduction,
mean, matrix product, scaled matrix product, contraction, pool or cumulative sum, product, maximum
or minimum in an order other than the left fold (`Tensor.ReduceOrder`) is refused, as PyTorch fixes
no order.

## Wire records

A `torchlean.ir` artifact records each registered operator by its codec record
(`TorchLean/Tensor/Op/Wire.lean`): `Op.encode` writes the record version
(`Op.Wire.formatVersion`, 20), the operator's tag and its implicit shapes and attributes, one field
each (`Op.Wire.Field`). `Op.decode` reads a record of that version back and rejects any other
record, version or tag. The round trip is proved in Lean:

```lean
theorem Op.decode_encode (op : Σ ins outs, Op ins outs) : Op.decode (Op.encode op) = some op
```

It is about the codec only. The JSON reading (`TorchLean.IR.Artifact.ofJson`, with its round trip
`TorchLean.IR.Artifact.ofJson_toJson`), the program check (`TorchLean.IR.Artifact.load`, with
`Artifact.load_ok`) and an operator's meaning are separate.

The capture writes a pointwise operator from the op table's entry for its name
(`TorchLean.IR.Pointwise.Entry.name`). GELU's `approximate` and a rounded division's `rounding_mode`
select the entry (`TorchLean.IR.Pointwise.Entry.keyword`), and the entry's form for the operand and
result types gives the steps: templates (`TorchLean.IR.Pointwise.Template`) whose operand shape
`{"operand_shape": null}` the capture sets to the node's shape, which gives the records of the form
at that shape (`TorchLean.IR.Pointwise.Entry.form?_records`). `_artifact.lower` counts a negative
dimension from the end of the shape it indexes and writes axes, shapes and convolution geometry as
fields of the record. PyTorch, JAX, StableHLO and ONNX fix no order for a sum, a mean, a
contraction, a matrix product, a pool or a cumulative sum, product, maximum or minimum, so the
captures write each of them in the left fold, the field `{"order": "leftFold"}`
(`Tensor.ReduceOrder.leftFold`, the operator table's default order). Each parameter tensor, such
as the weight and bias of a `linear` node, becomes a constant step holding its words. The format
name is `TorchLean.IR.formatName`, which the capture reads from the op table.

## Captured operators

### Overloads, components and creation operators

The capture matches complete ATen overload names and listed FX callables or methods. For
example, `aten.log.default` lowers to `log`, while `log1p`, `log2` and `log_softmax` have lowerings
of their own, and `aten.slice.Tensor` with a positive step lowers to one `slice`. Each operator
becomes one node with its axes as attributes: `amax`, `sum.dim_IntList` and `prod` one `reduce`,
`mean.dim` one `mean`, `_log_softmax` one `log_softmax`, `constant_pad_nd` one `pad`, `expand` one
`broadcast`, and `flip`, `cat`, `permute` and `slice.Tensor` one node each. A binary16 or bfloat16
`sum` or `mean` is that node in binary32 between two casts, since ATen's CPU kernels accumulate
these formats in binary32 and round once (measured), while `prod` rounds each step in the format,
as one `reduce` does. The value components of
`native_layer_norm`, the inference batch norm and max pooling with indices, and every component of
a split, become the node itself, and component *i* of `unbind` is the `select` of index *i* along
its axis. The means and reciprocal standard deviations of `native_layer_norm` are those over its
normalized axes, kept, as for group norm. Another component is refused, except the index outputs
and the functional batch norm's statistics described below. Creation
operators (`arange`, `linspace` and `logspace` among them) are constants PyTorch computes from the
same arguments, and a tensor of one value
(`zeros`, `ones`, `full`, `scalar_tensor`, their `_like` and `new_` forms and `fill`) is that
value's one constant word broadcast to the shape, however large the tensor. A binary16 or
bfloat16 fill value of `full`, `full_like`, `new_full`, `fill` and `scalar_tensor` is rounded once
to that format, where PyTorch rounds through binary32. FX evaluates an input-independent creation
while tracing, so under FX the constant is the tensor PyTorch made. An uninitialized allocation
imports as the destination of a full overwrite such as `zero_` or `fill_`. The `torch.export`
path refuses a graph that reads its contents.

### Default-graph operators, composites and transposed convolution

The default graph keeps some operators that core ATen decomposes. `Tensor.T`, `mT`, `mH`, `H`,
`adjoint`, `swapdims`, `swapaxes`, `movedim` and `moveaxis` are one `permute` each (`T` below rank 2
is its operand), `rsub` is `sub` with its operands swapped, and `silu` is `Op.silu`. PyTorch's CPU
formula, `x / (1 + exp(-x))` in the opmath type, is a NaN at `-∞` and `-0` once `exp(-x)` overflows,
where `Op.silu` returns the limit and keeps the tail. `stack` is one `cat` of its operands, each
reshaped to an axis of extent one there. `repeat_interleave` with an int count gives each entry an
axis of extent one, broadcast to the count and merged. `roll` concatenates two slices along each
rolled axis, and `tril` and `triu` select between the operand and zero by a constant mask.
`Tensor.unfold(dimension, size, step)` stacks `size` slices of stride `step` on a new last axis,
slice *j* starting at entry *j*, so that window *i* holds the entries from `i * step`.
`Tensor.cpu()` and `to` with a device, a memory format or another tensor convert to the result's
dtype. The report leaves devices unchecked (`frontend_device_layout_constraints`), and a layout
other than `torch.strided` is refused. A `linear` weight or bias that is not a parameter, buffer or
constant is an operand of the node after its input. An operator of a tensor result with no
lowering of its own that eager PyTorch runs as a composite of other ATen operators, having a
`CompositeImplicitAutograd` kernel and no CPU kernel (`einsum`, `outer`, `type_as`, `expand_as`,
`conv_transpose2d`), is replaced by that composite, traced at fake CPU tensors of its operands'
shapes and dtypes, whose operators are then captured or refused as anywhere else (`item`, whose
composite gives a number, is refused). The default graph keeps such operators, which the core
graph has decomposed already, and under FX `torch.einsum` is the one. An `einsum`
becomes diagonals, sums, permutations, reshapes and `bmm`s in the order of the contraction path
the graph records, which is opt_einsum's from three operands on when it is installed (the
`torch.einsum` docstring).
A transposed convolution (`aten.convolution` with `transposed`, which `conv_transpose1d`, `2d`
and `3d` reach) is the convolution at stride 1 of its input with `stride - 1` zeros between
entries and `dilation * (kernel - 1) - padding` zeros at each end, `output_padding` more at the
far end and a negative amount cropping, by the kernel with each group's two channel axes swapped
and its spatial axes reversed. Those zeros multiply the kernel, where eager PyTorch adds only the
products of input entries, so an infinite or NaN kernel entry gives NaN where eager PyTorch's
output can be finite. Its sums round in the IR convolution's order, which is not eager PyTorch's,
so finite results can differ in their last places, as for the other convolutions.

### Top-k routing

The mixture-of-experts routing idiom `torch.zeros_like(p).scatter(-1, torch.topk(p, k).indices, 1)`
lowers to one `top_k_mask` node, and the `topk` call and the zeros it scatters into must have no
other users. For partial selection (`0 < k < width`), the capture document's `capture_constraints`
records the assumption that each score row is finite and that its `k`-th largest score is strictly
above its `(k+1)`-th. Without that gap, PyTorch may select different tied experts than the IR's
lower-index rule. Selecting zero or all entries needs no gap. The check report keeps these
constraints with `capture_constraints_status="not_checked"`: a successful structure, type or
sample check does not prove them for other inputs.

### Mutating overloads and `dtype` arguments

The capture refuses mutating overloads, `view(dtype)` reinterpretation and unsupported tuple
producers, and writes no artifact for them. The mutating overloads it accepts are `index_put_`,
`index_add_`, `index_copy_`, `copy_`, `scatter_`, `scatter_add_`, `zero_` and `fill_` of a fresh
destination, `detach_`, which is `Op.detach` (below), and training batch normalization's
`num_batches_tracked` update (below). A
`dtype` argument of `sum`, `prod`, `mean`, `cumsum`, `cumprod`, `softmax` or `log_softmax` casts the
input to `dtype` before the operation, as their docstrings state. Eager `mean` to binary16 or
bfloat16 from another type sums the uncast input in binary32 and rounds the quotient once instead
(measured), and the comparison with it can fail there.

### Pointwise and special functions

The core ATen pointwise operators `neg`, `rsqrt`, `erf` and `gelu`, every core overload of `div` and
`pow`, `expm1`, `log1p`, `exp2`, `log2`, `log10`, `tan`, the hyperbolic functions and their
inverses, `asin`, `acos`, `atan`, `atan2`, `hypot` and `remainder` become IR pointwise nodes. So
do the exact `floor`, `ceil`, `round` (zero decimals), `trunc`, `frac`, `sign`, `copysign`, `fmod`,
`fmax` and `fmin` of floating tensors. Each means its mathematical definition or IEEE 754-2019's
operation (`rsqrt` is `1 / sqrt x` rounded twice, so binary64's `rsqrt 3` is one ulp above IEEE's
`rSqrt 3`). Where PyTorch's CPU kernels compute something else, the capture keeps these
definitions, and [the IR reference](IR.md) lists the differences. Among them, `remainder` gives a
zero result the divisor's sign, as `torch.remainder` documents (Python's `%`) and eager PyTorch does
not. `fmax` and `fmin` return the values of IEEE 754-2019 `maximumNumber` and `minimumNumber`, with
`+0` above `-0`, a case PyTorch's documentation leaves open. The tanh `gelu` computes `√(2 / π)` in
the format, TorchLean's choice of schedule, one ulp below PyTorch's once-rounded constant in
binary32.

The `torch.special` functions that `TorchLean.SpecialFn` names, with `polygamma`, `lgamma`,
`digamma`, `i0`, `igamma` and `igammac`, become one `Op.special` node each, of float32 and float64
operands only. Their meaning is the real function,
which no binary format executes, so a run at one refuses the step. `torch.frexp` becomes `Op.frexp`,
C's `frexp`, and `torch.linalg.householder_product`, `torch.orgqr` and `torch.ormqr` become the
products of their Householder reflectors. [The IR reference](IR.md) states each one's meaning and
refusals.

TorchLean's binary kernels for the elementary functions can differ from PyTorch's in the last bits.
`asin`, `acos`, `atan` and `atan2` are rounded correctly, and on the measured samples PyTorch 2.13's
binary32 and binary64 kernels on x86-64 are within one ulp of them. Binary16 and bfloat16 inputs are
widened to binary32 where those kernels compute in binary32. Reduced-precision products with a
one-element operand of another dtype, and quotients with a one-element operand, keep that operand in
binary32 on either side, so `torch.mul(s, x)` is `x * s`, where PyTorch converts a left scalar to
the tensor's dtype. Python's `s / x` is true division, where PyTorch computes `reciprocal(x) * s`.
`pow` of a floating result with a scalar exponent or base is one FloatLib power of the scalar's own
value in the computation type. PyTorch instead dispatches on the exponent rounded to the tensor's
dtype: products for `2`, `3` and `-2` and square roots for `±0.5` in binary32, binary64 and
bfloat16, while binary16 calls its own `pow`.

### Conversions, scalar operands and clamp bounds

A conversion is one IR cast, which rounds once, also from an integer or binary64 source to binary16
or bfloat16, which `c10::convert` rounds twice, through binary32. For one, binary64
`1 + 2^-8 + 2^-40` (bits `0x3FF0100000001000`) becomes binary32 `0x3F808000` there. That is the
bfloat16 midpoint `1 + 2^-8`, and ties to even give `0x3F80` (`1.0`). The IR gives the correctly
rounded `0x3F81` (`1.0078125`), so a comparison with PyTorch rejects such a conversion, by design.
To an integer type, a floating value truncates toward zero, a truncated value the type cannot hold
is an execution error, and integer values wrap modulo `2 ^ width`. A Python scalar operand, of these
operators or of `add`, `sub` and `mul`, and a scalar bound of `clamp_min` and `clamp_max` become
constants rounded once from the int64, uint64, binary64 or Boolean value PyTorch wraps them in. An
integer beyond `2^53` therefore rounds once to binary32, binary64, bfloat16 or binary16.
`clamp_min`, `clamp_max` and `clamp` with one bound, scalar or tensor, are the IR's `clamp_min` and
`clamp_max`, IEEE maximum and minimum with the gradients of `torch.clamp_min` and `torch.clamp_max`,
with the bound converted to the operation's result type. So an int32 tensor clamped at `0.5` gives
binary32, `clamp_min(-0.0, 0)` is `+0.0` (PyTorch's kernel keeps `-0.0`), and a NaN bound gives
NaNs. The IR's `relu` returns `+0.0` at `-0.0`, where eager PyTorch returns `-0.0`. The tanh GELU
uses the arithmetic order of PyTorch's CPU kernels at the DEFAULT capability level, which
`ATEN_CPU_CAPABILITY=default` selects and which rounds `κ x³` and `x + κ x³` separately. At the AVX2
and AVX-512 levels PyTorch fuses that sum on x86-64, and we have not measured other processors or
CUDA. [The IR reference](IR.md#frontend-lowering) lists the rules and the elements that
PyTorch's scalar loop computes differently.

### float8 values

A value of the four float8 formats (`float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2`,
`float8_e5m2fnuz`) is an input, a constant, a conversion's result or a movement of a float8 value
(`view`, `reshape`, `flatten`, `permute`, `transpose`, `t`, `unsqueeze`, `squeeze`, `expand`,
`slice`, `contiguous` and `clone`), and only these and the outputs read it. Any other operator of a
float8 value is refused, and so is `float8_e8m0fnu`. Every float8 word converts exactly to binary16,
bfloat16, binary32 and binary64. A conversion to a float8 format rounds once, also from binary64,
which PyTorch rounds through binary32 first. Overflow in a conversion to `float8_e4m3fn` depends
on PyTorch's device conversion: it can saturate to `±448` or produce the format's NaN. Capture
checks that policy for the recorded source and target devices, including the `non_blocking`
setting. For saturation it clamps the operand to `[-448, 448]` before rounding, preserving NaNs;
otherwise it uses the ordinary cast. If the policy cannot be established, capture refuses the
conversion. The JAX importer's conversion gives the NaN, as XLA's does.

### Scans, sorting and pooling indices

`cumsum` and `cumprod` scan in PyTorch's accumulation type (binary64 for binary32, binary32 for
binary16 and bfloat16) and round each prefix. `cummax` and `cummin` keep the later of tied entries
and the later NaN. `sort` with `stable=True`, and `max.dim` and `min.dim` (a stable `topk` of one
entry, between negations for `min.dim`), keep the first of tied entries, as ATen does. These
tuple-valued operators of a rank-0 operand are refused, values and indices alike. `topk` is the
IR's stable `topk`, its indices `Op.topk`, where ATen's result is uniquely determined. For `k > 0`,
execution fails where two adjacent entries of a fiber's first `min(k + 1, n)` in the requested
order tie (equal values, `-0` and `+0`, two NaN), which ATen orders either way. `topk` with
`sorted=False` and `k > 1`, and `sort` without `stable=True`, are refused. The indices of
`max_pool2d_with_indices` and `max_pool3d_with_indices` are each window's first maximum or last
NaN, as `cpu_max_pool` takes them on contiguous operands, through constant gathers and
`Op.argmax` (a window of padding only and an operand without planes are refused). The values are
the IR `pool`, which takes `+0` over `-0` as the IEEE 754-2019 `maximum` does, where `cpu_max_pool`
keeps the first of the two. So a window of `-0` before `+0` gives the value `+0` and the index of
`-0`.

### Activations, comparisons and selection

`leaky_relu` is `Op.leakyReLU` at its slope, whose pullback sends the slope at `x = 0` as
`leaky_relu_backward` does. `elu`, `selu` and `celu` are `Op.elu` at the kernel's `alpha`, `scale`
and `input_scale`: `selu` at ATen's `SELU_ALPHA` and `SELU_SCALE`, `celu(x, alpha)` at `alpha`, `1`
and `1 / alpha`. Comparisons, `isnan`, `isinf`, `isfinite` and the logical and bitwise operators of
floating or Boolean operands are Boolean nodes, and `where` and `masked_fill` select with a Boolean
condition. `clamp`, `clip` and `hardtanh` are the IR `clamp`, `Op.clamp` at tensor bounds, whose
pullback sends the seed to the input on the closed interval for `clamp` and `clip`
(`clamp_backward`) and strictly inside it for `hardtanh` (`ties = interior`, `hardtanh_backward`),
and the rest of it to the bounds. For `clamp` and `clip` the bounds receive it as from
`clamp_backward_min_max`, except at `x < lo = hi`, where the lower bound receives it and PyTorch
gives it to neither.
`softplus(x, beta, threshold)` is `Op.softplus` at its linear tail, the documented
`log(1 + exp(beta * x)) / beta` as `x + log1p(exp(-x * beta)) / beta` where `x * beta > 0` and
`log1p(exp(x * beta)) / beta` elsewhere, and `x` where `x * beta > threshold`, where the
documentation says the implementation reverts to the linear function. The CPU kernel computes
`log1p(exp(x * beta))` instead, which is `+∞` once `exp` overflows below a raised threshold:
binary32 `softplus(95, threshold=100)` is `+∞` there, with a NaN slope, and `95` here. At
`beta = 0` the slope below the threshold is `0`, the derivative of the constant value, where
PyTorch's is `1 / 2`.

### Indexing, gathers and scatters

`diagonal` is a permutation, a reshape and a strided slice. `index_select`, `gather`, `scatter`
and `scatter_add` with indices from buffers or constants become one `gather` or `scatter` node
holding every coordinate, a scatter where its targets are distinct. So does `as_strided`: entry
*i* of `as_strided(x, size, stride, offset)` is the storage word at `offset + Σ i_k stride_k`, and
when every word read holds an entry of `x` in the strides and storage offset the capture records
for it, the node gathers those entries. A word outside `x`, such as a gap of `x[:, ::2]`, is
refused. Memory follows the layout of the inputs, which `torch.export` records but does not
check, so each `as_strided` adds a `strided_read` constraint: the value is PyTorch's when every
input has the strides and storage offset of the captured one. `argmax`, `argmin` and the index
outputs of `max.dim`, `min.dim`, `cummax`, `cummin` and the stable `sort` of floating operands
become steps of the registered operators `Op.argmax`, `Op.argmin`, `Op.cummax`, `Op.cummin` and
`Op.sort`, with int64 results. The stable `sort` of integer and Boolean operands, values and
indices, is `Op.sort` at their element: integer types by value, signed or unsigned, and `false`
before `true`.
For `argmax` and `argmin`, `dim=None` reduces the row-major flattening and a scalar is one entry.
An int64 or int32 index computed from the inputs makes the same kind of step. `embedding` is a step
of `Op.embedding`. `index_select`, `gather`, `take_along_dim` and `index.Tensor` are steps of
`Op.gather`, with a permutation where PyTorch places the selected axes, and `scatter`,
`scatter_add` and `index_put` are steps of `Op.scatter`, as are a `scatter` and a `scatter_add`
whose constant index repeats a target. A negative index of `index.Tensor` or `index_put` counts
from the end. TorchLean expands `take_along_dim` using the installed ATen composite. PyTorch
versions that wrap indices with a dimension produce a remainder before the gather. A gather
rejects indices outside its axis.
With a runtime index, these gathers and the writes that replace entries (`index_put` without
`accumulate`, `index_copy` and `scatter` of a tensor) also move integer and Boolean values, at
their element. The writes that sum and `scatter` of a Python value are floating only.

A repeated target of a scatter or `index_put` folds in row-major order of the index tensor, which
PyTorch leaves unspecified, so `scatter` keeps the update that the target has last. PyTorch's CPU
`index_put` with `accumulate=True` departs from that order on large inputs, and `index_put` without
`accumulate` at a repeated target is documented as undefined. `scatter_add` and `scatter_reduce`
sums and products of binary16 and bfloat16 accumulate in binary32 and round once, as the CPU kernel
does (measured), and `index_put` with `accumulate` rounds each step in the dtype, as its kernel
does. A write through a Boolean or uint8 mask index (`index_put`) is refused, and so is a mask
with other index tensors; a read by one mask (`index.Tensor`) is captured through the sizes read
from data (below).
`index_add` is `index_put` with `accumulate` at one axis, folding in the order of its index as
documented and rounding each step, as PyTorch's decomposition and its CPU kernel of a vector do.
Its CPU kernel of a matrix or higher sums binary16 and bfloat16 in binary32 (measured), and the
comparison with it fails there. ATen fuses `alpha` into the sum, and `alpha` other than 1 is
refused, as for `add`. `index_copy` is `index_put` without `accumulate` at one axis, as PyTorch's
decomposition is. Its docstring leaves a repeated target nondeterministic, and the CPU kernel and
the scatter both keep the last copy (measured). `index_add` and `index_copy` reject a negative
index, which `index_put` wraps: a negative runtime index fails at execution, and a negative
constant index is refused.
`scatter_reduce` with `sum` or `mean` is a scatter, a count and a division. With `prod`, `amax` or
`amin` it is one scatter with the rule `prod`, `max` or `min`, folding in the index's order along
`dim` as `scatter_reduce_two` does outside its expanded-index path. The rules `max` and `min` are
IEEE maximum and minimum, where ATen's kernel keeps the target at a tie, so its maximum of `-0` and
`+0` depends on their order. An index whose producer is `aten.expand` is refused along dim 0 for a
product, and an index expanded otherwise is outside this claim. Where `include_self` is false the
scatter is the same rule without the base (`.reduce op false`, the IR's `sum_exclude_self`,
`prod_exclude_self`, `max_exclude_self` and `min_exclude_self`), whose base entry at a written
target takes no part: a sum starts from `0`, a product from `1`, a maximum or minimum from the
first update landing there, and each update takes part once. A product's pullback multiplies the
others. A maximum's or minimum's shares a tie evenly among the participants. PyTorch's backward
also counts an excluded base entry equal to the result. A source of `scatter` or `scatter_add`
larger than the index gives the entries at the index's positions, as ATen reads it, and one of
another rank or shorter than the index along an axis is refused.

### Backward operators

An ATen backward operator the capture has no lowering of (`convolution_backward`,
`native_layer_norm_backward`, `native_group_norm_backward`, `embedding_dense_backward`,
`max_pool2d_with_indices_backward`, `avg_pool2d_backward`, `_adaptive_avg_pool2d_backward`,
`sigmoid_backward`, `tanh_backward`, and any other the formulas below name) is the pullback of its
forward operator, by one rule (`python/torchlean/_pullback.py`). PyTorch's autograd formulas
(torchgen's `derivatives.yaml`, in the torch wheel) give the derivative of a forward operator F as a
call of a backward operator B on F's arguments, results and cotangents. The capture reads a call of
B as that derivative: it writes a call of F at the arguments the formula reads off B's, with a
forward result B reads (the means of `native_layer_norm`, or the value of a call of an F with one
Tensor result, the `sigmoid` that `sigmoid_backward` reads) taken from the call of F in the graph
whose arguments agree, a tensor read only by its sizes zero, and an argument the formula leaves open
F's default or, for an integer list of fixed length (`_adaptive_avg_pool2d`'s `output_size`), the
one window of the cotangent's shape at which F gives it. A pullback node per result of B then reads
F's results, its differentiated inputs and the cotangents, and the typed artifact holds a pullback
step (`Program.Step.pullback`) of each IR step between them, from the last to the first, so the
derivative is that of TorchLean's operators and their rules. A formula argument of another form
keeps the formula from applying. Formulas also create zeros with `zeros_like` (`bernoulli`'s is
`zeros_like(grad)`), and a `zeros_like` call is read as zeros, never as such a derivative.
`embedding_dense_backward` is `embedding_backward` at `sparse=False`, and refused with a
`padding_idx` or `scale_grad_by_freq`, whose formula is not the derivative of `embedding`'s value.
The words of convolution, the normalizations, `sigmoid` and `tanh` can differ from ATen's in the
last bits, as the forward operators' do.

### In-place writes, constant folding, detach and integer operations

The default graph's `index_put_`, `copy_`, `scatter_`, `scatter_add_`, `zero_` and `fill_` are
their functional operators when the destination is fresh, their other operands are not the
destination, no later node reads it and its earlier readers allocate their results. A fresh
destination is an audited creation operator's result, an accepted one of these writes, or a
functional core or pointwise operator's result without an alias annotation and not tagged
`maybe_aliasing_or_mutating`. A write into an input, a view or a possibly aliased tensor is
refused, and so is an in-place operator whose result is unused, a dead update of fresh scratch
storage included. The default graph also accepts `add_` of
the integer 1 to an int64 scalar buffer whose only reader is that operation, its result possibly
used. This structural rule includes the batch norm's `num_batches_tracked` increment and computes
the updated value out of place at capture.

`slice_scatter`, `select_scatter` and `col2im` (`fold`) are constant scatters. `any` and `all`
compare a binary32 sum of zeros and ones with zero, empty fibers giving false and true. Supported
deterministic integer and Boolean operations with constant operands, such as an `arange` or a
causal mask, are folded at capture only when their schemas declare no mutation. `detach_` of such a
value folds to its operand's value, as does that of a tensor literal (`lift_fresh_copy` then
`detach_` in the default graph). A `detach_` of another floating value is `Op.detach`, the value
with a zero tangent: torch.export writes the program's later reads of the tensor as reads of its
result, so `y = 2 * x; y.detach_(); y * x` has the derivative `2 * x`, as in PyTorch. The
out-of-place `detach` of a floating value is `Op.detach` too. PyTorch 2.13's core decomposition
writes `detach` as `alias` with `detach` as the node's `original_aten`, which is `Op.detach`, and
drops `detach_` with no trace, so a decomposed graph of the program above has the derivative of
`(2 * x) * x`. The capture itself never decomposes, and the document of a decomposed program
carries a `decomposed_program` constraint, which says that its derivatives assume no `detach_`. A
symbolic trace keeps the later reads on the operand, and a `detach_` whose operand it reads later
is refused. Comparisons of
computed integers read their values, integer `add`, `sub` and `mul` wrap modulo `2 ^ width` and
integer `maximum` and `minimum` follow the type's order, as ATen's integer kernels do. Bitwise
operators and shifts of integers act on their words, `>>` filling with the sign bit of a signed
type and zeros of an unsigned one, and an amount of the width or more (PyTorch: undefined) shifts
every bit out. The index outputs of an unstable `sort` are refused: ATen orders equal entries
either way there.

### Attention, FFT, complex values and compositions

`scaled_dot_product_attention` of the default graph is its docstring's equivalent code, except that
a row whose scores are all `-inf`, as one with every key blocked, gets zero weights and a zero
derivative, as PyTorch's kernels and the core graph's math decomposition give them, where that code
gives NaN for both. Binary16 and bfloat16 compute in binary32, and `dropout_p > 0` is refused.
Adaptive average pools follow the CPU kernel's windows and divisions, and nearest upsampling gathers
at PyTorch's indices.
`rfft` and `irfft` are `Op.rfft` and `Op.irfft` on the paired-real form, which trim or zero-pad the
operand's axis to `n` samples or `n // 2 + 1` bins as torch does, the imaginary parts that `irfft`
ignores (frequency 0 and, for an even `n`, `n / 2`) set to `+0` first. Between them a
complex64 or complex128 value is held in that form, its parts on a last axis of 2 in binary32 or
binary64: `view_as_complex` and `view_as_real` are the paired tensor, `real` and `imag` read one
part, and slices, selects, `unsqueeze`, `view` and `reshape` move the pairs. A quotient of
`a + bi` by a nonzero finite number `d` is `c10::complex`'s division by `d + 0i`,
`((a + b*r) * s, (b - a*r) * s)` with `r = 0 / d` and `s = 1 / (d + 0 * r)` in the parts' format
(`torch/headeronly/util/complex.h` of PyTorch 2.13), and gives eager's words. The product of
`a + bi` and `c + di` is `(ac - bd) + (ad + bc)i`, each operation rounded, and agrees with eager
within a tolerance only: on an AVX512 CPU the kernel fuses multiply-adds in the entries after the
last whole vector. Any other reader of a complex value, and a complex input, constant or output,
is refused. Group norm, the training batch norm (its running statistics below), `cdist`, `pdist`,
linear and bilinear upsampling and `grid_sampler_2d` (bilinear or nearest, zeros or border
padding) are compositions. Grid sampling reads a NaN coordinate as `-1`, as `grid_sample`'s
docstring says, and an infinite one as the limit of the finite ones beyond it: zero outside the
image with zeros padding and the edge with border padding, while a singleton axis that
`align_corners` or border padding keeps at its only pixel reads that pixel. With zeros padding the
CPU kernel gives NaN in bilinear mode at both and zero in nearest mode at NaN instead. No error
bound relates these compositions to the CPU kernels.
`masked_scatter`, `nonzero_static` and `_embedding_bag` with constant offsets are captured too,
and so are `nonzero`, `masked_select` and an index by one Boolean mask, whose shapes depend on the
data (below). `linalg_vector_norm` is its docstring's formula
for each `ord` (the largest or smallest magnitude for `±inf`, the count of nonzero entries for 0,
the root of the sum of squares for 2 and else the `1/ord` power of the sum of `|x|^ord`) of its
input cast to its `dtype`, and a binary16 or bfloat16 norm is computed in binary32 and rounded
once, as ATen's CPU kernel does (measured).

### Random draws

`rand`, `randn`, `randperm` and training-mode dropout use TorchLean's generator under keys recorded
in the artifact, not PyTorch's stream. `aten.randn.default` of the four floating dtypes is
`Op.randn`, a deterministic Box-Muller approximation in the dtype's arithmetic on two 32-bit draws
per entry, each rounded to the dtype, `u1` clamped below by `1e-6` rounded to it, with no exact
normal law. The generator overloads are refused and `aten.randn_like` is not captured directly.

### Sizes and numbers read from data

A number that `.item()` reads (`item`, `_local_scalar_dense`) is, in PyTorch 2.13's export, an
unbacked symbol, and so is the count of `nonzero`, of `masked_select` and of an index by one Boolean
mask. `_dynamic.rewrite` removes them before the capture reads the graph. A symbol that the graph
uses only as a number is the tensor `.item()` reads, reshaped to no axes, detached, as the number
has no gradient edge to it, and converted to the Python number's type, binary64 for a float, int64
for an integer and Boolean for a Boolean, and Python's arithmetic on it (`operator.add`, `truediv`,
`floordiv`, `and_`, `sym_float`, `sym_ite`, ...) is ATen arithmetic on such tensors, as Python
computes it: `&` and `|` are bitwise, and a division or remainder by zero, of either sign, fails
with Python's message, as an assertion step. Python's integers are exact and int64 wraps, so an
integer result outside int64 (of `add`, `sub`, `mul`, `floordiv`, `pow` or `neg`) fails, as an
assertion step. So does an integer that binary64 does not hold, in a true division of integers or a
comparison of an integer with a float (which torch.export writes as a comparison with the integer's
`sym_float`), as Python computes these exactly and ATen after rounding the integer to binary64:
`k * k < 1` at `k = 2^32` and `1 / k` at `k = 2^53 + 1` fail. An operator that reads it where its
schema takes a number, not a tensor, is refused. A symbol that a shape uses, a size, is the index of
a selection that `_hop` lowers as a `torch.cond` with one graph per value of the size's range
(`shape_env.var_to_range`: `[0, numel]` for a count, the `torch._check` bounds for `.item()`):
branch `j` is the rest of the graph, the nodes that depend on the size, at the range's `j`-th value,
so each branch has fixed shapes. A count operator's coordinates are computed once, before the
selection: the positions of the true entries by a binary64 cumulative sum, scattered into
`numel + 1` rows of which branch `j` reads the first `j`, and the count is the binary64 sum of the
mask converted to int64 (the IR has no int64 sum or cumulative sum). torch.export's runtime
assertions (`_assert_scalar`) are assertion steps (`Program.Step.assert`) with its messages: a
bound of the size by an integer before the selection, where the size's natural range does not
imply it, and a check of the range where it is still open, and another condition, such as
`Eq(Mod(u0, 2), 1)`, is decided in each branch, a branch where it is false failing with its
message. A size without bounds is refused ("bound it with torch._check"). The selection gives all
of the graph's results, so a second size nests inside each branch of the first, and a capture
makes at most 1024 graphs (`_dynamic.BRANCHES`).

### Normalization

LayerNorm and BatchNorm nodes carry their weights, biases, eps and running statistics as
interchange words, and a mean over an empty fiber is refused. A weight, bias or running statistic
computed in the graph or passed as an input is a parent of the node instead. Batch norm, inference
or training, and group norm take the root of `var + eps` as it stands, so a negative or NaN sum
gives NaN in its channel or group, as in PyTorch. `aten._native_batch_norm_legit` is imported in
both modes: outside training its statistics
may be buffers or graph values, and in training they must be two buffers that only it reads. Its
functional form in the core dialect is imported outside training with buffer statistics, which it
returns unchanged as the updated buffers. With statistics from the graph inputs torch.export writes
them back as a user-input mutation, which is refused, and an FX capture of the raw ATen call is
refused. A binary16 or bfloat16 input of
`layer_norm` takes a binary32 weight and bias too, applied in binary32 before the one rounding, as
PyTorch's CPU kernel does (measured). A training batch norm with running statistics computes the
batch moments and returns the supported buffer updates as outputs. The
input and both statistics must have one type, binary32 or binary64. The update rounds `momentum`
to that type before forming `1 - momentum` and divides the sum of squared deviations by `n - 1` for
`running_var`. Only the updates the graph performs are returned (`torch.nn.functional.batch_norm`
itself does not increment `num_batches_tracked`). Updated buffers sharing storage with another
captured tensor or with an input are refused. By TorchLean's convention the program's own outputs
come first, then each updated buffer in the exported signature's BUFFER input order. PyTorch's
unlifted module returns only its own outputs. Captured buffers are constants, so each execution
starts from the captured state.

## Import

`TorchLean/NN/PyTorch/Import.lean` and `TorchLean/NN/PyTorch/Import/State.lean` read JSON weights
into Lean.

The bridge uses JSON because Python writes it with its standard library and Lean parses it without
depending on Python's pickle formats.

- `Import.lean` defines `linearLayers`, which reads the linear layers of a state dict, the JSON
  object (`Json.getObj?`) of nested arrays, each tensor with `TorchLean.Json.tensorOf` and the
  finite number reader `TorchLean.Json.finiteFloat` (`TorchLean/NN/Json.lean`), which reads a
  `Tensor Float s` when the JSON shape matches `s` and otherwise returns an error naming the value
  refused. `LinearChain.ofLayers` makes the layers
  one `LinearChain`, a nonempty stack whose type carries its input and output widths, for an
  importer that lowers one stack along more than one route.
- `Import/State.lean` reads a PyTorch `state_dict` word for word into the tensors of a signature,
  a list of names with their shapes and scalar types, which may differ from entry to entry
  (`TorchLean.PyTorch.readState`), from the `torchlean.state` document that
  `python/torchlean/state.py` writes. `TorchLean.PyTorch.writeState` writes that document and
  `readState_writeState` proves the round trip. `loadStateDict` and `stateDict` are the two at one
  scalar type, with the state a `TensorPack α shapes`, and `loadStateDict_stateDict` is their round
  trip.

`TorchLean.IR.load` (`TorchLean/NN/IR/Loaded.lean`) reads a capture document into a program and its
payload, or an error message. It refuses a document without an `"artifact"`, decodes the artifact
(`TorchLean.IR.Artifact.ofJson`) and loads it under the reference runtime with no registered custom
operations or calls (`TorchLean.IR.Artifact.load`). `TorchLean.IR.load_ok` proves that the program
it returns passes `Program.check .reference` and its payload passes `Payload.check`. It refuses a
flow artifact, which `TorchLean.IR.loadFlow` loads block by block, and `TorchLean.IR.loadFlow_ok`
proves the same of every block. A graph's artifact is a flow when a `torch.cond` on a predicate not
known at capture, a `while_loop`, a `map` whose body does not draw or a size read from data gives a
value that the graph returns, so a graph without these has none.

## References

- PyTorch "Saving and Loading Models" / `state_dict`:
  https://pytorch.org/tutorials/beginner/saving_loading_models.html
- PyTorch `torch.export`: https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html
- PyTorch FX: https://docs.pytorch.org/docs/stable/fx.html
