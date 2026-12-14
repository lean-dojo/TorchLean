# The `torchlean` Python package

This package imports a computation written in another framework into TorchLean's IR. Lean then
checks the graph's structure and types, can run it and compare the result with the framework's
outputs on the same inputs, and can export it as a Lean module for proofs. Install it from the
checkout with `python -m pip install -e python` and build the checker once with
`scripts/lake.sh build verify`. `TORCHLEAN_VERIFY` names another checker executable.

| Module | What it reads |
| --- | --- |
| `torchlean` | a PyTorch module or function, or a JAX function, at an example call: `@torchlean.compile` and `torchlean.verify` |
| `torchlean.export` | a PyTorch model, through `torch.export` |
| `torchlean.jaxpr` | the Jaxpr of a JAX function |
| `torchlean.stablehlo` | a StableHLO module, from any producer |
| `torchlean.onnx` | the static fragment of an ONNX model ([docs/ONNX.md](../docs/ONNX.md)) |
| `torchlean.state` | a PyTorch `state_dict` |

A comparison covers the inputs it ran on. It doesn't prove that the graph matches the Python
program on every input. The [PyTorch guide](../TorchLean/NN/PyTorch/README.md) and the
[JAX page](../home_page/examples/jaxpr/index.md) have worked examples, and
[`docs/IR.md`](../docs/IR.md) describes the IR and its artifacts.

## StableHLO

JAX, TensorFlow and PyTorch (through torch_xla) can all write a computation as a StableHLO module,
so this one importer brings computations from all three into TorchLean's IR.

`torchlean.stablehlo.lower(module)` reads a StableHLO module, as MLIR text or bytecode (plain or a
portable artifact), and returns the capture document of its function `main`.
`capture(module, *arguments, outputs=...)` also keeps the arguments of a run and the outputs that
the producer gave for them, and `torchlean.verify` runs the document in Lean and compares:

```python
import numpy as np
import torchlean
from torchlean import stablehlo

module = """
func.func @main(%x: tensor<4xf32>) -> tensor<f32> {
  %squares = stablehlo.multiply %x, %x : tensor<4xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %sum = stablehlo.reduce(%squares init: %zero) applies stablehlo.add across dimensions = [0]
      : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
  return %sum : tensor<f32>
}
"""
x = np.arange(1, 5, dtype=np.float32)
document = stablehlo.capture(module, x, outputs=[np.float32(30)])
print(torchlean.verify(document, checks=("types", "compare"))["ok"])  # True
```

The importer runs each operation as the `jax.lax` calls whose semantics are the spec's, regions as
Python functions and `func.call` by its body, refusing a recursive call, and imports the trace with
`torchlean.jaxpr`. So the two importers share one table from operations to IR operators, and each
result's element type and shape is checked against the module's own types. The importer parses with
JAX's MLIR bindings and reads a few names of JAX's private modules, so it needs JAX, checked with
0.12.1, whichever framework wrote the module; a JAX without one of those names is refused with its
version. An operation is mapped or refused with its name and the reason, never dropped:

```text
StableHLO import: stablehlo.custom_call @lapack_spotrf_ffi: it calls code outside the module
```

Annotations that do not change values are ignored: the attributes that the importer does not read,
the custom calls that only annotate their one operand and return it (where they have no side effect
and call no function), and, in the dialects that JAX loads, the operations of one operand and a
result of its type that have the names of the primitives that the Jaxpr import reads as the
identity, which JAX lowers to them. An operation of a dialect that JAX does not load is refused.

Where the spec and `jax.lax` differ, the import follows the spec:

- `gather`, `dynamic_slice` and `dynamic_update_slice` clamp their starts, where `jax.lax` counts a
  negative start from the end. They and `scatter` take uint64 starts, which the Jaxpr import
  refuses.
- `scatter` skips each update entry outside the operand, where XLA skips the whole window of a start
  partly outside.
- `case` runs its last branch at an index out of range.
- `compare` follows its `compare_type` and orders complex numbers by their (real, imaginary) pairs,
  which `jax.lax` does not order.
- A `reduce`, `reduce_window`, `scatter` or `select_and_scatter` whose body computes in a wider type
  than its inputs, as the spec allows, converts them and its init values to that type.
- `power` of integers is the spec's wrapping product.

The spec leaves the order of a reduction to the backend: a tree over the entries, with the init
value where and as many times as the backend chooses. The IR runs each reduction in its row-major
left fold, with the init value once, and a theorem about the imported program is about that fold.
TorchLean's error bound of an ordered sum (`IEEE754.abs_fold_add_sub_le`) holds in every order that
covers the entries with the init value and each entry once (`Tensor.ReduceOrder.Covers`); the order
of a tree is `ReduceOrder.ofTree`. The bound is of sums only, in an IEEE format whose addition is
correctly rounded (`Configured.Spec.add`), and it assumes that the sum computed in that order is
finite, which a finite exact sum does not give for every order; its constant grows with the tree's
depth. Products, maxima and minima have no such bound. So the bound of a sum can be stated at the
tree that a backend used, where that tree holds the init value once, and `TorchLean.Reveal` records
the tree of a backend's reduction.

### Producers

| Producer | Module |
| --- | --- |
| JAX 0.12.1 | `jax.jit(f).lower(*args).as_text()`, or as bytecode `jax.export.export(jax.jit(f))(*args).mlir_module_serialized` |
| TensorFlow 2.22.0 (`tensorflow-cpu`) | `tf.function(f, jit_compile=True).experimental_get_compiler_ir(*args)(stage="stablehlo")`, or `stage="stablehlo_serialized"` for bytecode |
| PyTorch 2.8.0 with torch_xla 2.8.0 | `torch_xla.stablehlo.exported_program_to_stablehlo(torch.export.export(model, args)).get_stablehlo_text("forward")`, with `PJRT_DEVICE=CPU` |

`scripts/checks/stablehlo/` holds small modules recorded from each, with their arguments and the
producer's outputs, which `scripts/checks/test_python_boundary.py` imports, runs in Lean and
compares bit for bit. The check needs JAX 0.12.1 or later and the built `verify`. Without them it
is skipped, or fails under `TORCHLEAN_REQUIRE_INTEROP=1`.

### Operations

Every operation of the StableHLO spec, and the IR operators it is imported as or why it is
refused.

| Operations | IR operators |
| --- | --- |
| `abs` `add` `atan2` `cbrt` `ceil` `clamp` `exp2` `floor` `fma` `log` `log2` `maximum` `minimum` `rsqrt` `select` `sqrt` `tan` `tanh` | the `Op` of the same name; Boolean `add` and `maximum` are `Op.bitwiseOr`, `multiply` and `minimum` `Op.bitwiseAnd`, also as the body of a `reduce`, `reduce_window` or `scatter`, and Boolean `clamp` is the spec's `minimum(maximum(operand, min), max)` of them |
| `subtract` `multiply` `divide` `negate` `exponential` `exponential_minus_one` `log_plus_one` `logistic` `cosine` `sine` `remainder` `round_nearest_even` `is_finite` | `Op.sub` `mul` `div` `neg` `exp` `expm1` `log1p` `sigmoid` `cos` `sin` `fmod` `round` `isFinite` |
| `power` | `Op.pow` of floats; of integers the product of `abs(y)` factors `x`, wrapping, by repeated squaring (`Op.mul`, `bitwiseAnd`, `shiftRight`, `select`), and 0 at a negative `y` unless `abs(x)` is 1 |
| `and` `or` `xor` `not` `popcnt` `count_leading_zeros` `shift_left` `shift_right_arithmetic` `shift_right_logical` | `Op.bitwiseAnd` `bitwiseOr` `bitwiseXor` `bitwiseNot` `populationCount` `countLeadingZeros` `bitwiseLeftShift` `shiftRight` `shiftRight` |
| `round_nearest_afz` | `Op.trunc`, `sub`, `abs`, `ge`, `copysign`, `add` and `select` |
| `sign` | `Op.copysign` and `select` |
| `compare` | `Op.eq` `ne` `lt` `le` `gt` `ge`; `TOTALORDER` compares the words (`Op.bitcast`, `shiftRight`, `bitwiseXor`); `WEAKORDER`, where every NaN is equal to every other and above +∞, tests for NaN with `Op.ne` and combines by `bitwiseAnd` and `bitwiseOr`; an order of complex numbers compares their real parts, then their imaginary parts where the real parts are equal, as the spec orders the pairs |
| `complex` `real` `imag` | the paired form of complex values: `Op.cat`, `slice`, `reshape`; the `real` part of a float is the float and its `imag` part 0 |
| `constant` `iota` `get_dimension_size` | constant steps |
| `convert` | a cast step; from complex values to another type, a cast step of the real part, as the spec ignores the imaginary part |
| `bitcast_convert` | `Op.bitcast` between types of one word width; across widths, of integer and float types of 8 to 64 bits, the words split or joined little-endian, the first part the lowest, as the spec's example lays them out (`Op.bitcast`, `shiftRight`, `bitwiseAnd`, `bitwiseLeftShift`, `bitwiseOr` and casts); across widths of Booleans, complex numbers or 4-bit types refused |
| `reshape` `dynamic_reshape` `transpose` `reverse` `slice` `concatenate` `pad` | `Op.reshape` `reshape` `permute` `flip` `slice` `cat` `pad` |
| `broadcast_in_dim` `dynamic_broadcast_in_dim` | `Op.broadcast`, after `Op.permute` of the operand where its broadcast dimensions are not in increasing order |
| `dynamic_slice` `dynamic_update_slice` | `Op.gather` and `Op.scatter` at the clamped starts (`Op.clamp`, `decodeIndex`) |
| `real_dynamic_slice` `dynamic_iota` `set_dimension_size` | `Op.slice`, a constant step and the operand, at bounds, a shape or a size known at import |
| `dynamic_gather` `dynamic_pad` `dynamic_conv` | as `gather`, `pad` and `convolution` where the operands that give their window or padding are constants; refused where they are computed at run time |
| `reduce_precision` | casts to the narrower format and back, `Op.select` at its overflows and underflows |
| `dot_general` `convolution` | `Op.contract` and `Op.conv`, with their dimension numbers, precision and result type; the input dilation and a negative padding of a `convolution` are `Op.pad` and `slice` of its input, which the spec pads with zeros between and around its entries, its window reversal is `Op.flip` of its kernel, the product of each window reversed with the kernel being that of the window with the kernel reversed, and its batch groups are a convolution of each group, joined by `Op.cat` |
| `reduce` | `Op.reduce` for one `add`, `multiply`, `maximum`, `minimum`, `or` or `and` of the two arguments from that operator's own init value, but for complex products, maxima and minima; any other body or init value folded from the init values; over a dimension of no entries, the init values broadcast, whatever the body, whose operations are imported or refused all the same |
| `reduce_window` `select_and_scatter` | the windows as `Op.slice`, combined by the body; `select_and_scatter` scatters by `Op.select` |
| `gather` `scatter` | `Op.gather` and `Op.scatter` of the index tuples (`Op.decodeIndex`) |
| `sort` | `Op.sort` of the keys that the comparator compares, the other operands moved by `Op.gather` |
| `while` | the body once per iteration where the trip count is known at import, up to 65,536 unrolled iterations in all; else the loop of the flow artifact, which runs at most `fuel` iterations each time it is entered |
| `if` `case` | the conditional of the flow artifact, or the branch an index known at import selects |
| `map` | its body at each entry |
| `composite` | its decomposition |
| `optimization_barrier` `tuple` `get_tuple_element` | their operands |
| `batch_norm_inference` `batch_norm_training` `batch_norm_grad` | the spec's decomposition: `Op.reduce`, `sub`, `mul`, `div`, `sqrt` |
| `cholesky` `triangular_solve` | the IR's substitutions: `Op.slice`, `div`, `sqrt`, `matmul`, `cat`; `cholesky` reads the lower triangle for a lower factor and the upper one for an upper factor, as XLA does |
| `fft` | `Op.rfft` and the symmetries of the spectrum |
| `rng_bit_generator` | the words of the algorithm it names, as XLA expands it (`Op.mulhi`, `bitwiseXor`, `shiftRight`), from a state of two words, or of three for `PHILOX` and `DEFAULT`; an output of another type than an unsigned one is the words of the unsigned type of its width, `Op.bitcast` to its type, as XLA fills it; random bits of 4-bit elements refused |
| `rng` | `UNIFORM` as `Op.rand` and `NORMAL` as `Op.randn`, scaled and shifted, TorchLean's generator, since the spec leaves the generator to the implementation |
| `custom_call` | an annotation of its one operand, without a side effect or called functions, as the operand; any other call refused: it calls code outside the module |
| `async_start` `async_done` | the body of `async_start`, whose values `async_done` gives |
| `broadcast` `dot` `einsum` `unary_einsum` (deprecated) | as `broadcast_in_dim`, `dot_general` and `reduce` |
| `torch_index_select` (deprecated) | `Op.gather` along `dim` for each index of the `batch_dims` leading dimensions, as PyTorch's `index_select`; execution fails at an index outside the operand, which the spec does not define |
| `after_all` `create_token` | refused: a token holds no value |
| `uniform_quantize` `uniform_dequantize` | refused: JAX's MLIR bindings parse no quantized type, and no TorchLean element type is quantized |
| `infeed` `outfeed` `recv` `send` | refused: the runtime that runs the module sets or takes their values |
| the other operations of the spec | refused: no TorchLean operator computes them |

Of the CHLO operations, `acos` `acosh` `asin` `asinh` `atan` `atanh` `cosh` `sinh`
`tan` `erf` and `next_after` are the `Op` of the same name (`Op.nextafter`), `bessel_i1e`
`digamma` `erfc` `erf_inv` `lgamma` `polygamma` (at a constant order) and `zeta` are
`Op.special`, `square` is `Op.mul`, `conj` negates the imaginary part, `mulhi` is `Op.mulhi` and
`top_k` is `Op.topk`. The others are refused by name, as are the operations of other
dialects but for the annotations above.

A mapped operation is refused where its operands or attributes go beyond the IR: a dynamic
dimension, an element type that has no TorchLean element type, a `result_accuracy` other than the
default, a `dot_general` algorithm, a `scatter` of several inputs or of a body other than a return
of the update, one `add`, `multiply`, `maximum` or `minimum`, an `or` or `and` of Booleans or the
update subtracted from the operand, a `reduce`, `reduce_window` or `select_and_scatter` whose body
reads a value defined outside it other than a constant, and a `sort` comparator other than a chain
of comparisons of one function of each side. A `sort` is refused where its comparator computes a
value that its comparisons do not read, where a comparison is `GE` or `LE`, which holds of equal
keys both ways, so that the spec does not determine the order of their entries, and where it
compares floats with `FLOAT`, which orders no NaN, or complex numbers, which the spec compares with
`FLOAT` only; a `compare` of complex numbers is refused where its `compare_type` is not `FLOAT`. The
`cbrt` of complex numbers is refused, as no TorchLean operator computes it, and so is their
`remainder`, which the spec does not define. The reasons that `torchlean.jaxpr` gives for an operand
it refuses are given under the operation's name. A function without arguments or without results is
refused, as in the Jaxpr import.

### Where a JAX module and its Jaxpr differ

The module that `jax.jit(f).lower` writes on CPU is imported differently from the Jaxpr of `f` in
these cases:

- JAX's CPU lowering calls LAPACK for `eigh`, `qr`, `lu`, `cholesky`, the triangular and
  tridiagonal solves and the Householder product, XLA's `ApproxTopK` for `approx_max_k`, and
  functions of its own for `lgamma` and `digamma`, also inside `igamma`, `igammac`, `betainc` and
  `random_gamma_grad`: custom calls, refused.
- The key of `jax.random` reaches `rng_bit_generator` through a `bitcast_convert` from two 32-bit
  words to one 64-bit word, and back, which the import joins and splits little-endian, as the
  spec's example lays the words out; the Jaxpr import reads the 32-bit words in the same pairs.
- JAX writes `erfc`, `erf_inv`, `bessel_i0e` and `bessel_i1e` as arithmetic, which the import
  runs; the Jaxpr import makes each one `Op.special`, which has no rule at execution.
- A `scan` is a `while` loop in the module. Where the import does not unroll it, it runs at most
  `fuel` iterations, an argument of `lower` and `capture`; the Jaxpr import's `Flow.scan` runs
  its length.
- JAX writes the cumulative reductions as a `reduce_window`, whose windows the import folds first
  to last, as XLA's CPU code does. The Jaxpr import folds each suffix of a reversed `cumsum` or
  `cumprod` from the last entry, so their sums and products differ in the last bits.
- `rng` draws under keys that its position in the document gives, so its draws differ from those
  of the Jaxpr import of the same function.
- JAX writes complex functions, such as the modulus, as real formulas, a complex convolution as
  three real ones, and a complex product, maximum or minimum (`prod`, `max`, `min` and their
  cumulative forms) as a fold from the init value, `1 + 0i`, `-∞ + 0i` or `∞ + 0i`, in an order of
  its own. The Jaxpr import rounds each part of a complex function once, computes a complex
  convolution as four real ones and folds a product, maximum or minimum from the first entry. The
  results differ in the last bits, and at an infinite part: `(1 + 0i)(∞ + yi)` has the imaginary
  part `0 · ∞`, a NaN, and the maximum of `-∞ + 0i` and `-∞ - i` is `-∞ + 0i`.
- `cummax` and `cummin` of a float8 format can give a NaN entry another sign and payload than the
  Jaxpr import gives, and a `sort` of `float8_e5m2` entries another payload; the other entries
  are the same.
- JAX's lowering of `select_and_scatter_add` pads the operand with `-∞` for a maximum and `+∞` for
  a minimum, or in a format without infinities its least or greatest finite value. Where the
  entries of a window inside the operand are that value, the padding entry is selected and its
  update dropped; the Jaxpr import selects an entry of the operand.
- JAX writes `logistic` as `1 / (1 + exp(-x))`. In a float8 format the import rounds each step in
  the format, where the Jaxpr import rounds the binary32 function once.
- A `scatter` start partly outside the operand writes the entries inside, as the spec says, where
  the Jaxpr import skips the whole window, as XLA does.
- A convolution with an input dilation, a negative padding or batch groups, as in
  `lax.conv_transpose` and the gradients of strided and grouped convolutions, is imported; the
  Jaxpr import refuses it.
