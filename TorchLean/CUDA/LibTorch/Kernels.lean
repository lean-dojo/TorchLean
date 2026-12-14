/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

LibTorch FFI: ATen operations over dtype-carrying `LibTorch.Buffer` values.

Notes:
- `LibTorch.Buffer` is an opaque, contiguous buffer in CUDA device memory.
- Row and column counts, axes and other sizes cross the FFI as `UInt32`, and shapes, per-axis
  parameters and row indices as `Array Nat`.
- Build with `scripts/lake.sh -Kcuda=true build` and a LibTorch SDK. The default build links
  placeholders for these symbols that fail when called.
- TorchLean owns the differentiation tape. The LibTorch bridge disables graph recording and calls
  the ATen forward and backward operators.
-/

module

public import TorchLean.CUDA.LibTorch.Trusted
public import TorchLean.CUDA.LibTorch.Buffer

/-!
# CUDA Buffer Kernels FFI

Foreign-function declarations for ATen operations on TorchLean's dtype-carrying
`LibTorch.Buffer`: cross-entropy and distillation losses, grouped convolution, row reductions,
masks and the row softmax, hard-masked or not, indexing, matmul/BMM, normalization, Fourier
transforms, scans, and broadcast/view helpers. Lean composes attention from these primitives in
`TorchLean.NN.LibTorch.Attention`. The declarations here are the Lean side of the LibTorch CUDA
trust boundary documented in `docs/TRUST_BOUNDARIES.md`.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

namespace Buffer

/-- Weighted logits cross-entropy along `dim`, divided by the sample count when `mean` is true.
A weighted term whose unweighted log-probability overflows is computed from the original logits.
The foreign routine does not record autograd. -/
@[never_extract, extern "torchlean_cuda_buffer_cross_entropy"]
opaque crossEntropy (logits target : @& Buffer) (shape : @& Array Nat) (dim : UInt32)
    (mean : Bool := true) : Buffer

/-- Local logits and target-weight pullbacks, in that order, multiplied by a scalar seed. Only
the pullbacks whose bit is set in `need` (bit 0 for the logits, bit 1 for the target,
`LibTorch.Tape.mask`) are computed; another is an empty buffer. -/
@[never_extract, extern "torchlean_cuda_buffer_cross_entropy_bwd"]
opaque crossEntropyBackward (logits target seed : @& Buffer) (shape : @& Array Nat)
    (dim : UInt32) (mean : Bool := true) (need : UInt32 := 3) : Buffer × Buffer

/-- Fixed-teacher cross-entropy along `dim`, or its unseeded student gradient, of the input shape,
when `gradient` is true; both are divided by the number of fibers along `dim` when `mean` is true.
ATen evaluates the shared logit-difference formula without recording an autograd graph. -/
@[never_extract, extern "torchlean_cuda_buffer_distill"]
private opaque distillNative (student teacher : @& Buffer) (shape : @& Array Nat) (dim : UInt32)
    (mean gradient : Bool) : Buffer

/-- The fixed-teacher cross-entropy of the student's logits against the teacher's along `dim`, a
scalar: the sum over the fibers along `dim`, or their mean when `mean` is true. ATen evaluates the
shared logit-difference formula without recording an autograd graph. -/
@[no_expose] def distill (student teacher : @& Buffer) (shape : @& Array Nat) (dim : UInt32)
    (mean : Bool := true) : Buffer :=
  distillNative student teacher shape dim mean false

/-- Grouped convolution over a spatial suffix, with dilation and zero padding before and after
each axis.

Axes before the channel axis are folded into a batch. `kernelShape` is PyTorch's packed
`(outChannels, inChannels / groups, spatial...)` layout. LibTorch supports one to three spatial
dimensions. Input lengths and all geometry are checked again at the foreign boundary. No gradient
is recorded.
-/
@[never_extract, extern "torchlean_cuda_buffer_conv_io"]
opaque conv (input kernel bias : @& Buffer)
    (inputShape kernelShape stride padLow padHigh dilation : @& Array Nat)
    (groups : UInt32) : IO Buffer

/-- The kernel, bias and input gradients of `conv` for the output gradient `gradient`, with the
same dimensions and geometry. The bias gradient sums `gradient` over every axis but the feature
axis. With an empty output every gradient is zero, where `Op.conv`'s rule multiplies the absent
cotangent entries, read as zero, by the weights (a NaN input gradient for an infinite weight). Only
the gradients whose bit is set in `need` (bit 0 for the kernel, 1 for the bias, 2 for the input,
`LibTorch.Tape.mask`) are computed, as ATen's output mask selects them; another is an empty buffer.
The foreign routine does not record autograd. -/
@[never_extract, extern "torchlean_cuda_buffer_conv_bwd"]
opaque convBackward (input kernel gradient : @& Buffer)
    (inputShape kernelShape stride padLow padHigh dilation : @& Array Nat)
    (groups : UInt32) (need : UInt32 := 7) : Buffer × Buffer × Buffer

/-- Maximum of each row of a row-major `(rows, cols)` buffer over its non-NaN entries, so a row of
NaNs gives `-∞`. When `cols = 0`, all `rows` outputs are `+0`. -/
@[never_extract, extern "torchlean_cuda_buffer_reduce_max_by_row"]
opaque reduceMaxByRow (b : @& Buffer) (rows cols : UInt32) : Buffer

/-- Whether the largest magnitude of `b`'s entries, NaN entries ignored, is not finite: an infinite
entry, or every entry NaN; false for an empty buffer. The device computes it and the host reads one
flag, a device synchronization, which a replay checks on the device instead (`LibTorch.Replay`). No
operation of the library reads it. -/
@[never_extract, extern "torchlean_cuda_buffer_largest_nonfinite"]
opaque isMaxAbsNonfinite (b : @& Buffer) : Bool

/-- One at the first maximal coordinate in each nonempty row and zero elsewhere.
Empty rows return an empty buffer. The mask retains the input dtype. -/
@[never_extract, extern "torchlean_cuda_buffer_argmax_mask_by_row"]
opaque argmaxMaskByRow (b : @& Buffer) (rows cols : UInt32) : Buffer

/--
One for the `k` entries of each row of a flat `(rows, cols)` buffer that fewer than `k` entries of
the row beat, and zero for the others (`TorchLean.MoE.isKept`). Entry `j` beats entry `i` when it
ranks above (`TorchLean.MoE.above`: it is larger, or `i` is NaN and `j` is not), or when neither
ranks above the other and `j < i`. The kernel takes the first `k` positions of the stable ascending
sort of the negated row, which is that order (NaN last), so it is exact; its cost is one sort per
row, not a comparison of every pair of entries. The call is replayable.
-/
@[never_extract, extern "torchlean_cuda_buffer_top_k_mask_by_row"]
opaque topkMaskByRow (b : @& Buffer) (rows cols k : UInt32) : Buffer

/-- The maximum (`largest`) or minimum along the middle axis of the `(outer, extent, inner)` view
of `b`, a flat `outer * inner` buffer: `Tensor.reduce .max` / `.min` of that axis in every order,
with IEEE 754-2019 `maximum` / `minimum` (a NaN propagates, `0` is above `-0`), up to the encoding
of a NaN: a fiber with a NaN gives the NaN word of the fiber whose bits are the largest, as it is,
where the specification takes the fiber's first NaN, quieted. The axis must be nonempty. -/
@[never_extract, extern "torchlean_cuda_buffer_extremum_axis"]
opaque extremumAxis (b : @& Buffer) (outer extent inner : UInt32) (largest : Bool) : Buffer

/-- The pullback of `extremumAxis` at the cotangent `g` (`outer * inner` entries),
`Tensor.reduceBackward` at `.max` / `.min`: each output's cotangent divided once by the exact
number of entries of its fiber equal to the extremum (`==`, or both NaN), as `Algebraic.divNat`
divides, goes to each of them, zero to the others. The runtime divides counts below `2 ^ 29` in
binary32, binary16 and bfloat16 and below `2 ^ 53` in binary64, and refuses a larger count. -/
@[never_extract, extern "torchlean_cuda_buffer_extremum_axis_bwd"]
opaque extremumAxisBackward (b g : @& Buffer) (outer extent inner : UInt32) (largest : Bool) :
    Buffer

/-- The masked row kernel of `softmax`: the stable softmax of each row of a flat `(rows, cols)`
buffer over the entries whose mask value is nonzero (a NaN included), which alone set the row
maximum and the denominator. Blocked entries are exactly zero in the output, and a row with no
allowed entries is all zeros. The mask holds `period * cols` entries for a `period` that divides
`rows`, and row `r` reads mask row `r % period`: a mask of every row (`period = rows`), or one
mask that every `(period, cols)` matrix of a batch shares, read in place for each of them. -/
@[never_extract, extern "torchlean_cuda_buffer_hard_masked_softmax_by_row"]
private opaque maskedSoftmaxByRow (scores mask : @& Buffer) (rows cols : UInt32) : Buffer

/-- Concatenate two 1D buffers `a` (length `n`) and `b` (length `m`). -/
@[never_extract, extern "torchlean_cuda_buffer_concat1d"]
opaque concat (a b : @& Buffer) (n m : UInt32) : Buffer

/--
Slice a 1D buffer `b` (length `n`) starting at `start` for `len` elements.

Requires `start + len ≤ n`.
-/
@[never_extract, extern "torchlean_cuda_buffer_slice1d"]
opaque slice (b : @& Buffer) (n start len : UInt32) : Buffer

/--
Layer normalization over the columns of a row-major `(rows, cols)` buffer, in double precision
with `TorchLean.Normalization.normalizedRows`'s formula: each centered row is divided by its scale
(the maximum of its largest magnitude and `sqrt |epsilon|`) before it is squared, then by its
standard deviation. In a row whose scale is not finite, as where its sum overflows binary64, a
normalized entry or inverse standard deviation that is not finite is that of the rescaled steps of
`normalizedRows`, where that is finite (`Tensor.orFiniteWhere`): on the row divided by
`p = 2 ^ (Nat.log2 cols + 2)`, with `r = sqrt |epsilon| / p` in place of `sqrt |epsilon|` and
`(r / scale) ^ 2` with the sign of `epsilon` in place of `epsilon / scale / scale`, so that the row
`[2^1023, 2^1023]` at `epsilon = 2^-1074` normalizes to `[0, 0]`, where `epsilon / p ^ 2` rounds to
zero and leaves `0 / 0`. The inverse standard deviation of the rescaled steps is
`1 / std / scale / p`, or `1 / std / p / scale` where that is not finite in the dtype. These steps
run in binary64, where `r` is at least `2^-570` at a nonzero `epsilon` for every `cols` below
`2^32`, so the scale of the rescaled row is positive. One device flag tells whether a row's scale
is not finite. Each pass is one generated kernel, a block of threads a row, whose row sums have a
fixed order of their own (not ATen's). The output is `normalized * gamma + beta` in the buffers'
dtype.

Both dimensions must be positive, and `gamma` and `beta` each have length `cols`. The result is
`(output, normalized, invStd)`, where `normalized` has shape `(rows, cols)` and
`invStd = 1 / std / scale` has length `rows`. These two saved values are all that TorchLean's
layer-normalization VJP needs, and the native kernel creates no autograd graph.
-/
@[never_extract, extern "torchlean_cuda_buffer_layer_norm_fwd"]
opaque layerNorm
    (x gamma beta : @& Buffer) (rows cols : UInt32) (epsilon : Float) :
    Buffer × Buffer × Buffer

/--
TorchLean's layer-normalization VJP evaluated by LibTorch tensor operations.

Given the upstream derivative, the cached normalized values and inverse standard deviations, and
`gamma`, it returns `(dX, dGamma, dBeta)` with `TorchLean.LayerNorm.backward`'s formula: each row
mean divides its sum once by `cols`. Both dimensions must be positive. The tape records the parents
that receive these gradients, and this primitive only evaluates the formula, for the gradients
whose bit is set in `need` (bit 0 for `dX`, 1 for `dGamma`, 2 for `dBeta`,
`LibTorch.Tape.mask`); another is an empty buffer.
-/
@[never_extract, extern "torchlean_cuda_buffer_layer_norm_bwd"]
opaque layerNormBackward
    (dOut normalized invStd gamma : @& Buffer) (rows cols : UInt32) (need : UInt32 := 7) :
    Buffer × Buffer × Buffer

/--
One pass of batch normalization with batch statistics on every channel `c` of the
`(outer, channels, inner)` view of `x`, whose row is its `outer * inner` entries at `c`, in `x`'s
dtype, as `Normalization.normalizedRows` without recentering: the mean `m` of the row (its sum
divided once by the count, `divCount`), the scale `maximum(largest |x - m|, root[c])` with NaNs
skipped among the magnitudes, `scaled = (x - m) / scale`, the mean `q` of `scaled * scaled`,
`std = sqrt(q + epsilon / scale / scale)` for `epsilon` rounded to the dtype and the normalized row
`scaled / std`. Each operation rounds to the dtype as ATen's does (binary16 and bfloat16 through
binary32), but the two row sums of a binary32 row accumulate in binary64, each addition rounded to
binary64, and are rounded to binary32 once; the row sums run in one generated kernel, a block of
threads a channel, in a fixed order of its own. Returns the row flags (NaN where a centered entry
is not finite, zero elsewhere), the normalized input in `x`'s layout, `1 / std` and the scale, the
vectors of length `channels`. Every extent must be positive.
-/
@[never_extract, extern "torchlean_cuda_buffer_batch_norm_rows"]
opaque batchNormRows (x root : @& Buffer) (outer channels inner : UInt32) (epsilon : Float) :
    Buffer × Buffer × Buffer × Buffer

/--
The pullback of the normalization of `batchNormRows` with a scale and a bias, in one generated
kernel: for the cotangent `dOut` and the normalized input `normalized` in the
`(outer, channels, inner)` layout, and per channel the scale `gamma` and the inverse standard
deviation `invStd`, `BatchNorm.normalizedBackward`'s
`dX = invStd * ((dXhat - m1) - normalized * m2)` with `dXhat = dOut * gamma` and the row means `m1`
of `dXhat` and `m2` of `dXhat * normalized` (sums divided once by the count), the scale gradient
`sum (dOut * normalized)` and the bias gradient `sum dOut` of each row. The four sums run in a
fixed order of their own; in binary32 they accumulate in binary64, each addition rounded to
binary64, and are rounded to binary32 once. Returns `(dX, dGamma, dBeta)`. Every extent must be
positive.
-/
@[never_extract, extern "torchlean_cuda_buffer_batch_norm_rows_bwd"]
opaque batchNormRowsBackward (dOut normalized gamma invStd : @& Buffer)
    (outer channels inner : UInt32) : Buffer × Buffer × Buffer

@[never_extract, extern "torchlean_cuda_buffer_bmm_with_transpose"]
private opaque bmmRun (reproducible : Bool) (generate : @& (Unit → TorchLean.Kernel.Matmul.Launch))
    (variant : @& String) (A B : @& Buffer) (batch m n p transposeA transposeB : UInt32) : Buffer

/-- Batched product `A B` of logical shapes `(batch, m, n)` and `(batch, n, p)` over row-major
buffers. Flag `transposeA = 1` reads `A` stored as `(batch, n, m)` and `transposeB = 1` reads `B`
stored as `(batch, p, n)`, with no transposed copy, and the native boundary rejects other flags.
With `reproducible`, the reproducible product (`TorchLean.LibTorch.setReproducibleMatmul`), its
kernel is generated in Lean for the stored operands (`TorchLean.Kernel.Matmul.Problem.batched`),
`variant` or else the one `TorchLean.Kernel.Matmul.Variant.choose` picks; otherwise ATen's `bmm`
runs. A caller that follows the process's choice reads it with `getReproducibleMatmul`. -/
@[no_expose] def bmm (reproducible : Bool) (A B : Buffer) (batch m n p : UInt32)
    (transposeA transposeB : UInt32 := 0)
    (variant : Option TorchLean.Kernel.Matmul.Variant := none) : Buffer :=
  if reproducible then
    withMatmulSource A (.batched batch.toNat m.toNat n.toNat p.toNat (transposeA = 1)
      (transposeB = 1)) variant id fun generate key =>
        bmmRun true generate key A B batch m n p transposeA transposeB
  else bmmRun false (fun _ => default) "" A B batch m n p transposeA transposeB

@[never_extract, extern "torchlean_cuda_buffer_bmm_shared"]
private opaque bmmSharedRun (reproducible : Bool)
    (generate : @& (Unit → TorchLean.Kernel.Matmul.Launch)) (variant : @& String) (A B : @& Buffer)
    (batch m n p transposeA transposeB sharedA sharedB : UInt32) : Buffer

/-- `bmm` where a shared operand holds one matrix that every product of the batch reads: with
`sharedA`, `A` is one `(m, n)` matrix, `(n, m)` with `transposeA = 1`, and with `sharedB`, `B` is
one `(n, p)` matrix, `(p, n)` with `transposeB = 1`. The bridge makes no copy of a shared operand:
ATen's `bmm` reads it through a view of the batch whose matrices share their entries, and the
reproducible kernel through an address map that does not step from one matrix to the next. So an
entry of the reproducible product reads the terms it reads in `bmm reproducible` on the operand
repeated `batch` times, and the kernels compute an entry from its terms alone
(`TorchLean.Kernel.Matmul`). -/
@[no_expose] def bmmShared (reproducible : Bool) (A B : Buffer) (batch m n p : UInt32)
    (sharedA sharedB : Bool) (transposeA transposeB : UInt32 := 0) : Buffer :=
  let flag (shared : Bool) : UInt32 := if shared then 1 else 0
  if reproducible then
    let s := TorchLean.Kernel.Matmul.Problem.batched batch.toNat m.toNat n.toNat p.toNat
      (transposeA = 1) (transposeB = 1)
    let s := { s with
      left := { s.left with batch := if sharedA then 0 else s.left.batch }
      right := { s.right with batch := if sharedB then 0 else s.right.batch } }
    withMatmulSource A s none id fun generate key =>
      bmmSharedRun true generate key A B batch m n p transposeA transposeB (flag sharedA)
        (flag sharedB)
  else
    bmmSharedRun false (fun _ => default) "" A B batch m n p transposeA transposeB (flag sharedA)
      (flag sharedB)

@[never_extract, extern "torchlean_cuda_buffer_scaled_bmm_groups"]
private opaque scaledBmmGroupsRun (reproducible : Bool)
    (generate : @& (Unit → TorchLean.Kernel.Matmul.Launch))
    (variant : @& String) (A B : @& Buffer) (batch m n p transposeA transposeB : UInt32)
    (scale : Float) (recover : Bool) : Buffer × Buffer

/-- Scaled batched product with a range-loss flag for each product of the batch.

For a nonzero `Float64` scale of magnitude below one, the native path multiplies the left operand
by a power of two near the square root of the scale's magnitude and the right operand by the
remainder. No square root is rounded, and a power-of-two scale adds no rounding while both factors
and the scaled operands are representable in the buffer dtype; a growing scale multiplies the
rounded contraction. The flags are a buffer of `batch` entries in `A`'s dtype: one where the
checks of that product's own operands and result ask for its exact recomputation (product-range
checks, tiny or zero results, nonfinite intermediates), and zero otherwise, so a product's flag
does not depend on the other products of the batch. One kernel computes every flag of the call.
The checks are conservative (an exactly zero contraction can set a flag too) and certify no error
bound. A product with a nonfinite operand entry sets nothing, and every flag is zero when the scale
is nonfinite.

With `recover`, every entry of a flagged product is the exact `scale * (A B)` entry over the
rationals rounded once to the dtype (an exact zero keeps the sign of an ordinary zero, and an entry
whose row or column has a nonfinite operand keeps its ordinary value), as
`Numeric.QuotientArithmetic.recover` rounds it; the device computes and selects it, so neither
the flags nor the operands are read on the host. Without `recover` the product is the ordinary one,
for a caller that recovers from the flags itself.

The contraction is `bmm reproducible`'s: with `reproducible` it is the generated kernel for the
stored operands. The caller owns both buffers; when the reproducible product does not support
`A`'s dtype they are one failed buffer, which may be released twice. -/
@[no_expose] def scaledBmmGroups (reproducible : Bool) (A B : Buffer)
    (batch m n p transposeA transposeB : UInt32) (scale : Float) (recover : Bool := true) :
    Buffer × Buffer :=
  if reproducible then
    withMatmulSource A (.batched batch.toNat m.toNat n.toNat p.toNat (transposeA = 1)
      (transposeB = 1)) none (fun refused => (refused, refused)) fun generate key =>
        scaledBmmGroupsRun true generate key A B batch m n p transposeA transposeB scale recover
  else
    scaledBmmGroupsRun false (fun _ => default) "" A B batch m n p transposeA transposeB scale
      recover

@[never_extract, extern "torchlean_cuda_buffer_scaled_bmm_pair"]
private opaque scaledBmmPairRun (reproducible : Bool)
    (generateB : @& (Unit → TorchLean.Kernel.Matmul.Launch)) (variantB : @& String)
    (generateC : @& (Unit → TorchLean.Kernel.Matmul.Launch)) (variantC : @& String)
    (S B C : @& Buffer) (batch m n p q : UInt32) (scale : Float) : Buffer × Buffer

/-- The scaled products `scale * S B` and `scale * Sᵀ C` of the stored `S` (`(batch, m, n)`), `B`
(`(batch, n, p)`) and `C` (`(batch, m, q)`), with recovery: entry for entry the results of
`scaledBmmGroups S B batch m n p 0 0 scale` and `scaledBmmGroups S C batch n m q 1 0 scale`, with
the product of `S` and the power of two of a split scale made once and the range checks of `S`
made in one pass for both. -/
@[no_expose] def scaledBmmPair (reproducible : Bool) (S B C : Buffer) (batch m n p q : UInt32)
    (scale : Float) : Buffer × Buffer :=
  if reproducible then
    withMatmulSource S (.batched batch.toNat m.toNat n.toNat p.toNat false false) none
      (fun refused => (refused, refused)) fun generateB keyB =>
        withMatmulSource S (.batched batch.toNat n.toNat m.toNat q.toNat true false) none
          (fun refused => (refused, refused)) fun generateC keyC =>
            scaledBmmPairRun true generateB keyB generateC keyC S B C batch m n p q scale
  else
    scaledBmmPairRun false (fun _ => default) "" (fun _ => default) "" S B C batch m n p q scale

/-- The rows of attention's weights that its values pullback keeps, and the gradient masked to
them (`TorchLean.LibTorch.Buffer.attentionValuesBackward`): for each of the `count` rows of the
`[count, keys]` weights, its sum, the fold in order from `+0` in the dtype that `reduceSumAxis`
folds with deterministic algorithms, and the row of the `[count, width]` gradient where that sum is
nonzero (a NaN included) and `+0` elsewhere, as `Buffer.mask` selects. Returns
`(masked gradient, sums)`. For weights of one sign, such as softmax probabilities, a sum is zero
exactly when every weight of its row is a zero, in every order of addition. One kernel, on the
device. -/
@[never_extract, extern "torchlean_cuda_buffer_attention_active"]
opaque attentionActive (weights gradient : @& Buffer) (count keys width : UInt32) :
    Buffer × Buffer

/-- The cotangents `(ds, dv, dm)` of attention's normalized product from the products of its
pullback (`TorchLean.LibTorch.Buffer.attentionValuesBackward`), with the matrices that ask for it
recomputed exactly. The inputs are the `[batch, rows, keys]` weights, the `[batch, rows, width]`
gradient masked to the active rows and their sums `active` (`attentionActive`), the `[batch, keys,
width]` value, the multiplier (an empty buffer beside scores that have entries is the multiplier
one), `dp`, the product of the masked gradient and the transposed value, with its range flags
`range` (`batch` entries, `scaledBmmGroups` without recovery), and `dv`, the value cotangent.

The steps before the recovery run in one kernel on the dtype's words, each one ATen's arithmetic of
the dtype or a selection: `dp` kept on the rows whose sum is nonzero and `+0` elsewhere (`dp'`),
kept where a weight is nonzero and `+0` elsewhere, times the multiplier (the weighted cotangent
`w`), the centered softmax pullback of `Buffer.softmaxByRowBackward` of each row, `p ⊙ ((w - a) -
⟨w - a, p⟩)` with the anchor `a = +0 + w_q` at the first index `q` of the row's largest weight under
ATen's `argmax` (the first NaN, else the first largest), its dot `⟨w - a, p⟩` folded in order from
`+0` with deterministic algorithms and ATen's sum of the row otherwise, as `reduceSumAxis` sums;
with `requested`, the multiplier cotangent `dp' ⊙ weights`, and an empty third result otherwise.

A matrix asks for recovery when its range flag is set, a pointwise factor `weights * multiplier`
of it rounds to a nonfinite value, or below the least normal value with both factors nonzero, or
one of its `ds`, `dm` or `dv` entries is not finite, and every entry of its `weights`, `gradient`,
`value` and `multiplier` is finite. Such a matrix gets, each entry exact over the rationals and
rounded once to the dtype: the centered softmax pullback `p ⊙ ((c - c_q) - ⟨p, c - c_q⟩)` of
`c = (gradient valueᵀ) ⊙ multiplier` for each row, `q` the first index of the row's largest weight
(`Attention.replayVecBackwardCoefficientsRow?`); `weights ⊙ (gradient valueᵀ)`; and
`(weights ⊙ multiplier)ᵀ gradient`. An exact zero keeps the sign of an ordinary zero. The other
matrices keep their cotangents. The decisions and recomputations run on the device. With the
multiplier one no multiplier is read, and a pointwise factor is the weight itself, since a product
with one is exact, and the checked product of an operand whose product is the operand has the
operand's own flags (`Numeric.NativeFormat.mulWithFlags_of_mul_eq`), so it is tested without a
product and the decisions and results are those of a buffer of ones. -/
@[never_extract, extern "torchlean_cuda_buffer_attention_values_finish"]
opaque attentionValuesFinish (weights gradient value multiplier dp dv range active : @& Buffer)
    (batch rows keys width : UInt32) (requested : Bool) : Buffer × Buffer × Buffer

/-- Batch normalization's rescaled rows, `(xHat, invStd)`, for the `rows` channel rows of the
`(outer, rows, inner)` view of `x`, row `r` being its `cols = outer * inner` entries at `r` in the
order of `(outer, inner)`. A row whose flag in `flag` is NaN (its ordinary centered input has an
entry that is not finite, as `batchNormRows` returns the flags) takes, for each entry of the
ordinary normalized input `xHat` and for its inverse standard deviation `invStd` that is not finite,
the value of the steps of `Normalization.normalizedRows` on `x / p`, `p = 2 ^ (Nat.log2 cols + 2)`,
where that is finite: the scale the IEEE maximum of the largest centered magnitude (a NaN skipped)
and `r = root / p`, the stabilizer `(r / scale) ^ 2`, negated when `negative`, and the inverse
standard deviation `1 / std / scale / p`, or `1 / std / p / scale` where that is not finite. Each
quotient by a count is the exact quotient rounded once to the dtype, every other step one operation
of the dtype, and every row sum a left fold (the specification's `.leftFold` order). Every other
entry and row is copied. `root` holds each row's `sqrt |epsilon|` in the dtype. One kernel decides
and computes this on the device, so nothing is read on the host. Shapes: `x` and `xHat`
`outer * rows * inner` entries, `flag`, `invStd` and `root` `[rows]`; binary32, binary64, binary16
or bfloat16. -/
@[never_extract, extern "torchlean_cuda_buffer_batch_norm_rescaled"]
opaque batchNormRescaled (x flag xHat invStd root : @& Buffer) (outer rows inner : UInt32)
    (negative : Bool) : Buffer × Buffer

/-- Batch normalization's halved quotient with running statistics: each entry of `xHat` that is not
finite becomes `(x / 2 - mean / 2) / (denominator / 2)` (`BatchNorm.runningNormalized`), each
halving the exact quotient rounded once, where that is finite; every other entry is copied. One
kernel on the device; the operands have one size and dtype (binary32, binary64, binary16 or
bfloat16). -/
@[never_extract, extern "torchlean_cuda_buffer_batch_norm_halved"]
opaque batchNormHalved (xHat x mean denominator : @& Buffer) : Buffer

/-- The rescaled retry of the statistics of the `rows` rows of the row-major `[rows, cols]` buffer
`x`, from their plain means `mean` and two-pass population variances `variance` (`[rows]` each),
returned as `(mean, variance)`. A plain value that is not finite, in a row whose largest magnitude
`c = max |x|` is finite (a NaN entry propagates, as `Op.reduce .max` of `Op.abs` does), becomes its
value from the row scaled by `c`: with `y = x / c`, the mean `mean y * c` or the variance
`mean ((y - mean y) ^ 2) * c * c`. Each mean is a left fold from `+0` divided once by `cols`, the
exact quotient rounded once to the dtype, and every other step is one operation of the dtype as
ATen computes it: the operations of `BatchNorm.runningStatistics`'s retry in their order, with the
row sums that deterministic reductions fold. Every other value is copied. One kernel decides and
computes this on the device, so nothing is read on the host and a row whose plain values are finite
costs a copy. Binary32, binary64, binary16 or bfloat16. -/
@[never_extract, extern "torchlean_cuda_buffer_rescaled_moments"]
opaque rescaledMoments (x mean variance : @& Buffer) (rows cols : UInt64) : Buffer × Buffer

/--
The orthogonal factor of a Householder QR factorization of the row-major `n × n` matrix `A`, with
each column multiplied by the sign of the triangular factor's diagonal entry, `-1` for a negative
entry and `1` otherwise. The factorization is ATen's `geqrf` in binary32 or binary64, and the factor
the product of its reflectors (`linalg_householder_product`), the two steps of ATen's `linalg_qr`;
that it agrees with `Tensor.householderQ`, the factor these signs single out, is not proved.
Threads may call it at once, also for the first factorization of the process: the first call loads
PyTorch's CUDA linear-algebra library while every other caller waits.
-/
@[never_extract, extern "torchlean_cuda_buffer_householder_q"]
opaque householderQ (A : @& Buffer) (n : UInt32) : Buffer

/--
The row-major `m × n` matrix `x` with its rows and columns reindexed,
`y[i, j] = x[rows[i], cols[j]]`, for device buffers `rows` of `m` integer entries below `m` and
`cols` of `n` integer entries below `n`, such as the orders `eigenOrder` returns; ATen stops the
process at an index out of range. Entries are copied, not computed, so every value keeps its bits,
and no index is read on the host.
-/
@[never_extract, extern "torchlean_cuda_buffer_reindex"]
opaque reindex (x : @& Buffer) (m n : UInt32) (rows cols : @& Buffer) : Buffer

/--
The order of `TorchLean.optim.SOAP.refreshBasis` on the device: for the `k × k` binary32 or
binary64 matrices `basis` and `product = statistic · basis`, the estimate of column `j` is the left
fold from zero of the terms `basis[i, j] * product[i, j]` (each the product in the buffers' dtype,
converted to the scalar: binary64 when `wide`, else binary32) over `i`, in the scalar, and the
order is `List.mergeSort` of `0, ..., k - 1` with `fun i j => !(estimate j > estimate i)`: the
estimates largest first, ties and NaNs as the merge sort leaves them. One generated kernel sorts
them as `List.mergeSort` does (split at `(k + 1) / 2`, merge taking the left head when the
comparison holds). Returns the order as a binary64 buffer of indices and `product` with its
columns in that order.
-/
@[never_extract, extern "torchlean_cuda_buffer_eigen_order"]
opaque eigenOrder (basis product : @& Buffer) (k : UInt32) (wide : Bool) : Buffer × Buffer

/--
Real-valued 1D FFT over row-major batches, returning a packed half-spectrum.

Input:
- `x`: length `batch*n`, interpreted as shape `(batch, n)`.

Output:
- length `batch*(n/2+1)*2`, interpreted as shape `(batch, n/2+1, 2)`, whose last axis stores
  `[real, imag]` for each nonredundant frequency bin.

The CUDA path calls LibTorch's real FFT without normalization, and `n` must be positive.
Differentiable wrappers should state their backward convention separately, because half-spectrum
packing has normalization and conjugate-symmetry edge cases.
-/
@[never_extract, extern "torchlean_cuda_buffer_rfft1d_packed"]
opaque rfftPacked (x : @& Buffer) (batch n : UInt32) : Buffer

/--
Inverse of `rfftPacked` for packed half-spectra.

Input:
- `spec`: length `batch*(n/2+1)*2`, interpreted as `(batch, n/2+1, 2)`.

Output:
- length `batch*n`, interpreted as `(batch, n)`.

The CUDA implementation calls LibTorch's inverse real FFT with `1/n` normalization, matching
the CPU reference, or with none when `normalized` is false. It reads the imaginary parts of bin
`0` and, for even `n`, of bin `n/2` as zero, so a NaN or an infinity there does not reach the
output, where the CPU reference multiplies it by zero and gives NaN. `n` must be positive.

The unnormalized transform omits the `1/n` factor inside the transform, not after it. Lean uses it
for the real FFT adjoint, avoiding both overflow from scaling the spectrum by `n` beforehand and
underflow from normalizing a tiny result before scaling it back up.
-/
@[never_extract, extern "torchlean_cuda_buffer_irfft1d_packed"]
opaque irfftPacked (spec : @& Buffer) (batch n : UInt32) (normalized : Bool := true) : Buffer

/-- How a coefficient of `selectiveScan` varies along the sequence: `shared`, one per channel used
at every step, or `perStep`, one row per step. It crosses the native boundary as its constructor
index, the `ScanCoefficients` of `csrc/libtorch/torchlean.cpp`. -/
inductive ScanCoefficients where
  /-- One coefficient per channel, used at every step. -/
  | shared
  /-- One row of coefficients per step. -/
  | perStep
  deriving DecidableEq, Repr

/-- The layout of a coefficient that the steps share when `shared` holds, as in
`Tensor.scanCoefficientShape`. -/
def ScanCoefficients.ofShared (shared : Bool) : ScanCoefficients :=
  if shared then .shared else .perStep

/--
Diagonal selective scan for state-space models.

Inputs:
- `A`, `B`: in the layouts `layoutA` and `layoutB`. A `shared` coefficient has length `state`, one
  per channel, used at every step; a `perStep` one has length `seqLen*state`, one row per step,
  row-major by `(time, channel)`,
- `X`: length `seqLen*state`, row-major token/state inputs,
- `h0`: length `state`, the initial state.

Output:
- length `seqLen*state`, row-major hidden states, starting from `h0[j]`, with
  `h[t,j] = A[t,j] * h[t-1,j] + B[t,j] * X[t,j]`, where a shared coefficient reads `A[j]` or
  `B[j]` at every step.

This is the runtime primitive corresponding to the proof layer affine scan contract in
`TorchLean.Tensor.Layers.StateSpace` and `TorchLean.NN.StateSpace.Scan`, and with per-step
coefficients to the full Mamba-style selective scan, where the token controls the affine
transition coefficients. The adapter evaluates the recurrence left to right in the order of
`TorchLean.StateSpace.scanStates`, rounding `B * X`, `A * h[t-1]` and their sum once each.
-/
@[never_extract, extern "torchlean_cuda_buffer_selective_scan_diag_fwd"]
opaque selectiveScan (A B X h0 : @& Buffer) (seqLen state : UInt32)
    (layoutA layoutB : ScanCoefficients) : Buffer

/--
Backward kernel for `selectiveScan`.

Given `out = selectiveScan A B X h0 seqLen state layoutA layoutB` and an upstream gradient `dY`
with the same `seqLen*state` layout as `out`, returns `(dA, dB, dX, dH0)` in the layouts of `A`,
`B`, `X` and `h0`. With `g[t] = dY[t] + A[t+1] * g[t+1]`, the gradients are `dX[t] = g[t] * B[t]`
and `dH0 = A[0] * g[0]`, and step `t` contributes `g[t] * h[t-1]` to `dA` and `g[t] * X[t]` to
`dB`: as row `t` of a per-step coefficient, and, for a shared `dA[j]` or `dB[j]`, added from `+0`
in increasing `t`, the order of `TorchLean.Tensor.scanCoefficientBackward`. The adapter applies
the affine scan to the reversed sequence, then forms the pointwise gradients whose bit is set in
`need` (bit 0 for `dA`, 1 for `dB`, 2 for `dX`, 3 for `dH0`, `LibTorch.Tape.mask`); another is an
empty buffer. An empty sequence or state gives zero gradients.
-/
@[never_extract, extern "torchlean_cuda_buffer_selective_scan_diag_bwd"]
opaque selectiveScanBackward (A B X h0 out dY : @& Buffer) (seqLen state : UInt32)
    (layoutA layoutB : ScanCoefficients) (need : UInt32 := 15) : Buffer × Buffer × Buffer × Buffer

/--
Broadcast a buffer to the shape `outShape`, with the semantics of `Shape.CanBroadcastTo`.

Arguments:
- `x`: input buffer
- `inShape`: input dimension list (outermost-first)
- `outShape`: output dimension list (outermost-first)
- `axisMap`: length `outShape.size`. `axisMap[j] = 0` marks output axis `j` as an inserted axis
  (input coordinate `0`), and otherwise `axisMap[j] = inAxis+1` names the input axis to read.

The native boundary requires every input axis to appear once in `axisMap`, with extent `1` or the
extent of its output axis. Lean generates the map from a `Shape.CanBroadcastTo` proof, so the
kernel never interprets the proof object. Where the output has as many entries as the input and
`axisMap` keeps the input axes in order, the result is the input's `copy`: it shares the input's
storage when the input spans it, and copies an input that is part of a larger allocation.
-/
@[never_extract, extern "torchlean_cuda_buffer_broadcast_to"]
opaque broadcastTo (x : @& Buffer) (inShape outShape axisMap : @& Array Nat) : Buffer

/--
Adjoint of `broadcastTo` for sum-accumulation: reduce a broadcasted gradient back to the input
shape by summing over broadcasted axes.

The arguments `inShape`, `outShape` and `axisMap` follow the conventions of `broadcastTo`.
-/
@[never_extract, extern "torchlean_cuda_buffer_reduce_from_broadcast"]
opaque broadcastToBackward (dOut : @& Buffer) (inShape outShape axisMap : @& Array Nat) : Buffer

/-- The student pullback of `distill student teacher shape dim mean` at the scalar cotangent
`seed`: the gradient of the loss, of the input shape, times `seed` broadcast to that shape. -/
@[no_expose] def distillBackward (student teacher seed : Buffer) (shape : Array Nat)
    (dim : UInt32) (mean : Bool := true) : Buffer :=
  let gradient := distillNative student teacher shape dim mean true
  let scale := broadcastTo seed #[] shape (Array.replicate shape.size 0)
  mul gradient scale

/--
Swap adjacent axes at `depth` for a contiguous buffer of shape `shape`.

The call swaps axes `depth` and `depth + 1`, so `depth = 0` swaps the first two axes. It requires
`depth + 1 < shape.size`.
-/
@[never_extract, extern "torchlean_cuda_buffer_swap_adjacent_at_depth"]
opaque swapAdjacentAtDepth (x : @& Buffer) (shape : @& Array Nat) (depth : UInt32) : Buffer

/--
Reduce-sum along `dim` for an N-D contiguous buffer of shape `shape` (outermost-first).

For nonempty `shape` it requires `dim < shape.size`, and the row-major result has shape `shape`
with entry `dim` removed. Empty `shape` (a scalar) gives a copy of the input, and an empty sum is
`+0`. With deterministic algorithms on (`setDeterministic`), each sum is the fold in order along
`dim` from `+0`, in the buffer's format; otherwise it is ATen's sum. The row sums of a row-major
`(rows, cols)` buffer are `reduceSumAxis b #[rows, cols] 1`.
-/
@[never_extract, extern "torchlean_cuda_buffer_reduce_sum_axis"]
opaque reduceSumAxis (x : @& Buffer) (shape : @& Array Nat) (dim : UInt32) : Buffer

/--
The stable softmax of each row of a flat `(rows, cols)` buffer `x`, or, given `mask` (nonzero
where an entry is allowed, a buffer of the same length or of `period * cols` entries for a `period`
dividing `rows` that every block of `period` rows shares), of the allowed entries of each row.

Without a mask, each row is shifted by its maximum before the exponential. With a mask, one kernel
takes the maximum and the denominator over the allowed entries only: a blocked entry is exactly
zero and a row that allows no entry is all zeros. Backward needs only the output. Another axis of a
tensor moves last first (`Op.softmax` and `Op.maskedSoftmax` on the CUDA tape).
-/
@[no_expose] def softmax (x : Buffer) (rows cols : UInt32) (mask : Option Buffer := none) :
    Buffer :=
  match mask with
  | some allowed => maskedSoftmaxByRow x allowed rows cols
  | none =>
      let matrix := #[rows.toNat, cols.toNat]
      let rowMax := reduceMaxByRow x rows cols
      let shifted := Buffer.sub x (broadcastTo rowMax #[rows.toNat] matrix #[1, 0])
      let ex := Buffer.exp shifted
      let rowSum := reduceSumAxis ex matrix 1
      Buffer.div ex (broadcastTo rowSum #[rows.toNat] matrix #[1, 0])

/--
The entries of the flat buffer `x` of `count` entries at the positions `base[i] + rest[j]`, in
row-major order of `(i, j)`: `base.size * rest.size` entries. The host passes the two vectors,
`base.size + rest.size` numbers, and the device forms the positions, so a gather whose position map
splits into the part of its index entries and the part of its remaining axes
(`Shape.GatherValid.linearize_source_eq`) uploads no position per output entry. A position at or
past `count` reads zero. The runtime rejects a number of `base` or `rest` of `2 ^ 63` or more; a
sum `base[i] + rest[j]` of `2 ^ 63` or more is past `count` too (each number is clamped to
`2 ^ 62 - 1` before the sum, so no sum wraps), and the typed entries keep every position below
`2 ^ 32` (`numelU32`).
-/
@[never_extract, extern "torchlean_cuda_buffer_gather_outer"]
opaque gatherOuter (x : @& Buffer) (count : UInt32) (base rest : @& Array Nat) : Buffer

/--
`x`, a flat buffer of `count` entries, with `values[i * rest.size + j]` added at the position
`base[i] + rest[j]`, the updates in row-major order of `(i, j)`. Repeated positions accumulate and
positions at or past `count` are ignored. With deterministic reductions each position folds its
entry of `x` and then its updates in that order, as `gatherOuter`'s pullback in the rule's order
needs; without them repeated positions add in an implementation-defined order. The runtime
rejects a number of `base` or `rest` of `2 ^ 63` or more; a larger sum is past `count`, as for
`gatherOuter`.
-/
@[never_extract, extern "torchlean_cuda_buffer_scatter_add_outer"]
opaque scatterAddOuter (x values : @& Buffer) (count : UInt32) (base rest : @& Array Nat) :
  Buffer

/--
`x`, a flat buffer of `count` entries, with each `values[i * rest.size + j]` folded into the entry
at the position `base[i] + rest[j]` by IEEE 754-2019's maximum (`maximum` true) or minimum, as
`Context.maximum` and `Context.minimum` take them (a NaN operand gives that NaN quieted, the entry's
first; `+0` above `-0`). Positions at or past `count` are ignored, and the device forms them as
for `gatherOuter`. With deterministic reductions
each position folds its entry of `x` and then its updates in update order; without them the device
folds each update in with a compare-and-swap loop, which gives the same value in every order but
the payload of a NaN result. The runtime rejects a number of `base` or `rest` of `2 ^ 63` or more; a
larger sum is past `count`, as for `gatherOuter`.
-/
@[never_extract, extern "torchlean_cuda_buffer_scatter_extremum_outer"]
opaque scatterExtremumOuter (x values : @& Buffer) (count : UInt32) (base rest : @& Array Nat)
    (maximum : Bool) : Buffer

/--
The pullbacks of `scatterExtremumOuter x values count base rest` to `x` and to `values`, in that
order, at its output `y` and the cotangent `g` (`Tensor.scatterExtremumBackward` with the base
included): the participants of an output entry that tie it (equal, or both NaN), its entry of `x`
and the updates landing there, share its cotangent, divided once by their exact count
(`Algebraic.divNat`, the count never rounded in the dtype); the others, and updates at or past
`count` (a sum `base[i] + rest[j]` of `2 ^ 63` or more among them, as for `gatherOuter`), receive
`+0`. The runtime divides counts below `2 ^ 29` in binary32, binary16 and bfloat16 and below
`2 ^ 53` in binary64, and refuses a larger count.
-/
@[never_extract, extern "torchlean_cuda_buffer_scatter_extremum_outer_bwd"]
opaque scatterExtremumOuterBackward (x values y g : @& Buffer) (count : UInt32)
    (base rest : @& Array Nat) : Buffer × Buffer

/--
The buffer `x` of shape `dims` reversed along each axis of `axes`, which must be distinct and below
the rank (ATen's `flip`). Entries are copied, so values keep their bits.
-/
@[never_extract, extern "torchlean_cuda_buffer_flip"]
opaque flip (x : @& Buffer) (dims axes : @& Array Nat) : Buffer

/--
The entries of the buffer `x` of shape `dims` at `starts[a] + steps[a] * i` for `i < counts[a]`
along every axis `a`, in row-major order: a buffer of shape `counts` (ATen's `slice` along each
axis, then a contiguous copy). Every step must be positive and every position inside `dims`. Entries
are copied, so values keep their bits.
-/
@[never_extract, extern "torchlean_cuda_buffer_strided_slice"]
opaque stridedSlice (x : @& Buffer) (dims starts steps counts : @& Array Nat) : Buffer

/--
A copy of the buffer `base` of shape `dims` with the entries of `x`, of shape `counts`, written at
the positions `stridedSlice` reads with the same `starts`, `steps` and `counts`, and the other
entries of `base` kept (ATen's `copy_` into those slices). `base` and `x` have one dtype. Entries
are copied, so values keep their bits.
-/
@[never_extract, extern "torchlean_cuda_buffer_strided_embed"]
opaque stridedEmbed (base x : @& Buffer) (dims starts steps counts : @& Array Nat) : Buffer

end Buffer

end LibTorch
end TorchLean
