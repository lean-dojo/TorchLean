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

/-- Local logits and target-weight pullbacks, in that order, multiplied by a scalar seed. -/
@[never_extract, extern "torchlean_cuda_buffer_cross_entropy_bwd"]
opaque crossEntropyBackward (logits target seed : @& Buffer) (shape : @& Array Nat)
    (dim : UInt32) (mean : Bool := true) : Buffer × Buffer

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
cotangent entries, read as zero, by the weights (a NaN input gradient for an infinite weight). The
foreign routine does not record autograd. -/
@[never_extract, extern "torchlean_cuda_buffer_conv_bwd"]
opaque convBackward (input kernel gradient : @& Buffer)
    (inputShape kernelShape stride padLow padHigh dilation : @& Array Nat)
    (groups : UInt32) : Buffer × Buffer × Buffer

/-- Maximum of each row of a row-major `(rows, cols)` buffer over its non-NaN entries, so a row of
NaNs gives `-∞`. When `cols = 0`, all `rows` outputs are `+0`. -/
@[never_extract, extern "torchlean_cuda_buffer_reduce_max_by_row"]
opaque reduceMaxByRow (b : @& Buffer) (rows cols : UInt32) : Buffer

/-- Whether the largest magnitude of `b`'s entries, NaN entries ignored, is not finite: an infinite
entry, or every entry NaN; false for an empty buffer. The device computes it and the host reads one
flag, which a replay checks on the device instead (`LibTorch.Replay`). -/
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
ranks above the other and `j < i`. The kernel compares, tests for NaN and counts, so it is exact.
-/
@[never_extract, extern "torchlean_cuda_buffer_top_k_mask_by_row"]
opaque topkMaskByRow (b : @& Buffer) (rows cols k : UInt32) : Buffer

/-- The masked row kernel of `softmax`: the stable softmax of each row of a flat `(rows, cols)`
buffer over the entries whose mask value is nonzero, which alone set the row maximum and the
denominator. Blocked entries are exactly zero in the output, and a row with no allowed entries is
all zeros. -/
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
is not finite. The output is `normalized * gamma + beta` in the buffers' dtype.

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
that receive these gradients, and this primitive only evaluates the formula.
-/
@[never_extract, extern "torchlean_cuda_buffer_layer_norm_bwd"]
opaque layerNormBackward
    (dOut normalized invStd gamma : @& Buffer) (rows cols : UInt32) : Buffer × Buffer × Buffer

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

@[never_extract, extern "torchlean_cuda_buffer_scaled_bmm"]
private opaque scaledBmmRun (reproducible : Bool)
    (generate : @& (Unit → TorchLean.Kernel.Matmul.Launch))
    (variant : @& String) (A B : @& Buffer) (batch m n p transposeA transposeB : UInt32)
    (scale : Float) : Buffer × Bool

/-- Scaled batched product and a range-loss flag for its original operands.

For a nonzero `Float64` scale of magnitude below one, the native path multiplies the left operand
by a power of two near the square root of the scale's magnitude and the right operand by the
remainder. No square root is rounded, and a power-of-two scale adds no rounding while both factors
and the scaled operands are representable in the buffer dtype. Product-range checks, tiny or zero
results and nonfinite intermediates set the flag, which requests replay from the original buffers.
The checks are conservative (an exactly zero contraction can set the flag too), and the flag
certifies no error bound. It stays false when the scale or an operand entry is nonfinite.
Computing it costs at most one device synchronization. The caller owns the returned buffer.

The contraction is `bmm reproducible`'s: with `reproducible` it is the generated kernel for the
stored operands. A shrinking scale is split between the operands before the kernel runs; a growing
one scales the kernel's rounded result. -/
@[no_expose] def scaledBmm (reproducible : Bool) (A B : Buffer)
    (batch m n p transposeA transposeB : UInt32) (scale : Float) : Buffer × Bool :=
  if reproducible then
    withMatmulSource A (.batched batch.toNat m.toNat n.toNat p.toNat (transposeA = 1)
      (transposeB = 1)) none (·, false) fun generate key =>
        scaledBmmRun true generate key A B batch m n p transposeA transposeB scale
  else scaledBmmRun false (fun _ => default) "" A B batch m n p transposeA transposeB scale

@[never_extract, extern "torchlean_cuda_buffer_scaled_bmm_groups"]
private opaque scaledBmmGroupsRun (reproducible : Bool)
    (generate : @& (Unit → TorchLean.Kernel.Matmul.Launch))
    (variant : @& String) (A B : @& Buffer) (batch m n p transposeA transposeB : UInt32)
    (scale : Float) : Buffer × Buffer × Bool

/-- `scaledBmm`'s product with a range-loss flag for each product of the batch, and whether any
flag is set. The flags are a buffer of `batch` entries in `A`'s dtype: one where `scaledBmm`'s
checks, read on that product's own operands and result, set the flag, and zero otherwise, so a
product's flag does not depend on the other products of the batch. A product with a nonfinite
operand entry sets nothing, and every flag is zero when the scale is nonfinite. Only the third
component costs a device synchronization, and the flags are worth reading only when it is true.
The caller owns both buffers; when the reproducible product does not support `A`'s dtype they
are one failed buffer, which may be released twice. -/
@[no_expose] def scaledBmmGroups (reproducible : Bool) (A B : Buffer)
    (batch m n p transposeA transposeB : UInt32) (scale : Float) : Buffer × Buffer × Bool :=
  if reproducible then
    withMatmulSource A (.batched batch.toNat m.toNat n.toNat p.toNat (transposeA = 1)
      (transposeB = 1)) none (fun refused => (refused, refused, false)) fun generate key =>
        scaledBmmGroupsRun true generate key A B batch m n p transposeA transposeB scale
  else scaledBmmGroupsRun false (fun _ => default) "" A B batch m n p transposeA transposeB scale

/--
The orthogonal factor of a Householder QR factorization of the row-major `n × n` matrix `A`, with
each column multiplied by the sign of the triangular factor's diagonal entry, `-1` for a negative
entry and `1` otherwise. The factorization is ATen's `geqrf` in binary32 or binary64, and the factor
the product of its reflectors (`linalg_householder_product`), the two steps of ATen's `linalg_qr`;
that it agrees with `Tensor.householderQ`, the factor these signs single out, is not proved.
-/
@[never_extract, extern "torchlean_cuda_buffer_householder_q"]
opaque householderQ (A : @& Buffer) (n : UInt32) : Buffer

/--
The row-major `m × n` matrix `x` with its rows and columns reindexed,
`y[i, j] = x[rows[i], cols[j]]`, for `rows` of size `m` with entries below `m` and `cols` of size
`n` with entries below `n`. Entries are copied, not computed, so every value keeps its bits.
-/
@[never_extract, extern "torchlean_cuda_buffer_reindex"]
opaque reindex (x : @& Buffer) (m n : UInt32) (rows cols : @& Array Nat) : Buffer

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
the affine scan to the reversed sequence, then forms the pointwise gradients. An empty sequence or
state gives zero gradients.
-/
@[never_extract, extern "torchlean_cuda_buffer_selective_scan_diag_bwd"]
opaque selectiveScanBackward (A B X h0 out dY : @& Buffer) (seqLen state : UInt32)
    (layoutA layoutB : ScanCoefficients) : Buffer × Buffer × Buffer × Buffer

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
The stable softmax of each row of a flat `(rows, cols)` buffer `x`, or, given `mask` (an
equal-length buffer, nonzero where an entry is allowed), of the allowed entries of each row.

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
Gather `k` rows from a row-major matrix.

Input:
- `mat`: shape `(rows, cols)` stored row-major as length `rows*cols`
- `indices`: host `Array Nat` of length `k`

Output:
- shape `(k, cols)` stored row-major as length `k*cols`

An index that fits in `UInt32` but is out of bounds gives a row of zeros.
Large `Nat` values outside the FFI index range are rejected by the runtime.
-/
@[never_extract, extern "torchlean_cuda_buffer_gather_rows"]
opaque gatherRows (mat : @& Buffer) (rows cols : UInt32) (indices : @& Array Nat) (k : UInt32) :
  Buffer

/--
Scatter-add `k` rows given host indices.

Semantics: `out = mat` with `out[indices[r], j] += values[r, j]` for each `r < k`, `j < cols`.
Indices that fit in `UInt32` but are out of bounds are ignored, and repeated indices accumulate
(scatter-add). Large `Nat` values outside the FFI index range are rejected by the runtime.
-/
@[never_extract, extern "torchlean_cuda_buffer_scatter_add_rows"]
opaque scatterAddRows (mat values : @& Buffer) (rows cols : UInt32) (indices : @& Array Nat)
  (k : UInt32) : Buffer

end Buffer

end LibTorch
end TorchLean
