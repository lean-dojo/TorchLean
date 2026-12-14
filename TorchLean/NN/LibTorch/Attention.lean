/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Activation
public import TorchLean.CUDA.LibTorch.Convert
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Layers.Attention

/-!
# CUDA Tape Operations: Attention

Scaled dot-product attention on CUDA buffers, composed in Lean from native products, the row
softmax and masks. `Buffer.attention` returns the output and the probabilities that the backward
pass reads, and `Buffer.attentionBackward` returns the cotangents of the queries, keys and values,
as `Tensor.scaledDotProductAttention` and `Tensor.scaledDotProductAttentionBackward` compute them.
`Buffer.attentionValuesBackward` is the pullback of the normalized product with a multiplier, and
`Buffer.scoresPullback` the pullbacks of the scaled scores, which fused and composed attention
share.

Range recovery runs on the device. When one of the contractions loses range, or one of the
pullback's results is not finite while its operands are finite, the entries of that matrix are
recomputed exactly over the rationals and rounded once to the buffer's format (binary32, binary64,
binary16 or bfloat16), as the host replay of the reference semantics rounds them
(`Numeric.QuotientArithmetic.recover`), by kernels that read device flags
(`Buffer.scaledBmmGroups`, `Buffer.attentionValuesFinish`): no flag, operand or result is read on
the host, so a call queues its work without a device synchronization. These decisions are made
for each matrix of the batch (each head of a multi-head call) from its own operands and results
(`Buffer.scaledProductEach`). Under the reproducible product each matrix's contraction is also its
own, so a matrix's results are those of the call over that matrix alone. Under ATen's product the
contraction of the batch is the library's, whose rounding may depend on the other matrices of the
call. Native operations, the recovery kernels, transfers and codecs are trust boundaries.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

open TorchLean.Tensor

namespace Buffer

private def attentionDimensions (batch n d : UInt32) (scale : Float) (dtype : DType) :
    Except String (UInt32 × UInt32 × UInt32) := do
  let effectiveScale := dtype.round scale
  if !effectiveScale.isFinite then
    throw "attention: scale must remain finite in the buffer dtype"
  let some rows := Bytes.toUInt32? (batch.toNat * n.toNat) | throw SomeBuffer.tooLarge
  let some values := Bytes.toUInt32? (rows.toNat * d.toNat) | throw SomeBuffer.tooLarge
  let some scores := Bytes.toUInt32? (rows.toNat * n.toNat) | throw SomeBuffer.tooLarge
  pure (rows, values, scores)

private def requireAttentionSize (label : String) (buffer : Buffer) (expected : UInt32)
    (dtype : DType) :
    Except String Unit := do
  if buffer.size != expected then
    throw s!"attention: {label} buffer size mismatch (expected {expected}, got {buffer.size})"
  unless buffer.dtype == dtype do
    throw s!"attention: {label} buffer dtype mismatch"

/-- `scaledBmmGroups`'s product with the flagged matrices recomputed exactly on the device: the
scaled product with the range recovery decided for each matrix of the batch. A matrix is recomputed
from its original operands when its own flag is set, every entry the exact `scale * (left right)`
entry rounded once, and the other matrices keep their native results, so the decision for a matrix
depends only on its own operands and result. Under the reproducible product the result of each
matrix is then that of the call over that matrix alone; under ATen's product the contraction of the
batch is the library's, whose rounding may depend on the other matrices. A matrix with a nonfinite
input keeps its native result. No flag is read on the host. -/
@[no_expose] def scaledProductEach (reproducible : Bool) (left right : Buffer)
    (batch m n p : UInt32) (scale : Float) (transposeA transposeB : Bool := false) : Buffer :=
  (scaledBmmGroups reproducible left right batch m n p (if transposeA then 1 else 0)
    (if transposeB then 1 else 0) scale).1

/-- The normalized product's local pullback, including its differentiable multiplier: the rows
whose weights sum to zero (the fully blocked rows of softmax weights) have their upstream values
suppressed (`attentionActive`), as in `Attention.weightedValuesBackwardSlice`; `dp = gradient
valueᵀ` and the value cotangent `dv = (weights ⊙ multiplier)ᵀ gradient` are scaled products over
the whole batch (`scaledBmmGroups`, `scaledProductEach`); and the score and multiplier cotangents
and the recovery decisions are one native step (`attentionValuesFinish`, which states them): the
centered softmax pullback of `Buffer.softmaxByRowBackward` of `dp` kept on the active rows and where
a weight is nonzero, times the multiplier, in one pass over the scores, its dot folded in order with
deterministic algorithms and summed by ATen otherwise, as `reduceSumAxis` sums. Each matrix of the
batch is recovered or not on its own: a matrix whose contraction `gradient valueᵀ` loses range,
whose pointwise factors `weights ⊙ multiplier` lose range, or whose score, value or multiplier
cotangent has a nonfinite entry, while its weights, gradient, value and multiplier are finite, gets
its three cotangents recomputed exactly from the saved probabilities, the multiplier, the value and
the seed and rounded once; a matrix with a nonfinite original keeps its native `ds` and `dm` with
their NaN payloads and the `dv` of `scaledProductEach`. The recovery is decided and computed on the
device. With `reproducible` the contractions are the reproducible product, so a matrix's results
are those of the call over that matrix alone; under ATen's product the contractions of the batch
are the library's. Without `multiplierCotangent` no `dm` is computed, checked or recovered and the
third result is an empty buffer; for weights in `[0, 1]`, such as softmax probabilities, this
changes no decision and no `ds` or `dv`, since `dm = dp ⊙ weights` is not finite only where `dp`
is, whose range flag already asks, or where a weight is not finite, which keeps the matrix's native
results.

The multiplier `none` is the multiplier one, as for attention without a multiplier
(`Tensor.scaledDotProductAttentionBackward` with `weights := none`): no buffer of ones is made or
read, `weights ⊙ 1` and `dp ⊙ 1` are the operands themselves, and no `dm` is computed. A product
with one is exact, and a checked product whose value is its operand has the operand's own range
flags (`Numeric.NativeFormat.mulWithFlags_of_mul_eq`), so the decisions, the native results and
the recovered results are those of a buffer of ones, without one product per score entry. -/
@[no_expose] def attentionValuesBackward (reproducible : Bool)
    (weights value : Buffer) (multiplier : Option Buffer) (gradient : Buffer)
    (batch rows keys width : UInt32) (multiplierCotangent : Bool := true) :
    Buffer × Buffer × Buffer :=
  let (gradient, active) := attentionActive weights gradient (batch * rows) keys width
  let (dp, rangeFlags) :=
    scaledBmmGroups reproducible gradient value batch rows width keys 0 1 1 (recover := false)
  let mixed := multiplier.elim weights (Buffer.mul weights)
  let dv :=
    scaledProductEach reproducible mixed gradient batch keys rows width 1 (transposeA := true)
  attentionValuesFinish weights gradient value (multiplier.getD (zerosLike weights 0)) dp dv
    rangeFlags active batch rows keys width (multiplierCotangent && multiplier.isSome)

/-- The pullbacks of the scaled scores `scale * Q Kᵀ` of `batch` matrices of `rows` queries and
`keys` keys of width `depth`, at the score cotangent `seed`, those that `query` and `key` ask for:
the query cotangent `scale * seed K` and the key cotangent `scale * seedᵀ Q`, each a scaled product
over the whole batch with its range recovery (`scaledProductEach`), reading `seed`, `K` and `Q` as
stored, with no transposed copy. Asked for both, they are one call (`scaledBmmPair`), which forms
the scaled seed of a split scale and the seed's range checks once for both. A cotangent not asked
for is an empty buffer. Fused and composed attention take their query and key cotangents from it,
so at the same `seed` they compute the same products on the same layouts and get the same query
and key cotangents, bit for bit, in every dtype. Their other gradients need not agree in their
bits: the fused node sums the three projections' input cotangents as `(dxQ + dxK) + dxV`, where
the tape adds the projections' pullbacks in the reverse order of their nodes. -/
@[no_expose] def scoresPullback (reproducible : Bool) (Q K seed : Buffer)
    (batch rows keys depth : UInt32) (scale : Float) (query key : Bool := true) :
    Buffer × Buffer :=
  match query, key with
  | true, true => scaledBmmPair reproducible seed K Q batch rows keys depth depth scale
  | true, false =>
    (scaledProductEach reproducible seed K batch rows keys depth scale, zerosLike seed 0)
  | false, true =>
    (zerosLike seed 0,
      scaledProductEach reproducible seed Q batch keys rows depth scale (transposeA := true))
  | false, false => (zerosLike seed 0, zerosLike seed 0)

/--
Compose scaled dot-product attention from numerical buffer operations.

Inputs have shape `(batch, n, d)`, and an optional mask marks allowed entries: `(batch, n, n)`,
or one `(n, n)` mask that every matrix of the batch reads in place.
Returns the output and saved probabilities. The caller owns both buffers and keeps Q/K/V and
probabilities alive until backward. Blocked probabilities and the probabilities of a fully blocked
row are zero. The output multiplies them by `V` as `Tensor.scaledDotProductAttention` does, so a
zero probability against a nonfinite value gives NaN. With `reproducible` the products are the
reproducible product.
-/
@[no_expose] def attention (reproducible : Bool) (Q K V : Buffer) (mask : Option Buffer)
    (batch n d : UInt32) (scale : Float) : Except String (Buffer × Buffer) := do
  let (rows, values, scores) ← attentionDimensions batch n d scale (Buffer.dtype Q)
  for (label, buffer) in #[("Q", Q), ("K", K), ("V", V)] do
    requireAttentionSize label buffer values (Buffer.dtype Q)
  if let some allowed := mask then
    requireAttentionSize "mask" allowed (if allowed.size == n * n then n * n else scores)
      (Buffer.dtype Q)
  -- Only an empty batch returns early: at `d = 0` every score is zero, and an unmasked row of
  -- probabilities is `1 / n`.
  if rows == 0 then
    return (zerosLike Q values, zerosLike Q scores)
  let logits := scaledProductEach reproducible Q K batch n d n scale (transposeB := true)
  let probabilities := Buffer.softmax logits rows n mask
  let output := bmm reproducible probabilities V batch n n d
  pure (output, probabilities)

/--
Attention's local VJP, composed in Lean from the saved probabilities and numerical primitives as
`Tensor.scaledDotProductAttentionBackward` without a multiplier: `attentionValuesBackward` with the
multiplier one (`none`, no buffer of ones) gives the score cotangent `dS` and `dV = Pᵀ dOut`, then
`scoresPullback` gives `dQ = scale * dS K` and `dK = scale * dSᵀ Q`. A fully blocked row's
cotangent is suppressed, as in `Attention.weightedValuesBackwardSlice`, so it adds nothing to `dV`
and its score cotangent is zero.
Range loss in a contraction is recovered on the device from the original operands and the saved
probabilities, entry by entry exact and rounded once. All arguments are borrowed. Native operations,
the recovery kernels, transfers, and codecs are trust boundaries. With `reproducible` the products
are the reproducible product.
-/
@[no_expose] def attentionBackward (reproducible : Bool) (Q K V probabilities dOut : Buffer)
    (batch n d : UInt32) (scale : Float) : Except String (Buffer × Buffer × Buffer) := do
  let (_, values, scores) ← attentionDimensions batch n d scale (Buffer.dtype Q)
  for (label, buffer) in #[("Q", Q), ("K", K), ("V", V), ("dOut", dOut)] do
    requireAttentionSize label buffer values (Buffer.dtype Q)
  requireAttentionSize "probabilities" probabilities scores (Buffer.dtype Q)
  if values == 0 then
    return (zerosLike Q values, zerosLike Q values, zerosLike Q values)
  let (ds, dv, _) := attentionValuesBackward reproducible probabilities V none dOut batch n n d
  let (dq, dk) := scoresPullback reproducible Q K ds batch n n d scale
  pure (dq, dk, dv)

end Buffer

end LibTorch
end TorchLean
