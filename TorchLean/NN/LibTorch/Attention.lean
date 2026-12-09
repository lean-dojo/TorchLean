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
`Buffer.attentionValuesBackward` is the pullback of the normalized product with a multiplier. When
one of its contractions loses range or one of its results is not finite while the operands are
finite, a binary32, binary64, binary16 or bfloat16 buffer gets the result recomputed on the host in
its own format from the original operands and the saved probabilities, and an encoded buffer keeps
the native results. These decisions are made for each matrix of the batch (each head of a
multi-head call) from its own operands and results (`Buffer.scaledProductEach`). Under the
reproducible product each matrix's contraction is also its own, so a matrix's results are those of
the call over that matrix alone. Under ATen's product the contraction of the batch is the
library's, whose rounding may depend on the other matrices of the call. Native operations,
transfers and codecs are trust boundaries.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

open TorchLean.Tensor
open FloatLib.Floats.Native (Half BFloat16)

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

private def matrixFromArray {α : Type} [Storage α] (encode : Float → α) (values : FloatArray)
    (offset rows columns : Nat) (transpose : Bool := false) : Tensor α [rows, columns] :=
  Tensor.stackLeading fun row => Tensor.stackLeading fun column =>
    Tensor.scalar <| encode <| values.get! <| offset +
      (if transpose then column.val * rows + row.val else row.val * columns + column.val)

/-- `output` followed by the `count` entries of `values` from `offset`. -/
private def pushSlice (output values : FloatArray) (offset count : Nat) : FloatArray := Id.run do
  let mut output := output
  for entry in [:count] do
    output := output.push (values.get! (offset + entry))
  return output

/-- Whether `test` holds at an entry of matrix `group` of `values`, `size` entries a matrix. -/
private def attentionValuesBackward.isAnyInGroup (values : FloatArray) (size group : Nat)
    (test : Float → Bool) : Bool :=
  (List.range size).any fun entry => test (values.get! (group * size + entry))

/-- `values` uploaded in `dtype` to the device `home`. -/
private def uploadTo (home : UInt32) (values : FloatArray) (dtype : DType) : Buffer :=
  let upload := ofFloatArray values dtype
  if device upload == home then upload else toDevice upload home

/-- The entries of `replayed` in the matrices that `flags` marks with a nonzero entry, and those of
`ordinary` in the others, copied: `flags` has one entry for each of the `batch` matrices of `size`
entries, so an unmarked matrix keeps the bits of `ordinary`, NaN payloads included. -/
private def selectGroups (flags replayed ordinary : Buffer) (batch size : Nat) : Buffer :=
  select (broadcastTo flags #[batch] #[batch, size] #[1, 0]) replayed ordinary

/-- `replay` at the host scalar of a native `dtype`, with its conversions from and to `Float`, or
`none` for an encoded buffer. -/
@[inline] private def atScalar {γ : Type} (dtype : DType)
    (replay : {α : Type} → [Storage α] → [Context α] → (Float → α) → (α → Float) → γ) :
    Option γ :=
  match dtype with
  | .float32 => some (replay Float.toFloat32 Float32.toFloat)
  | .float64 => some (replay id id)
  | .float16 => some (replay Half.ofFloat Half.toFloat)
  | .bfloat16 => some (replay BFloat16.ofFloat BFloat16.toFloat)
  | .encoded => none

private def replayBmm {α : Type} [Storage α] [Context α]
    (encode : Float → α) (decode : α → Float) (left right ordinary : FloatArray)
    (batch m n p : Nat) (transposeA transposeB : Bool) (scale : Float) (replay : Nat → Bool) :
    FloatArray := Id.run do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let scaleCoefficient := (inferInstance : Numeric.QuotientArithmetic Float).encode scale
  let mut output := FloatArray.emptyWithCapacity (batch * m * p)
  for group in [:batch] do
    if !replay group then
      output := pushSlice output ordinary (group * m * p) (m * p)
      continue
    let a := matrixFromArray encode left (group * m * n) m n transposeA
    let b := matrixFromArray encode right (group * n * p) n p transposeB
    for row in List.finRange m do
      for column in List.finRange p do
        let previous := ordinary.get! (group * m * p + row.val * p + column.val)
        let candidate := do
          let coefficient ← scaleCoefficient
          let products ← Attention.productCoefficients?
            (fun _ : Fin 1 => a) (fun _ => b) (1 : α) row column
          -- The buffer ABI supplies a Float64 scale even when its operands are Float32.
          let result := Numeric.CoefficientTree.map (· * coefficient.primal) products
          let rounded ← ops.decode result
          pure <| if result.primal == 0 && encode previous == 0 then
            ops.copyPrimal (encode previous) rounded else rounded
        output := output.push (candidate.map decode |>.getD previous)
  return output

/-- The entries of the scaled product of `left` and `right` with the matrices that `replay` marks
recomputed on the host by `replayBmm`, at the host scalar of their dtype, and the entries of
`ordinary`, their native product, at the other matrices; `none` for an encoded format. -/
private def replayProduct (left right ordinary : Buffer) (batch m n p : UInt32) (scale : Float)
    (transposeA transposeB : Bool) (replay : Nat → Bool) : Option FloatArray :=
  let a := toFloatArray left
  let b := toFloatArray right
  let previous := toFloatArray ordinary
  atScalar (Buffer.dtype left) fun encode decode => replayBmm encode decode a b previous
    batch.toNat m.toNat n.toNat p.toNat transposeA transposeB scale replay

/-- Scaled batched product, replayed from the original matrices when native scaling loses range.

One device flag for the whole batch gates the host transfer (`scaledBmm`). A flagged call downloads
its original operands and replays every matrix with the reference contraction's finite-coefficient
replay, in the buffer's actual precision, and uploads the result to the device of the native
result. The guard is conservative: zero contractions, including exact orthogonality, can also take
this CPU path. Nonfinite inputs retain the native result, as do encoded formats. With
`reproducible` the contraction is the reproducible product (`scaledBmm`). -/
@[no_expose] def scaledProduct (reproducible : Bool) (left right : Buffer) (batch m n p : UInt32)
    (scale : Float) (transposeA transposeB : Bool := false) : Buffer :=
  let (ordinary, recover) := scaledBmm reproducible left right batch m n p
    (if transposeA then 1 else 0) (if transposeB then 1 else 0) scale
  if !recover then ordinary else
  match replayProduct left right ordinary batch m n p scale transposeA transposeB fun _ => true with
  | some values => uploadTo (device ordinary) values (Buffer.dtype left)
  | none => ordinary

/-- `scaledProduct` with the replay decided for each matrix of the batch. A matrix is replayed from
its original operands when its own flag is set (`scaledBmmGroups`), and the other matrices keep
their native results, so the decision for a matrix depends only on its own operands and result.
Under the reproducible product the result of each matrix is then that of the call over that matrix
alone; under ATen's product the contraction of the batch is the library's, whose rounding may depend
on the other matrices. A matrix with a nonfinite input keeps its native result, as do the matrices
of an encoded format. Replayed matrices are uploaded to the device of the native result. -/
@[no_expose] def scaledProductEach (reproducible : Bool) (left right : Buffer)
    (batch m n p : UInt32) (scale : Float) (transposeA transposeB : Bool := false) : Buffer :=
  let (ordinary, flags, recover) := scaledBmmGroups reproducible left right batch m n p
    (if transposeA then 1 else 0) (if transposeB then 1 else 0) scale
  if !recover then ordinary else
  let flagged := toFloatArray flags
  match replayProduct left right ordinary batch m n p scale transposeA transposeB
      fun group => flagged.get! group != 0 with
  | some values =>
    selectGroups flags (uploadTo (device ordinary) values (Buffer.dtype left)) ordinary
      batch.toNat (m.toNat * p.toNat)
  | none => ordinary

private def replaySoftmaxProduct {α : Type} [Storage α] [Context α]
    (encode : Float → α) (decode : α → Float)
    (weights gradient value multiplier ordinary : FloatArray) (batch rows keys width : Nat)
    (replay : Nat → Bool) : FloatArray :=
  Id.run do
    let mut output := FloatArray.emptyWithCapacity (batch * rows * keys)
    for group in [:batch] do
      if !replay group then
        output := pushSlice output ordinary (group * rows * keys) (rows * keys)
        continue
      let p := matrixFromArray encode weights (group * rows * keys) rows keys
      let g := matrixFromArray encode gradient (group * rows * width) rows width
      let v := matrixFromArray encode value (group * keys * width) width keys true
      let previous := matrixFromArray encode ordinary (group * rows * keys) rows keys
      let factor := matrixFromArray encode multiplier (group * rows * keys) rows keys
      for row in List.finRange rows do
        let coefficients := Attention.weightedProductCoefficients? g v factor row
        -- The device raised the replay's conditions, a flag at depth zero.
        let recovered := (Attention.replayVecBackwardCoefficientsRow? (p.unstack row)
          (previous.unstack row) 1 coefficients)
          |>.getD (previous.unstack row)
        for column in List.finRange keys do
          output := output.push (decode (recovered.getScalar column))
    return output

private def replayWeightedProducts {α : Type} [Storage α] [Context α]
    (encode : Float → α) (decode : α → Float)
    (weights gradient value ordinary : FloatArray) (batch rows keys width : Nat)
    (replay : Nat → Bool) : FloatArray :=
  Id.run do
    let ops := (inferInstance : Numeric.QuotientArithmetic α)
    let mut output := FloatArray.emptyWithCapacity (batch * rows * keys)
    for group in [:batch] do
      if !replay group then
        output := pushSlice output ordinary (group * rows * keys) (rows * keys)
        continue
      let p := matrixFromArray encode weights (group * rows * keys) rows keys
      let g := matrixFromArray encode gradient (group * rows * width) rows width
      let v := matrixFromArray encode value (group * keys * width) width keys true
      for row in List.finRange rows do
        for column in List.finRange keys do
          let previous := ordinary.get! (group * rows * keys + row.val * keys + column.val)
          let recovered := do
            let coefficient ← Attention.weightedProductCoefficients? g v p row column
            let candidate ← ops.decode coefficient
            pure <| if coefficient.primal == 0 && encode previous == 0 then
              ops.copyPrimal (encode previous) candidate else candidate
          output := output.push (recovered.map decode |>.getD previous)
    return output

private def replayValueProducts {α : Type} [Storage α] [Context α]
    (encode : Float → α) (decode : α → Float)
    (weights multiplier gradient ordinary : FloatArray) (batch rows keys width : Nat)
    (replay : Nat → Bool) : FloatArray := Id.run do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let mut output := FloatArray.emptyWithCapacity (batch * keys * width)
  for group in [:batch] do
    if !replay group then
      output := pushSlice output ordinary (group * keys * width) (keys * width)
      continue
    let p := matrixFromArray encode weights (group * rows * keys) rows keys
    let m := matrixFromArray encode multiplier (group * rows * keys) rows keys
    let g := matrixFromArray encode gradient (group * rows * width) rows width
    for key in List.finRange keys do
      for column in List.finRange width do
        let previous := ordinary.get! (group * keys * width + key.val * width + column.val)
        let recovered := do
          let coefficient ← Attention.weightedValueCoefficients? p m g key column
          let candidate ← ops.decode coefficient
          pure <| if coefficient.primal == 0 && encode previous == 0 then
            ops.copyPrimal (encode previous) candidate else candidate
        output := output.push (recovered.map decode |>.getD previous)
  return output

/-- Whether `buffer` has an infinite or NaN entry: an entry times zero is a NaN exactly at such an
entry (`∞ * 0` and `NaN * 0` are NaNs, a finite entry gives a zero), so their sum is a NaN exactly
then. -/
private def hasNonfinite (buffer : Buffer) : Bool :=
  if buffer.size == 0 then false else
    let zeros := Buffer.scale buffer 0.0
    let total := reduceSumAxis zeros #[buffer.size.toNat] 0
    let observed := toFloatArray total
    (observed.get! 0).isNaN

/-- The normalized product's local pullback, including its differentiable multiplier.
Recovery uses the actual saved probabilities and retains the original contraction through the
multiplier. The scalar-product guard also checks the pointwise factors, requiring a device-flag
synchronization in addition to the output-finiteness checks. Fully blocked rows suppress their
upstream values, as in `Attention.weightedValuesBackwardSlice`. Each matrix of the batch is
recovered or not on its own: from its own range flags, factor flags and results, and a matrix with
a nonfinite original keeps its native `ds` and `dm` with their NaN payloads and the `dv` of
`scaledProductEach`, which reads the weights, the multiplier and the seed but not the value and
replays the matrix on the host when those operands ask for it. With `reproducible`
the contractions are the reproducible product, so a matrix's results are those of the call over that
matrix alone; under ATen's product the contractions of the batch are the library's. -/
@[no_expose] def attentionValuesBackward (reproducible : Bool)
    (weights value multiplier gradient : Buffer) (batch rows keys width : UInt32) :
    Buffer × Buffer × Buffer :=
  let queries := (batch * rows).toNat
  let active := reduceSumAxis weights #[queries, keys.toNat] 1
  let activeColumns := broadcastTo active #[queries] #[queries, width.toNat] #[1, 0]
  let gradient := Buffer.mask gradient activeColumns
  let (dp, rangeFlags, rangeLoss) :=
    scaledBmmGroups reproducible gradient value batch rows width keys 0 1 1
  let activeScores := broadcastTo active #[queries] #[queries, keys.toNat] #[1, 0]
  let dp := Buffer.mask dp activeScores
  let (_, factorFlags, multiplierLoss) :=
    scaledBmmGroups reproducible weights multiplier weights.size 1 1 1 0 0 1
  let mixed := Buffer.mul weights multiplier
  let dv :=
    scaledProductEach reproducible mixed gradient batch keys rows width 1 (transposeA := true)
  let allowed := Buffer.mask dp weights
  let dm := Buffer.mul dp weights
  let weighted := Buffer.mul allowed multiplier
  let ds := Buffer.softmaxByRowBackward weights weighted (batch * rows) keys
  let recover := rangeLoss || multiplierLoss || hasNonfinite ds || hasNonfinite dm ||
    hasNonfinite dv
  if !recover then (ds, dv, dm) else
    let p := toFloatArray weights
    let g := toFloatArray gradient
    let v := toFloatArray value
    let factor := toFloatArray multiplier
    let dsValues := toFloatArray ds
    let dmValues := toFloatArray dm
    let dvValues := toFloatArray dv
    let range := if rangeLoss then toFloatArray rangeFlags else FloatArray.empty
    let factorRange := if multiplierLoss then toFloatArray factorFlags else FloatArray.empty
    let (rows, keys, width) := (rows.toNat, keys.toNat, width.toNat)
    let scores := rows * keys
    let nonfinite (x : Float) := !x.isFinite
    -- Matrix `group` is recovered when one of its flags or results asks for it and its originals
    -- are finite.
    let asks (group : Nat) : Bool :=
      let isNonfiniteIn (values : FloatArray) (size : Nat) :=
        attentionValuesBackward.isAnyInGroup values size group nonfinite
      ((rangeLoss && range.get! group != 0) ||
          (multiplierLoss &&
            attentionValuesBackward.isAnyInGroup factorRange scores group (· != 0)) ||
          isNonfiniteIn dsValues scores || isNonfiniteIn dmValues scores ||
          isNonfiniteIn dvValues (keys * width)) &&
        !(isNonfiniteIn p scores || isNonfiniteIn g (rows * width) ||
          isNonfiniteIn v (keys * width) || isNonfiniteIn factor scores)
    let marks := (Array.range batch.toNat).map asks
    let replay (group : Nat) := marks[group]?.getD false
    let dtype := Buffer.dtype weights
    if !marks.any id then (ds, dv, dm) else
    let result := atScalar dtype fun encode decode =>
      (replaySoftmaxProduct encode decode p g v factor dsValues batch.toNat rows keys width replay,
       replayWeightedProducts encode decode p g v dmValues batch.toNat rows keys width replay,
       replayValueProducts encode decode p factor g dvValues batch.toNat rows keys width replay)
    match result with
    | some (dsReplayed, dmReplayed, dvReplayed) =>
      let upload (values : FloatArray) := uploadTo (device ds) values dtype
      let flags := upload (FloatArray.mk (marks.map fun mark => if mark then 1 else 0))
      (selectGroups flags (upload dsReplayed) ds batch.toNat scores,
        selectGroups flags (upload dvReplayed) dv batch.toNat (keys * width),
        selectGroups flags (upload dmReplayed) dm batch.toNat scores)
    | none => (ds, dv, dm)

/--
Compose scaled dot-product attention from numerical buffer operations.

Inputs have shape `(batch, n, d)`, and an optional `(batch, n, n)` mask marks allowed entries.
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
    requireAttentionSize "mask" allowed scores (Buffer.dtype Q)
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
multiplier one gives the score cotangent `dS` and `dV = Pᵀ dOut`, then `dQ = scale * dS K` and
`dK = scale * dSᵀ Q`. A fully blocked row's cotangent is suppressed, as in
`Attention.weightedValuesBackwardSlice`, so it adds nothing to `dV` and its score cotangent is zero.
Range loss in a contraction replays it from the original operands and the saved probabilities. All
arguments are borrowed. Native operations, transfers, and codecs are trust boundaries. With
`reproducible` the products are the reproducible product.
-/
@[no_expose] def attentionBackward (reproducible : Bool) (Q K V probabilities dOut : Buffer)
    (batch n d : UInt32) (scale : Float) : Except String (Buffer × Buffer × Buffer) := do
  let (_, values, scores) ← attentionDimensions batch n d scale (Buffer.dtype Q)
  for (label, buffer) in #[("Q", Q), ("K", K), ("V", V), ("dOut", dOut)] do
    requireAttentionSize label buffer values (Buffer.dtype Q)
  requireAttentionSize "probabilities" probabilities scores (Buffer.dtype Q)
  if values == 0 then
    return (zerosLike Q values, zerosLike Q values, zerosLike Q values)
  let (ds, dv, _) :=
    attentionValuesBackward reproducible probabilities V (onesLike probabilities) dOut batch n n d
  let dq := scaledProductEach reproducible ds K batch n n d scale
  let dk := scaledProductEach reproducible ds Q batch n n d scale (transposeA := true)
  pure (dq, dk, dv)

end Buffer

end LibTorch
end TorchLean
