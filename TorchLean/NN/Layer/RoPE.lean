/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Functional
public import TorchLean.Tensor.Layers.PositionalEncoding

/-!
# Rotary position embedding

`nn.Layer.RoPE.rotate` rotates the feature pairs of the `(sequenceLength × headWidth)` suffix of a
tensor by the angles of their positions (Su et al., "RoFormer: Enhanced Transformer with Rotary
Position Embedding", 2021, Section 3.4.2, eq. (34)):

$$
\operatorname{rope}(x)
  = x \odot \cos + \operatorname{rotatePairs}(x) \odot \sin
$$

with the tables `cosines` and `sines`. `nn.Sequential.rope` is the layer that holds the tables as
buffers, and `nn.Layer.multiheadAttention` with `ropeOffset?` and `ropeBase` rotates its queries
and keys with the same function. The pure spec version is `Tensor.rope` in
`TorchLean.Tensor.Layers.PositionalEncoding`.

At an odd `headWidth` the rotation pairs the last feature with a zero, which the sign pattern makes
`-0`, so with the factors `1` and `0` the feature comes out as `x * 1 + (-0) * 0 = x`, infinities
and NaN included, as `Tensor.rope` returns it.
-/

@[expose] public section

namespace TorchLean
namespace nn.Layer.RoPE

open TorchLean.Tensor
open Ops

/-- The cosine table `[sequenceLength, headWidth]` of the angles of positions `offset`,
`offset + 1`, …, at the frequency base `base`, `Tensor.ropeCos`. -/
def cosines (sequenceLength headWidth offset : Nat) (base : Rat := 10000) :
    Tensor Float [sequenceLength, headWidth] :=
  TorchLean.Tensor.ropeCos [sequenceLength, headWidth] ⟨0, Nat.zero_lt_two⟩ ⟨1, Nat.one_lt_two⟩
    (Fin.ne_of_val_ne Nat.zero_ne_one) offset (base := base)

/-- The sine table matching `cosines`, `Tensor.ropeSin`. -/
def sines (sequenceLength headWidth offset : Nat) (base : Rat := 10000) :
    Tensor Float [sequenceLength, headWidth] :=
  TorchLean.Tensor.ropeSin [sequenceLength, headWidth] ⟨0, Nat.zero_lt_two⟩ ⟨1, Nat.one_lt_two⟩
    (Fin.ne_of_val_ne Nat.zero_ne_one) offset (base := base)

/-- The row of each feature's partner in the features with a zero row appended: the pairwise
swap `(0↔1, 2↔3, ...)`, and the zero row `headWidth` for an unpaired last feature. -/
def pairIndices (headWidth : Nat) : Tensor (Fin (headWidth + 1)) [headWidth] :=
    TorchLean.Tensor.ofFn (fun (j : Fin headWidth) =>
      let idx := j.val
      let out : Fin (headWidth + 1) :=
        if h : idx % 2 = 0 ∧ idx + 1 < headWidth then
          ⟨idx + 1, Nat.lt_succ_of_lt h.2⟩
        else if idx % 2 = 0 then
          Fin.last headWidth
        else
          ⟨idx - 1, Nat.lt_succ_of_lt (Nat.lt_of_le_of_lt (Nat.sub_le idx 1) j.isLt)⟩
      out)

/-- RoPE of `x` with the tables `cos` and `sin`, broadcast across `batchShape`. -/
def rotate {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (batchShape : Shape) {sequenceLength headWidth : Nat}
    (cos sin : Ref (m := m) (α := α) [sequenceLength, headWidth])
    (x : Ref (m := m) (α := α) (batchShape ++ [sequenceLength, headWidth])) :
    m (Ref (m := m) (α := α) (batchShape ++ [sequenceLength, headWidth])) := do
  let xShape : Shape := batchShape ++ [sequenceLength, headWidth]
  let angleShape : Shape := [sequenceLength, headWidth]
  let pairIndices := pairIndices headWidth
  -- Rotate adjacent feature pairs after flattening the batch and sequence axes.
  let rowCount : Nat := batchShape.size * sequenceLength
  let flatShape : Shape := [rowCount, headWidth]

  let flatInput ←
    Ops.apply (m := m) (α := α)
        (.reshape (s := xShape) (t := flatShape) (by
        simp [xShape, flatShape, rowCount, Shape.size_append, Nat.mul_assoc])) (x,
            ())

  let transposedInput ←
    Ops.apply (m := m) (α := α)
        (.permute (s := flatShape) (Shape.adjacentSwap flatShape 0)
          (Shape.swapAdjacentAtDepth flatShape 0) (by tensor_shape)) (flatInput, ())

  -- A zero row after the features: the partner of an unpaired last feature.
  let zeroRow ← Ops.const (m := m) (α := α) (s := [1, rowCount])
    (TorchLean.Tensor.full [1, rowCount] (0 : α))
  let paddedInput : Ops.Ref (m := m) (α := α)
      [headWidth + 1, rowCount] ←
    Ops.apply (m := m) (α := α)
        (.cat (s := .dim 0 [rowCount]) ⟨0, by simp⟩ [headWidth, 1])
        (transposedInput, zeroRow, ())

  -- The rows of the padded input in the order `pairIndices`: a gather along axis 0.
  let permutedInput : Ops.Ref (m := m) (α := α)
      [headWidth, rowCount] ←
    Ops.Ref.cast (m := m) (α := α)
        (by rw [Shape.eraseAxes_selectBatch, List.append_nil]; rfl) <$>
      Ops.apply (m := m) (α := α)
        (.gather (Shape.selectDims [headWidth + 1, rowCount]
            ⟨0, Shape.AxisInBounds.proof⟩)
          (Shape.selectBatch [headWidth + 1, rowCount]
            ⟨0, Shape.AxisInBounds.proof⟩ headWidth)
          (.select [headWidth + 1, rowCount] ⟨0, Shape.AxisInBounds.proof⟩
            headWidth))
        (paddedInput, Ops.dataConst (m := m) (α := α)
          (TorchLean.Tensor.map (fun tuple => tuple ⟨0, Nat.one_pos⟩)
            (TorchLean.Tensor.selectIndices (s := [headWidth + 1, rowCount])
              ⟨0, Shape.AxisInBounds.proof⟩ pairIndices)), ())

  let pairedInput ←
    Ops.apply (m := m) (α := α)
        (.permute (s := [headWidth, rowCount])
          (Shape.adjacentSwap [headWidth, rowCount] 0)
          (Shape.swapAdjacentAtDepth [headWidth, rowCount] 0) (by tensor_shape))
        (permutedInput, ())

  -- Sign pattern of the pair rotation: even outputs get a negation, which makes the zero
  -- partner of an unpaired last feature `-0`.
  let signValues : Tensor α [headWidth] :=
    TorchLean.Tensor.ofFn (fun (j : Fin headWidth) =>
      if j.val % 2 = 0 then (-1 : α) else (1 : α))
  let sign ←
    Ops.const (m := m) (α := α) (s := [headWidth]) signValues

  let flatRotated ←
    functional.mul (m := m) (α := α) pairedInput sign

  let rotatedInput ←
    Ops.apply (m := m) (α := α)
        (.reshape (s := flatShape) (t := xShape) (by
        simp [xShape, flatShape, rowCount, Shape.size_append,
            Nat.mul_assoc])) (flatRotated, ())

  -- Apply RoPE with cosine and sine tables broadcast over `batchShape`. The broadcast
  -- proof is written out by hand because instance search for `BroadcastTo` cannot see
  -- past the let-bound shapes in this closure.
  let cosFull ←
    Ops.apply (m := m) (α := α)
        (.broadcast (s := angleShape) (t := xShape)
          (Shape.canBroadcastTo_concat_right batchShape angleShape).dims
          (Shape.canBroadcastTo_concat_right batchShape angleShape).broadcastDims)
        (cos, ())
  let sinFull ←
    Ops.apply (m := m) (α := α)
        (.broadcast (s := angleShape) (t := xShape)
          (Shape.canBroadcastTo_concat_right batchShape angleShape).dims
          (Shape.canBroadcastTo_concat_right batchShape angleShape).broadcastDims)
        (sin, ())
  let xCos ←
    Ops.apply (m := m) (α := α) (.mul (s := xShape))
        (x, cosFull, ())
  let rotSin ←
    Ops.apply (m := m) (α := α) (.mul (s := xShape))
        (rotatedInput, sinFull, ())
  Ops.apply (m := m) (α := α) (.add (s := xShape))
      (xCos, rotSin, ())

end nn.Layer.RoPE
end TorchLean
