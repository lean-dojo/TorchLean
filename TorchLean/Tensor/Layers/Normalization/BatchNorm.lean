/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Normalization.LayerNorm
public import Mathlib.GroupTheory.Perm.Fin

/-!
# Batch normalization derivatives

The JVP and VJP of channel-first batch normalization with batch statistics, `Tensor.batchNorm x 0
gamma beta .batch epsilon` for `x : Tensor α ([channels] ++ sSpatial)`. All spatial axes are
flattened only for the reduction, so the definitions apply at every tensor rank.
`Tensor.batchNorm` (`TorchLean.Tensor.Layers.Normalization`) is the forward operator, with
batch or running statistics along any channel axis. `BatchNorm.toChannelFirst x dim` moves the
channel axis `dim` first with the other axes in their order, and `BatchNorm.ofChannelFirst dim`
moves it back, so `Op.batchNorm` applies the channel-first definitions along any axis.

Both rules are hand-derived. Over `ℝ` and with every extent positive (`Shape.IsPositive`),
`TorchLean.BatchNorm.fderiv_forwardVec_eq_jvp` (`TorchLean/NN/Norm/BatchNorm/FDeriv.lean`) proves
that `BatchNorm.jvp` is the derivative of the `.batch` forward where the spatial shape has a single
position or every channel has a nonzero sum of its variance and `epsilon`, as for every positive
`epsilon`, and
`TorchLean.BatchNorm.jvp_backward_adjoint` (`TorchLean/NN/Norm/BatchNorm.lean`) that
`BatchNorm.backward` is adjoint to it at any `epsilon`.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean
open TorchLean.Tensor
open Normalization (normalizedRows)

namespace Shape

/-- Permuting the axes of `s` by `dim.cycleRange.symm` moves axis `dim` first and keeps the order
of the other axes. -/
theorem permute_cycleRange_symm (s : Shape) (dim : Fin s.rank) :
    s.permute dim.cycleRange.symm = s.extent dim :: s.eraseIdx dim := by
  have hl : s.rank = s.length := Shape.rank_eq_length s
  have hrank : (s.eraseIdx dim).length = s.length - 1 := by
    rw [← Shape.rank_eq_length, ← Shape.rank_eq_length, rank_eraseIdx dim.isLt]
  apply List.ext_getElem?
  intro k
  rw [permute, List.getElem?_ofFn]
  have : NeZero s.rank := NeZero.of_pos (Nat.zero_lt_of_lt dim.isLt)
  rcases k with _ | k
  · rw [dite_eq_left (Nat.zero_lt_of_lt dim.isLt), List.getElem?_cons_zero]
    exact congrArg some (congrArg s.extent (Fin.cycleRange_symm_zero dim))
  · rw [List.getElem?_cons_succ, List.getElem?_eraseIdx]
    rcases Nat.lt_or_ge (k + 1) s.rank with hk | hk
    · rw [dite_eq_left hk]
      by_cases hkd : k < dim.val
      · have h1 : dim.cycleRange.symm ⟨k + 1, hk⟩ = ⟨k, by omega⟩ := by
          rw [Equiv.symm_apply_eq, Fin.cycleRange_of_lt (Fin.lt_def.mpr hkd)]
          apply Fin.ext
          rw [Fin.val_add, Fin.val_one', Nat.add_mod_mod, Nat.mod_eq_of_lt hk]
        rw [h1, ite_eq_left hkd, List.getElem?_eq_getElem (by omega)]
        rfl
      · have h1 : dim.cycleRange.symm ⟨k + 1, hk⟩ = ⟨k + 1, hk⟩ := by
          rw [Equiv.symm_apply_eq, Fin.cycleRange_of_gt (Fin.lt_def.mpr (by simp; omega))]
        rw [h1, ite_eq_right hkd, List.getElem?_eq_getElem (by omega)]
        rfl
    · rw [dite_eq_right (by omega), ite_eq_right (by omega : ¬k < dim.val)]
      exact (List.getElem?_eq_none (by omega)).symm

end Shape

namespace BatchNorm

variable {α : Type} [Storage α] {s : Shape}

/-- `x` with its channel axis `dim` moved first and the other axes in their order, the layout of
`BatchNorm.jvp` and `BatchNorm.backward`. -/
def toChannelFirst (x : Tensor α s) (dim : Fin s.rank) :
    Tensor α (s.extent dim :: s.eraseIdx dim) :=
  Tensor.permute x dim.cycleRange.symm _ (Shape.permute_cycleRange_symm s dim).symm

/-- The channel-first `y` with its first axis moved back to `dim`, which undoes
`toChannelFirst`. -/
def ofChannelFirst (dim : Fin s.rank) (y : Tensor α (s.extent dim :: s.eraseIdx dim)) :
    Tensor α s :=
  Tensor.permute y (s.unpermute dim.cycleRange.symm (Shape.permute_cycleRange_symm s dim).symm) s
    (s.permute_unpermute _ _).symm

end BatchNorm

variable {α : Type} [Storage α] [Context α] [DecidableRel ((· > ·) : α → α → Prop)]

namespace BatchNorm

/-- Tangent of affine batch normalization on a `[channels, positions]` matrix, given the forward's
normalized input `xHat` and inverse standard deviation `invStd` per channel: the row differential
of the tangent (`Normalization.rowDifferential`), scaled per channel, plus the affine tangents. -/
def normalizedJVP
    {channels positions : Nat}
    (tangent xHat : Tensor α [channels, positions])
    (invStd gamma dgamma dbeta : Tensor α [channels]) :
    Tensor α [channels, positions] :=
  let shape : Shape := [channels, positions]
  let normalizedTangent := Normalization.rowDifferential tangent xHat invStd
  ((normalizedTangent * (Tensor.broadcast (s := shape.eraseIdx 1) gamma shape _
        (shape.eraseIdx_broadcastDims 1))) +
      (xHat * (Tensor.broadcast (s := shape.eraseIdx 1) dgamma shape _
        (shape.eraseIdx_broadcastDims 1)))) +
    (Tensor.broadcast (s := shape.eraseIdx 1) dbeta shape _
        (shape.eraseIdx_broadcastDims 1))

/-- Reverse rule adjoint to `normalizedJVP`, including affine-parameter gradients. -/
def normalizedBackward
    {channels positions : Nat}
    (gradOutput xHat : Tensor α [channels, positions])
    (invStd gamma : Tensor α [channels]) :
    Tensor α [channels, positions] ×
      Tensor α [channels] × Tensor α [channels] :=
  let shape : Shape := [channels, positions]
  let gradGammaScaled := gradOutput *
      (Tensor.broadcast (s := shape.eraseIdx 1) gamma shape _
        (shape.eraseIdx_broadcastDims 1))
  let gradInput := Normalization.rowDifferential gradGammaScaled xHat invStd
  let gradGamma := castShape (reduce .sum (gradOutput * xHat) [⟨1, Nat.one_lt_two⟩] false)
      (Shape.reduce_singleton _ _)
  let gradBeta := castShape (reduce .sum gradOutput [⟨1, Nat.one_lt_two⟩] false)
      (Shape.reduce_singleton _ _)
  (gradInput, gradGamma, gradBeta)

end BatchNorm

/--
Forward-mode JVP of `Tensor.batchNorm` along the leading channel axis with batch statistics.

With batch statistics each channel has one mean and variance over all its spatial positions, so
the input tangent goes through the row differential of LayerNorm
(`Normalization.rowDifferential`), with each mean over the flattened spatial shape of a channel:

`dxhat = inv_std * (dx - mean(dx) - xhat * mean(dx*xhat))`.

Affine tangents contribute `xhat * dgamma + dbeta` channel-wise. The normalized input and inverse
standard deviations are the forward's (`normalizedRows` with `recenter` false), with the statistics
summed in `order`. The sums of the tangents are left folds.
-/
def BatchNorm.jvp
  {channels : Nat} {sSpatial : Shape}
  (x tangent : Tensor α (channels :: sSpatial))
  (gamma dgamma _beta dbeta : Tensor α [channels])
  (epsilon : α := normalizationEpsilon) (order : ReduceOrder := .leftFold) :
  Tensor α (channels :: sSpatial) :=
  let spatialSize := Shape.size sSpatial
  let sFlat : Shape := [channels, spatialSize]
  have hReshape : Shape.size (channels :: sSpatial) = Shape.size sFlat := by
    simp [sFlat, spatialSize]
  let xFlat : Tensor α sFlat := Tensor.reshape x _ hReshape
  let tangentFlat : Tensor α sFlat := Tensor.reshape tangent _ hReshape
  let normalized :=
    normalizedRows (rows := channels) (cols := spatialSize) xFlat epsilon false order
  let yFlat := BatchNorm.normalizedJVP tangentFlat normalized.1 normalized.2 gamma dgamma dbeta
  Tensor.reshape yFlat _ hReshape.symm

/--
Backward/VJP of `Tensor.batchNorm` along the leading channel axis with batch statistics.

Statistics and affine-parameter gradients are reduced over every spatial axis, independently for
each channel, the statistics in `order` and the gradients in the left fold.
-/
def BatchNorm.backward
  {channels : Nat} {sSpatial : Shape}
  (x : Tensor α (channels :: sSpatial))
  (gamma : Tensor α [channels])
  (gradOutput : Tensor α (channels :: sSpatial))
  (epsilon : α := normalizationEpsilon) (order : ReduceOrder := .leftFold) :
  Normalization.Gradients α (channels :: sSpatial) [channels] :=
  let spatialSize := Shape.size sSpatial
  let sFlat : Shape := [channels, spatialSize]
  have hReshape : Shape.size (channels :: sSpatial) = Shape.size sFlat := by
    simp [sFlat, spatialSize]
  let xFlat : Tensor α sFlat := Tensor.reshape x _ hReshape
  let gradFlat : Tensor α sFlat := Tensor.reshape gradOutput _ hReshape
  let normalized :=
    normalizedRows (rows := channels) (cols := spatialSize) xFlat epsilon false order
  let (flatInputGradient, scaleGradient, biasGradient) :=
    BatchNorm.normalizedBackward gradFlat normalized.1 normalized.2 gamma
  { input := Tensor.reshape flatInputGradient _ hReshape.symm
    scale := scaleGradient
    bias := biasGradient }

end TorchLean
