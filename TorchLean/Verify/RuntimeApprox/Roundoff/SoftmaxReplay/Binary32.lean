/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay

/-!
# Softmax replay in binary32

Binary32 inputs on which softmax and its pullback take their replay branches, with the values the
kernel computes there. At each of these inputs `normalizeWeights_getScalar` allows both the
ordinary quotient and the exact weight rounded once; the theorems here say which one softmax
returns.

* `absorbed_replay`: the ordinary sum `1 + 2^-25 + 2^-25` is finite and stalls at one, and the
  ordinary first quotient is one. Normalization replays and returns `1 - 2^-24`.
* `overflowing_replay`: the ordinary sum of two largest finite values overflows and its quotients
  vanish. Normalization replays and returns one half twice.
* `logits_replay`: at the logits `[9, -9, -9]` of Barron, Gnanapragasam and Tschannen, the sum
  `1 + 2 exp (-18)` of the exponentials shifted by the pivot stalls at one, so softmax replays. The
  first weight is the largest binary32 value below one, and the others keep their exponentials.
* `logits_vecBackward_ordinary`: the softmax pullback of a one-hot upstream at these logits keeps
  its ordinary result.
* `extremes_replay`: at equal weights, centering the upstream `[M, -M]` at its first value
  overflows, where `M` is the largest finite value. The pullback replays and returns `M / 2` and
  `-M / 2`.
-/

public section

namespace TorchLean.Roundoff.SoftmaxReplay

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Tensor

/-- The largest finite binary32 value, `(2^24 - 1) * 2^104`. -/
theorem toRat?_maxFinite :
    ExecFloat.Binary.toRat? (ExecFloat.Binary.maxFinite : Binary32) = some (16777215 * 2 ^ 104) ∧
      Model.toRat? (Model.posMaxFinite (ExecFloat.Binary.descriptor 8 23)) =
        some (16777215 * 2 ^ 104) := by
  decide +kernel

/-! ## A stalled sum -/

/-- One, then two weights that binary32 addition to one absorbs. -/
def absorbed : Tensor Binary32 [3] :=
  Tensor.ofFn fun i => if i = 0 then 1 else ExecFloat.Binary.ofRat (1 / 2 ^ 25)

/-- The ordinary sum is finite and stalls at one, so its quotients would return the stored weights.
Normalization rounds the exact weights `1 / (1 + 2^-24)` and `2^-25 / (1 + 2^-24)` instead. -/
theorem absorbed_replay :
    ExecFloat.Binary.toRat? (Tensor.sum absorbed) = some 1 ∧
      ExecFloat.Binary.toRat? (absorbed.getScalar 0 / Tensor.sum absorbed) = some 1 ∧
      ExecFloat.Binary.toRat? ((Softmax.normalizeWeights absorbed).getScalar 0) =
        some (16777215 / 2 ^ 24) ∧
      ExecFloat.Binary.toRat? ((Softmax.normalizeWeights absorbed).getScalar 1) =
        some (16777215 / 2 ^ 49) := by
  decide +kernel

/-! ## A discarded overflowing denominator -/

/-- Two largest finite values. -/
def overflowing : Tensor Binary32 [2] := Tensor.ofFn fun _ => ExecFloat.Binary.maxFinite

/-- The ordinary sum overflows and its quotients vanish. Normalization returns one half twice. -/
theorem overflowing_replay :
    ExecFloat.Binary.toRat? (Tensor.sum overflowing) = none ∧
      ExecFloat.Binary.toRat? (overflowing.getScalar 0 / Tensor.sum overflowing) = some 0 ∧
      ExecFloat.Binary.toRat? ((Softmax.normalizeWeights overflowing).getScalar 0) =
        some (1 / 2) ∧
      ExecFloat.Binary.toRat? ((Softmax.normalizeWeights overflowing).getScalar 1) =
        some (1 / 2) := by
  decide +kernel

/-! ## Logits of a confident prediction -/

/-- Logits `[9, -9, -9]`. -/
def logits : Tensor Binary32 [3] := Tensor.ofFn fun i => if i = 0 then 9 else -9

/-- The sum `1 + 2 exp (-18)` of the exponentials shifted by the pivot, the first entry, stalls at
one, so softmax replays: the first weight is the largest binary32 value below one, and the others
keep their exponentials. -/
theorem logits_replay :
    ExecFloat.Binary.toRat? (Tensor.sum (Softmax.shiftedExp logits none 0)) = some 1 ∧
      ExecFloat.Binary.toRat? ((Softmax.vec logits).getScalar 0) =
        some (16777215 / 2 ^ 24) ∧
      ExecFloat.Binary.toRat? ((Softmax.vec logits).getScalar 1) =
        ExecFloat.Binary.toRat? ((Softmax.shiftedExp logits none 0).getScalar 1) := by
  decide +kernel

/-- The one-hot upstream of class `0`. -/
def target : Tensor Binary32 [3] := Tensor.ofFn fun i => if i = 0 then 1 else 0

/-- Against the one-hot upstream, no ordinary pullback coordinate is flagged, so the softmax VJP
keeps its ordinary result. -/
theorem logits_vecBackward_ordinary :
    let weights := Softmax.vec logits
    Softmax.vecBackward weights target (target.getScalar 0) =
      weights * ((target - Tensor.full _ (target.getScalar 0)) -
        (Tensor.full _ (Tensor.sum ((target - Tensor.full _ (target.getScalar 0)) *
            weights)))) := by
  decide +kernel

/-! ## An overflowing centered upstream -/

/-- Equal weights. -/
def halves : Tensor Binary32 [2] := Tensor.ofFn fun _ => ExecFloat.Binary.ofRat (1 / 2)

/-- The largest finite value and its negation. -/
def extremes : Tensor Binary32 [2] :=
  Tensor.ofFn fun i => if i = 0 then ExecFloat.Binary.maxFinite else ExecFloat.Binary.maxFinite true

/-- Centering at the first upstream value overflows, so the ordinary pullback is not finite.
The replay returns the exact VJP, half the largest finite value with either sign. -/
theorem extremes_replay :
    let centered := extremes - Tensor.full _ (extremes.getScalar 0)
    let ordinary := halves *
      (centered - Tensor.full _ (Tensor.sum (centered * halves)))
    let pullback := Softmax.vecBackward halves extremes (extremes.getScalar 0)
    ExecFloat.Binary.isFinite (ordinary.getScalar 0) = false ∧
      ExecFloat.Binary.toRat? (pullback.getScalar 0) = some (16777215 * 2 ^ 103) ∧
      ExecFloat.Binary.toRat? (pullback.getScalar 1) = some (-(16777215 * 2 ^ 103)) := by
  decide +kernel

end TorchLean.Roundoff.SoftmaxReplay
