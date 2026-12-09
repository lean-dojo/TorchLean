/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay
import TorchLean.Tensor.LinearAlgebra.Matrix

/-!
# Native softmax pullback for `roundoff`

`Softmax.vecBackward` replays the centered contraction of the softmax pullback over exact
rationals when an ordinary output loses range. At native `Float32` weights, upstream values and
anchor of finite import, a replayed coordinate of finite import is the centered contraction of the
imports rounded once to binary32 (`toReal_ofFloat32_replayVecBackward`), so it imports within half
a unit in the last place of that contraction (`abs_ofFloat32_replayVecBackward_sub_le` and
`abs_ofFloat32_replayVecBackward_ofFn_sub_le`, the native forms of the configured
`abs_replayVecBackward_sub_le` and `abs_replayVecBackward_ofFn_sub_le`).

The ordinary pullback reads the weights again inside its mean, as a loop over their coordinates.
`roundoff` looks a native read up with its coordinate as written, since the import `ofFloat32` ends
in its rounding mode rather than its value, so the absolute bound of the native weights
`abs_ofFloat32_normalizeWeights_sub_le`, stated at a pair `(i, ())`, does not apply to a loop's
variable; `abs_ofFloat32_normalizeWeights_get_sub_le` states it at any coordinate. Together they
read the native value of `Tensor.softmaxBackward` and the native pullbacks of `Op.maskedSoftmax`
and, with the restatement of `Rules/ImportedReads.lean` for the vector pullback of a fiber,
`Op.softmax`, up to the host contract of `Float32.exp`.

`TorchLean/Verify/Coverage/TensorComposites/Softmax.lean`,
`TorchLean/Verify/Coverage/Indexing/Masking.lean` and
`TorchLean/Verify/Coverage/Layers/Softmax.lean`, the coverage modules of these routes, import this
module privately, so that the modules that import them neither load nor apply these rules.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Tensor TorchLean.Numeric
open ExecFloat.Binary (toReal isFinite ofFloat32)

/-- At native weights of finite import the replay forms the centered contraction exactly in the
rationals of the weights and the upstream coefficients. -/
private theorem vecBackwardCoefficients?_eq_float32 {_ : Storage Float32} {n : Nat}
    (weights : Tensor Float32 [n]) (upstream : Fin n → ℚ) (origin : ℚ)
    (hweights : ∀ i, isFinite (ofFloat32 (weights.getScalar i) : Binary32) = true) :
    Softmax.vecBackwardCoefficients? weights
        (fun i => some (.scalar (upstream i))) (some (.scalar origin)) =
      some fun i => some (.scalar ((Model.toRat? (HostFloat.toModel (weights.getScalar i))).getD 0 *
        ((upstream i - origin) - ∑ j, (upstream j - origin) *
          (Model.toRat? (HostFloat.toModel (weights.getScalar j))).getD 0))) := by
  have zeroRat : (Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0 = 0 := by
    have h : (((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0 : ℚ) : ℝ) = 0 := by
      rw [cast_toRat_hostToModel_float32, ofFloat32_zero, ExecFloat.Binary.toReal_zero]
    exact_mod_cast h
  have zero := native_encode_of_isFinite_float32 (x := 0)
    (by rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero)
  have total (indices : List (Fin n)) (start : ℚ) :
      indices.foldl (fun accumulated i => do
        let total ← accumulated
        let weight ← QuotientArithmetic.encode (weights.getScalar i)
        let gradient ← some (Coefficients.scalar (upstream i))
        pure (CoefficientTree.add total (CoefficientTree.mul
          (CoefficientTree.sub gradient (.scalar origin)) weight))) (some (.scalar start)) =
        some (.scalar (start + (indices.map fun j => (upstream j - origin) *
          (Model.toRat? (HostFloat.toModel (weights.getScalar j))).getD 0).sum)) := by
    induction indices generalizing start with
    | nil => simp
    | cons i indices ih =>
        simp only [List.foldl_cons, List.map_cons, List.sum_cons,
          native_encode_of_isFinite_float32 (hweights i)]
        exact (ih _).trans (by rw [add_assoc])
  unfold Softmax.vecBackwardCoefficients?
  dsimp only
  simp only [Option.bind_eq_bind, Option.bind_some, zero, zeroRat]
  refine (congrArg (Option.bind · _) (total _ 0)).trans ?_
  rw [zero_add, Option.bind_some, Option.pure_def]
  congr 1
  funext i
  simp [native_encode_of_isFinite_float32 (hweights i), CoefficientTree.mul,
    CoefficientTree.sub, Fin.sum_univ_def]

/-- At native entries of finite import, a replayed pullback coordinate of finite import imports as
the centered contraction of the imports rounded once to binary32. -/
private theorem toReal_ofFloat32_replayVecBackward {_ : Storage Float32} {n : Nat}
    (weights ordinary : Tensor Float32 [n]) (flags : Nat) (gradient : Fin n → Float32)
    (anchor : Float32)
    (hweights : ∀ j, isFinite (ofFloat32 (weights.getScalar j) : Binary32) = true)
    (hgradient : ∀ j, isFinite (ofFloat32 (gradient j) : Binary32) = true)
    (hanchor : isFinite (ofFloat32 anchor : Binary32) = true) (i : Fin n)
    (hresult : isFinite (ofFloat32 (((Softmax.replayVecBackward? weights ordinary flags
      (fun j => QuotientArithmetic.encode (gradient j))
      (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) : Binary32) = true) :
    toReal (ofFloat32 (((Softmax.replayVecBackward? weights ordinary flags
        (fun j => QuotientArithmetic.encode (gradient j))
        (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) : Binary32) =
      Model.roundAt FloatFormat.binary32 (toReal (ofFloat32 (weights.getScalar i) : Binary32) *
        ((toReal (ofFloat32 (gradient i) : Binary32) - toReal (ofFloat32 anchor : Binary32)) -
          ∑ j, (toReal (ofFloat32 (gradient j) : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) *
            toReal (ofFloat32 (weights.getScalar j) : Binary32))) := by
  simp only [native_encode_of_isFinite_float32 (hgradient _),
    native_encode_of_isFinite_float32 hanchor] at hresult ⊢
  unfold Softmax.replayVecBackward? at hresult ⊢
  dsimp only at hresult ⊢
  rw [vecBackwardCoefficients?_eq_float32 weights _ _ hweights] at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some, Option.pure_def, Option.getD_some,
    getScalar_ofFn] at hresult ⊢
  erw [native_decode_float32] at hresult ⊢
  have merge (flags : Nat) (original repaired : Float32) :
      QuotientArithmetic.merge flags original repaired = repaired := rfl
  simp only [Option.getD_some, CoefficientTree.primal, merge] at hresult ⊢
  refine (toReal_replaySelect_float32 _ _ hresult).trans
    (congrArg (Model.roundAt FloatFormat.binary32) ?_)
  simp only [Rat.cast_mul, Rat.cast_sub, Rat.cast_sum, cast_toRat_hostToModel_float32]

/-- Absolute form of the native pullback replay, with the contraction written as a tensor sum, which
the absolute analysis of `roundoff` reads as a fold of the stored weights and upstream values. -/
@[roundoff_rule]
theorem abs_ofFloat32_replayVecBackward_sub_le {_ : Storage Float32} {n : Nat}
    (weights ordinary gradient : Tensor Float32 [n]) (flags : Nat) (anchor : Float32)
    (hweights : ∀ j, isFinite (ofFloat32 (weights.getScalar j) : Binary32) = true)
    (hgradient : ∀ j, isFinite (ofFloat32 (gradient.getScalar j) : Binary32) = true)
    (hanchor : isFinite (ofFloat32 anchor : Binary32) = true) (i : Fin n)
    (hresult : isFinite (ofFloat32 (((Softmax.replayVecBackward? weights ordinary flags
      (fun j => QuotientArithmetic.encode (gradient.getScalar j))
      (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) : Binary32) = true) :
    |toReal (ofFloat32 (((Softmax.replayVecBackward? weights ordinary flags
        (fun j => QuotientArithmetic.encode (gradient.getScalar j))
        (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) : Binary32) -
      toReal (ofFloat32 (weights.getScalar i) : Binary32) *
        ((toReal (ofFloat32 (gradient.getScalar i) : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) -
          Tensor.sum (zipWith (fun upstream weight => (toReal (ofFloat32 upstream : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) * toReal (ofFloat32 weight : Binary32))
              gradient weights))| ≤
      Model.halfUlpAt FloatFormat.binary32 (toReal (ofFloat32 (weights.getScalar i) : Binary32) *
        ((toReal (ofFloat32 (gradient.getScalar i) : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) -
          Tensor.sum (zipWith (fun upstream weight => (toReal (ofFloat32 upstream : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) * toReal (ofFloat32 weight : Binary32))
              gradient weights))) := by
  simp only [Tensor.sum_vector, getScalar_zipWith]
  rw [toReal_ofFloat32_replayVecBackward weights ordinary flags gradient.getScalar anchor hweights
    hgradient hanchor i hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- Native pullback replay for upstream values given coordinate by coordinate, such as the reads of
one row of a larger tensor. For a stored vector, the absolute analysis tries
`abs_ofFloat32_replayVecBackward_sub_le` first. -/
@[roundoff_rule]
theorem abs_ofFloat32_replayVecBackward_ofFn_sub_le {_ : Storage Float32} {n : Nat}
    (weights ordinary : Tensor Float32 [n]) (flags : Nat) (gradient : Fin n → Float32)
    (anchor : Float32)
    (hweights : ∀ j, isFinite (ofFloat32 (weights.getScalar j) : Binary32) = true)
    (hgradient : ∀ j, isFinite (ofFloat32 (gradient j) : Binary32) = true)
    (hanchor : isFinite (ofFloat32 anchor : Binary32) = true) (i : Fin n)
    (hresult : isFinite (ofFloat32 (((Softmax.replayVecBackward? weights ordinary flags
      (fun j => QuotientArithmetic.encode (gradient j))
      (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) : Binary32) = true) :
    |toReal (ofFloat32 (((Softmax.replayVecBackward? weights ordinary flags
        (fun j => QuotientArithmetic.encode (gradient j))
        (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) : Binary32) -
      toReal (ofFloat32 (weights.getScalar i) : Binary32) *
        ((toReal (ofFloat32 (gradient i) : Binary32) - toReal (ofFloat32 anchor : Binary32)) -
          Tensor.sum (zipWith (fun upstream weight => (toReal (ofFloat32 upstream : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) * toReal (ofFloat32 weight : Binary32))
              (Tensor.ofFn gradient) weights))| ≤
      Model.halfUlpAt FloatFormat.binary32 (toReal (ofFloat32 (weights.getScalar i) : Binary32) *
        ((toReal (ofFloat32 (gradient i) : Binary32) - toReal (ofFloat32 anchor : Binary32)) -
          Tensor.sum (zipWith (fun upstream weight => (toReal (ofFloat32 upstream : Binary32) -
            toReal (ofFloat32 anchor : Binary32)) * toReal (ofFloat32 weight : Binary32))
              (Tensor.ofFn gradient) weights))) := by
  simp only [Tensor.sum_vector, getScalar_zipWith, getScalar_ofFn]
  rw [toReal_ofFloat32_replayVecBackward weights ordinary flags gradient anchor hweights
    hgradient hanchor i hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- `abs_ofFloat32_normalizeWeights_sub_le` at a coordinate of the vector, such as the variable of
a loop over its entries, which the absolute analysis of `roundoff` does not write as a pair
`(i, ())` behind the import `ofFloat32`. -/
@[roundoff_rule]
theorem abs_ofFloat32_normalizeWeights_get_sub_le {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < Tensor.sum
      (Tensor.map (fun v => ExecFloat.Binary.toReal (ofFloat32 v : Binary32)) values))
    (hlength : (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) < 2)
    (c : Shape.Coord [n]) :
    |ExecFloat.Binary.toReal (ofFloat32 ((Softmax.normalizeWeights values).get c) : Binary32) -
        ExecFloat.Binary.toReal (ofFloat32 (values.get c) : Binary32) /
          Tensor.sum (Tensor.map (fun v => ExecFloat.Binary.toReal (ofFloat32 v : Binary32))
            values)| ≤
      ((1 + Model.unitRoundoffAt FloatFormat.binary32) *
            (((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) - 1) /
              (2 - (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1))) +
          Model.unitRoundoffAt FloatFormat.binary32) *
        |ExecFloat.Binary.toReal (ofFloat32 (values.get c) : Binary32) /
          Tensor.sum (Tensor.map (fun v => ExecFloat.Binary.toReal (ofFloat32 v : Binary32))
            values)| +
        Model.underflowErrorAt FloatFormat.binary32 := by
  have h := abs_ofFloat32_normalizeWeights_sub_le values hfinite hnonneg htotal hlength c.1
  rw [getScalar_eq_apply, getScalar_eq_apply] at h
  exact h

end TorchLean.Roundoff
