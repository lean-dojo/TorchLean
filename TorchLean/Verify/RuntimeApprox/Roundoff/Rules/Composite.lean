/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Statistics
public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Layers.MoE
public import TorchLean.Tensor.Layers.Normalization
public import TorchLean.Tensor.Layers.Softmax
public import TorchLean.Tensor.NF
public import TorchLean.Verify.Floats.Rounded
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Rational
import TorchLean.Tensor.List

/-!
# Composites along any axes for `roundoff`

This module registers the read lemmas of the general composites. Softmax (with and without a mask),
log-softmax along any axis, their JVP and VJPs, the log-probabilities of cross-entropy and the top-k
routing mask are read as their vector kernels on the fiber through the coordinate, with
`roundoff_read`, so they unfold where the shape is literal. Log-sum-exp, the cosine loss and its
gradient, the two-pass variance and the variance over any axes are read with `roundoff_rule` as
their computations on the fiber of the output coordinate. An entry of an attention projection
`MultiheadAttention.project` is read as the affine map on one row of its input
(`TorchLean.MultiheadAttention.project_apply`), so a row of the reshaped heads is read by the
reshape's law at the input's own shape. `Context.rescale old x f` of a finite `old` is
`old` (`isFinite_rescale`, `abs_toReal_rescale_sub_le`, `mixedError_toReal_rescale`), so the
variance and the inner sum of the two-level cross-entropy normalizer have the bounds of their
unscaled values where those are finite. An entry of `Tensor.orFinite x fallback` or of
`Tensor.orFiniteWhere key x fallback` is read as `Context.orFinite` of the entries
(`TorchLean.Tensor.orFinite_apply`, `TorchLean.Tensor.orFiniteWhere_apply`), which is its first
value where that is finite (`isFinite_orFinite`, `abs_toReal_orFinite_sub_le`,
`mixedError_toReal_orFinite`, and `toReal_ofFloat32_orFinite` and `isFinite_ofFloat32_orFinite`
for native binary32), so layer, batch and group normalization have the bounds of their computation
on the unscaled input where it is finite. A rounded real is always finite (`NF.isFinite_eq_true`),
so over the rounded reals both are their first value (`val_rescale_rounded`,
`val_orFinite_rounded`), as are the Poisson term and slope and cross-entropy.

Layer and batch normalization unfold into broadcasts, sums and variances over their axes. Their
detached scale `Tensor.normalizationScale` has rules of its own: the largest magnitude of finite
entries is exact, so the scale is off by at most the largest error among its centered entries and
`sqrt |regularizer|` (`abs_toReal_normalizationScale_sub_le`, and
`mixedError_toReal_normalizationScale` in mixed analysis). We read a statistic over the axes that is
broadcast back along the kept axes at its reduced shape, where the read law of its producer applies
(`TorchLean.Tensor.broadcast_eraseAxes_apply`, which `reducedStatistics` tries before the general
broadcast read). At a point of the fiber of an output coordinate `o`, it is read at `o`
(`TorchLean.Shape.ofFun_get_reduceSource_keptAxis`). Inside a sum along one axis, a statistic
broadcast back along that axis is read at `(e (e.symm (i, c))).2` for
`e = Shape.Coord.axisEquiv axis`, as in `Normalization.normalizedRows` (the JVP and backward kernels
of layer and batch normalization). We register Mathlib's `Equiv.apply_symm_apply`, so the statistic
is read at `c`. The scale of `Normalization.normalizedRows` is cast to the shape of the rows, and we
read it at the coordinate of the reduced shape with the same indices
(`TorchLean.Tensor.castShape_normalizationScale_apply`, which `reducedStatistics` tries before the
general cast read), where the scale rules apply. Group normalization is
`Normalization.normalizedFibers` on its grouped view, as batch normalization is on its channels, so
the same reads apply. The largest magnitude in the scale of RMS normalization is exact on finite
entries (`toReal_maxAbs`) and on rounded reals (`val_maxAbs_rounded`).
-/

public section

attribute [roundoff_read]
  TorchLean.Tensor.softmax_apply
  TorchLean.Tensor.softmax_online_apply
  TorchLean.MoE.topkMask_apply
  TorchLean.Tensor.softmaxBackward_apply
  TorchLean.Tensor.maskedSoftmaxBackward_apply
  TorchLean.Tensor.logSoftmax_apply
  TorchLean.Tensor.logSoftmaxJVP_apply
  TorchLean.Tensor.logSoftmaxBackward_apply
  TorchLean.Tensor.orFinite_apply
  TorchLean.Tensor.orFiniteWhere_apply

attribute [roundoff_rule]
  TorchLean.Tensor.logsumexp_apply
  TorchLean.Tensor.cosineLoss_apply
  TorchLean.Tensor.cosineLossBackward_apply
  TorchLean.Tensor.var_unscaled_apply
  TorchLean.Tensor.var_apply
  TorchLean.MultiheadAttention.project_apply

namespace TorchLean.Shape

/-- The indices of `s.reduceSource dims false o r` along the axes kept by the reduction, as a
coordinate of the reduced shape, are `o`. -/
theorem ofFun_get_reduceSource_keptAxis {s : Shape} (dims : List (Fin s.rank))
    (o : (s.reduce dims false).Coord) (r : (s.selectAxes dims).Coord) :
    (Coord.ofFun (s := s.reduce dims false) fun i =>
      Fin.cast (s.extent_keptAxis dims i).symm
        (Coord.get (s.reduceSource dims false o r) (s.keptAxis dims i))) = o := by
  have key : (Coord.ofFun (s := s.eraseAxes dims) fun i =>
      Fin.cast (s.extent_keptAxis dims i).symm
        (Coord.get (s.reduceSource dims false o r) (s.keptAxis dims i))) = o := by
    apply Coord.ext_index
    intro k hk
    have hlen : k < (s.otherAxes dims).length := by
      simpa [eraseAxes, rank_eq_length] using hk
    have hnot : (s.otherAxes dims)[k] ∉ dims := mem_otherAxes.mp (List.getElem_mem hlen)
    rw [Coord.index_ofFun, dite_eq_left hk, Fin.val_cast, Coord.val_get, index_reduceSource,
      dite_eq_left (Fin.isLt _)]
    simp only [keptAxis, Fin.eta, hnot, ↓reduceIte, keptIndex, Bool.cond_false,
      (s.nodup_otherAxes dims).idxOf_getElem k hlen]
    rfl
  exact key

end TorchLean.Shape

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s : Shape}

/-- A tensor `t` of the shape `s.reduce dims false` broadcast back to `s` along the kept axes reads
at `c` the entry of `t`, at that shape, at the indices of `c` along those axes. -/
theorem broadcast_eraseAxes_apply (dims : List (Fin s.rank)) (t : Tensor α (s.reduce dims false))
    (c : s.Coord) :
    broadcast (s := s.eraseAxes dims) t s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims) c =
      Tensor.get (s := s.reduce dims false) t
        (Shape.Coord.ofFun (s := s.reduce dims false) fun i =>
          Fin.cast (s.extent_keptAxis dims i).symm (Shape.Coord.get c (s.keptAxis dims i))) :=
  broadcast_apply_of_extent_eq t (s.keptAxis dims) (s.broadcastDims_eraseAxes dims)
    (s.extent_keptAxis dims) c

/-- A normalization scale cast to the shape `t` reads at `c` the scale at the coordinate of the
reduced shape with the indices of `c`. -/
theorem castShape_normalizationScale_apply [Context α] (centered : Tensor α s)
    (dims : List (Fin s.rank)) (regularizer : Tensor α (s.reduce dims false)) {t : Shape}
    (q : s.reduce dims false = t) (c : t.Coord) :
    castShape (normalizationScale centered dims regularizer) q c =
      normalizationScale centered dims regularizer (Shape.Coord.reindexEq q.symm c) :=
  castShape_apply_reindex _ q c

end TorchLean.Tensor

attribute [roundoff_rule] TorchLean.Shape.ofFun_get_reduceSource_keptAxis Equiv.apply_symm_apply

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics TorchLean
open ExecFloat.Binary (toModel toReal isFinite)

/-- Two left folds of `max` from starts within `c` of each other stay within the left fold of `max`
over the entrywise distance bounds `e`, from `c`. -/
private theorem abs_foldl_max_sub_le {ι : Type} (u v e : ι → ℝ) (h : ∀ i, |u i - v i| ≤ e i) :
    ∀ (l : List ι) (a b c : ℝ), |a - b| ≤ c →
      |l.foldl (fun m i => max m (u i)) a - l.foldl (fun m i => max m (v i)) b| ≤
        l.foldl (fun m i => max m (e i)) c
  | [], _, _, _, hc => hc
  | i :: l, a, b, c, hc => abs_foldl_max_sub_le u v e h l (max a (u i)) (max b (v i))
      (max c (e i)) ((abs_max_sub_max_le_max a (u i) b (v i)).trans (max_le_max hc (h i)))

/-- Left folds of `max` over entries with mixed errors against nonnegative exact entries, from a
start with a mixed error against a nonnegative exact start, have as mixed error the left folds of
`max` over the relative and the absolute errors. -/
private theorem mixedError_foldl_max {ι : Type} {u v r a : ι → ℝ}
    (h : ∀ i, MixedError (u i) (v i) (r i) (a i)) (hv : ∀ i, 0 ≤ v i) :
    ∀ (l : List ι) (x x₀ ρ η : ℝ), MixedError x x₀ ρ η → 0 ≤ x₀ →
      MixedError (l.foldl (fun m i => max m (u i)) x) (l.foldl (fun m i => max m (v i)) x₀)
        (l.foldl (fun m i => max m (r i)) ρ) (l.foldl (fun m i => max m (a i)) η)
  | [], _, _, _, _, hx, _ => hx
  | i :: l, _, _, _, _, hx, hx₀ => mixedError_foldl_max h hv l _ _ _ _
      (hx.max_of_nonneg (h i) hx₀ (hv i)) (le_max_of_le_left hx₀)

section Scale

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- With finite centered entries on the fiber of `o` and a finite `sqrt |regularizer|` there, in a
format with signed zeros, the normalization scale at `o` is finite and its real value is the
maximum of the left fold of `max` over the absolute real entries from `0` and the real root. -/
private theorem toReal_normalizationScale [Storage Value] {s : Shape}
    (centered : Tensor Value s) (dims : List (Fin s.rank))
    (regularizer : Tensor Value (s.reduce dims false)) (o : (s.reduce dims false).Coord)
    (signedZero : format.supportsSignedZero = true)
    (finite : ∀ i, isFinite
      (centered (s.reduceSource dims false o (Shape.Coord.unlinearize i))) = true)
    (rootFinite : isFinite (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o) = true) :
    isFinite (Tensor.normalizationScale centered dims regularizer o) = true ∧
      toReal (Tensor.normalizationScale centered dims regularizer o) =
        max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
            (fun largest i => max largest
              |toReal (centered (s.reduceSource dims false o
                (Shape.Coord.unlinearize i)))|) 0)
          (toReal (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o)) := by
  have absFinite : ∀ i, isFinite (Tensor.abs centered
      (s.reduceSource dims false o (Shape.Coord.unlinearize i))) = true := by
    intro i
    simp only [Tensor.abs, Tensor.map_apply]
    exact ExecFloat.Binary.isFinite_abs (finite i)
  have absValue : ∀ i, toReal (Tensor.abs centered
      (s.reduceSource dims false o (Shape.Coord.unlinearize i))) =
        |toReal (centered (s.reduceSource dims false o
          (Shape.Coord.unlinearize i)))| := by
    intro i
    simp only [Tensor.abs, Tensor.map_apply]
    change Model.toReal (ExecFloat.Binary.toModel (ExecFloat.Binary.abs _)) =
      |Model.toReal (ExecFloat.Binary.toModel _)|
    rw [ExecFloat.Binary.toModel_abs]
    exact Model.toReal_abs_of_isFinite _ signedZero (finite i)
  have combine : ∀ largest : Value, isFinite largest = true →
      toReal largest = (List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun largest i => max largest
          |toReal (centered (s.reduceSource dims false o
            (Shape.Coord.unlinearize i)))|) 0 →
      isFinite (Context.maximum largest
          (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o)) = true ∧
        toReal (Context.maximum largest
            (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o)) =
          max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
              (fun largest i => max largest
                |toReal (centered (s.reduceSource dims false o
                  (Shape.Coord.unlinearize i)))|) 0)
            (toReal (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o)) :=
    fun largest largestFinite largestValue =>
      ⟨isFinite_maximum largestFinite rootFinite,
        (toReal_maximum largestFinite rootFinite).trans (by rw [largestValue])⟩
  have hstop : ∀ v : Value, Context.detach v = v := fun _ => rfl
  by_cases hP : ∀ d ∈ dims, 0 < s.extent d
  · simp only [Tensor.normalizationScale, dite_eq_left hP, Tensor.detach_apply,
      Tensor.maximum_apply, hstop]
    have hfold := toReal_foldl_maximum
      (fun i : Fin (Shape.size (s.selectAxes dims) - 1) => Tensor.abs centered
        (s.reduceSource dims false o
          (Shape.Coord.unlinearize ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩)))
      (List.finRange _) _ (absFinite ⟨0, Shape.size_selectAxes_pos hP⟩)
      fun _ _ => absFinite _
    refine combine _ ?_ ?_
    · rw [Tensor.reduce_max_apply]
      exact hfold.1
    · rw [Tensor.reduce_max_apply]
      refine hfold.2.trans ?_
      simp only [absValue]
      rw [TorchLean.List.foldl_finRange_of_pos (Shape.size_selectAxes_pos hP),
        max_eq_right (abs_nonneg _)]
  · simp only [Tensor.normalizationScale, dite_eq_right hP, Tensor.detach_apply,
      Tensor.maximum_apply, hstop]
    have hsize : Shape.size (s.selectAxes dims) = 0 := by
      obtain ⟨d, hd, hlt⟩ : ∃ d ∈ dims, ¬ 0 < s.extent d :=
        Classical.byContradiction fun hnone =>
          hP fun d hd => Classical.byContradiction fun hlt => hnone ⟨d, hd, hlt⟩
      rw [Shape.size_eq_prod]
      apply List.prod_eq_zero
      simp only [Shape.selectAxes, List.mem_map, Shape.mem_sortedAxes]
      exact ⟨d, hd, by omega⟩
    have hempty : (List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun largest i => max largest
          |toReal (centered (s.reduceSource dims false o
            (Shape.Coord.unlinearize i)))|) (0 : ℝ) = 0 :=
      le_antisymm (TorchLean.List.foldl_max_le_of_le _ _ le_rfl fun i _ => absurd i.isLt (by omega))
        (TorchLean.List.le_foldl_max_init _ _ 0)
    refine combine _ ?_ ?_
    · rw [Tensor.full_apply]
      exact ExecFloat.Binary.isFinite_zero
    · rw [Tensor.full_apply, hempty]
      exact ExecFloat.Binary.toReal_zero

/-- A normalization scale over finite centered entries and a finite `sqrt |regularizer|`, in a
format with signed zeros, is finite. -/
theorem isFinite_normalizationScale [Storage Value] {s : Shape}
    {centered : Tensor Value s} {dims : List (Fin s.rank)}
    {regularizer : Tensor Value (s.reduce dims false)} {o : (s.reduce dims false).Coord}
    (signedZero : format.supportsSignedZero = true)
    (finite : ∀ i, isFinite
      (centered (s.reduceSource dims false o (Shape.Coord.unlinearize i))) = true)
    (rootFinite : isFinite (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o) = true) :
    isFinite (Tensor.normalizationScale centered dims regularizer o) = true :=
  (toReal_normalizationScale centered dims regularizer o signedZero finite rootFinite).1

/-- If each finite centered entry on the fiber of `o` is within `error i` of `reference i` and the
finite `sqrt |regularizer|` at `o` is within `rootError` of `root`, then in a format with signed
zeros the normalization scale at `o` is within `max (foldl max error 0) rootError` of
`max (foldl max |reference| 0) root`. -/
theorem abs_toReal_normalizationScale_sub_le [Storage Value] {s : Shape}
    {centered : Tensor Value s} {dims : List (Fin s.rank)}
    {regularizer : Tensor Value (s.reduce dims false)} {o : (s.reduce dims false).Coord}
    {reference error : Fin (Shape.size (s.selectAxes dims)) → ℝ}
    {root rootError : ℝ} (signedZero : format.supportsSignedZero = true)
    (bound : ∀ i, |toReal (centered (s.reduceSource dims false o
      (Shape.Coord.unlinearize i))) - reference i| ≤ error i)
    (finite : ∀ i, isFinite
      (centered (s.reduceSource dims false o (Shape.Coord.unlinearize i))) = true)
    (rootBound : |toReal (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o) - root| ≤
      rootError)
    (rootFinite : isFinite (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o) = true) :
    |toReal (Tensor.normalizationScale centered dims regularizer o) -
        max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
          (fun largest i => max largest |reference i|) 0) root| ≤
      max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun largest i => max largest (error i)) 0) rootError := by
  rw [(toReal_normalizationScale centered dims regularizer o signedZero finite rootFinite).2]
  exact (abs_max_sub_max_le_max _ _ _ _).trans (max_le_max
    (abs_foldl_max_sub_le
      (fun i => |toReal (centered (s.reduceSource dims false o
        (Shape.Coord.unlinearize i)))|)
      (fun i => |reference i|) error
      (fun i => (abs_abs_sub_abs_le_abs_sub _ _).trans (bound i)) _ 0 0 0 (by simp)) rootBound)

/-- If each finite centered entry on the fiber of `o` has mixed error `relative i`, `absolute i`
against `reference i` and the finite `sqrt |regularizer|` at `o` has mixed error `rootRelative`,
`rootAbsolute` against `root ≥ 0`, then in a format with signed zeros the normalization scale at
`o` has mixed error `max (foldl max relative 0) rootRelative`, `max (foldl max absolute 0)
rootAbsolute` against `max (foldl max |reference| 0) root`. -/
theorem mixedError_toReal_normalizationScale [Storage Value] {s : Shape}
    {centered : Tensor Value s} {dims : List (Fin s.rank)}
    {regularizer : Tensor Value (s.reduce dims false)} {o : (s.reduce dims false).Coord}
    {reference relative absolute : Fin (Shape.size (s.selectAxes dims)) → ℝ}
    {root rootRelative rootAbsolute : ℝ} (signedZero : format.supportsSignedZero = true)
    (bound : ∀ i, MixedError (toReal (centered (s.reduceSource dims false o
      (Shape.Coord.unlinearize i)))) (reference i) (relative i) (absolute i))
    (finite : ∀ i, isFinite
      (centered (s.reduceSource dims false o (Shape.Coord.unlinearize i))) = true)
    (rootBound : MixedError (toReal (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o)) root
      rootRelative rootAbsolute)
    (rootFinite : isFinite (Tensor.sqrt (Tensor.abs regularizer) .clampNegative o) = true)
    (rootNonneg : 0 ≤ root) :
    MixedError (toReal (Tensor.normalizationScale centered dims regularizer o))
      (max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun largest i => max largest |reference i|) 0) root)
      (max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun largest i => max largest (relative i)) 0) rootRelative)
      (max ((List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun largest i => max largest (absolute i)) 0) rootAbsolute) := by
  rw [(toReal_normalizationScale centered dims regularizer o signedZero finite rootFinite).2]
  exact (mixedError_foldl_max (fun i => (bound i).abs) (fun i => abs_nonneg _) _ 0 0 0 0
    (MixedError.refl 0) le_rfl).max_of_nonneg rootBound
        (TorchLean.List.le_foldl_max_init _ _ 0) rootNonneg

end Scale

section Rescale

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- `Context.rescale old x f` of a finite `old` is `old`, so it is finite. -/
theorem isFinite_rescale {n : Nat} {old : Value} {x : Fin n → Value}
    {f : (Fin n → Value) → Value → Value} (finite : isFinite old = true) :
    isFinite (Context.rescale old x f) = true := by
  rw [Context.rescale_eq_self x f (context_isFinite_of_isFinite finite)]
  exact finite

/-- `Context.rescale old x f` of a finite `old` is `old`, so it has the absolute bound of `old`. -/
theorem abs_toReal_rescale_sub_le {n : Nat} {old : Value} {x : Fin n → Value}
    {f : (Fin n → Value) → Value → Value} {reference error : ℝ}
    (bound : |toReal old - reference| ≤ error) (finite : isFinite old = true) :
    |toReal (Context.rescale old x f) - reference| ≤ error := by
  rw [Context.rescale_eq_self x f (context_isFinite_of_isFinite finite)]
  exact bound

/-- `Context.rescale old x f` of a finite `old` is `old`, so it has the mixed bound of `old`. -/
theorem mixedError_toReal_rescale {n : Nat} {old : Value} {x : Fin n → Value}
    {f : (Fin n → Value) → Value → Value} {reference relative absolute : ℝ}
    (bound : MixedError (toReal old) reference relative absolute) (finite : isFinite old = true) :
    MixedError (toReal (Context.rescale old x f)) reference relative absolute := by
  rw [Context.rescale_eq_self x f (context_isFinite_of_isFinite finite)]
  exact bound

/-- `Context.orFinite a b` of a finite `a` is `a`, so it is finite. -/
theorem isFinite_orFinite {a : Value} {b : Unit → Value} (finite : isFinite a = true) :
    isFinite (Context.orFinite a b) = true := by
  rw [Context.orFinite_eq_self b (context_isFinite_of_isFinite finite)]
  exact finite

/-- `Context.orFinite a b` of a finite `a` is `a`, so it has the absolute bound of `a`. -/
theorem abs_toReal_orFinite_sub_le {a : Value} {b : Unit → Value} {reference error : ℝ}
    (bound : |toReal a - reference| ≤ error) (finite : isFinite a = true) :
    |toReal (Context.orFinite a b) - reference| ≤ error := by
  rw [Context.orFinite_eq_self b (context_isFinite_of_isFinite finite)]
  exact bound

/-- `Context.orFinite a b` of a finite `a` is `a`, so it has the mixed bound of `a`. -/
theorem mixedError_toReal_orFinite {a : Value} {b : Unit → Value}
    {reference relative absolute : ℝ} (bound : MixedError (toReal a) reference relative absolute)
    (finite : isFinite a = true) :
    MixedError (toReal (Context.orFinite a b)) reference relative absolute := by
  rw [Context.orFinite_eq_self b (context_isFinite_of_isFinite finite)]
  exact bound

end Rescale

section Native

open ExecFloat.Binary (ofFloat32)

/-- The import of a native binary32 `Context.orFinite a b` of an `a` whose import is finite is the
import of `a`. -/
theorem ofFloat32_orFinite {a : Float32} {b : Unit → Float32}
    (finite : isFinite (ofFloat32 a : Binary32) = true) :
    (ofFloat32 (Context.orFinite a b) : Binary32) = ofFloat32 a := by
  rw [Context.orFinite_eq_self b ((context_isFinite_float32 a).trans
    ((ExecFloat.Binary.isFinite_ofFloat32 a).symm.trans finite))]

/-- `ofFloat32_orFinite`, read by its real value. -/
@[roundoff_rule]
theorem toReal_ofFloat32_orFinite {a : Float32} {b : Unit → Float32}
    (finite : isFinite (ofFloat32 a : Binary32) = true) :
    toReal (ofFloat32 (Context.orFinite a b) : Binary32) = toReal (ofFloat32 a : Binary32) := by
  rw [ofFloat32_orFinite finite]

/-- `ofFloat32_orFinite`, read by its finiteness. -/
@[roundoff_rule]
theorem isFinite_ofFloat32_orFinite {a : Float32} {b : Unit → Float32}
    (finite : isFinite (ofFloat32 a : Binary32) = true) :
    isFinite (ofFloat32 (Context.orFinite a b) : Binary32) = true := by
  rwa [ofFloat32_orFinite finite]

end Native

section Rounded

/-- A rounded real is always finite (`NF.isFinite_eq_true`), so `Context.rescale old x f` of
rounded reals is `old`. -/
@[roundoff_rule]
theorem val_rescale_rounded {format : FloatFormat} {n : Nat} (old : Rounded format)
    (x : Fin n → Rounded format) (f : (Fin n → Rounded format) → Rounded format → Rounded format) :
    (Context.rescale old x f).val = old.val := by
  rw [Context.rescale_eq_self x f (NF.isFinite_eq_true old)]

/-- A rounded real is always finite (`NF.isFinite_eq_true`), so `Context.orFinite a b` of rounded
reals is `a`. -/
@[roundoff_rule]
theorem val_orFinite_rounded {format : FloatFormat} (a : Rounded format)
    (b : Unit → Rounded format) : (Context.orFinite a b).val = a.val := by
  rw [Context.orFinite_eq_self b (NF.isFinite_eq_true a)]

end Rounded

attribute [roundoff_rule]
  isFinite_normalizationScale
  abs_toReal_normalizationScale_sub_le
  mixedError_toReal_normalizationScale
  isFinite_rescale
  abs_toReal_rescale_sub_le
  mixedError_toReal_rescale
  isFinite_orFinite
  abs_toReal_orFinite_sub_le
  mixedError_toReal_orFinite

end TorchLean.Roundoff

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- The program rewrites that keep statistics at their reduced shape: the read of a broadcast back
along the kept axes (`TorchLean.Tensor.broadcast_eraseAxes_apply`) ahead of the general broadcast
read, the read of a cast normalization scale (`TorchLean.Tensor.castShape_normalizationScale_apply`)
ahead of the general cast read. -/
def reducedStatistics : Extension where
  programRewrites := #[(``TorchLean.Tensor.broadcast_eraseAxes_apply, eval_prio high),
    (``TorchLean.Tensor.castShape_normalizationScale_apply, eval_prio high)]

attribute [roundoff_extension] reducedStatistics

end TorchLean.Roundoff
