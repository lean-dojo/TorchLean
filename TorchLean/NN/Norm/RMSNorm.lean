/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Norm.MatrixEntries
public import TorchLean.NN.Op.Reduce
public import TorchLean.NN.FDeriv.PullbackTensor

/-!
# The derivative of RMS normalization

Over the reals the detached scale of `Normalization.rmsFibers` cancels at every epsilon: the
normalized fibers are `x / sqrt (mean (x * x) + ε)` and the inverse roots
`1 / sqrt (mean (x * x) + ε)` (`Normalization.rmsFibers_real`, with the roots
`Normalization.rmsRoot`). Over the last axis of a matrix and with a positive epsilon, the scale
and the two terms of the mean square that `RMSNorm.backward` reads from `rmsStatistics` cancel in
its input gradient (`Normalization.get2_rmsBackward_fst`). So RMS normalization of a map into the
input and a map into the gain is pulled back by the two gradients of `RMSNorm.backward`
(`HasPullbackAt.rmsNorm`), and its input gradient is the adjoint of the derivative
(`RMSNorm.backward_fst_eq_adjoint`).
-/

@[expose] public section

namespace TorchLean
namespace Normalization

open Tensor
open scoped BigOperators

noncomputable section

/-- Over the reals and at every epsilon the detached scale of `rmsFibers` cancels in the fiber of
`o`: its normalized entries are `x / r` and its inverse root is `1 / r`, for the root
`r = sqrt (mean of the squared fiber + ε)`. -/
theorem rmsFibers_fiber_real {s : Shape} (x : Tensor ℝ s) (dims : List (Fin s.rank)) (ε : ℝ)
    (o : (s.reduce dims false).Coord) :
    (∀ v, (rmsFibers x dims ε).1 (s.reduceSource dims false o v) =
        x (s.reduceSource dims false o v) /
          Real.sqrt ((∑ k : Fin (Shape.size (s.selectAxes dims)),
            x (s.reduceSource dims false o (Shape.Coord.unlinearize k)) *
              x (s.reduceSource dims false o (Shape.Coord.unlinearize k))) /
            Shape.size (s.selectAxes dims) + ε)) ∧
      (rmsFibers x dims ε).2 o =
        1 / Real.sqrt ((∑ k : Fin (Shape.size (s.selectAxes dims)),
            x (s.reduceSource dims false o (Shape.Coord.unlinearize k)) *
              x (s.reduceSource dims false o (Shape.Coord.unlinearize k))) /
            Shape.size (s.selectAxes dims) + ε) := by
  have hstd (y : Tensor ℝ (s.eraseAxes dims)) (v : (s.selectAxes dims).Coord) :
      broadcast y s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims)
        (s.reduceSource dims false o v) = y o :=
    (broadcast_keptAxis_apply dims y _).trans (congrArg y (keptCoord_reduceSource dims o v))
  have hms (f : ℝ → ℝ) (t : Tensor ℝ (s.reduce dims false)) :
      (Tensor.map (shape := s.eraseAxes dims) f t) o = f (t o) :=
    Tensor.map_apply f t o
  have hscale : Context.detach (Context.maximum (Tensor.maxAbs (Tensor.ofFn fun k =>
        x (s.reduceSource dims false o (Shape.Coord.unlinearize k))))
      (FloatLib.Numerics.MathFunctions.sqrt (max (Algebraic.abs ε) 0))) =
      max (Tensor.maxAbs (Tensor.ofFn fun k =>
        x (s.reduceSource dims false o (Shape.Coord.unlinearize k)))) (Real.sqrt |ε|) := by
    show Context.maximum _ _ = _
    rw [Context.maximum_real, LawfulContext.abs_eq, max_eq_left (abs_nonneg ε)]
    rfl
  have hc (k : Fin (Shape.size (s.selectAxes dims))) :
      |x (s.reduceSource dims false o (Shape.Coord.unlinearize k))| ≤
        max (Tensor.maxAbs (Tensor.ofFn fun k =>
          x (s.reduceSource dims false o (Shape.Coord.unlinearize k)))) (Real.sqrt |ε|) := by
    refine le_max_of_le_left ?_
    have h := abs_apply_le_maxAbs (Tensor.ofFn fun k =>
      x (s.reduceSource dims false o (Shape.Coord.unlinearize k))) ((k, ()) : Shape.Coord [_])
    rwa [ofFn_apply] at h
  have hε : Real.sqrt |ε| ≤ max (Tensor.maxAbs (Tensor.ofFn fun k =>
      x (s.reduceSource dims false o (Shape.Coord.unlinearize k)))) (Real.sqrt |ε|) :=
    le_max_right _ _
  have hmean (g : Fin (Shape.size (s.selectAxes dims)) → ℝ) :
      Algebraic.divNat ((List.finRange _).foldl (fun acc k => acc + g k) 0)
          (if Shape.size (s.selectAxes dims) = 0 then 1 else Shape.size (s.selectAxes dims)) =
        (∑ k, g k) / Shape.size (s.selectAxes dims) := by
    rw [TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add, Context.divNat_real]
    by_cases hN : Shape.size (s.selectAxes dims) = 0
    · rw [ite_eq_left hN, Finset.sum_eq_zero fun k _ => absurd k.isLt (by omega), zero_div,
        zero_div]
    · rw [ite_eq_right hN]
  refine ⟨fun v => ?_, ?_⟩ <;>
  simp only [rmsFibers, rmsStatistics, Tensor.abs, Tensor.div_apply, hstd, hms,
    Tensor.map_apply (s := s.eraseAxes dims) (i := o),
    Tensor.maximum_apply (s := s.eraseAxes dims) (i := o),
    Tensor.get_ofCoordFn (s := s.eraseAxes dims) (i := o),
    sqrt_clampNegative_apply (s := s.eraseAxes dims) (i := o),
    sqrt_apply (s := s.eraseAxes dims) (i := o),
    Tensor.add_apply (s := s.eraseAxes dims) (i := o),
    Tensor.div_apply (s := s.eraseAxes dims) (i := o),
    full_apply (s.eraseAxes dims) (coordinate := o), reduce_sum_apply, square, Tensor.map_apply,
    ↓reduceIte, hscale, hmean] <;>
  generalize max (Tensor.maxAbs (Tensor.ofFn fun k =>
    x (s.reduceSource dims false o (Shape.Coord.unlinearize k)))) (Real.sqrt |ε|) = σ at hc hε ⊢
  · have h := div_scale_div_sqrt _ ε hc hε (Shape.Coord.linearize v)
    rw [Shape.Coord.unlinearize_linearize] at h
    exact h
  · exact one_div_sqrt_div_scale _ ε hc hε

/-- The root `sqrt (mean (x * x) + ε)` of each fiber of a real tensor over the axes `dims`, the mean
the fiber's sum divided by its size. -/
def rmsRoot {s : Shape} (x : Tensor ℝ s) (dims : List (Fin s.rank)) (ε : ℝ) :
    Tensor ℝ (s.eraseAxes dims) :=
  Tensor.map (fun t => Real.sqrt (t / Shape.size (s.selectAxes dims) + ε))
    (Tensor.reduce .sum (x * x) dims false)

/-- Entry `o` of `rmsRoot x dims ε` is the root of the mean square of the fiber of `o` plus `ε`. -/
theorem rmsRoot_apply {s : Shape} (x : Tensor ℝ s) (dims : List (Fin s.rank)) (ε : ℝ)
    (o : (s.eraseAxes dims).Coord) :
    rmsRoot x dims ε o =
      Real.sqrt ((∑ k : Fin (Shape.size (s.selectAxes dims)),
          x (s.reduceSource dims false o (Shape.Coord.unlinearize k)) *
            x (s.reduceSource dims false o (Shape.Coord.unlinearize k))) /
        Shape.size (s.selectAxes dims) + ε) := by
  refine (Tensor.map_apply (s := s.reduce dims false) _ (Tensor.reduce .sum (x * x) dims false)
    o).trans (congrArg (fun t => Real.sqrt (t / _ + ε))
      ((reduce_sum_apply _ dims false _ o).trans ?_))
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add]
  simp only [Tensor.mul_apply]

/-- With a positive epsilon every root of `rmsRoot` is positive. -/
theorem rmsRoot_pos {s : Shape} (x : Tensor ℝ s) (dims : List (Fin s.rank)) {ε : ℝ} (hε : 0 < ε)
    (o : (s.eraseAxes dims).Coord) : 0 < rmsRoot x dims ε o := by
  rw [rmsRoot_apply]
  exact Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos
    (div_nonneg (Finset.sum_nonneg fun k _ => mul_self_nonneg _) (Nat.cast_nonneg _)) hε)

/-- With a positive epsilon the roots of `rmsRoot`, broadcast back over the fibers, are nonzero. -/
theorem broadcast_rmsRoot_ne_zero {s : Shape} (x : Tensor ℝ s) (dims : List (Fin s.rank)) {ε : ℝ}
    (hε : 0 < ε) (c : s.Coord) :
    broadcast (rmsRoot x dims ε) s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims) c ≠ 0 :=
  (broadcast_keptAxis_apply dims (rmsRoot x dims ε) c).trans_ne (rmsRoot_pos x dims hε _).ne'

/-- Over the reals and at every epsilon the detached scale of `rmsFibers` cancels: the normalized
fibers are `x / rmsRoot x dims ε` and the inverse roots `1 / rmsRoot x dims ε`. -/
theorem rmsFibers_real {s : Shape} (x : Tensor ℝ s) (dims : List (Fin s.rank)) (ε : ℝ) :
    rmsFibers x dims ε =
      (x / broadcast (rmsRoot x dims ε) s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims),
        Tensor.full _ 1 / rmsRoot x dims ε) := by
  refine Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun o => ?_)
  · have h := (rmsFibers_fiber_real x dims ε (keptCoord dims c)).1 (listedCoord dims c)
    rw [reduceSource_keptCoord_listedCoord] at h
    rw [h, Tensor.div_apply]
    exact congrArg _ ((broadcast_keptAxis_apply dims (rmsRoot x dims ε) c).trans
      (rmsRoot_apply x dims ε _)).symm
  · rw [(rmsFibers_fiber_real x dims ε o).2, Tensor.div_apply (s := s.eraseAxes dims),
      full_apply, rmsRoot_apply]

variable {m n : Nat}

/-- Over the last axis of a matrix, broadcasting back along the axis a reduction keeps is the row
broadcast. -/
theorem broadcast_keptAxis_last (v : Tensor ℝ [m]) :
    broadcast (s := Shape.eraseAxes [m, n] [⟨1, Nat.one_lt_two⟩]) v [m, n]
        (Shape.keptAxis [m, n] [⟨1, Nat.one_lt_two⟩]) (Shape.broadcastDims_eraseAxes _ _) =
      rowBroadcast v := by
  refine ext_get2 fun i j => ?_
  rw [get2_rowBroadcast, get2_eq_apply, getScalar_eq_apply]
  exact broadcast_keptAxis_apply (s := [m, n]) [⟨1, Nat.one_lt_two⟩] v (i, j, ())

/-- Over the last axis of a matrix, broadcasting along the listed axis is the column broadcast. -/
theorem broadcast_listedAxis_last (h : Shape.CanBroadcastTo [n] [m, n]) (v : Tensor ℝ [n]) :
    broadcast (s := Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) v [m, n]
        (Shape.listedAxis [m, n] [⟨1, Nat.one_lt_two⟩]) (Shape.broadcastDims_selectAxes _ _) =
      broadcast v _ h.dims h.broadcastDims := by
  refine ext_get2 fun i j => ?_
  rw [get2_broadcast_col, get2_eq_apply, getScalar_eq_apply]
  exact broadcast_listedAxis_apply (s := [m, n]) [⟨1, Nat.one_lt_two⟩] v (i, j, ())

/-- Row sums and row broadcasts are adjoint for the Euclidean inner products. -/
theorem inner_rowSum (u : Tensor ℝ [m, n]) (v : Tensor ℝ [m]) :
    inner ℝ (rowSum u) v = inner ℝ u (rowBroadcast v) := by
  rw [← dot_eq_inner, ← dot_eq_inner, dot_vector_eq_sum, dot_mat_eq_sum]
  simp only [getScalar_rowSum, get2_rowBroadcast, Finset.sum_mul]

/-- Column sums and column broadcasts are adjoint for the Euclidean inner products. -/
theorem inner_colSum (h : Shape.CanBroadcastTo [n] [m, n]) (u : Tensor ℝ [m, n])
    (v : Tensor ℝ [n]) :
    inner ℝ (colSum u) v = inner ℝ u (broadcast v _ h.dims h.broadcastDims) := by
  rw [← dot_eq_inner, ← dot_eq_inner, dot_vector_eq_sum, dot_mat_eq_sum]
  simp only [getScalar_colSum, get2_broadcast_col, Finset.sum_mul]
  exact Finset.sum_comm

/-- Over the last axis of a matrix, the roots of `rmsRoot` are the roots of the row means of
`x * x` plus `ε`. -/
theorem rmsRoot_last (x : Tensor ℝ [m, n]) (ε : ℝ) :
    rmsRoot x [⟨1, Nat.one_lt_two⟩] ε =
      Tensor.map (fun t => Real.sqrt (t / n + ε)) (rowSum (x * x)) := by
  have hn : Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) = n := by
    rw [Shape.selectAxes_singleton, Shape.size_eq_prod, List.prod_singleton]
    rfl
  rw [rmsRoot, hn]
  rfl

/-- Over the last axis of a matrix the normalized rows of `rmsFibers` are `x` divided by the row
broadcast of the roots. -/
theorem rmsFibers_last_fst (x : Tensor ℝ [m, n]) (ε : ℝ) :
    (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).1 =
      x / rowBroadcast (Tensor.map (fun t => Real.sqrt (t / n + ε)) (rowSum (x * x))) := by
  rw [rmsFibers_real, rmsRoot_last]
  exact congrArg (x / ·) (broadcast_keptAxis_last _)

/-- Over the last axis of a matrix the inverse roots of `rmsFibers` are one over the roots. -/
theorem rmsFibers_last_snd (x : Tensor ℝ [m, n]) (ε : ℝ) :
    (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).2 =
      Tensor.full [m] 1 / Tensor.map (fun t => Real.sqrt (t / n + ε)) (rowSum (x * x)) := by
  rw [rmsFibers_real, ← rmsRoot_last]
  rfl

/-- Over the last axis of a matrix, RMS normalization is the input divided by the row broadcast of
the roots of the row means of `x * x` plus `ε`, times the column broadcast of the gain. -/
theorem rmsNorm_last (h : Shape.CanBroadcastTo [n] [m, n]) (x : Tensor ℝ [m, n])
    (gamma : Tensor ℝ [n]) (ε : ℝ) :
    Tensor.rmsNorm x [⟨1, Nat.one_lt_two⟩] gamma ε =
      x / rowBroadcast (Tensor.map (fun t => Real.sqrt (t / n + ε)) (rowSum (x * x))) *
        broadcast gamma _ h.dims h.broadcastDims := by
  simp only [Tensor.rmsNorm]
  rw [rmsFibers_last_fst, broadcast_listedAxis_last h]

/-- Entries of the RMS row differential over the reals, which have no checked arithmetic: entry
`(i, j)` of `RMSNorm.rowDifferential d inner outer scaled meanSquared regularizer root scale` is
`outer j * ((D i j * meanSquared i - scaled i j * S i) / total i + D i j * regularizer i / total i)`
divided by `root i` and `scale i`, for `D = d ⊙ inner`, `total = meanSquared + regularizer` and
the mean `S i` of row `i` of `D ⊙ scaled`. -/
theorem get2_rmsRowDifferential (d scaled : Tensor ℝ [m, n]) (inner outer : Tensor ℝ [n])
    (meanSquared regularizer root scale : Tensor ℝ [m]) (i : Fin m) (j : Fin n) :
    get2 (RMSNorm.rowDifferential d inner outer scaled meanSquared regularizer root scale) i j =
      getScalar outer j *
          ((get2 d i j * getScalar inner j * getScalar meanSquared i -
              get2 scaled i j *
                ((∑ k : Fin n, get2 d i k * getScalar inner k * get2 scaled i k) / n)) /
            (getScalar meanSquared i + getScalar regularizer i) +
          get2 d i j * getScalar inner j * getScalar regularizer i /
            (getScalar meanSquared i + getScalar regularizer i)) /
        getScalar root i / getScalar scale i := by
  have hm (x : Tensor ℝ [m, n]) (fallback : Unit → Tensor ℝ [m]) :
      Tensor.orFinite (Tensor.map (Algebraic.divNat · n) (rowSum x)) fallback (i, ()) =
        (∑ k : Fin n, get2 x i k) / n := by
    rw [Tensor.orFinite_eq_self _ _ fun _ => Context.isFinite_real _]
    exact getScalar_map_divNat_rowSum x i
  rw [Tensor.get2_eq_apply]
  unfold RMSNorm.rowDifferential
  simp only [Tensor.get_ofCoordFn, hm, Tensor.get2_eq_apply]
  rfl

/-- The real identity of an entry of the RMS row differential: at the gain-weighted seed `d ⊙ g`,
the scaled row `z`, a regularized mean square `M + E` with the root `r` and the scale `t`, it is
the inverse root `1 / r / t` times the projection of the seed off the normalized row `z / r`. -/
private theorem rms_scaled_entry {n : Nat} (d g z : Fin n → ℝ) (t M E r : ℝ) (hr : r ≠ 0)
    (hq : M + E = r * r) (j : Fin n) :
    1 * ((d j * g j * M - z j * ((∑ k, d k * g k * z k) / n)) / (M + E) +
          d j * g j * E / (M + E)) / r / t =
      1 / r / t * (d j * g j - z j / r * ((∑ k, d k * g k * (z k / r)) / n)) := by
  have e2 : ∑ k, d k * g k * (z k / r) = (∑ k, d k * g k * z k) / r := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hM : M = r * r - E := by linarith
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos j).ne'
  rw [e2, hq, hM]
  field_simp
  ring

/-- With a positive epsilon, entry `(i, j)` of the input gradient of `RMSNorm.backward` over the
reals is `invRms i * (d i j - xHat i j * mean of row i of d ⊙ xHat)` for the seed times the gain
`d = δ ⊙ gamma`, and the normalized rows `xHat` and the inverse roots `invRms` of `rmsFibers`: the
scale and the split mean square of `rmsStatistics` cancel. -/
theorem get2_rmsBackward_fst (h : Shape.CanBroadcastTo [n] [m, n]) (x δ : Tensor ℝ [m, n])
    (gamma : Tensor ℝ [n]) {ε : ℝ} (hε : 0 < ε) (i : Fin m) (j : Fin n) :
    get2 (RMSNorm.backward x gamma δ ε).1 i j =
      getScalar (n := m) (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).2 i *
        (get2 (δ * broadcast gamma _ h.dims h.broadcastDims) i j -
          get2 (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).1 i j *
            ((∑ k : Fin n, get2 (δ * broadcast gamma _ h.dims h.broadcastDims) i k *
              get2 (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).1 i k) / n)) := by
  let S := rmsStatistics x [⟨1, Nat.one_lt_two⟩] ε
  let q := getScalar (n := m) S.2.2.1 i + getScalar (n := m) S.2.2.2 i
  have hxh (k : Fin n) :
      get2 (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).1 i k = get2 S.1 i k / Real.sqrt q := by
    show (S.1 / broadcast (s := Shape.eraseAxes [m, n] [⟨1, Nat.one_lt_two⟩])
      (Tensor.sqrt (S.2.2.1 + S.2.2.2)) [m, n] (Shape.keptAxis [m, n] [⟨1, Nat.one_lt_two⟩])
      (Shape.broadcastDims_eraseAxes _ _)) (i, k, ()) = _
    rw [Tensor.div_apply]
    refine congrArg (S.1.get (i, k, ()) / ·) ?_
    refine (broadcast_keptAxis_apply (s := [m, n]) [⟨1, Nat.one_lt_two⟩] _ (i, k, ())).trans ?_
    refine (sqrt_apply _ _).trans ?_
    exact congrArg _ (Tensor.add_apply _ _ _)
  have hc : getScalar (n := m) (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).2 i =
      1 / Real.sqrt q / getScalar (n := m) S.2.1 i :=
    (Tensor.div_apply (s := Shape.eraseAxes [m, n] [⟨1, Nat.one_lt_two⟩]) _ _
      ((i, ()) : Shape.Coord [m])).trans
      (congrArg (· / S.2.1.get ((i, ()) : Shape.Coord [m])) ((Tensor.div_apply _ _ _).trans
        (congrArg₂ (· / ·) (full_apply _ _ _)
          ((sqrt_apply _ _).trans (congrArg _ (Tensor.add_apply _ _ _))))))
  have hc0 : getScalar (n := m) (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).2 i ≠ 0 := by
    have e : getScalar (n := m) (rmsFibers x [⟨1, Nat.one_lt_two⟩] ε).2 i =
        getScalar (Tensor.full [m] 1 / Tensor.map (fun t => Real.sqrt (t / n + ε))
          (rowSum (x * x))) i :=
      congrArg (fun t => getScalar (n := m) t i) (rmsFibers_last_snd x ε)
    rw [e, getScalar_div, getScalar_full, getScalar_map, getScalar_rowSum]
    simp only [get2_mul]
    exact one_div_ne_zero (Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (div_nonneg
      (Finset.sum_nonneg fun k _ => mul_self_nonneg _) (Nat.cast_nonneg _)) hε)).ne'
  have hr : Real.sqrt q ≠ 0 := fun h0 => hc0 (by rw [hc, h0, div_zero, zero_div])
  have hq : getScalar (n := m) S.2.2.1 i + getScalar (n := m) S.2.2.2 i =
      Real.sqrt q * Real.sqrt q :=
    (Real.mul_self_sqrt (Real.sqrt_ne_zero'.mp hr).le).symm
  have hroot : getScalar (n := m) (Tensor.sqrt (s := Shape.eraseAxes [m, n] [⟨1, Nat.one_lt_two⟩])
      ((rmsStatistics x [⟨1, Nat.one_lt_two⟩] ε).2.2.1 +
        (rmsStatistics x [⟨1, Nat.one_lt_two⟩] ε).2.2.2)) i = Real.sqrt q :=
    (Tensor.getScalar_eq_apply _ _).trans
      ((sqrt_apply _ _).trans (congrArg _ (Tensor.add_apply _ _ _)))
  simp only [RMSNorm.backward]
  refine (get2_rmsRowDifferential _ _ _ _ _ _ _ _ i j).trans ?_
  simp only [getScalar_full, get2_mul, get2_broadcast_col, hroot, hxh, hc]
  exact rms_scaled_entry (fun k => get2 δ i k) (fun k => getScalar gamma k)
    (fun k => get2 S.1 i k) _ _ _ _ hr hq j

end

end Normalization

namespace HasPullbackAt

open Tensor Normalization

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {y : E} {m n : Nat}

/-- The row sums of a map into matrices, pulled back by the row broadcast. -/
theorem rowSum {f : E → Tensor ℝ [m, n]} {Df : E →L[ℝ] Tensor ℝ [m, n]}
    {bf : Tensor ℝ [m, n] → E} (hf : HasPullbackAt f Df bf y) :
    ∃ D, HasPullbackAt (fun z => Normalization.rowSum (f z)) D (fun δ => bf (rowBroadcast δ)) y :=
  ⟨_, HasPullbackAt.clm ((castShapeCLM (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩)).comp
    (reduceSumCLM (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false)) rowBroadcast
    (fun u δ => inner_rowSum u δ) hf⟩

/-- The row broadcast of a map into vectors, pulled back by the row sums. -/
theorem rowBroadcast {f : E → Tensor ℝ [m]} {Df : E →L[ℝ] Tensor ℝ [m]} {bf : Tensor ℝ [m] → E}
    (hf : HasPullbackAt f Df bf y) :
    ∃ D, HasPullbackAt (fun z => Normalization.rowBroadcast (n := n) (f z)) D
      (fun δ => bf (Normalization.rowSum δ)) y :=
  ⟨_, HasPullbackAt.clm (broadcastCLM [m, n] _ (Shape.eraseIdx_broadcastDims [m, n] 1))
    Normalization.rowSum (fun u δ => (real_inner_comm _ _).trans
      ((inner_rowSum δ u).symm.trans (real_inner_comm _ _))) hf⟩

/-- The column broadcast of a map into vectors, pulled back by the column sums. -/
theorem colBroadcast (h : Shape.CanBroadcastTo [n] [m, n]) {f : E → Tensor ℝ [n]}
    {Df : E →L[ℝ] Tensor ℝ [n]} {bf : Tensor ℝ [n] → E} (hf : HasPullbackAt f Df bf y) :
    ∃ D, HasPullbackAt (fun z => Tensor.broadcast (f z) _ h.dims h.broadcastDims) D
      (fun δ => bf (Normalization.colSum δ)) y :=
  ⟨_, HasPullbackAt.clm (broadcastCLM [m, n] h.dims h.broadcastDims) Normalization.colSum
    (fun u δ => (real_inner_comm _ _).trans
      ((inner_colSum h δ u).symm.trans (real_inner_comm _ _))) hf⟩

/-- The real identity of an entry of the RMS input gradient: the pullback of the quotient by the
root `ρ` of a row's mean square, at the row `F` and the gain-weighted seed `A`. -/
private theorem rms_entry {n : Nat} (ρ c : ℝ) (hρ : ρ ≠ 0) (hc : c ≠ 0) (F A : Fin n → ℝ)
    (j : Fin n) :
    ρ⁻¹ * A j + ((1 / c / (2 * ρ) * ∑ x, -(F x / ρ ^ 2) * A x) * F j +
        (1 / c / (2 * ρ) * ∑ x, -(F x / ρ ^ 2) * A x) * F j) =
      1 / ρ * (A j - F j / ρ * ((∑ x, A x * (F x / ρ)) / c)) := by
  have e1 : ∑ x, -(F x / ρ ^ 2) * A x = -(∑ x, A x * F x) / ρ ^ 2 := by
    rw [neg_div, Finset.sum_div, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun x _ => by ring
  have e2 : ∑ x, A x * (F x / ρ) = (∑ x, A x * F x) / ρ := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun x _ => by ring
  rw [e1, e2]
  field_simp
  ring

/-- With a positive epsilon, RMS normalization over the last axis of a map `f` into matrices with
the gain `g` is pulled back by the two gradients of `RMSNorm.backward` at their values: the input
gradient through `f`'s pullback and the gain gradient through `g`'s. -/
theorem rmsNorm {f : E → Tensor ℝ [m, n]} {g : E → Tensor ℝ [n]} {Df : E →L[ℝ] Tensor ℝ [m, n]}
    {Dg : E →L[ℝ] Tensor ℝ [n]} {bf : Tensor ℝ [m, n] → E} {bg : Tensor ℝ [n] → E} {ε : ℝ}
    (hε : 0 < ε) (hf : HasPullbackAt f Df bf y) (hg : HasPullbackAt g Dg bg y) :
    ∃ D, HasPullbackAt (fun z => Tensor.rmsNorm (f z) [⟨1, Nat.one_lt_two⟩] (g z) ε) D
      (fun δ => bf (RMSNorm.backward (f y) (g y) δ ε).1 +
        bg (RMSNorm.backward (f y) (g y) δ ε).2) y := by
  have h : Shape.CanBroadcastTo [n] [m, n] := .expand_dims (.dim_eq .scalar)
  have hpos (i : Fin m) :
      0 < getScalar (Normalization.rowSum (f y * f y)) i / n + ε := by
    rw [getScalar_rowSum]
    exact add_pos_of_nonneg_of_pos (div_nonneg (Finset.sum_nonneg fun k _ => by
      rw [get2_mul]; exact mul_self_nonneg _) (Nat.cast_nonneg _)) hε
  obtain ⟨_, h1⟩ := HasPullbackAt.rowSum (hf.mul hf)
  have h2 := h1.map (f := fun z => Normalization.rowSum (f z * f z)) (x := y)
    (φ := fun t => Real.sqrt (t / n + ε))
    (fun c : Shape.Coord [m] =>
      (((hasDerivAt_id' _).div_const (n : ℝ)).add_const ε).sqrt (hpos c.1).ne')
  obtain ⟨_, h3⟩ := HasPullbackAt.rowBroadcast (n := n) h2
  have hne (c : Shape.Coord [m, n]) :
      Normalization.rowBroadcast (Tensor.map (fun t => Real.sqrt (t / n + ε))
        (Normalization.rowSum (f y * f y))) c ≠ 0 := by
    obtain ⟨i, j, ⟨⟩⟩ := c
    have e := get2_rowBroadcast (Tensor.map (fun t => Real.sqrt (t / n + ε))
      (Normalization.rowSum (f y * f y))) i j
    rw [get2_eq_apply, getScalar_map] at e
    rw [e]
    exact (Real.sqrt_pos.mpr (hpos i)).ne'
  have h4 := hf.div (g := fun z => Normalization.rowBroadcast (n := n)
    (Tensor.map (fun t => Real.sqrt (t / n + ε)) (Normalization.rowSum (f z * f z)))) hne h3
  obtain ⟨_, h5⟩ := HasPullbackAt.colBroadcast h hg
  refine ⟨_, ((h4.mul h5).congr_of_eventuallyEq (Filter.Eventually.of_forall fun z =>
    rmsNorm_last h (f z) (g z) ε)).congr_deriv rfl fun δ => ?_⟩
  have hadd (a b : Tensor ℝ [m, n]) : bf (a + b) = bf a + bf b :=
    (linearOfTranspose Df bf hf.inner_eq).map_add a b
  rw [← hadd, ← hadd]
  refine congrArg₂ (· + ·) (congrArg bf ?_) (congrArg bg ?_)
  · refine ext_get2 fun i j => ?_
    have hR (k : Fin n) : Normalization.rowBroadcast (n := n) (Tensor.map
        (fun t => Real.sqrt (t / n + ε)) (Normalization.rowSum (f y * f y))) (i, k, ()) =
        Real.sqrt ((∑ k, get2 (f y) i k * get2 (f y) i k) / n + ε) := by
      rw [← get2_eq_apply, get2_rowBroadcast, getScalar_map, getScalar_rowSum]
      simp only [get2_mul]
    have hS :
        (Normalization.rowSum (f y * f y)) (i, ()) = ∑ k, get2 (f y) i k * get2 (f y) i k := by
      rw [← getScalar_eq_apply, getScalar_rowSum]
      simp only [get2_mul]
    have hsl (w : Shape.Coord [m, n] → ℝ) (u : Tensor ℝ [m, n]) (k : Fin n) :
        get2 (slopeCLM w u) i k = w (i, k, ()) * get2 u i k := by
      rw [get2_eq_apply, get2_eq_apply, Op.slopeCLM_apply]
    refine Eq.trans ?_ (get2_rmsBackward_fst h _ _ _ hε i j).symm
    rw [rmsFibers_last_fst, rmsFibers_last_snd]
    have hsv (w : Shape.Coord [m] → ℝ) (u : Tensor ℝ [m]) :
        getScalar (slopeCLM w u) i = w (i, ()) * getScalar u i := by
      rw [getScalar_eq_apply, getScalar_eq_apply, Op.slopeCLM_apply]
    have hF (k : Fin n) : (f y) (i, k, ()) = get2 (f y) i k := (get2_eq_apply _ _ _).symm
    have hQ : getScalar (Tensor.full [m] 1 / Tensor.map (fun t => Real.sqrt (t / n + ε))
        (Normalization.rowSum (f y * f y))) i =
        1 / Real.sqrt ((∑ k, get2 (f y) i k * get2 (f y) i k) / n + ε) := by
      rw [getScalar_div, getScalar_full, getScalar_map, getScalar_rowSum]
      simp only [get2_mul]
    have hρ := hpos i
    rw [getScalar_rowSum] at hρ
    simp only [get2_mul] at hρ
    simp only [get2_add, get2_mul, hsl, hsv, get2_rowBroadcast, getScalar_rowSum,
      get2_broadcast_col, get2_div, hR, hS, hF]
    refine Eq.trans ?_ (congrArg₂ (· * ·) hQ.symm rfl)
    have hM : getScalar (Tensor.map (fun t => Real.sqrt (t / n + ε))
        (Normalization.rowSum (f y * f y))) i =
        Real.sqrt ((∑ k, get2 (f y) i k * get2 (f y) i k) / n + ε) := by
      rw [getScalar_map, getScalar_rowSum]
      simp only [get2_mul]
    convert rms_entry _ _ (Real.sqrt_pos.mpr hρ).ne' (Nat.cast_ne_zero.mpr (Fin.pos j).ne')
      (fun k => get2 (f y) i k) (fun k => get2 δ i k * getScalar (g y) k) j using 6
    congr 2
  · simp only [RMSNorm.backward, rmsFibers_last_fst]

end HasPullbackAt

/-- With a positive epsilon, the input gradient of `RMSNorm.backward` is the adjoint of the
derivative of RMS normalization over the last axis, at the input, applied to the output gradient. -/
theorem RMSNorm.backward_fst_eq_adjoint {m n : Nat} (x : Tensor ℝ [m, n]) (gamma : Tensor ℝ [n])
    {ε : ℝ} (hε : 0 < ε) (δ : Tensor ℝ [m, n]) :
    (RMSNorm.backward x gamma δ ε).1 =
      (fderiv ℝ (fun x : Tensor ℝ [m, n] => Tensor.rmsNorm x [⟨1, Nat.one_lt_two⟩] gamma ε)
        x).adjoint δ := by
  obtain ⟨_, h⟩ := HasPullbackAt.rmsNorm hε (hasPullbackAt_id x) (hasPullbackAt_const gamma x)
  exact h.eq_fderiv_adjoint (add_zero _).symm

end TorchLean
