/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Normalization
public import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.Statistics
public import TorchLean.NN.Tape.RealNode.Matrix
public import TorchLean.NN.Norm.RowNorm
public import TorchLean.Tensor.List

/-!
# Entrywise formulas for row-normalization tensors

The normalization specs are written with sums and variances over one axis of an `[m, n]` matrix
(`reduce .sum` and `var` at `rescale := false` cast to the shape without that axis), broadcasts
back along that axis, column broadcasts and pointwise tensor arithmetic. The lemmas here work out
what each of those
operations does to a single entry `get2 t i j`, so that the LayerNorm and BatchNorm proofs can
reason with plain real sums. Entries of filled tensors come from `TorchLean.Tensor.getScalar_full`
and `TorchLean.Tensor.get2_full`, and `Tape.LawfulNode.Matmul.toVec_idxMN` reads `toVec` of a matrix
at `idxMN i j`.

`normalizedRows` divides each centered row by its scale `Tensor.normalizationScale` before
squaring it. Over the reals that scale cancels: for a matrix with `0 < n` columns, `get2_layerNorm`
gives each entry of `Tensor.layerNorm` over the last axis by the formula without the scale.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (rank size size_cons)

namespace TorchLean
namespace Normalization

open Tensor
open Shape.Coord

open scoped BigOperators

noncomputable section

variable {m n : Nat}

/-! ## Matrix vectorization -/

/-- Two flattened matrices agree once they agree at every `idxMN i j`. -/
theorem vec_ext_idxMN {u v : Vec (Shape.size [m, n])}
    (h : ∀ (i : Fin m) (j : Fin n),
      u (Tape.LawfulNode.Matmul.idxMN (m := m) (n := n) i j) =
        v (Tape.LawfulNode.Matmul.idxMN (m := m) (n := n) i j)) :
    u = v := by
  apply PiLp.ext
  intro ip
  rw [← Tape.LawfulNode.Matmul.idxMN_rowOf_colOf ip]
  exact h _ _

/-! ## Broadcasts and reductions along one axis -/

/-- Row broadcast of a length-`m` vector to an `m × n` matrix. -/
abbrev rowBroadcast (v : Tensor ℝ [m]) : Tensor ℝ [m, n] :=
  Tensor.broadcast v [m, n] _ (Shape.eraseIdx_broadcastDims [m, n] 1)

/-- Sums of the rows of an `m × n` matrix. -/
abbrev rowSum (x : Tensor ℝ [m, n]) : Tensor ℝ [m] :=
  castShape (reduce .sum x [⟨1, Nat.one_lt_two⟩] false) (Shape.reduce_singleton _ _)

/-- Sums of the columns of an `m × n` matrix. -/
abbrev colSum (x : Tensor ℝ [m, n]) : Tensor ℝ [n] :=
  castShape (reduce .sum x [⟨0, Nat.two_pos⟩] false) (Shape.reduce_singleton _ _)

/-- Entries of a row broadcast: every column of row `i` reads the vector entry `i`. -/
theorem get2_rowBroadcast (v : Tensor ℝ [m]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (rowBroadcast (n := n) v) i j = getScalar v i := by
  rw [Tensor.get2_eq_apply, Tensor.getScalar_eq_apply, rowBroadcast]
  erw [broadcast_eraseIdx_apply (s := [m, n]) 1]
  rfl

/-- Entries of a column broadcast: every row reads the vector entry `j`. -/
theorem get2_broadcast_col (h : Shape.CanBroadcastTo (.dim n .scalar) (.dim m (.dim n .scalar)))
    (v : Tensor ℝ [n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (Tensor.broadcast v _ h.dims h.broadcastDims) i j = getScalar v j := by
  rw [Tensor.get2_eq_apply, Tensor.getScalar_eq_apply, Tensor.broadcast_apply]
  congr 1
  apply Shape.Coord.ext_val
  intro d
  fin_cases d
  simp only [Shape.Coord.get_ofFun]
  split_ifs with h1
  · have := j.isLt
    change n = 1 at h1
    show 0 = j.val
    omega
  · rfl

/-- Entry `i` of `rowSum x` is the sum of row `i`. -/
theorem getScalar_rowSum (x : Tensor ℝ [m, n]) (i : Fin m) :
    getScalar (rowSum x) i = ∑ j : Fin n, Tensor.get2 x i j := by
  rw [Tensor.getScalar_eq_apply]
  erw [castShape_reduce_sum_singleton_mk_apply x 1]
  rw [← Tensor.sum_eq_foldl, sum_vector]
  simp only [Tensor.getScalar_eq_apply, Tensor.ofFn, Tensor.get_ofCoordFn,
    Tensor.get2_eq_apply]
  rfl

/-- Entry `j` of `colSum x` is the sum of column `j`. -/
theorem getScalar_colSum (x : Tensor ℝ [m, n]) (j : Fin n) :
    getScalar (colSum x) j = ∑ i : Fin m, Tensor.get2 x i j := by
  rw [Tensor.getScalar_eq_apply]
  erw [castShape_reduce_sum_singleton_mk_apply x 0]
  rw [← Tensor.sum_eq_foldl, sum_vector]
  simp only [Tensor.getScalar_eq_apply, Tensor.ofFn, Tensor.get_ofCoordFn,
    Tensor.get2_eq_apply]
  rfl

/-- Entry `i` of the row mean is the sum of row `i` divided by `n`. -/
theorem getScalar_map_divNat_rowSum (x : Tensor ℝ [m, n]) (i : Fin m) :
    getScalar (Tensor.map (Algebraic.divNat · n) (rowSum x)) i =
      (∑ j : Fin n, Tensor.get2 x i j) / n := by
  rw [getScalar_map, getScalar_rowSum, Context.divNat_real]

/-- For `0 < n`, entry `i` of the two-pass `var x` over the last axis at `correction := 0` is the
population variance of row `i`. -/
theorem getScalar_rowVar (hn : 0 < n) (x : Tensor ℝ [m, n]) (i : Fin m) :
    getScalar (castShape
      (var x [⟨1, Nat.one_lt_two⟩] false (correction := 0) (rescale := false))
      (Shape.reduce_singleton _ _)) i =
      (∑ j : Fin n,
        (Tensor.get2 x i j - (∑ k : Fin n, Tensor.get2 x i k) / n) *
          (Tensor.get2 x i j - (∑ k : Fin n, Tensor.get2 x i k) / n)) / n := by
  rw [Tensor.getScalar_eq_apply]
  erw [castShape_var_unscaled_singleton_apply x ⟨1, Nat.one_lt_two⟩]
  dsimp only
  have hcount : (if Shape.axisSize [m, n] 1 = 0 then 1 else Shape.axisSize [m, n] 1) = n := by
    rw [ite_eq_right (by simp; omega)]
    simp
  simp only [hcount, Context.divNat_real]
  rw [sum_vector, sum_vector]
  simp only [Tensor.getScalar_eq_apply, Tensor.ofFn, Tensor.get_ofCoordFn,
    Tensor.get2_eq_apply]
  rfl

/-! ## Vectors -/

end
end Normalization

namespace Tensor
noncomputable section
open TorchLean.Tensor
open scoped BigOperators

/-- `toVec` of a rank-one tensor reads the corresponding scalar entry. -/
theorem toVec_vector {k : Nat} (v : Tensor ℝ [k])
    (p : Fin (Shape.size (Shape.dim k .scalar))) :
    toVec (t := v) p = getScalar v (Fin.cast (Shape.size_vector k) p) :=
  vectorToVec_ofLp v (Fin.cast (Shape.size_vector k) p)

/-- Entries of a rank-one tensor are coordinates of its vectorization. -/
theorem getScalar_eq_toVec {k : Nat} (v : Tensor ℝ [k]) (i : Fin k) :
    getScalar v i = toVec v (Fin.cast (Shape.size_vector k).symm i) := by
  rw [toVec_vector]
  rfl

end
end Tensor

namespace Tensor
noncomputable section
open TorchLean.Tensor
open scoped BigOperators
variable {m n : Nat}

/-- Entries of a pointwise matrix product. -/
theorem get2_mul (a b : Tensor ℝ [m, n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (a * b) i j = Tensor.get2 a i j * Tensor.get2 b i j := by
  simp [mul_def]

/-- Entries of a pointwise matrix quotient. -/
theorem get2_div (a b : Tensor ℝ [m, n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (a / b) i j = Tensor.get2 a i j / Tensor.get2 b i j := by
  simp [div_def]

/-- Entries of a vector sum. -/
theorem getScalar_add_apply {k : Nat} (a b : Tensor ℝ [k]) (i : Fin k) :
    getScalar (a + b) i = getScalar a i + getScalar b i := by
  simp [add_def]

/-- Entries of a pointwise vector quotient. -/
theorem getScalar_div {k : Nat} (a b : Tensor ℝ [k]) (i : Fin k) :
    getScalar (a / b) i = getScalar a i / getScalar b i := by
  simp [div_def]

/-- Entries of the square root of a vector. -/
theorem getScalar_sqrt {k : Nat} (a : Tensor ℝ [k]) (i : Fin k) :
    getScalar (Tensor.sqrt a) i = Real.sqrt (getScalar a i) :=
  getScalar_map MathFunctions.sqrt a i

end
end Tensor

namespace Normalization
open Tensor
open Shape.Coord
open scoped BigOperators
noncomputable section
variable {m n : Nat}

/-! ## Layer normalization of a matrix entrywise -/

/-- Column-broadcast evidence for the `gamma` and `beta` of a matrix layer normalization. -/
theorem canBroadcastTo_col : Shape.CanBroadcastTo (.dim n .scalar) (.dim m (.dim n .scalar)) :=
  Shape.CanBroadcastTo.expand_dims (Shape.CanBroadcastTo.dim_eq Shape.CanBroadcastTo.scalar)

/-- Row means of the LayerNorm input. -/
def rowMean (x : Tensor ℝ [m, n]) : Tensor ℝ [m] :=
  Tensor.map (Algebraic.divNat · n) (rowSum x)

/-- Centered LayerNorm input. -/
def rowCentered (x : Tensor ℝ [m, n]) : Tensor ℝ [m, n] :=
  x - rowBroadcast (rowMean x)

/-- LayerNorm standard deviation `sqrt (var + ε)`, where `var` is the mean square of the centered
input after centering it a second time. -/
def rowStd (x : Tensor ℝ [m, n]) (ε : ℝ) : Tensor ℝ [m] :=
  let deviation := rowCentered x - rowBroadcast (rowMean (rowCentered x))
  Tensor.sqrt (rowMean (deviation * deviation) + Tensor.full (.dim m .scalar) ε)

/-- Entries of the LayerNorm row means. -/
theorem getScalar_rowMean (x : Tensor ℝ [m, n]) (i : Fin m) :
    getScalar (rowMean x) i = 𝔼 j, Tensor.get2 x i j := by
  rw [rowMean, getScalar_map_divNat_rowSum, Fintype.expect_eq_sum_div_card, Fintype.card_fin]

/-- Entries of the mean `Tensor.mean x [1] false` over the last axis, the forward map of the
`Op.mean` arm on a matrix: entry `i` is the mean of row `i`. -/
theorem getScalar_mean (x : Tensor ℝ [m, n]) (i : Fin m) :
    getScalar (Tensor.mean x [⟨1, Nat.one_lt_two⟩] false : Tensor ℝ [m]) i =
      𝔼 j, Tensor.get2 x i j := by
  refine (getScalar_map (fun v => Algebraic.divNat v
    (if Shape.size [n] = 0 then 1 else Shape.size [n])) (rowSum x) i).trans ?_
  rw [getScalar_rowSum, Context.divNat_real, Shape.size_vector,
    Fintype.expect_eq_sum_div_card, Fintype.card_fin]
  split_ifs with hn
  · subst hn
    simp
  · rfl

/-- Entries of the centered LayerNorm input. -/
theorem get2_rowCentered (x : Tensor ℝ [m, n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (rowCentered x) i j = Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k := by
  rw [rowCentered, get2_sub, get2_rowBroadcast, getScalar_rowMean]

/-- Entries of the row differential, the tangent and cotangent of a row normalization shared by
LayerNorm and BatchNorm: over the reals entry `(i, j)` of `rowDifferential d xHat invStd` is
`invStd i * (d i j - mean of row i of d - xHat i j * mean of row i of d ⊙ xHat)`. -/
theorem get2_rowDifferential (d xHat : Tensor ℝ [m, n]) (invStd : Tensor ℝ [m]) (i : Fin m)
    (j : Fin n) :
    Tensor.get2 (rowDifferential d xHat invStd) i j =
      getScalar invStd i *
        (Tensor.get2 d i j - (∑ k : Fin n, Tensor.get2 d i k) / n -
          Tensor.get2 xHat i j *
            ((∑ k : Fin n, Tensor.get2 d i k * Tensor.get2 xHat i k) / n)) := by
  have hb (v : Tensor ℝ [m]) :
      Tensor.get2 (Tensor.broadcast (s := [m, n].eraseIdx 1) v [m, n] _
          (Shape.eraseIdx_broadcastDims [m, n] 1)) i j = getScalar v i :=
    get2_rowBroadcast v i j
  have hb' (v : Tensor ℝ ([m, n].eraseIdx 1)) :
      Tensor.get2 (Tensor.broadcast v [m, n] _ (Shape.eraseIdx_broadcastDims [m, n] 1)) i j =
        getScalar (n := m) v i :=
    get2_rowBroadcast v i j
  have hm (x : Tensor ℝ [m, n]) :
      getScalar (n := m) (Tensor.map (shape := [m, n].eraseIdx 1) (Algebraic.divNat · n)
          (castShape (target := [m, n].eraseIdx 1) (reduce .sum x [⟨1, Nat.one_lt_two⟩] false)
            (Shape.reduce_singleton _ _))) i =
        (∑ k : Fin n, Tensor.get2 x i k) / n :=
    getScalar_map_divNat_rowSum x i
  simp only [rowDifferential, get2_mul, get2_sub, hb, hb', hm]

/-- Entry `i` of `rowStd x ε` is `sqrt (TorchLean.var (get2 x i) + ε)`: the second centering
changes nothing. -/
theorem getScalar_rowStd (x : Tensor ℝ [m, n]) (ε : ℝ) (i : Fin m) :
    getScalar (rowStd x ε) i = Real.sqrt (TorchLean.var (Tensor.get2 x i) + ε) := by
  have h0 : 𝔼 k, (Tensor.get2 x i k - 𝔼 j, Tensor.get2 x i j) = 0 :=
    Fintype.expect_balance (Tensor.get2 x i)
  rw [rowStd, getScalar_sqrt, getScalar_add_apply, getScalar_full, getScalar_rowMean]
  simp only [get2_mul, get2_sub, get2_rowBroadcast, getScalar_rowMean, get2_rowCentered, h0,
    sub_zero]
  rfl

/-! ## Dividing each row by its scale -/

/-- Dividing a row by `σ ≥ 0` and `ε` by `σ * σ` divides the root of the row's mean square plus
`ε` by `σ`. -/
theorem sqrt_div_scale_eq {N : Nat} (c : Fin N → ℝ) {σ : ℝ} (hσ : 0 ≤ σ) (ε : ℝ) :
    Real.sqrt ((∑ k, c k / σ * (c k / σ)) / N + ε / σ / σ) =
      Real.sqrt ((∑ k, c k * c k) / N + ε) / σ := by
  have hsum : (∑ k, c k / σ * (c k / σ)) / N + ε / σ / σ =
      ((∑ k, c k * c k) / N + ε) / (σ * σ) := by
    rw [show (∑ k, c k / σ * (c k / σ)) = (∑ k, c k * c k) / (σ * σ) by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun k _ => by ring]
    ring
  rw [hsum, Real.sqrt_div' _ (mul_self_nonneg σ), Real.sqrt_mul_self hσ]

/-- If `σ` bounds every `|c k|` and `sqrt |ε|`, the scale cancels: `c j / σ` over the root of the
scaled mean square plus `ε / σ / σ` is `c j` over the root of the mean square plus `ε`. -/
theorem div_scale_div_sqrt {N : Nat} (c : Fin N → ℝ) {σ : ℝ} (ε : ℝ) (hc : ∀ k, |c k| ≤ σ)
    (hε : Real.sqrt |ε| ≤ σ) (j : Fin N) :
    c j / σ / Real.sqrt ((∑ k, c k / σ * (c k / σ)) / N + ε / σ / σ) =
      c j / Real.sqrt ((∑ k, c k * c k) / N + ε) := by
  have hσ : 0 ≤ σ := (Real.sqrt_nonneg _).trans hε
  rw [sqrt_div_scale_eq c hσ ε]
  rcases hσ.eq_or_lt with h0 | hpos
  · have hcj : c j = 0 := abs_nonpos_iff.mp (by rw [h0]; exact hc j)
    rw [← h0, hcj]
    simp
  · exact div_div_div_cancel_right₀ hpos.ne' _ _

/-- If `σ` bounds every `|c k|` and `sqrt |ε|`, the scale cancels in the inverse standard deviation:
one over the root of the scaled mean square plus `ε / σ / σ`, divided by `σ`, is one over the root
of the mean square plus `ε`. -/
theorem one_div_sqrt_div_scale {N : Nat} (c : Fin N → ℝ) {σ : ℝ} (ε : ℝ) (hc : ∀ k, |c k| ≤ σ)
    (hε : Real.sqrt |ε| ≤ σ) :
    1 / Real.sqrt ((∑ k, c k / σ * (c k / σ)) / N + ε / σ / σ) / σ =
      1 / Real.sqrt ((∑ k, c k * c k) / N + ε) := by
  have hσ : 0 ≤ σ := (Real.sqrt_nonneg _).trans hε
  rw [sqrt_div_scale_eq c hσ ε]
  rcases hσ.eq_or_lt with h0 | hpos
  · have hck : ∀ k, c k = 0 := fun k => abs_nonpos_iff.mp (by rw [h0]; exact hc k)
    have hε0 : ε = 0 := by
      have h : Real.sqrt |ε| = 0 := le_antisymm (by rw [h0]; exact hε) (Real.sqrt_nonneg _)
      rwa [Real.sqrt_eq_zero (abs_nonneg ε), abs_eq_zero] at h
    rw [← h0]
    simp [hck, hε0]
  · rw [one_div_div, div_div_cancel_left₀ hpos.ne', one_div]

/-- Over the reals, `normalizedRowsWithScale` with the centered rows, the row broadcasts and the
row means spelled as `rowCentered`, `rowBroadcast` and `rowMean`. -/
theorem normalizedRowsWithScale_eq (x : Tensor ℝ [m, n]) (scale : Tensor ℝ [m]) (ε : ℝ)
    (recenter : Bool) :
    normalizedRowsWithScale x scale ε recenter =
      let scaled := rowCentered x / rowBroadcast scale
      let deviation := if recenter then scaled - rowBroadcast (rowMean scaled) else scaled
      let std := Tensor.sqrt (rowMean (deviation * deviation) +
        ((Tensor.full [m] ε / scale) / scale))
      (scaled / rowBroadcast std, (Tensor.full [m] 1 / std) / scale) := rfl

/-- Over the reals, `rowScale` is `Tensor.normalizationScale` of `rowCentered`. -/
theorem rowScale_eq (x : Tensor ℝ [m, n]) (ε : ℝ) :
    rowScale x ε =
      castShape (Tensor.normalizationScale (rowCentered x) [⟨1, Nat.one_lt_two⟩]
          (castShape (Tensor.full [m] ε)
            (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩).symm))
        (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩) := rfl

/-- `normalizedRows` is `normalizedRowsWithScale` at each row's own scale `rowScale`. -/
theorem normalizedRows_eq_normalizedRowsWithScale (x : Tensor ℝ [m, n]) (ε : ℝ) (recenter : Bool) :
    normalizedRows x ε recenter = normalizedRowsWithScale x (rowScale x ε) ε recenter := by
  show (Tensor.orFiniteWhere _ _ _, Tensor.orFiniteWhere _ _ _) = _
  rw [Tensor.orFiniteWhere_eq_self _ _ _ fun _ => Context.isFinite_real _,
    Tensor.orFiniteWhere_eq_self _ _ _ fun _ => Context.isFinite_real _]

/-- The recentered rows of `normalizedRowsWithScale`, with the deviation spelled out. -/
theorem normalizedRows_fst_true (x : Tensor ℝ [m, n]) (scale : Tensor ℝ [m]) (ε : ℝ) :
    (normalizedRowsWithScale x scale ε true).1 =
      let scaled := rowCentered x / rowBroadcast scale
      let deviation := scaled - rowBroadcast (rowMean scaled)
      scaled / rowBroadcast (Tensor.sqrt (rowMean (deviation * deviation) +
        ((Tensor.full [m] ε / scale) / scale))) := rfl

/-- The rows of the centered input divided by a scale have mean zero. -/
theorem expect_get2_rowCentered_div (x : Tensor ℝ [m, n]) (scale : Tensor ℝ [m]) (i : Fin m) :
    𝔼 j, Tensor.get2 (rowCentered x / rowBroadcast scale) i j = 0 := by
  have h0 : 𝔼 j, (Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k) = 0 :=
    Fintype.expect_balance (Tensor.get2 x i)
  simp only [get2_div, get2_rowBroadcast, get2_rowCentered]
  rw [← Finset.expect_div, h0, zero_div]

/-- Recentering the scaled rows a second time changes no entry. -/
theorem get2_normalizedRows_deviation (x : Tensor ℝ [m, n]) (scale : Tensor ℝ [m])
    (recenter : Bool) (i : Fin m) (j : Fin n) :
    Tensor.get2 (if recenter then rowCentered x / rowBroadcast scale -
          rowBroadcast (rowMean (rowCentered x / rowBroadcast scale))
        else rowCentered x / rowBroadcast scale) i j =
      (Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k) / getScalar scale i := by
  cases recenter
  · rw [ite_eq_right Bool.false_ne_true, get2_div, get2_rowBroadcast, get2_rowCentered]
  · rw [ite_eq_left rfl, get2_sub, get2_rowBroadcast, getScalar_rowMean,
      expect_get2_rowCentered_div,
      sub_zero, get2_div, get2_rowBroadcast, get2_rowCentered]

/-- If row `i` of `x` reads `f`, entry `i` of `rowMean (x * x)` is the mean of `f j * f j`. -/
theorem getScalar_rowMean_mul_self (x : Tensor ℝ [m, n]) {i : Fin m} {f : Fin n → ℝ}
    (hf : ∀ j, Tensor.get2 x i j = f j) :
    getScalar (rowMean (x * x)) i = (∑ j, f j * f j) / n := by
  rw [rowMean, getScalar_map_divNat_rowSum]
  simp only [get2_mul, hf]

/-- Entries of the rows of `normalizedRowsWithScale` when the scale bounds the centered row and
`sqrt |ε|`: the scale cancels. -/
theorem get2_normalizedRows_fst (x : Tensor ℝ [m, n]) (scale : Tensor ℝ [m]) (ε : ℝ)
    (recenter : Bool) (i : Fin m)
    (hc : ∀ j, |Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k| ≤ getScalar scale i)
    (hε : Real.sqrt |ε| ≤ getScalar scale i) (j : Fin n) :
    Tensor.get2 (normalizedRowsWithScale x scale ε recenter).1 i j =
      (Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k) /
        Real.sqrt (TorchLean.var (Tensor.get2 x i) + ε) := by
  simp only [normalizedRowsWithScale_eq]
  rw [get2_div, get2_div, get2_rowBroadcast, get2_rowBroadcast, get2_rowCentered,
    getScalar_sqrt, getScalar_add_apply, getScalar_div, getScalar_div, getScalar_full,
    getScalar_rowMean_mul_self _
        (get2_normalizedRows_deviation x scale recenter i), TorchLean.var,
    Fintype.expect_eq_sum_div_card fun k =>
      (Tensor.get2 x i k - 𝔼 l, Tensor.get2 x i l) * (Tensor.get2 x i k - 𝔼 l, Tensor.get2 x i l),
    Fintype.card_fin]
  exact div_scale_div_sqrt (fun k => Tensor.get2 x i k - 𝔼 l, Tensor.get2 x i l) ε hc hε j

/-- Inverse standard deviations of `normalizedRowsWithScale` when the scale bounds the centered row
and `sqrt |ε|`: the scale cancels. -/
theorem getScalar_normalizedRows_snd (x : Tensor ℝ [m, n]) (scale : Tensor ℝ [m])
    (ε : ℝ) (recenter : Bool) (i : Fin m)
    (hc : ∀ j, |Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k| ≤ getScalar scale i)
    (hε : Real.sqrt |ε| ≤ getScalar scale i) :
    getScalar (normalizedRowsWithScale x scale ε recenter).2 i =
      1 / Real.sqrt (TorchLean.var (Tensor.get2 x i) + ε) := by
  simp only [normalizedRowsWithScale_eq]
  rw [getScalar_div, getScalar_div, getScalar_full, getScalar_sqrt,
    getScalar_add_apply, getScalar_div, getScalar_div, getScalar_full,
    getScalar_rowMean_mul_self _
        (get2_normalizedRows_deviation x scale recenter i), TorchLean.var,
    Fintype.expect_eq_sum_div_card fun k =>
      (Tensor.get2 x i k - 𝔼 l, Tensor.get2 x i l) * (Tensor.get2 x i k - 𝔼 l, Tensor.get2 x i l),
    Fintype.card_fin]
  exact one_div_sqrt_div_scale (fun k => Tensor.get2 x i k - 𝔼 l, Tensor.get2 x i l) ε hc hε

/-- The scale of each centered row of `x` bounds the row's magnitudes and `sqrt |ε|`. -/
theorem le_getScalar_rowScale (hn : 0 < n) (x : Tensor ℝ [m, n]) (ε : ℝ) (i : Fin m) :
    (∀ j, |Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k| ≤ getScalar (rowScale x ε) i) ∧
      Real.sqrt |ε| ≤ getScalar (rowScale x ε) i := by
  have hpos : ∀ d ∈ [(⟨1, Nat.one_lt_two⟩ : Fin (Shape.rank [m, n]))],
      0 < Shape.extent [m, n] d := by
    intro d hd
    rw [List.mem_singleton.mp hd]
    exact hn
  have habs : ∀ {s : Shape} (t : Tensor ℝ s) (c : s.Coord), Tensor.abs t c = |t c| :=
    fun t c => (Tensor.map_apply Algebraic.abs t c).trans (LawfulContext.abs_eq (t c))
  have hstop : ∀ v : ℝ, Context.detach v = v := fun _ => rfl
  have hsize : n = Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) := by
    rw [Shape.selectAxes_singleton, Shape.size_eq_prod, List.prod_singleton]
    rfl
  obtain ⟨o, ho, hval⟩ : ∃ o : (Shape.reduce [m, n] [⟨1, Nat.one_lt_two⟩] false).Coord,
      Shape.Coord.index o 0 = i.val ∧
        getScalar (rowScale x ε) i = Tensor.normalizationScale (rowCentered x)
          [⟨1, Nat.one_lt_two⟩] (castShape (Tensor.full [m] ε)
            (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩).symm) o :=
    ⟨_, (Shape.Coord.index_cast (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩).symm
        ((i, ()) : Shape.Coord [m]) 0).trans rfl, by
      rw [Tensor.getScalar_eq_apply, rowScale_eq]
      exact castShape_apply _ _ _⟩
  have hreg : Tensor.sqrt (Tensor.abs (castShape (Tensor.full [m] ε)
      (Shape.reduce_singleton [m, n] ⟨1, Nat.one_lt_two⟩).symm)) .clampNegative o =
      Real.sqrt |ε| := by
    rw [sqrt_clampNegative_apply, habs]
    erw [castShape_apply]
    rw [full_apply]
    exact congrArg Real.sqrt (max_eq_left (abs_nonneg ε))
  rw [hval]
  simp only [Tensor.normalizationScale]
  rw [detach_apply, hstop, maximum_apply, dite_eq_left hpos, reduce_max_apply_of_maximum_self
    fun _ => by rw [Context.maximum_real, max_self]]
  simp only [Context.maximum_real]
  refine ⟨fun j => le_max_of_le_left ?_, le_max_of_le_right hreg.ge⟩
  have hj : j.val < Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) :=
    hsize ▸ j.isLt
  calc |Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k|
      = Tensor.abs (rowCentered x) (Shape.reduceSource [m, n] [⟨1, Nat.one_lt_two⟩] false o
          (Shape.Coord.unlinearize ⟨j.val, hj⟩)) := by
        rw [reduceSource_row o ho j hj, habs, ← Tensor.get2_eq_apply (rowCentered x) i j,
          get2_rowCentered]
    _ ≤ _ := TorchLean.List.le_foldl_max_of_mem _
        (fun k => Tensor.abs (rowCentered x) (Shape.reduceSource [m, n] [⟨1, Nat.one_lt_two⟩]
          false o (Shape.Coord.unlinearize k))) (List.mem_finRange _)

/-- Layer normalization over the last axis of a matrix is `normalizedRowsWithScale` at the scale
`rowScale`, scaled and shifted by the column parameters. -/
theorem layerNorm_eq_normalizedRows (hn : 0 < n) (ε : ℝ) (x : Tensor ℝ [m, n])
    (gamma beta : Tensor ℝ [n]) :
    Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] gamma beta ε =
      ((normalizedRowsWithScale x (rowScale x ε) ε true).1 *
          Tensor.broadcast gamma _ (canBroadcastTo_col (m := m) (n := n)).dims
            (canBroadcastTo_col (m := m) (n := n)).broadcastDims) +
        Tensor.broadcast beta _ (canBroadcastTo_col (m := m) (n := n)).dims
          (canBroadcastTo_col (m := m) (n := n)).broadcastDims := by
  have hcount :
      ((if Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) = 0 then 1
        else Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) : Nat)) =
      n := by
    rw [Shape.selectAxes_singleton, Shape.size_eq_prod, List.prod_singleton]
    show (if n = 0 then 1 else n) = n
    rw [ite_eq_right (by omega)]
  have hmean : Tensor.map (Algebraic.divNat · n) (rowSum x) =
      Tensor.map
        (Algebraic.divNat · (if Shape.size (Shape.selectAxes [m, n]
          [⟨1, Nat.one_lt_two⟩]) = 0 then 1 else Shape.size (Shape.selectAxes [m, n]
            [⟨1, Nat.one_lt_two⟩])))
        (Tensor.reduce .sum x [⟨1, Nat.one_lt_two⟩] false) := by
    rw [hcount]
    rfl
  have hspread (t : Tensor ℝ [m]) :
      rowBroadcast (n := n) t =
        t.broadcast [m, n] (Shape.keptAxis [m, n] [⟨1, Nat.one_lt_two⟩])
          (Shape.broadcastDims_eraseAxes [m, n] [⟨1, Nat.one_lt_two⟩]) := by
    apply Tensor.ext
    rintro ⟨i, j, u⟩
    rw [rowBroadcast]
    erw [broadcast_eraseIdx_apply (s := [m, n]) 1]
  have hvar (c : Tensor ℝ [m, n]) :
      rowMean ((c - rowBroadcast (rowMean c)) * (c - rowBroadcast (rowMean c))) =
        castShape (var c [⟨1, Nat.one_lt_two⟩] false (correction := 0) (rescale := false))
          (Shape.reduce_singleton _ _) := by
    apply Tensor.ext_vector
    intro i
    refine Eq.trans ?_ (getScalar_rowVar hn c i).symm
    rw [rowMean, getScalar_map_divNat_rowSum]
    simp only [get2_mul, get2_sub, get2_rowBroadcast, rowMean, getScalar_map_divNat_rowSum]
  have hscale (h5 : Shape.CanBroadcastTo [n] [m, n]) (g : Tensor ℝ [n]) :
      Tensor.broadcast g _ h5.dims h5.broadcastDims =
        g.broadcast [m, n] (Shape.listedAxis [m, n] [⟨1, Nat.one_lt_two⟩])
          (Shape.broadcastDims_selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) := by
    have key : ∀ (D : Fin (Shape.rank [n]) → Fin (Shape.rank [m, n]))
        (P : Shape.BroadcastDims [n] [m, n] D),
        D = Shape.listedAxis [m, n] [⟨1, Nat.one_lt_two⟩] →
        Tensor.broadcast g _ D P =
          g.broadcast [m, n] (Shape.listedAxis [m, n] [⟨1, Nat.one_lt_two⟩])
            (Shape.broadcastDims_selectAxes [m, n] [⟨1, Nat.one_lt_two⟩]) := by
      rintro D P rfl
      rfl
    refine key _ _ (funext fun d => ?_)
    fin_cases d
    rfl
  symm
  rw [normalizedRows_fst_true]
  simp only [rowScale_eq, rowCentered]
  rw [hvar]
  simp only [rowMean]
  rw [hmean]
  erw [hspread, hspread, hspread]
  rw [hscale, hscale]
  conv_rhs =>
    simp only [Tensor.layerNorm, Normalization.normalizedFibers]
    rw [Tensor.orFiniteWhere_eq_self _ _ _ fun _ => Context.isFinite_real _]
  rfl

/-- Entries of layer normalization over the last axis of a matrix: each row is centered, divided
by the standard deviation `sqrt (var + ε)` of that row, then scaled and shifted by the per-column
parameters. -/
theorem get2_layerNorm (hn : 0 < n) (ε : ℝ) (x : Tensor ℝ [m, n])
    (gamma beta : Tensor ℝ [n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] gamma beta ε) i j =
      (Tensor.get2 x i j - 𝔼 k, Tensor.get2 x i k) /
          Real.sqrt (TorchLean.var (Tensor.get2 x i) + ε) * getScalar gamma j +
        getScalar beta j := by
  obtain ⟨hc, hε⟩ := le_getScalar_rowScale hn x ε i
  rw [layerNorm_eq_normalizedRows hn, get2_add, get2_mul,
      get2_normalizedRows_fst x _ ε true i hc hε,
    get2_broadcast_col, get2_broadcast_col]

/-- Over the reals the rows normalized by the spec are the centered rows divided by `rowStd`. -/
theorem normalizedRows_fst (hn : 0 < n) (x : Tensor ℝ [m, n]) (ε : ℝ) (recenter : Bool) :
    (normalizedRows x ε recenter).1 = rowCentered x / rowBroadcast (rowStd x ε) :=
  Tensor.ext_get2 fun i j => by
    obtain ⟨hc, hε⟩ := le_getScalar_rowScale hn x ε i
    rw [normalizedRows_eq_normalizedRowsWithScale,
        get2_normalizedRows_fst x _ ε recenter i hc hε, get2_div,
      get2_rowBroadcast, get2_rowCentered, getScalar_rowStd]

/-- Over the reals the inverse standard deviations of the spec rows are `1 / rowStd`. -/
theorem normalizedRows_snd (hn : 0 < n) (x : Tensor ℝ [m, n]) (ε : ℝ) (recenter : Bool) :
    (normalizedRows x ε recenter).2 = Tensor.full [m] 1 / rowStd x ε :=
  Tensor.ext_vector fun i => by
    obtain ⟨hc, hε⟩ := le_getScalar_rowScale hn x ε i
    rw [normalizedRows_eq_normalizedRowsWithScale,
        getScalar_normalizedRows_snd x _ ε recenter i hc hε,
      getScalar_div, getScalar_full, getScalar_rowStd]

end

end Normalization
end TorchLean
