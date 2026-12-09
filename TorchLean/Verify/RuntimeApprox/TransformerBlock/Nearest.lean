/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLean.Verify.RuntimeApprox.OnlineSoftmax
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder
public import TorchLean.Verify.RuntimeApprox.TransformerBlock

/-!
# Transformer block with nearest rounding

`TorchLean.Verify.RuntimeApprox.TransformerBlock` bounds the block for any arithmetic meeting
`Arithmetic.Contract`. Here nearest-even rounding onto the real grid of an IEEE format meets it,
with any constants at least the unit roundoff and underflow allowance of the format, so one set of
constants serves every format at least as precise, and the left-fold summation constants of
`abs_foldl_round_add_sub_sum_le`. The sums of the linear maps and attention fold from the left, and
so do the statistics of layer normalization, as `Tensor.layerNorm` sums them by default.
`abs_fold_round_add_sub_sum_le` (in `Roundoff.Rules.ReduceOrder`) bounds a sum in any order that
covers its terms with the depth `d` of the order's tree in place of `n` in the growth, and a tree
over `n + 1` leaves has depth at most `n`, so `abs_fold_round_add_sub_list_sum_le` charges a sum in
any such order, the pairwise one too (`abs_pairwise_round_add_sub_sum_le`), the constants of the
left fold. The grid has no upper exponent bound, so nothing overflows.
`nearest_block_eq_forward` in `TorchLean.Verify.RuntimeApprox.TransformerBlock.Ops` proves that the
op-table block run with the two-pass schedule at `Rounded format`, which rounds onto this grid,
reads as `Arithmetic.block` evaluated in `nearest format id act`, so the bound holds for that run.

The evaluation of the block bound at the sizes of GPT-2 small, at the constants of `binary32` and
so in `binary32` and `binary64`, lives in `TorchLeanExamples/Models/Sequence/GPT2BlockBound.lean`.
-/

@[expose] public section

namespace TorchLean.Roundoff.TransformerBlock

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics (ReductionTree)

/-- A sum of a list from zero in an order that covers it, with each addition rounded by `fl` of
mixed error `u * |t| + η`, satisfies the summation contract of the left fold, growth
`(1 + u) ^ n - 1` and absolute term `n * (1 + u) ^ n * η`: the depth of the order's tree is at most
`n`. -/
theorem abs_fold_round_add_sub_list_sum_le {fl : ℝ → ℝ} {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfl : ∀ t, |fl t - t| ≤ u * |t| + η) {order : Tensor.ReduceOrder} (l : List ℝ)
    (hcov : order.Covers l.length) :
    |order.fold l.length (fun s t => fl (s + t)) 0 (fun i => l[i]) - l.sum| ≤
      ((1 + u) ^ l.length - 1) * (l.map abs).sum + l.length * (1 + u) ^ l.length * η := by
  have h := abs_fold_round_add_sub_sum_le hu hη hfl hcov 0 fun i => l[i]
  have hdepth : (order.tree l.length).depth ≤ l.length := by
    have h := hcov.length_eq
    rw [ReductionTree.length_leaves] at h
    simp only [List.length_cons, List.length_map, List.length_finRange,
      Nat.add_right_cancel_iff] at h
    exact (ReductionTree.depth_le_nodeCount _).trans h.le
  have hpow : (1 + u) ^ (order.tree l.length).depth ≤ (1 + u) ^ l.length :=
    pow_le_pow_right₀ (le_add_of_nonneg_right hu) hdepth
  have hS : 0 ≤ (l.map abs).sum := List.sum_nonneg (by simp)
  have hid : ∑ i : Fin l.length, l[i] = l.sum := by simp
  have habs : ∑ i : Fin l.length, |l[i]| = (l.map abs).sum := by simp
  simp only [zero_add, abs_zero] at h
  rw [hid, habs] at h
  refine h.trans (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hpow 1) hS) ?_)
  gcongr

/-- A pairwise sum of a list from zero, with each addition rounded by `fl` of mixed error
`u * |t| + η`, satisfies the summation contract of the left fold, growth `(1 + u) ^ n - 1` and
absolute term `n * (1 + u) ^ n * η`: its depth is at most `n`. -/
theorem abs_pairwise_round_add_sub_sum_le {fl : ℝ → ℝ} {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfl : ∀ t, |fl t - t| ≤ u * |t| + η) (l : List ℝ) :
    |Tensor.ReduceOrder.pairwise.fold l.length (fun s t => fl (s + t)) 0 (fun i => l[i]) - l.sum| ≤
      ((1 + u) ^ l.length - 1) * (l.map abs).sum + l.length * (1 + u) ^ l.length * η :=
  abs_fold_round_add_sub_list_sum_le hu hη hfl l (Tensor.ReduceOrder.covers_pairwise l.length)

/-- The arithmetic that rounds every scalar operation, product, exponential and activation to the
nearest value of `work`, writes stage outputs through `store`, and sums lists from zero with
rounded additions from the left, `statisticSum` through `Tensor.ReduceOrder.leftFold` as
`Tensor.layerNorm` sums its statistics by default. -/
noncomputable def Arithmetic.nearest (work : FloatFormat) (store act : ℝ → ℝ) : Arithmetic where
  round t := Model.roundAt work t
  roundMul t := Model.roundAt work t
  store := store
  sum l := l.foldl (fun s t => Model.roundAt work (s + t)) 0
  statisticSum l := Tensor.ReduceOrder.leftFold.fold l.length
    (fun s t => Model.roundAt work (s + t)) 0 fun i => l[i]
  exp t := Model.roundAt work (Real.exp t)
  act t := Model.roundAt work (act t)

/-- `nearest work store act` meets the contract with any `u` and `η` at least the unit roundoff and
the underflow allowance of `work` for each operation, `g n = (1 + u) ^ n - 1` and
`h n = n * (1 + u) ^ n * η` for both kinds of sums, the errors `us` and `ηs` of `store`, and an
activation with `|act t| ≤ |t|` and Lipschitz constant `La`. -/
noncomputable def Arithmetic.Contract.nearest (work : FloatFormat) {u η : ℝ}
    (hu : Model.unitRoundoffAt work ≤ u) (hη : Model.underflowErrorAt work ≤ η) {store : ℝ → ℝ}
    {us ηs : ℝ} (hus : 0 ≤ us) (hηs : 0 ≤ ηs) (hstore : ∀ t, |store t - t| ≤ us * |t| + ηs)
    {act : ℝ → ℝ} (hact : ∀ t, |act t| ≤ |t|) {La : ℝ} (hLa : 0 ≤ La)
    (hlip : ∀ s t, |act s - act t| ≤ La * |s - t|) :
    (Arithmetic.nearest work store act).Contract act :=
  have hu0 : 0 ≤ u := (Model.unitRoundoffAt_pos work).le.trans hu
  have hη0 : 0 ≤ η := (Model.underflowErrorAt_pos work).le.trans hη
  have hround : ∀ t, |Model.roundAt work t - t| ≤ u * |t| + η := fun t =>
    (Model.abs_roundAt_sub_le_unitRoundoffAt work t).trans (by gcongr)
  { u := u
    η := η
    um := u
    ηm := η
    us := us
    ηs := ηs
    ue := u
    ηe := η
    ua := u
    ηa := η
    la := La
    g n := (1 + u) ^ n - 1
    h n := n * (1 + u) ^ n * η
    u_nonneg := hu0
    η_nonneg := hη0
    um_nonneg := hu0
    ηm_nonneg := hη0
    us_nonneg := hus
    ηs_nonneg := hηs
    ue_nonneg := hu0
    ηe_nonneg := hη0
    ua_nonneg := hu0
    ηa_nonneg := hη0
    la_nonneg := hLa
    g_nonneg n := sub_nonneg.2 (one_le_pow₀ (by linarith))
    h_nonneg n := by positivity
    round_le := hround
    roundMul_le := hround
    store_le := hstore
    exp_le t := by
      show |Model.roundAt work (Real.exp t) - Real.exp t| ≤ _
      have h := hround (Real.exp t)
      rwa [abs_of_pos (Real.exp_pos t)] at h
    sum_le := abs_foldl_round_add_sub_sum_le hu0 hη0 hround
    statisticSum_le l := abs_fold_round_add_sub_list_sum_le hu0 hη0 hround l
      (Tensor.ReduceOrder.covers_leftFold l.length)
    act_le t := by
      show |Model.roundAt work (act t) - act t| ≤ _
      have h := hround (act t)
      have := mul_le_mul_of_nonneg_left (hact t) hu0
      linarith
    act_lipschitz := hlip }

/-- Writing stage outputs without rounding meets the store contract with `us = 0` and `ηs = 0`. -/
theorem abs_id_sub_le (t : ℝ) : |id t - t| ≤ 0 * |t| + 0 := by simp

/-- Rounding stage outputs to `bfloat16` meets the store contract with `us = 2 ^ (-8)` and
`ηs = 2 ^ (-134)`, and to `binary16` with `us = 2 ^ (-11)` and `ηs = 2 ^ (-25)`. -/
theorem roundAt_bfloat16_binary16 (t : ℝ) :
    |Model.roundAt FloatFormat.bfloat16 t - t| ≤ 2 ^ (-8 : ℤ) * |t| + 2 ^ (-134 : ℤ) ∧
      |Model.roundAt FloatFormat.binary16 t - t| ≤ 2 ^ (-11 : ℤ) * |t| + 2 ^ (-25 : ℤ) := by
  have hb := Model.abs_roundAt_sub_le_unitRoundoffAt FloatFormat.bfloat16 t
  have hh := Model.abs_roundAt_sub_le_unitRoundoffAt FloatFormat.binary16 t
  rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq] at hb hh
  exact ⟨hb, hh⟩

/-- The left-fold constant `g n` of `binary32` is at most `1 / (1 - m * 2 ^ (-24)) - 1` for
`n ≤ m`. -/
theorem one_add_pow_sub_one_le {n m : ℕ} (hn : n ≤ m) (hm : (m : ℝ) * 16777216⁻¹ < 1) :
    (1 + (16777216 : ℝ)⁻¹) ^ n - 1 ≤ 1 / (1 - m * 16777216⁻¹) - 1 :=
  sub_le_sub_right ((pow_le_pow_right₀ (by norm_num) hn).trans
    (Softmax.Online.one_add_pow_le_inv m (by norm_num) hm)) 1

/-- The left-fold constant `h n` of `binary32` is at most `m / (1 - m * 2 ^ (-24)) * η` for
`n ≤ m`. -/
theorem mul_one_add_pow_mul_le {n m : ℕ} (hn : n ≤ m) (hm : (m : ℝ) * 16777216⁻¹ < 1) {η : ℝ}
    (hη : 0 ≤ η) : n * (1 + (16777216 : ℝ)⁻¹) ^ n * η ≤ m * (1 / (1 - m * 16777216⁻¹)) * η :=
  mul_le_mul_of_nonneg_right (mul_le_mul (by exact_mod_cast hn)
    ((pow_le_pow_right₀ (by norm_num) hn).trans
      (Softmax.Online.one_add_pow_le_inv m (by norm_num) hm))
    (by positivity) (by positivity)) hη

/-- `2 * (exp x - 1) / (exp x + 1) ≤ exp x - 1` for `0 ≤ x`. -/
theorem two_mul_exp_sub_one_div_le {x : ℝ} (hx : 0 ≤ x) :
    2 * (Real.exp x - 1) / (Real.exp x + 1) ≤ Real.exp x - 1 := by
  have h1 : 1 ≤ Real.exp x := Real.one_le_exp hx
  rw [div_le_iff₀ (by linarith)]
  nlinarith

end TorchLean.Roundoff.TransformerBlock
