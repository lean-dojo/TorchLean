/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.OnlineSoftmax
public meta import TorchLean.Tensor.Context
public meta import TorchLean.Tensor.Layers.Softmax

/-!
# Online softmax bounds at checked sizes

These theorems evaluate the closed-form bounds of `TorchLean.Verify.RuntimeApprox.OnlineSoftmax` at
sizes given as exact certificate data. `BlockedClosedForm` is the closed form of the online and the
blocked two-pass softmax, which keep their weights or store them in a narrower format, and
`StoredClosedForm` that of the variants that sum stored weights or, as FlashAttention-2 does,
the unrounded ones. A certificate (`BlockedCertificate`, `StoredCertificate`) fixes the schedule,
the number of keys and blocks, the block size, the unit roundoffs and underflow allowances, a lower
bound on the largest finite value and the bound, for values of magnitude at most one.
`blockedCertificates_hold` and `storedCertificates_hold` prove every certificate of
`blockedCertificates` and `storedCertificates`. `BlockedCertificate.online_output` combines an
online certificate, with any weight rounding within its weight roundoff, and
`StoredCertificate.stored_output` and `StoredCertificate.flash_output` a stored-weight certificate,
with the closed-form theorems into bounds on the computed output in any IEEE format with the
certificate's precision and underflow. The two-pass certificate bounds only the closed form of its
schedule. `binary32` meets their format hypotheses
(`unitRoundoffAt_binary32`, `underflowErrorAt_binary32`, `maxFinite_binary32`), and storing the
weights in `bfloat16` (`roundTo`, `roundTo_contract`) meets the weight roundoff of the `bfloat16`
entry (`unitRoundoffAt_bfloat16`, `underflowErrorAt_bfloat16`). The exponentials and
logarithms are bounded by `exp x ≤ 1 / (1 - x)` and `log 2 < 0.6931471808`, and `norm_num` decides
the remaining rational inequalities in the kernel. The tactic `softmax_bound` proves the blocked
closed form at any sizes this way, through `closed_form_le_of_interval`.
-/

@[expose] public section

namespace TorchLean.Softmax.Online

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open Softmax (onlineAverage)

/-- The largest finite `binary32` value is at least `2 ^ 100`. -/
theorem maxFinite_binary32 :
    (2 : ℝ) ^ 100 ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary32) := by
  rw [Model.toReal_posMaxFinite]
  have hexp : FloatFormat.binary32.maxFiniteExpField = 254 := by decide
  have hmask : FloatFormat.binary32.fracMaskNat = 8388607 := by decide
  have hfrac : FloatFormat.binary32.fracWidth = 23 := rfl
  have hbias : FloatFormat.binary32.exponentBias = 127 := rfl
  have henc : FloatFormat.binary32.encoding = FloatFormat.Encoding.ieee := rfl
  norm_num [hfrac, hbias, henc, Model.bpow, FloatFormat.maxNormalExponent,
    FloatFormat.maxFiniteFracField, Model.pow2_eq_two_pow, hexp, hmask, Formats.Flocq.bpow,
    FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal]

/-- `log (2 ^ k)` is at most `k * 0.6931471808`. -/
theorem log_two_pow_le (k : ℕ) : Real.log ((2 ^ k : ℕ) : ℝ) ≤ k * 0.6931471808 := by
  push_cast
  rw [Real.log_pow]
  exact mul_le_mul_of_nonneg_left Real.log_two_lt_d9.le (Nat.cast_nonneg k)

/-- The unit roundoff of `binary32` is `2 ^ (-24)`. -/
theorem unitRoundoffAt_binary32 : Model.unitRoundoffAt FloatFormat.binary32 = 2 ^ (-24 : ℤ) := by
  rw [Model.unitRoundoffAt_eq]; rfl

/-- The underflow allowance of `binary32` is `2 ^ (-150)`. -/
theorem underflowErrorAt_binary32 :
    Model.underflowErrorAt FloatFormat.binary32 = 2 ^ (-150 : ℤ) := by
  rw [Model.underflowErrorAt_eq]; rfl

/-- The unit roundoff of `bfloat16` is `2 ^ (-8)`. -/
theorem unitRoundoffAt_bfloat16 : Model.unitRoundoffAt FloatFormat.bfloat16 = 2 ^ (-8 : ℤ) := by
  rw [Model.unitRoundoffAt_eq]; rfl

/-- The underflow allowance of `bfloat16` is `2 ^ (-134)`. -/
theorem underflowErrorAt_bfloat16 :
    Model.underflowErrorAt FloatFormat.bfloat16 = 2 ^ (-134 : ℤ) := by
  rw [Model.underflowErrorAt_eq]; rfl

/-- `softmax_bound hmx hLg hPw` proves the budget premise, the range premises and the bound of the
closed form of `onlineAverage_blocks_error`, as `closed_form_le_of_interval` concludes them. The
unit roundoff and the underflow allowance are fixed by equations `u = _` and `η = _` among the
hypotheses, `hmx : M ≤ mx` bounds the largest finite value, and `hLg : log N ≤ Lg` and
`hPw : (1 + u) ^ (B + 1) ≤ Pw` bound the logarithm and the power. The tactic substitutes the
equations, applies `closed_form_le_of_interval` and runs `norm_num` on each of its conditions,
leaving open those that `norm_num` does not prove. -/
macro "softmax_bound " hmx:term:max hLg:term:max hPw:term:max : tactic => `(tactic| (
  subst_vars
  refine closed_form_le_of_interval ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ $hLg $hPw $hmx ?_ ?_ ?_ ?_ ?_ <;>
    try norm_num))

/-! ## The blocked closed form -/

/-- The budget premise, the range premises and the bound `b` of the closed form of a blocked
softmax over `N` keys in `T` blocks of at most `B`, with normalizer and output exponents `cl` and
`co`, weights stored with unit roundoff `uL` and underflow allowance `ηL`, values of magnitude at
most `V`, unit roundoff `u`, underflow allowance `η` and largest finite value `mx`: the conclusion
of `closed_form_le_of_interval`. -/
def BlockedClosedForm (u η uL ηL V mx : ℝ) (N B T : ℕ) (cl co b : ℝ) : Prop :=
  let al := (Real.exp cl - 1) + 2 * u * Real.exp cl * Real.log N
  let ao := (Real.exp co - 1) + 2 * u * Real.exp co * Real.log N
  let ρl := T * residualGrowth u η ^ T * blockResidual u η N B 1 cl η
  let ρo := T * residualGrowth u η ^ T * blockResidual u η N B V co (productResidual u η uL ηL V)
  al + ρl < 1 ∧ (N : ℝ) * 1 * Real.exp cl + ρl ≤ mx ∧ (N : ℝ) * V * Real.exp co + ρo ≤ mx ∧
    (V + V * ao + ρo) / (1 - al - ρl) ≤ mx ∧
    (1 + u) * ((V * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V + η ≤ b

/-- The blocked schedules with a closed-form bound. -/
inductive BlockedSchedule where
  /-- Online softmax (`onlineAverage_blocks_error`): a running maximum rescales the sums at every
  block. -/
  | online
  /-- The blocked two-pass softmax (`onlineAverage_blocks_error_of_max`): the maximum first, then
  blocked sums. -/
  | twoPass

/-- The normalizer and output exponents of a schedule over `T` blocks of at most `B` keys, at unit
roundoff `u` and stored-weight unit roundoff `uL`. -/
def BlockedSchedule.exponents (u uL : ℝ) (B T : ℕ) : BlockedSchedule → ℝ × ℝ
  | .online => (u * (B + 3 * T - 1), u * (B + 3 * T) + uL)
  | .twoPass => (u * (B + T + 1), u * (B + T + 2) + uL)

/-- Exact data of a checked blocked closed form: the schedule, `2 ^ logKeys` keys in `blocks`
blocks of at most `block`, the unit roundoff `u` and underflow allowance `η` of the working format,
those of the stored weights (`uL`, `ηL`, both `0` when the weights stay in the working format), a
largest finite value at least `2 ^ rangeLog`, values of magnitude at most one, and the bound. -/
structure BlockedCertificate where
  /-- The schedule. -/
  schedule : BlockedSchedule
  /-- The number of keys is `2 ^ logKeys`. -/
  logKeys : ℕ
  /-- The largest block. -/
  block : ℕ
  /-- The number of blocks. -/
  blocks : ℕ
  /-- The unit roundoff of the working format. -/
  u : ℚ
  /-- The underflow allowance of the working format. -/
  η : ℚ
  /-- The unit roundoff of the stored weights. -/
  uL : ℚ
  /-- The underflow allowance of the stored weights. -/
  ηL : ℚ
  /-- The largest finite value is at least `2 ^ rangeLog`. -/
  rangeLog : ℕ
  /-- The bound. -/
  bound : ℚ

/-- The closed form of `c` at a largest finite value `mx`. -/
def BlockedCertificate.Holds (c : BlockedCertificate) (mx : ℝ) : Prop :=
  BlockedClosedForm c.u c.η c.uL c.ηL 1 mx (2 ^ c.logKeys) c.block c.blocks
    (c.schedule.exponents c.u c.uL c.block c.blocks).1
    (c.schedule.exponents c.u c.uL c.block c.blocks).2 c.bound

/-- The checked blocked closed forms, all at the unit roundoff `2 ^ (-24)` and underflow allowance
`2 ^ (-150)` of `binary32` and a largest finite value at least `2 ^ 100`: online softmax over 4096
keys in blocks of 128 within `2.9e-5`, the same with weights stored in `bfloat16` (unit roundoff
`2 ^ (-8)`, underflow allowance `2 ^ (-134)`) within `0.004`, the blocked two-pass softmax over 4096
keys in blocks of 128 within `2.2e-5`, one block of 4096 keys (the two-pass softmax with sequential
sums) within `0.000492`, online softmax over 16384 keys in blocks of 128 within `6.4e-5`, and
online softmax over 1024 keys in blocks of 64 within `1.6e-5`. -/
def blockedCertificates : List BlockedCertificate :=
  [⟨.online, 12, 128, 32, 1 / 2 ^ 24, 1 / 2 ^ 150, 0, 0, 100, 29 / 1000000⟩,
    ⟨.online, 12, 128, 32, 1 / 2 ^ 24, 1 / 2 ^ 150, 1 / 2 ^ 8, 1 / 2 ^ 134, 100, 4 / 1000⟩,
    ⟨.twoPass, 12, 128, 32, 1 / 2 ^ 24, 1 / 2 ^ 150, 0, 0, 100, 22 / 1000000⟩,
    ⟨.online, 12, 4096, 1, 1 / 2 ^ 24, 1 / 2 ^ 150, 0, 0, 100, 492 / 1000000⟩,
    ⟨.online, 14, 128, 128, 1 / 2 ^ 24, 1 / 2 ^ 150, 0, 0, 100, 64 / 1000000⟩,
    ⟨.online, 10, 64, 16, 1 / 2 ^ 24, 1 / 2 ^ 150, 0, 0, 100, 16 / 1000000⟩]

/-- Every certificate of `blockedCertificates` holds at every largest finite value at least
`2 ^ rangeLog`. -/
theorem blockedCertificates_hold :
    ∀ c ∈ blockedCertificates, ∀ {mx : ℝ}, (2 : ℝ) ^ c.rangeLog ≤ mx → c.Holds mx := by
  simp only [blockedCertificates, List.mem_cons, List.not_mem_nil, or_false]
  rintro c (rfl | rfl | rfl | rfl | rfl | rfl) mx hmx <;>
    simp only [BlockedCertificate.Holds, BlockedSchedule.exponents]
  · softmax_bound hmx (log_two_pow_le 12) le_rfl
  · softmax_bound hmx (log_two_pow_le 12) le_rfl
  · softmax_bound hmx (log_two_pow_le 12) le_rfl
  · softmax_bound hmx (log_two_pow_le 12)
      (one_add_pow_le_inv (4096 + 1) (by norm_num) (by norm_num))
  · softmax_bound hmx (log_two_pow_le 14) le_rfl
  · softmax_bound hmx (log_two_pow_le 10) le_rfl

/-! ## The stored-weight closed form -/

/-- The range premises, the budget premise and the bound `b` of the closed form of
`onlineAverage_roundTo_error` (`V' = V`) and `onlineAverage_id_roundTo_error`
(`V' = V (1 + uL + N ηL)`): `N` keys in `T` blocks of at most `B`, values of magnitude at most
`V`, unit roundoff `u`, underflow allowance `η` and largest finite value `mx`. -/
def StoredClosedForm (u η V V' mx : ℝ) (N B T : ℕ) (b : ℝ) : Prop :=
  let al := Real.exp (u * (B + 2 * T)) - 1
  let ao := Real.exp (u * (B + 1 + 2 * T)) - 1
  let ρl := T * (1 + u) ^ (2 * T) * η
  let ρo := T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η))
  (N : ℝ) * Real.exp (u * (B + 2 * T)) + ρl ≤ mx ∧
    (N : ℝ) * V * Real.exp (u * (B + 1 + 2 * T)) + ρo ≤ mx ∧ al + ρl < 1 ∧
    (V' + V' * ao + ρo) / (1 - al - ρl) ≤ mx ∧
    (1 + u) * ((V' * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V' + η ≤ b

/-- `stored_closed_form_le_of_bounds` with `exp x ≤ 1 / (1 - x)` and
`(1 + u) ^ n ≤ 1 / (1 - n u)`: the stored closed form follows from five inequalities, between
rationals when `u`, `η`, `V`, `V'`, `mx` and `b` are. -/
theorem storedClosedForm_of_interval {u η V V' mx b : ℝ} {N B T : ℕ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hV : 0 ≤ V) (hV' : 0 ≤ V') (hcl : u * (B + 2 * T) < 1) (hco : u * (B + 1 + 2 * T) < 1)
    (hT : ((2 * T : ℕ) : ℝ) * u < 1) (hB : (B : ℝ) * u < 1) :
    let Ecl := 1 / (1 - u * (B + 2 * T))
    let Eco := 1 / (1 - u * (B + 1 + 2 * T))
    let ρl' := T * (1 / (1 - ((2 * T : ℕ) : ℝ) * u)) * η
    let ρo' := T * (1 / (1 - ((2 * T : ℕ) : ℝ) * u)) * (η + 1 / (1 - B * u) * (B * η))
    (Ecl - 1) + ρl' < 1 → N * Ecl + ρl' ≤ mx → N * V * Eco + ρo' ≤ mx →
      (V' + V' * (Eco - 1) + ρo') / (1 - (Ecl - 1) - ρl') ≤ mx →
      (1 + u) * ((V' * ((Eco - 1) + (Ecl - 1) + ρl') + ρo') / (1 - (Ecl - 1) - ρl')) + u * V' +
          η ≤ b →
      StoredClosedForm u η V V' mx N B T b := by
  intro Ecl Eco ρl' ρo' h1 h2 h3 h4 h5
  have hB0 : (0 : ℝ) ≤ B := Nat.cast_nonneg B
  have hT0 : (0 : ℝ) ≤ T := Nat.cast_nonneg T
  obtain ⟨k1, k2, k3, k4, k5⟩ := stored_closed_form_le_of_bounds (N := N) (V := V) (V' := V')
    hu hη hV hV' (Real.exp_bound_div_one_sub_of_interval (by positivity) hcl)
    (Real.exp_bound_div_one_sub_of_interval (by positivity) hco)
    (one_add_pow_le_inv (2 * T) hu hT) (one_add_pow_le_inv B hu hB) h1
  show _ ∧ _ ∧ _ ∧ _ ∧ _
  exact ⟨k2.trans h2, k3.trans h3, k1, k4.trans h4, k5.trans h5⟩

/-- Exact data of a checked stored-weight closed form: `keys` keys in `blocks` blocks of at most
`block`, the unit roundoff `u` and underflow allowance `η` of the working format, the bound `scale`
of the weighted sum's values (`1` when the normalizer sums the stored weights, `1 + uL + keys ηL`
for FlashAttention-2's algorithm with stored-weight unit roundoff `uL` and underflow allowance
`ηL`), a largest finite value at least `2 ^ rangeLog`, values of magnitude at most one, and the
bound. -/
structure StoredCertificate where
  /-- The number of keys. -/
  keys : ℕ
  /-- The largest block. -/
  block : ℕ
  /-- The number of blocks. -/
  blocks : ℕ
  /-- The unit roundoff of the working format. -/
  u : ℚ
  /-- The underflow allowance of the working format. -/
  η : ℚ
  /-- The bound of the weighted sum's values. -/
  scale : ℚ
  /-- The largest finite value is at least `2 ^ rangeLog`. -/
  rangeLog : ℕ
  /-- The bound. -/
  bound : ℚ

/-- The closed form of `c` at a largest finite value `mx`. -/
def StoredCertificate.Holds (c : StoredCertificate) (mx : ℝ) : Prop :=
  StoredClosedForm c.u c.η 1 c.scale mx c.keys c.block c.blocks c.bound

/-- The checked stored-weight closed forms, over 4096 keys in 32 blocks of at most 128 at the unit
roundoff `2 ^ (-24)` and underflow allowance `2 ^ (-150)` of `binary32` and a largest finite value
at least `2 ^ 100`: the variant that sums its stored weights within `2.31e-5`, and
FlashAttention-2's algorithm with `bfloat16` weights (`scale = 1 + 2 ^ (-8) + 4096 · 2 ^ (-134)`)
within `2.32e-5`. -/
def storedCertificates : List StoredCertificate :=
  [⟨4096, 128, 32, 1 / 2 ^ 24, 1 / 2 ^ 150, 1, 100, 231 / 10000000⟩,
    ⟨4096, 128, 32, 1 / 2 ^ 24, 1 / 2 ^ 150, 1 + 1 / 2 ^ 8 + 4096 / 2 ^ 134, 100,
      232 / 10000000⟩]

/-- Every certificate of `storedCertificates` holds at every largest finite value at least
`2 ^ rangeLog`. -/
theorem storedCertificates_hold :
    ∀ c ∈ storedCertificates, ∀ {mx : ℝ}, (2 : ℝ) ^ c.rangeLog ≤ mx → c.Holds mx := by
  simp only [storedCertificates, List.mem_cons, List.not_mem_nil, or_false]
  rintro c (rfl | rfl) mx hmx <;> simp only [StoredCertificate.Holds] <;>
    refine storedClosedForm_of_interval (by norm_num) (by norm_num) zero_le_one (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (le_trans (by norm_num) hmx) (le_trans (by norm_num) hmx) (le_trans (by norm_num) hmx)
      (by norm_num)

/-! ## Bounds on the computed output -/

section Output

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

/-- Online softmax over the `2 ^ c.logKeys` keys of a checked online certificate `c`, in blocks of
`c.block` (`c.blocks` of them), that passes its weights through `round` within the unit roundoff
`c.uL` and underflow allowance `c.ηL` (`id` when they stay in the working format, `roundTo low`
when they are stored in `low`, `roundTo_contract`), in any IEEE format with the unit roundoff and
underflow allowance of `c` and a largest finite value at least `2 ^ c.rangeLog`, with scores of
magnitude at most `K` (`2 K` at most the largest finite value and `2 K u ≤ 1`) and values of
magnitude at most one, is finite and within `c.bound` of the softmax average. -/
theorem BlockedCertificate.online_output (c : BlockedCertificate) (hc : c ∈ blockedCertificates)
    (hs : c.schedule = .online) (hblock : 0 < c.block)
    (hblocks : c.blocks = (2 ^ c.logKeys + c.block - 1) / c.block)
    (hformat : format.isIEEE = true) (hu : Model.unitRoundoffAt format = c.u)
    (hη : Model.underflowErrorAt format = c.η)
    (hmx : (2 : ℝ) ^ c.rangeLog ≤ Model.toReal (Model.posMaxFinite format))
    (round : ExecFloat (Configured.Family format code plan) →
      ExecFloat (Configured.Family format code plan))
    (hround : ∀ x : ExecFloat (Configured.Family format code plan),
      ExecFloat.Binary.isFinite x = true → ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 →
      ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1 ∧
        |ExecFloat.Binary.toReal (round x) - ExecFloat.Binary.toReal x| ≤
          c.uL * |ExecFloat.Binary.toReal x| + c.ηL) {K : ℝ}
    (hK : 2 * K ≤ Model.toReal (Model.posMaxFinite format))
    (hKu : 2 * K * Model.unitRoundoffAt format ≤ 1)
    (first : ExecFloat (Configured.Family format code plan) ×
      ExecFloat (Configured.Family format code plan))
    (rest : List (ExecFloat (Configured.Family format code plan) ×
      ExecFloat (Configured.Family format code plan)))
    (hlen : (first :: rest).length = 2 ^ c.logKeys)
    (hkeys : ∀ e ∈ first :: rest, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      |ExecFloat.Binary.toReal e.2| ≤ 1) :
    let M := (first :: rest).foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal first.1)
    let S := ((first :: rest).map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let O := ((first :: rest).map fun e =>
      Real.exp (ExecFloat.Binary.toReal e.1 - M) * ExecFloat.Binary.toReal e.2).sum
    ExecFloat.Binary.isFinite (onlineAverage
        (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id round first.1
        (List.toChunks c.block (first :: rest))) = true ∧
      |ExecFloat.Binary.toReal (onlineAverage
          (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id round first.1
          (List.toChunks c.block (first :: rest))) - O / S| ≤ c.bound := by
  intro M S O
  have hL : (0 : ℝ) ≤ c.uL ∧ (0 : ℝ) ≤ c.ηL := by
    simp only [blockedCertificates, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl <;> norm_num
  have main := onlineAverage_blocks_error hformat round hL.1 hL.2 hround hblock first rest hK hKu
    zero_le_one hkeys
  simp only [hlen, ← hblocks, hu, hη] at main
  have hold := blockedCertificates_hold c hc hmx
  simp only [BlockedCertificate.Holds, BlockedClosedForm, hs, BlockedSchedule.exponents] at hold
  obtain ⟨h1, h2, h3, h4, h5⟩ := hold
  obtain ⟨hfinite, hbound⟩ := main h2 h3 h1 h4
  exact ⟨hfinite, hbound.trans h5⟩

/-- Online softmax over the keys of a checked certificate `c` with `c.scale = 1`, in `c.blocks`
blocks of at most `c.block`, that stores its weights in an IEEE format `low` whose grid the working
format contains and sums the stored weights, in any IEEE format with the unit roundoff and underflow
allowance of `c` and a largest finite value at least `2 ^ c.rangeLog`, with scores of magnitude at
most `K` (`2 K` at most the largest finite value) and values in `[lo, hi]` of magnitude at most one,
is finite and within `c.bound` of some `z ∈ [lo, hi]`. -/
theorem StoredCertificate.stored_output (c : StoredCertificate) (hc : c ∈ storedCertificates)
    (hscale : c.scale = 1) (hformat : format.isIEEE = true)
    (hu : Model.unitRoundoffAt format = c.u) (hη : Model.underflowErrorAt format = c.η)
    (hmx : (2 : ℝ) ^ c.rangeLog ≤ Model.toReal (Model.posMaxFinite format)) {low : FloatFormat}
    (hlow : low.isIEEE = true) (hfrac : low.fracWidth ≤ format.fracWidth)
    (hmin : format.minSubnormalExponent ≤ low.minSubnormalExponent) {K : ℝ}
    (hK : 2 * K ≤ Model.toReal (Model.posMaxFinite format))
    (start : ExecFloat (Configured.Family format code plan))
    (blocks : List (List (ExecFloat (Configured.Family format code plan) ×
      ExecFloat (Configured.Family format code plan)))) {lo hi : ℝ}
    (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K)
    (hstart_le : ∃ e ∈ blocks.flatten, ExecFloat.Binary.toReal start ≤ ExecFloat.Binary.toReal e.1)
    (hN : blocks.flatten.length ≤ c.keys) (hB : ∀ block ∈ blocks, block.length ≤ c.block)
    (hT : blocks.length = c.blocks)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ 1) :
    ∃ z ∈ Set.Icc lo hi,
      ExecFloat.Binary.isFinite (onlineAverage
        (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) (roundTo low) (roundTo low) start
        blocks) = true ∧
      |ExecFloat.Binary.toReal (onlineAverage
          (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) (roundTo low) (roundTo low) start
          blocks) - z| ≤ c.bound := by
  have main := onlineAverage_roundTo_error hformat hlow hfrac hmin start blocks hK zero_le_one
    hstart hstartK hstart_le hN hB hT hkeys
  have hold := storedCertificates_hold c hc hmx
  simp only [StoredCertificate.Holds, StoredClosedForm, hscale, Rat.cast_one, ← hu, ← hη] at hold
  obtain ⟨h1, h2, h3, h4, h5⟩ := hold
  obtain ⟨z, hz, hfinite, hbound⟩ := main h1 h2 h3 h4
  exact ⟨z, hz, hfinite, hbound.trans h5⟩

/-- FlashAttention-2's algorithm over the keys of a checked certificate `c`, in `c.blocks` blocks of
at most `c.block`, the normalizer summed from the unrounded weights and the weights stored in an
IEEE format `low` whose grid the working format contains, with `c.scale = 1 + uL + c.keys ηL` for
the unit roundoff `uL` and underflow allowance `ηL` of `low`, under the hypotheses of
`StoredCertificate.stored_output`, is finite and within `c.bound` of `β z` with `z ∈ [lo, hi]` and
`|β - 1| ≤ c.scale - 1`. -/
theorem StoredCertificate.flash_output (c : StoredCertificate) (hc : c ∈ storedCertificates)
    (hformat : format.isIEEE = true)
    (hu : Model.unitRoundoffAt format = c.u) (hη : Model.underflowErrorAt format = c.η)
    (hmx : (2 : ℝ) ^ c.rangeLog ≤ Model.toReal (Model.posMaxFinite format)) {low : FloatFormat}
    (hlow : low.isIEEE = true) (hfrac : low.fracWidth ≤ format.fracWidth)
    (hmin : format.minSubnormalExponent ≤ low.minSubnormalExponent)
    (hscale : 1 + Model.unitRoundoffAt low + c.keys * Model.underflowErrorAt low = c.scale)
    {K : ℝ} (hK : 2 * K ≤ Model.toReal (Model.posMaxFinite format))
    (start : ExecFloat (Configured.Family format code plan))
    (blocks : List (List (ExecFloat (Configured.Family format code plan) ×
      ExecFloat (Configured.Family format code plan)))) {lo hi : ℝ}
    (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K)
    (hstart_le : ∃ e ∈ blocks.flatten, ExecFloat.Binary.toReal start ≤ ExecFloat.Binary.toReal e.1)
    (hN : blocks.flatten.length ≤ c.keys) (hB : ∀ block ∈ blocks, block.length ≤ c.block)
    (hT : blocks.length = c.blocks)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ 1) :
    ∃ β z : ℝ, z ∈ Set.Icc lo hi ∧ |β - 1| ≤ c.scale - 1 ∧
      ExecFloat.Binary.isFinite (onlineAverage
        (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id (roundTo low) start blocks) = true ∧
      |ExecFloat.Binary.toReal (onlineAverage
          (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id (roundTo low) start blocks) -
        β * z| ≤ c.bound := by
  have main := onlineAverage_id_roundTo_error hformat hlow hfrac hmin start blocks hK zero_le_one
    hstart hstartK hstart_le hN hB hT hkeys
  have hV' : (1 : ℝ) * (1 + Model.unitRoundoffAt low + c.keys * Model.underflowErrorAt low) =
      c.scale := by rw [one_mul, hscale]
  simp only [hV'] at main
  have hold := storedCertificates_hold c hc hmx
  simp only [StoredCertificate.Holds, StoredClosedForm, ← hu, ← hη] at hold
  obtain ⟨h1, h2, h3, h4, h5⟩ := hold
  obtain ⟨β, z, hz, hβ, hfinite, hbound⟩ := main h1 h2 h3 h4
  refine ⟨β, z, hz, ?_, hfinite, hbound.trans h5⟩
  rw [← hscale]
  linarith

end Output

end TorchLean.Softmax.Online
