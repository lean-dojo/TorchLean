/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Floats.IEEE754
public import TorchLean.Verify.UniversalApproximation.Rounded
public import TorchLean.Tensor.ConfiguredBinary

/-!
# Executable ReLU approximation for configured IEEE formats

The hinge network `hingeFun` is evaluated at the values of a configured `FloatFormat`, storage
plan and `ModelCodec`. With `format.isIEEE = true`, finite intermediates and a finite output, the
evaluation read as reals is `hingeFun` in `Rounded format`, in the same fold order, at the rounded
embeddings of the parameters and the input it reads; a value it does not read, such as the input of
a network of width zero, need not be finite. The error bounds combine real approximation, parameter
quantization and arithmetic rounding error. On configured values `relu x` is IEEE `maximum x 0`
(`relu_eq_max_binary`).

`HingeSumFinite` records the finite intermediates. `HingeSumBounds` gives sufficient bounds on the
exact subtractions, products and partial sums, from which FloatLib's range theorems build that
witness. `relu_Icc_binary_of_bounds` is the three-term error theorem with these bounds in place of
its finiteness premise and with bounds on the parameter errors in place of its quantization premise.
The dyadic quantization bounds use the rounding of the selected format and its half-ulp bound.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite ofModel toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

namespace TorchLean.UniversalApproximation

open FloatLib.Floats.Formats.BinaryInterchange

open UniversalApproximation.Rounded
open Activation (relu)

noncomputable section

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

open IEEE754

-- Executable values are read as reals only through the bridge lemmas of
-- `TorchLean.Verify.Floats.IEEE754`, never by unfolding `toModel` and `Model.toReal`
-- in `simp`.

/-! ## Embedding configured binary values into the rounded-real model -/

/-- Pointwise embedding of a vector of finite `Value` values into the rounded-real model, by
`IEEE754.toRounded`. -/
@[inline] def toRoundedVec {n : ℕ} (v : Fin n → Value) (finite : ∀ i, isFinite (v i) = true) :
    Fin n → Rounded format := fun i =>
  toRounded (v i) (finite i)

/-! ## ReLU on configured binary values -/

/-- On configured binary values `relu x` is IEEE 754 `maximum x 0`. The zero test of
`relu` is IEEE equality, which also holds at `-0`, and `maximum (-0) (+0) = +0`. -/
theorem relu_eq_max_binary (x : Value) : relu x = max x 0 := by
  unfold Activation.relu
  split
  · rename_i h
    obtain ⟨hfin, hreal⟩ := ExecFloat.Binary.beq_zero_iff.1 h
    have hzero : Model.isZero (toModel x) = true :=
      (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hfin).2 hreal
    apply ExecFloat.Binary.toModel_inj.1
    rw [ExecFloat.Binary.toModel_max, Model.maximum_of_isZero hzero ExecFloat.Binary.isZero_zero,
      toModel_zero, Model.signBit_zero]
    simp
  · rfl

/-! ## A finiteness witness for IEEE evaluation (no NaN/Inf intermediates) -/

/-- Every step of the left fold of `step` from `acc` over `xs` satisfies `ok` at the accumulator
it starts from, and the final accumulator satisfies `last`. -/
def FoldlAll {σ ι : Type} (step : σ → ι → σ) (ok : σ → ι → Prop) (last : σ → Prop) :
    σ → List ι → Prop
  | acc, [] => last acc
  | acc, i :: xs => ok acc i ∧ FoldlAll step ok last (step acc i) xs

/-- `FoldlAll` is decided along the fold from decisions of its step and final conditions. -/
instance FoldlAll.decidable {σ ι : Type} {step : σ → ι → σ} {ok : σ → ι → Prop}
    {last : σ → Prop} [∀ a i, Decidable (ok a i)] [DecidablePred last] :
    ∀ (acc : σ) (xs : List ι), Decidable (FoldlAll step ok last acc xs)
  | acc, [] => inferInstanceAs (Decidable (last acc))
  | acc, i :: xs =>
      have := FoldlAll.decidable (step := step) (ok := ok) (last := last) (step acc i) xs
      inferInstanceAs (Decidable (ok acc i ∧ FoldlAll step ok last (step acc i) xs))

/-- An invariant `P` of the accumulator that turns each `ok` step into an `ok'` step kept by
`step`, and `last` into `last'`, carries `FoldlAll` to the new conditions on the same fold. -/
theorem FoldlAll.imp {σ ι : Type} {step : σ → ι → σ} {ok ok' : σ → ι → Prop}
    {last last' : σ → Prop} (P : σ → Prop)
    (hok : ∀ a i, P a → ok a i → ok' a i ∧ P (step a i))
    (hlast : ∀ a, P a → last a → last' a) {acc : σ} {xs : List ι} (hP : P acc)
    (h : FoldlAll step ok last acc xs) : FoldlAll step ok' last' acc xs := by
  induction xs generalizing acc with
  | nil => exact hlast acc hP h
  | cons i xs ih =>
      obtain ⟨hi, hrest⟩ := h
      obtain ⟨hi', hP'⟩ := hok acc i hP hi
      exact ⟨hi', ih hP' hrest⟩

/-- The final accumulator of a `FoldlAll` fold satisfies `last`. -/
theorem FoldlAll.last_foldl {σ ι : Type} {step : σ → ι → σ} {ok : σ → ι → Prop}
    {last : σ → Prop} {acc : σ} {xs : List ι} (h : FoldlAll step ok last acc xs) :
    last (xs.foldl step acc) := by
  induction xs generalizing acc with
  | nil => exact h
  | cons i xs ih => exact ih h.2

/--
Every intermediate of the hinge fold is finite: no subtraction, ReLU, product, or partial sum
overflows to an infinity or produces a NaN.

It is a `FoldlAll` whose conditions are finiteness tests, so `FoldlAll.decidable` decides it on
concrete inputs.
-/
abbrev HingeSumFinite {n : ℕ} (t c : Fin n → Value) (x : Value) : Value → List (Fin n) → Prop :=
  FoldlAll (fun acc i => acc + hingeTerm c t x i)
    (fun acc i => isFinite (x - t i) = true ∧ isFinite (hingeTerm c t x i) = true ∧
      isFinite (acc + hingeTerm c t x i) = true)
    (fun acc => isFinite acc = true)

/-!
### Discharging `HingeSumFinite` for *concrete* networks by computation

In a typical verification workflow `t`, `c` and `x` are concrete configured binary constants from
a lowered model artifact. Then the easiest way to satisfy a `HingeSumFinite …` hypothesis is to
run the configured binary kernel and check finiteness at every intermediate.
`FoldlAll.decidable` walks the fold, so a true concrete instance closes by computation:

```lean
  have hSum : HingeSumFinite t c x (0 : Value) (List.finRange n) := by
    decide
```

A computation covers one input at a time. A proof for every `x` goes through `HingeSumBounds`
and `hingeSumFinite_of_bounds`.
-/

/-! ## Sufficient range bounds for finite intermediates -/

/-- Range bounds along the executable fold: at each index the exact difference, product and sum
of the executed operands are at most the largest finite value `Model.posMaxFinite format` in
magnitude. With no index left there is nothing to bound. -/
abbrev HingeSumBounds {n : ℕ} (t c : Fin n → Value) (x : Value) : Value → List (Fin n) → Prop :=
  FoldlAll (fun acc i => acc + hingeTerm c t x i)
    (fun acc i =>
      |(toModel x).toReal - (toModel (t i)).toReal| ≤ (Model.posMaxFinite format).toReal ∧
      |(toModel (c i)).toReal| * |(toModel (relu (x - t i))).toReal| ≤
        (Model.posMaxFinite format).toReal ∧
      |(toModel acc).toReal + (toModel (hingeTerm c t x i)).toReal| ≤
        (Model.posMaxFinite format).toReal)
    (fun _ => True)

/-- For an IEEE format, a finite input, finite knots and coefficients, and a finite starting
accumulator, the range bounds of `HingeSumBounds` rule out every exceptional intermediate. -/
theorem hingeSumFinite_of_bounds (hformat : format.isIEEE = true) {n : ℕ}
    {t c : Fin n → Value} {x acc : Value} {xs : List (Fin n)}
    (hx : isFinite x = true) (ht : ∀ i, isFinite (t i) = true)
    (hc : ∀ i, isFinite (c i) = true) (hbound : HingeSumBounds t c x acc xs) :
    isFinite acc = true → HingeSumFinite t c x acc xs := by
  refine fun hacc => FoldlAll.imp (fun acc => isFinite acc = true) ?_ (fun _ h _ => h) hacc hbound
  rintro acc i hacc ⟨hsub, hmul, hadd⟩
  have hs : isFinite (x - t i) = true := by
    change Model.isFinite (toModel (x - t i)) = true
    rw [ExecFloat.Binary.toModel_hSub x (t i)]
    exact Model.isFinite_sub_of_abs_toReal_sub_le_posMaxFinite
      (toModel x) (toModel (t i)) hformat hx (ht i) hsub
  have hr : isFinite (relu (x - t i)) = true := by
    rw [relu_eq_max_binary]
    exact ExecFloat.Binary.isFinite_max hs ExecFloat.Binary.isFinite_zero
  have hm : isFinite (hingeTerm c t x i) = true := by
    change Model.isFinite (toModel (c i * relu (x - t i))) = true
    rw [ExecFloat.Binary.toModel_hMul (c i) (relu (x - t i))]
    exact Model.isFinite_mul_of_abs_mul_le_posMaxFinite _ _ hformat (hc i) hr hmul
  have ha : isFinite (acc + hingeTerm c t x i) = true := by
    change Model.isFinite (toModel (acc + hingeTerm c t x i)) = true
    rw [ExecFloat.Binary.toModel_hAdd acc (hingeTerm c t x i)]
    exact Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite _ _ hformat hacc hm hadd
  exact ⟨⟨hs, hm, ha⟩, ha⟩

/-- Range bounds on the fold and on the final bias addition give `HingeSumFinite` over the fold
and a finite output `hingeFun t c b x`, for an IEEE format with finite input and parameters. -/
theorem isFinite_hingeFun_of_bounds (hformat : format.isIEEE = true) {n : ℕ}
    {t c : Fin n → Value} {b x : Value}
    (hx : isFinite x = true) (ht : ∀ i, isFinite (t i) = true)
    (hc : ∀ i, isFinite (c i) = true) (hb : isFinite b = true)
    (hbound : HingeSumBounds t c x (0 : Value) (List.finRange n))
    (hout : |(toModel (hingeSum c t x)).toReal + (toModel b).toReal| ≤
      (Model.posMaxFinite format).toReal) :
    HingeSumFinite t c x (0 : Value) (List.finRange n) ∧
      isFinite (hingeFun t c b x) = true := by
  have hsum :=
    hingeSumFinite_of_bounds hformat hx ht hc hbound ExecFloat.Binary.isFinite_zero
  refine ⟨hsum, ?_⟩
  change Model.isFinite (toModel (hingeSum c t x + b)) = true
  rw [ExecFloat.Binary.toModel_hAdd (hingeSum c t x) b]
  exact Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite _ _ hformat
    (by
      change isFinite (hingeSum c t x) = true
      simpa only [hingeSum, Fin.foldl_eq_foldl_finRange] using FoldlAll.last_foldl hsum) hb hout

/-! ## Refinement to rounded-real execution -/

/-- On a finite configured value `x`, `relu x` read as a rounded real is the ReLU of
`toRounded x hx`: by `relu_eq_max_binary` it is IEEE `maximum x 0`, which is `max` on finite
operands. -/
private theorem toRounded_relu {x : Value} (hx : isFinite x = true)
    (hrelu : isFinite (relu x) = true) :
    toRounded (relu x) hrelu = relu (toRounded x hx) := by
  rw [show toRounded (relu x) hrelu =
      toRounded (max x 0) (ExecFloat.Binary.isFinite_max hx ExecFloat.Binary.isFinite_zero) from
      congrArg (fun v : Value => (⟨(toModel v).toReal⟩ : Rounded format)) (relu_eq_max_binary x),
    toRounded_max hx ExecFloat.Binary.isFinite_zero, toRounded_zero, Activation.relu_eq_max]

/-- With a finite difference `x - tᵢ` and a finite product, one executable hinge term read as a
rounded real is the rounded-real hinge term at the embeddings of the knot, the coefficient and the
input it reads, which those two results make finite. -/
private theorem toRounded_hingeTerm (hformat : format.isIEEE = true) {n : ℕ}
    {t c : Fin n → Value} {x : Value} {i : Fin n} {tR cR : Fin n → Rounded format}
    {xR : Rounded format} (hsub : isFinite (x - t i) = true)
    (hmul : isFinite (hingeTerm c t x i) = true) (ht : ∀ h, tR i = toRounded (t i) h)
    (hc : ∀ h, cR i = toRounded (c i) h) (hx : ∀ h, xR = toRounded x h) :
    toRounded (hingeTerm c t x i) hmul = hingeTerm cR tR xR i := by
  change toRounded (c i * relu (x - t i)) hmul = cR i * relu (xR - tR i)
  rw [toRounded_mul hmul hformat,
    toRounded_relu hsub (ExecFloat.Binary.isFinite_of_isFinite_mul hmul hformat).2,
    toRounded_sub hsub hformat, ← ht, ← hc, ← hx]

/--
Refine an executable hinge-term fold to the rounded-real fold with the same order.

Given a `HingeSumFinite` witness for the index list `xs` and start accumulator `acc`, the fold read
through `toReal` is the rounded-real fold from rounded knots `tR`, coefficients `cR`, input `xR` and
start `accR` that are the embeddings `toRounded` of the executable ones wherever those are finite.
Only the knots and coefficients at the indices of `xs` are constrained, and the input only for a
nonempty `xs`, as the fold reads no others: an empty fold reads no input. The witness makes them and
the start finite. Floating-point addition is not associative, so the statement keeps the fold order
of `xs` and never passes to an unordered finite sum.
-/
theorem HingeSumFinite.toReal_fold (hformat : format.isIEEE = true) {n : ℕ}
    (t c : Fin n → Value) (x : Value) {acc : Value} {xs : List (Fin n)}
    (hfin : HingeSumFinite t c x acc xs) {tR cR : Fin n → Rounded format}
    {xR accR : Rounded format} (ht : ∀ i ∈ xs, ∀ h, tR i = toRounded (t i) h)
    (hc : ∀ i ∈ xs, ∀ h, cR i = toRounded (c i) h) (hx : xs ≠ [] → ∀ h, xR = toRounded x h)
    (hacc : ∀ h, accR = toRounded acc h) :
    (toModel (xs.foldl (fun acc i => acc + hingeTerm c t x i) acc)).toReal =
      (xs.foldl (fun accRounded i => accRounded + hingeTerm cR tR xR i) accR).val := by
  induction xs generalizing acc accR with
  | nil => rw [hacc hfin]; rfl
  | cons i xs ih =>
      obtain ⟨⟨hsub, hmul, hadd⟩, hrest⟩ := hfin
      simp only [List.foldl_cons]
      refine ih hrest (fun j hj => ht j (List.mem_cons_of_mem i hj))
        (fun j hj => hc j (List.mem_cons_of_mem i hj)) (fun _ => hx (List.cons_ne_nil i xs))
        fun h => ?_
      rw [toRounded_add h hformat, hacc (ExecFloat.Binary.isFinite_of_isFinite_add h hformat).1,
        toRounded_hingeTerm hformat hsub hmul (ht i List.mem_cons_self) (hc i List.mem_cons_self)
          (hx (List.cons_ne_nil i xs))]

/--
Refine the whole executable hinge network to the rounded-real network.

With a `HingeSumFinite` witness for the fold and a finite output, the executable result read through
`toReal` is the value of `hingeFun` in `Rounded format` at rounded parameters `tR`, `cR`, `bR` and
input `xR` that are the embeddings `toRounded` of the executable ones wherever those are finite,
the input only for a network with a hinge: a network of width zero reads no input. The witness and
the output make every knot, coefficient and the bias finite. With finiteness proofs,
`toRoundedVec t ht`, `toRoundedVec c hc`, `toRounded b hb` and `toRounded x hx` are such parameters
and input. The proof composes the fold refinement with the rounded bias addition.
-/
theorem toReal_hingeFun (hformat : format.isIEEE = true) {n : ℕ}
    (t c : Fin n → Value) (b x : Value)
    (hSum :
      HingeSumFinite t c x (0 : Value) (List.finRange n))
    (hOut : isFinite (hingeFun t c b x) = true) {tR cR : Fin n → Rounded format}
    {bR xR : Rounded format} (ht : ∀ i h, tR i = toRounded (t i) h)
    (hc : ∀ i h, cR i = toRounded (c i) h) (hb : ∀ h, bR = toRounded b h)
    (hx : n ≠ 0 → ∀ h, xR = toRounded x h) :
    (toModel (hingeFun t c b x)).toReal = (hingeFun tR cR bR xR).val := by
  have hsum : (toModel (hingeSum c t x)).toReal = (hingeSum cR tR xR).val := by
    simpa only [hingeSum, Fin.foldl_eq_foldl_finRange] using
      hSum.toReal_fold hformat t c x (fun i _ => ht i) (fun i _ => hc i)
        (fun hne => hx fun h0 => hne (by subst h0; exact List.finRange_zero))
        (accR := 0) fun _ => toRounded_zero.symm
  change (toRounded (hingeSum c t x + b) hOut).val = (hingeSum cR tR xR + bR).val
  rw [toRounded_add hOut hformat, ← hb]
  exact congrArg (fun v => Model.roundAt format (v + bR.val)) hsum

/-! ## Configured binary error bound inherited from the rounded-real bound -/

/--
Lift the rounded-real hinge-network error bound to executable evaluation.

Under the finiteness witnesses, `toReal_hingeFun` identifies the executable result with the
rounded-real model, whose bound `hingeFunErrorBound format` against `hingeFun` over `ℝ` at the
`toReal` values of the parameters and the input then applies unchanged.
-/
theorem hingeFun_abs_error_binary (hformat : format.isIEEE = true) {n : ℕ}
    (t c : Fin n → Value) (b x : Value) (ht : ∀ i, isFinite (t i) = true)
    (hc : ∀ i, isFinite (c i) = true) (hb : isFinite b = true) (hx : isFinite x = true)
    (hSum :
      HingeSumFinite t c x (0 : Value) (List.finRange n))
    (hOut : isFinite (hingeFun t c b x) = true) :
    |(toModel (hingeFun t c b x)).toReal -
        hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
            (toModel b).toReal (toModel x).toReal| ≤
      hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc) (toRounded b hb)
        (toRounded x hx) := by
  rw [toReal_hingeFun hformat t c b x hSum hOut (tR := toRoundedVec t ht) (cR := toRoundedVec c hc)
    (bR := toRounded b hb) (xR := toRounded x hx) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ => rfl)
    fun _ _ => rfl]
  exact hingeFun_abs_error format (t := toRoundedVec t ht) (c := toRoundedVec c hc)
    (b := toRounded b hb) (x := toRounded x hx)

/-! ## “Approximation error + rounding error” (pointwise) -/

/--
Pointwise triangle bound: under the finiteness witnesses, the distance from `f` to the executable
output is at most the real approximation error plus the IEEE rounding bound
`hingeFunErrorBound format`.
-/
theorem abs_sub_hingeFun_le_binary (hformat : format.isIEEE = true) {n : ℕ} (f : ℝ → ℝ)
    (t c : Fin n → Value) (b x : Value) (ht : ∀ i, isFinite (t i) = true)
    (hc : ∀ i, isFinite (c i) = true) (hb : isFinite b = true) (hx : isFinite x = true)
    (hSum :
      HingeSumFinite t c x (0 : Value) (List.finRange n))
    (hOut : isFinite (hingeFun t c b x) = true) :
    |f ((toModel x).toReal) - (toModel (hingeFun t c b x)).toReal| ≤
      |f ((toModel x).toReal) - hingeFun (fun i => (toModel (t i)).toReal)
          (fun i => (toModel (c i)).toReal) (toModel b).toReal (toModel x).toReal| +
        hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc) (toRounded b hb)
          (toRounded x hx) := by
  have hround :
      |hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
          (toModel b).toReal (toModel x).toReal -
          (toModel (hingeFun t c b x)).toReal| ≤
        hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc) (toRounded b hb)
          (toRounded x hx) := by
    rw [abs_sub_comm]
    exact hingeFun_abs_error_binary hformat t c b x ht hc hb hx hSum hOut
  exact le_trans (abs_sub_le _ _ _) (add_le_add_right hround _)

/-- Strict version of `abs_sub_hingeFun_le_binary`: if the real network is less than `ε`
from `f`, the executable output is less than `ε + hingeFunErrorBound format` from it. -/
theorem abs_sub_hingeFun_lt_binary (hformat : format.isIEEE = true) {n : ℕ} (f : ℝ → ℝ)
    (t c : Fin n → Value) (b x : Value) (ht : ∀ i, isFinite (t i) = true)
    (hc : ∀ i, isFinite (c i) = true) (hb : isFinite b = true) (hx : isFinite x = true)
    (hSum :
      HingeSumFinite t c x (0 : Value) (List.finRange n))
    (hOut : isFinite (hingeFun t c b x) = true)
    {ε : ℝ}
    (hε :
      |f ((toModel x).toReal) -
          hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
              (toModel b).toReal (toModel x).toReal| < ε) :
    |f ((toModel x).toReal) - (toModel (hingeFun t c b x)).toReal| <
      ε + hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc) (toRounded b hb)
        (toRounded x hx) :=
  lt_of_le_of_lt (abs_sub_hingeFun_le_binary hformat f t c b x ht hc hb hx hSum hOut)
    (add_lt_add_of_lt_of_le hε le_rfl)

/-! ## Configured binary pointwise ReLU approximation packaging (1D) -/

/--
One-dimensional ReLU approximation over configured binary values.

If some finite executable hinge parameters `(t, c, b0)` have finite intermediates and a finite
output at every finite input in `[a, b]`, and `hingeFun` over `ℝ` at their `toReal` values is less
than `ε` from `f` there, then executable evaluation with those parameters is less than
`ε + hingeFunErrorBound format` from `f` on the same inputs. Their existence is a hypothesis: the
theorem repackages `abs_sub_hingeFun_lt_binary` and builds no IEEE weights from `f`.
-/
theorem relu_Icc_binary_of_hinge (hformat : format.isIEEE = true)
    {f : ℝ → ℝ} {a b : ℝ} :
    ∀ ε : ℝ,
      (∃ (hidDim : ℕ) (t c : Fin hidDim → Value) (b0 : Value),
          (∀ i, isFinite (t i) = true) ∧ (∀ i, isFinite (c i) = true) ∧ isFinite b0 = true ∧
          (∀ x : Value,
              isFinite x = true →
              (toModel x).toReal ∈ Set.Icc a b →
                HingeSumFinite t c x (0 : Value) (List.finRange hidDim) ∧
                isFinite (hingeFun t c b0 x) = true) ∧
          (∀ x : Value,
              isFinite x = true →
              (toModel x).toReal ∈ Set.Icc a b →
                |f ((toModel x).toReal) -
                    hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
                        (toModel b0).toReal (toModel x).toReal| < ε))
      →
      ∃ (hidDim : ℕ) (t c : Fin hidDim → Value) (b0 : Value)
          (ht : ∀ i, isFinite (t i) = true) (hc : ∀ i, isFinite (c i) = true)
          (hb0 : isFinite b0 = true),
        ∀ (x : Value) (hx : isFinite x = true),
          (toModel x).toReal ∈ Set.Icc a b →
            |f ((toModel x).toReal) -
                (toModel (hingeFun t c b0 x)).toReal| <
              ε +
                hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc)
                  (toRounded b0 hb0) (toRounded x hx) := by
  rintro ε ⟨hidDim, t, c, b0, ht, hc, hb0, hFinite, hApprox⟩
  refine ⟨hidDim, t, c, b0, ht, hc, hb0, fun x hx hxIn => ?_⟩
  obtain ⟨hSum, hOut⟩ := hFinite x hx hxIn
  exact abs_sub_hingeFun_lt_binary hformat f t c b0 x ht hc hb0 hx hSum hOut
    (hApprox x hx hxIn)

/-! ## Real approximation + quantization + IEEE rounding (1D, pointwise) -/

/--
One-dimensional ReLU approximation by an executable hinge network, with the error split into
three terms around a real reference network with caller-supplied bias `bR`:

1. **Real approximation error**:
   $|f(r)-\operatorname{hinge\_fun}(\ldots,r)|<\varepsilon_{\mathrm{approx}}$.
2. **Quantization/reference error**:
   $|\operatorname{hinge\_fun}(\ldots,r)
   -\operatorname{hinge\_fun}(\operatorname{toReal}(\text{IEEE parameters}),r)|
   \leq\varepsilon_Q$.
3. **IEEE rounding error** (proved): `hingeFunErrorBound format`.

The caller supplies finite executable parameters `(t, c, b0)` and proves the first two bounds and
the finiteness witnesses (`HingeSumFinite` and a finite output) at every finite input in `[a, b]`.
-/
theorem relu_Icc_binary_bias (hformat : format.isIEEE = true)
    {f : ℝ → ℝ} {a b : ℝ} {hidDim : ℕ}
    (bR : ℝ) (tR cR : Fin hidDim → ℝ)
    (t c : Fin hidDim → Value) (b0 : Value) (ht : ∀ i, isFinite (t i) = true)
    (hc : ∀ i, isFinite (c i) = true) (hb0 : isFinite b0 = true) :
    ∀ εApprox εQ : ℝ,
      (∀ x : Value,
          isFinite x = true →
          (toModel x).toReal ∈ Set.Icc a b →
            HingeSumFinite t c x (0 : Value) (List.finRange hidDim) ∧
            isFinite (hingeFun t c b0 x) = true) →
      (∀ x : Value,
          isFinite x = true →
          (toModel x).toReal ∈ Set.Icc a b →
            |f ((toModel x).toReal) - hingeFun tR cR bR ((toModel x).toReal)| < εApprox) →
      (∀ x : Value,
          isFinite x = true →
          (toModel x).toReal ∈ Set.Icc a b →
            |hingeFun tR cR bR ((toModel x).toReal) -
                hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
                    (toModel b0).toReal (toModel x).toReal| ≤
                  εQ) →
      ∀ (x : Value) (hx : isFinite x = true),
        (toModel x).toReal ∈ Set.Icc a b →
          |f ((toModel x).toReal) -
              (toModel (hingeFun t c b0 x)).toReal| <
            (εApprox + εQ) +
              hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc)
                (toRounded b0 hb0) (toRounded x hx) := by
  intro εApprox εQ hFinite hApprox hQ x hx hxIn
  obtain ⟨hSum, hOut⟩ := hFinite x hx hxIn
  -- Triangle inequality through the real hinge network with the reference bias `bR`.
  have hApproxEmbed :
      |f ((toModel x).toReal) -
          hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
              (toModel b0).toReal (toModel x).toReal| <
        εApprox + εQ :=
    lt_of_le_of_lt (abs_sub_le _ (hingeFun tR cR bR ((toModel x).toReal)) _)
      (add_lt_add_of_lt_of_le (hApprox x hx hxIn) (hQ x hx hxIn))
  exact abs_sub_hingeFun_lt_binary hformat f t c b0 x ht hc hb0 hx hSum hOut hApproxEmbed


/-! ## Dyadic quantization helpers -/

/--
Half-ulp error bound for dyadic values rounded into executable configured binary values.

Finiteness of the rounded value rules out overflow, so the executable rounding of a dyadic agrees
with `Model.roundAt format` and FloatLib's rounding bound `Model.abs_roundAt_sub_le` applies.
-/
theorem abs_roundDyadic_sub_le (hformat : format.isIEEE = true)
    (d : FloatLib.Numerics.Dyadic)
    (hfin :
      isFinite (ofModel (Model.roundDyadic format d) : Value) =
        true) :
    abs ((toModel (ofModel (Model.roundDyadic format d) :
          Value)).toReal - Dyadic.toReal d) ≤
      ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal d) / 2 := by
  rw [toReal_roundDyadic_eq_round hfin]
  exact Model.abs_roundAt_sub_le format _

/-!
### Real hinge network sensitivity to parameter rounding (for a compact input domain)

These lemmas bound the quantization term `εQ` of the three-term theorems.
The lemma below uses the compact-domain assumption that the *reference* knot locations `tR`
lie in the input interval `[a,b]`, then bounds the output perturbation using:
- a width term `|b-a|` to bound `relu (x - tR i)` on the interval, and
- the 1-Lipschitz bound `abs_max_sub_max_le_abs` to control the sensitivity to perturbing `t`.
-/

/-- On `[a,b]`, a hinge activation `relu (x - t)` is bounded by the interval width. -/
private theorem abs_relu_sub_le {a b x t : ℝ}
    (hx : x ∈ Set.Icc a b) (ht : t ∈ Set.Icc a b) :
    abs (relu (x - t)) ≤ abs (b - a) := by
  calc
    abs (relu (x - t)) = relu (x - t) :=
        abs_of_nonneg (by rw [Activation.relu_eq_max]; exact le_max_right _ _)
    _ ≤ abs (x - t) := by
        rw [Activation.relu_eq_max]; exact max_le (le_abs_self _) (abs_nonneg _)
    -- Two points of `[a,b]` are at most the interval width apart.
    _ ≤ abs (b - a) :=
        Set.abs_sub_le_of_uIcc_subset_uIcc
          (Set.Subset.trans (Set.uIcc_subset_Icc ht hx) Set.Icc_subset_uIcc)

/--
Sensitivity of a real hinge network to perturbing all parameters on a compact interval.

For `x` and the reference knots `tR` in `[a,b]`, the output moves by at most the bias change
plus, per neuron, the coefficient change times the width `|b-a|` and the absolute perturbed
coefficient `|cI i|` times the knot change.
-/
theorem abs_hingeFun_sub_le
    {n : ℕ} {a b x : ℝ}
    (tR cR tI cI : Fin n → ℝ) (bR bI : ℝ)
    (hx : x ∈ Set.Icc a b)
    (htR : ∀ i, tR i ∈ Set.Icc a b) :
    abs (hingeFun tR cR bR x - hingeFun tI cI bI x) ≤
      abs (bR - bI) +
        ∑ i : Fin n,
          (abs (cR i - cI i) * abs (b - a) + abs (cI i) * abs (tR i - tI i)) := by
  classical
  -- Separate bias and sum: `hingeFun = b + sum`.
  have htri0 :
      abs (hingeFun tR cR bR x - hingeFun tI cI bI x) ≤
        abs (bR - bI) +
          abs ((∑ i : Fin n, cR i * relu (x - tR i)) -
            (∑ i : Fin n, cI i * relu (x - tI i))) := by
    simpa [hingeFun_eq_add_sum, sub_eq_add_neg, add_assoc, add_left_comm, add_comm] using
      (abs_add_le (bR - bI)
        ((∑ i : Fin n, cR i * relu (x - tR i)) - (∑ i : Fin n, cI i * relu (x - tI i))))
  -- Bound the difference of sums by summing per-term bounds.
  have hsum0 :
      abs ((∑ i : Fin n, cR i * relu (x - tR i)) - (∑ i : Fin n, cI i * relu (x - tI i))) ≤
        ∑ i : Fin n, abs (cR i * relu (x - tR i) - cI i * relu (x - tI i)) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.abs_sum_le_sum_abs _ _
  have hterm :
      ∀ i : Fin n,
        abs (cR i * relu (x - tR i) - cI i * relu (x - tI i)) ≤
          abs (cR i - cI i) * abs (b - a) + abs (cI i) * abs (tR i - tI i) := by
    intro i
    -- Decompose into a coefficient perturbation term and a knot perturbation term.
    have hdecomp :
        cR i * relu (x - tR i) - cI i * relu (x - tI i) =
          (cR i - cI i) * relu (x - tR i) +
            cI i * (relu (x - tR i) - relu (x - tI i)) := by
      ring
    have htri :
        abs (cR i * relu (x - tR i) - cI i * relu (x - tI i)) ≤
          abs ((cR i - cI i) * relu (x - tR i)) +
            abs (cI i * (relu (x - tR i) - relu (x - tI i))) := by
      rw [hdecomp]
      exact abs_add_le _ _
    have hreluWidth : abs (relu (x - tR i)) ≤ abs (b - a) :=
      abs_relu_sub_le (hx := hx) (ht := htR i)
    have hreluLip :
        abs (relu (x - tR i) - relu (x - tI i)) ≤ abs (tR i - tI i) := by
      have hdiff : (x - tR i) - (x - tI i) = tI i - tR i := by ring
      calc
        abs (relu (x - tR i) - relu (x - tI i))
            ≤ abs ((x - tR i) - (x - tI i)) := by
              simpa only [Activation.relu_eq_max] using
                abs_max_sub_max_le_abs (x - tR i) (x - tI i) 0
        _ = abs (tR i - tI i) := by rw [hdiff, abs_sub_comm]
    have h1 :
        abs ((cR i - cI i) * relu (x - tR i)) ≤ abs (cR i - cI i) * abs (b - a) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left hreluWidth (abs_nonneg _)
    have h2 :
        abs (cI i * (relu (x - tR i) - relu (x - tI i))) ≤
          abs (cI i) * abs (tR i - tI i) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left hreluLip (abs_nonneg _)
    linarith
  -- Chain the bias+sum triangle bound with the termwise bounds.
  exact le_trans htri0 (add_le_add le_rfl (le_trans hsum0 (Finset.sum_le_sum fun i _ => hterm i)))

/--
Uniform version of `abs_hingeFun_sub_le`. If every coefficient change is at
most `Δc`, every perturbed coefficient is at most `C` in magnitude (with `0 ≤ C`) and every knot
change is at most `Δt`, the output moves by at most `|bR-bI| + n * (Δc * |b-a| + C * Δt)`.
-/
theorem abs_hingeFun_sub_le_uniform
    {n : ℕ} {a b x : ℝ}
    (tR cR tI cI : Fin n → ℝ) (bR bI : ℝ)
    (hx : x ∈ Set.Icc a b)
    (htR : ∀ i, tR i ∈ Set.Icc a b)
    {Δc C Δt : ℝ}
    (hC0 : 0 ≤ C)
    (hΔc : ∀ i, abs (cR i - cI i) ≤ Δc)
    (hC : ∀ i, abs (cI i) ≤ C)
    (hΔt : ∀ i, abs (tR i - tI i) ≤ Δt) :
    abs (hingeFun tR cR bR x - hingeFun tI cI bI x) ≤
      abs (bR - bI) + (n : ℝ) * (Δc * abs (b - a) + C * Δt) := by
  classical
  -- Bound the per-neuron summand uniformly.
  have hterm :
      ∀ i : Fin n,
        abs (cR i - cI i) * abs (b - a) + abs (cI i) * abs (tR i - tI i) ≤
          Δc * abs (b - a) + C * Δt := by
    intro i
    have h1 : abs (cR i - cI i) * abs (b - a) ≤ Δc * abs (b - a) :=
      mul_le_mul_of_nonneg_right (hΔc i) (abs_nonneg (b - a))
    have h2 : abs (cI i) * abs (tR i - tI i) ≤ C * Δt :=
      le_trans (mul_le_mul_of_nonneg_right (hC i) (abs_nonneg (tR i - tI i)))
        (mul_le_mul_of_nonneg_left (hΔt i) hC0)
    exact add_le_add h1 h2
  have hsum' :
      (∑ _i : Fin n, (Δc * abs (b - a) + C * Δt)) = (n : ℝ) * (Δc * abs (b - a) + C * Δt) := by
    simp [mul_add]
  calc
    abs (hingeFun tR cR bR x - hingeFun tI cI bI x)
        ≤ abs (bR - bI) +
            ∑ i : Fin n,
              (abs (cR i - cI i) * abs (b - a) + abs (cI i) * abs (tR i - tI i)) :=
          abs_hingeFun_sub_le tR cR tI cI bR bI hx htR
    _ ≤ abs (bR - bI) + ∑ _i : Fin n, (Δc * abs (b - a) + C * Δt) :=
          add_le_add le_rfl (Finset.sum_le_sum fun i _ => hterm i)
    _ = abs (bR - bI) + (n : ℝ) * (Δc * abs (b - a) + C * Δt) := by
          rw [hsum']

/-! ## Removing the quantization term when reals are exactly representable -/

/--
Uniform bound on the quantization term `εQ` between a real reference network and executable
parameters. For an input and reference knots in `[a, b]`, if every coefficient and knot error is at
most `Δc` and `Δt` and every executable coefficient is at most `C` in magnitude, the two networks
differ by at most `|bR - b0| + n * (Δc * |b-a| + C * Δt)`, with `b0` read through `toReal`.
-/
theorem hingeFun_quantization_le
    {n : ℕ} {a b : ℝ}
    (tR cR : Fin n → ℝ) (bR : ℝ)
    (t c : Fin n → Value) (b0 x : Value)
    (hxIn : (toModel x).toReal ∈ Set.Icc a b)
    (htR : ∀ i, tR i ∈ Set.Icc a b)
    {Δc C Δt : ℝ}
    (hC0 : 0 ≤ C)
    (hΔc : ∀ i, abs (cR i - (toModel (c i)).toReal) ≤ Δc)
    (hC : ∀ i, abs ((toModel (c i)).toReal) ≤ C)
    (hΔt : ∀ i, abs (tR i - (toModel (t i)).toReal) ≤ Δt) :
    abs (hingeFun tR cR bR ((toModel x).toReal) -
          hingeFun (fun i => (toModel (t i)).toReal) (fun i => (toModel (c i)).toReal)
              (toModel b0).toReal (toModel x).toReal) ≤
      abs (bR - (toModel b0).toReal) + (n : ℝ) * (Δc * abs (b - a) + C * Δt) := by
  exact abs_hingeFun_sub_le_uniform (tR := tR) (cR := cR)
    (tI := fun i => (toModel (t i)).toReal) (cI := fun i => (toModel (c i)).toReal)
    (bR := bR) (bI := (toModel b0).toReal) hxIn htR hC0 hΔc hC hΔt

/--
`relu_Icc_binary_bias` at the bias `f a`, with its first premise from range bounds and its third
from parameter bounds, in an IEEE format with finite executable parameters `(t, c, b0)`. Suppose
that at every finite input in `[a, b]` the fold satisfies `HingeSumBounds` and the sum plus `b0` is
at most the largest finite value in magnitude, which gives the finite intermediates and output
(`isFinite_hingeFun_of_bounds`), and that the real network with knots `tR`, coefficients `cR` and
bias `f a` is less than `εApprox` from `f` there. Suppose also that the knots `tR` lie in `[a, b]`,
that the coefficient and knot errors are at most `Δc` and `Δt` and that every executable
coefficient is at most `C ≥ 0` in magnitude, which bounds the quantization term by
`εQ = |f a - b0| + hidDim * (Δc * |b - a| + C * Δt)`, with `b0` read as a real
(`hingeFun_quantization_le`). Then at every finite input `x` in `[a, b]` the executable network is
less than `εApprox + εQ + hingeFunErrorBound` at `x` from `f`.
-/
theorem relu_Icc_binary_of_bounds (hformat : format.isIEEE = true)
    {f : ℝ → ℝ} {a b : ℝ} {hidDim : ℕ}
    (tR cR : Fin hidDim → ℝ) (t c : Fin hidDim → Value) (b0 : Value)
    (ht : ∀ i, isFinite (t i) = true) (hc : ∀ i, isFinite (c i) = true)
    (hb0 : isFinite b0 = true)
    (hbound : ∀ x : Value, isFinite x = true → (toModel x).toReal ∈ Set.Icc a b →
      HingeSumBounds t c x (0 : Value) (List.finRange hidDim))
    (hout : ∀ x : Value, isFinite x = true → (toModel x).toReal ∈ Set.Icc a b →
      |(toModel (hingeSum c t x)).toReal + (toModel b0).toReal| ≤
        (Model.posMaxFinite format).toReal)
    (htR : ∀ i, tR i ∈ Set.Icc a b) {Δc C Δt : ℝ} (hC0 : 0 ≤ C)
    (hΔc : ∀ i, |cR i - (toModel (c i)).toReal| ≤ Δc)
    (hC : ∀ i, |(toModel (c i)).toReal| ≤ C)
    (hΔt : ∀ i, |tR i - (toModel (t i)).toReal| ≤ Δt) (εApprox : ℝ)
    (hApprox : ∀ x : Value, isFinite x = true → (toModel x).toReal ∈ Set.Icc a b →
      |f ((toModel x).toReal) - hingeFun tR cR (f a) ((toModel x).toReal)| < εApprox)
    (x : Value) (hx : isFinite x = true) (hxIn : (toModel x).toReal ∈ Set.Icc a b) :
    |f ((toModel x).toReal) - (toModel (hingeFun t c b0 x)).toReal| <
      (εApprox + (|f a - (toModel b0).toReal| + hidDim * (Δc * |b - a| + C * Δt))) +
        hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc) (toRounded b0 hb0)
          (toRounded x hx) :=
  relu_Icc_binary_bias hformat (f a) tR cR t c b0 ht hc hb0 εApprox _
    (fun x hx hxIn => isFinite_hingeFun_of_bounds hformat hx ht hc hb0 (hbound x hx hxIn)
      (hout x hx hxIn))
    hApprox
    (fun x _ hxIn => hingeFun_quantization_le tR cR (f a) t c b0 x hxIn htR hC0 hΔc hC hΔt)
    x hx hxIn

/-!
### Dyadic-to-configured binary quantization bound (`εQ`)

When the executable parameters are dyadic rationals rounded with `Model.roundDyadic format`, these
lemmas discharge the `εQ` premise of `relu_Icc_binary_bias`, with the
dyadic parameters as the real reference.
-/

/--
Dyadic quantization error for a hinge network on `[a,b]`.

The real reference uses the exact dyadic parameters and the second real network the `toReal`
values of those dyadics rounded to configured binary values. Their gap is at most the bias
rounding error plus, per neuron, the coefficient rounding error times `|b-a|` and the absolute
rounded coefficient times the knot rounding error.
-/
theorem quantization_dyadic_le
    {n : ℕ} {a b : ℝ}
    (tD cD : Fin n → FloatLib.Numerics.Dyadic) (bD : FloatLib.Numerics.Dyadic)
    (x : Value)
    (hxIn : (toModel x).toReal ∈ Set.Icc a b)
    (htIn : ∀ i, Dyadic.toReal (tD i) ∈ Set.Icc a b) :
    abs
        (hingeFun
            (fun i => Dyadic.toReal (tD i))
            (fun i => Dyadic.toReal (cD i))
            (Dyadic.toReal bD)
            ((toModel x).toReal) -
          hingeFun
            (fun i => (toModel (ofModel (Model.roundDyadic format (tD i)) : Value)).toReal)
            (fun i => (toModel (ofModel (Model.roundDyadic format (cD i)) : Value)).toReal)
            (toModel (ofModel (Model.roundDyadic format bD) : Value)).toReal
            ((toModel x).toReal)) ≤
      abs (Dyadic.toReal bD -
          (toModel (ofModel (Model.roundDyadic format bD) :
            Value)).toReal) +
        ∑ i : Fin n,
          (abs (Dyadic.toReal (cD i) -
              (toModel (ofModel (Model.roundDyadic format (cD i)) :
                Value)).toReal) *
              abs (b - a) +
            abs ((toModel (ofModel (Model.roundDyadic format (cD i)) :
                Value)).toReal) *
              abs (Dyadic.toReal (tD i) -
                (toModel (ofModel (Model.roundDyadic format (tD i)) :
                  Value)).toReal)) := by
  classical
  exact abs_hingeFun_sub_le
    (tR := fun i => Dyadic.toReal (tD i))
    (cR := fun i => Dyadic.toReal (cD i))
    (tI := fun i =>
      (toModel (ofModel (Model.roundDyadic format (tD i)) :
        Value)).toReal)
    (cI := fun i =>
      (toModel (ofModel (Model.roundDyadic format (cD i)) :
        Value)).toReal)
    (bR := Dyadic.toReal bD)
    (bI := (toModel (ofModel (Model.roundDyadic format bD) :
      Value)).toReal)
    hxIn htIn

/--
Dyadic quantization error with each per-parameter rounding error bounded by half an ulp.

Callers supply finiteness of every rounded dyadic, and `abs_roundDyadic_sub_le`
bounds each term of `quantization_dyadic_le`.
-/
theorem quantization_half_ulp_le (hformat : format.isIEEE = true)
    {n : ℕ} {a b : ℝ}
    (tD cD : Fin n → FloatLib.Numerics.Dyadic) (bD : FloatLib.Numerics.Dyadic)
    (x : Value)
    (hxIn : (toModel x).toReal ∈ Set.Icc a b)
    (htIn : ∀ i, Dyadic.toReal (tD i) ∈ Set.Icc a b)
    (htfin : ∀ i,
      isFinite (ofModel (Model.roundDyadic format (tD i)) : Value) =
        true)
    (hcfin : ∀ i,
      isFinite (ofModel (Model.roundDyadic format (cD i)) : Value) =
        true)
    (hbfin :
      isFinite (ofModel (Model.roundDyadic format bD) : Value) =
        true) :
    abs
        (hingeFun
            (fun i => Dyadic.toReal (tD i))
            (fun i => Dyadic.toReal (cD i))
            (Dyadic.toReal bD)
            ((toModel x).toReal) -
          hingeFun
            (fun i => (toModel (ofModel (Model.roundDyadic format (tD i)) : Value)).toReal)
            (fun i => (toModel (ofModel (Model.roundDyadic format (cD i)) : Value)).toReal)
            (toModel (ofModel (Model.roundDyadic format bD) : Value)).toReal
            ((toModel x).toReal)) ≤
      ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal bD) / 2 +
        ∑ i : Fin n,
          (ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (cD i)) / 2
            *
              abs (b - a) +
            abs ((toModel (ofModel (Model.roundDyadic format (cD i)) :
                Value)).toReal) *
              (ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (tD i))
                / 2)) := by
  classical
  -- Start from the raw parameter-sensitivity bound.
  have hraw :=
    quantization_dyadic_le (tD := tD) (cD := cD) (bD := bD) (x := x) hxIn htIn
  -- Bound each parameter-difference term by a half-ulp using
  -- `abs_roundDyadic_sub_le`.
  have hb :
      abs (Dyadic.toReal bD -
          (toModel (ofModel (Model.roundDyadic format bD) :
            Value)).toReal) ≤
        ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal bD) / 2 := by
    rw [abs_sub_comm]
    exact abs_roundDyadic_sub_le hformat bD hbfin
  have hterm :
      ∀ i : Fin n,
        (abs (Dyadic.toReal (cD i) -
            (toModel (ofModel (Model.roundDyadic format (cD i)) :
              Value)).toReal) *
              abs (b - a) +
            abs ((toModel (ofModel (Model.roundDyadic format (cD i)) :
                Value)).toReal) *
              abs (Dyadic.toReal (tD i) -
                (toModel (ofModel (Model.roundDyadic format (tD i)) :
                  Value)).toReal))
          ≤
            (ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (cD i)) /
              2 *
                abs (b - a) +
              abs ((toModel (ofModel (Model.roundDyadic format (cD i)) :
                  Value)).toReal) *
                (ulp binaryRadix (Model.fexpOf format)
                  (Dyadic.toReal (tD i)) / 2)) := by
    intro i
    have hc :
        abs (Dyadic.toReal (cD i) -
            (toModel (ofModel (Model.roundDyadic format (cD i)) :
              Value)).toReal) ≤
          ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (cD i)) / 2
            := by
      rw [abs_sub_comm]
      exact abs_roundDyadic_sub_le hformat (cD i) (hcfin i)
    have ht :
        abs (Dyadic.toReal (tD i) -
            (toModel (ofModel (Model.roundDyadic format (tD i)) :
              Value)).toReal) ≤
          ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (tD i)) / 2
            := by
      rw [abs_sub_comm]
      exact abs_roundDyadic_sub_le hformat (tD i) (htfin i)
    exact add_le_add (mul_le_mul_of_nonneg_right hc (abs_nonneg (b - a)))
      (mul_le_mul_of_nonneg_left ht (abs_nonneg _))
  -- Combine the termwise bounds under the sum, then add the bias bound.
  exact le_trans hraw (add_le_add hb (Finset.sum_le_sum fun i _ => hterm i))

/-!
### Packaged “dyadic quantization + IEEE rounding” theorem (1D, pointwise)

`relu_Icc_binary_dyadic` replaces the `εQ` premise of
`relu_Icc_binary_bias` with a bound built from two facts:
- each dyadic parameter rounds to within half an ulp (`≤ 1/2 ulp`), and
- a Lipschitz-style sensitivity bound holds for the real hinge network on `x ∈ [a,b]`.

The finiteness witnesses for evaluation (`HingeSumFinite` and a finite output) stay hypotheses.
-/

/--
Three-term approximation bound for parameters rounded from dyadics, with the quantization term
replaced by the half-ulp budget of `quantization_half_ulp_le`.
-/
theorem relu_Icc_binary_dyadic (hformat : format.isIEEE = true)
    {f : ℝ → ℝ} {a b : ℝ} {hidDim : ℕ}
    (tD cD : Fin hidDim → FloatLib.Numerics.Dyadic) (bD : FloatLib.Numerics.Dyadic)
    (htIn : ∀ i, Dyadic.toReal (tD i) ∈ Set.Icc a b)
    (htfin : ∀ i,
      isFinite (ofModel (Model.roundDyadic format (tD i)) : Value) =
        true)
    (hcfin : ∀ i,
      isFinite (ofModel (Model.roundDyadic format (cD i)) : Value) =
        true)
    (hbfin :
      isFinite (ofModel (Model.roundDyadic format bD) : Value) =
        true) :
    ∀ εApprox : ℝ,
      (∀ x : Value,
          isFinite x = true →
          (toModel x).toReal ∈ Set.Icc a b →
            HingeSumFinite
                (fun i =>
                  (ofModel (Model.roundDyadic format (tD i)) : Value))
                (fun i =>
                  (ofModel (Model.roundDyadic format (cD i)) : Value))
                x (0 : Value) (List.finRange hidDim) ∧
              isFinite
                (hingeFun
                  (t := fun i =>
                    (ofModel (Model.roundDyadic format (tD i)) :
                      Value))
                  (c := fun i =>
                    (ofModel (Model.roundDyadic format (cD i)) :
                      Value))
                  (b := (ofModel (Model.roundDyadic format bD) :
                    Value)) x) = true) →
      (∀ x : Value,
          isFinite x = true →
          (toModel x).toReal ∈ Set.Icc a b →
            |f ((toModel x).toReal) -
                hingeFun
                  (fun i => Dyadic.toReal (tD i))
                  (fun i => Dyadic.toReal (cD i))
                  (Dyadic.toReal bD)
                  ((toModel x).toReal)| < εApprox) →
      ∀ (x : Value) (hx : isFinite x = true),
        (toModel x).toReal ∈ Set.Icc a b →
          |f ((toModel x).toReal) -
              (toModel (hingeFun
                  (t := fun i =>
                    (ofModel (Model.roundDyadic format (tD i)) :
                      Value))
                  (c := fun i =>
                    (ofModel (Model.roundDyadic format (cD i)) :
                      Value))
                  (b := (ofModel (Model.roundDyadic format bD) :
                    Value)) x)).toReal| <
            (εApprox +
              (ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal bD) / 2
                +
                ∑ i : Fin hidDim,
                  (ulp binaryRadix (Model.fexpOf format)
                    (Dyadic.toReal (cD i)) / 2 *
                      abs (b - a) +
                    abs ((toModel (ofModel (Model.roundDyadic format (cD i)) :
                        Value)).toReal) *
                      (ulp binaryRadix (Model.fexpOf format)
                        (Dyadic.toReal (tD i)) / 2)))) +
              hingeFunErrorBound format
                (t := toRoundedVec (fun i =>
                  (ofModel (Model.roundDyadic format (tD i)) :
                    Value)) htfin)
                (c := toRoundedVec (fun i =>
                  (ofModel (Model.roundDyadic format (cD i)) :
                    Value)) hcfin)
                (b := toRounded (ofModel (Model.roundDyadic format bD) :
                  Value) hbfin)
                (x := toRounded x hx) := by
  intro εApprox hFinite hApprox x hx hxIn
  -- The half-ulp quantization budget, playing the role of `εQ` in the bias-parametric theorem.
  let εQdy : ℝ :=
    ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal bD) / 2 +
      ∑ i : Fin hidDim,
        (ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (cD i)) / 2 *
            abs (b - a) +
          abs ((toModel (ofModel (Model.roundDyadic format (cD i)) :
              Value)).toReal) *
            (ulp binaryRadix (Model.fexpOf format) (Dyadic.toReal (tD i)) /
              2))
  have :=
    (relu_Icc_binary_bias hformat
        (f := f) (a := a) (b := b) (hidDim := hidDim)
        (bR := Dyadic.toReal bD)
        (tR := fun i => Dyadic.toReal (tD i))
        (cR := fun i => Dyadic.toReal (cD i))
        (t := fun i =>
          (ofModel (Model.roundDyadic format (tD i)) : Value))
        (c := fun i =>
          (ofModel (Model.roundDyadic format (cD i)) : Value))
        (b0 := (ofModel (Model.roundDyadic format bD) : Value)) htfin hcfin hbfin)
      εApprox εQdy
      hFinite
      hApprox
      (fun x _ hxIn =>
        quantization_half_ulp_le hformat tD cD bD x
          hxIn htIn htfin hcfin hbfin)
      x hx hxIn
  -- The conclusion matches, up to unfolding `εQdy` and reassociation.
  simpa [εQdy, add_assoc] using this

end

end TorchLean.UniversalApproximation
