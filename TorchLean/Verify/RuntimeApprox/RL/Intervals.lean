/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL
public import TorchLean.NN.RL.Numerics.Intervals
public import TorchLean.Tensor.Constructors.Scan
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Interval.Proof

/-!
# Enclosures of the RL Interval Diagnostics

The interval forms of `TorchLean.RL.Checked` enclose the real RL specs of `TorchLean.RL` at the
real values of their finite inputs, in every IEEE configured format and at every length, wherever
the intervals they form are valid. Each theorem composes FloatLib's soundness lemmas for the
outward-rounded operations (`add_sound`, `sub_sound` and `mul_sound` of
`FloatLib.Floats.Formats.BinaryInterchange.Configured.Interval.Proof`), which take valid operands
and conclude a membership in extended-real bounds, so validity of each interval formed is a premise.
A NaN or infinite endpoint, the diagnostic's overflow signal, makes the premise false. The
recurrences of an arithmetic in `Id` are right scans (`TorchLean.NN.RL`'s
`LabelledArithmetic.discountedReturns_eq_scanr` and `LabelledArithmetic.WithSub.gae_eq_scanr`), at
`intervalArithmetic` and at the plain arithmetic of the reals alike, and carry the enclosure from
entry `i + 1` to entry `i` through `Tensor.scanr_rel`.

The roundoff analysis of `#roundoff_coverage` reads tensors of the scalar only, so the six routes of
`discountedReturnsIntervals` and `gaeIntervals` fail there. These theorems are their floating-point
companions.

## Main declarations

* `Tensor.scanr_rel`: a relation between two right scans whose steps preserve it.
* `realMem_discountedBackupInterval` and `realMem_tdResidualInterval`: the scalar formulas.
* `realMem_discountedReturnsIntervals` and `realMem_gaeIntervals`: the recurrences.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)

namespace TorchLean.Tensor

/-- If `R` relates the initial states of two right scans, and step `i` of the second preserves
`R` from the state at `i + 1` of the first to its entry `i`, then `R` relates the scans entry by
entry. -/
theorem scanr_rel {α β γ δ : Type} [Storage α] [Storage β] [Storage γ] [Storage δ] {n : Nat}
    (R : β → δ → Prop) (step : α → β → β) (realStep : γ → δ → δ) (initial : β)
    (realInitial : δ) (values : Tensor α [n]) (reals : Tensor γ [n])
    (hinitial : R initial realInitial)
    (hstep : ∀ (i : Fin n) (real : δ),
      R (if h : i.val + 1 < n then (scanr step initial values)[(⟨i.val + 1, h⟩ : Fin n)]
        else initial) real →
      R (scanr step initial values)[i] (realStep reals[i] real))
    (i : Fin n) :
    R (scanr step initial values)[i] (scanr realStep realInitial reals)[i] := by
  suffices h : ∀ k (i : Fin n), n - i.val = k + 1 →
      R (scanr step initial values)[i] (scanr realStep realInitial reals)[i] from
    h (n - i.val - 1) i (by have := i.isLt; omega)
  intro k
  induction k with
  | zero =>
    intro i hi
    rw [getElem_scanr realStep]
    refine hstep i _ ?_
    have hlast : ¬i.val + 1 < n := by omega
    rw [dite_eq_right hlast, dite_eq_right hlast]
    exact hinitial
  | succ k ih =>
    intro i hi
    rw [getElem_scanr realStep]
    refine hstep i _ ?_
    have hnext : i.val + 1 < n := by omega
    rw [dite_eq_left hnext, dite_eq_left hnext]
    exact ih ⟨i.val + 1, hnext⟩ (by simp only; omega)

end TorchLean.Tensor

namespace TorchLean
namespace RL

namespace Checked

open TorchLean.Tensor
open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.ExecFloat.Binary.Interval (Valid RealMem point add sub mul)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- Entry `i` of `Tensor.ofFn values` is `values i`. -/
private theorem getElem_ofFn {α : Type} [Storage α] {n : Nat} (values : Fin n → α) (i : Fin n) :
    (Tensor.ofFn values)[i] = values i :=
  ofFn_apply values (i, PUnit.unit)

/-- The point interval of a value contains its real value. -/
private theorem realMem_point (x : Value) : RealMem (point x) (Binary.toReal x) := by
  change Model.Interval.RealMem (point x).toModel (Binary.toReal x)
  rw [Binary.Interval.toModel_point, Model.Interval.realMem_iff]
  exact ⟨le_rfl, le_rfl⟩

/-- A valid interval of the outward-rounded sum of valid intervals contains the real sum. -/
private theorem realMem_add {I J : Binary.Interval (format := format) (plan := plan) (code := code)}
    {x y : ℝ} (hI : Valid I) (hJ : Valid J) (hx : RealMem I x) (hy : RealMem J y)
    (hsum : Valid (add I J)) (hformat : format.isIEEE = true) : RealMem (add I J) (x + y) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hsum _).1
    (Binary.Interval.add_sound I J hI hJ hx hy hformat)

/-- A valid interval of the outward-rounded difference of valid intervals contains the real
difference. -/
private theorem realMem_sub {I J : Binary.Interval (format := format) (plan := plan) (code := code)}
    {x y : ℝ} (hI : Valid I) (hJ : Valid J) (hx : RealMem I x) (hy : RealMem J y)
    (hdifference : Valid (sub I J)) (hformat : format.isIEEE = true) :
    RealMem (sub I J) (x - y) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hdifference _).1
    (Binary.Interval.sub_sound I J hI hJ hx hy hformat)

/-- A valid interval of the outward-rounded product of valid intervals contains the real product. -/
private theorem realMem_mul {I J : Binary.Interval (format := format) (plan := plan) (code := code)}
    {x y : ℝ} (hI : Valid I) (hJ : Valid J) (hx : RealMem I x) (hy : RealMem J y)
    (hproduct : Valid (mul I J)) (hformat : format.isIEEE = true) : RealMem (mul I J) (x * y) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hproduct _).1
    (Binary.Interval.mul_sound I J hI hJ hx hy hformat)

/-- `discountedBackupInterval` contains the real discounted backup of finite inputs where the
product of a nonterminal step and the result are valid. -/
theorem realMem_discountedBackupInterval (reward gamma bootstrap : Value) (done : Bool)
    (hreward : Binary.isFinite reward = true) (hgamma : Binary.isFinite gamma = true)
    (hbootstrap : Binary.isFinite bootstrap = true)
    (hproduct : done = false → Valid (mul (point gamma) (point bootstrap)))
    (hvalid : Valid (discountedBackupInterval reward gamma bootstrap done))
    (hformat : format.isIEEE = true := by ieee_format) :
    RealMem (discountedBackupInterval reward gamma bootstrap done)
      (RL.discountedBackup (Binary.toReal reward) (Binary.toReal gamma) (Binary.toReal bootstrap)
        done) := by
  cases done with
  | true => exact realMem_point reward
  | false =>
    exact realMem_add (Binary.Interval.valid_point_of_isFinite reward hreward) (hproduct rfl)
      (realMem_point reward)
      (realMem_mul (Binary.Interval.valid_point_of_isFinite gamma hgamma)
        (Binary.Interval.valid_point_of_isFinite bootstrap hbootstrap) (realMem_point gamma)
        (realMem_point bootstrap) (hproduct rfl) hformat) hvalid hformat

/-- `tdResidualInterval` contains the real TD residual of finite inputs where the intervals it
forms are valid. -/
theorem realMem_tdResidualInterval (value reward gamma nextValue : Value) (done : Bool)
    (hvalue : Binary.isFinite value = true) (hreward : Binary.isFinite reward = true)
    (hgamma : Binary.isFinite gamma = true) (hnextValue : Binary.isFinite nextValue = true)
    (hproduct : done = false → Valid (mul (point gamma) (point nextValue)))
    (hbackup : Valid (discountedBackupInterval reward gamma nextValue done))
    (hvalid : Valid (tdResidualInterval value reward gamma nextValue done))
    (hformat : format.isIEEE = true := by ieee_format) :
    RealMem (tdResidualInterval value reward gamma nextValue done)
      (RL.tdResidual (Binary.toReal value) (Binary.toReal reward) (Binary.toReal gamma)
        (Binary.toReal nextValue) done) :=
  realMem_sub hbackup (Binary.Interval.valid_point_of_isFinite value hvalue)
    (realMem_discountedBackupInterval reward gamma nextValue done hreward hgamma hnextValue
      hproduct hbackup hformat)
    (realMem_point value) hvalid hformat

/-- Entry `i` of `discountedReturnsIntervals` contains entry `i` of the real discounted returns
of the real values of finite inputs, where the entries and the products `gamma * future` of the
nonterminal steps are valid. -/
theorem realMem_discountedReturnsIntervals {n : Nat} (gamma : Value) (rewards : Tensor Value [n])
    (bootstrap : Value) (dones : Option (Tensor Bool [n]))
    (hgamma : Binary.isFinite gamma = true)
    (hrewards : ∀ i : Fin n, Binary.isFinite rewards[i] = true)
    (hbootstrap : Binary.isFinite bootstrap = true)
    (hvalid : ∀ i : Fin n, Valid (discountedReturnsIntervals gamma rewards bootstrap dones)[i])
    (hproducts : ∀ i : Fin n, dones.map (·[i]) ≠ some true →
      Valid (mul (point gamma)
        (if h : i.val + 1 < n then
          (discountedReturnsIntervals gamma rewards bootstrap dones)[(⟨i.val + 1, h⟩ : Fin n)]
        else point bootstrap)))
    (hformat : format.isIEEE = true := by ieee_format) (i : Fin n) :
    RealMem (discountedReturnsIntervals gamma rewards bootstrap dones)[i]
      (RL.discountedReturns (Binary.toReal gamma) (Tensor.ofFn fun j => Binary.toReal rewards[j])
        (Binary.toReal bootstrap) dones)[i] := by
  have hpoint : ∀ x : Value, Binary.isFinite x = true → Valid (point x) :=
    Binary.Interval.valid_point_of_isFinite
  have hnext : ∀ i : Fin n, Valid
      (if h : i.val + 1 < n then
        (discountedReturnsIntervals gamma rewards bootstrap dones)[(⟨i.val + 1, h⟩ : Fin n)]
      else point bootstrap) := by
    intro i
    split
    · exact hvalid _
    · exact hpoint bootstrap hbootstrap
  have hmap : ∀ (i : Fin n) (dones : Option (Tensor Bool [n])), dones.any (·[i]) = false →
      dones.map (·[i]) ≠ some true := by
    intro i dones hdone
    cases dones with
    | none => simp
    | some dones => simpa using hdone
  simp only [discountedReturnsIntervals, RL.discountedReturns,
    LabelledArithmetic.discountedReturns_eq_scanr] at hvalid hproducts hnext ⊢
  refine scanr_rel (fun I x => RealMem I x) _ _ _ _ _ _ (realMem_point bootstrap) ?_ i
  intro i real hreal
  have hentry := hvalid i
  rw [getElem_scanr] at hentry ⊢
  simp only [getElem_ofFn, id] at hentry ⊢
  revert hentry
  cases hdone : dones.any (·[i]) with
  | true =>
    intro _
    exact realMem_point rewards[i]
  | false =>
    intro hentry
    have hproduct := hproducts i (hmap i dones hdone)
    exact realMem_add (hpoint _ (hrewards i)) hproduct (realMem_point _)
      (realMem_mul (hpoint gamma hgamma) (hnext i) (realMem_point gamma) hreal hproduct hformat)
      hentry hformat

/-- Entry `i` of `gaeIntervals` contains entry `i` of the real generalized advantage estimate of
the real values of finite inputs, where every interval it forms is valid: the TD residual of each
step with its backup and the product of its bootstrap, the products `gamma * lam` and
`gamma * lam * advantage` of each step without a boundary, and the entries. -/
theorem realMem_gaeIntervals {n : Nat} (gamma lam : Value)
    (rewards values nextValues : Tensor Value [n]) (terminated boundaries : Tensor Bool [n])
    (hgamma : Binary.isFinite gamma = true) (hlam : Binary.isFinite lam = true)
    (hrewards : ∀ i : Fin n, Binary.isFinite rewards[i] = true)
    (hvalues : ∀ i : Fin n, Binary.isFinite values[i] = true)
    (hnextValues : ∀ i : Fin n, Binary.isFinite nextValues[i] = true)
    (hbootstraps : ∀ i : Fin n, terminated[i] = false →
      Valid (mul (point gamma) (point nextValues[i])))
    (hbackups : ∀ i : Fin n,
      Valid (discountedBackupInterval rewards[i] gamma nextValues[i] terminated[i]))
    (hresiduals : ∀ i : Fin n,
      Valid (tdResidualInterval values[i] rewards[i] gamma nextValues[i] terminated[i]))
    (hdiscount : ∀ i : Fin n, boundaries[i] = false →
      Valid (mul (point gamma) (point lam)) ∧
      Valid (mul (mul (point gamma) (point lam))
        (if h : i.val + 1 < n then
          (gaeIntervals gamma lam rewards values nextValues terminated boundaries)[
            (⟨i.val + 1, h⟩ : Fin n)]
        else point 0)))
    (hvalid : ∀ i : Fin n,
      Valid (gaeIntervals gamma lam rewards values nextValues terminated boundaries)[i])
    (hformat : format.isIEEE = true := by ieee_format) (i : Fin n) :
    RealMem (gaeIntervals gamma lam rewards values nextValues terminated boundaries)[i]
      (RL.gae (Binary.toReal gamma) (Binary.toReal lam)
        (Tensor.ofFn fun j => Binary.toReal rewards[j])
        (Tensor.ofFn fun j => Binary.toReal values[j])
        (Tensor.ofFn fun j => Binary.toReal nextValues[j]) terminated boundaries)[i] := by
  have hpoint : ∀ x : Value, Binary.isFinite x = true → Valid (point x) :=
    Binary.Interval.valid_point_of_isFinite
  have hnext : ∀ i : Fin n, Valid
      (if h : i.val + 1 < n then
        (gaeIntervals gamma lam rewards values nextValues terminated boundaries)[
          (⟨i.val + 1, h⟩ : Fin n)]
      else point 0) := by
    intro i
    split
    · exact hvalid _
    · exact hpoint 0 Binary.isFinite_zero
  have hzero : RealMem (point (0 : Value)) 0 := by
    simpa only [Binary.toReal_zero] using realMem_point (0 : Value)
  simp only [gaeIntervals, RL.gae, LabelledArithmetic.WithSub.gae_eq_scanr]
    at hvalid hdiscount hnext ⊢
  refine scanr_rel (fun I x => RealMem I x) _ _ _ _ _ _ hzero ?_ i
  intro i real hreal
  have hentry := hvalid i
  have hdelta := realMem_tdResidualInterval values[i] rewards[i] gamma nextValues[i]
    terminated[i] (hvalues i) (hrewards i) hgamma (hnextValues i) (hbootstraps i) (hbackups i)
    (hresiduals i) hformat
  have hdiscount := hdiscount i
  rw [getElem_scanr] at hentry ⊢
  simp only [getElem_ofFn, id] at hentry ⊢
  cases hboundary : boundaries[i] with
  | true =>
    rw [ite_eq_left rfl, ite_eq_left rfl]
    exact hdelta
  | false =>
    obtain ⟨hgammaLam, hproduct⟩ := hdiscount hboundary
    rw [hboundary, ite_eq_right Bool.false_ne_true] at hentry
    rw [ite_eq_right Bool.false_ne_true, ite_eq_right Bool.false_ne_true]
    exact realMem_add (hresiduals i) hproduct hdelta
      (realMem_mul hgammaLam (hnext i)
        (realMem_mul (hpoint gamma hgamma) (hpoint lam hlam) (realMem_point gamma)
          (realMem_point lam) hgammaLam hformat) hreal hproduct hformat) hentry hformat

end Checked
end RL
end TorchLean
