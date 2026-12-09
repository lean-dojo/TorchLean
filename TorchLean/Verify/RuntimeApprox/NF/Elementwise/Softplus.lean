/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Gradients.Activation
public import TorchLean.Verify.RuntimeApprox.NF.Scalar

/-!
# NF Elementwise Bounds: log1p, Softplus and safeLogSoftplus

The certificates bound the activations as an `NF` format runs them, with one rounding at each
operation and the branch the runtime takes:

- `Context.log1p` rounds `log (1 + y)` once (`toReal_log1p`), as configured IEEE formats do, so its
  budget `log1pBound` is half an ULP of the result, at every format and argument; `approx_log1p`
  adds the input error at `y ≥ 0`.
- `Activation.softplus` is `x + log1p (exp (-x))` at a positive input and `log1p (exp x)`
  otherwise. `approx_softplus` follows the branch of the rounded input: both branches approximate
  the same real function, so the rounded and the exact input need not have the same sign.
- `Activation.safeLogSoftplus x ε` is `log (softplus x + ε)`. `approx_safeLogSoftplus` holds for
  a positive representable `ε`, where the rounded sum stays at least `ε` and `log` is
  `1 / ε`-Lipschitz.
-/

@[expose] public section

namespace TorchLean
namespace NF

open TorchLean.Tensor
open Robustness

noncomputable section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-- Half-ULP rounding budget at the scalar value `1`, covering the rounded constant `1` in the
sigmoid bounds. -/
def oneEps : ℝ :=
  ulp β fexp (1 : ℝ) / 2

/-- `oneEps` is a half ulp, hence nonnegative. -/
theorem oneEps_nonneg : 0 ≤ oneEps (β := β) (fexp := fexp) := by
  unfold oneEps
  have := ulp.nonneg β fexp (1 : ℝ)
  linarith

/-- The rounded constant `1 : NF` is within `oneEps` of the real `1`. -/
theorem abs_toReal_one_sub_one_le :
    abs (NF.toReal (1 : R) - (1 : ℝ)) ≤
      oneEps (β := β) (fexp := fexp) := by
  change
    abs ((NF.ofReal (β := β) (fexp := fexp) (rnd := rnd)
      (1 : ℝ)).val - (1 : ℝ)) ≤ oneEps (β := β) (fexp := fexp)
  simpa [oneEps, NF.toReal, NF.roundR, NF.ofReal] using
    (Flocq.error_bound_ulp (β := β) (fexp := fexp) rnd (1 : ℝ))

omit [ValidRndToNearest rnd] in
/-- `Context.log1p` at `NF` rounds `log (1 + y)` once. -/
theorem toReal_log1p (yR : R) :
    NF.toReal (Context.log1p yR) =
      Flocq.round (β := β) (fexp := fexp) rnd (Real.log (1 + NF.toReal yR)) :=
  rfl

omit [ValidRndToNearest rnd] in
/-- Forward-error budget of `Context.log1p yR` against `log (1 + y)` at the real value `y` of
`yR`: half an ULP of the result, which `log1p` rounds once. -/
def log1pBound (yR : R) : ℝ :=
  ulp β fexp (Real.log (1 + NF.toReal yR)) / 2

/-- The runtime `Context.log1p yR` is within `log1pBound yR` of `log (1 + y)` at the real value
`y` of `yR`. -/
theorem abs_log1p_sub_le (yR : R) :
    |NF.toReal (Context.log1p yR) - Real.log (1 + NF.toReal yR)| ≤ log1pBound yR := by
  rw [toReal_log1p]
  exact Flocq.error_bound_ulp (β := β) (fexp := fexp) rnd _

/-- Forward approximation bound for `Context.log1p` in `NF`, at a nonnegative input: `log1pBound`
for the rounding, plus the input error, which `log (1 + ·)` carries over unscaled on `[0, ∞)`. -/
theorem approx_log1p {y : ℝ} {yR : R} {eps : ℝ} (hy : 0 ≤ y) (hyR : 0 ≤ NF.toReal yR)
    (h : |NF.toReal yR - y| ≤ eps) :
    |NF.toReal (Context.log1p yR) - Context.log1p (α := ℝ) y| ≤ log1pBound yR + eps := by
  rw [Context.log1p_eq_log_one_add]
  have hlip : |Real.log (1 + NF.toReal yR) - Real.log (1 + y)| ≤ eps :=
    ((abs_log_sub_log_le one_pos (by linarith) (by linarith)).trans_eq
      (by rw [div_one, add_sub_add_left_eq_sub])).trans h
  exact (abs_sub_le _ _ _).trans (add_le_add (abs_log1p_sub_le yR) hlip)

omit [ValidRndToNearest rnd] in
/-- A runtime exponential is nonnegative. -/
private theorem toReal_exp_nonneg [ValidRnd rnd] (zR : R) :
    0 ≤ NF.toReal (MathFunctions.exp zR) := by
  rw [toReal_exp]
  exact round_nonneg rnd (Real.exp_pos _).le

/-- Forward-error budget of the runtime `Activation.softplus xR` for an input error `eps`, for the
branch of `xR`: at a positive input the negation, the exponential, `log1p` and the final addition
of `xR + log1p (exp (-xR))`, and otherwise the exponential and `log1p` of `log1p (exp xR)`. -/
def softplusBound (eps : ℝ) (xR : R) : ℝ :=
  if xR > 0 then
    eps + (log1pBound (MathFunctions.exp (-xR)) +
        expErrorBound (β := β) (fexp := fexp) (NF.toReal (-xR))
          (eps + ulp β fexp (-NF.toReal xR) / 2)) +
      ulp β fexp (NF.toReal xR + NF.toReal (Context.log1p (MathFunctions.exp (-xR)))) / 2
  else
    log1pBound (MathFunctions.exp xR) + expErrorBound (β := β) (fexp := fexp) (NF.toReal xR) eps

/-- Forward approximation bound for the runtime `Activation.softplus` in `NF`, at every input.

The rounded input selects the branch. Over `ℝ` both branches are `log (1 + exp x)`, so the bound
holds when the exact input has the other sign. -/
theorem approx_softplus {x : ℝ} {xR : R} {eps : ℝ}
    (hx : |NF.toReal xR - x| ≤ eps) :
    |NF.toReal (Activation.softplus xR) - Activation.softplus (α := ℝ) x| ≤
      softplusBound eps xR := by
  have hvalue : Activation.softplus xR =
      if xR > 0 then xR + Context.log1p (MathFunctions.exp (-xR))
      else Context.log1p (MathFunctions.exp xR) := rfl
  rw [hvalue]
  unfold softplusBound
  by_cases hpos : xR > 0
  · rw [ite_eq_left hpos, ite_eq_left hpos]
    have hreal : Activation.softplus (α := ℝ) x = x + Context.log1p (α := ℝ) (Real.exp (-x)) := by
      rw [Context.log1p_eq_log_one_add, ← Activation.softplus_eq_log_one_add_exp,
        Activation.softplus_neg]
      ring
    rw [hreal]
    exact approx_add hx
      (approx_log1p (Real.exp_pos _).le (toReal_exp_nonneg _) (approx_exp (approx_neg hx)))
  · rw [ite_eq_right hpos, ite_eq_right hpos]
    have hreal : Activation.softplus (α := ℝ) x = Context.log1p (α := ℝ) (Real.exp x) := by
      rw [Context.log1p_eq_log_one_add, Activation.softplus_eq_log_one_add_exp]
    rw [hreal]
    exact approx_log1p (Real.exp_pos _).le (toReal_exp_nonneg _) (approx_exp hx)

/-- Per-entry bound tensor for the runtime softplus.

Each entry is `softplusBound eps` at the entry, and the `Tensor.maxAbs` of the tensor is the output
epsilon of `ApproxTensor.softplus`.
-/
def softplusBoundTensor {s : Shape} (eps : ℝ) (xR : Tensor R s) : Tensor ℝ s :=
  Tensor.map (softplusBound (β := β) (fexp := fexp) (rnd := rnd) eps) xR

omit [ValidRndToNearest rnd] in
/-- The runtime `log1p` of a nonnegative value is nonnegative: it rounds the nonnegative
`log (1 + y)`. -/
theorem log1p_nonneg [ValidRnd rnd] {yR : R} (hy : 0 ≤ NF.toReal yR) :
    0 ≤ NF.toReal (Context.log1p yR) := by
  rw [toReal_log1p]
  exact round_nonneg (β := β) (fexp := fexp) rnd (Real.log_nonneg (by linarith))

/-- The runtime softplus is nonnegative. -/
theorem toReal_softplus_nonneg (xR : R) :
    0 ≤ NF.toReal (Activation.softplus xR) := by
  have hvalue : Activation.softplus xR =
      if xR > 0 then xR + Context.log1p (MathFunctions.exp (-xR))
      else Context.log1p (MathFunctions.exp xR) := rfl
  rw [hvalue]
  split_ifs with hpos
  · have hx : 0 < NF.toReal xR := by
      have h : NF.toReal (0 : R) < NF.toReal xR := hpos
      simpa using h
    exact round_nonneg (β := β) (fexp := fexp) rnd
      (add_nonneg hx.le (log1p_nonneg (toReal_exp_nonneg _)))
  · exact log1p_nonneg (toReal_exp_nonneg _)

/-- Softplus is nonnegative over `ℝ`. -/
private theorem softplus_nonneg (x : ℝ) :
    0 ≤ Activation.softplus (α := ℝ) x := by
  rw [Activation.softplus_eq_log_one_add_exp]
  exact Real.log_nonneg (by linarith [Real.exp_pos x])

/-- Forward-error budget of the runtime `Activation.safeLogSoftplus xR εR` for an input error
`eps`: the softplus budget and half an ULP of the rounded sum `softplus xR + εR`, carried through
`log`, which is `1 / ε`-Lipschitz above the safeguard `ε = NF.toReal εR`, and half an ULP of the
rounded logarithm. -/
def safeLogSoftplusBound (eps : ℝ) (εR xR : R) : ℝ :=
  (softplusBound eps xR +
      ulp β fexp (NF.toReal (Activation.softplus xR) + NF.toReal εR) / 2) / NF.toReal εR +
    ulp β fexp (Real.log (NF.toReal (Activation.softplus xR + εR))) / 2

/--
Forward approximation bound for the runtime `Activation.safeLogSoftplus xR εR` in `NF`, against
`log (softplus x + ε)` at the safeguard's value `ε = NF.toReal εR`.

The runtime softplus is nonnegative, and `ε` is positive and representable, so the rounded sum is
at least `ε`.
-/
theorem approx_safeLogSoftplus {x : ℝ} {xR εR : R} {eps : ℝ}
    (hεR : GenericRepresentable β fexp (NF.toReal εR)) (hε : 0 < NF.toReal εR)
    (hx : |NF.toReal xR - x| ≤ eps) :
    |NF.toReal (Activation.safeLogSoftplus xR εR) -
        Activation.safeLogSoftplus (α := ℝ) x (NF.toReal εR)| ≤
      safeLogSoftplusBound eps εR xR := by
  set e := NF.toReal εR
  set S := NF.toReal (Activation.softplus xR)
  set t := NF.toReal (Activation.softplus xR + εR)
  have hsum : t = Flocq.round (β := β) (fexp := fexp) rnd (S + e) := rfl
  have hte : e ≤ t :=
    generic_le_round (β := β) (fexp := fexp) rnd hεR
      (by linarith [toReal_softplus_nonneg xR] : e ≤ S + e)
  have hexact : e ≤ Activation.softplus (α := ℝ) x + e := by linarith [softplus_nonneg x]
  have hround : |NF.toReal (Activation.safeLogSoftplus xR εR) - Real.log t| ≤
      ulp β fexp (Real.log t) / 2 :=
    Flocq.error_bound_ulp (β := β) (fexp := fexp) rnd _
  have harg : |t - (Activation.softplus (α := ℝ) x + e)| ≤
      softplusBound eps xR + ulp β fexp (S + e) / 2 := by
    have h1 : |t - (S + e)| ≤ ulp β fexp (S + e) / 2 := by
      rw [hsum]; exact Flocq.error_bound_ulp (β := β) (fexp := fexp) rnd _
    calc |t - (Activation.softplus (α := ℝ) x + e)| =
          |(S - Activation.softplus (α := ℝ) x) + (t - (S + e))| := by ring_nf
      _ ≤ |S - Activation.softplus (α := ℝ) x| + |t - (S + e)| := abs_add_le _ _
      _ ≤ _ := add_le_add (approx_softplus hx) h1
  have hlog : |Real.log t - Real.log (Activation.softplus (α := ℝ) x + e)| ≤
      (softplusBound eps xR + ulp β fexp (S + e) / 2) / e :=
    (abs_log_sub_log_le hε hte hexact).trans (div_le_div_of_nonneg_right harg hε.le)
  change |_ - Real.log (Activation.softplus (α := ℝ) x + e)| ≤ _
  exact ((abs_sub_le _ _ _).trans (add_le_add hround hlog)).trans_eq (add_comm _ _)

/--
Per-entry bound tensor for the runtime `safeLogSoftplus` with the safeguard `εR`.

Each entry is `safeLogSoftplusBound eps εR` at the entry, the bound of `approx_safeLogSoftplus`.
-/
def safeLogSoftplusBoundTensor {s : Shape} (eps : ℝ) (εR : R) (xR : Tensor R s) : Tensor ℝ s :=
  Tensor.map (safeLogSoftplusBound (β := β) (fexp := fexp) (rnd := rnd) eps εR) xR

end
end NF

namespace ApproxTensor
noncomputable section
open TorchLean.NF
open TorchLean.Robustness
open FloatLib.Numerics
open FloatLib.Floats.Formats.Flocq
variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]
local notation "R" => NF β fexp rnd

/--
`ApproxTensor` bound for the runtime softplus at every tensor shape.

The scalar bound `approx_softplus` lifts through `ApproxTensor.map`.
-/
theorem softplus {s : Shape} :
    ∀ {xS : Tensor ℝ s} {xR : Tensor R s} {eps : ℝ},
      ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps →
        ApproxTensor (α := R) (toSpec := NF.toReal)
          (Tensor.map (shape := s) (Activation.softplus (α := ℝ)) xS)
          (Tensor.map (shape := s) (Activation.softplus (α := R)) xR)
          (Tensor.maxAbs
            (softplusBoundTensor (β := β) (fexp := fexp) (rnd := rnd) (s := s) eps xR)) := by
  intro xS xR eps hx
  have h :=
    ApproxTensor.map (α := R) (toSpec := NF.toReal) (s := s)
      (fS := Activation.softplus (α := ℝ)) (fR := Activation.softplus (α := R))
      (bnd := fun xR inputError =>
        softplusBound (β := β) (fexp := fexp) (rnd := rnd) inputError xR)
      (xS := xS) (xR := xR) (eps := eps) hx (Tensor.forall_true xS) (by
        intro x xR _ hxScalar
        exact approx_softplus (β := β) (fexp := fexp) (rnd := rnd) hxScalar)
  simpa [softplusBoundTensor] using h

/--
`ApproxTensor` bound for the runtime `Activation.safeLogSoftplus · εR` at every tensor shape, for a
positive representable safeguard `εR`.

The scalar bound `approx_safeLogSoftplus` lifts through `ApproxTensor.map`.
-/
theorem safeLogSoftplus {s : Shape} (εR : R) (hεR : GenericRepresentable β fexp (NF.toReal εR))
    (hε : 0 < NF.toReal εR) :
    ∀ {xS : Tensor ℝ s} {xR : Tensor R s} {eps : ℝ},
      ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps →
        ApproxTensor (α := R) (toSpec := NF.toReal)
          (Tensor.map (shape := s)
            (fun x => Activation.safeLogSoftplus (α := ℝ) x (NF.toReal εR)) xS)
          (Tensor.map (shape := s) (fun xR => Activation.safeLogSoftplus (α := R) xR εR) xR)
          (Tensor.maxAbs
            (safeLogSoftplusBoundTensor (β := β) (fexp := fexp) (rnd := rnd) (s := s)
              eps εR xR)) := by
  intro xS xR eps hx
  have h :=
    ApproxTensor.map (α := R) (toSpec := NF.toReal) (s := s)
      (fS := fun x => Activation.safeLogSoftplus (α := ℝ) x (NF.toReal εR))
      (fR := fun xR => Activation.safeLogSoftplus (α := R) xR εR)
      (bnd := fun xR inputError =>
        safeLogSoftplusBound (β := β) (fexp := fexp) (rnd := rnd) inputError εR xR)
      (xS := xS) (xR := xR) (eps := eps) hx (Tensor.forall_true xS) (by
        intro x xR _ hxScalar
        exact approx_safeLogSoftplus (β := β) (fexp := fexp) (rnd := rnd) hεR hε hxScalar)
  simpa [safeLogSoftplusBoundTensor] using h

end
end ApproxTensor

end TorchLean
