/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN

/-!
# Lyapunov certificates

A Lyapunov certificate `Cert` stores a box region and interval bounds on a candidate function `V`
and its orbital derivative `V̇`, the two functions of a `Candidate`. The proposition
`Cert.ValidFor` says that both bounds hold at every point of the box. It is a hypothesis of every
theorem here, so bounds reported by an external tool become a theorem only once `ValidFor` is proved
for them; otherwise it remains an explicit assumption. The region of a certificate with endpoint
functions `lower upper : Fin n → α` is `{ lo := Tensor.ofFn lower, hi := Tensor.ofFn upper }`.

A valid certificate gives sign conditions on its region: a positive lower bound on `V` gives
`V > 0` (`Cert.value_pos`), a negative upper bound on `V̇` gives `V̇ < 0`
(`Cert.orbitalDerivative_neg`), and `Cert.sign_conditions` states both. They hold for every scalar
whose `<` and `≤` compose transitively (the two `Trans` instances), as over `ℝ`. These sign facts
stop short of a stability theorem, because `Candidate` stores `V` and `V̇` as independent functions
with no dynamics tying them together. A positive `V` on the whole region also keeps any
zero-valued equilibrium out of that region.

References:
- Lyapunov stability is the classical certificate pattern: prove `V > 0` and `V̇ < 0` on a region.
- The numeric bounds come from CROWN-style affine/interval propagation, as in Zhang et al.
  (CROWN, NeurIPS 2018) and Xu et al. (auto_LiRPA/α-CROWN).
-/

@[expose] public section

namespace TorchLean.Lyapunov

open CROWN

/-- Certificate for Lyapunov verification over a boxed region. -/
structure Cert (α : Type) [Storage α] [Context α] (n : Nat) where
  /-- Region on which the bounds are claimed. -/
  region : Box α (.dim n .scalar)
  /-- Lower bound for `V`. -/
  valueLower : α
  /-- Upper bound for `V`. -/
  valueUpper : α
  /-- Lower bound for `V̇`. -/
  derivativeLower : α
  /-- Upper bound for `V̇`. -/
  derivativeUpper : α

/-- A neural Lyapunov candidate: a scalar function `V` on states and its orbital derivative `V̇`.

The application supplies `V̇`, and nothing here derives it from dynamics. -/
structure Candidate (α : Type) [Storage α] [Context α] (n : Nat) where
  /-- Candidate Lyapunov scalar field. -/
  value : Tensor α [n] → α
  /-- Orbital derivative or decay witness associated with `V`. -/
  orbitalDerivative : Tensor α [n] → α

variable {α : Type} [Storage α] [Context α] {n : Nat}

/--
`cert.ValidFor lyap` holds when the bounds in `cert` enclose `lyap.value` and
`lyap.orbitalDerivative` at every point of `cert.region`.

A semantic certificate checker produces this proof. Parsing a certificate or checking the signs of
its endpoints cannot build it, because both fields are enclosure proofs about the functions in
`lyap` on the region stored in `cert`.
-/
structure Cert.ValidFor (cert : Cert α n) (lyap : Candidate α n) : Prop where
  /-- On the region, `V` lies between `valueLower` and `valueUpper`. -/
  value_bounds : ∀ x, Box.Contains cert.region x →
    cert.valueLower ≤ lyap.value x ∧ lyap.value x ≤ cert.valueUpper
  /-- On the region, `V̇` lies between `derivativeLower` and `derivativeUpper`. -/
  orbitalDerivative_bounds : ∀ x, Box.Contains cert.region x →
    cert.derivativeLower ≤ lyap.orbitalDerivative x ∧
      lyap.orbitalDerivative x ≤ cert.derivativeUpper

namespace Cert

/-- If `cert` is valid for `lyap` and `0 < cert.valueLower`, then `lyap.value x > 0` at every point
`x` of the region. -/
theorem value_pos [Trans (α := α) (· < ·) (· ≤ ·) (· < ·)]
    (lyap : Candidate α n) (cert : Cert α n)
    (hcert : cert.ValidFor lyap)
    (h_pos : cert.valueLower > 0) (x : Tensor α [n])
    (hx : Box.Contains cert.region x) : lyap.value x > 0 :=
  @Trans.trans α α α LT.lt LE.le LT.lt _ 0 _ _ h_pos (hcert.value_bounds x hx).1

/-- If `cert` is valid for `lyap` and `cert.derivativeUpper < 0`, then
`lyap.orbitalDerivative x < 0` at every point `x` of the region. -/
theorem orbitalDerivative_neg [Trans (α := α) (· ≤ ·) (· < ·) (· < ·)]
    (lyap : Candidate α n) (cert : Cert α n)
    (hcert : cert.ValidFor lyap)
    (h_neg : cert.derivativeUpper < 0) (x : Tensor α [n])
    (hx : Box.Contains cert.region x) : lyap.orbitalDerivative x < 0 :=
  @Trans.trans α α α LE.le LT.lt LT.lt _ _ _ 0 (hcert.orbitalDerivative_bounds x hx).2 h_neg

/-- A valid certificate with `0 < cert.valueLower` and `cert.derivativeUpper < 0` gives `V > 0` and
`V̇ < 0` at every point of the region. These are the sign conditions of a Lyapunov argument, with
no dynamics linking `V̇` to `V`. -/
theorem sign_conditions [Trans (α := α) (· < ·) (· ≤ ·) (· < ·)]
    [Trans (α := α) (· ≤ ·) (· < ·) (· < ·)]
    (lyap : Candidate α n) (cert : Cert α n)
    (hcert : cert.ValidFor lyap)
    (h_V_pos : cert.valueLower > 0) (h_Vdot_neg : cert.derivativeUpper < 0) :
    (∀ x, Box.Contains cert.region x → lyap.value x > 0) ∧
    (∀ x, Box.Contains cert.region x → lyap.orbitalDerivative x < 0) :=
  ⟨value_pos lyap cert hcert h_V_pos, orbitalDerivative_neg lyap cert hcert h_Vdot_neg⟩

end Cert

end TorchLean.Lyapunov
