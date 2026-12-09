/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Robustness
public import TorchLean.Verify.RuntimeApprox.Tolerance
public import TorchLean.Tensor.Context.Real

/-!
# Approximation of spec tensors by runtime tensors

`ApproxTensor toSpec spec runtime eps` says that a runtime tensor, mapped into `Real` entry by entry
with `toSpec`, is within `eps` of a spec tensor in a chosen norm, by default the `L∞` norm
`Tensor.maxAbs`. The budget is a real number. An absolute and relative tolerance `tol : ApproxTol`
is the budget `tol.bound (norm spec) (norm (Tensor.map toSpec runtime))` it evaluates to at the
norms of the two tensors, so the relative part scales with the larger norm, and the lemmas of
`ApproxTol` (`bound_mono`, `le_bound_absOnly`, `bound_absOnly_of_nonneg`) move between the two
readings. A negative constant budget stays negative: no clamping turns it into a tolerance.

Trust boundary:
- The predicate only states approximation. An end-to-end theorem needs an approximation lemma for
  each operation and a composition argument.
- Lean supplies a logical model for `Float`, but this module proves no per-operation
  approximation lemmas for that model, and native execution needs a separate provider agreement.
  Neither connection is assumed here.
- The approximation lemmas are proved for rounding-model backends such as FloatLib's `NF`, whose
  rounding error bounds are stated as formulas that compose.
-/

@[expose] public section

namespace TorchLean

open Robustness

noncomputable section

/-- `ApproxTensor toSpec spec runtime eps`: `runtime`, read through `toSpec`, is within `eps` of
`spec` in `norm`, by default the `L∞` norm `Tensor.maxAbs`. -/
def ApproxTensor {α : Type} [Storage α] {s : Shape} (toSpec : α → ℝ) (spec : Tensor ℝ s)
    (runtime : Tensor α s) (eps : ℝ) (norm : Tensor ℝ s → ℝ := Tensor.maxAbs) : Prop :=
  distance (α := ℝ) norm spec (Tensor.map toSpec runtime) ≤ eps

/--
Scoped notation for tensor approximation (`ApproxTensor`) in the `L∞` norm.

```lean
open scoped TorchLean.ApproxTensor
spec ≈ᵀ[toSpec] runtime : eps
```
-/
scoped[TorchLean.ApproxTensor] notation:50 spec " ≈ᵀ[" toSpec "] " runtime " : " eps =>
  ApproxTensor (toSpec := toSpec) spec runtime eps

/-- An approximation within `eps` is also an approximation within any larger budget `eps'`, in
any norm.

Composed operators often prove a row- or coordinate-level estimate and then widen it to a global
budget, and a tolerance bound loosens through `ApproxTol.bound_mono` the same way. The lemma takes
that step once, so no use site has to unfold the distance predicate. -/
theorem ApproxTensor.mono {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {norm : Tensor ℝ s → ℝ}
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps eps' : ℝ}
    (h : ApproxTensor (α := α) (toSpec := toSpec) xS xR eps (norm := norm)) (hle : eps ≤ eps') :
    ApproxTensor (α := α) (toSpec := toSpec) xS xR eps' (norm := norm) :=
  le_trans h hle

end

end TorchLean
