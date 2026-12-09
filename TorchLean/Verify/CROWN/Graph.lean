/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.BoundOps.Binary32 -- shake: keep
public import TorchLean.Verify.CROWN
public import TorchLean.Tensor.Conversion

/-!
# CROWN Graph

Flattened input regions and affine bounds for the bound passes on graphs of registered operators
(`TorchLean.CROWN.Op`). `FlatBox.linfBox` flattens a center and a radius into a box, rounding both
endpoints outward. `AffineBounds α n m` holds lower and upper affine forms from vectors of length
`n` to vectors of length `m`, and `FlatAffineBounds` packs them with both lengths: the bounds of a
node output with respect to one flattened input. The module does not depend on the IR.

Main declarations: `FlatBox.linfBox`, `AffineBounds`, `AffineBounds.evalOnBox`,
`FlatAffineBounds`, `FlatAffineBounds.evalOnFlatBox`.

References:
- auto_LiRPA: Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and
  Beyond", NeurIPS 2020, arXiv:2002.12920 (https://arxiv.org/abs/2002.12920), Sec. 3.2.
- CROWN: Zhang et al., "Efficient Neural Network Robustness Certification with General Activation
  Functions", NeurIPS 2018, arXiv:1811.00866 (https://arxiv.org/abs/1811.00866), Corollary 3.3.
-/

@[expose] public section


open TorchLean.Shape (size)

namespace TorchLean.CROWN

open TorchLean.Tensor

namespace FlatBox

/-- Flatten a center/radius pair, rounding both interval endpoints outward. A uniform radius `eps`
is `Tensor.full s eps`. The radius must be nonnegative, as `Verification.validateRadius` and the box
reader `FlatBox.parse` check: outward rounding can order the endpoints of a negative radius, and
the graph passes then take the box as an input box (`Op.isInputBox`). In binary64 the center `1`
and the radius `-2^-60` give the box `[1 - 2^-53, 1 + 2^-52]`. -/
def linfBox {α : Type} [Storage α] [Context α] [BoundOps α] {s : Shape}
    (center radius : Tensor α s) : FlatBox α :=
  ⟨Shape.size s,
    (Tensor.zipWith (α := α) BoundOps.subDown center radius).reshape [_]
      (Shape.size_vector _).symm,
    (Tensor.zipWith (α := α) BoundOps.addUp center radius).reshape [_]
      (Shape.size_vector _).symm⟩

/-- Flattening a center/radius pair keeps the number of tensor entries as its dimension. -/
@[simp] theorem linfBox_dim {α : Type} [Storage α] [Context α] [BoundOps α]
    {s : Shape} (center radius : Tensor α s) : (linfBox center radius).dim = s.size :=
  rfl

end FlatBox

open Std

/-- Lower and upper affine forms from vectors of length `n` to vectors of length `m`: the bounds
`lo x ≤ f x ≤ hi x`, coordinate by coordinate, on a function `f` of the input `x`. The graph
passes pack the lengths with them (`FlatAffineBounds`), and the exact rational query checker
(`Certificate.CROWNQuery`) uses them at fixed lengths. -/
structure AffineBounds (α : Type) [Storage α] (n m : Nat) where
  /-- Lower affine bound form. -/
  lo : Linear α n m
  /-- Upper affine bound form. -/
  hi : Linear α n m

/-- Lower and upper affine bounds on a node output in the flattened value of a chosen input node,
with both lengths known only at run time. -/
structure FlatAffineBounds (α : Type) [Storage α] where
  /-- Flattened input dimension. -/
  inDim  : Nat
  /-- Flattened output dimension. -/
  outDim : Nat
  /-- The lower and upper affine forms. -/
  affine : AffineBounds α inDim outDim

namespace Graph

/-- Affine bounds are equal when their dimensions and both affine forms are. -/
instance {α : Type} [Storage α] [DecidableEq α] :
    DecidableEq (FlatAffineBounds α)
  | ⟨n, m, lo, hi⟩, ⟨n', m', lo', hi'⟩ =>
    if h : n = n' ∧ m = m' then by
      obtain ⟨rfl, rfl⟩ := h
      exact decidable_of_iff (lo = lo' ∧ hi = hi') (by simp)
    else isFalse fun e =>
      h ⟨congrArg FlatAffineBounds.inDim e, congrArg FlatAffineBounds.outDim e⟩

end Graph

variable {α : Type} [Storage α] [Context α] [BoundOps α]

/--
Output box of affine bounds over an input box: the lower endpoints come from the lower form and the
upper endpoints from the upper form. CROWN concretizes its linear bounds this way.

On an `ℓ∞` ball of radius `ε` around `x₀`, Corollary 3.3 of Zhang et al. puts the upper end of a
row `Λ` at `Λ x₀ + ε ‖Λ‖₁` plus its constant. We evaluate on the box endpoints with `IBP.linear`, so
every product rounds outward and the box need not be a ball (`evalOnFlatBox_encloses`).
-/
def AffineBounds.evalOnBox {n m : Nat} (bounds : AffineBounds α n m) (box : Box α [n]) :
    Box α [m] :=
  ⟨(bounds.lo.evalOnBox box).lo, (bounds.hi.evalOnBox box).hi⟩

namespace FlatAffineBounds

/-- `AffineBounds.evalOnBox` of the bounds on a flat input box of their input length. -/
def evalOnFlatBox (bounds : FlatAffineBounds α) (xB : FlatBox α)
    (hIn : xB.dim = bounds.inDim) : Box α (.dim bounds.outDim .scalar) :=
  bounds.affine.evalOnBox (xB.cast hIn)

end FlatAffineBounds

end TorchLean.CROWN
