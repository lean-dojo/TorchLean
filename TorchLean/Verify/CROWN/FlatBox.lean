/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import TorchLean.Tensor.Datatype

/-!
# Interval boxes (`Box`) and flat boxes (`FlatBox`)

`Box α s` holds elementwise lower and upper bounds on a tensor of shape `s`, the basic object of
interval bound propagation (IBP). A flat box `FlatBox α` is a length `dim` paired with a vector box
`Box α [dim]`: the bounds on a flattened tensor value whose number of scalar entries is known only
at run time. The graph-based CROWN development (`CROWN.Graph`) uses it, and so do the
operator-level transfer rules that work on flattened vectors (slices, reductions).
`FlatBox Float` is the output enclosure of the public `Verification.Report`.

Besides the structures, the module holds the point box `Box.point`, the cast `Box.cast` of a box
along a shape equality and its flat form `FlatBox.cast` along a length equality, the validity
predicate `Box.Valid` of a vector box (`lo ≤ hi` at every coordinate) and `FlatBox.maxOther?`, the
competitor bound of a top-label check. A point box is valid when `≤` is reflexive
(`Box.valid_point`).
-/

@[expose] public section


namespace TorchLean.CROWN

open TorchLean.Tensor

/--
Interval box `lo <= x <= hi` over a tensor shape, the basic object of interval bound propagation
(IBP).

The structure carries no `lo ≤ hi` invariant.
-/
structure Box (α : Type) [Storage α] (s : Shape) where
  /-- Elementwise lower bound. -/
  lo : Tensor α s
  /-- Elementwise upper bound. -/
  hi : Tensor α s
  deriving Repr

/-- Interval bounds on a flattened tensor with `dim` scalar entries: the vector box `box` of that
length. -/
structure FlatBox (α : Type) [Storage α] where
  /-- Number of scalar entries in the flattened tensor. -/
  dim : Nat
  /-- The bounds, a box over vectors of length `dim`. -/
  box : Box α [dim]
  deriving Repr

namespace Box

variable {α : Type} [Storage α] {s : Shape}

/-- Degenerate (Dirac) box with `lo = hi = t`. -/
def point (t : Tensor α s) : Box α s := { lo := t, hi := t }

/-- The box `B` at the shape `s'`, both endpoints cast along `h : s = s'`. -/
protected def cast {s' : Shape} (B : Box α s) (h : s = s') : Box α s' :=
  { lo := Tensor.castShape B.lo h, hi := Tensor.castShape B.hi h }

/-- Casting along `rfl` returns the box. -/
@[simp] theorem cast_rfl (B : Box α s) : B.cast rfl = B :=
  rfl

variable [Context α]

/-- Componentwise validity of a vector box: `lo ≤ hi` at every coordinate, in the order of
`Context α`. -/
def Valid {n : Nat} (B : Box α [n]) : Prop :=
  ∀ i : Fin n, Tensor.getScalar (α := α) B.lo i ≤ Tensor.getScalar (α := α) B.hi i

/-- The point box of a vector is valid when `≤` on `α` is reflexive. -/
theorem valid_point (le_refl : ∀ a : α, a ≤ a) {n : Nat} (t : Tensor α [n]) :
    (point t).Valid :=
  fun _ => le_refl _

end Box

namespace FlatBox

variable {α : Type} [Storage α]

/-- Extensionality for the dependent record `FlatBox`: equal dimension and heterogeneously equal
endpoints. Stated by hand because the endpoint types depend on `dim`, so the `ext` tactic has no
automatically generated lemma to use. -/
@[ext] theorem ext {B1 B2 : FlatBox α} (hDim : B1.dim = B2.dim) (hLo : HEq B1.box.lo B2.box.lo)
    (hHi : HEq B1.box.hi B2.box.hi) : B1 = B2 := by
  rcases B1 with ⟨n, lo1, hi1⟩
  rcases B2 with ⟨n2, lo2, hi2⟩
  cases hDim
  cases hLo
  cases hHi
  rfl

/-- The box of `B` over vectors of length `m`, cast along `h : B.dim = m`. Graph propagation
stores runtime-sized flat boxes, while the affine evaluators expect a box of a checked length. -/
protected def cast (B : FlatBox α) {m : Nat} (h : B.dim = m) : Box α [m] :=
  B.box.cast (congrArg (fun extent => [extent]) h)

variable [Context α]

/-- A flat box is valid when its vector box is: `lo ≤ hi` at every coordinate. -/
abbrev Valid (B : FlatBox α) : Prop :=
  B.box.Valid

/-- Largest upper endpoint of `box` other than the one at the coordinate `label`, by the scalar's
`max`, and none when `label` is the only coordinate. An exceptional endpoint meets the scalar's
`max` as it is; `Verification.Result.fromBounds` checks that every endpoint is finite first. -/
def maxOther? (box : FlatBox α) (label : Fin box.dim) : Option α :=
  (List.finRange box.dim).foldl
    (fun best index =>
      if index = label then best else
        match best with
        | none => some box.box.hi[index]
        | some current => some (max current box.box.hi[index]))
    none

end FlatBox

end TorchLean.CROWN
