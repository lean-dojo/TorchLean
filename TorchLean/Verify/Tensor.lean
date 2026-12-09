/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Constructors.Checked
public import TorchLean.Tensor.Reduce.Fold
public import TorchLean.Verify.CROWN.FlatBox

/-!
# Tensor helpers for verification artifacts

Verification tools sit at the boundary between external JSON artifacts and Lean tensors. They load
payloads with the checked constructors of `TorchLean.Tensor.Constructors.Checked`, so past this
point the checkers work with tensors. The Boolean tests (ordered bounds, box containment, threshold
refutation) take tensors over any scalar type with a `Context` and compare entries by
`Context.isAtMost` and `Context.isLess`. On `Float` these are the IEEE 754 comparisons, which are
false whenever an operand is NaN.
-/

@[expose] public section

namespace TorchLean.Verification
variable {α : Type} [Storage α] [Context α]

end TorchLean.Verification

namespace TorchLean.CROWN.Box
variable {α : Type} [Storage α] [Context α]

/-- Whether `lo ≤ hi` holds at every coordinate by `Context.isAtMost`, which is false at a NaN. -/
def isOrdered {s : Shape} (lo hi : Tensor α s) : Bool :=
  Tensor.all id (Tensor.le lo hi)

end TorchLean.CROWN.Box

namespace TorchLean.Verification
variable {α : Type} [Storage α] [Context α]

/-- `boxContains outerLo outerHi lo hi` is `true` when `outerLo ≤ lo` and `hi ≤ outerHi`
coordinatewise, so the box `[lo, hi]` lies in `[outerLo, outerHi]`. It does not check that
`[lo, hi]` is nonempty; `isSubbox` does. -/
def boxContains {s : Shape} (outerLo outerHi lo hi : Tensor α s) : Bool :=
  CROWN.Box.isOrdered outerLo lo && CROWN.Box.isOrdered hi outerHi

end TorchLean.Verification

namespace TorchLean.CROWN.Box
open TorchLean.Verification
variable {α : Type} [Storage α] [Context α]

/-- `isSubbox rootLo rootHi lo hi` is `true` when `rootLo ≤ lo ≤ hi ≤ rootHi` coordinatewise: the
leaf box is nonempty and lies inside the root box. -/
def isSubbox {s : Shape} (rootLo rootHi lo hi : Tensor α s) : Bool :=
  CROWN.Box.isOrdered lo hi && boxContains rootLo rootHi lo hi

end TorchLean.CROWN.Box

namespace TorchLean.Verification
variable {α : Type} [Storage α] [Context α]

/-- `isThresholdRefuted lowerBound threshold` is `true` when some coordinate has a lower bound
strictly above its threshold, `threshold[i] < lowerBound[i]`. With a witness `some k` it checks the
one coordinate `k` and is `false` when `k` is out of range. A NaN coordinate never counts. -/
def isThresholdRefuted {n : Nat} (lowerBound threshold : Tensor α [n])
    (witness : Option Nat := none) : Bool :=
  match witness with
  | none => Tensor.foldl (· || ·) false (Tensor.lt threshold lowerBound)
  | some k =>
      if h : k < n then
        Context.isLess (threshold.getScalar ⟨k, h⟩) (lowerBound.getScalar ⟨k, h⟩)
      else false

end TorchLean.Verification
