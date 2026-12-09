/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Layers.StateSpace.Fold
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Reads of the selective scan for `roundoff`

`Tensor.selectiveScan`, its pullback `Tensor.selectiveScanBackward` and its tangent
`Tensor.selectiveScanJVP` read each fiber's states, adjoint states and tangents from a table
`Tensor.scanFibers` of the arrays `StateSpace.scanStates` or of the lists `scanAdjoints` and
`scanTangents`. `roundoff` reads an entry of the table as the entry of its fiber
(`Tensor.scanFibers_get`, then `StateSpace.getD_toArray` for a list), and that entry as the fold
over the steps up to it (`StateSpace.scanStates_getD_eq_foldl`,
`StateSpace.scanAdjoints_getD_eq_foldl` and `StateSpace.scanTangents_getD_eq_foldl`), whose step
reads the stored coefficients and inputs, so the loop analysis bounds it. A coefficient gradient
`Tensor.scanCoefficientBackward` matches on whether the coefficient is shared, and its shape depends
on that; `scanCoefficientBackward_eq_ofCoordFn` reads each of its entries through a match on the
scalar entry, as the coefficients themselves are read (`Tensor.scanCoefficient`). All six hold at
every shape and scalar.
-/

public section

namespace TorchLean.Roundoff

variable {α : Type} [Storage α] [Context α]

/-- An entry of a coefficient gradient of a scan along `dim` is the sum over the steps of `f t`
at the other indices for a shared coefficient, and `f` at the step and the other indices of the
entry for a coefficient given one per step. -/
theorem scanCoefficientBackward_eq_ofCoordFn {s : Shape} (dim : Fin s.rank) (shared : Bool)
    (f : Fin (s.axisSize dim.val) → Shape.Coord (s.eraseIdx dim.val) → α) :
    Tensor.scanCoefficientBackward dim shared f = Tensor.ofCoordFn fun c =>
      match shared, c with
      | true, rest => (List.finRange (s.axisSize dim.val)).foldl (fun acc t => acc + f t rest) 0
      | false, c => f (Shape.Coord.axisEquiv dim.val (shape := s) c).1
          (Shape.Coord.axisEquiv dim.val (shape := s) c).2 := by
  cases shared <;> rfl

end TorchLean.Roundoff

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- The entries of the scan's tables as entries of their fibers, those of its states, adjoint states
and tangents as folds, and the entries of its coefficient gradients, program rewrites ahead of the
definitions they replace. -/
def scanReads : Extension where
  programRewrites := #[(``Tensor.scanFibers_get, eval_prio high),
    (``StateSpace.getD_toArray, eval_prio high),
    (``StateSpace.scanStates_getD_eq_foldl, eval_prio high),
    (``StateSpace.scanAdjoints_getD_eq_foldl, eval_prio high),
    (``StateSpace.scanTangents_getD_eq_foldl, eval_prio high),
    (``scanCoefficientBackward_eq_ofCoordFn, eval_prio high)]

attribute [roundoff_extension] scanReads

end TorchLean.Roundoff
