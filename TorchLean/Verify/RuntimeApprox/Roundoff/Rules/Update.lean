/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Rep
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Reads of an updated tensor for `roundoff`

`Tensor.set x i value` replaces the entry of `x` at `i`, so its entry at `j` is `value` where
`i = j` and the entry of `x` elsewhere (`get_set_eq_ite`), at every shape and scalar. Once the
update has unfolded to its buffer, `roundoff` reads its entries through this equation and analyzes
each case of the test of index data, as the update of a tabular estimate (`RL.Tabular.update`)
needs.
-/

public section

namespace TorchLean.Roundoff

/-- The entry at `j` of `x` with its entry at `i` set to `value` is `value` where `i = j`, and the
entry of `x` at `j` elsewhere. -/
theorem get_set_eq_ite {α : Type} [Storage α] [Storage.Update α] {s : Shape} (x : Tensor α s)
    (i j : Shape.Coord s) (value : α) :
    Tensor.get (Tensor.set x i value) j = if i = j then value else x.get j := by
  split
  · rename_i h
    subst h
    exact Tensor.get_set_self x i value
  · rename_i h
    exact Tensor.get_set_ne x value h

end TorchLean.Roundoff

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- The read of an updated tensor, tried once its producer has unfolded to its buffer. -/
def updateReads : Extension where
  readFallbacks := #[``get_set_eq_ite]

attribute [roundoff_extension] updateReads

end TorchLean.Roundoff
