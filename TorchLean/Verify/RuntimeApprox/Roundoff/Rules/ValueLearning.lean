/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.RL.ValueLearning
public import FloatLib.Tactic.Roundoff.Extension

/-!
# The greedy value of an action-value vector for `roundoff`

`RL.ValueLearning.maximum` matches on the action count and on the values together, so where the
values are a slice the match does not reduce, as in the tabular Q-learning target
`RL.Tabular.qLearningTarget`, whose values are a row `Tensor.unstack q nextState` of the table.
`roundoff` reads it as the left fold of `Context.maximum` over the actions after the first from the
first action's value, and zero for no action (`valueLearning_maximum_eq_foldl`), at every action
count and scalar. The equation is a `roundoff_rule`, so `maximum` stays applied where it is read.
-/

public section

namespace TorchLean.Roundoff

/-- The greedy value of `qValues` is the left fold of `Context.maximum` over the actions after the
first from the first action's value, and zero for no action. -/
theorem valueLearning_maximum_eq_foldl {α : Type} [Storage α] [Context α] {nActions : Nat}
    (qValues : Tensor α [nActions]) :
    RL.ValueLearning.maximum qValues =
      if h : 0 < nActions then
        (List.finRange (nActions - 1)).foldl (fun acc (i : Fin (nActions - 1)) =>
          Context.maximum acc (qValues.getScalar ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
          (qValues.getScalar ⟨0, h⟩)
      else 0 := by
  cases nActions with
  | zero => rfl
  | succ n =>
    rw [dite_eq_left (Nat.succ_pos n)]
    exact Tensor.item_scalar _

end TorchLean.Roundoff

attribute [roundoff_rule] TorchLean.Roundoff.valueLearning_maximum_eq_foldl
