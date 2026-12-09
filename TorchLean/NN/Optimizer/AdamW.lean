/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context.Real
public import TorchLean.NN.Optimizer.Update

/-!
# AdamW and Adam

At every scalar type, a zero weight-decay AdamW update is the Adam update
(`optim.AdamW.update_parameters_eq_adam`).
-/

@[expose] public section


namespace TorchLean
open TorchLean.Tensor

namespace optim.AdamW

/--
AdamW reduces to Adam on the Adam state it extends when `weightDecay` is zero (`Algebraic.isZero`):
the parameter updates are equal at every scalar type. The decay is skipped at a zero coefficient
(`optim.Optimizer.decoupledDecay`), so no law such as `x * 0 = 0` is needed, and in floating
point `±∞` and `-0` are kept as Adam keeps them.
-/
theorem update_parameters_eq_adam {α : Type} [Storage α] [Context α] {s : Shape}
    (state : State α s) (parameters gradients : Tensor α s)
    (hwd : Algebraic.isZero state.weightDecay = true) :
    (update state parameters gradients).parameters =
      (optim.Adam.update state.toState parameters gradients).parameters := by
  simp [update, optim.Optimizer.decoupledDecay_of_isZero hwd]

end optim.AdamW

end TorchLean
