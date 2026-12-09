/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Pack
public import TorchLean.Tensor.Shape.Coord

/-!
# State Roles

Every state tensor of a model has one role (`StateRole`): a trainable parameter, a frozen
parameter, or a buffer such as a normalization's running statistics or a fixed positional table. A
model's roles are a `StateRoles` pack over its state shapes, built and appended with its
initialization plan, so a model has exactly one role per state tensor by construction. Only a
trainable tensor receives gradients and optimizer updates (`StateRole.requiresGrad`), the flag the
allocated parameter and the verifier IR record.
-/

@[expose] public section

namespace TorchLean

/--
The role of one state tensor of a model.

PyTorch analogy: `trainable` is a parameter with `requires_grad=True`, `frozen` a parameter with
`requires_grad=False`, and `buffer` a tensor registered with `register_buffer`.
-/
inductive StateRole where
  /-- A parameter that receives gradients and optimizer updates. -/
  | trainable
  /-- A parameter that the optimizer leaves unchanged, such as a frozen embedding table. -/
  | frozen
  /--
  A buffer, a state tensor that is not a parameter, such as BatchNorm's running statistics or a
  fixed positional table: the optimizer leaves it unchanged, and only the layer's buffer update,
  when it has one, changes it.
  -/
  | buffer
deriving Repr, DecidableEq, Inhabited

/-- Whether a state tensor of this role receives gradients and optimizer updates: only a trainable
one does. -/
def StateRole.requiresGrad : StateRole → Bool
  | .trainable => true
  | .frozen | .buffer => false

/-- One role per state tensor, in the order of the state shapes `ss`. -/
abbrev StateRoles : List Shape → Type := Pack fun _ => StateRole

namespace StateRoles

/-- Every state tensor in the role `role`. -/
def all (role : StateRole) {ss : List Shape} : StateRoles ss :=
  Pack.fill fun _ => role

/-- The number of scalars in the trainable state tensors. -/
def trainableSize : {ss : List Shape} → StateRoles ss → Nat
  | [], .nil => 0
  | s :: _, .cons role roles =>
      (if role.requiresGrad then Shape.size s else 0) + trainableSize roles

end StateRoles

end TorchLean
