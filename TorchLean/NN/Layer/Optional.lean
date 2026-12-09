/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Init

/-!
# Optional state slots

A layer state slot that exists only when an option is enabled, such as a bias, a gate or a rotary
table, has one shape list (`optionalShapes`), one initialization plan (`optionalInit`), one role
(`optionalRole`) and one split off a reference list (`takeOptional`). Multi-head attention, the
transformer blocks of `TorchLean.NN.Builder.Sequential` and graph attention
(`TorchLean.NN.Models.GAT`) lay out their optional parameters with these four, so no layer needs
another layer's namespace for them.
-/

@[expose] public section

namespace TorchLean
namespace nn.Layer

/-- Include one state slot only when the corresponding option is enabled. -/
def optionalShapes (enabled : Bool) (shape : Shape) : List Shape :=
  if enabled then [shape] else []

/--
The initialization plan of an optional state slot, over the shapes of `optionalShapes`: `init`
when the option is enabled and nothing otherwise.
-/
def optionalInit (enabled : Bool) (shape : Shape) (init : Init.Source shape) :
    Init.Plan (optionalShapes enabled shape) :=
  match enabled with
  | true => .cons init .nil
  | false => .nil

/--
The role of an optional state slot, over the shapes of `optionalShapes`: `role` when the option is
enabled and nothing otherwise.
-/
def optionalRole (enabled : Bool) (shape : Shape) (role : StateRole) :
    StateRoles (optionalShapes enabled shape) :=
  match enabled with
  | true => .cons role .nil
  | false => .nil

/--
Split one optional slot off a reference list: `some` of its reference when the slot is enabled and
`none` otherwise, together with the references after it.
-/
def takeOptional {Ref : Shape → Type} (enabled : Bool) (shape : Shape) {rest : List Shape} :
    Pack Ref (optionalShapes enabled shape ++ rest) → Option (Ref shape) × Pack Ref rest :=
  match enabled with
  | true => fun (.cons value remaining) => (some value, remaining)
  | false => fun remaining => (none, remaining)

end nn.Layer
end TorchLean
