/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Sequential.Execution
public import TorchLean.NN.Optimizer.TensorOptimizer

/-!
# Optimizer Steps on Typed Model State

`optimizerStep` updates a model state that the caller holds, with the gradients and the optimizer's
coefficients in the same scalar type. It takes one step of a per-tensor optimizer
(`optim.TensorOptimizer`) on each trainable tensor, from that tensor's optimizer state, and
returns the next optimizer states with the next model state, reading the roles of the original
sequential model's state tensors. `sgdStep` is its stateless instance,
`optim.TensorOptimizer.sgd` at a learning rate without momentum.
-/

@[expose] public section

namespace TorchLean.nn

/--
Apply one step of `opt` to the trainable tensors of an immutable model state, each from its entry
of `optimizerState`, and return the next optimizer state with the next model state.

Use the original model passed to `Sequential.lowerToTypedGraph`. `TypedGraphModel.vjp` supplies a
compatible state gradient. Start from `state.map opt.init` and pass each returned optimizer state
to the next call, so that an optimizer with history (a momentum buffer, Adam's moments and step
count) keeps it. Frozen parameters and persistent buffers (`Sequential.roles`) are returned
unchanged with their optimizer state, even when their gradient is nonzero. State shapes, gradient
shapes and roles agree by construction. Models that fail `Sequential.validate` and models with a
buffer effect (`Sequential.isBufferUpdating`) are rejected.

All arithmetic stays in `α`, with the rounding and exceptional-value behavior of its `Context`, and
the optimizer's coefficients go to its update as given, with no transfer through `Float` or device
storage. The results are fresh. No input is mutated, and the storage-alias contract of the mutable
runtime optimizer does not apply.
-/
def optimizerStep {σ τ : Shape} {α : Type} [Storage α] [Context α]
    (opt : optim.TensorOptimizer α) (model : Sequential σ τ)
    (optimizerState : Pack opt.State (Sequential.stateShapes model))
    (state gradients : TensorPack α (Sequential.stateShapes model)) :
    Except String
      (Pack opt.State (Sequential.stateShapes model) ×
        TensorPack α (Sequential.stateShapes model)) := do
  Sequential.validate model
  if Sequential.isBufferUpdating model then
    throw "nn.optimizerStep: models with buffer effects are unsupported"
  let rec
    /-- Take one step on each remaining trainable tensor from its optimizer state and keep each
    frozen parameter and buffer with its state, as its role says. -/
    update : {shapes : List Shape} → StateRoles shapes → Pack opt.State shapes →
        TensorPack α shapes → TensorPack α shapes → Pack opt.State shapes × TensorPack α shapes
      | [], .nil, .nil, .nil, .nil => (.nil, .nil)
      | _ :: _, .cons role roles, .cons slot slots, .cons parameter rest,
          .cons gradient restGradients =>
          let next : optim.Step α _ (opt.State _) :=
            if role.requiresGrad then opt.update slot parameter gradient
            else { state := slot, parameters := parameter }
          let (nextSlots, nextRest) := update roles slots rest restGradients
          (.cons next.state nextSlots, .cons next.parameters nextRest)
  return update (Sequential.roles model) optimizerState state gradients

/--
Apply one SGD update to the trainable tensors of an immutable model state: `optimizerStep` of
`optim.TensorOptimizer.sgd { lr }` from its initial state, which holds only `lr`. Frozen
parameters and persistent buffers are returned unchanged, and the learning rate goes to the SGD
kernel as given, in `α`.
-/
def sgdStep {σ τ : Shape} {α : Type} [Storage α] [Context α]
    (model : Sequential σ τ) (lr : α)
    (state gradients : TensorPack α (Sequential.stateShapes model)) :
    Except String (TensorPack α (Sequential.stateShapes model)) := do
  let sgd := optim.TensorOptimizer.sgd { lr }
  return (← optimizerStep sgd model (state.map sgd.init) state gradients).2

end TorchLean.nn
