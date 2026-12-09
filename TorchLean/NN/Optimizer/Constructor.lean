/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

-- Downstream modules reach the marked imports through this module. Import shaking cannot see
-- those downstream uses, so keep the marked imports.
module -- shake: keep-downstream

public import TorchLean.NN.Optimizer.Config -- shake: keep
public import TorchLean.NN.Optimizer -- shake: keep
public import TorchLean.Tensor.FromFloat

/-!
# Optimizers

The `optim` namespace holds optimizer configurations for the trainer and constructors for runtime
optimizers. The configuration records come from `TorchLean.NN.Optimizer.Config`, which this module
passes on to its importers. They cover SGD, momentum SGD, AdaGrad, RMSProp, Adam, AdamW, Adadelta,
Muon and SOAP, each with a self-contained update rule (PyTorch: `torch.optim.SGD`,
`torch.optim.Adam` and the rest), and `Config.validateFor` checks one against the runtime
scalar.

Two runtime optimizers take a backend from the caller. `optim.Optimizer.muon` takes an
orthogonalization backend in place of Muon's Newton-Schulz (`(orthogonalizer := .custom backend)`),
and `optim.Optimizer.galoreSGD` wraps SGD in GaLore-style gradient projection with the caller's
projector; its name says which update rule owns the optimizer state.
-/

@[expose] public section

namespace TorchLean

namespace optim

/--
Check an optimizer configuration, then check it again after rounding its scalars into the runtime
scalar `α`.

For `Float32` and software binary32 the second check rejects overflow, positive stabilizers that
round to zero and averaging coefficients that round to one. `Float` keeps the binary64 domains.
A custom scalar can supply `FromFloat.roundForValidation`, and without it only the
binary64 checks apply. `scalarName` labels the conversion errors.
-/
def Config.validateFor {α : Type} [FromFloat α]
    (optimizer : Config) (scalarName : String := "the runtime scalar") : Except String Unit := do
  optimizer.validate
  let converted :=
    Config.create ((Config.toView optimizer).map (FromFloat.roundForValidation (α := α)))
  match converted.validate with
  | .ok () => pure ()
  | .error message => throw s!"{message} after conversion to {scalarName}"

namespace Optimizer

/--
Projected SGD in the style of GaLore (`optim.TensorOptimizer.galoreSGD`): each parameter steps to
`p - lift (project g) * lr`, with the caller's projected shape and projector for each parameter
shape, fixed at construction and never refreshed. A rank-`r` projection of an `[m, n]` parameter
steps in `[r, n]`, with `project g = Uᵀ g` and `lift u = U u` for `U : [m, r]`, and the identity
default gives plain SGD, which `optim.GaLore.update_parameters_eq_sgd` proves for each tensor by
`rfl`. Nothing else about this update is proved.
-/
def galoreSGD {α : Type} [TorchLean.Storage α] [Context α]
    (lr : α)
    (projector : (s : Shape) → (low : Shape) × optim.GaLore.Projector α s low :=
      fun s => ⟨s, optim.GaLore.Projector.id⟩)
    {paramShapes : List Shape} :
    TorchLean.optim.Optimizer α paramShapes :=
  ofTensorOptimizer (optim.TensorOptimizer.galoreSGD lr projector)
    fun rate state => { state with lr := rate }

end Optimizer

end optim


end TorchLean
