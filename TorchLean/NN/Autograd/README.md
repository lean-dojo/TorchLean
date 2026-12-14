# `TorchLean/NN/Autograd`

The `autograd` transforms. They take the derivatives of tensor functions, programs and models by
recording their operations on the autograd tape, and return the values and derivatives without
changing any parameter. Training, which updates the parameters, is `Trainer`'s.

## An example

```lean
import TorchLean.NN.Builder
import TorchLean.NN.Autograd.Function
import TorchLean.Tensor.Literal
open TorchLean

-- The mean of the squares of a tensor, written with recorded operations.
def meanSquare {shape : Shape} : autograd.TensorFunction shape [] :=
  fun x => do
    let squared ← nn.functional.square x
    nn.functional.mean squared

#eval show IO Unit from do
  let x : Tensor Float [3] := [1.0, 2.0, 3.0]
  let (gradient, value) ← autograd.grad meanSquare x (value := true)
  IO.println s!"value = {Tensor.pretty value}, gradient = {Tensor.pretty gradient}"
```

This prints `value = 4.666667, gradient = [0.666667, 1.333333, 2.000000]`. An
`autograd.TensorFunction` is written with `nn.functional` operations; the transforms do not take
the derivative of an arbitrary Lean function from its source.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the transforms.

| Goal | Use |
| --- | --- |
| Differentiate a function of one tensor | `autograd.grad`, `vjp`, `jacrev`, `jacfwd`, `hessian` (`Function.lean`) |
| Differentiate a program of parameters and inputs | `autograd.Program.grad`, `vjp`, `jvp`, `jacrev`, `hvp` (`Program.lean`) |
| Differentiate a model loss with respect to the model's state | `autograd.Model.grad` (`Model.lean`) |
| Pull an output gradient back to the state and the input | `autograd.Model.vjp` |
| Take input-directional derivatives of a neural field, of any order, on the host | `autograd.Model.derivative`, `autograd.Model.derivativeBackward` (`Differential.lean`) |
| Take them inside a loss, on the CPU or the GPU | `autograd.Model.jetRef`, `autograd.Model.derivativeRef` (`Differential.lean`), `Dual.coefficients` for any program (`../Dual/Ops.lean`) |
| Differentiate a real loss on complex parameters | `autograd.Complex.grad` (`Complex.lean`) |

A model gradient has the same tensor layout as the model's state (`autograd.Model.State`), and
`autograd.Model.Loss.detach` stops gradients through a model output. `autograd.Model.derivative`
uses nested dual numbers on the host, not finite differences. `autograd.Model.jetRef` records the
same derivatives as operations of the interpreter that runs a loss, through the forward-mode
interpreter `Dual.M`, so on a CUDA session they are device tensors and the loss's backward pass
differentiates them; it is tested against `derivative`, not proved.

A run computes floating-point values and proves nothing by itself. The proofs connect the
transforms to Mathlib's derivatives over the reals: `TypedGraph.vjpChecked_eq_fderiv` and
`TypedGraph.jvpChecked_eq_fderiv` for a checked graph with derivative certificates at its nodes,
and `autograd.Model.derivativeBackward_eq_adjoint_iteratedFDeriv` (`Model/Reverse.lean`) for the
higher derivatives of a model. The [`autograd` tactic](../Tactic/README.md) builds those
certificates.

## Documentation

`scripts/lake.sh exe torchlean quickstart_autograd` and `autograd_transforms` run the transforms,
`pinn` trains a network on a differential equation through `autograd.Model.jetRef` inside its
objective (`--device cuda` on the GPU),
and `complex_regression` trains complex weights. [docs/AUTOGRAD.md](../../../docs/AUTOGRAD.md)
describes each transform and the theorems about it. The
[autograd deep dive](../../../TorchLeanExamples/DeepDives/AutogradTransforms.lean) proves the
derivatives of small custom operations. The guide's pages [Differentiation][diff] and
[Autograd Proofs][proofs] cover the transforms and their proofs.

[diff]: https://lean-dojo.github.io/TorchLean/blueprint/Automatic-Differentiation/Differentiation/
[proofs]: https://lean-dojo.github.io/TorchLean/blueprint/Automatic-Differentiation/Autograd-Proofs/
