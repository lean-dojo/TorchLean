# `TorchLean/NN/Optimizer`

We write an optimizer step as a pure function so we can reason about the update independently of
the training loop. `Update.lean` defines SGD, momentum SGD, AdaGrad, RMSProp, Adam, AdamW,
Adadelta, GaLore-style projected SGD and Muon as pure functions on `Tensor α s`, and `SOAP.lean`
defines SOAP. Each update returns the next state and parameters.

## An example

```lean
import TorchLean.NN.Optimizer.Update
import TorchLean.Tensor.Literal
open TorchLean

def p : Tensor Float [3] := [1.0, -2.0, 0.5]
def g : Tensor Float [3] := [0.3, -0.1, 0.0]

-- Adam's first step moves each parameter with a nonzero gradient by about `lr`, against the
-- sign of its gradient; the parameter with a zero gradient stays.
#eval
  let state := optim.Adam.init 0.1 0.9 0.999 1e-8 p
  Tensor.pretty (optim.Adam.update state p g).parameters
```

This shows `"[0.900000, -1.900000, 0.500000]"`.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the updates and the proofs. A trainer takes an
optimizer as a configuration, such as `optim.adam { lr := 0.03 }` (`Config.lean`).
`optim.TensorOptimizer` (`TensorOptimizer.lean`) pairs each update with its initial state, and
`optim.Optimizer.ofTensorOptimizer` in `TorchLean/NN/Optimizer.lean` lifts it to one state per
parameter of a model. SGD, momentum SGD, AdaGrad, RMSProp and Adadelta are each written once as a
step over the entrywise operations of `optim.Lanes`: their `update` is that step on host tensors,
and on CUDA the trainer runs the same step on device buffers (`optim.Lanes.Rule`), with the state
on the device. Adam, AdamW, Muon and SOAP have device steps of their own.

The proofs:

- `AdamW.lean`: AdamW with zero weight decay takes Adam's parameter update at every scalar type,
  floating point included.
- `GD.lean` and `GD/`: gradient descent contracts under strong monotonicity and a Lipschitz
  gradient, and converges linearly for strongly convex functions.
- `TensorOptimizer.lean`: the laws of a stream of steps, and
  `optim.GaLore.update_parameters_eq_sgd`, which says that projected SGD with the identity
  projector is SGD.
- `SOAP/Rotation.lean`: over `ℝ`, SOAP's bases stay orthogonal, and after its first step, with
  zero weight decay, its new parameters rotated into its basis are Adam's update of the rotated
  parameters and gradient (`rotate_update_parameters`).
- `Muon.lean` and `Muon/`: the exact and approximate contracts of a Muon orthogonalization
  backend, the QR backend that meets the exact one over `ℝ` under positive pivots, the
  Newton-Schulz backend that meets the approximate one whenever its residual check holds, and,
  over `ℝ`, that a Muon step commutes with orthogonal changes of a layer's bases.

## Documentation

The guide's page [Optimization Theory][guide] covers the update equations, the Muon and GaLore
contracts and the convergence of gradient descent. The docstrings of `Update.lean` and `Muon.lean`
give each update's equation and each backend's contract.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Foundations-of-Machine-Learning/Optimization-Theory/
