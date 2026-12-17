# `TorchLean/NN/Optimizer`

We write an optimizer step as a pure function so we can reason about the update independently of
the training loop. `Update.lean` defines SGD, momentum SGD, AdaGrad, RMSProp, Adam, AdamW,
Adadelta, GaLore-style projected SGD and Muon as pure functions on `Tensor α s`, and `SOAP.lean`
defines SOAP. Each update returns the next state and parameters. `LBFGS.lean` defines L-BFGS,
which evaluates its objective several times per step and so takes it as a closure.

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

SGD and Adam take torch's coupled weight decay (`weightDecay` of `optim.SGD.Options`,
`coupledWeightDecay` of `optim.Adam.Options`, torch's `weight_decay`): every step reads the gradient
`g + p * λ` of the parameter `p` (`optim.TensorOptimizer.withWeightDecay` on the host,
`optim.Lanes.Rule.withWeightDecay` and `Session.adamStepCUDA` on the device). AdamW's decoupled
decay is its own optimizer. ATen forms `g + p * λ` as one fused multiply-add and TorchLean rounds
the product and the sum apart, so the words can differ from torch's in the last places (a relative
`8.5 · 2⁻⁵²` at most over twenty steps of SGD, momentum SGD and Adam, measured against PyTorch 2.13
by `TorchLeanTest/Interop/Recipe.lean`).

L-BFGS (`LBFGS.lean`) is `torch.optim.LBFGS`: the same options and defaults (`optim.LBFGS.Config`,
`lr = 1`, `maxIter = 20`, `historySize = 100`, `toleranceGrad = 1e-7`, `toleranceChange = 1e-9`),
the same two-loop recursion and stopping tests, and with `lineSearch? := some .torch` the same
strong Wolfe line search. `optim.LBFGS.step` is one call of torch's `step(closure)` for any scalar
and any carrier of flat parameter vectors (`optim.LBFGS.Space`), with the objective as a closure
(`optim.LBFGS.Objective`). `nn.ObjectiveModule.lbfgs` (`TorchLean/NN/Module/LBFGS.lean`) runs it on
the trainable parameters of any objective module, on host tensors on the CPU and on device buffers
on CUDA. It is not an `optim.Algorithm`, since the trainer's update takes one gradient per step.
On Rosenbrock's function in binary64, with torch's closure written in the same operations, its
losses and parameters over eight steps are the words of torch's, with and without the line search.
On a small MLP, where the forward and backward passes round differently, the steps make torch's
evaluation and iteration counts, and their distance from torch's iterates is within 16 times that
of torch's own runs from a start one ulp away (4.4 times at most, measured on the CPU), for as long
as those stay within a relative `1e-5` of torch's run (`TorchLeanTest/Interop/LBFGS.lean`).

```lean
-- L-BFGS with torch's strong Wolfe line search on an objective module's parameters.
let run ← module.lbfgs { lineSearch? := some .torch }
for _ in [0:100] do
  let loss ← run.step inputs .nil
```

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
