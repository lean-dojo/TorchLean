# `TorchLean/NN/Tactic`

We use three tactics for differentiation and convergence proofs. `autograd` proves derivative
formulas and derivative certificates, `op_deriv` proves that a backward pass is the adjoint of the
derivative of its forward map, and `converges` proves limits and error bounds of iterations. The
tactics that need only the tensor library are in
[`TorchLean/Tensor/Tactic`](../../Tensor/Tactic/README.md).

## An example

```lean
import TorchLean.NN.Tactic.Autograd

example (x : ℝ) : HasDerivAt (fun y : ℝ => Real.exp (y * y))
    (2 * x * Real.exp (x * x)) x := by
  autograd
```

The tactic composes Mathlib's derivative rules, then checks that their result equals the
derivative stated in the goal.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the tactics. A proof imports the module of its tactic:

- `Autograd.lean`: the `autograd` and `autograd?` tactics and their tensor-node and graph rules.
- `Autograd/Scalar.lean`: the `@[autograd]` and `@[autograd simp]` attributes and the scalar rules.
- `OpDeriv.lean`: the `op_deriv` tactic.
- `Converges.lean`: the `converges` and `converges?` tactics and the `@[converges]` attribute.
- `Init.lean`: the Aesop rule sets `AutogradDeriv`, `Autograd`, `Converges` and `OpDeriv`, and the
  simp sets `autograd_simps` and `op_deriv_simps`.

A proved rule for a function of your own goes in with `@[autograd]`, a rewrite inside an
expression with `@[autograd simp]`, and a convergence rule with `@[converges]`. `autograd?` and
`converges?` show the proof script they found. A tactic fails when a domain, regularity or
step-size hypothesis is missing.

## Documentation

[docs/AUTOGRAD.md](../../../docs/AUTOGRAD.md) describes each tactic with examples: derivatives of
every order, tensor-node and graph certificates, backward passes and convergence.
The guide's page [Autograd Proofs][proofs] proves derivatives with `autograd` and a backward pass
with `op_deriv`.

[proofs]: https://lean-dojo.github.io/TorchLean/blueprint/Automatic-Differentiation/Autograd-Proofs/
