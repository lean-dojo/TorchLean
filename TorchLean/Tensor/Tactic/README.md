# `TorchLean/Tensor/Tactic`

You can use these tactics with the tensor library alone.

- `verify` proves a property from a checker's result and the checker's soundness theorem.
- `einops` proves tensor identities.
- `tensor_shape` proves the output-shape equation of an operator that takes its output shape as
  an argument, such as `contract`, `cat`, `gather` and `permute`.
- `except_cases` splits a successful `Except` computation.
- `reduce_order` proves the coverage and the depth bound of a reduction order.

The `autograd`, `op_deriv` and `converges` tactics are in
[`TorchLean/NN/Tactic`](../../NN/Tactic/README.md).

## An example

```lean
import TorchLean.Tensor.Tactic.Verify.Lowering

open TorchLean TorchLean.Einops

example {R : Type} [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einops.Einsum) (inputs : checked.InputTensors R) :
    Lowering.einsum checked inputs = Semantics.denoteEinsum checked inputs := by
  verify
```

`Verify/Lowering.lean` registers `Lowering.einsum_eq_denoteEinsum` for `verify`, so the statement
holds for every checked einsum plan and every input: the executable lowering equals the tensor
semantics `Semantics.denoteEinsum`.

## Building and using it

`scripts/lake.sh build TorchLean.Tensor` builds the tactics. A proof imports the module of the
tactic it uses:

- `Verify.lean`: `verify`, `verify?`, which shows the rules and checks used, and the `@[verify]`
  attribute that registers a checker's soundness theorem. `Verify/Lowering.lean` registers the
  theorems for checked einsum plans.
- `Einops.lean` and `Einops/`: `einops`. `Einops/Report.lean` adds `einops?`, which explains a
  tensor transformation without closing the goal.
- `TensorShape.lean`: `tensor_shape` and the `@[tensor_shape_simps]` attribute.
- `Except.lean`: `except_cases`.
- `ReduceOrder.lean`: `reduce_order`, which proves `order.Covers n` and `(order.tree n).depth ≤ k`
  for a composition of `ReduceOrder`s, and the command `#reduce_order order n`, which shows the
  tree, its depth, its coverage and the error factor `(1 + u)^d - 1` for binary16, bfloat16,
  binary32 and binary64.
- `Init.lean`: the Aesop rule set `Verify` used by `verify`, and `instantiateOuterLets`, an
  expression helper for the einops tactics.

The tactics call no external solver. `verify` fails unless the registered theorems and checked
evidence close every goal.

## Documentation

The [tactics section of docs/TENSOR.md](../../../docs/TENSOR.md#tactics) documents each tactic
with examples, including a CROWN query proved safe by `verify`.
