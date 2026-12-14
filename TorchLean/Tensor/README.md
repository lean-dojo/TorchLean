# `TorchLean/Tensor`

You can use TorchLean just for tensor algebra. In `Tensor α s`, `α` is the type of each entry and
`s` is the shape. We use the same type to run computations on the CPU and to prove theorems about
tensor operations and layers.

This library depends on FloatLib and Mathlib. You can import it on its own.

`Tensor α s` is a structure over a scalar type `α` and a shape `s : Shape` (a `List Nat`). It holds
one row-major buffer, whose representation the `Storage α` instance selects (for example
`FloatArray` for `Float` and `ByteArray` for `UInt8`), and a proof `size_eq` that the buffer has
`Shape.size s` entries. Shape constraints are therefore part of the types of tensor operations and
are checked during elaboration.

## An example

```lean
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean

def left : Tensor Nat [2, 2] := [[1, 2], [3, 4]]
def right : Tensor Nat [2, 2] := [[10, 20], [30, 40]]

#eval left + right
-- [[11, 22], [33, 44]]
```

A ragged literal, or a literal of another shape, is an elaboration error.

## Building and using it

`scripts/lake.sh build TorchLean.Tensor` builds the layer. Tensor-only code imports the modules it
uses and opens `TorchLean`: `TorchLean.Tensor.LinearAlgebra` for construction, conversion,
arithmetic, reductions and factorizations, `TorchLean.Tensor.Literal` for bracket literals, and
`TorchLean.Tensor.Einops.Elab.Transform`, `TorchLean.Tensor.Einops.Elab.Einsum` and
`TorchLean.Tensor.Einops.Elab.Pack` for the einops operations, whose syntax is enabled by
`open scoped TorchLean.Einops`. Specification code imports the modules it builds on, such as
`TorchLean.Tensor.Layers.Linear`, and model code the modules of [`TorchLean/NN`](../NN/README.md).

- `Rep.lean`, `Storage.lean` and `Datatype.lean`: the tensor type, its storage and its indexing.
- `Op/`: the operator table, with each operator's rule, wire codec and certificates.
- `Layers/`: forward and backward specifications of common layers.
- `Reduce/`: reductions and reduction orders.
- `Context.lean`, `ConfiguredBinary.lean` and `HalfPrecision.lean`: the scalar backends.
- `Einops/` and [`Tactic/`](Tactic/README.md): the einops operations and the tensor tactics.

## Documentation

[docs/TENSOR.md](../../docs/TENSOR.md) is the reference for the tensor type, construction and
conversion, indexing, the einops operations, reductions and their orders, linear algebra, the
scalar backends, the operator table, the layers, and every directory and file. The guide pages
[Tensors][shapes] and [Registered Operators][table] cover the same material with runnable
examples.

[shapes]: https://lean-dojo.github.io/TorchLean/blueprint/Tensor-Programming/Tensors/
[table]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/
