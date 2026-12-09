/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Datatype

/-!
# The identity matrix

`Tensor.eye rows cols` has ones on its main diagonal and zeros elsewhere, over any scalar with
`0` and `1`, and `Tensor.eye n` is the `n × n` identity matrix. Matrix products are contractions:
`Tensor.matmul` multiplies two matrices, and `Tensor.contract` with `Shape.ContractValid.matvec`
or `Shape.ContractValid.vecmat` multiplies a matrix and a vector.
-/

@[expose] public section


namespace TorchLean.Tensor

/-- The `rows × cols` matrix with ones where the row and column indices agree and zeros elsewhere,
as `torch.eye(rows, cols)`; with the default `cols = rows` it is the identity matrix. Its diagonal
test compares natural-number indices, so it needs no equality test on scalars. -/
def eye {α : Type} [TorchLean.Storage α] [Zero α] [One α]
    (rows : Nat) (cols : Nat := rows) : Tensor α [rows, cols] :=
  Tensor.ofCoordFn fun coordinate =>
    if coordinate.1.val == coordinate.2.1.val then 1 else 0

end TorchLean.Tensor
