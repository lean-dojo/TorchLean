/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Operations

/-!
# Checked tensor construction from arrays

Readers of external payloads build tensors from arrays whose lengths are known only at run time. A
flat array becomes a tensor of a shape only when its length is the size of the shape
(`Tensor.ofArray?`), and an array of rows becomes a matrix only when it is rectangular
(`Tensor.ofRows?`), read in row-major order like a flat array. `Tensor.requireArray` reports a
length mismatch as an `IO` error.
-/

@[expose] public section

namespace TorchLean.Tensor

/-- Read a row-major array into a tensor of shape `shape`, or `none` when the array length differs
from `shape.size`. -/
def ofArray? {α : Type} [Storage α] (shape : Shape) (xs : Array α) :
    Option (Tensor α shape) :=
  if hSize : xs.size = shape.size then
    some <| Tensor.ofArray xs hSize
  else
    none

/-- Read an array of rows into a tensor of shape `[rows, cols]`: `none` unless `xs` has `rows` rows,
each of length `cols`, and otherwise the rows in order as a row-major array (`ofArray?`). -/
def ofRows? {α : Type} [Storage α] (rows cols : Nat) (xs : Array (Array α)) :
    Option (Tensor α [rows, cols]) :=
  if xs.size = rows && xs.all (·.size = cols) then ofArray? [rows, cols] xs.flatten else none

/-- Load a decoded array of values of type `α` into a tensor of shape `shape`. A length mismatch
throws an `IO` error that names `ctx` and both lengths. -/
def requireArray {α : Type} [Storage α] (ctx : String) (shape : Shape) (xs : Array α) :
    IO (Tensor α shape) := do
  match ofArray? shape xs with
  | some x => pure x
  | none =>
      throw <| IO.userError s!"{ctx}: expected {shape.size} values, got {xs.size}"

end TorchLean.Tensor
