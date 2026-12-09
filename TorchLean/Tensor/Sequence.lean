/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.OfFn

/-!
# Shape-prefix and sequence operations

`Sequence.mapAccum` threads a state through the indices of `Fin n`, up from `0` or, with
`reverse := true`, down from `n - 1`, and returns a `Tensor Result [n]` in index order, so the
traversal records its length in the result type.
`Tensor.mapEach` applies a function at every index of an arbitrary leading shape to the blocks of a
family of tensors; `Tensor.mapLeading` and `Tensor.zipEach` are its cases for one and two tensors.
-/

@[expose] public section

universe u v w x


namespace TorchLean

namespace Sequence

/-- Forward loop of `mapAccum`: visit `i, ..., n - 1` and append each result. -/
def mapAccumLoop {State : Type u} {Result : Type v} (n : Nat)
    (step : (i : Fin n) → State → State × Result) :
    (i : Nat) → i ≤ n → State → (acc : Array Result) → acc.size = i →
      State × { results : Array Result // results.size = n }
  | i, hi, state, acc, hSize =>
      if hLt : i < n then
        let (next, result) := step ⟨i, hLt⟩ state
        mapAccumLoop n step (i + 1) hLt next (acc.push result) (by rw [Array.size_push, hSize])
      else
        (state, ⟨acc, by grind⟩)
  termination_by i => n - i


/--
Traverse the indices of `Fin n`, threading a state and collecting one result per index: `0, ...,
n - 1`, or with `reverse := true` `n - 1, ..., 0`, the way reverse-mode passes through a
fixed-length sequence, such as backpropagation through time, thread their state. The results come
back in index order either way.

The result type `Tensor Result [n]` records that the traversal produced `n` values, and the
indexed step suits a source that is already a function `Fin n → α`. Results go into one array that
is packed into the tensor once, so the traversal is linear in `n`. The reverse traversal is the
forward loop over `Fin.rev`, its array read back to front.
-/
def mapAccum {State : Type u} {Result : Type v} [Storage Result]
    (n : Nat) (state : State) (step : (i : Fin n) → State → State × Result)
    (reverse : Bool := false) : State × Tensor Result [n] :=
  bif reverse then
    let (initial, results) :=
      mapAccumLoop n (fun i => step i.rev) 0 (Nat.zero_le n) state #[] rfl
    (initial, Tensor.ofFn fun i =>
      results.val[i.rev.val]'(by rw [results.property]; exact i.rev.isLt))
  else
    let (final, results) := mapAccumLoop n step 0 (Nat.zero_le n) state #[] rfl
    (final, Tensor.ofFn fun i => results.val[i.val]'(by rw [results.property]; exact i.isLt))

end Sequence

end TorchLean

namespace TorchLean.Tensor

/-- `f` applied at every index of a shared leading shape to the blocks of a family of tensors
whose block shapes depend on the member, the traversal behind `mapLeading` (one tensor) and
`zipEach` (two). The result's element type is independent of the inputs'. -/
def mapEach {ι : Type} {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    (leading : Shape) {shapes : ι → Shape} {outShape : Shape}
    (f : ((i : ι) → Tensor α (shapes i)) → Tensor β outShape)
    (xs : (i : ι) → Tensor α (leading ++ shapes i)) : Tensor β (leading ++ outShape) :=
  match leading with
  | .scalar => f xs
  | .dim _ rest => Tensor.stackLeading fun j => mapEach rest f fun i => Tensor.unstack (xs i) j

/--
Apply a function independently at every index of a leading shape.

Example:
```lean
-- A per-sample function applied along the leading axis: `[5, 3]` in, `[5, 1]` out, with no
-- loop over the batch.
def firstFeature (batch : Tensor Float [5, 3]) : Tensor Float [5, 1] :=
  Tensor.mapLeading [5] (fun row => Tensor.narrow row ⟨0, by decide⟩ 0 1) batch
```
-/
def mapLeading {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    (leading : Shape) {inShape outShape : Shape}
    (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (leading ++ inShape)) : Tensor β (leading ++ outShape) :=
  mapEach (ι := Unit) leading (fun xs => f (xs ())) fun _ => x

/-- Apply `f` to the two blocks at every index of a shared leading shape, the two-argument
`mapLeading`. -/
def zipEach {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    (leading : Shape) {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (leading ++ leftShape))
    (right : Tensor α (leading ++ rightShape)) : Tensor β (leading ++ outShape) :=
  mapEach (ι := Bool) (shapes := fun b => cond b leftShape rightShape) leading
    (fun xs => f (xs true) (xs false)) fun b => match b with | true => left | false => right

/-- `mapLeading` on a scalar leading shape is the function itself. -/
theorem mapLeading_scalar {α : Type u} [TorchLean.Storage α] {β : Type v}
    [TorchLean.Storage β] {inShape outShape : Shape} (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (Shape.scalar ++ inShape)) : mapLeading .scalar f x = f x :=
  rfl

/-- `mapLeading` over a leading axis stacks `mapLeading` over the rest on its slices. -/
theorem mapLeading_dim {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    {n : Nat} (rest : Shape) {inShape outShape : Shape} (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (Shape.dim n rest ++ inShape)) :
    mapLeading (.dim n rest) f x =
      Tensor.stackLeading fun i => mapLeading rest f (Tensor.unstack x i) :=
  rfl

/-- `zipEach` on a scalar leading shape is the function itself. -/
theorem zipEach_scalar {α : Type u} [TorchLean.Storage α] {β : Type v}
    [TorchLean.Storage β] {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (Shape.scalar ++ leftShape)) (right : Tensor α (Shape.scalar ++ rightShape)) :
    zipEach .scalar outShape f left right = f left right :=
  rfl

/-- `zipEach` over a leading axis stacks `zipEach` over the rest on the slices of both. -/
theorem zipEach_dim {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    {n : Nat} (rest : Shape) {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (Shape.dim n rest ++ leftShape))
    (right : Tensor α (Shape.dim n rest ++ rightShape)) :
    zipEach (.dim n rest) outShape f left right =
      Tensor.stackLeading fun i =>
        zipEach rest outShape f (Tensor.unstack left i) (Tensor.unstack right i) := by
  unfold zipEach
  rw [mapEach]
  congr 1
  funext j
  congr 1
  funext b
  cases b <;> rfl

end TorchLean.Tensor
