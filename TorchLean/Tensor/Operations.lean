/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Axes
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Shape
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Promotion
public import TorchLean.Tensor.ConcatSlice
public import TorchLean.Tensor.Constructors -- shake: keep
public import TorchLean.Tensor.Contract
public import Mathlib.Data.Prod.TProd

/-!
# Public Tensor Operations

Shape-polymorphic operations on `TorchLean.Tensor`: element casts, pointwise arithmetic that
promotes mixed element types, `linear`, coordinate reads and updates, the `mapLeading` laws, and
the axis operations that stack, repeat, concatenate, append and flatten. Each operation delegates
to the canonical specification or buffer-level operation.

`linspace` and `cartesianProd` build coordinate grids, as `torch.linspace` and
`torch.cartesian_prod` do. `cartesianProd lengths vectors` takes one vector per entry of `lengths`,
of that length, as a tuple `(x, y, …, ())`.
-/

@[expose] public section

open TorchLean.Shape (size_append)

namespace TorchLean.Tensor

/-- Selecting one independently mapped batch row recovers the result for that row. -/
@[simp] theorem unstack_mapLeading {α : Type} [TorchLean.Storage α]
    {batch : Nat} {inShape outShape : Shape}
    (f : Tensor α inShape → Tensor α outShape)
    (xs : Tensor α (Shape.dim batch inShape)) (i : Fin batch) :
    unstack (mapLeading [batch] f xs) i = f (unstack xs i) := by
  simp [mapLeading_dim, mapLeading_scalar]

/-- Independent mapping commutes with composition across any leading shape. -/
theorem mapLeading_comp {α : Type} [TorchLean.Storage α]
    (leading : Shape) {s₁ s₂ s₃ : Shape}
    (f : Tensor α s₁ → Tensor α s₂) (g : Tensor α s₂ → Tensor α s₃)
    (xs : Tensor α (leading ++ s₁)) :
    mapLeading leading (fun x => g (f x)) xs =
      mapLeading leading g (mapLeading leading f xs) := by
  induction leading with
  | scalar => rfl
  | dim n rest ih =>
      simp [mapLeading_dim, ih]

/-- Add equally shaped tensors, automatically promoting mixed element types. -/
def add {α β γ : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [TorchLean.Storage γ]
    [Tensor.Pointwise .add α β γ]
    {shape : Shape} (left : Tensor α shape) (right : Tensor β shape) :
    Tensor γ shape :=
  Tensor.Pointwise.apply (op := .add) left right

/-- Multiply equally shaped tensors, automatically promoting mixed element types. -/
def mul {α β γ : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [TorchLean.Storage γ]
    [Tensor.Pointwise .mul α β γ]
    {shape : Shape} (left : Tensor α shape) (right : Tensor β shape) :
    Tensor γ shape :=
  Tensor.Pointwise.apply (op := .mul) left right

/-- Subtract equally shaped tensors, automatically promoting mixed element types. -/
def sub {α β γ : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [TorchLean.Storage γ]
    [Tensor.Pointwise .sub α β γ]
    {shape : Shape} (left : Tensor α shape) (right : Tensor β shape) :
    Tensor γ shape :=
  Tensor.Pointwise.apply (op := .sub) left right

/-- Divide equally shaped tensors, automatically promoting mixed element types. The default
`eps := none` divides by `right` itself, bit for bit; `eps := some e` divides by `right + e` at
every coordinate, a shifted divisor that is still zero where `right` is `-e`. -/
def div {α β γ : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [TorchLean.Storage γ]
    [Tensor.Pointwise .div α β γ] [Add β]
    {shape : Shape} (left : Tensor α shape) (right : Tensor β shape)
    (eps : Option β := none) : Tensor γ shape :=
  match eps with
  | none => Tensor.Pointwise.apply (op := .div) left right
  | some e => zipWith (fun x y => Tensor.Pointwise.scalar (op := .div) x (y + e)) left right

/-- Stack `count` equally shaped tensors along a new axis at position `dim`, as
`torch.stack(tensors, dim)`.

The recursion peels leading dimensions until it reaches the insertion point, where the `dim = 0`
case is plain `Tensor.stackLeading`. Each level evaluates the slices of the family once, into an
array (`Tensor.readArray`), so a deeper level reads them instead of slicing the inputs again. The
last branch cannot occur, because `dim + 1 ≤ 0` fails for a scalar shape, and `grind` closes it
from that arithmetic. -/
def stack {α : Type} [TorchLean.Storage α] {count : Nat} :
    {shape : Shape} → (dim : Nat) → (tensors : Fin count → Tensor α shape) →
      (hDim : dim ≤ shape.rank := by simp) → Tensor α (shape.insertIdx dim count)
  | shape, 0, tensors, _ => by
      rw [List.insertIdx_zero]
      exact TorchLean.Tensor.stackLeading tensors
  | .dim _ rest, dim + 1, tensors, hDim =>
      TorchLean.Tensor.stackLeading fun i =>
        let slices := Array.ofFn fun j => Tensor.unstack (tensors j) i
        stack dim (Tensor.readArray slices Array.size_ofFn)
          (by simp only [Shape.rank_cons] at hDim; grind)
  | .scalar, dim + 1, _, hDim => by
      simp only [Shape.rank_nil] at hDim
      grind

/-- Repeat a tensor `count` times along an axis inserted at position `dim`. -/
def repeatAxis {α : Type} [TorchLean.Storage α]
    {shape : Shape} (dim count : Nat) (tensor : Tensor α shape)
    (hDim : dim ≤ shape.rank := by simp) : Tensor α (shape.insertIdx dim count) :=
  stack dim (fun _ => tensor) hDim

/-- Repeat a tensor `count` times along a leading axis. -/
def repeatLeading {α : Type} [TorchLean.Storage α]
    {shape : Shape} (count : Nat) (tensor : Tensor α shape) :
    Tensor α (Shape.dim count shape) :=
  Tensor.stackLeading fun _ => tensor

/-- Selecting from a leading-axis repetition recovers the repeated tensor. -/
@[simp] theorem unstack_repeatLeading {α : Type} [TorchLean.Storage α]
    {count : Nat} {shape : Shape} (tensor : Tensor α shape)
    (index : Fin count) :
    unstack (repeatLeading count tensor) index = tensor := by
  simp [repeatLeading]

/-- The entry at column `column` of the grid point `point`: the entry of that column's vector at
the point's index along it. -/
def cartesianEntry {α : Type} [TorchLean.Storage α] :
    {lengths : Shape} → List.TProd (fun n => Tensor α [n]) lengths → lengths.Coord →
      Fin lengths.rank → α
  | _ :: _, (vector, _), (index, _), ⟨0, _⟩ => vector[index]
  | _ :: _, (_, rest), (_, point), ⟨column + 1, h⟩ =>
      cartesianEntry rest point ⟨column, Nat.lt_of_succ_lt_succ h⟩

/--
Cartesian product of coordinate vectors, as a batch of points.

`cartesianProd lengths vectors` takes one vector per entry of `lengths`, of that length. Its rows
are the `lengths.size` points in row-major order of `lengths`, the first vector varying slowest:
row `r` holds, in column `c`, the entry of vector `c` at index `c` of `Shape.Coord.unlinearize r`.
For two vectors, `cartesianProd [m, n] (x, y, ())` has row `i * n + j` equal to `[x[i], y[j]]`.
An empty vector gives no rows; one vector gives a column; no vector gives one empty row.

PyTorch analogue: `torch.cartesian_prod(x, y, …)`, with the same row order. PyTorch returns the
vector itself for one vector, where this is its `[n, 1]` column, and raises for none.
-/
def cartesianProd {α : Type} [TorchLean.Storage α] (lengths : Shape)
    (vectors : List.TProd (fun n => Tensor α [n]) lengths) :
    Tensor α [lengths.size, lengths.rank] :=
  Tensor.ofCoordFn fun (row, column, _) =>
    cartesianEntry vectors (Shape.Coord.unlinearize row) column

/--
Linearly spaced points including endpoints.

`linspace lower upper count` returns a vector tensor of shape `(count,)`:
- empty if `count = 0`
- `[lower]` if `count = 1`
- otherwise `count` points from `lower` to `upper`, with both endpoints returned unchanged.

Interior point `i` of `n + 2` uses `t = i / (n + 1)` and `s = (n + 1 - i) / (n + 1)`, each
rounded once from the exact rational. Finite endpoints of one strict sign give
`lower + t * (upper - lower)`, replaced by `upper` where it rounds past `upper`, and other finite
endpoints give `s * lower + t * upper`. The points other than NaNs are monotone, and finite
endpoints give finite points: `upper - lower` in the first form and `s * lower + t * upper` in the
second are at most the larger endpoint in magnitude. Beside an endpoint that is infinite or NaN,
the interior points are the limit of the exact interpolation, read off the endpoints before any
weight is applied: the infinite or NaN endpoint beside a finite one, and `lower + upper` beside
another infinity or a NaN. So `linspace 0 (+∞) count` is `+∞` inside also where `t` rounds to `0`,
as at the second of `2 ^ 26 + 1` points in binary16, where `s * lower + t * upper` would be
`0 * (+∞)`, NaN. Opposite infinities and a NaN endpoint give NaN inside.

PyTorch analogue: `torch.linspace`, which steps from each end by the rounded `step`, so interior
points can differ in the last bits. Its ends are `start + step * 0` and `end - step * 0`: a `-0`
end can come back as `+0`, and a `step` that overflows gives NaN ends.
-/
def linspace {α : Type} [TorchLean.Storage α] [Context α]
    (lower upper : α) (count : Nat) :
    Tensor α [count] :=
  match count with
  | 0 => by
      simpa using
        Tensor.stack (α := α) (count := 0) (shape := []) 0 Fin.elim0
  | 1 => Tensor.repeatAxis 0 1 (Tensor.full [] lower)
  | n + 2 =>
      let finite := Context.isFinite lower && Context.isFinite upper
      let sameSign := decide (lower > 0 ∧ upper > 0 ∨ 0 > lower ∧ 0 > upper)
      Tensor.stack 0 (fun i =>
        let t : α := ((i.val / (n + 1) : Rat) : α)
        let s : α := (((n + 1 - i.val : Nat) / (n + 1) : Rat) : α)
        let point :=
          if i.val = 0 then lower
          else if i.val = n + 1 then upper
          else if !finite then
            if Context.isFinite lower then upper
            else if Context.isFinite upper then lower
            else lower + upper
          else if sameSign then
            let x := lower + t * (upper - lower)
            if upper > lower ∧ x > upper ∨ lower > upper ∧ upper > x then upper else x
          else s * lower + t * upper
        Tensor.full [] point)

/--
Concatenate tensors along their outermost axis.

`concat` is `concatAfter .scalar` at the simpler index shape `.dim n shape`, where `concatAfter`
produces `Shape.scalar ++ .dim n suffix`. The `@[simp]` lemmas `unstack_concat_left`
and `unstack_concat_right` are stated at the simpler shape, so a KV-cache append closes by `simp`
with no shape rewrite. A single `concatAfter` with a defaulted leading shape would lose that form,
which is why `concat` is a separate definition.

Example:
```lean
-- Join on the leading axis: `2 + 3` rows that share the row shape `[2]`.
def top : Tensor Float [2, 2] := [[1.0, 2.0], [3.0, 4.0]]

def bottom : Tensor Float [3, 2] := [[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]

def stacked : Tensor Float [5, 2] := Tensor.concat top bottom
```
-/
def concat {α : Type} [TorchLean.Storage α]
    {leftCount rightCount : Nat} {shape : Shape}
    (left : Tensor α (.dim leftCount shape))
    (right : Tensor α (.dim rightCount shape)) :
    Tensor α (.dim (leftCount + rightCount) shape) :=
  cat (s := .dim 0 shape) ⟨0, by simp⟩ ![leftCount, rightCount]
    (Fin.cons left (Fin.cons right finZeroElim)) (.dim (leftCount + rightCount) shape)

/--
Concatenate at the axis immediately following a known leading shape, which is held fixed, as
`flatten` holds it.

Example:
```lean
-- The same join one axis further in, past a leading batch axis: `[4, 2, 3]` and `[4, 5, 3]`
-- become `[4, 7, 3]`.
def joined (left : Tensor Float [4, 2, 3]) (right : Tensor Float [4, 5, 3]) :
    Tensor Float [4, 7, 3] :=
  Tensor.concatAfter [4] left right
```
-/
def concatAfter {α : Type} [TorchLean.Storage α]
    (leading : Shape) {leftCount rightCount : Nat} {suffix : Shape}
    (left : Tensor α (leading ++ (.dim leftCount suffix)))
    (right : Tensor α (leading ++ (.dim rightCount suffix))) :
    Tensor α (leading ++ (.dim (leftCount + rightCount) suffix)) :=
  cat (s := leading ++ (.dim 0 suffix)) ⟨leading.rank, leading.rank_lt_rank_append suffix 0⟩
    ![leftCount, rightCount]
    (Fin.cons (castShape left (leading.set_append_rank suffix 0 leftCount).symm)
      (Fin.cons (castShape right (leading.set_append_rank suffix 0 rightCount).symm)
        finZeroElim))
    (leading ++ (.dim (leftCount + rightCount) suffix))

/-- Selecting an entry from the left side of an outer-axis concatenation recovers that entry. -/
@[simp] theorem unstack_concat_left {α : Type} [TorchLean.Storage α]
    {leftCount rightCount : Nat} {shape : Shape}
    (left : Tensor α (.dim leftCount shape))
    (right : Tensor α (.dim rightCount shape))
    (index : Fin leftCount) :
    Tensor.unstack (concat left right) ⟨index, by omega⟩ = Tensor.unstack left index := by
  apply Tensor.ext
  intro coordinate
  unfold Tensor.unstack
  simp only [Tensor.get_ofCoordFn]
  change (concat left right) (⟨index, by omega⟩, coordinate) = left (index, coordinate)
  rw [concat, cat_cons_apply, dite_eq_left index.isLt]

/-- Selecting an entry from the right side of an outer-axis concatenation recovers that entry. -/
@[simp] theorem unstack_concat_right {α : Type} [TorchLean.Storage α]
    {leftCount rightCount : Nat} {shape : Shape}
    (left : Tensor α (.dim leftCount shape))
    (right : Tensor α (.dim rightCount shape))
    (index : Fin rightCount) :
    Tensor.unstack (concat left right)
        ⟨leftCount + index, by grind⟩ =
      Tensor.unstack right index := by
  apply Tensor.ext
  intro coordinate
  unfold Tensor.unstack
  simp only [Tensor.get_ofCoordFn]
  change
    (concat left right) (⟨leftCount + index, by grind⟩, coordinate) =
      right (index, coordinate)
  rw [concat, cat_cons_apply, dite_eq_right_of_eq_false (by simp)]
  exact congrArg right (Prod.ext (Fin.ext (by simp)) rfl)

/--
Append one entry after the last one of the outermost axis, as `Fin.snoc` appends to a tuple.

`snoc past entry` is `concat past (repeatLeading 1 entry)`: a KV cache gains one token, a position
schedule one position. `unstack_snoc_last` reads `entry` at index `count` and
`unstack_snoc_castSucc` reads `past` below it.
-/
def snoc {α : Type} [TorchLean.Storage α] {count : Nat} {shape : Shape}
    (past : Tensor α (.dim count shape)) (entry : Tensor α shape) :
    Tensor α (.dim (count + 1) shape) :=
  concat past (repeatLeading 1 entry)

/-- The appended entry is the last one, as in `Fin.snoc_last`. -/
@[simp] theorem unstack_snoc_last {α : Type} [TorchLean.Storage α]
    {count : Nat} {shape : Shape} (past : Tensor α (.dim count shape)) (entry : Tensor α shape) :
    unstack (snoc past entry) (Fin.last count) = entry :=
  (unstack_concat_right past (repeatLeading 1 entry) 0).trans (unstack_repeatLeading entry 0)

/-- Below the appended entry the tensor reads as `past`, as in `Fin.snoc_castSucc`. -/
@[simp] theorem unstack_snoc_castSucc {α : Type} [TorchLean.Storage α]
    {count : Nat} {shape : Shape} (past : Tensor α (.dim count shape)) (entry : Tensor α shape)
    (index : Fin count) :
    unstack (snoc past entry) index.castSucc = unstack past index :=
  unstack_concat_left past (repeatLeading 1 entry) index

/--
Flatten the axes `middle` that follow `leading` into one row-major axis and keep the axes
`trailing` after them, as `torch.flatten(input, start_dim, end_dim)` does with
`start_dim = leading.rank` and `end_dim = leading.rank + middle.rank - 1`. By default `middle` is
every axis after `leading` and `trailing` is empty. The span is checked by
`h : middle ++ trailing = source`, and the result is a `reshape`, so no entry moves. A `middle` of
rank zero inserts an axis of extent one, as `torch.flatten` turns a scalar into a one-element
vector. A prefix of each flattened vector is `narrow` at the new axis.

Example:
```lean
-- Keep the batch axis, flatten the rest: `[8, 3, 4, 4]` to `[8, 48]`.
def vectors (images : Tensor Float [8, 3, 4, 4]) : Tensor Float [8, 48] :=
  Tensor.flatten [8] images

-- Flatten only the two middle axes: `[2, 3, 4, 5]` to `[2, 12, 5]`.
def merged (x : Tensor Float [2, 3, 4, 5]) : Tensor Float [2, 12, 5] :=
  Tensor.flatten [2] x (middle := [3, 4]) (trailing := [5])
```
-/
def flatten {α : Type} [TorchLean.Storage α]
    (leading : Shape) {source : Shape} (tensor : Tensor α (leading ++ source))
    (middle : Shape := source) (trailing : Shape := [])
    (h : middle ++ trailing = source := by simp) :
    Tensor α (leading ++ middle.size :: trailing) :=
  Tensor.reshape tensor _ (by rw [← h]; simp [Shape.size_append])

end TorchLean.Tensor
