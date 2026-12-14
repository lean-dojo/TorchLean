/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Shape

/-!
# Batch mapping

A backend-independent recursion that applies an operation to each entry along the outer axis of a
shape-typed reference (`mapBatch`), and its reading half, which returns the entries themselves
(`splitBatch`). Eager and typed graph execution supply their own slicing, reshaping and
concatenation operations and share the traversal.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean

/--
Apply a reference-level operation independently to every entry of a leading axis.

The callbacks isolate the four structural operations needed by the recursion. Device backends may
replace this reference traversal with a fused primitive when the fused operation has the same
per-entry semantics.

The axis is split in half and each half is mapped recursively, so `f` runs on entries
`0, ..., n - 1` in order while every entry is sliced and concatenated once per level of a balanced
tree. Peeling one entry at a time would copy the remaining tail at every step.
-/
def mapBatch {m : Type → Type} [Monad m] {Ref : Shape → Type} {σ τ : Shape}
    (empty : m (Ref (.dim 0 τ)))
    (slice : ∀ {n : Nat}, Ref (.dim n σ) → (start len : Nat) →
      (h : start + len ≤ n) → m (Ref (.dim len σ)))
    (reshape : ∀ {s₁ s₂ : Shape}, Ref s₁ → Shape.size s₁ = Shape.size s₂ → m (Ref s₂))
    (concat : ∀ {n k : Nat}, Ref (.dim n τ) → Ref (.dim k τ) →
      m (Ref (.dim (n + k) τ)))
    (f : Ref σ → m (Ref τ)) {n : Nat} (x : Ref (.dim n σ)) : m (Ref (.dim n τ)) :=
  match n with
  | 0 => empty
  | 1 => do
      let head ← reshape (s₁ := .dim 1 σ) (s₂ := σ) x (by simp)
      let yHead ← f head
      reshape (s₁ := τ) (s₂ := .dim 1 τ) yHead (by simp)
  | k + 2 => do
      let half := (k + 2) / 2
      let left ← slice (n := k + 2) x 0 half (by omega)
      let right ← slice (n := k + 2) x half (k + 2 - half) (by omega)
      let yLeft ← mapBatch empty slice reshape concat f (n := half) left
      let yRight ← mapBatch empty slice reshape concat f (n := k + 2 - half) right
      let y ← concat (n := half) (k := k + 2 - half) yLeft yRight
      have hSize : half + (k + 2 - half) = k + 2 := by omega
      pure (hSize ▸ y)
termination_by n

/--
The entries of a leading axis, in order, by the traversal of `mapBatch`: the axis is split in half
and each half split recursively, and an entry of one row is reshaped to the entry's shape.

Every entry is sliced once per level of a balanced tree, so reading all `n` entries slices
`O(n log n)` scalars, and on a tape their pullbacks write as many. Reading each entry out of the
whole reference with its own selection costs as much per entry, the pullback of each such read
being the size of the whole reference, so `O(n²)` in all.
-/
def splitBatch {m : Type → Type} [Monad m] {Ref : Shape → Type} {σ : Shape}
    (slice : ∀ {n : Nat}, Ref (.dim n σ) → (start len : Nat) →
      (h : start + len ≤ n) → m (Ref (.dim len σ)))
    (reshape : ∀ {s₁ s₂ : Shape}, Ref s₁ → Shape.size s₁ = Shape.size s₂ → m (Ref s₂))
    {n : Nat} (x : Ref (.dim n σ)) : m {rows : Array (Ref σ) // rows.size = n} :=
  match n with
  | 0 => pure ⟨#[], rfl⟩
  | 1 => do
      let head ← reshape (s₁ := .dim 1 σ) (s₂ := σ) x (by simp)
      pure ⟨#[head], rfl⟩
  | k + 2 => do
      let half := (k + 2) / 2
      let left ← slice (n := k + 2) x 0 half (by omega)
      let right ← slice (n := k + 2) x half (k + 2 - half) (by omega)
      let rowsLeft ← splitBatch slice reshape (n := half) left
      let rowsRight ← splitBatch slice reshape (n := k + 2 - half) right
      pure ⟨rowsLeft.1 ++ rowsRight.1, by rw [Array.size_append, rowsLeft.2, rowsRight.2]; omega⟩
termination_by n

end TorchLean
