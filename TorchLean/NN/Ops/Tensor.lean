/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops
public import TorchLean.NN.Batch

/-!
# Tensor Operations over Backend References

`Ops.mapBatch` maps a function over the leading axis by slicing and concatenating references, the
shared traversal for a backend with no fused batch operation, and `Ops.splitBatch` returns the
slices themselves for a loop that threads a state through them. `nn.functional.mapLeading` maps a
function over any prefix shape: it flattens the prefix into one axis, maps over it with
`Ops.mapBatch` and restores the prefix. `autograd.Recording.elementwise` is its case of a scalar
function lifted to every entry.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {m : Type → Type} {α : Type} [Storage α] [Context α] [Monad m]
    [Ops (m := m) (α := α)]

/--
Apply `f` to each leading-axis slice and concatenate the results in order.

An empty leading axis returns an empty reference without calling `f`.
-/
def Ops.mapBatch {σ τ : Shape}
    (f : Ref (m := m) (α := α) σ → m (Ref (m := m) (α := α) τ)) {n : Nat}
    (x : Ref (m := m) (α := α) (Shape.dim n σ)) :
    m (Ref (m := m) (α := α) (Shape.dim n τ)) :=
  TorchLean.mapBatch
    (Ops.const (m := m) (α := α) (s := Shape.dim 0 τ) (Tensor.full (Shape.dim 0 τ) (0 : α)))
    (fun x start len h =>
      Ref.cast (Shape.slice_singleton (.dim _ _) ⟨0, by simp⟩ start len) <$>
        Ops.apply (m := m) (α := α)
          (.slice (s := .dim _ _) [⟨0, by simp⟩] [start] [start + len] [1]
            (Shape.sliceValid_singleton _ ⟨0, by simp⟩ start len h)) (x, ()))
    (fun x h => Ops.apply (m := m) (α := α) (.reshape h) (x, ()))
    (fun a b => Ops.apply (m := m) (α := α) (.cat (s := .dim 0 _) ⟨0, by simp⟩ [_, _]) (a, b, ()))
    f x

/-- The leading-axis slices of `x`, in order (`TorchLean.splitBatch`), through the slices and
reshapes of `Ops.mapBatch`: the row reads of a loop over the axis at `O(n log n)` copied scalars
and pullback work. Row `t` is `Tensor.readArray rows.1 rows.2 t`. -/
def Ops.splitBatch {σ : Shape} {n : Nat} (x : Ref (m := m) (α := α) (Shape.dim n σ)) :
    m {rows : Array (Ref (m := m) (α := α) σ) // rows.size = n} :=
  TorchLean.splitBatch
    (fun x start len h =>
      Ref.cast (Shape.slice_singleton (.dim _ _) ⟨0, by simp⟩ start len) <$>
        Ops.apply (m := m) (α := α)
          (.slice (s := .dim _ _) [⟨0, by simp⟩] [start] [start + len] [1]
            (Shape.sliceValid_singleton _ ⟨0, by simp⟩ start len h)) (x, ()))
    (fun x h => Ops.apply (m := m) (α := α) (.reshape h) (x, ()))
    x

/-- Apply a single-sample operation independently over an arbitrary prefix shape. -/
def nn.functional.mapLeading (leadingShape : Shape) {s t : Shape}
    (x : Ops.Ref (m := m) (α := α) (leadingShape ++ s))
    (f : Ops.Ref (m := m) (α := α) s → m (Ops.Ref (m := m) (α := α) t)) :
    m (Ops.Ref (m := m) (α := α) (leadingShape ++ t)) := do
  let xFlat ← Ops.apply (m := m) (α := α)
      (.reshape (s := leadingShape ++ s) (t := Shape.dim leadingShape.size s) (by
      simp [Shape.size_append])) (x, ())
  let yFlat ← Ops.mapBatch (m := m) (α := α) f xFlat
  Ops.apply (m := m) (α := α)
      (.reshape (s := Shape.dim leadingShape.size t) (t := leadingShape ++ t) (by
      simp [Shape.size_append])) (yFlat, ())

end TorchLean
