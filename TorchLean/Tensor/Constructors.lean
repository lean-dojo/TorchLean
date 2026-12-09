/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

-- Downstream modules reach the marked imports through this module. Import shaking cannot see
-- those downstream uses, so keep the marked imports.
module -- shake: keep-downstream

public import TorchLean.Tensor.ConfiguredBinary -- shake: keep
public import TorchLean.Tensor.Complex -- shake: keep
public import TorchLean.Tensor.Conversion -- shake: keep
public import TorchLean.Tensor.Rep.Traversal.Sequence

/-!
# Public Tensor Constructors

Constructors of `TorchLean.Tensor` values: scalar literals, one-hot encodings, validated index
tensors, scans and windows. The constant constructors `full`, `zeros` and
`ones` live with the specification-layer constructors so that spec code can use them too.

`TorchLean.Tensor.ConfiguredBinary` supplies FloatLib's configured binary scalar types and
their TorchLean contexts, so the same constructors accept both native and configured precisions.
-/

@[expose] public section

universe u v w x

namespace TorchLean

namespace Tensor

/--
Lift a natural-number literal into a rank-zero tensor.

The expected tensor type fixes both the scalar representation and the empty shape, so
`1 : Tensor α []` needs no constructor call.
-/
instance scalarOfNat {α : Type u} [TorchLean.Storage α] {n : Nat} [OfNat α n] :
    OfNat (Tensor α []) n where
  ofNat := TorchLean.Tensor.scalar (OfNat.ofNat n)

/--
Lift a decimal or scientific literal into a rank-zero tensor.

Any scalar type with `OfScientific`, executable or proof-oriented, gets the same literal syntax.
-/
instance scalarOfScientific {α : Type u} [TorchLean.Storage α] [OfScientific α] :
    OfScientific (Tensor α []) where
  ofScientific mantissa exponentSign decimalExponent :=
    TorchLean.Tensor.scalar <|
      OfScientific.ofScientific mantissa exponentSign decimalExponent

/-- One-hot encode every index along an appended final axis of length `n`, as
`F.one_hot(indices, num_classes)`; a single index `k` is `.scalar k`. -/
def oneHot {α : Type u} [TorchLean.Storage α] [Zero α] [One α] (n : Nat) :
    {s : Shape} → Tensor (Fin n) s → Tensor α (s ++ [n])
  | .scalar, indices => TorchLean.Tensor.stackLeading fun i =>
      TorchLean.Tensor.scalar (if decide (i = indices.item) then (1 : α) else 0)
  | .dim _ _, indices => TorchLean.Tensor.stackLeading fun i =>
      oneHot (α := α) n (TorchLean.Tensor.unstack indices i)

/-- The one-hot encoding of a single index `k` is the vector of length `n` with a single `1` at
index `k`. -/
@[simp] theorem oneHot_scalar {α : Type u} [TorchLean.Storage α] [Zero α] [One α] (n : Nat)
    (k : Fin n) :
    Tensor.oneHot (α := α) n (Tensor.scalar k) =
      Tensor.stackLeading fun i => Tensor.scalar (if i = k then 1 else 0) := by
  simp [oneHot]

/-- Decide whether every tensor entry is smaller than `n`. -/
def decidableForallLt (n : Nat) :
    {s : Shape} → (x : Tensor Nat s) →
      Decidable (TorchLean.Tensor.Forall (fun k => k < n) x)
  | .scalar, _ => by
      unfold TorchLean.Tensor.Forall
      infer_instance
  | .dim _ _, tensor =>
      letI : DecidablePred
          (fun i => TorchLean.Tensor.Forall (fun k => k < n) (TorchLean.Tensor.unstack tensor i)) :=
        fun i => decidableForallLt n (TorchLean.Tensor.unstack tensor i)
      by
        unfold TorchLean.Tensor.Forall
        exact Fintype.decidableForallFintype

/-- Attach a proved scalar bound to every entry of a tensor. -/
def boundIndices (n : Nat) :
    {s : Shape} → (x : Tensor Nat s) →
      TorchLean.Tensor.Forall (fun k => k < n) x → Tensor (Fin n) s
  | .scalar, tensor, h => TorchLean.Tensor.scalar ⟨tensor.item, h⟩
  | .dim _ _, tensor, h =>
      TorchLean.Tensor.stackLeading fun i =>
        boundIndices n (TorchLean.Tensor.unstack tensor i) (h i)

/-- Check that every entry is below `n` and return the tensor as bounded indices, or an error
naming the valid range `[0, n)`. -/
def checkIndices (n : Nat) {s : Shape} (x : Tensor Nat s) :
    Except String (Tensor (Fin n) s) :=
  letI := decidableForallLt n x
  if h : TorchLean.Tensor.Forall (fun k => k < n) x then
    .ok (boundIndices n x h)
  else
    .error s!"tensor contains an index outside the valid range [0, {n})"

/-- Run each slice's action once, in index order, then stack the results along a new leading
axis with `Tensor.stackLeading`. -/
def stackLeadingM {m : Type u → Type v} [Monad m] {α : Type u} [TorchLean.Storage α]
    {count : Nat} {shape : Shape} (components : Fin count → m (Tensor α shape)) :
    m (Tensor α (Shape.dim count shape)) := do
  let values ← Tensor.sequenceFinM components
  pure (TorchLean.Tensor.stackLeading values)

/-- Apply an effectful scalar function to every entry in row-major order. -/
def mapM {m : Type v → Type w} [Monad m] {α : Type u} {β : Type v}
    [TorchLean.Storage α] [TorchLean.Storage β] {shape : Shape}
    (f : α → m β) (tensor : Tensor α shape) : m (Tensor β shape) :=
  generateFlatM shape fun index => f (Tensor.getFlat tensor index)

/-- If `mapM f tensor` returns `some result`, `f` returns the entry of `result` at each entry of
`tensor`. -/
theorem forall₂_of_mapM_eq_some {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    {shape : Shape} {f : α → Option β} {tensor : Tensor α shape} {result : Tensor β shape}
    (h : mapM f tensor = some result) : Forall₂ (fun x y => f x = some y) tensor result := by
  unfold mapM generateFlatM at h
  obtain ⟨values, hv, heq⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj heq
  refine forall₂_iff.mpr fun coordinate => ?_
  simpa [Tensor.get] using sequenceFinM_get_of_eq_some hv (Shape.Coord.linearize coordinate)

/-- Effectful right-to-left scan with one output per input entry. Entry `i` is `step values[i]`
applied to entry `i + 1`, starting from `initial`, which is not itself an output.

Effects run from the last input to the first, and a failing step stops the scan as `m` dictates.
-/
def scanrM {m : Type v → Type w} [Monad m] {α : Type u} {β : Type v}
    [TorchLean.Storage α] [TorchLean.Storage β] {n : Nat}
    (step : α → β → m β) (initial : β) (values : Tensor α [n]) : m (Tensor β [n]) := do
  let build : StateT β m (Tensor β [n]) :=
    generateFlatM [n] fun flat => do
      let index : Fin n := ⟨flat.val, by simpa using flat.isLt⟩
      let next ← liftM (step values[index.rev] (← MonadState.get))
      MonadState.set next
      pure next
  let (reversed, _) ← build.run initial
  pure (TorchLean.Tensor.ofFn fun index => reversed[index.rev])

/-- Right-to-left scan with one output per input entry, excluding the terminal accumulator. -/
def scanr {α : Type u} {β : Type v} [TorchLean.Storage α] [TorchLean.Storage β] {n : Nat}
    (step : α → β → β) (initial : β) (values : Tensor α [n]) : Tensor β [n] :=
  Id.run (scanrM (fun value accumulator => pure (step value accumulator)) initial values)

/--
The `length` entries of `values` starting at `offset`, with `pad` past the end.

Callers pass plain `offset` and `length` values and never build bounded indices. The token, byte
and minibatch window helpers are built on it.
-/
def window {α : Type u} [TorchLean.Storage α] {count : Nat}
    (values : Tensor α [count]) (length : Nat) (offset : Nat := 0) (pad : α) :
    Tensor α [length] :=
  Tensor.ofFlatFn fun i =>
    if h : offset + i.val < count then values[(⟨offset + i.val, h⟩ : Fin count)] else pad

end Tensor
end TorchLean
