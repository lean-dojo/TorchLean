/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.TensorPack

/-!
# Supervised Samples

`Sample.Supervised α σ τ γ` is a typed input-target record, the `(input, target)` pair a PyTorch
dataset yields, with both shapes in the type: an input in the scalar `α` and a target with entries
in `γ`, the scalar itself by default and class indices `Fin classes` for labels. Datasets and
trainers pass samples in this form, and `Sample.Batch` is the same record with a leading batch
dimension. `mapInput`, `mapTarget` and `map` transform the tensors. `Sample.Entry α classes` is the
entry type of a target or an input in a dataset of the scalar `α`: `α` itself, or `Fin c` for
`some c`, class labels for a target and indices such as token ids for an input.
-/

@[expose] public section

namespace TorchLean.Sample

/-- A supervised input-target sample with both shapes tracked statically, its target entries in
`γ`: the scalar `α` by default, class indices for labels. -/
structure Supervised (α : Type) [TorchLean.Storage α]
    (σ τ : Shape) (γ : Type := α) [TorchLean.Storage γ] where
  /-- Model input. -/
  input : Tensor α σ
  /-- Expected model output, or the class indices it is scored against. -/
  target : Tensor γ τ
deriving Repr

/-- A fixed-size minibatch whose tensors share the leading dimension `n`. -/
abbrev Batch (α : Type) [TorchLean.Storage α]
    (n : Nat) (σ τ : Shape) (γ : Type := α) [TorchLean.Storage γ] :=
  Supervised α (Shape.dim n σ) (Shape.dim n τ) γ

/-- The entry type of a target or an input in a dataset of the scalar `α`: `α` for `none`,
indices `Fin classes` for `some classes` (class labels of a target, token ids of an input).
Reducible, so that a target of `none` is a tensor in `α` to instance search. -/
@[reducible] def Entry (α : Type) : Option Nat → Type
  | none => α
  | some classes => Fin classes

/-- The storage of a target entry: that of `α` for `none`, that of `Fin classes` for labels. -/
@[reducible] instance Entry.storage (α : Type) [TorchLean.Storage α] :
    (classes : Option Nat) → TorchLean.Storage (Entry α classes)
  | none => inferInstanceAs (TorchLean.Storage α)
  | some classes => inferInstanceAs (TorchLean.Storage (Fin classes))

/-- Carry a target tensor into another scalar: `convert` for a target in the scalar, the class
indices unchanged for labels. -/
def Entry.mapTensor {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    (convert : {s : Shape} → Tensor α s → Tensor β s) :
    (classes : Option Nat) → {s : Shape} → Tensor (Entry α classes) s →
      Tensor (Entry β classes) s
  | none, _, tensor => convert tensor
  | some _, _, tensor => tensor

/-- Map the input tensor, optionally changing its shape. -/
def Supervised.mapInput {α γ : Type} [TorchLean.Storage α] [TorchLean.Storage γ]
    {σ σ' τ : Shape}
    (f : Tensor α σ → Tensor α σ')
    (sample : Supervised α σ τ γ) :
    Supervised α σ' τ γ :=
  { input := f sample.input, target := sample.target }

/-- Map the target tensor, optionally changing its shape and entry type. -/
def Supervised.mapTarget {α γ γ' : Type} [TorchLean.Storage α] [TorchLean.Storage γ]
    [TorchLean.Storage γ'] {σ τ τ' : Shape}
    (f : Tensor γ τ → Tensor γ' τ')
    (sample : Supervised α σ τ γ) :
    Supervised α σ τ' γ' :=
  { input := sample.input, target := f sample.target }

/-- Map both tensors, optionally changing their element types and shapes. -/
def Supervised.map {α β γ δ : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    [TorchLean.Storage γ] [TorchLean.Storage δ]
    {σ τ σ' τ' : Shape}
    (mapInput : Tensor α σ → Tensor β σ')
    (mapTarget : Tensor γ τ → Tensor δ τ')
    (sample : Supervised α σ τ γ) :
    Supervised β σ' τ' δ :=
  { input := mapInput sample.input, target := mapTarget sample.target }

end TorchLean.Sample
