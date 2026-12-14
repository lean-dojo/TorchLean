/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.Lowering

/-!
# Tape invariants of lowered graphs

Lowering a graph marks every runtime node as a gradient accumulation slot. The dense reverse sweep
proofs in `BackwardGraph` consume this invariant.
-/

@[expose] public section

namespace TorchLean
namespace Tape

open TorchLean.Tensor

/-- `addLeaves` keeps every tape node eligible for gradient accumulation. -/
theorem all_requiresGrad_addLeaves {α : Type} [Storage α] (t : Tape (SomeTensor α))
    (ht : t.nodes.all (fun n => n.requiresGrad) = true)
    {Γ : List Shape} (xs : TensorPack α Γ) :
    (addLeaves (α := α) (t := t) (Γ := Γ) xs).nodes.all (fun n => n.requiresGrad) = true := by
  rw [nodes_addLeaves, Array.all_append, ht, Bool.true_and, Array.all_map]
  exact Array.all_eq_true.mpr (fun _ _ => rfl)

/--
All nodes produced by `toTape` have `requiresGrad = true`.

Lowering marks every node, input leaves included, as eligible for gradient accumulation, so on a
lowered tape the dense reverse loop runs every node's VJP and drops no contribution.
-/
theorem GraphData.all_requiresGrad_toTape {α : Type} {Δ : Type}
    [Storage α]
    {Γ : List Shape} {ss : SnocList Shape} (g : GraphData α Δ Γ ss)
    (x : TensorPack α Γ)
    (d : Δ) :
    ((toTape (α := α) (Δ := Δ) (Γ := Γ) (ss := ss) g x d).1.nodes.all (fun n =>
      n.requiresGrad)) = true := by
  induction g with
  | nil =>
      have h0 :
          (Tape.empty (V := SomeTensor α)).nodes.all
              (fun n => n.requiresGrad) = true := by
        simp [Tape.empty]
      simpa [toTape] using
        all_requiresGrad_addLeaves (Tape.empty (V := SomeTensor α)) h0 x
  | snoc g node ih =>
      rename_i ssPrev τ
      simp [toTape, Tape.addNode, ih]

/-- Pointwise form of `all_requiresGrad_toTape`, convenient for array
indexing: every node of the lowered tape has `requiresGrad = true`. -/
theorem GraphData.requiresGrad_toTape {α : Type} {Δ : Type}
    [Storage α]
    {Γ : List Shape} {ss : SnocList Shape} (g : GraphData α Δ Γ ss)
    (x : TensorPack α Γ)
    (d : Δ) :
    let t := (toTape (α := α) (Δ := Δ) (Γ := Γ) (ss := ss) g x d).1
    ∀ i (hi : i < t.nodes.size), (t.nodes[i]'hi).requiresGrad = true := by
  intro t i hi
  have hall :
      t.nodes.all (fun n => n.requiresGrad) = true := by
    simpa [t] using
      all_requiresGrad_toTape (α := α) (Δ := Δ) (Γ := Γ) (ss := ss) g x d
  have := (Array.all_eq_true).1 hall i hi
  simpa using this

end Tape
end TorchLean
