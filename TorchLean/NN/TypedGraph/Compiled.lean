/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.TypedGraph
public import TorchLean.NN.TypedGraph.Saved

/-!
Checked compilation of a typed graph validates and evaluates each node once, saving its local
reverse program and an indexed context of primal values. The all-seeds reverse pass over these
programs computes `GraphData.backpropAllCtx` for every seed pack. A single-output pass
(`compiled.saved.backpropFrom`) visits the dependencies of that output and no other node when the
storage provides decidable equality and the nodes certify a compact support. An opaque VJP makes its
whole prefix reachable, and a carrier without storage equality runs the dense pass.
`Execution.toTape` materializes the runtime tape, on which `Tape.backwardDenseFrom` computes the
same dense gradients. These equalities, and the agreement of a compiled execution's context with
`GraphData.eval`, are proved in `TorchLean.NN.Tape.Lowering.Compiled`. Here `compileChecked_eq`
identifies the materialized tape and context with `lowerToTapeChecked`, and the `@[csimp]` lemma
`lowerToTapeChecked_eq_lowerToTapeCheckedFast` derived from it makes compiled code that imports
this module run `lowerToTapeChecked` through `compileChecked`.
-/

@[expose] public section

namespace TorchLean.Tape.SavedGraph

variable {α : Type} [Storage α] {Γ : List Shape}

/-- The runtime tape of saved programs: the input leaves, then one tape node per saved program. -/
def toTape {ss : SnocList Shape} (saved : SavedGraph α Γ ss)
    (inputs : TensorPack α Γ) : Tape (SomeTensor α) :=
  match saved with
  | .nil => addLeaves Tape.empty inputs
  | .snoc previous prepared value =>
      ((previous.toTape inputs).addNode
        (Tape.PreparedNode.toNode prepared value)).1

/-- `ofGraphChecked` followed by `toTape` agrees with `lowerToTapeChecked` on errors and the tape,
and its context is the indexed form (`TensorContext.ofPack`) of the lowered context. -/
theorem ofGraphChecked_toTape {Δ : Type} {ss : SnocList Shape} (graph : GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    (ofGraphChecked graph inputs data).map (fun result => (result.1.toTape inputs, result.2)) =
      (TypedGraph.lowerToTapeChecked graph inputs data).map
        (fun result => (result.1, TensorContext.ofPack result.2)) := by
  induction graph with
  | nil =>
      simp only [ofGraphChecked, TypedGraph.lowerToTapeChecked, TensorContext.cast_ofPack]
      rfl
  | snoc previous node ih =>
      simp only [ofGraphChecked, TypedGraph.lowerToTapeChecked]
      cases hsaved : ofGraphChecked previous inputs data <;>
        cases hlowered : TypedGraph.lowerToTapeChecked previous inputs data <;>
        simp only [hsaved, hlowered, Except.map, reduceCtorEq, Except.error.injEq,
          Except.ok.injEq] at ih
      · subst ih
        rfl
      · rename_i result pair
        obtain ⟨saved, context⟩ := result
        obtain ⟨tape, pack⟩ := pair
        simp only [Prod.mk.injEq] at ih
        obtain ⟨rfl, rfl⟩ := ih
        simp only [Except.map, Bind.bind, Except.bind, NodeData.prepare_validate_ofPack,
          NodeData.prepare_value_ofPack]
        cases validation : node.validate pack data with
        | error message => rfl
        | ok done =>
            cases done
            simp only [Pure.pure, Except.pure, toTape, TensorContext.push_ofPack,
              TensorContext.cast_ofPack, Tape.PreparedNode.toNode_prepare_ofPack]

end TorchLean.Tape.SavedGraph

namespace TorchLean.TypedGraph

open Tape
open TorchLean (Idx)

/-- One checked execution, with its locally saved VJPs and indexed primal tensors. -/
structure Execution (α : Type) [Storage α] (Γ : List Shape) (ss : SnocList Shape) where
  /-- The input tensors, which only `Execution.toTape` reads. -/
  inputs : TensorPack α Γ
  /-- Programs for this execution in graph order. -/
  saved : SavedGraph α Γ ss
  /-- Input and intermediate values in graph order. -/
  context : TensorContext α (Γ ++ ss)

/-- Validate and evaluate each node once while recording its certified local reverse program. -/
def compileChecked {α Δ : Type} [Storage α] {Γ : List Shape} {ss : SnocList Shape}
    (graph : Tape.GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) : Result (Execution α Γ ss) :=
  (SavedGraph.ofGraphChecked graph inputs data).map
    (fun result => ⟨inputs, result.1, result.2⟩)

namespace Execution

variable {α : Type} [Storage α] {Γ : List Shape} {ss : SnocList Shape}

/-- Materialize the runtime tape for consumers of the raw tape engine. -/
def toTape (compiled : Execution α Γ ss) : Tape (SomeTensor α) :=
  compiled.saved.toTape compiled.inputs

/-- Compute every gradient from a typed seed pack, keeping the dense floating-point order. -/
def backwardDenseFrom [Add α] (compiled : Execution α Γ ss)
    (seed : TensorPack α (Γ ++ ss)) : Array (SomeTensor α) :=
  (compiled.saved.backprop seed).values

end Execution

/-- Saved execution and tape lowering agree on failures, the tape and every forward value. -/
theorem compileChecked_eq {α Δ : Type} [Storage α] {Γ : List Shape} {ss : SnocList Shape}
    (graph : Tape.GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    (compileChecked graph inputs data).map (fun compiled =>
      (compiled.toTape, compiled.context.toPack)) =
      lowerToTapeChecked graph inputs data := by
  have same := SavedGraph.ofGraphChecked_toTape graph inputs data
  cases saved : SavedGraph.ofGraphChecked graph inputs data <;>
    cases lowered : lowerToTapeChecked graph inputs data <;>
      simpa only [saved, lowered, compileChecked, Execution.toTape,
        Except.map, TensorContext.toPack_ofPack] using congrArg (fun result =>
          result.map (fun pair => (pair.1, pair.2.toPack))) same

/-- `lowerToTapeChecked` computed by `compileChecked`, its context converted to a pack once, at the
end. -/
def lowerToTapeCheckedFast {α Δ : Type} [Storage α] {Γ : List Shape} {ss : SnocList Shape}
    (graph : Tape.GraphData α Δ Γ ss) (inputs : TensorPack α Γ) (data : Δ) :
    Result (Tape (SomeTensor α) × TensorPack α (Γ ++ ss)) :=
  (compileChecked graph inputs data).map fun compiled => (compiled.toTape, compiled.context.toPack)

/-- `@[csimp]` lemma: compiled code runs `lowerToTapeChecked` through `compileChecked`. -/
@[csimp] theorem lowerToTapeChecked_eq_lowerToTapeCheckedFast :
    @lowerToTapeChecked = @lowerToTapeCheckedFast := by
  funext α Δ storage Γ ss graph inputs data
  exact (compileChecked_eq graph inputs data).symm

end TorchLean.TypedGraph
