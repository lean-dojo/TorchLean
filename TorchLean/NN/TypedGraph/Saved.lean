/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.TypedGraph.Data
public import TorchLean.NN.TypedGraph.Gradients

/-!
# Saved graphs and their reverse passes

A `SavedGraph`, the `SnocGraph` of prepared nodes and their values, holds the tensors and locally
prepared VJPs of one forward execution, built by
`SavedGraph.ofGraph` or, validating each node first, by `SavedGraph.ofGraphChecked`. Its reverse
passes accumulate into a `GradientContext`. `SavedGraph.backprop` takes a seed for every
context entry, and `SavedGraph.backpropFrom` seeds one entry and visits its certified dependencies
when storage equality is available. For arbitrary VJPs the two passes need not agree. Their theorems
are in `TorchLean.NN.Tape.SavedGraph` and
`TorchLean.NN.Tape.SavedBackward`.

## Main declarations

- `TorchLean.Tape.SavedGraph`, with the dense reference pass `SavedGraph.backpropDense` and
  the indexed passes `SavedGraph.backprop` and `SavedGraph.backpropFrom`.
-/

@[expose] public section

namespace TorchLean.Tape

/-- Locally saved node programs and their computed primal tensors in evaluation order: the
`SnocGraph` whose nodes are a prepared node and its value. -/
abbrev SavedGraph (α : Type) [Storage α] (Γ : List Shape) : List Shape → Type :=
  SnocGraph (fun Γ τ => PreparedNode α Γ τ × Tensor α τ) Γ

namespace SavedGraph

universe u

variable {α : Type} [Storage α] {Γ : List Shape}

/-- The saved graph of no node. -/
@[match_pattern] abbrev nil : SavedGraph α Γ [] := SnocGraph.nil

/-- Append a prepared node and its value. -/
@[match_pattern] abbrev snoc {ss : List Shape} {τ : Shape} (previous : SavedGraph α Γ ss)
    (prepared : PreparedNode α (Γ ++ ss) τ) (value : Tensor α τ) : SavedGraph α Γ (ss ++ [τ]) :=
  SnocGraph.snoc previous (prepared, value)

/-- Induction on a `SavedGraph`, whose cases bind `SavedGraph`s rather than `SnocGraph`s. -/
@[elab_as_elim, induction_eliminator]
protected def induction {motive : (ss : List Shape) → SavedGraph α Γ ss → Sort u}
    (nil : motive [] .nil)
    (snoc : {ss : List Shape} → {τ : Shape} → (previous : SavedGraph α Γ ss) →
      (prepared : PreparedNode α (Γ ++ ss) τ) → (value : Tensor α τ) → motive ss previous →
        motive (ss ++ [τ]) (.snoc previous prepared value)) :
    {ss : List Shape} → (saved : SavedGraph α Γ ss) → motive ss saved
  | _, .nil => nil
  | _, .snoc previous prepared value =>
      snoc previous prepared value (SavedGraph.induction nil snoc previous)

/-- Prepare a graph with one array context, saving only the inputs requested by each node. -/
def ofGraph {Δ : Type} {ss : List Shape} (graph : GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    SavedGraph α Γ ss × TensorContext α (Γ ++ ss) :=
  match graph with
  | .nil => (.nil, (TensorContext.ofPack inputs).cast (List.append_nil Γ).symm)
  | .snoc (ss := previousShapes) (τ := shape) previous node =>
      let (saved, context) := ofGraph previous inputs data
      let prepared := node.prepare context data
      let value := prepared.value ()
      (.snoc saved prepared value,
        (context.push value).cast (List.append_assoc Γ previousShapes [shape]))

/-- Checked preparation validates a node before evaluating or recording its primal. -/
def ofGraphChecked {Δ : Type} {ss : List Shape} (graph : GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    Except String (SavedGraph α Γ ss × TensorContext α (Γ ++ ss)) :=
  match graph with
  | .nil => pure (.nil, (TensorContext.ofPack inputs).cast (List.append_nil Γ).symm)
  | .snoc (ss := previousShapes) (τ := shape) previous node => do
      let (saved, context) ← ofGraphChecked previous inputs data
      let prepared := node.prepare context data
      prepared.validate ()
      let value := prepared.value ()
      pure (.snoc saved prepared value,
        (context.push value).cast (List.append_assoc Γ previousShapes [shape]))

/-- Prepared graph primals are the original graph evaluator's complete context. -/
theorem ofGraph_context_eq {Δ : Type} {ss : List Shape} (graph : GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    (ofGraph graph inputs data).2 = TensorContext.ofPack (graph.eval inputs data) := by
  induction graph with
  | nil => simp only [ofGraph, GraphData.eval, TensorContext.cast_ofPack]
  | snoc previous node ih =>
      simp only [ofGraph, GraphData.eval, ih, NodeData.prepare_value_ofPack,
        TensorContext.push_ofPack, TensorContext.cast_ofPack]

/-- The dense reference reverse pass preserves the original node and local addition order. -/
def backpropDense [Add α] {ss : List Shape} (saved : SavedGraph α Γ ss)
    (seed : TensorPack α (Γ ++ ss)) : TensorPack α (Γ ++ ss) :=
  match saved with
  | .nil => seed
  | .snoc (ss := previousShapes) (τ := shape) previous prepared _ =>
      let parts := (Pack.cast
        (List.append_assoc Γ previousShapes [shape]).symm seed).unsnoc
      let contribution := prepared.vjp parts.2
      let gradients := previous.backpropDense (TensorPack.add parts.1 contribution)
      Pack.cast (List.append_assoc Γ previousShapes [shape])
        (gradients.snoc parts.2)

end SavedGraph

namespace PreparedNode

variable {α : Type} [Storage α] [Add α] [DecidableEq α]
variable {shapes : List Shape} {shape : Shape}

/-- Evaluate every VJP, selecting its certified compact program when available. -/
def accumulate (node : PreparedNode α shapes shape) (seed : Tensor α shape)
    (ctx : GradientContext α shapes) : GradientContext α shapes :=
  match node.compact? with
  | some implementation => ctx.addContributions (implementation.val seed)
  | none => ctx.addDense (node.vjp seed)

/-- Either execution path adds exactly the complete dense contribution. -/
theorem toPack_accumulate (node : PreparedNode α shapes shape) (seed : Tensor α shape)
    (ctx : GradientContext α shapes) :
    (node.accumulate seed ctx).toPack = TensorPack.add ctx.toPack (node.vjp seed) := by
  unfold accumulate
  split
  next implementation _ =>
    rw [GradientContext.toPack_addContributions, implementation.property]
  next _ => exact GradientContext.toPack_addDense _ _

end PreparedNode

namespace SavedGraph

variable {α : Type} [Storage α] [Add α] {Γ : List Shape}

/-- Reverse traversal finalizes one output gradient before continuing with the active prefix. -/
def backpropArray [DecidableEq α] {ss : List Shape} (saved : SavedGraph α Γ ss)
    (seed : GradientContext α (Γ ++ ss)) : TensorContext α (Γ ++ ss) :=
  match saved with
  | .nil => TensorContext.ofPack seed.toPack
  | .snoc (ss := previousShapes) (τ := shape) previous prepared _ =>
      let parts := (seed.cast (List.append_assoc Γ previousShapes [shape]).symm).pop
      let accumulated := prepared.accumulate parts.2 parts.1
      let gradients := previous.backpropArray accumulated
      (gradients.push parts.2).cast (List.append_assoc Γ previousShapes [shape])

/--
Use certified equality when the scalar storage provides it. Other carriers keep the full dense
program unchanged, so the generic interface needs no additional scalar hypotheses.
-/
def backprop {ss : List Shape} (saved : SavedGraph α Γ ss)
    (seed : TensorPack α (Γ ++ ss)) : TensorContext α (Γ ++ ss) :=
  match Storage.decEq? (α := α) with
  | some equality =>
      letI := equality
      saved.backpropArray (GradientContext.ofPack seed)
  | none => TensorContext.ofPack (saved.backpropDense seed)

/-- Visit only dependencies of the seeded output when a node has a certified compact support.
An opaque dense VJP conservatively makes every preceding position reachable. Reachability follows
the prepared VJP's support: a reached node still runs when its cotangent happens to be zero.
-/
def backpropReachableArray [DecidableEq α] [Zero α] {ss : List Shape}
    (saved : SavedGraph α Γ ss) (seed : GradientContext α (Γ ++ ss))
    (reached : Array Bool) : TensorContext α (Γ ++ ss) :=
  match saved with
  | .nil => TensorContext.ofPack seed.toPack
  | .snoc (ss := previousShapes) (τ := shape) previous prepared _ =>
      let parts := (seed.cast (List.append_assoc Γ previousShapes [shape]).symm).pop
      let prefixLength := (Γ ++ previousShapes).length
      let (accumulated, reached) := if reached[prefixLength]? == some true then
          match prepared.compact? with
          | some implementation =>
              let contribution := implementation.val parts.2
              let reached := if contribution.uniform = 0 then
                  contribution.support.foldl
                    (fun reached entry => reached.set! entry.2.pos.val true) reached
                else Array.replicate prefixLength true
              (parts.1.addContributions contribution, reached)
          | none =>
              (parts.1.addDense (prepared.vjp parts.2), Array.replicate prefixLength true)
        else (parts.1, reached)
      let gradients := backpropReachableArray previous accumulated reached
      (gradients.push parts.2).cast (List.append_assoc Γ previousShapes [shape])

/-- Backpropagate from one output using certified support when storage equality is available.

Storage equality compares carrier encodings, not the scalar's numerical `BEq`. IEEE signed zeros
and NaNs therefore do not invalidate the support check. Carriers without decidable storage
equality retain the full dense program. `backprop` remains the explicit all-seeds reference.
Opaque VJPs conservatively visit the full prefix. Custom compact VJPs supply their own support.
This traversal makes no separate claim that it captures the syntactic dependencies of an arbitrary
user-defined forward function.
-/
def backpropFrom [Zero α] {ss : List Shape} {shape : Shape}
    (saved : SavedGraph α Γ ss) (output : Idx (Γ ++ ss) shape) (seed : Tensor α shape) :
    TensorContext α (Γ ++ ss) :=
  let gradients := TensorPack.single output seed
  match Storage.decEq? (α := α) with
  | some equality =>
      letI := equality
      let reached := (Array.replicate (Γ ++ ss).length false).set! output.pos.val true
      backpropReachableArray saved (GradientContext.ofPack gradients) reached
  | none => saved.backprop gradients

end SavedGraph

end TorchLean.Tape
