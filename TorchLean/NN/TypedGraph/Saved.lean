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
abbrev SavedGraph (α : Type) [Storage α] (Γ : List Shape) : SnocList Shape → Type :=
  SnocGraph (fun Γ τ => PreparedNode α Γ τ × Tensor α τ) Γ

namespace SavedGraph

universe u

variable {α : Type} [Storage α] {Γ : List Shape}

/-- The saved graph of no node. -/
@[match_pattern] abbrev nil : SavedGraph α Γ .nil := SnocGraph.nil

/-- Append a prepared node and its value. -/
@[match_pattern] abbrev snoc {ss : SnocList Shape} {τ : Shape} (previous : SavedGraph α Γ ss)
    (prepared : PreparedNode α (Γ ++ ss) τ) (value : Tensor α τ) : SavedGraph α Γ (ss.snoc τ) :=
  SnocGraph.snoc previous (prepared, value)

/-- Induction on a `SavedGraph`, whose cases bind `SavedGraph`s rather than `SnocGraph`s. -/
@[elab_as_elim, induction_eliminator]
protected def induction {motive : (ss : SnocList Shape) → SavedGraph α Γ ss → Sort u}
    (nil : motive .nil .nil)
    (snoc : {ss : SnocList Shape} → {τ : Shape} → (previous : SavedGraph α Γ ss) →
      (prepared : PreparedNode α (Γ ++ ss) τ) → (value : Tensor α τ) → motive ss previous →
        motive (ss.snoc τ) (.snoc previous prepared value)) :
    {ss : SnocList Shape} → (saved : SavedGraph α Γ ss) → motive ss saved
  | _, .nil => nil
  | _, .snoc previous prepared value =>
      snoc previous prepared value (SavedGraph.induction nil snoc previous)

/-- Prepare a graph with one array context, saving only the inputs requested by each node. -/
def ofGraph {Δ : Type} {ss : SnocList Shape} (graph : GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    SavedGraph α Γ ss × TensorContext α (Γ ++ ss) :=
  match graph with
  | .nil => (.nil, (TensorContext.ofPack inputs).cast (List.append_nil Γ).symm)
  | .snoc (ss := previousShapes) (τ := shape) previous node =>
      let (saved, context) := ofGraph previous inputs data
      let prepared := node.prepare context data
      let value := prepared.value ()
      (.snoc saved prepared value,
        (context.push value).cast (SnocList.append_toList_snoc Γ previousShapes shape))

/-- Checked preparation validates a node before evaluating or recording its primal. -/
def ofGraphChecked {Δ : Type} {ss : SnocList Shape} (graph : GraphData α Δ Γ ss)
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
        (context.push value).cast (SnocList.append_toList_snoc Γ previousShapes shape))

/-- Prepared graph primals are the original graph evaluator's complete context. -/
theorem ofGraph_context_eq {Δ : Type} {ss : SnocList Shape} (graph : GraphData α Δ Γ ss)
    (inputs : TensorPack α Γ) (data : Δ) :
    (ofGraph graph inputs data).2 = TensorContext.ofPack (graph.eval inputs data) := by
  induction graph with
  | nil => simp only [ofGraph, GraphData.eval, TensorContext.cast_ofPack]
  | snoc previous node ih =>
      simp only [ofGraph, GraphData.eval, ih, NodeData.prepare_value_ofPack,
        TensorContext.push_ofPack, TensorContext.cast_ofPack]

/-- The dense reference reverse pass preserves the original node and local addition order. -/
def backpropDense [Add α] {ss : SnocList Shape} (saved : SavedGraph α Γ ss)
    (seed : TensorPack α (Γ ++ ss)) : TensorPack α (Γ ++ ss) :=
  match saved with
  | .nil => seed
  | .snoc (ss := previousShapes) (τ := shape) previous prepared _ =>
      let parts := (Pack.cast
        (SnocList.append_toList_snoc Γ previousShapes shape).symm seed).unsnoc
      let contribution := prepared.vjp parts.2
      let gradients := previous.backpropDense (TensorPack.add parts.1 contribution)
      Pack.cast (SnocList.append_toList_snoc Γ previousShapes shape)
        (gradients.snoc parts.2)

end SavedGraph

namespace PreparedNode

variable {α : Type} [Storage α] [Add α] [DecidableEq α]
variable {shapes : List Shape} {shape : Shape}

/-- Evaluate every VJP, selecting its certified compact program when available. Inlined, so
compiled code builds the dense contribution, and the context's shapes it needs, only for a node
without a compact program. -/
@[inline] def accumulate (node : PreparedNode α shapes shape) (seed : Tensor α shape)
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
def backpropArray [DecidableEq α] {ss : SnocList Shape} (saved : SavedGraph α Γ ss)
    (seed : GradientContext α (Γ ++ ss)) : TensorContext α (Γ ++ ss) :=
  match saved with
  | .nil => TensorContext.ofPack seed.toPack
  | .snoc (ss := previousShapes) (τ := shape) previous prepared _ =>
      let parts := (seed.cast (SnocList.append_toList_snoc Γ previousShapes shape).symm).pop
      let accumulated := prepared.accumulate parts.2 parts.1
      let gradients := previous.backpropArray accumulated
      (gradients.push parts.2).cast (SnocList.append_toList_snoc Γ previousShapes shape)

/--
Use certified equality when the scalar storage provides it. Other carriers keep the full dense
program unchanged, so the generic interface needs no additional scalar hypotheses.
-/
def backprop {ss : SnocList Shape} (saved : SavedGraph α Γ ss)
    (seed : TensorPack α (Γ ++ ss)) : TensorContext α (Γ ++ ss) :=
  match Storage.decEq? (α := α) with
  | some equality =>
      letI := equality
      saved.backpropArray (GradientContext.ofPack seed)
  | none => TensorContext.ofPack (saved.backpropDense seed)

/-- The dense step of `backpropReachableIn`: the contribution `vjp seed` of a node without a
compact program, over the context `Γ ++ ss`, added into the gradients of `full`. It is a function of
`Γ` and `ss`, not inlined, so compiled code builds the shapes of `Γ ++ ss` only for a node that
takes this step. -/
@[noinline] def addDenseStep [DecidableEq α] {full : List Shape} {ss : SnocList Shape} {τ : Shape}
    (h : Γ ++ ss.toList <+: full) (vjp : Tensor α τ → TensorPack α (Γ ++ ss)) (seed : Tensor α τ)
    (grads : GradientContext α full) : GradientContext α full :=
  grads.addDenseAt h (vjp seed)

/-- `backpropReachableArray` on the graph `saved` over the context `Γ ++ ss`, a prefix of `full`
whose gradients are `grads`, with `size` the length of `Γ ++ ss`: the gradients of the entries of
`Γ ++ ss`. The gradients stay indexed by `full`, whose shapes compiled code computes once; a node
reads its cotangent at its position, and an entry past `Γ ++ ss` is final and is not read again. -/
def backpropReachableIn [DecidableEq α] [Zero α] {full : List Shape} :
    {ss : SnocList Shape} → (saved : SavedGraph α Γ ss) → Γ ++ ss.toList <+: full →
      (size : Nat) → size = (Γ ++ ss.toList).length → GradientContext α full → Array Bool →
        TensorContext α (Γ ++ ss)
  | _, .nil, hfull, _, _, grads, _ =>
      TensorContext.ofPack (TensorLookup.toPack ⟨fun idx => grads.lookup.read (idx.ofPrefix hfull)⟩)
  | _, .snoc (ss := previousShapes) (τ := shape) previous prepared _, hfull, size, hsize, grads,
      reached =>
      have hlast : size - 1 = (Γ ++ previousShapes.toList).length := by
        rw [hsize, ← SnocList.append_toList_snoc, List.length_append, List.length_singleton]
        rfl
      have hfull' : Γ ++ previousShapes.toList ++ [shape] <+: full := by
        rw [SnocList.append_toList_snoc]; exact hfull
      let last : Idx (Γ ++ previousShapes.toList ++ [shape]) shape :=
        ⟨⟨size - 1, by rw [hlast]; simp⟩, by
          simp only [List.get_eq_getElem, hlast]
          exact List.getElem_concat_length rfl _⟩
      let cotangent := grads.lookup.read (last.ofPrefix hfull')
      let prefixLength := size - 1
      let hprefix := (List.prefix_append (Γ ++ previousShapes.toList) [shape]).trans hfull'
      let (accumulated, reached) := if reached[prefixLength]? == some true then
          match prepared.backward with
          | .compact run =>
              let contribution := run cotangent
              let reached := if contribution.uniform = 0 then
                  contribution.support.foldl
                    (fun reached entry => reached.set! entry.2.pos.val true) reached
                else Array.replicate prefixLength true
              (grads.addContributionsAt hprefix contribution, reached)
          | .dense vjp =>
              (addDenseStep hprefix vjp cotangent grads, Array.replicate prefixLength true)
        else (grads, reached)
      let gradients := backpropReachableIn previous hprefix prefixLength hlast accumulated reached
      (gradients.push cotangent).cast (SnocList.append_toList_snoc Γ previousShapes shape)

/-- Visit only dependencies of the seeded output when a node has a certified compact support.
An opaque dense VJP conservatively makes every preceding position reachable. Reachability follows
the prepared VJP's support: a reached node still runs when its cotangent happens to be zero. It
runs `backpropReachableIn`, which keeps the gradients over the whole context.
-/
def backpropReachableArray [DecidableEq α] [Zero α] {ss : SnocList Shape}
    (saved : SavedGraph α Γ ss) (seed : GradientContext α (Γ ++ ss))
    (reached : Array Bool) : TensorContext α (Γ ++ ss) :=
  backpropReachableIn saved (List.prefix_refl _) seed.stored.values.size
    (TensorContext.size_values seed.stored) seed reached

/-- Backpropagate from one output using certified support when storage equality is available.

Storage equality compares carrier encodings, not the scalar's numerical `BEq`. IEEE signed zeros
and NaNs therefore do not invalidate the support check. Carriers without decidable storage
equality retain the full dense program. `backprop` remains the explicit all-seeds reference.
Opaque VJPs conservatively visit the full prefix. Custom compact VJPs supply their own support.
This traversal makes no separate claim that it captures the syntactic dependencies of an arbitrary
user-defined forward function.
-/
def backpropFrom [Zero α] {ss : SnocList Shape} {shape : Shape}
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
