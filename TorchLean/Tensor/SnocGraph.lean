/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.SnocList

/-!
# Snoc graphs

`TorchLean.SnocGraph Node Γ ss` is an SSA graph over the inputs `Γ`: nodes appended in topological
order, the node appended after the values `ss` reading the context `Γ ++ ss`. The node family
`Node` is a parameter, so one graph type serves every kind of node: the executable nodes of
`TorchLean.Tape.GraphData`, the prepared nodes and values of `TorchLean.Tape.SavedGraph` and the
runtime-approximation nodes of `TorchLean.RuntimeApprox`.

The index `ss` is a `TorchLean.SnocList`, so appending a node is one `snoc` that shares the index
before it, and a graph of `k` nodes holds `k` cells of index. Contexts stay lists: a node after `ss`
reads `Γ ++ ss`, with `ss` read through `SnocList.toList`, and the traversals cast a state along
`SnocList.append_toList_snoc` when a node extends the context.

`SnocGraph.eval` and `SnocGraph.backprop` are the two traversals, and `SnocGraph.All` says that
every node satisfies a property of the node and the graph before it. `eval` runs from the first node
to the last and extends a state indexed by the context; `backprop` runs from the last node to the
first and shrinks it. Each step receives the graph before its node, so a step can evaluate that
prefix (a reverse step reads its node's forward context this way). The state family and its cast
along equalities of contexts are arguments, so a fold over packs, over pairs of packs or over
anything else indexed by contexts is an instance. The module imports only `TorchLean.SnocList`, as
no node or state is read here.
-/

@[expose] public section

namespace TorchLean

universe u v

/-- An SSA graph over the inputs `Γ`, with nodes of the family `Node` appended in topological
order. The index lists the shapes of the values the nodes produce. -/
inductive SnocGraph {ι : Type} (Node : List ι → ι → Type u) (Γ : List ι) : SnocList ι → Type u where
  /-- The graph with no node. -/
  | nil : SnocGraph Node Γ .nil
  /-- A graph followed by one more node over its inputs and values. -/
  | snoc {ss : SnocList ι} {τ : ι} :
      SnocGraph Node Γ ss → Node (Γ ++ ss) τ → SnocGraph Node Γ (ss.snoc τ)

namespace SnocGraph

variable {ι : Type} {Node : List ι → ι → Type u} {Γ : List ι}

/-- Apply `f` to every node, keeping the graph's structure. -/
def map {Node' : List ι → ι → Type v} (f : {Δ : List ι} → {τ : ι} → Node Δ τ → Node' Δ τ) :
    {ss : SnocList ι} → SnocGraph Node Γ ss → SnocGraph Node' Γ ss
  | _, .nil => .nil
  | _, .snoc g node => .snoc (map f g) (f node)

/-- The forward traversal: starting from a state at the inputs, `step` extends the state at the
context of each node by that node's value. -/
def eval {S : List ι → Type v} (cast : {a b : List ι} → a = b → S a → S b)
    (step : {ss : SnocList ι} → {τ : ι} → SnocGraph Node Γ ss → Node (Γ ++ ss) τ →
      S (Γ ++ ss) → S ((Γ ++ ss) ++ [τ])) :
    {ss : SnocList ι} → SnocGraph Node Γ ss → S Γ → S (Γ ++ ss)
  | _, .nil, x => cast (List.append_nil Γ).symm x
  | _, .snoc (ss := ss) (τ := τ) g node, x =>
      cast (SnocList.append_toList_snoc Γ ss τ) (step g node (eval cast step g x))

/-- The reverse traversal: starting from a state at the full context, `step` folds the entry of
each node, from the last to the first, into the state at that node's context. -/
def backprop {S : List ι → Type v} (cast : {a b : List ι} → a = b → S a → S b)
    (step : {ss : SnocList ι} → {τ : ι} → SnocGraph Node Γ ss → Node (Γ ++ ss) τ →
      S ((Γ ++ ss) ++ [τ]) → S (Γ ++ ss)) :
    {ss : SnocList ι} → SnocGraph Node Γ ss → S (Γ ++ ss) → S Γ
  | _, .nil, seed => cast (List.append_nil Γ) seed
  | _, .snoc (ss := ss) (τ := τ) g node, seed =>
      backprop cast step g (step g node (cast (SnocList.append_toList_snoc Γ ss τ).symm seed))

/-- Every node satisfies `P`, which also reads the graph before the node: a property of each node
at the context that evaluating that prefix gives it is an instance. -/
def All (P : {ss : SnocList ι} → {τ : ι} → SnocGraph Node Γ ss → Node (Γ ++ ss) τ → Prop) :
    {ss : SnocList ι} → SnocGraph Node Γ ss → Prop
  | _, .nil => True
  | _, .snoc g node => All P g ∧ P g node

/-- A property of every node gives every property that it implies node by node. -/
theorem All.imp
    {P Q : {ss : SnocList ι} → {τ : ι} → SnocGraph Node Γ ss → Node (Γ ++ ss) τ → Prop}
    (hPQ : ∀ {ss : SnocList ι} {τ : ι} (g : SnocGraph Node Γ ss) (node : Node (Γ ++ ss) τ),
      P g node → Q g node) :
    {ss : SnocList ι} → {g : SnocGraph Node Γ ss} → All P g → All Q g
  | _, .nil, _ => trivial
  | _, .snoc g node, h => ⟨All.imp hPQ h.1, hPQ g node h.2⟩

end SnocGraph

end TorchLean
