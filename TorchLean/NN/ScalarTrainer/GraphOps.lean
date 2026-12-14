/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops
public import TorchLean.NN.TypedGraph.GraphM.Apply

/-!
# Graph Operations

Interpret `Ops` programs as typed graph nodes. The recorded graphs serve evaluation, the autograd
transforms and their proofs. Training does not use this instance, because each trainer step records
an eager tape. Its `applyAll` is `GraphM.applyAll`, so `Ops.apply` records `GraphM.apply` on an
operator whose only output is a value and an operator with an index, Boolean or integer output is
rejected. Its `applyRandom` is `GraphM.applyRandom`.
`atomic` is the identity, since a failed recording discards its builder state. It has no
`updateBuffers?`: a graph holds the value of a forward only, so a layer's buffer update
(`nn.BufferEffect`) is not recorded and never runs from the graph.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/--
`Ops` instance for the typed graph builder monad `GraphM`.

Each primitive records a typed SSA node, which runs only when the graph is evaluated.
`TypedGraph.GraphM` builds the graph data, and
`TorchLean.TypedGraph` packages it for repeated execution.
-/
instance {α Δ : Type} [Storage α] [Context α] {Γ : List Shape} :
    Ops (TypedGraph.GraphM.WithData α Δ Γ) α where
  Ref := fun s => TypedGraph.GraphM.Var s
  DataRef := fun β _ s => Δ → Tensor β s
  dataConst := fun x _ => x
  mapData := fun f x d => f (x d)
  observe := fun _ => throw "autograd: input-dependent scalar control requires an eager tape"
  applyAll := fun {_ _} op [supported : Op.Supported α op] args =>
    TypedGraph.GraphM.applyAll (α := α) (Δ := Δ) (Γ := Γ) (supported := supported) op args
  applyRandom := fun {_ _} op seed args =>
    TypedGraph.GraphM.applyRandom (α := α) (Δ := Δ) (Γ := Γ) op seed args
  atomic := id
  fail := fun message => throw message
  const := fun {s} t => TypedGraph.GraphM.const (α := α) (Γ := Γ) (s := s) t

/-- `Ops.apply` in the typed graph builder at an operator whose only output is a value records
`GraphM.apply`'s node. -/
theorem Ops.apply_withData {α Δ : Type} [Storage α] [Context α] {Γ : List Shape}
    {ins : List Port} {s : Shape} (op : Op ins [.value s]) [supported : Op.Supported α op]
    (args : TypedGraph.GraphM.Args α Δ ins) :
    Ops.apply (m := TypedGraph.GraphM.WithData α Δ Γ) (α := α) op args =
      TypedGraph.GraphM.apply (Γ := Γ) (supported := supported) op args := by
  change (fun outs => outs.1) <$> ((fun v => (v, ())) <$>
    TypedGraph.GraphM.apply (Γ := Γ) (supported := supported) op args) = _
  rw [Functor.map_map]
  exact id_map _

end TorchLean
