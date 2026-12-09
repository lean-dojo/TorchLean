/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops

/-!
# Operation-Polymorphic Tensor Programs

`Program` is model code abstract over a tensor-operation interpreter. With the eager interpreter,
operations execute immediately and record a dynamic tape. With the typed-graph recorder, which the
`autograd` transforms supply, they record reusable shape-indexed SSA data.

A `Program` may also take non-differentiable data tensors after its differentiable ones, with their
own element type, such as token indices; it takes none by default.

The module imports only the `Ops` interface and its curried references. The operations a program
calls are in `TorchLean.NN.Functional`, and a client imports the interpreter that runs it:
`TorchLean.NN.Ops.Pure` evaluates at `Id`, `TorchLean.NN.ScalarTrainer.EagerOps` runs on an eager
session's tape, `TorchLean.NN.ScalarTrainer.GraphOps` builds a typed graph, and
`TorchLean.NN.IR.Record` records the verifier IR.
-/

@[expose] public section

namespace TorchLean

section
open TorchLean.Ops

/--
An execution-polymorphic tensor program with differentiable tensors of shapes `ss` followed by
non-differentiable data tensors of shapes `dataSs`, none by default. The data tensors have their
own element type `β`, so a token model can use `Fin vocab`, which makes an out-of-range token
unrepresentable.
-/
abbrev Program (α : Type) [Storage α] [Context α] (ss : List Shape) (τ : Shape)
    (dataSs : List Shape := []) (β : Type := Unit) [Storage β] : Type 1 :=
  ∀ {m : Type → Type}, [Monad m] → [Ops (m := m) (α := α)] →
    CurriedRef (fun s ↦ Ref (m := m) (α := α) s) ss
      (CurriedRef (fun s ↦ Ops.DataRef (m := m) (α := α) β s) dataSs
        (m (Ref (m := m) (α := α) τ)))

end

end TorchLean
