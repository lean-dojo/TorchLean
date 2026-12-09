/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.TypedGraph.Data
public import TorchLean.NN.Tape.CPU
public import TorchLean.Tensor.Random

/-!
# GraphM Core

Typed variables, builder state, input binding, constants and the random key stream of the
executable typed graph authoring API.
-/

@[expose] public section

namespace TorchLean
namespace TypedGraph
namespace GraphM

open TorchLean.Tensor
open Tape
-- Typed context indices come from `TorchLean.NN.TypedGraph.Idx`, the one place
-- `Idx` and `getIdx` are defined.
open TorchLean (Idx)
open TensorPack (getIdx)

/--
A typed handle to a value in the growing graph context.

`Var s` carries its expected `Shape` at the type level, while `id` is the runtime index into the
concatenated context `Γ ++ ss`.
-/
structure Var (s : Shape) where
  /--
  Position of the value in the concatenated context `Γ ++ ss`. `mkIdx` checks its bounds and shape
  when it turns the variable into an `Idx` for a `GraphData` node.
  -/
  id : Nat
deriving Repr

/-!
`inputVars` returns a `Pack Var Γ` with one `Var` per entry of `Γ`, in order, so code that reads
every input need not repeat the index and shape of each `GraphM.arg`.
-/

/-- Graph builder state: the graph recorded so far and the position in the random key stream. -/
structure StateWith (α : Type) [Storage α] (Δ : Type) (Γ : List Shape) where
  /-- Shapes of the intermediate values. -/
  nodeShapes : List Shape
  /-- The graph recorded so far, with its forward and derivative programs. -/
  data : GraphData α Δ Γ nodeShapes
  /-- Position in the random key stream, which only random operators advance (one step each). -/
  randomCounter : Nat := 0

/-- `StateT` builder monad for authoring a `GraphData` program over the environment `Δ`. -/
abbrev WithData (α : Type) [Storage α] (Δ : Type) (Γ : List Shape) : Type → Type :=
  StateT (StateWith α Δ Γ) (Result)

end GraphM

section
open TorchLean.TypedGraph.GraphM
open TorchLean (Idx)
open TorchLean.TensorPack (getIdx)

/-- Default `GraphM` builder monad with `Δ := Unit`. -/
abbrev GraphM (α : Type) [Storage α] (Γ : List Shape) : Type → Type :=
  WithData α Unit Γ

end

namespace GraphM
open TorchLean.Tensor
open Tape
open TorchLean (Idx)
open TensorPack (getIdx)

/-- Empty builder state, with the environment `Δ` inferred from the expected type. -/
def empty {α : Type} [Storage α]
    {Δ : Type} {Γ : List Shape} : StateWith α Δ Γ :=
  ⟨[], .nil, 0⟩

/-- Run a `GraphM` program from an empty state. -/
def run {α : Type} [Storage α] {Δ : Type} {Γ : List Shape} {β : Type}
    (m : WithData α Δ Γ β) : Result (β × StateWith α Δ Γ) :=
  StateT.run m empty

/-- Length of the context `Γ ++ ss` (inputs and intermediates). -/
def ctxLen {Γ : List Shape} (ss : List Shape) : Nat :=
  (Γ ++ ss).length

/-- Count inputs and intermediates without allocating their concatenation. -/
def ctxLenFast {Γ : List Shape} (ss : List Shape) : Nat :=
  Γ.length + ss.length

/-- `@[csimp]` lemma: compiled code computes `ctxLen` as `Γ.length + ss.length` and builds no
concatenated list. -/
@[csimp] theorem ctxLen_eq_ctxLenFast : @ctxLen = @ctxLenFast := by
  funext Γ ss
  simp only [ctxLen, ctxLenFast, List.length_append]

/--
Convert a `Var s` into a dependent `Idx (Γ ++ ss) s`, failing with an error message when the id
lies outside the context `Γ ++ ss` or the shape at that position is not `s`.
-/
def Var.toIdx {Γ : List Shape} (ss : List Shape) {s : Shape}
    (v : Var s) : Result (Idx (Γ ++ ss) s) := by
  let n := v.id
  if h : n < ctxLen (Γ := Γ) ss then
    let i : Fin (ctxLen (Γ := Γ) ss) := ⟨n, h⟩
    let got : Shape := (Γ ++ ss).get i
    if hg : got = s then
      exact .ok ⟨i, hg⟩
    else
      exact .error <|
        s!"typed GraphM: shape mismatch at id={n}: expected {s}, " ++
          s!"got {got}"
  else
      exact .error s!"typed GraphM: invalid id={n} for ctxLen={ctxLen (Γ := Γ) ss}"

/--
Append the node `node ss`, built for the context `Γ ++ ss` of the graph in the state, to that graph
and return the `Var` of its output, whose id `Γ.length + ss.length` is the position of the appended
entry. The graph comes from the state, so every recorded node stays and each push returns a new id.
-/
def push {α : Type} [Storage α]
    {Δ : Type} {Γ : List Shape} {s : Shape}
    (node : (ss : List Shape) → Result (NodeData α Δ (Γ ++ ss) s)) : WithData α Δ Γ (Var s) := do
  let ⟨ss, g, _⟩ ← get
  let node ← liftM (node ss)
  modify fun state =>
    { nodeShapes := ss ++ [s]
      data := .snoc g node
      randomCounter := state.randomCounter }
  pure { id := Γ.length + ss.length }

/-- On the state `st`, `push node` appends `node st.nodeShapes` to `st.data` and returns the `Var`
at its position `Γ.length + st.nodeShapes.length`, or fails as `node st.nodeShapes` does. -/
theorem push_run {α : Type} [Storage α] {Δ : Type} {Γ : List Shape} {s : Shape}
    (node : (ss : List Shape) → Result (NodeData α Δ (Γ ++ ss) s)) (st : StateWith α Δ Γ) :
    (push node).run st = (node st.nodeShapes).map fun n =>
      (({ id := Γ.length + st.nodeShapes.length } : Var s),
        ({ nodeShapes := st.nodeShapes ++ [s]
           data := .snoc st.data n
           randomCounter := st.randomCounter } : StateWith α Δ Γ)) := by
  obtain ⟨ss, g, counter⟩ := st
  cases h : node ss <;>
    simp only [push, h, liftM, monadLift, MonadLift.monadLift, StateT.run, bind, StateT.bind,
      MonadState.get, getThe, MonadStateOf.get, StateT.get, pure, StateT.pure, StateT.lift,
      Except.bind, Except.pure, Except.map]
  rfl

/--
The `Var` of input `i` of the context `Γ`, after checking that `i < Γ.length` and that the shape at
position `i` is `s`.

PyTorch analogue: naming an input tensor of a traced graph.
-/
def arg {α : Type} [Storage α] {Δ : Type}
    {Γ : List Shape} (i : Nat) (s : Shape) :
    WithData α Δ Γ (Var s) := do
  if h : i < Γ.length then
    let fin : Fin Γ.length := ⟨i, h⟩
    let got : Shape := Γ.get fin
    if _hg : got = s then
      pure { id := i }
    else
      throw <|
        s!"typed GraphM: input shape mismatch at i={i}: expected " ++
          s!"{s}, got {got}"
  else
    throw s!"typed GraphM: input index out of bounds i={i} (Γ.length={Γ.length})"

/-- Worker for `inputVars`: consecutive ids starting at `i`.

The ids match the positions the graph builder assigns to inputs, so this can produce a
`Pack Var Γ` without consulting the graph state. -/
def inputVarsFrom : (Γ : List Shape) → Nat → Pack Var Γ
  | [], _i => .nil
  | _s :: ss, i => .cons { id := i } (inputVarsFrom ss (i + 1))

/--
The argument environment of a graph with input context `Γ`: one `Var` per entry, in order, with
ids counting up from `0`.
-/
def inputVars {α : Type} [Storage α]
    {Δ : Type} {Γ : List Shape} : WithData α Δ Γ (Pack Var Γ) := do
  pure (inputVarsFrom Γ 0)

/-- The node of the constant tensor `t`: its forward map is `t`, and its JVP and VJP are zero. -/
def constNode {α : Type} [Storage α] [Zero α] {Δ : Type} {shapes : List Shape} {s : Shape}
    (t : Tensor α s) : NodeData α Δ shapes s :=
  NodeData.ofLocalCompact (fun _ => ())
    (forward := fun _ctx _d => t)
    (jvp := fun _ctx _dctx _d => Tensor.full s (0 : α))
    (vjp := fun _ctx _d _δ => Contributions.zero (α := α) (shapes := shapes))

/--
Record the constant tensor `t` as a node whose JVP and VJP are zero (`constNode`), so it depends on
no graph input.

PyTorch analogue: a constant literal captured in a traced graph.
-/
def const {α : Type} [Storage α]
    {Δ : Type} [Zero α] {Γ : List Shape} {s : Shape} (t : Tensor α s) :
    WithData α Δ Γ (Var s) := do
  push fun _ => .ok (constNode t)

/-- Draw `Random.keyOf seed` at the builder's random counter and advance the counter by one. -/
def nextRandomKey {α : Type} [Storage α] {Δ : Type} {Γ : List Shape}
    (seed : Nat) : WithData α Δ Γ UInt64 := do
  let counter := (← get).randomCounter
  modify fun state => { state with randomCounter := counter + 1 }
  pure (Random.keyOf seed counter)

end GraphM
end TypedGraph
end TorchLean
