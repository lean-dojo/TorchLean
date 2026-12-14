/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Record

/-!
# Lowering to the verifier IR

`lowerForward` runs a `TorchLean.Program` with the recording interpreter `RecordM`, then builds the
graph of registered operators of the recorded typed graph and checks its structure
(`TorchLean.IR.Graph.check`). A successful result is executable and can be handed to the verifier
passes on graphs of registered operators (`TorchLean.CROWN.Op`), which may reject transfers they do
not support. Its graph returns the recorded graph's typed value at the output on every input
(`lowerForward_eq_ok`), and no theorem relates it to the source program.

The result is a `TorchLean.IR.LoweredGraph`: the graph, its payload, the reference of every
recorded value and the constant nodes that read the model's parameters, each with its slot and
whether its role makes it trainable. The graph input is node `0`, and the graph has one output, the
lowered output.
-/

@[expose] public section


namespace TorchLean.IR

open TorchLean.Tensor

/--
Lower a TorchLean forward model with one distinguished input, supplied as its last argument: the
graph of registered operators of the typed graph that `recordForward` records, after the structural
check `IR.Graph.check`, with the constant nodes that read the parameter slots, each trainable when
its role in `roles` is (`nn.Sequential.roles` gives a model's roles; none is trainable by default).

Success means that every encountered operation was supported and that the graph passed the check.
The lowered graph returns the recorded typed graph's value at the output (`lowerForward_eq_ok`),
and no theorem relates it to the source program. Bounds that `TorchLean.CROWN.Op` computes on
the lowered graph therefore certify the recorded graph, not the model's pure meaning.
-/
@[noinline, nospecialize]
def lowerForward
    {α : Type} [Storage α] [Context α]
    {paramShapes : List Shape} {inShape outShape : Shape}
    (model : Program α (paramShapes ++ [inShape]) outShape)
    (params : TensorPack α paramShapes) (roles : StateRoles paramShapes := .all .frozen) :
    Except String (LoweredGraph α) :=
  match recordForward model params roles with
  | .error e => .error e
  | .ok ⟨st, out⟩ =>
      let r := st.graph.toLoweredGraph (fun _ t => t) #[out.1]
      match r.graph.check with
      | .error e => .error s!"TorchLean→IR: produced an ill-formed graph: {e}"
      | .ok () => .ok { r with state := st.reads.map fun read =>
          { read with node := (r.refs[read.node]?.getD ⟨0, 0⟩).node } }

/-- A successful lowering is the graph of registered operators of the graph that `recordForward`
records, and it returns that graph's typed value at the output, for every input. -/
theorem lowerForward_eq_ok
    {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    {paramShapes : List Shape} {inShape outShape : Shape}
    {model : Program α (paramShapes ++ [inShape]) outShape}
    {params : TensorPack α paramShapes} {roles : StateRoles paramShapes} {lowered : LoweredGraph α}
    (h : lowerForward model params roles = .ok lowered) :
    ∃ r, recordForward model params roles = .ok r ∧
      lowered.graph = (r.1.graph.toLoweredGraph (fun _ t => t) #[r.2.1]).graph ∧
      lowered.payload = (r.1.graph.toLoweredGraph (fun _ t => t) #[r.2.1]).payload ∧
      ∀ x : Tensor α inShape, lowered.graph.eval lowered.payload [⟨.value inShape, x⟩] =
        .ok [⟨r.1.ports.toList.get r.2.1,
          Port.Values.get (r.1.graph.eval (fun _ t => t) x) r.2.1⟩] := by
  unfold lowerForward at h
  split at h
  · cases h
  · rename_i st out hr
    dsimp only at h
    split at h
    · cases h
    · injection h with h
      subst h
      exact ⟨⟨st, out⟩, hr, rfl, rfl, fun x => OpGraph.eval_toLoweredGraph _ st.graph #[out.1] x⟩

end TorchLean.IR
