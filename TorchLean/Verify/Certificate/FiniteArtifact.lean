/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.CROWNQuery
public import TorchLean.Verify.Certificate.NodeReplay
public import TorchLean.Verify.CROWN.FlatBox.Affine
public import TorchLean.NN.IR.Eval
public import TorchLean.Tensor.Rep.Traversal.Sequence

/-!
# Finite binary32 affine artifacts

The entries of a CROWN certificate at the input node and at each `Op.linear` and `Op.relu` node are
read here, each binary32 coefficient as its exact rational value, and an infinity or a NaN is
rejected. The entries at the weight and bias constants are not read. Agreement with the rounded
affine replay does not by itself imply an enclosure of the decoded program's real values. Local
dominance checks in rational arithmetic close that gap: over the input box, each supplied bound must
dominate the exact transfer of its parent's bound (`Chain.check`).

The supported fragment is a graph of registered operators (`IR.Graph`) whose nodes are the nonempty
vector input `0`, value constants, `Op.relu` and `Op.linear`, in any order that `Graph.check`
accepts. The decoder reads each operand by its reference (`decodeNode`): a ReLU on the input or on
the output of a layer, or a linear layer on a weight constant, a bias constant and such an output.
The graph's one output must be such an output, at any node. Each node of the chain keeps its id, at
which `attach` reads its certificate entry. `decodeGraph_eval` proves that `Program.eval` agrees
with `IR.Graph.eval` under the payload decoded from the same constants, and from that agreement
`isAccepted_graph_sound` establishes the requested margins for the original graph. Both are in
`TorchLean.Verify.Certificate.FiniteArtifact.Semantics`.
-/

@[expose] public section

namespace TorchLean.Certificate.FiniteArtifact

open TorchLean.Tensor
open FloatLib.Floats (ExecFloat)
open CROWN
open Graph
open CROWNQuery
open scoped RationalAlgebraic

/-- Decode every scalar exactly, rejecting both infinities and NaNs. -/
def decodeTensor {s : Shape} (value : Tensor (ExecFloat.Binary 8 23) s) : Option (Tensor ℚ s) :=
  value.mapM ExecFloat.Binary.toRat?

/-- Decode the coefficients of one supplied affine form, rejecting both infinities and NaNs. -/
def decodeAffine {n m : Nat} (a : Linear (ExecFloat.Binary 8 23) n m) : Option (Linear ℚ n m) :=
  a.mapM ExecFloat.Binary.toRat?

/-- The exact rational bounds of an artifact entry with input dimension `n` and output dimension
`m`, or `none` when the dimensions differ or a coefficient is not finite. -/
def decodeBounds (n m : Nat) (b : FlatAffineBounds (ExecFloat.Binary 8 23)) :
    Option (AffineBounds ℚ n m) := do
  if hn : b.inDim = n then
    if hm : b.outDim = m then
      let lo ← decodeAffine b.affine.lo
      let hi ← decodeAffine b.affine.hi
      pure (hn ▸ hm ▸ AffineBounds.mk lo hi)
    else none
  else none

/-- The affine difference whose nonpositivity expresses pointwise domination. -/
def affineDifference {n m : Nat} (left right : Linear ℚ n m) : Linear ℚ n m :=
  ⟨left.weight - right.weight, left.bias - right.bias⟩

/-- Whether `supplied` dominates `exact` over the box `input`: at every point of the box its lower
form is at most the exact lower form and its upper form at least the exact upper form. -/
def isDominating {n m : Nat} (supplied exact : AffineBounds ℚ n m) (input : Box ℚ [n]) : Bool :=
  checkUpper false (affineDifference supplied.lo exact.lo) input &&
    checkUpper false (affineDifference exact.hi supplied.hi) input

/-- The graph ids of a certificate's layers: the node each layer is read from, where the
certificate has its entry. -/
abbrev Ids {s t : Shape} (layers : Monotonicity.Certificate s t) : Type :=
  layers.Annotated (fun _ => Nat) (fun _ _ => Nat) (fun _ => Nat)

/-- The node of the last layer. -/
def Ids.last {s t : Shape} {layers : Monotonicity.Certificate s t} : Ids layers → Nat
  | .id a | .linear a | .relu a => a
  | .comp _ rest => Ids.last rest

/-- The node of the first layer. -/
def Ids.first {s t : Shape} {layers : Monotonicity.Certificate s t} : Ids layers → Nat
  | .id a | .linear a | .relu a => a
  | .comp first _ => Ids.first first

/-- The graph computation after finite parameter decoding, independent of any certificate: exact
layers on vectors with the graph node of each. -/
structure Program (n m : Nat) where
  /-- The layers. -/
  layers : Monotonicity.Certificate [n] [m]
  /-- The graph node of each layer. -/
  ids : Ids layers

/-- The graph input at node `id`. -/
def Program.input (n id : Nat) : Program n n := ⟨.id [n], .id id⟩

/-- The dense layer at node `id` after `program`. -/
def Program.linear {n m k : Nat} (program : Program n m) (layer : Linear ℚ m k) (id : Nat) :
    Program n k :=
  ⟨.comp program.layers (.linear layer), .comp program.ids (.linear id)⟩

/-- The ReLU at node `id` after `program`. -/
def Program.relu {n m : Nat} (program : Program n m) (id : Nat) : Program n m :=
  ⟨.comp program.layers (.relu [m]), .comp program.ids (.relu id)⟩

/-- The program's output node, the node of its last layer. -/
def Program.id {n m : Nat} (program : Program n m) : Nat := Ids.last program.ids

/-- The program's input node, the node of its first layer. -/
def Program.inputId {n m : Nat} (program : Program n m) : Nat := Ids.first program.ids

/-- The entries supplied for a certificate's layers over inputs of length `n`: bounds at every
layer, and the slopes of each ReLU. -/
abbrev Entries (n : Nat) {s t : Shape} (layers : Monotonicity.Certificate s t) : Type :=
  layers.Annotated (VecBounds n) (fun _ m => AffineBounds ℚ n m)
    (fun s => Tensor ℚ s × VecBounds n s)

/-- The entry of the last layer. -/
def Entries.bounds {n : Nat} {s t : Shape} {layers : Monotonicity.Certificate s t} :
    Entries n layers → VecBounds n t
  | .id b => b
  | .linear b => b
  | .relu a => a.2
  | .comp _ rest => Entries.bounds rest

/-- `dominates` at a vector shape. -/
def VecBounds.dominates {n : Nat} : {s : Shape} → VecBounds n s → VecBounds n s → Box ℚ [n] →
    Bool
  | [_], supplied, exact, input => FiniteArtifact.isDominating supplied exact input
  | [], b, _, _ | _ :: _ :: _, b, _, _ => PEmpty.elim b

/-- Whether every entry dominates over `input` the exact transfer of the bounds before it, the
first of them `incoming`, the input of every dense layer is nonempty and every ReLU slope lies in
`[0, 1]`. -/
def Entries.check {n : Nat} : {s t : Shape} → {layers : Monotonicity.Certificate s t} →
    Entries n layers → VecBounds n s → Box ℚ [n] → Bool
  | _, _, _, .id b, incoming, input => VecBounds.dominates b incoming input
  | _, _, _, .linear (n := k) (layer := layer) b, incoming, input =>
      decide (0 < k) && isDominating b (AffineBounds.linear layer.weight layer.bias incoming) input
  | _, _, _, .relu a, incoming, input =>
      match VecBounds.relu none incoming input a.1 with
      | some exact => VecBounds.dominates a.2 exact input
      | none => false
  | _, _, _, .comp first rest, incoming, input =>
      Entries.check first incoming input && Entries.check rest (Entries.bounds first) input

/-- The entries of `program`'s layers. -/
abbrev Chain {n m : Nat} (program : Program n m) : Type := Entries n program.layers

/-- Whether the input is nonempty and the chain passes `Entries.check` from the identity bounds at
the input. -/
def Chain.check {n m : Nat} {program : Program n m} (chain : Chain program) (input : Box ℚ [n]) :
    Bool :=
  decide (0 < n) && Entries.check chain (AffineBounds.identity n) input

/-- Finite parameters and input domain decoded from the graph, without consulting an artifact. -/
structure DecodedGraph where
  /-- The input dimension. -/
  inputDim : Nat
  /-- The output dimension. -/
  outputDim : Nat
  /-- The input box. -/
  input : Box ℚ [inputDim]
  /-- The decoded computation. -/
  program : Program inputDim outputDim

/-- Payload constant `id` as an exact rational tensor of shape `s`, and `none` unless the constant
is at the value port of that shape and every word is finite. -/
def constTensor? (P : IR.Payload (ExecFloat.Binary 8 23)) (id : Nat) (s : Shape) :
    Option (Tensor ℚ s) :=
  match P.const? id with
  | some ⟨⟨.value, t⟩, x⟩ => if h : t = s then decodeTensor (h ▸ x) else none
  | _ => none

/-- The decoded form of a node of a graph with input dimension `n`: the program whose output is the
node's, or the exact value of a value constant. -/
inductive Known (n : Nat) where
  /-- The program whose output is the node's. -/
  | program {m : Nat} (program : Program n m)
  /-- The exact value of a value constant of shape `s`. -/
  | const {s : Shape} (value : Tensor ℚ s)

/-- The program that `known` holds at the node of the reference `r` to an output `0`. -/
def Known.programAt? {n : Nat} (known : Array (Known n)) (r : IR.Ref) :
    Option (Σ m, Program n m) :=
  if r.out = 0 then
    match known[r.node]? with
    | some (.program p) => some ⟨_, p⟩
    | _ => none
  else none

/-- The constant of shape `s` that `known` holds at the node of the reference `r` to an output
`0`. -/
def Known.constAt? {n : Nat} (known : Array (Known n)) (r : IR.Ref) (s : Shape) :
    Option (Tensor ℚ s) :=
  if r.out = 0 then
    match known[r.node]? with
    | some (.const (s := t) value) => if h : t = s then some (h ▸ value) else none
    | _ => none
  else none

/-- Decode node `id` of a graph with input dimension `n`, given the decoded earlier nodes `known`,
each operand looked up by its reference. Graph input `0` at the value port of
`[n]` is the input, a value constant its exact value (`constTensor?`), `Op.relu` on a program a
ReLU after it, and `Op.linear` with a nonempty output on a weight and a bias constant and a program
a dense layer after that program. Any other node gives `none`. -/
def decodeNode (P : IR.Payload (ExecFloat.Binary 8 23)) (n : Nat) (known : Array (Known n))
    (id : Nat) : IR.Node → Option (Known n)
  | .input index port =>
      if index = 0 ∧ port = .value [n] then some (.program (Program.input n id)) else none
  | .const port =>
      if port.kind = .value then (constTensor? P id port.shape).map Known.const else none
  | .op o refs =>
      match refs.toList with
      | [r] => do
          let ⟨m, program⟩ ← Known.programAt? known r
          if o = ⟨_, _, Op.relu (s := [m])⟩ then some (.program (program.relu id)) else none
      | [rW, rb, rx] => do
          let ⟨m, program⟩ ← Known.programAt? known rx
          let [⟨.value, [k]⟩] := o.2.1 | none
          if 0 < k ∧ o = ⟨_, _, Op.linear (lead := []) (inDim := m) (outDim := k)⟩ then
            let weight ← Known.constAt? known rW [k, m]
            let bias ← Known.constAt? known rb [k]
            some (.program (program.linear ⟨weight, bias⟩ id))
          else none
      | _ => none

/-- Decode the nodes `nodes` in order, extending the decoded prefix `known`, each by `decodeNode` at
its id, and `none` when one does not decode. -/
def decodeNodes (P : IR.Payload (ExecFloat.Binary 8 23)) (n : Nat) (known : Array (Known n)) :
    List IR.Node → Option (Array (Known n))
  | [] => some known
  | node :: rest => do
      let next ← decodeNode P n known known.size node
      decodeNodes P n (known.push next) rest

/-- Decode a graph that passes `Graph.check`, under the box `input` of graph input `0`, with a
nonempty dimension and finite endpoints. Every node must decode (`decodeNodes`), wherever it is,
and the graph's one output must be output `0` of a node that decodes as a program, which is the
decoded computation. -/
def decodeGraph (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) : Option DecodedGraph :=
  match G.check with
  | .error _ => none
  | .ok () => do
    let [output] := G.outputs.toList | none
    if 0 < input.dim then
      let lo ← decodeTensor input.box.lo
      let hi ← decodeTensor input.box.hi
      let known ← decodeNodes P input.dim #[] G.nodes.toList
      let ⟨m, program⟩ ← Known.programAt? known output
      pure ⟨input.dim, m, ⟨lo, hi⟩, program⟩
    else none

/-- The exact bounds of the entry of node `id`, which must be present, finite and of dimensions `n`
and `m`. -/
def nodeBounds (cert : CROWNNode) (id n m : Nat) :
    Option (AffineBounds ℚ n m) := do
  let entry ← (cert.crown[id]?).join
  decodeBounds n m entry

/-- The exact bounds of the entry of node `id` at a vector shape. -/
def VecBounds.nodeBounds (cert : CROWNNode) (id n : Nat) : (s : Shape) → Option (VecBounds n s)
  | [m] => FiniteArtifact.nodeBounds cert id n m
  | _ => none

/-- The slopes of the ReLU at node `id` on a vector: the certificate's α vector, or, when it has
none, the default slopes of the interval that the bounds `incoming` before it give over `input`. -/
def VecBounds.reluSlopes (cert : CROWNNode) (id : Nat) {n : Nat} (input : Box ℚ [n]) :
    {s : Shape} → VecBounds n s → Option (Tensor ℚ s)
  | [m], incoming =>
      match (cert.alpha[id]?).join with
      | none =>
          let pre := AffineBounds.evalOnBox incoming input
          pure (CROWN.ReLU.defaultAlphaVector pre.lo pre.hi)
      | some vector =>
          if h : vector.shape = m then do
            pure (h ▸ (← decodeTensor vector.tensor))
          else none
  | _, _ => none

/-- Attach the entries of `cert` to the layers, each at its graph node, after the bounds
`incoming`, and `none` when an entry is missing or does not decode. A ReLU without an α vector
takes the default slopes of the interval that `incoming` gives over `input`. -/
def attachEntries (cert : CROWNNode) {n : Nat} (input : Box ℚ [n]) :
    {s t : Shape} → {layers : Monotonicity.Certificate s t} → Ids layers → VecBounds n s →
      Option (Entries n layers)
  | s, _, _, .id id, _ => do
      let bounds ← VecBounds.nodeBounds cert id n s
      pure (.id bounds)
  | _, _, _, .linear (m := m) id, _ => do
      let bounds ← nodeBounds cert id n m
      pure (.linear bounds)
  | _, _, _, .relu (s := s) id, incoming => do
      let bounds ← VecBounds.nodeBounds cert id n s
      let alpha ← VecBounds.reluSlopes cert id input incoming
      pure (.relu (alpha, bounds))
  | _, _, _, .comp first rest, incoming => do
      let head ← attachEntries cert input first incoming
      let tail ← attachEntries cert input rest (Entries.bounds head)
      pure (.comp head tail)

/-- Attach the entries of `cert` to the program's layers (`attachEntries` from the identity
bounds). -/
def attach (cert : CROWNNode) {n m : Nat} (input : Box ℚ [n]) (program : Program n m) :
    Option (Chain program) :=
  attachEntries cert input program.ids (AffineBounds.identity n)

/-- Requested inequalities with binary32 coefficients at the output node `outputId`, which `decode`
requires to be the graph's output node. -/
structure Query where
  /-- The output node. -/
  outputId : Nat
  /-- The requested inequalities, with binary32 coefficients. -/
  inequalities : SomeLinear (ExecFloat.Binary 8 23)
  /-- Whether each inequality is strict. -/
  strict : Bool

/-- The graph, its attached artifact, and the exact interpretation of the requested margins. -/
structure Decoded where
  /-- The decoded graph. -/
  graph : DecodedGraph
  /-- The artifact entries at the nodes of the program of `graph`. -/
  artifact : Chain graph.program
  /-- The requested inequalities at the graph output, with exact rational coefficients. -/
  output : Inequalities graph.outputDim

/-- Decode the graph with its constants and input box, the artifact and the output query that
`isAccepted` checks. The certificate's context must name the program's input node with the graph's
input dimension, and its `crown` array needs one slot per node. The query must be at the program's
output node with the graph's output dimension. -/
def decode (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) (cert : CROWNNode) (query : Query) :
    Option Decoded := do
  let graph ← decodeGraph G P input
  if cert.ctx.inputId = graph.program.inputId ∧ cert.ctx.inputDim = graph.inputDim ∧
      cert.crown.size = G.nodes.size ∧ query.outputId = graph.program.id then
    let artifact ← attach cert graph.input graph.program
    let p := query.inequalities
    if h : p.inDim = graph.outputDim then
      let layer ← decodeAffine p.layer
      let inequalities : Linear ℚ graph.outputDim p.outDim := h ▸ layer
      pure ⟨graph, artifact, ⟨p.outDim, inequalities, query.strict⟩⟩
    else none
  else none

/-- Whether the requested inequalities are well formed over the input box
(`Inequalities.isWellFormed`), the chain passes `Chain.check`, and the inequalities pass
`Inequalities.check` on the bounds of its last entry: the last stage of `CROWNQuery.check`, on
supplied bounds instead of recomputed ones. -/
def Decoded.check (decoded : Decoded) : Bool :=
  (decoded.output.isWellFormed decoded.graph.input &&
    decoded.artifact.check decoded.graph.input) &&
  decoded.output.check (Entries.bounds decoded.artifact) decoded.graph.input

/-- Decode the covered program and run the exact dominance and margin checks of `Decoded.check`.
Bounds from any producer pass when they dominate the exact transfers, whether or not they match the
binary32 replay. -/
def isAccepted (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) (cert : CROWNNode) (query : Query) :
    Bool :=
  match decode G P input cert query with
  | none => false
  | some decoded => decoded.check

end TorchLean.Certificate.FiniteArtifact
