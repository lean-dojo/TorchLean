/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.NN.IR.Program.Graph
public import TorchLean.Tensor.Reduce.Fold
public import TorchLean.Tensor.Layers.MoE
public import TorchLean.Verify.Capture
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Rule

/-!
# A PyTorch mixture of experts through TorchLean IR

`moe.json` is a recorded capture document: Mixtral's MoE block in static-shape form, written in
ordinary PyTorch (`torch.topk` and `scatter` for the routing, a slice of the gates per expert), six
tokens of width 8, four experts of two layers with 16 hidden units and two experts per token, built
after `torch.manual_seed(0)` and captured with `torch.export` by `python3 -m torchlean.export`. It
holds the input `torch.randn(6, 8)` drawn after the constructor and PyTorch's output as binary32
bit patterns. `IR.load` loads it, and the routing is one `Op.topkMask` step.

* Lean's reference interpreter, which evaluates binary32 as IEEE 754 prescribes, agrees with
  PyTorch's output to within `8 · m / 2^24` for the largest output magnitude `m`, four to eight
  units in the last place of `m`. Entries near zero, where the two experts' terms cancel, are held
  to the same absolute bound. A different routing decision would change an entry by the size of an
  expert's output.
* Evaluated in `Float`, the artifact's operator graph computes `TorchLean.MoE.forward` bit for
  bit, with the router and the experts read from the artifact's weights.
-/

@[expose] public section

namespace TorchLeanTest.IR.MoEImport
open TorchLean

open Lean TorchLean.Tensor

/-- The recorded capture document. -/
def capturePath : System.FilePath := "TorchLeanTest/IR/moe.json"

/-- The binary32 bit patterns of the first tensor of an array field. -/
def firstWords (json : Json) (field : String) : Except String (Array Nat) := do
  let some first := (← (← json.getObjVal? field).getArr?)[0]? | throw s!"no {field}"
  (← (← first.getObjVal? "bits").getArr?).mapM fun word => word.getNat?

/-- The value of a binary32 bit pattern. -/
def ofWord (w : Nat) : Float := (Float32.ofBits w.toUInt32).toFloat

/-- The operator graph of a capture document's artifact, loaded by `IR.load`, whose steps are
operator-graph nodes and whose scalars are binary32, each constant converted to `Float` from the
binary32 bit patterns returned by `IR.Program.Value.words`. -/
def graphOf (document : Json) : Except String (IR.Graph × IR.Payload Float) := do
  let (program, payload) ← IR.load document
  let some (graph, scalar) := program.graph?
    | throw "MoE import: the artifact has a step outside an operator graph"
  unless scalar == some .float32 do throw "MoE import: the artifact is not binary32"
  let consts ← graph.nodes.mapIdxM fun i n => do
    match n, payload.const? i with
    | .const ⟨.value, s⟩, some v =>
        let (_, _, words) ← IR.Program.Value.words v
        unless words.size == s.size do throw s!"MoE import: constant {i} has {words.size} words"
        let value : ErasedValue Float :=
          ⟨⟨.value, s⟩, Tensor.ofFlatFn (s := s) fun ⟨j, _⟩ => ofWord words[j]!⟩
        pure (some value)
    | .const _, _ => throw s!"MoE import: constant {i} is not a value tensor with words"
    | _, _ => pure none
  pure (graph, { const? := fun m => (consts[m]?).join })

/-- `x ↦ W x + b` for the `k`-th `Op.linear` node of `g`, where `W` and `b` are the constants of
`P` that its first two inputs read, which is the operator's computation on one row. -/
def linearOf (g : IR.Graph) (P : IR.Payload Float) (k inDim outDim : Nat) :
    Except String (Tensor Float [inDim] → Tensor Float [outDim]) := do
  let linears := g.nodes.filterMap fun
    | .op ⟨_, _, .linear ..⟩ refs => some refs
    | _ => none
  let some refs := linears[k]? | throw s!"MoE import: no linear node {k}"
  let constant := fun (j : Nat) => (refs[j]?).bind fun ref => P.const? ref.node
  match constant 0, constant 1 with
  | some ⟨⟨.value, s⟩, W⟩, some ⟨⟨.value, t⟩, b⟩ =>
      if h : s = [outDim, inDim] ∧ t = [outDim] then
        let W : Tensor Float [outDim, inDim] := h.1 ▸ W
        let b : Tensor Float [outDim] := h.2 ▸ b
        pure fun v => Tensor.contract W v _ _ [outDim] .matvec + b
      else throw s!"MoE import: linear node {k} is {repr s} with a bias {repr t}"
  | _, _ => throw s!"MoE import: linear node {k} reads no weight and bias constants"

/-- Load `moe.json` and compare the import with PyTorch's output and with
`TorchLean.MoE.forward`. -/
def run : IO Unit := do
  let document ← Json.readFile capturePath
  -- The routing is one top-2 mask.
  let (graph, payload) ← IO.ofExcept (graphOf document)
  let masks := graph.nodes.filter fun
    | .op ⟨_, _, .topkMask _ 2⟩ _ => true
    | _ => false
  unless masks.size == 1 do
    throw <| IO.userError s!"MoE import: expected one top-2 mask, found {masks.size}"
  -- Lean's binary32 reference execution against PyTorch's output.
  let report := Capture.check document #["types", "execute"]
  unless report.getObjValAs? Bool "ok" == .ok true do
    throw <| IO.userError s!"MoE import: reference execution failed: {report.compress}"
  let lean ← IO.ofExcept (firstWords report "outputs")
  let torch ← IO.ofExcept (firstWords document "reference_outputs")
  unless lean.size == torch.size && lean.size == 48 do
    throw <| IO.userError "MoE import: output sizes differ"
  let largest := torch.foldl (fun acc w => max acc (ofWord w).abs) 0
  let unit := largest * Float.ofScientific 1 true 0 / 16777216
  let worst := (lean.zip torch).foldl (fun acc (a, b) => max acc ((ofWord a - ofWord b).abs)) 0
  unless worst ≤ 8 * unit do
    throw <| IO.userError
      s!"MoE import: Lean and PyTorch differ by {worst / unit} units of the largest output"
  -- The artifact's graph in `Float` against the spec's layer with the same weights.
  let inputWords ← IO.ofExcept (firstWords document "arguments")
  let x : Tensor Float [6, 8] := Tensor.ofFlatFn fun ⟨index, _⟩ =>
    (Float32.ofBits (inputWords[index]!).toUInt32).toFloat
  let actual ← match Harness.Rule.evalAt graph [⟨.value [6, 8], x⟩] payload with
    | .ok [⟨⟨.value, s⟩, y⟩] =>
        if h : s = [6, 8] then pure (h ▸ y)
        else throw <| IO.userError s!"MoE import: the output has shape {repr s}"
    | .ok _ => throw <| IO.userError "MoE import: expected one value output"
    | .error e => throw <| IO.userError s!"MoE import: {e}"
  let linears := graph.nodes.filter fun
    | .op ⟨_, _, .linear ..⟩ _ => true
    | _ => false
  unless linears.size == 9 do
    throw <| IO.userError s!"MoE import: expected 9 linear layers, found {linears.size}"
  let router ← IO.ofExcept (linearOf graph payload 0 8 4)
  let firsts ← IO.ofExcept ((List.range 4).mapM fun e => linearOf graph payload (1 + 2 * e) 8 16)
  let seconds ← IO.ofExcept ((List.range 4).mapM fun e => linearOf graph payload (2 + 2 * e) 16 8)
  let experts : Fin 4 → Tensor Float [8] → Tensor Float [8] := fun e v =>
    (seconds[e.val]!) (Tensor.relu ((firsts[e.val]!) v))
  let expected : Tensor Float [6, 8] := Tensor.stackLeading fun t =>
    MoE.forward 2 router experts (Tensor.unstack x t)
  unless Harness.isBitwiseEqual actual.toArray expected.toArray do
    throw <| IO.userError "MoE import: the artifact's graph differs from TorchLean.MoE.forward"
  IO.println s!"PyTorch mixture of experts through TorchLean IR: one top-2 mask, \
    within {(worst / unit).ceil} units of PyTorch, TorchLean.MoE.forward bit for bit"

end TorchLeanTest.IR.MoEImport
