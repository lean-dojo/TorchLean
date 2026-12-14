/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.NN.IR.Program.Graph
public import TorchLean.NN.IR.Replay
public import TorchLean.NN.Layer
public import TorchLean.NN.Functional
public import TorchLean.NN.Ops.Pure

/-!
# Imported programs as models

A capture document whose program's steps are operator-graph nodes and conversions can be run and
trained as a model. `Imported.ofDocument` reads it as an `Imported`: the program's graph with its
inputs renumbered so that the data inputs come first, then the state. A conversion of Boolean,
index or integer entries to a value is the node of `Op.cast` from that source; a conversion between
two value ports of one shape is a reshape to that shape, the identity at the interpreter's scalar,
since every step runs at that one scalar (below). Another conversion, and a call, platform,
pullback or assertion step, is refused. The state is
every input that the document's `"state"` lists (the ONNX importer lists the floating
initializers, as `torchlean.onnx` describes), each with its name, role and initial value, followed
by one buffer per constant at a value, frozen or detached port, which becomes an input of the
graph: so the graph holds no constant of a scalar, and runs at every scalar. Boolean, integer and
index constants stay constants (`Imported.natives`), since their values are the same at every
scalar. Initial values are read from the words of the document or of its state file, as
`Float` tensors, exactly for binary16, bfloat16, binary32 and binary64 values.

`Imported.run` runs the graph on given inputs and state through any interpreter of the `Ops`
interface (`IR.Replay.run`): the checked pure interpreter, the eager CPU tape, or the eager CUDA
tape, where every node is recorded and the session's reverse sweep differentiates it, with the
scalar's capability record where the caller knows the scalar.
`Imported.layer σ τ` is the `nn.Layer` of an imported program with one data input, a value of
shape `σ`, and one output, a value of shape `τ`: its state is the imported state, and its forward
is `run` at the layer's scalar. So `nn.Sequential.fromLayer` of it trains with `Trainer.create`
and the session's optimizers, on the CPU, and on CUDA where every operator of the graph has a
CUDA entry (`LibTorch.OpKernel.ofOp`). `Imported.eval` runs the graph under the checked pure
interpreter on inputs at any value, Boolean, integer or index port, such as token ids.

What runs is the program's graph at the interpreter's scalar, every step at that one scalar, not
at the step's own element type: a binary32 program run at `Float` computes in binary64. A node
whose operator needs a capability of the scalar (`Op.need`: `erf` and the exact GELU need `Erf`)
that the record does not hold, and a custom operator, are errors of `run` (`Replay.node`); `eval`
passes the scalar's record, and `layer`, whose forward pass is generic in the scalar
(`nn.Layer.forward`), the record without capabilities. Nothing here relates `run` to
`Program.eval`.
-/

@[expose] public section

namespace TorchLean.IR

open Lean

/-- A Boolean, integer or index tensor with its port, whose value is the same at every scalar. -/
abbrev Native : Type := @ErasedValue Empty (instArrayStorage Empty)

/-- The native constant `v` as an erased value over `α`, the same tensor at the same port, and
`none` for a value at a port of the scalar. -/
def Native.at (α : Type) [Storage α] : Native → Option (ErasedValue α)
  | ⟨⟨.index bounds, s⟩, x⟩ => some ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => some ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => some ⟨⟨.integer signed width, s⟩, x⟩
  | _ => none

/-- One state tensor of an imported program: its name, shape, role and initial value. -/
structure Imported.State where
  /-- The name: an initializer's, or `constant j` for the constant of step `j`. -/
  name : String
  /-- The shape. -/
  shape : Shape
  /-- The role: trainable, frozen or a buffer. -/
  role : StateRole
  /-- The initial value. -/
  value : Tensor Float shape

/-- An imported program: a graph whose inputs are its data inputs (`inputs`, in order, at indices
`0, ..., inputs.length - 1`) and then its state (at the next indices, in order), and whose only
constants are native ones. -/
structure Imported where
  /-- The graph. -/
  graph : Graph
  /-- The ports of the data inputs. -/
  inputs : List Port
  /-- The state, read at value ports of their shapes. -/
  state : List Imported.State
  /-- The native constant of each constant node, by node id. -/
  natives : Nat → Option Native

namespace Imported

/-- The shapes of the state, in order. -/
def stateShapes (m : Imported) : List Shape := m.state.map (·.shape)

/-- The initial values of a list of state tensors. -/
def values : (l : List State) → TensorPack Float (l.map (·.shape))
  | [] => .nil
  | e :: l => .cons e.value (values l)

/-- The roles of a list of state tensors. -/
def roles : (l : List State) → StateRoles (l.map (·.shape))
  | [] => .nil
  | e :: l => .cons e.role (roles l)

/-- The port of output `r` of the graph: the port of an input or constant node, or the port of
the operator's output. -/
def port? (m : Imported) (r : Ref) : Option Port :=
  (m.graph.nodes[r.node]?).bind fun n => n.outs[r.out]?

/-- The payload of the graph at the scalar `α`: the native constants, and no custom program. -/
def payload (m : Imported) (α : Type) [Storage α] : Payload α where
  const? j := (m.natives j).bind (Native.at α)

variable {α : Type} [Storage α] [Context α] {mm : Type → Type} [Monad mm] [Ops mm α]

/-- References of the interpreter as replay values at value ports. -/
def refs : {ss : List Shape} → Pack (Ops.Ref (m := mm) (α := α)) ss → List (Replay.Value mm α)
  | [], .nil => []
  | s :: _, .cons x xs => ⟨⟨.value, s⟩, x⟩ :: refs xs

/-- The graph's outputs on the data inputs `inputs` and the state `state`, in order, run through
the interpreter `mm` (`Replay.run`) with the scalar's capability record `caps`, by default the
record without capabilities, or the first error. -/
def run (m : Imported) (inputs state : List (Replay.Value mm α))
    (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    mm (Except String (List (Replay.Value mm α))) := do
  match ← Replay.run m.graph.nodes (m.payload α) #[] (inputs ++ state).toArray caps with
  | .error e => pure (.error e)
  | .ok values =>
      pure (match m.graph.outputs.toList.mapM (Replay.lookup values) with
        | some ys => .ok ys
        | none => .error "imported program: an output has no value")

/-- The forward pass of `layer`: `run` on the input and the state, the one output read at a
value port of shape `τ`. An error is reported through `Ops.fail`, and the result is then zeros. -/
def forward (m : Imported) (σ τ : Shape)
    (args : Pack (Ops.Ref (m := mm) (α := α)) (m.stateShapes ++ [σ])) :
    mm (Ops.Ref (m := mm) (α := α) τ) := do
  let (ps, x) := Pack.unsnoc (F := Ops.Ref (m := mm) (α := α)) (ss := m.stateShapes) (τ := σ) args
  let result ← m.run [⟨⟨.value, σ⟩, x⟩] (refs ps)
  match result with
  | .ok [⟨⟨.value, t⟩, y⟩] =>
      if h : t = τ then pure (Ops.Ref.cast h y) else do
        Ops.fail (m := mm) (α := α) s!"imported program: the output has shape {t}, not {τ}"
        nn.functional.full (m := mm) (α := α) τ 0
  | .ok _ => do
      Ops.fail (m := mm) (α := α) "imported program: a layer has one output, a value"
      nn.functional.full (m := mm) (α := α) τ 0
  | .error e => do
      Ops.fail (m := mm) (α := α) e
      nn.functional.full (m := mm) (α := α) τ 0

/-- The program as a layer from a value of shape `σ` to a value of shape `τ`: its state is the
imported state, with its roles and initial values, and its forward is `run` on the input and
the state (`Imported.forward`). An imported program whose data inputs are not one value of shape
`σ`, or whose outputs are not one value of shape `τ`, is refused, and so is one with an operator
that needs a capability of the scalar (`Op.need`, such as `erf` for the exact GELU) or has no rule
(`Op.isRuleAdmissible`): a layer runs at every scalar with the record without capabilities, where
such an operator would fail at every call. `IR.Imported.eval` runs those at a scalar that has the
capability. -/
def layer (m : Imported) (σ τ : Shape) : Except String (nn.Layer σ τ) := do
  unless m.inputs == [.value σ] do
    throw s!"imported program: a layer from {σ} needs one data input, a value of shape {σ}"
  unless m.graph.outputs.size == 1 && (m.graph.outputs[0]?.bind m.port?) == some (.value τ) do
    throw s!"imported program: a layer to {τ} needs one output, a value of shape {τ}"
  for (node, j) in m.graph.nodes.zipIdx do
    if let .op ⟨_, _, o⟩ _ := node then
      unless o.need = .none do
        throw s!"imported program: node {j} ({o.tag}) needs a capability of the scalar \
          ({repr o.need}), which a layer, run at every scalar, does not have; \
          `IR.Imported.eval` runs the program at a scalar that has it"
      unless o.isRuleAdmissible do
        throw s!"imported program: node {j} ({o.tag}) has no rule to run"
  pure {
    kind := "IR.Imported"
    stateShapes := m.stateShapes
    init := .ofTensors (values m.state)
    roles := roles m.state
    forward := fun _ {α} _ _ {mm} _ _ =>
      CurriedRef.curry (Ref := Ops.Ref (m := mm) (α := α)) (ss := m.stateShapes ++ [σ])
        (β := mm (Ops.Ref (m := mm) (α := α) τ)) (forward m σ τ) }

/-- An erased value at a value, index, Boolean or integer port as a value of the checked pure
interpreter (`Ops (Except String) α`), whose references and data are tensors. -/
def toPure : ErasedValue α → Except String (Replay.Value (Except String) α)
  | ⟨⟨.value, s⟩, x⟩ => pure ⟨⟨.value, s⟩, (x : Tensor α s)⟩
  | ⟨⟨.index bounds, s⟩, x⟩ => pure ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => pure ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => pure ⟨⟨.integer signed width, s⟩, x⟩
  | _ => throw "imported program: a frozen or detached input"

/-- A value of the checked pure interpreter at a value, index, Boolean or integer port as an
erased value. -/
def ofPure : Replay.Value (Except String) α → Except String (ErasedValue α)
  | ⟨⟨.value, s⟩, x⟩ => pure ⟨⟨.value, s⟩, (x : Tensor α s)⟩
  | ⟨⟨.index bounds, s⟩, x⟩ => pure ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => pure ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => pure ⟨⟨.integer signed width, s⟩, x⟩
  | _ => throw "imported program: a frozen or detached output"

/-- The graph's outputs at the scalar `α` under the checked pure interpreter, on the data inputs
`inputs` (at their ports) and the state `state` (values, in order): `run` at
`Ops (Except String) α` with the scalar's capabilities (`Op.Capabilities α`), which fails at an
operator with no rule or an argument outside its rule's domain. -/
def eval [caps : Op.Capabilities α] (m : Imported) (inputs : List (ErasedValue α))
    (state : List (Σ s : Shape, Tensor α s)) : Except String (List (ErasedValue α)) := do
  let xs ← inputs.mapM toPure
  let ys ← (← m.run (mm := Except String) xs (state.map fun ⟨s, x⟩ =>
    (⟨⟨.value, s⟩, x⟩ : Replay.Value (Except String) α)) caps)
  ys.mapM ofPure

/-- The `Float` tensor of a value of the reference runtime: each entry converted to binary64
(`Machine.castTensor`, exact from binary16, bfloat16 and binary32) and read from its words. -/
def floats (v : Program.Value .reference) : Except String (Σ s : Shape, Tensor Float s) := do
  let ⟨d, s, x⟩ ← v.entries
  let (y, _) ← Program.Machine.castTensor .reference d DType.float64 .nearest x
  let entries := @Tensor.toArray _ (Program.Machine.reference.entryStorage DType.float64) s y
  let bits ← entries.mapM fun e =>
    Reference.write DType.float64 (cast (Program.entry_reference DType.float64) e)
  let values := bits.map fun w => Float.ofBits w.toUInt64
  if h : values.size = Shape.size s then pure ⟨s, Tensor.ofArray values h⟩
  else throw "imported program: a value has the wrong number of entries"

/-- The tensor of element type `d` and shape `s` from its interchange words, as a `Float`
tensor: binary32 and binary64 words directly, other element types through `floats`. -/
def floatsOfWords (d : DType) (s : Shape) (words : Array Nat) : Except String (Tensor Float s) := do
  let decoded : Except String (Array Float) :=
    if d == DType.float32 then pure (words.map fun w => (Float32.ofBits w.toUInt32).toFloat)
    else if d == DType.float64 then pure (words.map fun w => Float.ofBits w.toUInt64)
    else do
      let some t := Program.PortType.ofDType? d s | throw s!"imported program: no port holds {d}"
      let ⟨_, x⟩ ← floats ⟨t, ← t.decode .reference words⟩
      pure x.toArray
  let values ← decoded
  if h : values.size = Shape.size s then pure (Tensor.ofArray values h)
  else throw s!"imported program: {words.size} words for a tensor of shape {s}"

/-- The tensor of element type `d` and shape `s` from the `count` little-endian 8-byte words of
`bytes` from word `offset`, as a `Float` tensor: binary32 and binary64 words are read as `UInt64`
straight into the tensor (`Bytes.uint64LE`), other element types go through `floatsOfWords`. A
word is never formed as a `Nat`, which for half of all binary64 words is a big number. Words that
run past the end of `bytes` are an error. -/
def floatsOfBytes (d : DType) (s : Shape) (bytes : ByteArray) (offset count : Nat) :
    Except String (Tensor Float s) :=
  let word (i : Nat) : UInt64 := Bytes.uint64LE bytes (8 * (offset + i))
  if bytes.size < 8 * (offset + count) then
    throw s!"imported program: {count} words from word {offset} run past the {bytes.size} bytes"
  else if d == DType.float32 || d == DType.float64 then
    if count = Shape.size s then
      pure <| Tensor.ofFlatFn fun i =>
        if d == DType.float32 then (Float32.ofBits (word i.val).toUInt32).toFloat
        else Float.ofBits (word i.val)
    else throw s!"imported program: {count} words for a tensor of shape {s}"
  else floatsOfWords d s ((Array.range count).map fun i => (word i).toNat)

/-- One entry of a document's `"state"`: its input position and the state tensor. The value is
the entry's `"value"` (element type, shape and words) or, with `stateWords`, the `"count"` words
from word `"offset"` of that file. -/
def stateEntry (stateWords : Option ByteArray) (json : Json) : Except String (Nat × State) := do
  let input ← json.getObjValAs? Nat "input"
  let name ← json.getObjValAs? String "name"
  let role ← match ← json.getObjValAs? String "role" with
    | "trainable" => pure StateRole.trainable
    | "frozen" => pure .frozen
    | "buffer" => pure .buffer
    | r => throw s!"imported program: unknown role {r}"
  let ⟨s, value⟩ ← match stateWords with
    | none => do
        let v ← json.getObjVal? "value"
        let d ← DType.ofJson (← v.getObjVal? "dtype")
        let s ← Json.shape "state.shape" (← v.getObjVal? "shape")
        pure (⟨s, ← floatsOfWords d s (← Json.nats "state.bits" (← v.getObjVal? "bits"))⟩ :
          Σ s : Shape, Tensor Float s)
    | some bytes => do
        let offset ← json.getObjValAs? Nat "offset"
        let count ← json.getObjValAs? Nat "count"
        unless 8 * (offset + count) ≤ bytes.size do
          throw s!"imported program: the state file has no words for {name}"
        let d ← DType.ofJson (← json.getObjVal? "dtype")
        let s ← Json.shape "state.shape" (← json.getObjVal? "shape")
        pure ⟨s, ← floatsOfBytes d s bytes offset count⟩
  pure (input, { name, shape := s, role, value })

/-- The operator-graph node of a program step at the interpreter's scalar: the node itself, the
cast of a Boolean, index or integer source to a value of its shape (`Op.cast`), and a reshape to
its own shape for a conversion between value ports (the identity at one scalar); `ports` gives the
port of an earlier step's output. Another step is refused. -/
def node (ports : Ref → Option Port) (j : Nat) : Program.Step → Except String Node
  | .node n => pure n
  | .cast _ source port => do
    let some from_ := ports source
      | throw s!"imported program: step {j}: a conversion of no earlier output"
    unless port.kind == .value && from_.shape == port.shape do
      throw s!"imported program: step {j}: a conversion to a {repr port.kind} port is not a model's"
    let s := port.shape
    match from_.kind with
    | .bool => pure (.op ⟨_, _, Op.cast (s := s) .bool⟩ #[source])
    | .index [bound] => pure (.op ⟨_, _, Op.cast (s := s) (.index bound)⟩ #[source])
    | .integer signed width =>
        pure (.op ⟨_, _, Op.cast (s := s) (.integer signed width)⟩ #[source])
    | .value | .frozen | .detached => pure (.op ⟨_, _, Op.reshape (s := s) (t := s) rfl⟩ #[source])
    | kind => throw s!"imported program: step {j}: a conversion from a {repr kind} port"
  | _ => throw s!"imported program: step {j}: only operator-graph steps and conversions are a \
      model's; this is a call, platform, pullback or assertion step"

/-- The imported program of a capture document whose program's steps are operator-graph nodes and
conversions (`IR.load`, then `node` for each step), with the state its `"state"` lists, read from
the document or from `stateWords`, the bytes of its state file. The inputs not listed are the data
inputs, in order. Each constant at a value, frozen or detached port becomes an input, a buffer
named `constant j` after the listed state; every other constant stays a native constant. A
program with another kind of step, a listed input that is not a value input of the entry's
shape, or a constant without a value is refused. -/
def ofDocument (document : Json) (stateWords : Option ByteArray := none) :
    Except String Imported := do
  let (p, P) ← IR.load document
  let ports (r : Ref) : Option Port := (p.nodes[r.node]?).bind fun n => n.step.outs[r.out]?
  let g : Graph := ⟨← p.nodes.mapIdxM fun j n => node ports j n.step, p.outputs⟩
  let listed ← match document.getObjVal? "state" with
    | .ok json => (← json.getArr?).toList.mapM (stateEntry stateWords)
    | .error _ => pure []
  let stateInputs := listed.map (·.1)
  let data := (List.range p.arity).filter (· ∉ stateInputs)
  let index (k : Nat) : Nat :=
    match data.idxOf? k with
    | some i => i
    | none => data.length + stateInputs.idxOf k
  let mut nodes : Array Node := #[]
  let mut inputs : Array (Nat × Port) := #[]
  let mut lifted : Array State := #[]
  let mut natives : Array (Option Native) := #[]
  for (n, j) in g.nodes.zipIdx do
    match n with
    | .input k port =>
        if k ∈ stateInputs then
          let some (_, e) := listed.find? (·.1 == k) | throw "imported program: no state entry"
          unless port.shape == e.shape && port.kind.isScalar do
            throw s!"imported program: state {e.name} is read at another port"
        else inputs := inputs.push (index k, port)
        nodes := nodes.push (.input (index k) port)
        natives := natives.push none
    | .const port =>
        let some v := P.const? j | throw s!"imported program: constant {j} has no value"
        if port.kind.isScalar then
          let ⟨s, x⟩ ← floats v
          lifted := lifted.push
            { name := s!"constant {j}", shape := s, role := .buffer, value := x }
          nodes := nodes.push (.input (data.length + listed.length + lifted.size - 1) port)
          natives := natives.push none
        else
          nodes := nodes.push n
          let native : Native ← v.toErased none
          natives := natives.push (some native)
    | .op .. =>
        nodes := nodes.push n
        natives := natives.push none
  let ports := (inputs.qsort (·.1 < ·.1)).toList.map (·.2)
  unless ports.length == data.length do
    throw "imported program: each data input is read by one input step"
  pure { graph := { nodes, outputs := g.outputs }, inputs := ports,
         state := listed.map (·.2) ++ lifted.toList, natives := fun j => natives[j]?.join }

end Imported

end TorchLean.IR
