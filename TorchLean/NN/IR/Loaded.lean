/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Json
public import TorchLean.NN.IR.Artifact

/-!
# Loading capture documents

The PyTorch and JAX captures write one JSON document per computation. Its `"artifact"` is the typed
artifact of format `torchlean.ir` (`TorchLean.IR.Artifact`: the program's steps, each with its
scalar and, at a constant, the bit representation of its tensor, and its outputs). `"arguments"` and
`"reference_outputs"` hold tensors by element type, shape and complete interchange words, and
`"frontend"` names the capture that wrote it. The words keep every bit of a value, so loading never
goes through JSON numbers.

`load` decodes the artifact and loads it under the reference runtime with no registered custom
operations or calls (`TorchLean.IR.Artifact.load`), for a program that runs on a given device, the
CPU by default, and `load_ok` proves that the program it returns passes `Program.check .reference`
and its payload passes `Payload.check`. Then `load` checks the document's `"declared_types"`, where
the PyTorch and JAX captures write one entry per value they typed: the step output holding it and
the element type and shape the capture recorded. `declaredTypes` reads the entries, and
`checkDeclared` requires the program's type at each listed output to have that element type and
shape, so a lowering that changes a listed value's type fails the load. Only the listed values are
checked, so an empty list passes. A document that names a `"frontend"` must have `"declared_types"`,
and one that names none and lacks it declares no types. `load_declared` proves that a loaded program
assigns every declared value its declared element type and shape.

`loadFlow` also reads an artifact with control flow (`TorchLean.IR.FlowArtifact`): it loads every
block and checks each declared value in the block its entry names, and an artifact without a flow
is the flow of its one block. `loadFlow_ok` proves the same two facts for every block.
`loadArguments` reads the arguments under a runtime, `loadValue` one tensor, and `words` gives the
element type, shape and words of a value back.
-/

@[expose] public section

namespace TorchLean.IR

open Lean
open FloatLib.Floats.Formats.BinaryInterchange

/-- One entry of a capture document's `"declared_types"`: the capture's internal node `node`, made
for the framework value `origin`, whose value block `block` of the artifact holds at the step output
`ref`, with the element type and shape that the capture recorded for it. -/
structure DeclaredType where
  /-- The capture's internal node. -/
  node : Nat
  /-- The block that holds the value, in the order of `Flow.blocks`: 0 in an artifact without a
  flow, whose program is its one block. -/
  block : Nat
  /-- The step output of the block that holds the node's value. -/
  ref : Ref
  /-- The framework operation or variable the node is made for. -/
  origin : String
  /-- The element type the capture recorded. -/
  dtype : DType
  /-- The shape the capture recorded. -/
  shape : Shape

/-- The entry of the JSON object with exactly the keys `node`, `ref` (`[step, output]`), `origin`,
`source`, `dtype` and `shape`, and optionally `block`, which both captures write where the artifact
has a flow. An entry without `block` names block 0, and the key is read on any document: on a flat
one only block 0, its one program, passes `checkDeclared`. `source` says where the capture took the
type from (both captures write `capture`: the framework's own metadata), and no check reads it. -/
def DeclaredType.ofJson (json : Json) : Except String DeclaredType := do
  let ctx := "declared_types"
  let keys := ["node", "ref", "origin", "source", "dtype", "shape"]
  let flow := (json.getObjVal? "block").toOption.isSome
  let o ← Json.exactObject ctx (if flow then "block" :: keys else keys) json
  pure { node := ← Json.natField ctx "node" o,
         block := ← if flow then Json.natField ctx "block" o else pure 0,
         ref := ← Ref.ofJson (← Json.field ctx "ref" o),
         origin := ← Json.string s!"{ctx}.origin" (← Json.field ctx "origin" o),
         dtype := ← DType.ofJson (← Json.field ctx "dtype" o),
         shape := ← Json.shapeField ctx "shape" o }

/-- The `"declared_types"` of a capture document. A document without them declares none if it
names no `"frontend"` (a raw IR document) and is rejected if it names one. -/
def declaredTypes (document : Json) : Except String (List DeclaredType) :=
  match document.getObjVal? "declared_types", document.getObjVal? "frontend" with
  | .ok json, _ => do pure (← (← Json.array "declared_types" json).mapM DeclaredType.ofJson).toList
  | .error _, .ok _ => throw "IR types: the capture declares no value types (declared_types)"
  | .error _, .error _ => pure []

/-- Whether the program assigns the value of `e` its declared type: the output `e.ref` exists, with
element type `e.dtype` and shape `e.shape`. -/
def Program.Declares (p : Program) (e : DeclaredType) : Prop :=
  ∃ t, p.typeBefore p.nodes.size e.ref = some t ∧ t.dtype? = some e.dtype ∧ t.port.shape = e.shape

/-- The check that the program assigns the value of `e` its declared type (`Program.Declares`). -/
def Program.checkType (p : Program) (e : DeclaredType) : Except String Unit :=
  match p.typeBefore p.nodes.size e.ref with
  | none => throw s!"IR types: node {e.node} ({e.origin}): no step output {e.ref.out} of \
      step {e.ref.node}"
  | some t =>
      if t.dtype? = some e.dtype ∧ t.port.shape = e.shape then pure ()
      else throw s!"IR types: node {e.node} ({e.origin}, step {e.ref.node} output {e.ref.out}): \
        the IR computes {t.describe}, the capture declares {e.dtype} {e.shape}"

/-- The check that the blocks `programs` assign every value of `declared` its declared type, each
in the block it names, first failure first. -/
def checkDeclared (programs : List Program) (declared : List DeclaredType) : Except String Unit :=
  declared.forM fun e => match programs[e.block]? with
    | some p => p.checkType e
    | none => throw s!"IR types: node {e.node} ({e.origin}): no block {e.block}"

/-- A passing `checkType` means the program assigns the value its declared type. -/
theorem Program.checkType_ok {p : Program} {e : DeclaredType} (h : p.checkType e = .ok ()) :
    p.Declares e := by
  unfold checkType at h
  split at h
  · cases h
  · rename_i t ht
    split at h
    · rename_i hd
      exact ⟨t, ht, hd⟩
    · cases h

/-- A passing `checkDeclared` means the block each declared value names assigns it its declared
type. -/
theorem checkDeclared_ok {programs : List Program} :
    ∀ {declared : List DeclaredType}, checkDeclared programs declared = .ok () →
      ∀ e ∈ declared, ∃ p, programs[e.block]? = some p ∧ p.Declares e
  | [], _, e, he => by cases he
  | d :: rest, h, e, he => by
      unfold checkDeclared at h
      simp only [List.forM] at h
      obtain ⟨⟨⟩, hd, h⟩ := Except.bind_eq_ok_iff.1 h
      rcases List.mem_cons.1 he with rfl | he
      · split at hd
        · rename_i p hp
          exact ⟨p, hp, Program.checkType_ok hd⟩
        · cases hd
      · exact checkDeclared_ok h e he

/-- The program and payload of a capture document's artifact under the reference runtime, with no
registered custom operations or calls, for a program that runs on `device`, once the program, its
one block, assigns every value of the document's `declaredTypes` its declared type
(`checkDeclared`). A document without an `"artifact"` field is rejected. -/
def load (document : Json) (device : Backend.Device := .cpu) :
    Except String (IR.Program × IR.Program.Payload .reference) := do
  let some artifact := (document.getObjVal? "artifact").toOption
    | throw "IR: the document has no artifact"
  let (p, P) ←
    (← IR.Artifact.ofJson artifact).load .reference ⟨fun _ => none, fun _ => none⟩ device
  checkDeclared [p] (← declaredTypes document)
  pure (p, P)

/-- A loaded document's artifact loads to its program and payload, and the program assigns every
value of the document's `declaredTypes` its declared type. -/
theorem load_eq_ok {document : Json} {device : Backend.Device} {p : IR.Program}
    {P : IR.Program.Payload .reference} (h : load document device = .ok (p, P)) :
    ∃ artifact a declared, document.getObjVal? "artifact" = .ok artifact ∧
      IR.Artifact.ofJson artifact = .ok a ∧
      a.load .reference ⟨fun _ => none, fun _ => none⟩ device = .ok (p, P) ∧
      declaredTypes document = .ok declared ∧ checkDeclared [p] declared = .ok () := by
  unfold load at h
  split at h
  · rename_i artifact hartifact
    obtain ⟨a, ha, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨⟨q, Q⟩, hl, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨declared, hd, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨⟨⟩, hc, h⟩ := Except.bind_eq_ok_iff.1 h
    cases h
    refine ⟨artifact, a, declared, ?_, ha, hl, hd, hc⟩
    cases hj : document.getObjVal? "artifact" <;> simp_all [Except.toOption]
  · cases h

/-- The program of a loaded document passes `Program.check .reference`, and its payload passes
`Payload.check`. -/
theorem load_ok {document : Json} {device : Backend.Device} {p : IR.Program}
    {P : IR.Program.Payload .reference} (h : load document device = .ok (p, P)) :
    p.check .reference = .ok () ∧ P.check p = .ok () := by
  obtain ⟨_, _, _, -, -, hl, -⟩ := load_eq_ok h
  exact (IR.Artifact.load_ok hl).2

/-- The program of a loaded document assigns every value of the document's `declaredTypes` its
declared element type and shape. -/
theorem load_declared {document : Json} {device : Backend.Device} {p : IR.Program}
    {P : IR.Program.Payload .reference} (h : load document device = .ok (p, P)) :
    ∃ declared, declaredTypes document = .ok declared ∧ ∀ e ∈ declared, p.Declares e := by
  obtain ⟨_, _, declared, -, -, -, hd, hc⟩ := load_eq_ok h
  refine ⟨declared, hd, fun e he => ?_⟩
  obtain ⟨q, hq, hd⟩ := checkDeclared_ok hc e he
  cases hb : e.block <;> simp_all

/-- The flow of a capture document's artifact under the reference runtime, with no registered
custom operations or calls, for a program that runs on `device`, and the fuel of its loops, once
its blocks assign every value of the document's `declaredTypes` its declared type, each in the block
it names (`checkDeclared`). An artifact without a `"flow"` field is the flow of its one program
(`load`), with fuel 0. -/
def loadFlow (document : Json) (device : Backend.Device := .cpu) :
    Except String (Flow (IR.Program × IR.Program.Payload .reference) × Nat) := do
  let some artifact := (document.getObjVal? "artifact").toOption
    | throw "IR: the document has no artifact"
  if (artifact.getObjVal? "flow").toOption.isNone then
    pure (.block (← load document device), 0)
  else
    let a ← FlowArtifact.ofJson artifact
    let flow ← a.load .reference ⟨fun _ => none, fun _ => none⟩ device
    checkDeclared (flow.blocks.map (·.1)) (← declaredTypes document)
    pure (flow, a.fuel)

/-- Each block of a loaded flow has a program that passes `Program.check .reference` and a payload
that passes `Payload.check`, and the block each value of the document's `declaredTypes` names
assigns it its declared element type and shape. -/
theorem loadFlow_ok {document : Json} {device : Backend.Device}
    {flow : Flow (IR.Program × IR.Program.Payload .reference)} {fuel : Nat}
    (h : loadFlow document device = .ok (flow, fuel)) :
    (∀ b ∈ flow.blocks, b.1.check .reference = .ok () ∧ b.2.check b.1 = .ok ()) ∧
      ∃ declared, declaredTypes document = .ok declared ∧
        ∀ e ∈ declared, ∃ p, (flow.blocks.map (·.1))[e.block]? = some p ∧ p.Declares e := by
  unfold loadFlow at h
  split at h
  · rename_i artifact _
    split at h
    · obtain ⟨⟨p, P⟩, hl, h⟩ := Except.bind_eq_ok_iff.1 h
      cases h
      obtain ⟨_, _, declared, -, -, -, hd, hc⟩ := load_eq_ok hl
      refine ⟨fun b hb => ?_, declared, hd, checkDeclared_ok hc⟩
      simp only [Flow.blocks, List.mem_singleton] at hb
      subst hb
      exact load_ok hl
    · obtain ⟨a, -, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨g, hg, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨declared, hd, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨⟨⟩, hc, h⟩ := Except.bind_eq_ok_iff.1 h
      cases h
      refine ⟨fun b hb => ?_, declared, hd, checkDeclared_ok hc⟩
      obtain ⟨_, -, -, hb⟩ := FlowArtifact.load_ok hg b hb
      exact hb
  · cases h

/-- A tensor under the runtime `R` from its declared element type, shape and complete interchange
words, decoded at the type of that element type and shape (`Program.PortType.decode`). -/
def loadValue (R : IR.Program.Machine) (value : Json) :
    Except String (IR.Program.Value R) := do
  let dtype ← DType.ofJson (← value.getObjVal? "dtype")
  let shape ← Json.shape "tensor.shape" (← value.getObjVal? "shape")
  let words ← Json.nats "tensor.bits" (← value.getObjVal? "bits")
  let some typed := IR.Program.PortType.ofDType? dtype shape
    | throw s!"IR import: no port carries {dtype}"
  pure ⟨typed, ← typed.decode R words⟩

/-- The arguments of a capture document under the runtime `R`, in their positional order. -/
def loadArguments (R : IR.Program.Machine) (document : Json) :
    Except String (Array (IR.Program.Value R)) := do
  (← (← document.getObjVal? "arguments").getArr?).mapM (loadValue R)

/-- The element type, shape and complete words of a value under the reference runtime: its
entries (`Program.Value.entries`) written by `Reference.write`, so a binary value keeps its
signed zeros and NaN payloads and an integer value its two's-complement words. -/
def Program.Value.words (v : IR.Program.Value .reference) :
    Except String (DType × Shape × Array Nat) := do
  let ⟨d, s, y⟩ ← v.entries
  let entries := @Tensor.toArray _
    (IR.Program.Machine.reference.entryStorage d) s y
  pure (d, s, ← entries.mapM fun x =>
    Reference.write d (cast (IR.Program.entry_reference d) x))

end TorchLean.IR
