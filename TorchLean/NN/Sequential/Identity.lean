/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint.Encoding
public import TorchLean.NN.Sequential

/-!
# The identity of a model

`nn.Sequential.identity model` is a textual fingerprint of the computation `model` performs: its
input and output shapes and the roles of its state, then the operations of its forward pass in
training mode and in evaluation mode, one line per operation in the order the forward pass issues
them. A run checkpoint stores and compares it (`Trainer.RunCheckpoint.settings`), so a run resumes
only on a model whose forward pass issues the same operations as the model it was saved with.

The text comes from running the forward pass in a scalar type `α` under the interpreter
`Identity.M`, which performs no arithmetic and writes one line per call; a run checkpoint uses the
scalar type of the run. Values are named by position: the state tensors first, then the input, then
the outputs of the operations. A line holds the operator's wire tag and a hash of its fields
(`Op.encode`, without the format version), the seed of a random operator, and the arguments: a value
by its position, a constant by its shape and a hash of the checkpoint encodings of its entries in
`α` (`Checkpoint.Encoding.encode`), and other fixed port data by its shape and a hash of its entries
(`Identity.entriesHash`). Two models with the same state layout that differ in an activation, an
attribute, the wiring of their operations or a constant such as a dropout rate or an epsilon
therefore have different identities. Constants are compared after conversion to `α`: two epsilons
that round to the same binary32 value give the same identity in binary32, where the two models also
compute the same results.

Some differences do not show in the identity. A buffer update (`nn.BufferEffect.afterForward`) is
recorded by the positions it reads and the roles of the state, not by its computation. A pure map
of an operation's data output (`Ops.mapData`) is recorded only as a map of that position. A custom
operator (`Op.custom`) is recorded by its name, not by its rule. The values of the state are not
part of the identity: a run checkpoint saves and restores them, so a constant kept in the state,
such as BatchNorm's momentum, takes its saved value after a load. A model whose forward pass
inspects a scalar (`Ops.observe`) has no identity, and `identity` returns an error for it.

`nn.Model.identity` is the same fingerprint of any `nn.Model`, such as a model of token ids
(`nn.IndexedModel`): its data inputs enter as the text `data #k`, so the identity does not depend
on their values.
-/

@[expose] public section

namespace TorchLean.nn

namespace Identity

open TorchLean.Tensor

/-- Data during a rendered forward pass: a tensor that the model supplies as fixed data, or the
text that names a computed tensor, a data output of an operation or a pure map of one. -/
inductive Data (β : Type) [Storage β] (s : Shape) where
  /-- A tensor that the model supplies as fixed data. -/
  | known (t : Tensor β s)
  /-- A computed tensor, by its text. -/
  | computed (text : String)

/-- The lines written so far and the next position. -/
structure State where
  /-- The lines, in order. -/
  lines : Array String
  /-- The position of the next value. -/
  next : Nat

/-- The interpreter of a rendered forward. -/
abbrev M : Type → Type := StateT State (Except String)

/-- A hash of the entries of `t` under `word`, in row-major order. -/
def entriesHash {β : Type} [Storage β] {s : Shape} (word : β → UInt64) (t : Tensor β s) :
    UInt64 :=
  t.toArray.foldl (fun h x => mixHash h (word x)) (hash s)

/-- The text of data whose entries `word` encodes. -/
def Data.render {β : Type} [Storage β] {s : Shape} (word : β → UInt64) : Data β s → String
  | .known t => s!"{s} {entriesHash word t}"
  | .computed text => text

/-- The hash word of an entry of the scalar `α`: the low 64 bits of its checkpoint word
(`Checkpoint.Encoding.encode`), with each further 64 bits mixed in where the word is wider, so the
word of a `Float` is its `Float.toBits`. -/
def word {α : Type} [Checkpoint.Encoding α] (x : α) : UInt64 :=
  let bits := Checkpoint.Encoding.encode x
  (List.range ((Checkpoint.Encoding.width (α := α) - 1) / 64)).foldl
    (fun h i => mixHash h (bits >>> (64 * (i + 1))).toUInt64) bits.toUInt64

/-- The text of one argument: a value by its position, and fixed data by its shape and the hash of
its entries, an entry of the scalar `α` hashed by its `word`. -/
def slot {α : Type} [Storage α] [Checkpoint.Encoding α] : (p : Port) →
    Port.Slot (fun _ => Nat) (Port.FrozenArg (fun _ => Nat) (Data α)) (fun _ => Nat) Data p →
    String
  | ⟨.value, _⟩, n => s!"#{n}"
  | ⟨.frozen, _⟩, .ref n => s!"#{n}"
  | ⟨.frozen, _⟩, .data d => d.render word
  | ⟨.detached, _⟩, n => s!"#{n}"
  | ⟨.index bounds, _⟩, d => d.render fun i => hash (Port.IndexTuple.components bounds i)
  | ⟨.bool, _⟩, d => d.render fun b => if b then 1 else 0
  | ⟨.integer _ _, _⟩, d => d.render fun v => hash v.toNat

/-- The outputs at the positions from `base` on, a value as its position and data as its text. -/
def outputs (base : Nat) : (outs : List Port) → Port.Outs (fun _ => Nat) outs Data
  | [] => ()
  | ⟨.value, _⟩ :: outs => (base, outputs (base + 1) outs)
  | ⟨.frozen, _⟩ :: outs => ((), outputs (base + 1) outs)
  | ⟨.detached, _⟩ :: outs => ((), outputs (base + 1) outs)
  | ⟨.index _, _⟩ :: outs => (.computed s!"#{base}", outputs (base + 1) outs)
  | ⟨.bool, _⟩ :: outs => (.computed s!"#{base}", outputs (base + 1) outs)
  | ⟨.integer _ _, _⟩ :: outs => (.computed s!"#{base}", outputs (base + 1) outs)

/-- Write `line` for a call with `count` outputs and return the position of the first. -/
def emit (line : String) (count : Nat) : M Nat :=
  modifyGet fun st => (st.next, { lines := st.lines.push line, next := st.next + count })

/-- The text of an operator: its tag and fields, without the format version. -/
def operator {ins outs : List Port} (op : Op ins outs) : String :=
  let record := Op.encode ⟨ins, outs, op⟩
  s!"{record.tag} {hash record.fields}"

/-- The interpreter of a forward rendered in the scalar `α`, an entry by its `word`. -/
instance {α : Type} [Storage α] [Context α] [Checkpoint.Encoding α] : Ops M α where
  Ref := fun _ => Nat
  DataRef := Data
  dataConst := .known
  mapData := fun f d => match d with
    | .known t => .known (f t)
    | .computed text => .computed s!"map {text}"
  updateBuffers? := some fun roles ps x _ => do
    let roles := (Pack.toArray roles).map reprStr
    discard <| emit s!"update {roles} {Pack.toArray (β := Nat) ps} #{x}" 0
  const := fun {s} t => emit s!"const {s} {entriesHash word t}" 1
  observe := fun _ => throw "nn.Sequential.identity: the model inspects a scalar"
  applyAll := fun {ins outs} op _ args => do
    let base ← emit s!"{operator op} {List.TProd.toList slot ins args}" outs.length
    pure (outputs base outs)
  applyRandom := fun {ins _} op seed args => do
    emit s!"{operator (op.at 0)} seed {seed} {List.TProd.toList slot ins args}" 1
  fail := fun message => throw message

/-- The positions from `k` on, one per shape. -/
def positions : (ss : List Shape) → Nat → Pack (fun _ => Nat) ss
  | [], _ => .nil
  | _ :: ss, k => .cons k (positions ss (k + 1))

end Identity

namespace Sequential

/-- The lines of the forward of `model` in `mode` in the scalar `α` under `Identity.M`, with the
position of its output last. -/
def identityLines {σ τ : Shape} (model : Sequential σ τ) (mode : Mode) (α : Type := Float)
    [Storage α] [Context α] [Checkpoint.Encoding α] : Except String (Array String) := do
  let n := (stateShapes model).length
  let run := forwardState model (α := α) (m := Identity.M) mode
    (Identity.positions (stateShapes model) 0) n
  let (out, st) ← run.run { lines := #[], next := n + 1 }
  pure (st.lines.push s!"out #{Nat.repr out}")

/-- The identity of `model` in the scalar `α`: the roles of its state and the lines of its forward
in training and in evaluation mode (`Identity`), or an error when its forward inspects a scalar. -/
def identity {σ τ : Shape} (model : Sequential σ τ) (α : Type := Float) [Storage α] [Context α]
    [Checkpoint.Encoding α] : Except String String := do
  let roles := (Pack.toArray (roles model)).map reprStr
  let train ← identityLines model .train α
  let eval ← identityLines model .eval α
  pure <| "\n".intercalate
    ([s!"{σ} → {τ} {roles}", "train"] ++ train.toList ++ ["eval"] ++ eval.toList)

end Sequential

namespace Model

/-- The data inputs of a rendered forward, each the text `data #k` from the position `k` on. -/
def dataInputs {β : Type} [Storage β] : (ss : List Shape) → Nat → Pack (Identity.Data β) ss
  | [], _ => .nil
  | _ :: ss, k => .cons (.computed s!"data #{k}") (dataInputs ss (k + 1))

/-- The lines of the forward of `model` in `mode` in the scalar `α` under `Identity.M`, with the
position of its output last: the state at the positions from `0`, then the value inputs, and the
data inputs named `data #k` in order. -/
def identityLines {ins dataIns : List Shape} {β : Type} [Storage β] {τ : Shape}
    (model : Model ins dataIns β τ) (mode : Mode) (α : Type := Float)
    [Storage α] [Context α] [Checkpoint.Encoding α] : Except String (Array String) := do
  let n := (model.stateShapes ++ ins).length
  let run := CurriedRef.uncurry (Ref := fun s => Ops.DataRef (m := Identity.M) (α := α) β s)
    (ss := dataIns)
    (CurriedRef.uncurry (Ref := Ops.Ref (m := Identity.M) (α := α)) (ss := model.stateShapes ++ ins)
      (model.forward mode (α := α) (m := Identity.M))
      (Identity.positions (model.stateShapes ++ ins) 0))
    (dataInputs dataIns 0)
  let (out, st) ← run.run { lines := #[], next := n }
  pure (st.lines.push s!"out #{Nat.repr out}")

/-- The identity of `model` in the scalar `α`: its kind, input and output shapes, the roles of its
state and the lines of its forward in training and in evaluation mode (`identityLines`), or an
error when its forward inspects a scalar. For a sequential model the trainer uses
`nn.Sequential.identity`, whose lines are the same and whose first line names only its shapes. -/
def identity {ins dataIns : List Shape} {β : Type} [Storage β] {τ : Shape}
    (model : Model ins dataIns β τ) (α : Type := Float) [Storage α] [Context α]
    [Checkpoint.Encoding α] : Except String String := do
  let roles := (Pack.toArray model.roles).map reprStr
  let train ← model.identityLines .train α
  let eval ← model.identityLines .eval α
  pure <| "\n".intercalate
    ([s!"{model.kind} {ins} {dataIns} → {τ} {roles}", "train"] ++ train.toList ++ ["eval"] ++
      eval.toList)

end Model

end TorchLean.nn
