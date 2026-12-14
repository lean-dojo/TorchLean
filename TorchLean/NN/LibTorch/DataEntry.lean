/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.OpKernel
public import TorchLean.Tensor.Op.Run

/-!
# The CUDA entries of data and the adapters of every entry

The entries of the CUDA table (`LibTorch.OpKernel.ofOp`, `TorchLean.NN.LibTorch.Kernel`) for data:
the comparisons, predicates and Boolean operators at the scalar element, which run on the device
and keep their output as a Boolean node of `1` and `0` whose parents are the operand nodes
(`booleanEntry`); the host entry of every other operator with only data ports (`dataOnly?`); and
the adapters `ofOp` passes every entry through: the device of its first parent (`onParentDevice`),
the nodes it reads at frozen, index, Boolean and integer ports as parents of its outputs, which
carry no gradient (`withReads`), and the entry of a data movement at Boolean elements from the
entry of its scalar form, run on Boolean nodes (`onBool`).
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch
namespace OpKernel

open Backend.LibTorch Coverage
open TorchLean.Tape (Node)

/-! ## Boolean entries

A comparison, predicate or Boolean operator at the scalar element runs on the device and appends its
Boolean output as a node holding `1` and `0` in its operands' dtype, whose parents are the operand
nodes and which carries no gradient, which a later `select`, `maskedSoftmax` or `cast .bool` reads
from the tape. A frozen operand at a node stays on the device. Host data is uploaded where it is
exact (`exactIn`): in the dtype of the node it is compared with, or in binary64, the node then read
in binary64, or in the session's dtype when no operand is a node, whose values the host data are.
So every comparison compares the values the rule compares. -/

/-- Whether every entry of `x` is a value of `dtype`, a NaN counting as one, so that uploading `x`
in `dtype` keeps its values; `false` at binary16, bfloat16 and an encoded format, which binary64
holds instead. -/
def exactIn {s : Shape} (dtype : DType) (x : Tensor Float s) : Bool :=
  match dtype with
  | .float64 => true
  | .float32 => Tensor.foldl (fun ok v => ok && (v.isNaN || v.toFloat32.toFloat == v)) true x
  | _ => false

/-- The host tensor `x` uploaded in `dtype`. -/
def upload {s : Shape} (x : Tensor Float s) (dtype : DType) : Buffer :=
  Buffer.ofFloatArray (x.to FloatArray) dtype

/-- A frozen operand's buffer of shape `s` on the device: a tape node's, or the host data
uploaded in `dtype`. A buffer of a configured format is an error. -/
def operand {s : Shape} (t : Tape SomeBuffer) (dtype : IO DType) :
    Port.FrozenArg (fun _ => Nat) (Tensor Float ·) s → IO (Result Buffer)
  | .ref id => pure do
    let b ← Tape.requireValue t id s
    if (Buffer.format? b).isSome then
      throw "autograd: cuda: comparisons run on binary16, bfloat16, binary32 and binary64 buffers"
    pure b
  | .data x => do pure (.ok (upload x (← dtype)))

/-- The two frozen operands of a comparison of shape `s` on the device, in one dtype that holds
both exactly: two nodes of one dtype as they are and of two dtypes in binary64, a node and host data
in the node's dtype when the data is exact there (`exactIn`) and in binary64 otherwise, and two host
tensors in the session's dtype `dtype`. -/
def operands {s : Shape} (t : Tape SomeBuffer) (dtype : IO DType)
    (a b : Port.FrozenArg (fun _ => Nat) (Tensor Float ·) s) : IO (Result (Buffer × Buffer)) := do
  let wide (x : Buffer) : Buffer := if x.dtype == .float64 then x else Buffer.cast x .float64
  match a, b with
  | .ref _, .ref _ => do
    let x ← operand t dtype a
    let y ← operand t dtype b
    pure do
      let x ← x
      let y ← y
      if x.dtype == y.dtype then pure (x, y) else pure (wide x, wide y)
  | .ref _, .data y => do
    let x ← operand t dtype a
    pure do
      let x ← x
      if exactIn x.dtype y then pure (x, upload y x.dtype) else pure (wide x, upload y .float64)
  | .data x, .ref _ => do
    let y ← operand t dtype b
    pure do
      let y ← y
      if exactIn y.dtype x then pure (upload x y.dtype, y) else pure (upload x .float64, wide y)
  | .data x, .data y => do
    let d ← dtype
    pure (.ok (upload x d, upload y d))

/-- The dtype of a Boolean operand's node, if it is one. -/
def maskDType {s : Shape} (t : Tape SomeBuffer) :
    Port.FrozenArg (fun _ => Nat) (Tensor Bool ·) s → Option DType
  | .ref id => (t.getValue? id).map (·.buffer.dtype)
  | .data _ => none

/-- The entry of a Boolean output of shape `s` on the device: `compute` reads the operands and
returns the buffer of `1` and `0`, which the entry appends as a Boolean data node under the node
label, whose parents are the operand nodes (`Node.data`, `Tape.Args.nodes`), and returns as the
output's node. -/
def booleanEntry {ins : List Port} {s : Shape} (label : String)
    (compute : Tape SomeBuffer → IO DType → Tape.Args (Tensor Float ·) ins → IO (Result Buffer)) :
    OpKernel ins [.bool s] where
  record t name dtype args := do
    match ← compute t dtype args with
    | .error message => pure (t, .error message)
    | .ok mask =>
      let (t, id) := t.addNode (Node.data { shape := s, buffer := mask, bool := true } (some name)
        (Tape.Args.nodes ins args).toArray)
      pure (t, .ok (.ref id, ()))
  contract? := some <| forwardOnlyContract label (forwardOnly "TorchLeanTest.CUDA.TapeData")
    s!"`{label}` on the device as 1 and 0 in its operands' dtype, kept as a node of the tape."

/-- A comparison of two frozen operands on the device (`operands`), `1` where `f` holds. -/
def compare {s : Shape} (label : String) (f : Buffer → Buffer → Buffer) :
    OpKernel [.frozen s, .frozen s] [.bool s] :=
  booleanEntry label fun t dtype (a, b, ()) => do
    pure ((fun (x, y) => f x y) <$> (← operands t dtype a b))

/-- A predicate of one frozen operand on the device, `1` where `f` holds. -/
def classify {s : Shape} (label : String) (f : Buffer → Buffer) :
    OpKernel [.frozen s] [.bool s] :=
  booleanEntry label fun t dtype (a, ()) => do pure (f <$> (← operand t dtype a))

/-- The negation of a Boolean operand on the device: `1` where it is `0`. -/
def logicalNot {s : Shape} : OpKernel [.bool s] [.bool s] :=
  booleanEntry "logical_not" fun t dtype (a, ()) => do
    let d ← match maskDType t a with
      | some d => pure d
      | none => dtype
    pure do
      let (x, _) ← Tape.requireMask t a d
      pure (Buffer.eq x (Buffer.zerosLike x))

/-- A Boolean operator of two Boolean operands on the device, in the dtype of a node among them
(else the session's), by `f` on their buffers of `1` and `0`: the product for `and`, the maximum
for `or`, `ne` for `xor`. -/
def logical {s : Shape} (label : String) (f : Buffer → Buffer → Buffer) :
    OpKernel [.bool s, .bool s] [.bool s] :=
  booleanEntry label fun t dtype (a, b, ()) => do
    let d ← match maskDType t a, maskDType t b with
      | some d, _ | none, some d => pure d
      | none, none => dtype
    pure do
      let (x, _) ← Tape.requireMask t a d
      let (y, _) ← Tape.requireMask t b d
      pure (f x y)

/-- Whether a port holds data that the tape does not differentiate: a frozen, index, Boolean or
integer port, not a value or detached one. -/
def isDataPort : Port → Bool
  | ⟨.value, _⟩ | ⟨.detached, _⟩ => false
  | _ => true

/-- The Boolean node `id` read back to the host at shape `s`: every nonzero entry `true`. A node
that does not hold Boolean data is an error (`Tape.requireBool`). -/
def readMask (t : Tape SomeBuffer) (id : Nat) (s : Shape) :
    ExceptT String IO (Tensor Bool s) := do
  discard <| ExceptT.mk (pure (Tape.requireBool t id s))
  Tensor.map (· != 0.0) <$> Tape.readFloat t id s

/-- The parents of a data-only operator as its input values, on the host: each frozen, index,
Boolean or integer port's host data, a frozen node read back as `Float` (`Tape.readFloat`) and a
Boolean node as Booleans. A value or detached port is an error, which `dataOnly?` excludes, and so
is an index or integer node, which this tape does not hold (`Tape.hostData`). -/
def dataValues (t : Tape SomeBuffer) (name : String) : (ps : List Port) →
    Tape.Args (Tensor Float ·) ps → ExceptT String IO (Port.Values Float ps) :=
  List.TProd.mapM fun
    | ⟨.value, _⟩, _ | ⟨.detached, _⟩, _ =>
        throw s!"torch: cuda: `{name}` reads a tape node, which a data-only entry cannot"
    | ⟨.frozen, _⟩, .data x => pure x
    | ⟨.frozen, s⟩, .ref id => Tape.readFloat t id s
    | ⟨.bool, _⟩, .data x => pure x
    | ⟨.bool, s⟩, .ref id => readMask t id s
    | ⟨.index _, _⟩, x => ExceptT.mk (pure (Tape.hostData name x))
    | ⟨.integer _ _, _⟩, x => ExceptT.mk (pure (Tape.hostData name x))

/-- The output values of a data-only operator as its outputs: the host data of each index,
Boolean or integer port. A value output is an error, which `dataOnly?` excludes. -/
def dataOuts (name : String) : (ps : List Port) → Port.Values Float ps →
    Result (Tape.Outs ps) :=
  List.TProd.mapM fun
    | ⟨.value, _⟩, _ => throw s!"torch: cuda: `{name}` has a value output, which needs a node"
    | ⟨.frozen, _⟩, _ | ⟨.detached, _⟩, _ => pure ()
    | ⟨.index _, _⟩, x => pure (.data x)
    | ⟨.bool, _⟩, x => pure (.data x)
    | ⟨.integer _ _, _⟩, x => pure (.data x)

/-- The entry of an operator whose inputs and outputs are all data (`isDataPort`) and that has no
device entry: the integer and bitwise operators, `argmax`, `argmin`, the index codecs, the
comparisons of integer words, the data movements of words and those of Booleans whose scalar form
has no entry (`pad`, `sort`, a replacing `scatter`), and every other operator of
the table with only frozen, index, Boolean or integer ports and no entry of its own. Such an
operator has nothing to differentiate. Its inputs are read to the host (`dataValues`: a frozen or
Boolean node is downloaded), the entry computes its outputs there with the operator's own rule over
`Float` (`Op.checkedRule`, then the rule's checked node), the program `Op.invoke` runs, and returns
them as host data, since index and integer data have no device form on this tape. A session of
binary16, bfloat16, binary32 or binary64 hands its frozen entries over as the binary64 values they
are, so a comparison or predicate gives the result of the session's scalar. `none` for an operator
with a value or detached port. -/
def dataOnly? {ins outs : List Port} (op : Op ins outs) : Option (OpKernel ins outs) :=
  if ins.all isDataPort && outs.all isDataPort then some
    { record := fun t name _ args => do
        let values ← (dataValues t name ins args).run
        pure (t, do
          let rule ← op.checkedRule (α := Float) s!"op: {name} has no rule for binary64"
          let prepared ← rule.check (← values) (Port.Flags.all ins)
          dataOuts name outs prepared.value)
      contract? := some <| forwardOnlyContract "data_only"
        (forwardOnly "TorchLeanTest.CUDA.DataOnly")
        ("An operator with only frozen, index, Boolean or integer ports and no device entry: " ++
          "computed on the host by the operator's reference rule over binary64, from the inputs " ++
          "read to the host; the outputs are host data.") }
  else none

/-- `k`, recording with the device of its first tape node among its arguments selected, so the
constants and uploads it makes sit on the device of the buffers it reads. With that device already
selected (`LibTorch.currentDevice`) it records as `k` does. A selection that fails returns the
tape it was given with the error, and a restoration of the previous selection that fails returns
`k`'s tape with the error, so the entry throws no exception. -/
def onParentDevice {ins outs : List Port} (k : OpKernel ins outs) : OpKernel ins outs :=
  { k with
    record := fun t name dtype args => do
      let some value := (Tape.Args.nodes ins args).findSome? t.getValue? |
        k.record t name dtype args
      let device := value.buffer.device
      if (← LibTorch.currentDevice) == device then k.record t name dtype args else
      match ← (LibTorch.setThreadDevice (device + 1)).toBaseIO with
      | .error e => pure (t, .error (toString e))
      | .ok previous =>
        let (t, result) ← k.record t name dtype args
        match ← (LibTorch.setThreadDevice previous).toBaseIO with
        | .ok _ => pure (t, result)
        | .error e => pure (t, .error (toString e)) }

/-- The nodes among the outputs: the node of each value output, and of each index, Boolean or
integer output kept on the tape. -/
def outputNodes : (ps : List Port) → Tape.Outs ps → List Nat
  | [], () => []
  | ⟨.value, _⟩ :: ps, (id, xs) => id :: outputNodes ps xs
  | ⟨.frozen, _⟩ :: ps, (_, xs) | ⟨.detached, _⟩ :: ps, (_, xs) => outputNodes ps xs
  | ⟨.index _, _⟩ :: ps, (x, xs) | ⟨.bool, _⟩ :: ps, (x, xs) | ⟨.integer _ _, _⟩ :: ps, (x, xs) =>
      (Port.FrozenArg.ref? (fun i => i) x).toList ++ outputNodes ps xs

/-- `t` with the parents `reads` added to node `id` after its own, each that it does not list. -/
def addReads (t : Tape SomeBuffer) (id : Nat) (reads : List Nat) : Tape SomeBuffer :=
  { nodes := t.nodes.modify id fun n =>
      { n with
        parents := reads.foldl (fun ps r => if ps.contains r then ps else ps.push r) n.parents } }

/-- `k`, with the nodes its arguments name at frozen, index, Boolean and integer ports
(`Tape.Args.reads`) added to the parents of every node it appends among its outputs, after their
own parents: the tape records that the output depends on the data it reads, as the IR recorder
does. These parents carry no gradient: a node's pullback names positions of the parents it was
built with, and `Tape.node` keeps only the contributions of its own flagged positions, so the
sweeps send nothing along them. -/
def withReads {ins outs : List Port} (k : OpKernel ins outs) : OpKernel ins outs :=
  { k with
    record := fun t name dtype args => do
      let size := t.size
      let (t, result) ← k.record t name dtype args
      match result, Tape.Args.reads ins args with
      | .ok outputs, reads@(_ :: _) =>
        pure ((outputNodes outs outputs).foldl
          (fun t id => if size ≤ id then addReads t id reads else t) t, .ok outputs)
      | result, _ => pure (t, result) }

/-- The Boolean node of the Boolean argument `x` of shape `s` in `dtype`, appended where needed: a
Boolean node in `dtype` as it is, one in another dtype cast into a new Boolean node with it as its
parent, and host data uploaded through the device cache of masks into a new Boolean node that the
cache owns. -/
def boolNode {s : Shape} (t : Tape SomeBuffer) (name : String) (dtype : DType)
    (x : Port.FrozenArg (fun _ => Nat) (Tensor Bool ·) s) : Result (Tape SomeBuffer × Nat) :=
  match x with
  | .ref id => do
    let b ← Tape.requireBool t id s
    if b.dtype == dtype then pure (t, id) else
      pure (t.addNode (Node.data { shape := s, buffer := Buffer.cast b dtype, bool := true }
        (some name) #[id]))
  | .data m =>
    pure (t.addNode { Node.data { shape := s, buffer := uploadMask m dtype, bool := true }
      (some name) #[] with ownsValue := false })

/-- The arguments at Booleans as the arguments of the scalar form: at a Boolean port that is a
value or detached port of the scalar form, its Boolean node in `dtype` (`boolNode`), at one that is
a frozen port the node or the host mask as `1` and `0`, and at an index, Boolean or integer port
the argument itself. -/
def scalarArgs (name : String) (dtype : DType) : (ps : List Port) →
    Tape SomeBuffer → Tape.Args (Tensor Float ·) (ps.map Port.atBool) →
    Result (Tape SomeBuffer × Tape.Args (Tensor Float ·) ps)
  | [], t, () => pure (t, ())
  | ⟨.value, s⟩ :: ps, t, (x, xs) | ⟨.detached, s⟩ :: ps, t, (x, xs) => do
    let (t, id) ← boolNode (s := s) t name dtype x
    let (t, xs) ← scalarArgs name dtype ps t xs
    pure (t, (id, xs))
  | ⟨.frozen, s⟩ :: ps, t, (x, xs) => do
    let x ← match x with
      | .ref id => Tape.requireBool t id s *> pure (.ref id)
      | .data m => pure (.data (Tensor.map (fun b => if b then 1.0 else 0.0) m))
    let (t, xs) ← scalarArgs name dtype ps t xs
    pure (t, (x, xs))
  | ⟨.index _, _⟩ :: ps, t, (x, xs) | ⟨.bool, _⟩ :: ps, t, (x, xs)
  | ⟨.integer _ _, _⟩ :: ps, t, (x, xs) => do
    let (t, xs) ← scalarArgs name dtype ps t xs
    pure (t, (x, xs))

/-- The dtype of the first Boolean node among the arguments at Booleans whose scalar form reads a
scalar there, if there is one. -/
def boolDType (t : Tape SomeBuffer) : (ps : List Port) →
    Tape.Args (Tensor Float ·) (ps.map Port.atBool) → Option DType
  | [], () => none
  | ⟨.scalar _, _⟩ :: ps, (x, xs) =>
    (Port.FrozenArg.ref? id x).bind (fun id => (t.getValue? id).map (·.buffer.dtype)) <|>
      boolDType t ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) | ⟨.bool, _⟩ :: ps, (_, xs) | ⟨.integer _ _, _⟩ :: ps, (_, xs) =>
    boolDType t ps xs

/-- `t` with node `id` marked as Boolean data, without a gradient. -/
def markBool (t : Tape SomeBuffer) (id : Nat) : Tape SomeBuffer :=
  { nodes := t.nodes.modify id fun n =>
      { n with value := { n.value with bool := true }, requiresGrad := false } }

/-- The outputs of the scalar form as the outputs at Booleans: the node of each value output
marked as Boolean data (`markBool`) at its Boolean port, and every index, Boolean or integer output
as it is. The table has no operator with a frozen or detached output. -/
def boolOuts : (ps : List Port) → Tape SomeBuffer → Tape.Outs ps →
    Result (Tape SomeBuffer × Tape.Outs (ps.map Port.atBool))
  | [], t, () => pure (t, ())
  | ⟨.value, _⟩ :: ps, t, (id, xs) => do
    let (t, xs) ← boolOuts ps (markBool t id) xs
    pure (t, (.ref id, xs))
  | ⟨.frozen, _⟩ :: _, _, _ | ⟨.detached, _⟩ :: _, _, _ =>
    throw "autograd: cuda: a frozen or detached output has no Boolean form"
  | ⟨.index _, _⟩ :: ps, t, (x, xs) | ⟨.bool, _⟩ :: ps, t, (x, xs)
  | ⟨.integer _ _, _⟩ :: ps, t, (x, xs) => do
    let (t, xs) ← boolOuts ps t xs
    pure (t, (x, xs))

/-- The entry of a data movement at Boolean elements from the entry `k` of its scalar form
(`Op.scalarForm?`): a Boolean node is a buffer of `1` and `0` that a movement of the scalar moves
exactly, so `k` runs on the Boolean nodes of the arguments (`scalarArgs`, in the dtype of the
first Boolean node, else the session's) and its value outputs are the Boolean outputs
(`boolOuts`). Nothing leaves the device; a host mask is uploaded through the device cache of masks.
A failure returns the tape it was given. -/
def onBool {ins outs : List Port} (k : OpKernel ins outs) :
    OpKernel (ins.map Port.atBool) (outs.map Port.atBool) where
  record t name dtype args := do
    let size := t.size
    let d ← match boolDType t ins args with
      | some d => pure d
      | none => dtype
    match scalarArgs name d ins t args with
    | .error message => pure (t, .error message)
    | .ok (t, scalar) =>
      let (t, result) ← k.record t name dtype scalar
      pure <| match result >>= boolOuts outs t with
        | .ok (t, outputs) => (t, .ok outputs)
        | .error message => ({ nodes := t.nodes.shrink size }, .error message)
  contract? := k.contract?.map fun c =>
    forwardOnlyContract (c.name ++ "_bool") (forwardOnly "TorchLeanTest.CUDA.TapeData")
      s!"`{c.name}` at Boolean elements: the scalar entry on buffers of 1 and 0, the output kept \
        as a Boolean node of the tape."

end OpKernel
end LibTorch
end TorchLean
