/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.TensorPack
public import TorchLean.NN.IR.DType
public import TorchLean.NN.Checkpoint.Encoding
public import TorchLean.NN.Json
public import TorchLean.Tensor.Constructors
import all Lean.Data.Json.Basic
import TorchLean.Tensor.Rep.Traversal.Sequence

/-!
# PyTorch state dicts

A PyTorch `state_dict` is read and written against a signature, a list of
`TorchLean.PyTorch.StateEntry`: the key of a parameter or buffer in PyTorch, such as `fc1.weight`,
its shape, and its scalar type with its checkpoint encoding, which fixes the bit representation.
The entries of one signature can have different scalar types, as the float32 weights and the int64
`num_batches_tracked` of a batch norm do. `TorchLean.PyTorch.readState signature document` reads a
document into `State signature`, one tensor per entry, and `writeState signature s` writes the
document that `python/torchlean/state.py` writes from `module.state_dict()`:

```
{"format": "torchlean.state",
 "entries": {"fc.bias": {"dtype": "float32", "shape": [2], "words": [1065353216, 2147483648]},
   "bn.num_batches_tracked": {"dtype": "int64", "shape": [], "words": [3]}}}
```

Here `1065353216` is the binary32 word of `1.0` and `2147483648` the word of `-0.0`. Both reject a
signature that repeats a name, since one JSON object cannot hold a key twice.

The words are the unsigned words of each entry's `Checkpoint.Encoding` in row-major order, so
negative zeros, subnormals and every NaN payload that the scalar type represents survive the round
trip unchanged.
The dtype is PyTorch's name: `float16`, `bfloat16`, `float32` and `float64` for binary16, bfloat16,
binary32 and binary64 words, `bool` for Booleans, `int8` to `int64` and `uint8` to `uint64` for the
words of `Checkpoint.Encoding.integer`, and the encoding's format tag for any other scalar type.
Reading never converts a dtype, whereas PyTorch's `load_state_dict` copies each tensor into the
dtype of the module. Missing keys, unexpected keys and shape mismatches are reported with the
messages of `load_state_dict`, and a dtype mismatch in the form of its size-mismatch message.

`loadStateDict shapes names document` and `stateDict names s` are the reader and the writer at
`uniformSignature α names shapes`, one scalar type `α` for every tensor, with the state a
`TensorPack α shapes` whose tensor `i` is named `names[i]`.

The main declarations are `StateEntry`, `readState`, `writeState`, `loadStateDict`, `stateDict` and
`dtype`, with the round trips `readState_writeState` and `loadStateDict_stateDict`, for encodings
whose decoders invert their encoders, and `loadStateDict_stateDict_scalar` for every
`TorchLean.Kernel.Scalar`.
-/

public section

namespace TorchLean
namespace PyTorch

open Lean

/-- The format name of a state document, `torchlean.state`. -/
def stateFormat : String := "torchlean.state"

/-- The dtype name of the words of `α`: `float64` for `Float` and FloatLib's `Binary64`, `float32`
for `Float32` and `Binary32`, `float16` for `Binary16`, `bfloat16` for `BFloat16`, `bool` for
`Bool` and `int8` to `int64` and `uint8` to `uint64` for `Checkpoint.Encoding.integer`, recognized
by their encoding's format tag, and that tag for every other `α`. No theorem states these
names. -/
def dtype (α : Type) [Checkpoint.Encoding α] : String :=
  let tag := Checkpoint.Encoding.format (α := α)
  let integers : List (String × IR.DType) := [8, 16, 32, 64].flatMap fun width =>
    [true, false].map fun signed =>
      (@Checkpoint.Encoding.format _ (Checkpoint.Encoding.integer signed width),
        .integer signed (some width))
  let named : List (String × IR.DType) :=
    [(Checkpoint.Encoding.format (α := Float), .float64),
      (Checkpoint.Encoding.format (α := Float32), .float32),
      (Checkpoint.Encoding.format (α := FloatLib.Floats.Binary16), .float16),
      (Checkpoint.Encoding.format (α := FloatLib.Floats.BFloat16), .bfloat16),
      (Checkpoint.Encoding.format (α := FloatLib.Floats.Binary32), .float32),
      (Checkpoint.Encoding.format (α := FloatLib.Floats.Binary64), .float64),
      (Checkpoint.Encoding.format (α := Bool), .bool)] ++ integers
  match List.lookup tag named with
  | some name => name.describe
  | none => tag

/-- One entry of a state signature: the key of a tensor in the `state_dict`, its shape and its
scalar type, with the storage of its tensors and its checkpoint encoding, which also determines
its dtype name. An int64 entry is
`{ name, shape, scalar := BitVec 64, encoding := .integer true 64 }`. -/
structure StateEntry where
  /-- The key of the entry, such as `fc1.weight`. -/
  name : String
  /-- The shape of the tensor. -/
  shape : Shape
  /-- The scalar type of the tensor. -/
  scalar : Type
  /-- The storage of the tensor. -/
  [storage : Storage scalar]
  /-- The encoding of the tensor's elements as words. -/
  [encoding : Checkpoint.Encoding scalar]

attribute [local instance] StateEntry.storage StateEntry.encoding

/-- The tensors of a signature, tensor `i` of the shape and scalar type of entry `i`. -/
@[expose] def State : List StateEntry → Type
  | [] => PUnit
  | entry :: signature => Tensor entry.scalar entry.shape × State signature

/-- Every word of the entry's encoding decodes to the scalar it encodes. -/
def StateEntry.Exact (entry : StateEntry) : Prop :=
  ∀ x : entry.scalar, Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) =
    (.ok x : Except String entry.scalar)

/-- An entry of custom-computation scalars (`Kernel.Scalar`) is `Exact`. -/
theorem StateEntry.exact_scalar {β : Type} [Storage β] [Kernel.Scalar β] (name : String)
    (shape : Shape) : (⟨name, shape, β⟩ : StateEntry).Exact :=
  fun x => Checkpoint.Encoding.decode_encode_scalar x

/-- An entry of integer words is `Exact`. -/
theorem StateEntry.exact_integer (name : String) (shape : Shape) (signed : Bool) (width : Nat) :
    ({ name, shape, scalar := BitVec width, encoding := .integer signed width } :
      StateEntry).Exact :=
  fun x => Checkpoint.Encoding.decode_encode_integer signed x

/-- An entry of Booleans is `Exact`. -/
theorem StateEntry.exact_bool (name : String) (shape : Shape) :
    (⟨name, shape, Bool⟩ : StateEntry).Exact :=
  fun x => Checkpoint.Encoding.decode_encode_bool x

/-- The signature of `names` and `shapes` at one scalar type `α`: entry `i` is named `names[i]`
and has the shape `shapes[i]`. It stops at the shorter list. -/
@[expose] def uniformSignature (α : Type) [Storage α] [Checkpoint.Encoding α] :
    List String → List Shape → List StateEntry
  | name :: names, shape :: shapes => ⟨name, shape, α⟩ :: uniformSignature α names shapes
  | _, _ => []

variable {α : Type} [Storage α] [Checkpoint.Encoding α]

/-- The entry of one tensor: its dtype, its shape and its words in row-major order. -/
private def entryJson {shape : Shape} (tensor : Tensor α shape) : Json :=
  Json.mkObj [("dtype", Json.str (dtype α)), ("shape", toJson shape),
    ("words", toJson ((Tensor.to tensor (List α)).map
      Checkpoint.Encoding.encode))]

/-- The entries of a state, tensor `i` named by entry `i` of the signature. -/
private def entryList : (signature : List StateEntry) → State signature → List (String × Json)
  | [], _ => []
  | entry :: signature, (first, rest) => (entry.name, entryJson first) :: entryList signature rest

/-- The document of a state. -/
private def stateJson (signature : List StateEntry) (s : State signature) : Json :=
  Json.mkObj [("format", Json.str stateFormat),
    ("entries", Json.mkObj (entryList signature s))]

/-- The names in double quotes, separated by commas. -/
private def quoted (names : List String) : String :=
  ", ".intercalate (names.map fun name => s!"\"{name}\"")

/-- The names that `names` holds more than once, each once. -/
private def repeated (names : List String) : List String :=
  (names.filter fun name => names.count name > 1).eraseDups

/-- The state dict of `s` as `python/torchlean/state.py` writes it, or, when the signature repeats
a name, the error that `readState` reports for that name. `readState_writeState` reads it back. -/
def writeState (signature : List StateEntry) (s : State signature) : Except String Json :=
  let names := signature.map StateEntry.name
  if names.Nodup then .ok (stateJson signature s)
  else throw s!"PyTorch state: Repeated key(s) for state_dict: {quoted (repeated names)}."

/-- The error of `Json.exactObject context keys json` when `json` is an object, in the form
of `load_state_dict`'s key errors: the keys expected twice, the missing keys and the unexpected
keys. The messages are checked by evaluation. -/
private def keyError (context : String) (keys : List String) (json : Json) (error : String) :
    String :=
  match json with
  | .obj object =>
    let missing := keys.filter fun key => !object.contains key
    let unexpected := object.keys.filter fun key => !keys.contains key
    let parts :=
      (if (repeated keys).isEmpty then [] else
        [s!"Repeated key(s) for {context}: {quoted (repeated keys)}."]) ++
      (if missing.isEmpty then [] else [s!"Missing key(s) in {context}: {quoted missing}."]) ++
      (if unexpected.isEmpty then [] else
        [s!"Unexpected key(s) in {context}: {quoted unexpected}."])
    if parts.isEmpty then error else "PyTorch state: " ++ " ".intercalate parts
  | _ => error

/-- `Json.exactObject` with the errors of `keyError`. -/
private def exactKeys (context : String) (keys : List String) (json : Json) :
    Except String (Std.TreeMap.Raw String Json) :=
  (Json.exactObject context keys json).mapError (keyError context keys json)

/-- Read the entry `name` as a tensor of shape `shape`. Its keys, its dtype `dtype α`, its shape and
its number of words are checked, and every word is decoded. -/
private def entryTensor (shape : Shape) (name : String) (json : Json) :
    Except String (Tensor α shape) := do
  let context := s!"PyTorch state entry {name}"
  let entry ← exactKeys s!"entry {name}" ["dtype", "shape", "words"] json
  let stored ← Json.string s!"{context}.dtype" (← Json.field context "dtype" entry)
  unless stored = dtype α do
    throw (s!"PyTorch state: dtype mismatch for {name}: copying a param with dtype {stored} " ++
      s!"from checkpoint, the dtype in current model is {dtype α}.")
  let storedShape ← Json.shapeField context "shape" entry
  unless storedShape = shape do
    throw (s!"PyTorch state: size mismatch for {name}: copying a param with shape " ++
      s!"torch.Size({storedShape}) from checkpoint, the shape in current model is " ++
      s!"torch.Size({shape}).")
  let words ← Json.natArrayField context "words" entry
  if h : words.size = shape.size then
    Tensor.generateFlatM shape fun index =>
      (Checkpoint.Encoding.decode
        (words[index.val]'(by rw [h]; exact index.isLt))).mapError
        fun error => s!"PyTorch state: {name}[{index.val}]: {error}"
  else
    throw (s!"PyTorch state: the entry {name} of shape torch.Size({shape}) has " ++
      s!"{words.size} word(s), expected {shape.size}.")

/-- Read the entries of `signature` from `entries` as its tensors, in order. -/
private def entryTensors (entries : Std.TreeMap.Raw String Json) :
    (signature : List StateEntry) → Except String (State signature)
  | [] => pure PUnit.unit
  | entry :: signature => do
    let first ← entryTensor (α := entry.scalar) entry.shape entry.name
      (← Json.field "PyTorch state entries" entry.name entries)
    let rest ← entryTensors entries signature
    pure (first, rest)

/-- Read a state document into `State signature`. The document must have exactly the entries
named by the signature, the names must not repeat, and the entry of each `StateEntry` must have
its dtype, its shape and one word per element, every word decoding at its scalar type. The
entries are read in the order of the signature, and the first error is returned. -/
def readState (signature : List StateEntry) (json : Json) : Except String (State signature) := do
  let document ← exactKeys "the document" ["format", "entries"] json
  let stored ← Json.string "PyTorch state format"
    (← Json.field "PyTorch state" "format" document)
  unless stored = stateFormat do
    throw s!"PyTorch state: expected the format {stateFormat}, got {stored}."
  let entries ← exactKeys "state_dict" (signature.map StateEntry.name)
    (← Json.field "PyTorch state" "entries" document)
  entryTensors entries signature

/-- The state at `uniformSignature α names shapes` of a tensor pack. -/
private def ofPack : {shapes : List Shape} → (names : List String) → TensorPack α shapes →
    names.length = shapes.length → State (uniformSignature α names shapes)
  | [], [], .nil, _ => PUnit.unit
  | _ :: _, _ :: names, .cons first rest, h => (first, ofPack names rest (by simpa using h))
  | [], _ :: _, _, h => absurd h (by simp)
  | _ :: _, [], _, h => absurd h (by simp)

/-- The tensor pack of a state at `uniformSignature α names shapes`. -/
private def toPack : (shapes : List Shape) → (names : List String) →
    names.length = shapes.length → State (uniformSignature α names shapes) → TensorPack α shapes
  | [], [], _, _ => .nil
  | _ :: shapes, _ :: names, h, (first, rest) =>
    .cons first (toPack shapes names (by simpa using h) rest)
  | [], _ :: _, h, _ => absurd h (by simp)
  | _ :: _, [], h, _ => absurd h (by simp)

/-- The state dict of `s` at `uniformSignature α names shapes`, its tensor `i` named `names[i]`, as
`python/torchlean/state.py` writes it. It is an error unless there is one name per tensor and no
name repeats. `loadStateDict_stateDict` reads it back. -/
def stateDict {shapes : List Shape} (names : List String) (s : TensorPack α shapes) :
    Except String Json :=
  if h : names.length = shapes.length then
    writeState (uniformSignature α names shapes) (ofPack names s h)
  else
    throw s!"PyTorch state: {names.length} name(s) for {shapes.length} tensor(s)."

/-- Read a state document into `TensorPack α shapes`, tensor `i` from the entry `names[i]`: the
`readState` of `uniformSignature α names shapes`, after checking that there is one name per
tensor. The document must have exactly the entries `names`, each with the dtype `dtype α`, the
shape `shapes[i]` and one word per element, and every word must decode. -/
def loadStateDict (shapes : List Shape) (names : List String) (json : Json) :
    Except String (TensorPack α shapes) :=
  if h : names.length = shapes.length then
    (readState (uniformSignature α names shapes) json).map (toPack shapes names h)
  else
    throw s!"PyTorch state: {names.length} name(s) for {shapes.length} tensor(s)."

/-! ## Round trip -/

omit [Checkpoint.Encoding α] in
/-- `generateFlatM` builds `tensor` from reads that return its elements in row-major order. -/
private theorem generateFlatM_ok {shape : Shape} (tensor : Tensor α shape)
    (f : Fin shape.size → Except String α)
    (hf : ∀ index : Fin (Shape.size shape),
      f index = .ok (Tensor.getFlat tensor index)) :
    Tensor.generateFlatM shape f = .ok tensor :=
  calc Tensor.generateFlatM shape f
      = Tensor.generateFlatM shape
          (pure ∘ Tensor.getFlat tensor) :=
        congrArg (Tensor.generateFlatM shape) (funext hf)
    _ = .ok tensor := by
        unfold Tensor.generateFlatM
        rw [Tensor.sequenceFinM_pure]
        exact congrArg Except.ok (Tensor.ofFlatFn_getFlat tensor)

/-- `exactKeys` returns an object built from a list with distinct keys `keys`. -/
private theorem exactKeys_ofList {context : String} {l : List (String × Json)}
    {keys : List String} (distinct : l.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq))
    (hkeys : l.map Prod.fst = keys) :
    exactKeys context keys (.obj (Std.TreeMap.Raw.ofList l compare)) =
      .ok (Std.TreeMap.Raw.ofList l compare) := by
  rw [exactKeys, Json.exactObject_ofList distinct hkeys]
  rfl

/-- An entry written by `entryJson` reads back as its tensor when every word decodes to the
scalar it encodes. -/
private theorem entryTensor_entryJson
    (hword : ∀ x : α, Checkpoint.Encoding.decode
      (Checkpoint.Encoding.encode x) = (.ok x : Except String α))
    {shape : Shape} (name : String) (tensor : Tensor α shape) :
    entryTensor shape name (entryJson tensor) = .ok tensor := by
  have hkeys : ∀ (context : String) (d s w : Json), exactKeys context ["dtype", "shape", "words"]
      (.obj (Std.TreeMap.Raw.ofList [("dtype", d), ("shape", s), ("words", w)] compare)) =
      .ok (Std.TreeMap.Raw.ofList [("dtype", d), ("shape", s), ("words", w)] compare) :=
    fun _ _ _ _ => exactKeys_ofList (by simp) rfl
  have hd : ∀ (context : String) (d s w : Json), Json.field context "dtype"
      (Std.TreeMap.Raw.ofList [("dtype", d), ("shape", s), ("words", w)] compare) = .ok d :=
    fun _ _ _ _ => Json.field_ofList (by simp) (by simp)
  have hs : ∀ (context : String) (d s w : Json), Json.field context "shape"
      (Std.TreeMap.Raw.ofList [("dtype", d), ("shape", s), ("words", w)] compare) = .ok s :=
    fun _ _ _ _ => Json.field_ofList (by simp) (by simp)
  have hw : ∀ (context : String) (d s w : Json), Json.field context "words"
      (Std.TreeMap.Raw.ofList [("dtype", d), ("shape", s), ("words", w)] compare) = .ok w :=
    fun _ _ _ _ => Json.field_ofList (by simp) (by simp)
  simp [entryTensor, entryJson, Json.mkObj, hkeys, hd, hs, hw, Json.string,
    Json.shapeField, Json.natArrayField, Json.shape_toJson,
    Json.nats_toJson, hword, Except.mapError, bind,
    Except.bind]
  exact generateFlatM_ok tensor _ fun index => by simp

/-- The names of `entryList signature s` are the names of the signature. -/
private theorem entryList_keys : (signature : List StateEntry) → (s : State signature) →
    (entryList signature s).map Prod.fst = signature.map StateEntry.name
  | [], _ => rfl
  | _ :: signature, (_, rest) => by
    simp only [entryList, List.map_cons, entryList_keys signature rest]

/-- `entryTensors` reads back a state from an object whose fields are its entries. -/
private theorem entryTensors_entryList (entries : Std.TreeMap.Raw String Json) :
    (signature : List StateEntry) → (∀ entry ∈ signature, entry.Exact) →
    (s : State signature) →
    (∀ pair ∈ entryList signature s,
      Json.field "PyTorch state entries" pair.1 entries = .ok pair.2) →
    entryTensors entries signature = .ok s
  | [], _, _, _ => rfl
  | entry :: signature, hexact, (first, rest), hfield => by
    have hfirst : Json.field "PyTorch state entries" entry.name entries =
        .ok (entryJson first) :=
      hfield (entry.name, entryJson first) (by simp [entryList])
    have hrest := entryTensors_entryList entries signature
      (fun other hother => hexact other (by simp [hother])) rest
      (fun pair hpair => hfield pair (by simp [entryList, hpair]))
    simp only [entryTensors, bind, Except.bind, hfirst,
      entryTensor_entryJson (hexact entry (by simp)), hrest, pure, Except.pure]

/-- `readState` reads back the document of a state whose signature repeats no name and whose
entries are exact. -/
private theorem readState_stateJson {signature : List StateEntry}
    (hexact : ∀ entry ∈ signature, entry.Exact)
    (hnodup : (signature.map StateEntry.name).Nodup) (s : State signature) :
    readState signature (stateJson signature s) = .ok s := by
  have hkeys := entryList_keys signature s
  have hdistinct : (entryList signature s).Pairwise
      (fun a b => ¬ compare a.1 b.1 = .eq) := by
    have hnames := hnodup
    rw [← hkeys, List.Nodup, List.pairwise_map] at hnames
    exact hnames.imp fun hne heq => hne (Std.LawfulEqOrd.eq_of_compare heq)
  have htensors := entryTensors_entryList
    (Std.TreeMap.Raw.ofList (entryList signature s) compare) signature hexact s
    (fun ⟨_, _⟩ hpair => Json.field_ofList hdistinct hpair)
  have hdocument : ∀ f e : Json, exactKeys "the document" ["format", "entries"]
      (.obj (Std.TreeMap.Raw.ofList [("format", f), ("entries", e)] compare)) =
      .ok (Std.TreeMap.Raw.ofList [("format", f), ("entries", e)] compare) :=
    fun _ _ => exactKeys_ofList (by simp) rfl
  have hformat : ∀ f e : Json, Json.field "PyTorch state" "format"
      (Std.TreeMap.Raw.ofList [("format", f), ("entries", e)] compare) = .ok f :=
    fun _ _ => Json.field_ofList (by simp) (by simp)
  have hentries : ∀ f e : Json, Json.field "PyTorch state" "entries"
      (Std.TreeMap.Raw.ofList [("format", f), ("entries", e)] compare) = .ok e :=
    fun _ _ => Json.field_ofList (by simp) (by simp)
  simp [readState, stateJson, Json.mkObj, hdocument, hformat, hentries, Json.string,
    exactKeys_ofList hdistinct hkeys, htensors, bind, Except.bind]

/-- Writing a state and reading the document back gives the state when the signature repeats no
name and every word of every entry decodes to the scalar it encodes. -/
theorem readState_writeState {signature : List StateEntry}
    (hexact : ∀ entry ∈ signature, entry.Exact)
    (hnodup : (signature.map StateEntry.name).Nodup) (s : State signature) :
    writeState signature s >>= readState signature = .ok s := by
  simp only [writeState, ite_eq_left hnodup]
  exact readState_stateJson hexact hnodup s

/-- The names of `uniformSignature α names shapes` are `names` when there is one name per
shape. -/
private theorem uniformSignature_names : (names : List String) → (shapes : List Shape) →
    names.length = shapes.length →
    (uniformSignature α names shapes).map StateEntry.name = names
  | [], [], _ => rfl
  | [], _ :: _, _ => rfl
  | _ :: _, [], h => absurd h (by simp)
  | _ :: names, _ :: shapes, h => by
    simp only [uniformSignature, List.map_cons,
      uniformSignature_names names shapes (by simpa using h)]

/-- The entries of `uniformSignature α names shapes` are exact when the words of `α` are. -/
private theorem uniformSignature_exact
    (hword : ∀ x : α, Checkpoint.Encoding.decode
      (Checkpoint.Encoding.encode x) = (.ok x : Except String α)) :
    (names : List String) → (shapes : List Shape) →
    ∀ entry ∈ uniformSignature α names shapes, entry.Exact
  | _ :: names, _ :: shapes, entry, hentry => by
    rcases List.mem_cons.mp hentry with rfl | hentry
    · exact hword
    · exact uniformSignature_exact hword names shapes entry hentry
  | [], [], _, hentry => by simp [uniformSignature] at hentry
  | [], _ :: _, _, hentry => by simp [uniformSignature] at hentry
  | _ :: _, [], _, hentry => by simp [uniformSignature] at hentry

/-- `toPack` inverts `ofPack`. -/
private theorem toPack_ofPack : {shapes : List Shape} →
    (names : List String) → (s : TensorPack α shapes) → (h : names.length = shapes.length) →
    toPack shapes names h (ofPack names s h) = s
  | [], [], .nil, _ => rfl
  | _ :: _, _ :: names, .cons first rest, h => by
    rw [ofPack]
    exact congrArg (Pack.cons first) (toPack_ofPack names rest _)
  | [], _ :: _, _, h => absurd h (by simp)
  | _ :: _, [], _, h => absurd h (by simp)

/-- Writing the state dict of `s` and reading it back gives `s` when `names` has no repeats,
there is one name per tensor and every word decodes to the scalar it encodes. -/
theorem loadStateDict_stateDict
    (hword : ∀ x : α, Checkpoint.Encoding.decode
      (Checkpoint.Encoding.encode x) = (.ok x : Except String α))
    {shapes : List Shape} {names : List String} (hnodup : names.Nodup)
    (hlength : names.length = shapes.length) (s : TensorPack α shapes) :
    stateDict names s >>= loadStateDict shapes names = .ok s := by
  have hnames : ((uniformSignature α names shapes).map StateEntry.name).Nodup := by
    rw [uniformSignature_names names shapes hlength]
    exact hnodup
  simp only [stateDict, loadStateDict, dite_eq_left hlength, writeState, ite_eq_left hnames, bind,
    Except.bind, readState_stateJson (uniformSignature_exact hword names shapes) hnames,
    Except.map, toPack_ofPack]

/-! ## Scalars of custom computations -/

section Scalar

variable {β : Type} [Kernel.Scalar β]

/-- Writing the state dict of a state of custom-computation scalars and reading it back gives the
state when `names` has no repeats and there is one name per tensor. -/
theorem loadStateDict_stateDict_scalar [Storage β] {shapes : List Shape}
    {names : List String} (hnodup : names.Nodup) (hlength : names.length = shapes.length)
    (s : TensorPack β shapes) :
    stateDict names s >>= loadStateDict shapes names = .ok s :=
  loadStateDict_stateDict Checkpoint.Encoding.decode_encode_scalar hnodup hlength s

end Scalar

end PyTorch
end TorchLean
