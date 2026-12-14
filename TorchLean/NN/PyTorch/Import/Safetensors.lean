/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint.Safetensors
public import TorchLean.NN.Checkpoint.State
public import TorchLean.NN.PyTorch.Import.State
public import Std.Data.HashMap.Lemmas

/-!
# Model state as safetensors

The tensors of a state signature (`PyTorch.StateEntry`: a name, a shape and a scalar type with its
`Checkpoint.Encoding`) are written to a safetensors `File` and read back from one. Each scalar
type with a safetensors dtype stores its checkpoint words (`Checkpoint.tensorBytes`): row-major,
little-endian, `(width + 7) / 8` bytes each, which is the safetensors layout of that dtype.

`dtypeOf α` is the dtype of `α`'s encoding, by its format tag: `F64` for `Float` and FloatLib's
binary64, `F32` for `Float32` and binary32, `F16` and `BF16` for the native and configured 16-bit
formats, the OCP and ONNX 8-bit formats E5M2, E4M3, E4M3FNUZ and E5M2FNUZ for the configured
binary formats of those layouts, `BOOL` for `Bool`, `I8` to `I64` and `U8` to `U64` for the words
of `Checkpoint.Encoding.integer`, and `C64` for complex numbers over binary32. A format of fewer
than 8 bits (F4, F6) is packed by safetensors and has no entry, and neither has a scalar whose
encoding has another tag; writing such a tensor is an error.

`fromState` writes a state, `toState` reads one, by name: a tensor the signature names but the
file lacks, one the file has but the signature does not name, a dtype or a shape other than the
signature's, and a malformed word are errors in the words of PyTorch's `load_state_dict`, and so is
a name the file holds twice, as `decode` refuses it on disk (`File.index`, `nodup_of_toState`).
`toState_fromState` is the round trip, for every signature whose words decode to the scalars they
encode (`StateEntry.Exact`) and every state of it. `save` and `load` do the same with a file on
disk. A `TensorPack α shapes` named by a list of names is written and read through the identity
name map `NameMap.pytorch names` (`NameMap.read_file_pytorch`).
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors

open TorchLean.PyTorch (StateEntry State)

attribute [local instance] StateEntry.storage StateEntry.encoding

/-- The safetensors dtype of each checkpoint format tag that has one, the configured binary formats
those of `DType.format?`. -/
def dtypes : List (String × DType) :=
  let integers : List (String × DType) :=
    [(8, DType.i8, DType.u8), (16, .i16, .u16), (32, .i32, .u32), (64, .i64, .u64)].flatMap
      fun (width, signed, unsigned) =>
        [(@Checkpoint.Encoding.format _ (Checkpoint.Encoding.integer true width), signed),
          (@Checkpoint.Encoding.format _ (Checkpoint.Encoding.integer false width), unsigned)]
  [(Checkpoint.Encoding.tag (.native .binary64), .f64),
    (Checkpoint.Encoding.tag (.native .binary32), .f32),
    (Checkpoint.Encoding.format (α := FloatLib.Floats.Native.Half), .f16),
    (Checkpoint.Encoding.format (α := FloatLib.Floats.Native.BFloat16), .bf16),
    (Checkpoint.Encoding.format (α := Bool), .bool),
    (Checkpoint.Encoding.format (α := ComplexScalar Float32), .c64),
    (Checkpoint.Encoding.format (α := ComplexScalar FloatLib.Floats.Binary32), .c64)] ++
  DType.all.filterMap (fun d => d.format?.map fun format =>
    (Checkpoint.Encoding.tag (.binary format), d)) ++ integers

/-- The safetensors dtype of the words of `α`, if it has one. -/
def dtypeOf (α : Type) [Checkpoint.Encoding α] : Option DType :=
  dtypes.lookup (Checkpoint.Encoding.format (α := α))

section Tensors

variable {α : Type} [Storage α] [Checkpoint.Encoding α]

/-- The dtype of `α`, checked to store one checkpoint word per element. -/
def dtypeFor (α : Type) [Checkpoint.Encoding α] : Except String DType :=
  match dtypeOf α with
  | some d =>
    if d.bits = 8 * ((Checkpoint.Encoding.width (α := α) + 7) / 8) then .ok d
    else .error s!"safetensors: the {Checkpoint.Encoding.width (α := α)}-bit words of \
      {Checkpoint.Encoding.format (α := α)} are not {d.name} elements"
  | none => .error s!"safetensors: no dtype stores the scalar format \
      {Checkpoint.Encoding.format (α := α)}"

/-- The tensor `name` of a file holding `tensor`, its elements in the dtype of `α`. -/
def entryOf (name : String) {shape : Shape} (tensor : Tensor α shape) : Except String Entry := do
  let dtype ← dtypeFor α
  let data ← Checkpoint.tensorBytes tensor
  pure { name, dtype, shape, data }

/-- `entryOf` names the entry it returns and gives it the tensor's shape. -/
theorem entryOf_fields {name : String} {shape : Shape} {tensor : Tensor α shape} {e : Entry}
    (h : entryOf name tensor = .ok e) : e.name = name ∧ e.shape = shape := by
  unfold entryOf at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  · split at h
    · cases h
    · simp only [pure, Except.pure, Except.ok.injEq] at h
      subst h; exact ⟨rfl, rfl⟩

/-- The tensor of `shape` and scalar `α` that the entry `e` holds, its elements converted exactly
from another dtype when it has one (`Entry.convert`). -/
def tensorOf (shape : Shape) (e : Entry) : Except String (Tensor α shape) := do
  let dtype ← dtypeFor α
  unless e.shape = shape do
    throw s!"safetensors: size mismatch for {e.name}: copying a param with shape \
      torch.Size({e.shape}) from checkpoint, the shape in current model is torch.Size({shape})."
  let e ← if e.dtype = dtype then pure e
    else (e.convert dtype).mapError fun err => s!"safetensors: dtype mismatch for {e.name}: \
      copying a param with dtype {e.dtype.name} from checkpoint, the dtype in current model is \
      {dtype.name} ({err})."
  (Checkpoint.tensorOfBytes shape e.data).mapError fun err => s!"safetensors: {e.name}: {err}"

/-- `tensorOf` reads back the tensor of `entryOf`, under any name, for an encoding whose words
decode to the scalars they encode. -/
theorem tensorOf_entryOf
    (hword : ∀ x : α, Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) =
      (.ok x : Except String α))
    {name : String} {shape : Shape} {tensor : Tensor α shape} {e : Entry}
    (h : entryOf name tensor = .ok e) (n : String) :
    tensorOf shape { e with name := n } = .ok tensor := by
  unfold entryOf at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  · next dtype hd =>
    split at h
    · cases h
    · next data hdata =>
      simp only [pure, Except.pure, Except.ok.injEq] at h
      subst h
      simp only [tensorOf, hd, bind, Except.bind, ↓reduceIte, pure, Except.pure, Except.mapError,
        Checkpoint.tensorOfBytes_tensorBytes hword hdata]

end Tensors

/-! ## States -/

/-- The entries of a state, tensor `i` named by entry `i` of the signature. -/
def entries : (signature : List StateEntry) → State signature → Except String (List Entry)
  | [], _ => .ok []
  | entry :: signature, (first, rest) => do
    pure ((← entryOf (α := entry.scalar) entry.name first) :: (← entries signature rest))

/-- The file of a state, with optional metadata. An error when the signature repeats a name or a
scalar type has no dtype. -/
def fromState (signature : List StateEntry) (s : State signature)
    (metadata : Option (List (String × String)) := none) : Except String File :=
  if TorchLean.List.nodupB (signature.map StateEntry.name) then
    (entries signature s).map fun es => { metadata, entries := es }
  else .error "safetensors: the signature repeats a name"

/-- The tensors of a file by name, for lookups in constant time. An error when a name appears
twice, which `decode` refuses for files on disk (`File.Valid`), so that no tensor of a file built in
Lean is hidden by a later one of its name (`File.nodup_of_index`). -/
def File.index (f : File) : Except String (Std.HashMap String Entry) :=
  if TorchLean.List.nodupB f.names then
    .ok (Std.HashMap.ofList (f.entries.map fun e => (e.name, e)))
  else .error "safetensors: a tensor name appears twice"

/-- A file has an index exactly when its names are distinct. -/
theorem File.index_eq_ok {f : File} (h : f.names.Nodup) :
    f.index = .ok (Std.HashMap.ofList (f.entries.map fun e => (e.name, e))) := by
  simp [File.index, TorchLean.List.nodupB_iff.mpr h]

/-- The names of a file with an index are distinct. -/
theorem File.nodup_of_index {f : File} {index : Std.HashMap String Entry}
    (h : f.index = .ok index) : f.names.Nodup := by
  unfold File.index at h
  split at h
  · next hb => exact TorchLean.List.nodupB_iff.mp hb
  · cases h

/-- The tensors of `signature` from the tensors of a file by name. -/
def stateOfIndex (index : Std.HashMap String Entry) :
    (signature : List StateEntry) → Except String (State signature)
  | [] => .ok PUnit.unit
  | entry :: signature => do
    let some e := index[entry.name]?
      | throw s!"safetensors: Missing key(s) in state_dict: \"{entry.name}\"."
    pure (← tensorOf (α := entry.scalar) entry.shape e, ← stateOfIndex index signature)

/-- The tensors of `signature` from the file, by name; an error when the file holds a name twice
(`nodup_of_stateOf`). -/
def stateOf (f : File) (signature : List StateEntry) : Except String (State signature) := do
  stateOfIndex (← f.index) signature

/-- Read the state of `signature` from a file holding exactly its tensors. An error when the
signature repeats a name, as `fromState`'s, so no tensor of the file is read twice, and when the
file does (`nodup_of_toState`). -/
def toState (signature : List StateEntry) (f : File) : Except String (State signature) :=
  if TorchLean.List.nodupB (signature.map StateEntry.name) then do
    let names := Std.HashSet.ofList (signature.map StateEntry.name)
    let unexpected := f.names.filter fun n => !names.contains n
    unless unexpected.isEmpty do
      throw s!"safetensors: Unexpected key(s) in state_dict: {PyTorch.quoted unexpected}."
    stateOf f signature
  else .error "safetensors: the signature repeats a name"

private theorem names_entries : ∀ {signature : List StateEntry} {s : State signature}
    {es : List Entry},
    entries signature s = .ok es → es.map (·.name) = signature.map StateEntry.name
  | [], _, es, h => by cases h; rfl
  | entry :: signature, (first, rest), es, h => by
    simp only [entries, bind, Except.bind] at h
    split at h
    · cases h
    · next e he =>
      split at h
      · cases h
      · next es' hes =>
        simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        have hn : e.name = entry.name := (entryOf_fields he).1
        simp [hn, names_entries hes]

/-- The index of a file finds each of its tensors under its name. -/
theorem File.index_of_mem {f : File} {index : Std.HashMap String Entry} {e : Entry}
    (h : f.index = .ok index) (he : e ∈ f.entries) : index[e.name]? = some e := by
  have hnodup := File.nodup_of_index h
  rw [File.index_eq_ok hnodup, Except.ok.injEq] at h
  subst h
  apply Std.HashMap.getElem?_ofList_of_mem (k := e.name) (beq_self_eq_true _)
  · rw [List.pairwise_map]
    exact (List.pairwise_map.mp hnodup).imp fun h => by simpa using h
  · exact List.mem_map_of_mem he

/-- A file `stateOf` reads holds no name twice. -/
theorem nodup_of_stateOf {f : File} {signature : List StateEntry} {s : State signature}
    (h : stateOf f signature = .ok s) : f.names.Nodup := by
  cases hi : f.index with
  | ok index => exact File.nodup_of_index hi
  | error err => simp [stateOf, hi, bind, Except.bind] at h

/-- A file `toState` reads holds no name twice. -/
theorem nodup_of_toState {signature : List StateEntry} {f : File} {s : State signature}
    (h : toState signature f = .ok s) : f.names.Nodup := by
  cases hi : f.index with
  | ok index => exact File.nodup_of_index hi
  | error err =>
    have hs : stateOf f signature = .error err := by simp [stateOf, hi, bind, Except.bind]
    unfold toState at h
    split at h
    · simp only [hs, bind, Except.bind] at h
      split at h <;> simp_all
    · cases h

private theorem stateOfIndex_entries {index : Std.HashMap String Entry} :
    ∀ {signature : List StateEntry} {s : State signature} {es : List Entry},
      (∀ entry ∈ signature, entry.Exact) → entries signature s = .ok es →
      (∀ e ∈ es, index[e.name]? = some e) →
      stateOfIndex index signature = .ok s
  | [], _, _, _, _, _ => rfl
  | entry :: signature, (first, rest), es, hexact, h, hfind => by
    simp only [entries, bind, Except.bind] at h
    split at h
    · cases h
    · next e he =>
      split at h
      · cases h
      · next es' hes =>
        simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        have hn : e.name = entry.name := (entryOf_fields he).1
        have hf : index[entry.name]? = some e := by rw [← hn]; exact hfind e (by simp)
        have hrest := stateOfIndex_entries (fun x hx => hexact x (by simp [hx])) hes
          (fun x hx => hfind x (by simp [hx]))
        simp only [stateOfIndex, hf, bind, Except.bind,
          tensorOf_entryOf (hexact entry (by simp)) he e.name, hrest, pure, Except.pure]

/-- Reading the file of a state gives the state back, for every signature whose words decode to
the scalars they encode. -/
theorem toState_fromState {signature : List StateEntry} (hexact : ∀ entry ∈ signature, entry.Exact)
    {s : State signature} {metadata : Option (List (String × String))} {f : File}
    (h : fromState signature s metadata = .ok f) : toState signature f = .ok s := by
  unfold fromState at h
  split at h
  · next hnodupB =>
    cases hes : entries signature s with
    | error e => rw [hes] at h; cases h
    | ok es =>
      rw [hes] at h
      simp only [Except.map, Except.ok.injEq] at h
      subst h
      have hnames := names_entries hes
      have hnodup := TorchLean.List.nodupB_iff.mp hnodupB
      have hnodup' : (es.map (·.name)).Nodup := by rw [hnames]; exact hnodup
      unfold toState
      simp only [hnodupB, ↓reduceIte]
      have hempty : (File.names { metadata, entries := es }).filter
          (fun n => !(Std.HashSet.ofList (signature.map StateEntry.name)).contains n) = [] := by
        rw [List.filter_eq_nil_iff]
        intro n hn
        simp only [File.names] at hn
        rw [hnames] at hn
        simp [Std.HashSet.contains_ofList, hn]
      have hidx := File.index_eq_ok (f := { metadata, entries := es }) hnodup'
      simp only [hempty, List.isEmpty_nil, bind, Except.bind, stateOf, hidx]
      exact stateOfIndex_entries hexact hes fun e he => File.index_of_mem hidx he
  · cases h

/-! ## Files on disk and tensor packs -/

/-- Write a state as a safetensors file (`safetensors.torch.save_file(model.state_dict(), path)`).
-/
def save (path : System.FilePath) (signature : List StateEntry) (s : State signature)
    (metadata : Option (List (String × String)) := none) : IO Unit := do
  write path (← IO.ofExcept (fromState signature s metadata))

/-- Read the state of `signature` from a safetensors file
(`model.load_state_dict(load_file(path))`).
-/
def load (signature : List StateEntry) (path : System.FilePath) : IO (State signature) := do
  IO.ofExcept ((toState signature (← read path)).mapError fun e => s!"{path}: {e}")

end TorchLean.Checkpoint.Safetensors
