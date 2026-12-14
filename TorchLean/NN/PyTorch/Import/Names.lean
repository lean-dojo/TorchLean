/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.PyTorch.Import.Safetensors
public import TorchLean.Tensor.Stride
public import TorchLean.Tensor.Reduce.ReduceOrder

/-!
# Name maps: weights of other frameworks in a TorchLean model's state

A TorchLean model's state is a list of tensors in the model's order (`nn.Sequential.stateShapes`).
A file written by another framework names its tensors by that framework's convention and stores
some in another layout: Hugging Face's GPT-2 packs the query, key and value projections into one
`Conv1D` weight of shape `[in, 3 * out]`, Flax stores `Dense` kernels as `[in, out]`, a position
table can be longer than the model's sequence. A `NameMap` says, for each tensor of the TorchLean
state in order, where it comes from: a list of candidate names in the file (`Slot.sources`, with
`{i}` standing for a block index) and the layout steps from the file's tensor to TorchLean's
(`Step`: transposes and permutations, a part of a packed tensor, a crop, a reorder of gate blocks,
the rotary row order). A group of slots is listed once (`Group.once`) or repeated a given number
of times (`Group.each count`), so a map lists its slots for one model (`NameMap.slots`), and
reading and writing go through that one list.

`NameMap.entries` reads a file's tensors into the state, `NameMap.write` writes a state as the file
of that convention, the inverse of every step placing each TorchLean tensor at its position in the
file's tensor. Two slots may read one file tensor (a token table tied to the output projection, the
three parts of a packed projection); writing then fills it from all of them and fails when two of
them disagree or a part is left unwritten. A slot with no source is a tensor the convention does not
store: reading gives zeros and writing requires zeros. A slot the model keeps (`Slot.keep`, the
rotary tables) is read from the model's initial state and not written. A slot with no step reads and
writes its tensor's bytes as they are, so it holds every dtype, the packed F4 and F6 included; a
step moves elements, and needs a dtype of whole bytes. Reading fails on a tensor of the file that no
slot reads and that `NameMap.ignore` does not name (with `strict := false` it skips it), and every
shape and dtype is checked. `NameMap.write` over a `base` file (the one the state was read from)
starts each file tensor that `base` holds under that name, in a shape the slot's steps read the
state's tensor from, from `base`'s elements (`Fill.ofBase`), so a cropped table is written whole,
with the rows beyond the model's as they were. Each file tensor is written in the first dtype that
holds all its elements exactly (`Fill.finish`, the elements converted by `convertWord`): the one
asked for (`as?`), else, for a file tensor the write starts from `base`'s (`Fill.start`), the dtype
of `base`'s tensor, else the state's; a file tensor that does not start from `base`'s (`base` has
none of that name, or an invalid one, one of a shape the slot's steps do not read the state's from,
or one of a packed dtype other than the state's) is the state's tensor, in the state's dtype unless
`as?` is given. A save of an unchanged state over the file it was read from therefore writes that
file's tensors bit for bit, in its order and with its metadata; the tensors the map ignores
(derived buffers, tied aliases) are not written back. Reading and writing look tensors up in hash
maps (`File.index`), so both are linear in the number of tensors, and both refuse a file that holds
a name twice.

What is proved:

- for every map that is `NameMap.Plain`, that is, no slot has a step or a mirror, every slot has a
  name or is kept (no zero slot), and no name is written twice, whatever its groups, their counts
  and its kept slots, written with no file to write over and in the state's dtype (`m.write es`,
  `m.file s`): `write_plain` (writing gives each tensor under its slot's name) and `entries_write`
  (reading that file gives the tensors back, dtype, shape and bytes), for tensors of every dtype;
  `read_file` lifts it to a model's state of every scalar type with a safetensors dtype whose words
  decode to the scalars they encode. The identity map `NameMap.pytorch names` of any distinct
  names is plain (`pytorch_plain`), with `entries_write_pytorch` and `read_file_pytorch`. No map of
  the conventions (`TorchLean.NN.PyTorch.Import.Conventions`) with at least one block is plain,
  each having steps: those, and saves over a file, are checked on values and against the
  frameworks (`TorchLeanTest.Interop.Safetensors`), not proved.
- for every map: a file that `entries` or `read` reads holds no name twice (`nodup_of_entries`,
  `nodup_of_read`).
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors

/-! ## Layout steps -/

/-- One step from a tensor's layout in a file to its layout in TorchLean, applied in order. -/
inductive Step where
  /-- Swap the last two axes: `Conv1D` and Flax `Dense` weights are `[in, out]`, TorchLean's
  `[out, in]`. -/
  | transpose
  /-- Axis `k` of the result is axis `axes[k]` of the input, such as `[3, 2, 0, 1]` from a Flax
  convolution kernel `[h, w, in, out]` to PyTorch's `[out, in, h, w]`. -/
  | permute (axes : List Nat)
  /-- Part `index` of `parts` equal parts along `axis`: one projection of a packed query, key and
  value weight. -/
  | chunk (axis parts index : Nat)
  /-- The first entries along `axis`, as many as the TorchLean tensor has: a position table longer
  than the model's sequence. -/
  | crop (axis : Nat)
  /-- The `order.length` equal blocks along `axis`, block `k` of the result being block `order[k]`
  of the input: a recurrent layer's gates in another order. -/
  | reorder (axis : Nat) (order : List Nat)
  /-- Within each run of `block` entries along `axis`, its `parts` equal runs interleaved: entry `k`
  of run `r` becomes entry `k * parts + r`. With `parts = 2` and the head width as `block`, the
  rotary layout of Hugging Face's LLaMA (feature `j` paired with `j + d / 2`) becomes TorchLean's
  (features `2 k` and `2 k + 1` paired), the permutation of Hugging Face's
  `convert_llama_weights_to_hf` read backwards. -/
  | riffle (axis block parts : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- A view of a tensor's elements: per axis of the result, the element offset in the source of
each index along that axis. An element's offset is the sum over its axes. -/
abbrev View := List (Array Nat)

namespace View

/-- The view of a whole row-major tensor of `shape`: index `j` of axis `d` at `j` times the axis's
stride (`Shape.stride`). -/
def ofShape (shape : List Nat) : View :=
  (List.finRange shape.length).map fun d =>
    Array.ofFn (n := shape[d]) fun j => j.val * Shape.stride shape d

/-- The shape of the result. -/
def shape (v : View) : List Nat := v.map (·.size)

end View

/-- A list with its last two entries swapped: the transpose of a shape or of a view. -/
def swapLast {β : Type} [Inhabited β] (l : List β) : List β :=
  l.take (l.length - 2) ++ [l[l.length - 1]!, l[l.length - 2]!]

/-- The view after a step, the TorchLean tensor having shape `target`. -/
def Step.view (target : List Nat) (step : Step) (v : View) : Except String View :=
  match step with
  | .transpose =>
    if 2 ≤ v.length then .ok (swapLast v)
    else .error "transpose: needs at least two axes"
  | .permute axes =>
    if Tensor.ReduceOrder.isPermRange axes v.length then .ok (axes.map (v[·]!))
    else .error s!"permute: {axes} is not a permutation of {v.length} axes"
  | .chunk axis parts index =>
    match v[axis]? with
    | some p =>
      if 0 < parts ∧ p.size % parts = 0 ∧ index < parts then
        let len := p.size / parts
        .ok (v.set axis (p.extract (index * len) ((index + 1) * len)))
      else .error s!"chunk: {p.size} entries along axis {axis} are not {parts} parts with part \
        {index}"
    | none => .error s!"chunk: no axis {axis}"
  | .crop axis =>
    match v[axis]?, target[axis]? with
    | some p, some n =>
      if n ≤ p.size then .ok (v.set axis (p.extract 0 n))
      else .error s!"crop: {p.size} entries along axis {axis}, the model has {n}"
    | _, _ => .error s!"crop: no axis {axis}"
  | .reorder axis order =>
    match v[axis]? with
    | some p =>
      let parts := order.length
      if 0 < parts ∧ p.size % parts = 0 ∧ Tensor.ReduceOrder.isPermRange order parts then
        let len := p.size / parts
        .ok (v.set axis (order.toArray.flatMap fun o => p.extract (o * len) ((o + 1) * len)))
      else .error s!"reorder: {p.size} entries along axis {axis} are not {parts} blocks in the \
        order {order}"
    | none => .error s!"reorder: no axis {axis}"
  | .riffle axis block parts =>
    match v[axis]? with
    | some p =>
      if 0 < parts ∧ 0 < block ∧ block % parts = 0 ∧ p.size % block = 0 then
        let run := block / parts
        .ok (v.set axis (Array.ofFn (n := p.size) fun j =>
          let start := j.val / block * block
          let within := j.val % block
          p[start + within % parts * run + within / parts]!))
      else .error s!"riffle: {p.size} entries along axis {axis} are not blocks of {block} in \
        {parts} runs"
    | none => .error s!"riffle: no axis {axis}"

/-- The shape of the file's tensor of a TorchLean tensor of shape `target` that a step produced. -/
def Step.source (step : Step) (target : List Nat) : Except String (List Nat) :=
  match step with
  | .transpose =>
    if 2 ≤ target.length then .ok (swapLast target)
    else .error "transpose: needs at least two axes"
  | .permute axes =>
    if Tensor.ReduceOrder.isPermRange axes target.length then
      .ok ((List.range target.length).map fun k => target[axes.idxOf k]!)
    else .error s!"permute: {axes} is not a permutation of {target.length} axes"
  | .chunk axis parts _ =>
    if axis < target.length then .ok (target.set axis (target[axis]! * parts))
    else .error s!"chunk: no axis {axis}"
  | .crop axis | .reorder axis _ | .riffle axis _ _ =>
    if axis < target.length then .ok target else .error s!"no axis {axis}"

/-- Copy the elements of a view of `src`, each `width` bytes, in row-major order of the result.
A run of consecutive offsets on the last axis is copied at once. -/
def gather (src : ByteArray) (width : Nat) (v : View) : ByteArray :=
  let run := match v.getLast? with
    | some p => (List.range p.size).all fun j => p[j]! = p[0]! + j
    | none => false
  go run v 0 (ByteArray.emptyWithCapacity (Shape.size v.shape * width))
where
  /-- The elements below the axes `v`, at source offset `offset`, appended to `out`; `run` says
  that the last axis holds consecutive offsets. -/
  go (run : Bool) : View → Nat → ByteArray → ByteArray
    | [], offset, out => src.copySlice (offset * width) out out.size width
    | [p], offset, out =>
      if run then
        if h : 0 < p.size then
          src.copySlice ((offset + p[0]) * width) out out.size (p.size * width)
        else out
      else p.foldl (fun out q => src.copySlice ((offset + q) * width) out out.size width) out
    | p :: rest, offset, out => p.foldl (fun out q => go run rest (offset + q) out) out

/-- The source offsets of the elements of a view, in row-major order of the result. -/
def offsets (v : View) : Array Nat :=
  go v 0 #[]
where
  /-- The offsets below the axes `v`, from `offset`, appended to `out`. -/
  go : View → Nat → Array Nat → Array Nat
    | [], offset, out => out.push offset
    | p :: rest, offset, out => p.foldl (fun out q => go rest (offset + q) out) out

/-- The element size in bytes of a dtype of whole bytes, which steps that move elements need. -/
def DType.width (d : DType) : Except String Nat :=
  if d.bits % 8 = 0 then .ok (d.bits / 8)
  else .error s!"name map: {d.name} elements are not whole bytes"

/-- The number of bytes of `count` elements of `d`; an error when they are not whole bytes. -/
def DType.bytes (d : DType) (count : Nat) : Except String Nat :=
  if count * d.bits % 8 = 0 then .ok (count * d.bits / 8)
  else .error s!"name map: {count} {d.name} elements are not whole bytes"

/-! ## Maps -/

/-- Where one tensor of the TorchLean state comes from. -/
structure Slot where
  /-- Candidate names in the file, `{i}` standing for the block index; the first one present is
  read, and the first one is written. No name: the convention stores no such tensor, and reading
  gives zeros. -/
  sources : List String
  /-- The steps from the file's tensor to TorchLean's. -/
  steps : List Step := []
  /-- A buffer the model computes itself, such as the cosine and sine tables of rotary positions:
  reading keeps the model's initial value, and writing leaves it out. -/
  keep : Bool := false
  /-- Further tensors of the file that hold the same TorchLean tensor, each a name and its steps:
  written as well, and not read (a tied output projection that a framework stores again). -/
  mirrors : List (String × List Step) := []
  deriving DecidableEq, Repr, Inhabited

/-- A run of items in the order of the TorchLean state: the slots of a map, or the parameters of an
architecture (`NameMap.Param`). -/
inductive Group (α : Type) where
  /-- The items, once. -/
  | once (items : List α)
  /-- The items once per block `i < count`, `{i}` in their names standing for `i`. -/
  | each (count : Nat) (items : List α)
  deriving DecidableEq, Repr, Inhabited

/-- The group of the images of the items. -/
def Group.map {α β : Type} (f : α → β) : Group α → Group β
  | .once items => .once (items.map f)
  | .each count items => .each count (items.map f)

/-- The items of a group, listed once. -/
def Group.items {α : Type} : Group α → List α
  | .once items | .each _ items => items

/-- The slots of a TorchLean state in a file of one convention. -/
structure NameMap where
  /-- The slots, in the order of the TorchLean state. -/
  groups : List (Group Slot)
  /-- Tensors of the file that the model has no use for, `{i}` standing for a block index (such
  as cached causal masks). -/
  ignore : List String := []
  /-- The metadata written with a state. -/
  metadata : Option (List (String × String)) := none
  deriving DecidableEq, Repr, Inhabited

/-- `pattern` with `{i}` replaced by `i`. -/
def instantiate (i : Nat) (pattern : String) : String := pattern.replace "{i}" (toString i)

/-- Whether `name` is `pattern` with each `{i}` replaced by a decimal number. -/
def matchesPattern (pattern name : String) : Bool :=
  match pattern.splitOn "{i}" with
  | [] => false
  | first :: rest => go rest (name.dropPrefix? first |>.map (·.toString))
where
  /-- Match the pieces after each `{i}` against what follows a number. -/
  go : List String → Option String → Bool
    | _, none => false
    | [], some left => left.isEmpty
    | piece :: pieces, some left =>
      -- Every nonempty run of leading digits, so a piece that starts with a digit still matches.
      let digits := left.takeWhile Char.isDigit |>.toString
      (List.range digits.length).any fun k =>
        go pieces ((left.drop (k + 1)).toString.dropPrefix? piece |>.map (·.toString))

/-- One slot with its names, its sources and its mirrors, instantiated. -/
def Slot.at (i : Nat) (slot : Slot) : Slot :=
  { slot with sources := slot.sources.map (instantiate i)
              mirrors := slot.mirrors.map fun (name, steps) => (instantiate i name, steps) }

/-- The slots of a group: once, or once per block with the block's names. -/
def Group.slots : Group Slot → List Slot
  | .once slots => slots
  | .each count slots => (List.range count).flatMap fun i => slots.map (Slot.at i)

/-- The slots of a map, one per tensor of the TorchLean state, in order. Reading and writing both
go through this list. -/
def NameMap.slots (m : NameMap) : List Slot := m.groups.flatMap Group.slots

/-! ## Reading -/

/-- The tensor of a slot read from the tensors of a file by name (`File.index`), in TorchLean's
layout with shape `target`, and dtype `dtype` for a slot with no source. A slot with no step gives
the file's tensor as it is, which must have shape `target`. -/
def Slot.read (index : Std.HashMap String Entry) (dtype : DType) (target : List Nat) (slot : Slot) :
    Except String Entry :=
  match slot.sources with
  | [] => do
    let size ← dtype.bytes (Shape.size target)
    pure { name := "(zeros)", dtype, shape := target, data := ⟨Array.replicate size 0⟩ }
  | first :: _ =>
    match slot.sources.findSome? (index[·]?) with
    | none => .error s!"name map: Missing key(s) in state_dict: \"{first}\"."
    | some e =>
      if slot.steps.isEmpty then
        if e.shape = target then .ok e
        else .error s!"name map: size mismatch for {e.name}: copying a param with shape \
          {e.shape} from checkpoint, the shape in current model is {target}."
      else do
        let width ← e.dtype.width
        unless e.data.size = Shape.size e.shape * width do
          throw s!"name map: {e.name} has {e.data.size} bytes, not those of shape {e.shape}"
        let v ← slot.steps.foldlM (fun v step => step.view target v) (View.ofShape e.shape)
        unless v.shape = target do
          throw s!"name map: the steps of {e.name} give shape {v.shape}, the model has {target}"
        pure { e with shape := target, data := gather e.data width v }

/-- The model's own value of a kept tensor of shape `target`: the entry of its initial state. -/
def Slot.own (target : List Nat) : Option Entry → Except String Entry
  | some e =>
    if e.shape = target then .ok e
    else .error s!"name map: the model's value of {e.name} has shape {e.shape}, not {target}"
  | none => .error "name map: a tensor is the model's own, and no initial state is given"

/-- The tensor of a slot with shape `target`: the model's own `initial?` for a kept slot, else read
from the file (`Slot.read`). -/
def Slot.fetch (index : Std.HashMap String Entry) (dtype : DType) (target : List Nat)
    (initial? : Option Entry) (slot : Slot) : Except String Entry :=
  if slot.keep then Slot.own target initial? else slot.read index dtype target

/-- The tensors of `slots` with shapes `targets`, in order, a kept one from `initial` at its
position. -/
def NameMap.readSlots (index : Std.HashMap String Entry) (dtype : DType) :
    List Slot → List (List Nat) → List Entry → Except String (List Entry)
  | [], [], _ => .ok []
  | slot :: slots, target :: targets, initial => do
    let e ← slot.fetch index dtype target initial.head?
    pure (e :: (← readSlots index dtype slots targets initial.tail))
  | _, _, _ => .error "name map: another number of slots than of tensors"

/-- The names of a file that a slot reads, its mirrors included; none for a kept slot. -/
def Slot.reads (index : Std.HashMap String Entry) (slot : Slot) : List String :=
  if slot.keep then [] else (slot.sources.find? index.contains).toList ++ slot.mirrors.map (·.1)

/-- The TorchLean tensors of shapes `shapes`, in order, read from a file of this convention, a
`keep` slot taking the entry of `initial` at its position; every tensor of the file must be read or
ignored unless `strict` is false. An error when the file holds a name twice (`File.index`,
`NameMap.nodup_of_entries`). -/
def NameMap.entries (m : NameMap) (f : File) (shapes : List (List Nat)) (dtype : DType)
    (strict : Bool := true) (initial : List Entry := []) : Except String (List Entry) := do
  let index ← f.index
  unless m.slots.length = shapes.length do
    throw s!"name map: the map has {m.slots.length} slot(s), the model {shapes.length} tensor(s)"
  let es ← readSlots index dtype m.slots shapes initial
  if strict then
    let used := Std.HashSet.ofList (m.slots.flatMap (Slot.reads index))
    let unexpected := f.names.filter fun n =>
      !used.contains n && !m.ignore.any (matchesPattern · n)
    unless unexpected.isEmpty do
      throw s!"name map: Unexpected key(s) in state_dict: {PyTorch.quoted unexpected}."
  pure es

/-- A file `NameMap.entries` reads holds no name twice, whatever the map. -/
theorem NameMap.nodup_of_entries {m : NameMap} {f : File} {shapes : List (List Nat)}
    {dtype : DType} {strict : Bool} {initial es : List Entry}
    (h : m.entries f shapes dtype strict initial = .ok es) : f.names.Nodup := by
  unfold NameMap.entries at h
  cases hi : f.index with
  | error err => simp [hi, bind, Except.bind] at h
  | ok index => exact File.nodup_of_index hi

/-! ## Writing -/

/-- One file tensor being written: its name and shape, the units (`DType.unit`) the state wrote so
far in the state's dtype, and where each unit comes from: `0` nothing yet, `1` the state, `2` the
tensor of that name in the file written over (`base?`), which the state may overwrite. -/
structure Fill where
  /-- The file tensor so far: the state's dtype, the units the state wrote, zeros elsewhere. -/
  entry : Entry
  /-- One byte per unit, `0`, `1` or `2`; `none`: every unit comes from the state. -/
  origin? : Option ByteArray
  /-- The tensor of the file written over that the fill started from, in its own dtype. -/
  base? : Option Entry := none
  deriving Inhabited

/-- The fill of a file tensor `name` written whole by `e`. -/
def Fill.whole (name : String) (e : Entry) : Fill := { entry := { e with name }, origin? := none }

/-- Write the units of `src`, each `unit` bytes, at the units `positions` of the fill, failing where
a unit the state already wrote differs. -/
def Fill.put (fill : Fill) (unit : Nat) (positions : Array Nat) (src : ByteArray) :
    Except String Fill := do
  let mut data := fill.entry.data
  let mut origin := fill.origin?.getD ⟨Array.replicate (data.size / unit) 1⟩
  for h : j in [0:positions.size] do
    let p := positions[j]
    if origin[p]! = 1 then
      for b in [0:unit] do
        unless data[p * unit + b]! = src[j * unit + b]! do
          throw s!"name map: two tensors written to {fill.entry.name} differ at element {p}"
    else
      data := src.copySlice (j * unit) data (p * unit) unit
      origin := origin.set! p 1
  pure { fill with entry := { fill.entry with data }, origin? := some origin }

/-- Write the TorchLean tensor `e` into the fill through `steps`: with no step its bytes as they are
(the fill having its shape), else each element at the position the steps give it. -/
def Fill.place (fill : Fill) (steps : List Step) (e : Entry) : Except String Fill := do
  let name := fill.entry.name
  unless fill.entry.dtype = e.dtype do
    throw s!"name map: {name} is written with dtypes {fill.entry.dtype.name} and {e.dtype.name}"
  if steps.isEmpty then
    unless fill.entry.shape = e.shape ∧ fill.entry.data.size = e.data.size do
      throw s!"name map: {name} is written with shapes {fill.entry.shape} and {e.shape}"
    fill.put e.dtype.unit (Array.range (e.data.size / e.dtype.unit)) e.data
  else
    let width ← e.dtype.width
    unless e.data.size = Shape.size e.shape * width ∧
        fill.entry.data.size = Shape.size fill.entry.shape * width do
      throw s!"name map: {name} or the tensor {e.name} has another number of bytes than its shape"
    let v ← steps.foldlM (fun v step => step.view e.shape v) (View.ofShape fill.entry.shape)
    unless v.shape = e.shape do
      throw s!"name map: the steps of {name} give shape {v.shape}, the model has {e.shape}"
    fill.put width (offsets v) e.data

/-- The fill of the file tensor `name` started from `b`, the tensor of that name in the file written
over, for a state of dtype `dtype`: `b`'s shape, every unit marked as from that file (`2`). -/
def Fill.ofBase (name : String) (b : Entry) (dtype : DType) : Except String Fill := do
  let size ← dtype.bytes (Shape.size b.shape)
  pure { entry := { name, dtype, shape := b.shape, data := ⟨Array.replicate size 0⟩ },
         origin? := some ⟨Array.replicate (size / dtype.unit) 2⟩, base? := some b }

/-- Whether `steps` read a TorchLean tensor of shape `target` from a file tensor of shape `shape`:
with no step, the two shapes are equal. -/
def Step.reads (steps : List Step) (shape target : List Nat) : Bool :=
  match steps.foldlM (fun v step => step.view target v) (View.ofShape shape) with
  | .ok v => v.shape == target
  | .error _ => false

/-- The file tensor `name` started by writing `e` through `steps`: from `base?`, the tensor of that
name in the file written over (`Fill.ofBase`), when it is valid, the steps read `e`'s shape from its
shape and its units are `e`'s (the same dtype, or two of whole bytes); else `e` itself with no
step, or zeros of the shape the steps need, which the state must then write whole. -/
def Fill.start (name : String) (base? : Option Entry) (steps : List Step) (e : Entry) :
    Except String Fill :=
  match base?.filter fun b => decide b.Valid &&
      (b.dtype == e.dtype || b.dtype.bits % 8 == 0 && e.dtype.bits % 8 == 0) &&
      Step.reads steps b.shape e.shape with
  | some b => do (← Fill.ofBase name b e.dtype).place steps e
  | none =>
    if steps.isEmpty then .ok (Fill.whole name e)
    else do
      let width ← e.dtype.width
      let shape ← steps.foldrM (fun step shape => step.source shape) e.shape
      ({ entry := { name, dtype := e.dtype, shape,
                    data := ⟨Array.replicate (Shape.size shape * width) 0⟩ },
         origin? := some ⟨Array.replicate (Shape.size shape) 0⟩ } : Fill).place steps e

/-- Write one tensor of the state (`t.2`, through the slot `t.1`) into the file tensors written so
far and their positions by name: under the first of the slot's names that `index` (the file written
over) holds, or else its first name. A slot with no source writes nothing, and its tensor must be
zero. -/
def Fill.add (index : Std.HashMap String Entry) (acc : Array Fill × Std.HashMap String Nat)
    (t : Slot × Entry) : Except String (Array Fill × Std.HashMap String Nat) :=
  match t.1.sources with
  | [] =>
    if t.2.data.data.all (· == 0) then .ok acc
    else .error s!"name map: the tensor {t.2.name} has no place in this convention and is not zero"
  | first :: _ =>
    let name := (t.1.sources.find? index.contains).getD first
    match acc.2[name]? with
    | some k => do
      let fill ← (acc.1[k]?.getD default).place t.1.steps t.2
      pure (acc.1.set! k fill, acc.2)
    | none => do
      let fill ← Fill.start name index[name]? t.1.steps t.2
      pure (acc.1.push fill, acc.2.insert name acc.1.size)

/-- The tensors a state writes: each slot the model does not keep with its tensor, then the slot's
mirrors with the same tensor. -/
def NameMap.targets : List Slot → List Entry → List (Slot × Entry)
  | slot :: slots, e :: es =>
    if slot.keep then targets slots es
    else (slot, e) :: slot.mirrors.map (fun (name, steps) => ({ sources := [name], steps }, e)) ++
      targets slots es
  | _, _ => []

/-- At most eight of the positions `ks`, and how many more there are. -/
def listed (ks : List Nat) : String :=
  if ks.length ≤ 8 then s!"{ks}" else s!"{ks.take 8} and {ks.length - 8} more"

/-- The fill as a tensor of `dtype`: each unit the state wrote converted exactly from the state's
dtype, each unit it left converted exactly from the dtype of the tensor of the file written over
(`unitWord?`, in eight tasks for a large tensor: `convertUnits`); or the elements of the state and
those of that file in units that have no exact `dtype` value (`DType.unitElements`: a unit of a
packed dtype is a byte, which holds bits of more than one element), only some of them when
`first`. A fill the state wrote whole is its tensor at the state's dtype. -/
def Fill.render (fill : Fill) (dtype : DType) (first : Bool := false) :
    Except (List Nat × List Nat) Entry :=
  let d := fill.entry.dtype
  if dtype = d ∧ fill.origin?.all (·.data.all (· == 1)) then .ok fill.entry
  else
    let origin := fill.origin?.getD ⟨Array.replicate (fill.entry.data.size / d.unit) 1⟩
    let fromState := Converter.choose d dtype origin.size
    let fromFile := fill.base?.map fun b => (b, Converter.choose b.dtype dtype origin.size)
    let (out, bad) := convertUnits origin.size dtype.unit (first := first) fun k =>
      if origin[k]! == 1 then unitWord? d dtype fromState fill.entry.data k
      else fromFile.bind fun (b, c) => unitWord? b.dtype dtype c b.data k
    if bad.isEmpty then .ok { fill.entry with dtype, data := out }
    else
      let elements (units : Array Nat) := d.unitElements (Shape.size fill.entry.shape) units.toList
      .error (elements (bad.filter (origin[·]! == 1)), elements (bad.filter (origin[·]! != 1)))

/-- The dtypes a fill may be written in, the first that holds it exactly taken: `as?` when given,
else the dtype of the tensor of the file written over that the fill started from (`Fill.base?`),
then the state's. -/
def Fill.dtypes (fill : Fill) (as? : Option DType) : List DType :=
  match as?, fill.base? with
  | some d, _ => [d]
  | none, some b => if b.dtype = fill.entry.dtype then [b.dtype] else [b.dtype, fill.entry.dtype]
  | none, none => [fill.entry.dtype]

/-- The file tensor of a fill: the fill in the first of `Fill.dtypes` that holds every unit exactly
(`Fill.render`). An error naming the elements nothing wrote, or, for each of those dtypes, the
elements of the state and of the file written over that it does not hold. -/
def Fill.finish (fill : Fill) (as? : Option DType) : Except String Entry := do
  let name := fill.entry.name
  let missing := match fill.origin? with
    | some o => Id.run do
      let mut ks := #[]
      for k in [0:o.size] do
        if o[k]! == 0 then ks := ks.push k
      pure (fill.entry.dtype.unitElements (Shape.size fill.entry.shape) ks.toList)
    | none => []
  unless missing.isEmpty do
    throw s!"name map: the state does not write every element of {name}: elements \
      {listed missing} are written by nothing"
  let dtypes := fill.dtypes as?
  match dtypes.findSome? fun d => (fill.render d (first := true)).toOption with
  | some e => pure e
  | none =>
    let why := dtypes.map fun d =>
      let (state, file) := match fill.render d with
        | .error gaps => gaps
        | .ok _ => ([], [])
      let parts := (if state.isEmpty then [] else [s!"the state's elements {listed state}"]) ++
        if file.isEmpty then [] else [s!"the elements {listed file} of the file written over"]
      s!"{d.name} holds no exact value of {" or ".intercalate parts}"
    throw s!"name map: {name} has no dtype to be written in: {"; ".intercalate why}"

/-- Write the TorchLean tensors `es`, in state order, as the tensors of a file of this
convention, each under the first of its slot's names that `base` holds, or else its first name. A
file tensor that `base` holds, in a shape its slots' steps read from, starts from `base`'s elements
(`Fill.start`), so the elements the state does not write (the rows beyond the model's of a cropped
position table) are `base`'s; every other file tensor must be written entirely by the state. Each
file tensor is written in `as?` when given; else a file tensor started from `base`'s is written in
the dtype of `base`'s tensor when that holds every element exactly, and every file tensor in the
state's dtype otherwise; an error names the elements none of these dtypes holds (`Fill.finish`).
Over `base`, the tensors come in `base`'s order (those it lacks after them) with `base`'s metadata
(the map's when it has none), so a state read from `base` and written back unchanged gives the
tensors of `base` it writes bit for bit (not those the map ignores, such as derived buffers and
tied aliases). An error when `base` holds a name twice (`File.index`). -/
def NameMap.write (m : NameMap) (es : List Entry) (base : File := { entries := [] })
    (as? : Option DType := none) : Except String File := do
  unless m.slots.length = es.length do
    throw s!"name map: the map has {m.slots.length} slot(s), the state {es.length} tensor(s)"
  let index ← base.index
  let (fills, positions) ← (targets m.slots es).foldlM (Fill.add index) (#[], ∅)
  let ordered := base.entries.filterMap (fun b => positions[b.name]?.bind (fills[·]?)) ++
    fills.toList.filter fun fill => !index.contains fill.entry.name
  pure { metadata := base.metadata <|> m.metadata, entries := ← ordered.mapM (·.finish as?) }

/-! ## Reading into and writing from a state -/

section State

variable {α : Type} [Storage α] [Checkpoint.Encoding α]

/-- The tensors of `entries` as a tensor pack of `shapes`, in order. -/
def packOf : (shapes : List Shape) → List Entry → Except String (TensorPack α shapes)
  | [], [] => .ok .nil
  | shape :: shapes, e :: es => do pure (.cons (← tensorOf shape e) (← packOf shapes es))
  | _, _ => .error "name map: another number of tensors"

/-- The entries of a tensor pack, tensor `k` named `i + k`. -/
def entriesOf : {shapes : List Shape} → TensorPack α shapes → Nat → Except String (List Entry)
  | [], .nil, _ => .ok []
  | _ :: _, .cons t ts, i => do pure ((← entryOf (toString i) t) :: (← entriesOf ts (i + 1)))

/-- Read the state of a model with state shapes `shapes` from a file of this convention, the
`keep` slots from the model's initial state `initial` (`nn.initialState`) when given. -/
def NameMap.read (m : NameMap) (shapes : List Shape) (f : File) (strict : Bool := true)
    (initial : Option (TensorPack α shapes) := none) : Except String (TensorPack α shapes) := do
  let initial ← match initial with
    | some s => entriesOf s 0
    | none => pure []
  packOf shapes (← m.entries f shapes (← dtypeFor α) strict initial)

/-- A file `NameMap.read` reads holds no name twice, whatever the map. -/
theorem NameMap.nodup_of_read {m : NameMap} {shapes : List Shape} {f : File} {strict : Bool}
    {initial : Option (TensorPack α shapes)} {s : TensorPack α shapes}
    (h : m.read shapes f strict initial = .ok s) : f.names.Nodup := by
  cases hi : f.index with
  | ok index => exact File.nodup_of_index hi
  | error err =>
    have he : ∀ d init, m.entries f shapes d strict init = .error err := by
      intro d init; simp [NameMap.entries, hi, bind, Except.bind]
    unfold NameMap.read at h
    revert h
    cases hd : dtypeFor α <;> cases initial with
    | none => simp [he, bind, Except.bind, pure, Except.pure]
    | some s₀ => cases hs : entriesOf s₀ 0 <;> simp [he, hs, bind, Except.bind]

/-- The file of this convention holding a model's state, over `base` (`NameMap.write`): every tensor
it writes in `as?` if given (a `Float` state of binary32 values written as `F32`); else a tensor the
write starts from `base`'s tensor of that name (`Fill.start`) in that tensor's dtype when it holds
every element exactly (a state read from `base` and saved unchanged gives the tensors of `base` it
writes bit for bit), and every tensor in the state's dtype otherwise. -/
def NameMap.file (m : NameMap) {shapes : List Shape} (s : TensorPack α shapes)
    (as? : Option DType := none) (base : File := { entries := [] }) : Except String File := do
  m.write (← entriesOf s 0) base as?

/-- Write a model's state as a safetensors file of this convention, over `base`
(`NameMap.write`). -/
def NameMap.save (m : NameMap) {shapes : List Shape} (s : TensorPack α shapes)
    (path : System.FilePath) (as? : Option DType := none) (base : File := { entries := [] }) :
    IO Unit := do
  Safetensors.write path (← IO.ofExcept (m.file s as? base))

end State

/-- A model whose `state_dict()` names in the model's order are `names`, in PyTorch's layout: every
slot is one name and no step. -/
def NameMap.pytorch (names : List String) : NameMap :=
  { groups := [.once (names.map fun name => { sources := [name] })],
    metadata := some [("format", "pt")] }

/-! ## Maps that hold their tensors as they are -/

/-- The name a slot writes its tensor under when the file written over holds none of its names:
its first name; none for a tensor the model keeps or the convention does not store. -/
def Slot.name (slot : Slot) : Option String := if slot.keep then none else slot.sources.head?

/-- A slot that holds its tensor as it is: no step and no mirror, and a name unless the model
keeps the tensor, so not a zero slot (a tensor the convention does not store). -/
def Slot.Plain (slot : Slot) : Prop :=
  slot.steps = [] ∧ slot.mirrors = [] ∧ (slot.keep = true ∨ slot.sources ≠ [])

instance : DecidablePred Slot.Plain := fun _ => by unfold Slot.Plain; infer_instance

/-- A map whose slots hold their tensors as they are (`Slot.Plain`: no step, no mirror, no zero
slot) under distinct written names. Its groups, their counts and its kept slots are any. -/
structure NameMap.Plain (m : NameMap) : Prop where
  /-- Every slot holds its tensor as it is. -/
  slots : ∀ slot ∈ m.slots, slot.Plain
  /-- The written names are distinct. -/
  nodup : (m.slots.filterMap Slot.name).Nodup

/-- `NameMap.Plain` is decided slot by slot, the distinct names by `nodupB` (linear). -/
instance (m : NameMap) : Decidable m.Plain :=
  decidable_of_iff ((∀ slot ∈ m.slots, slot.Plain) ∧
      TorchLean.List.nodupB (m.slots.filterMap Slot.name) = true) <| by
    rw [TorchLean.List.nodupB_iff]
    exact ⟨fun ⟨a, b⟩ => ⟨a, b⟩, fun ⟨a, b⟩ => ⟨a, b⟩⟩

/-- The file tensors a plain map writes: each tensor the model does not keep, under its slot's name.
-/
def NameMap.written (slots : List Slot) (es : List Entry) : List Entry :=
  (slots.zip es).filterMap fun (slot, e) => slot.name.map fun n => { e with name := n }

/-- `e'` is `e` under another name: the same dtype, shape and bytes. -/
def Entry.Renames (e e' : Entry) : Prop := ∃ n, e' = { e with name := n }

/-- The first name of a slot, which it writes over a file holding none of its names. -/
private def firstName (slot : Slot) : String := slot.sources.headD ""

private theorem sources_ne_nil {slot : Slot} (hplain : slot.Plain) (hkeep : slot.keep = false) :
    slot.sources ≠ [] := by
  rcases hplain.2.2 with h | h
  · rw [hkeep] at h; cases h
  · exact h

private theorem name_of_plain {slot : Slot} (hplain : slot.Plain) (hkeep : slot.keep = false) :
    slot.name = some (firstName slot) := by
  obtain ⟨first, rest, heq⟩ := List.exists_cons_of_ne_nil (sources_ne_nil hplain hkeep)
  simp only [Slot.name, firstName, hkeep, Bool.false_eq_true, ↓reduceIte, heq, List.head?_cons,
    List.headD_cons]

private theorem targets_plain : ∀ (slots : List Slot) (es : List Entry),
    (∀ slot ∈ slots, slot.Plain) →
    NameMap.targets slots es = (slots.zip es).filter (fun t => !t.1.keep)
  | [], _, _ => by simp [NameMap.targets]
  | _ :: _, [], _ => by simp [NameMap.targets]
  | slot :: slots, e :: es, h => by
    have hrest := targets_plain slots es fun x hx => h x (by simp [hx])
    have hm : slot.mirrors = [] := (h slot (by simp)).2.1
    by_cases hk : slot.keep = true
    · simp [NameMap.targets, hk, hrest]
    · simp [NameMap.targets, hk, hrest, hm]

private theorem written_eq : ∀ (slots : List Slot) (es : List Entry),
    (∀ slot ∈ slots, slot.Plain) →
    NameMap.written slots es = ((slots.zip es).filter (fun t => !t.1.keep)).map
      fun t => { t.2 with name := firstName t.1 }
  | [], _, _ => rfl
  | _ :: _, [], _ => rfl
  | slot :: slots, e :: es, h => by
    have hrest := written_eq slots es fun x hx => h x (by simp [hx])
    unfold NameMap.written at hrest ⊢
    rw [List.zip_cons_cons, List.filterMap_cons, List.filter_cons, hrest]
    by_cases hk : slot.keep = true
    · have hn : slot.name = none := by simp [Slot.name, hk]
      simp only [hn, Option.map_none, hk, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    · have hk' : slot.keep = false := by simpa using hk
      simp only [name_of_plain (h slot (by simp)) hk', Option.map_some, hk', Bool.not_false,
        ↓reduceIte, List.map_cons]

private theorem names_filter : ∀ (slots : List Slot) (es : List Entry),
    (∀ slot ∈ slots, slot.Plain) → slots.length ≤ es.length →
    ((slots.zip es).filter (fun t => !t.1.keep)).map (fun t => firstName t.1) =
      slots.filterMap Slot.name
  | [], _, _, _ => rfl
  | _ :: _, [], _, h => by simp at h
  | slot :: slots, e :: es, h, hlen => by
    have hrest := names_filter slots es (fun x hx => h x (by simp [hx]))
      (by simpa using hlen)
    rw [List.zip_cons_cons, List.filter_cons, List.filterMap_cons]
    by_cases hk : slot.keep = true
    · have hn : slot.name = none := by simp [Slot.name, hk]
      simp only [hn, hk, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hrest]
    · have hk' : slot.keep = false := by simpa using hk
      simp only [name_of_plain (h slot (by simp)) hk', hk', Bool.not_false, ↓reduceIte,
        List.map_cons, hrest]

/-- Writing plain targets into empty fills gives one whole fill per target, under its first name. -/
private theorem foldlM_add : ∀ (ts : List (Slot × Entry)) (fills : Array Fill)
    (pos : Std.HashMap String Nat),
    (∀ t ∈ ts, t.1.steps = [] ∧ t.1.sources ≠ []) →
    (ts.map fun t => firstName t.1).Nodup →
    (∀ t ∈ ts, pos.contains (firstName t.1) = false) →
    ∃ fills' pos', ts.foldlM (Fill.add ∅) (fills, pos) = .ok (fills', pos') ∧
      fills'.toList = fills.toList ++ ts.map fun t => Fill.whole (firstName t.1) t.2
  | [], fills, pos, _, _, _ => ⟨fills, pos, rfl, by simp⟩
  | ⟨⟨sources, steps, keep, mirrors⟩, e⟩ :: ts, fills, pos, hplain, hnodup, hfresh => by
    obtain ⟨hsteps, hne⟩ := hplain ⟨⟨sources, steps, keep, mirrors⟩, e⟩ (by simp)
    simp only at hsteps hne
    subst hsteps
    obtain ⟨first, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
    have hpos : pos[first]? = none :=
      Std.HashMap.getElem?_eq_none_of_contains_eq_false
        (hfresh ⟨⟨first :: rest, [], keep, mirrors⟩, e⟩ (by simp))
    have hfind : (first :: rest).find? (∅ : Std.HashMap String Entry).contains = none := by
      rw [List.find?_eq_none]; simp
    simp only [List.map_cons, List.nodup_cons] at hnodup
    have hfresh' : ∀ t ∈ ts, (pos.insert first fills.size).contains (firstName t.1) = false := by
      intro t ht
      rw [Std.HashMap.contains_insert, hfresh t (by simp [ht]), Bool.or_false]
      apply beq_false_of_ne
      intro heq
      apply hnodup.1
      rw [show firstName ⟨first :: rest, [], keep, mirrors⟩ = first from rfl, heq]
      exact List.mem_map_of_mem ht
    obtain ⟨fills', pos', hfold, hlist⟩ := foldlM_add ts (fills.push (Fill.whole first e))
      (pos.insert first fills.size) (fun t ht => hplain t (by simp [ht])) hnodup.2 hfresh'
    refine ⟨fills', pos', ?_, ?_⟩
    · simp only [List.foldlM_cons, Fill.add, hfind, Option.getD_none, hpos,
        Std.HashMap.getElem?_empty, Option.filter_none, List.isEmpty_nil, ↓reduceIte, Fill.start,
        bind, Except.bind, pure, Except.pure]
      exact hfold
    · rw [hlist, Array.toList_push]
      simp [firstName]

/-- A fill written whole by the state is its tensor, with no file written over and no dtype asked
for. -/
private theorem finish_whole (name : String) (e : Entry) :
    (Fill.whole name e).finish none = .ok { e with name } := by
  simp [Fill.finish, Fill.whole, Fill.dtypes, Fill.render, Except.toOption, pure, Except.pure]

private theorem mapM_finish_whole : ∀ ts : List (Slot × Entry),
    (ts.map fun t => Fill.whole (firstName t.1) t.2).mapM (·.finish none) =
      .ok (ts.map fun t => { t.2 with name := firstName t.1 })
  | [] => rfl
  | t :: ts => by
    simp only [List.map_cons, List.mapM_cons, finish_whole, mapM_finish_whole ts, bind,
      Except.bind, pure, Except.pure]

/-- Writing tensors of every dtype through a plain map, with no file to write over and no dtype
asked for, gives each tensor the model does not keep under its slot's first name, in state order
(`NameMap.written`), whatever the map's groups. -/
theorem NameMap.write_plain {m : NameMap} (hm : m.Plain) {es : List Entry}
    (hlen : m.slots.length = es.length) :
    m.write es = .ok { metadata := m.metadata, entries := NameMap.written m.slots es } := by
  have hindex : File.index { entries := [] } = .ok ∅ := by
    rw [File.index_eq_ok (by simp [File.names])]; simp
  have hts := targets_plain m.slots es hm.slots
  obtain ⟨fills, pos, hfold, hlist⟩ := foldlM_add ((m.slots.zip es).filter (fun t => !t.1.keep))
    #[] ∅
    (by
      intro t ht
      rw [List.mem_filter] at ht
      have hk : t.1.keep = false := by simpa using ht.2
      have hp := hm.slots t.1 (List.of_mem_zip ht.1).1
      exact ⟨hp.1, sources_ne_nil hp hk⟩)
    (by rw [names_filter m.slots es hm.slots (by omega)]; exact hm.nodup)
    (by simp)
  have hlist' : fills.toList = ((m.slots.zip es).filter (fun t => !t.1.keep)).map
      fun t => Fill.whole (firstName t.1) t.2 := by
    rw [hlist]; rfl
  have hentries : (fills.toList.filter fun fill =>
      !(∅ : Std.HashMap String Entry).contains fill.entry.name).mapM (·.finish none) =
      .ok (NameMap.written m.slots es) := by
    simp only [Std.HashMap.contains_empty, Bool.not_false, List.filter_true]
    rw [hlist', written_eq m.slots es hm.slots]
    exact mapM_finish_whole _
  simp only [NameMap.write, ite_eq_left hlen, hindex, hts, bind, Except.bind, pure, Except.pure,
    hfold, List.filterMap_nil, List.nil_append, hentries]
  rfl

private theorem readSlots_plain (index : Std.HashMap String Entry) (dtype : DType) :
    ∀ (slots : List Slot) (es : List Entry), slots.length = es.length →
    (∀ slot ∈ slots, slot.Plain) →
    (∀ t ∈ slots.zip es, t.1.keep = false →
      index[firstName t.1]? = some { t.2 with name := firstName t.1 }) →
    ∃ es', NameMap.readSlots index dtype slots (es.map (·.shape)) es = .ok es' ∧
      List.Forall₂ Entry.Renames es es'
  | [], [], _, _, _ => ⟨[], rfl, .nil⟩
  | [], _ :: _, h, _, _ => by simp at h
  | _ :: _, [], h, _, _ => by simp at h
  | slot :: slots, e :: es, hlen, hplain, hfind => by
    obtain ⟨es', hrest, hall⟩ := readSlots_plain index dtype slots es (by simpa using hlen)
      (fun x hx => hplain x (by simp [hx])) (fun t ht => hfind t (by simp [ht]))
    have hone : ∃ e', slot.fetch index dtype e.shape (e :: es).head? = .ok e' ∧
        Entry.Renames e e' := by
      by_cases hk : slot.keep = true
      · exact ⟨e, by simp [Slot.fetch, hk, Slot.own], e.name, rfl⟩
      · have hk' : slot.keep = false := by simpa using hk
        obtain ⟨hsteps, -, -⟩ := hplain slot (by simp)
        have hget := hfind (slot, e) (by simp) hk'
        obtain ⟨first, rest, heq⟩ :=
          List.exists_cons_of_ne_nil (sources_ne_nil (hplain slot (by simp)) hk')
        simp only [firstName, heq, List.headD_cons] at hget
        refine ⟨{ e with name := first }, ?_, first, rfl⟩
        simp [Slot.fetch, hk', Slot.read, heq, hget, hsteps]
    obtain ⟨e', hread, hren⟩ := hone
    refine ⟨e' :: es', ?_, .cons hren hall⟩
    simp only [NameMap.readSlots, List.map_cons, List.tail_cons, hrest]
    rw [hread]
    rfl

/-- Reading back the file a plain map writes, with no file to write over and no dtype asked for,
gives the tensors that were written, of every dtype: the same dtype, shape and bytes in state
order, under the file's names, a kept tensor from the initial state. -/
theorem NameMap.entries_write {m : NameMap} (hm : m.Plain) {es : List Entry}
    (hlen : m.slots.length = es.length) (dtype : DType) :
    ∃ f es', m.write es = .ok f ∧
      m.entries f (es.map (·.shape)) dtype (initial := es) = .ok es' ∧
      List.Forall₂ Entry.Renames es es' := by
  have hws := written_eq m.slots es hm.slots
  have hnames : (NameMap.written m.slots es).map (·.name) = m.slots.filterMap Slot.name := by
    rw [hws, ← names_filter m.slots es hm.slots (by omega), List.map_map]; rfl
  suffices H : ∀ f : File, f.entries = NameMap.written m.slots es →
      ∃ es', m.entries f (es.map (·.shape)) dtype (initial := es) = .ok es' ∧
        List.Forall₂ Entry.Renames es es' by
    obtain ⟨es', h⟩ := H { metadata := m.metadata, entries := NameMap.written m.slots es } rfl
    exact ⟨_, es', write_plain hm hlen, h⟩
  intro f hfe
  have hnodup : (f.entries.map (·.name)).Nodup := by rw [hfe, hnames]; exact hm.nodup
  obtain ⟨index, hidx⟩ : ∃ index, f.index = .ok index := ⟨_, File.index_eq_ok hnodup⟩
  have hfind : ∀ t ∈ m.slots.zip es, t.1.keep = false →
      index[firstName t.1]? = some { t.2 with name := firstName t.1 } := by
    intro t ht hk
    have hmem : { t.2 with name := firstName t.1 } ∈ f.entries := by
      rw [hfe, hws]
      exact List.mem_map_of_mem (List.mem_filter.mpr ⟨ht, by simp [hk]⟩)
    exact File.index_of_mem hidx hmem
  obtain ⟨es', hread, hall⟩ := readSlots_plain index dtype m.slots es hlen hm.slots hfind
  refine ⟨es', ?_, hall⟩
  have hused : ∀ n ∈ f.names,
      (Std.HashSet.ofList (m.slots.flatMap (Slot.reads index))).contains n = true := by
    intro n hn
    simp only [File.names, hfe, hws, List.map_map, List.mem_map] at hn
    obtain ⟨t, ht, rfl⟩ := hn
    rw [List.mem_filter] at ht
    have hk : t.1.keep = false := by simpa using ht.2
    have hp := hm.slots t.1 (List.of_mem_zip ht.1).1
    have hcont : index.contains (firstName t.1) = true := by
      rw [Std.HashMap.contains_eq_isSome_getElem?, hfind t ht.1 hk]; rfl
    obtain ⟨first, rest, heq⟩ := List.exists_cons_of_ne_nil (sources_ne_nil hp hk)
    rw [show firstName t.1 = first by simp [firstName, heq]] at hcont
    rw [Std.HashSet.contains_ofList, List.contains_iff_mem, List.mem_flatMap]
    refine ⟨t.1, (List.of_mem_zip ht.1).1, ?_⟩
    simp [Slot.reads, hk, heq, hcont, firstName]
  have hempty : f.names.filter (fun n =>
      !(Std.HashSet.ofList (m.slots.flatMap (Slot.reads index))).contains n &&
        !m.ignore.any (matchesPattern · n)) = [] := by
    rw [List.filter_eq_nil_iff]
    intro n hn
    simp [hused n hn]
  have hlen' : m.slots.length = (es.map (·.shape)).length := by rw [List.length_map]; exact hlen
  simp only [NameMap.entries, hidx, ite_eq_left hlen', hread, hempty, List.isEmpty_nil, ↓reduceIte,
    bind, Except.bind, pure, Except.pure]

section State

variable {α : Type} [Storage α] [Checkpoint.Encoding α]

private theorem entriesOf_shape : ∀ {shapes : List Shape} {s : TensorPack α shapes} {i : Nat}
    {es : List Entry}, entriesOf s i = .ok es → es.map (·.shape) = shapes
  | [], .nil, _, es, h => by simp only [entriesOf, Except.ok.injEq] at h; subst h; rfl
  | _ :: _, .cons t ts, i, es, h => by
    simp only [entriesOf, bind, Except.bind] at h
    split at h
    · cases h
    · next e he =>
      split at h
      · cases h
      · next rest hrest =>
        simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        simp [(entryOf_fields he).2, entriesOf_shape hrest]

private theorem packOf_entriesOf
    (hword : ∀ x : α, Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) =
      (.ok x : Except String α)) :
    ∀ {shapes : List Shape} {s : TensorPack α shapes} {i : Nat} {es es' : List Entry},
    entriesOf s i = .ok es → List.Forall₂ Entry.Renames es es' → packOf shapes es' = .ok s
  | [], .nil, _, es, _, h, hall => by
    simp only [entriesOf, Except.ok.injEq] at h
    subst h
    cases hall
    rfl
  | _ :: _, .cons t ts, i, es, es', h, hall => by
    simp only [entriesOf, bind, Except.bind] at h
    split at h
    · cases h
    · next e he =>
      split at h
      · cases h
      · next rest hrest =>
        simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        cases hall with
        | cons hren hall =>
          obtain ⟨n, rfl⟩ := hren
          simp only [packOf, tensorOf_entryOf hword he n, packOf_entriesOf hword hrest hall,
            bind, Except.bind, pure, Except.pure]

/-- Reading back the file a plain map writes of a model's state, with no file to write over and no
dtype asked for, gives the state, for every scalar type with a safetensors dtype whose words decode
to the scalars they encode, whatever the map's groups (its kept slots from the state given as the
initial one). -/
theorem NameMap.read_file {m : NameMap} (hm : m.Plain) {d : DType} (hd : dtypeFor α = .ok d)
    (hword : ∀ x : α, Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) =
      (.ok x : Except String α))
    {shapes : List Shape} {s : TensorPack α shapes} {f : File} (h : m.file s = .ok f) :
    m.read shapes f (initial := some s) = .ok s := by
  unfold NameMap.file at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  · next es hes =>
    by_cases hlen : m.slots.length = es.length
    · obtain ⟨f', es', hw, hread, hall⟩ := m.entries_write hm hlen d
      rw [hw] at h
      cases h
      rw [entriesOf_shape hes] at hread
      simp only [NameMap.read, hes, hd, hread, bind, Except.bind]
      exact packOf_entriesOf hword hes hall
    · simp [NameMap.write, hlen] at h
      cases h

end State

/-- The identity map of distinct names holds its tensors as they are. -/
theorem NameMap.pytorch_plain {names : List String} (h : names.Nodup) :
    (NameMap.pytorch names).Plain where
  slots := by simp [NameMap.slots, NameMap.pytorch, Group.slots, Slot.Plain]
  nodup := by
    have hs : (NameMap.pytorch names).slots =
        names.map fun name => ({ sources := [name] } : Slot) := by
      simp [NameMap.slots, NameMap.pytorch, Group.slots]
    have hname : (Slot.name ∘ fun name : String => ({ sources := [name] } : Slot)) = some :=
      funext fun _ => rfl
    rw [hs, List.filterMap_map, hname, List.filterMap_some]
    exact h

private theorem readSlots_initial (index : Std.HashMap String Entry) (dtype : DType) :
    ∀ (slots : List Slot) (targets : List (List Nat)) (i₁ i₂ : List Entry),
    (∀ slot ∈ slots, slot.keep = false) →
    NameMap.readSlots index dtype slots targets i₁ = NameMap.readSlots index dtype slots targets i₂
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, _ => rfl
  | _ :: _, [], _, _, _ => rfl
  | slot :: slots, _ :: targets, i₁, i₂, h => by
    simp only [NameMap.readSlots, Slot.fetch, h slot (by simp), Bool.false_eq_true, ↓reduceIte,
      readSlots_initial index dtype slots targets i₁.tail i₂.tail fun x hx => h x (by simp [hx])]

private theorem entries_initial {m : NameMap} (hkeep : ∀ slot ∈ m.slots, slot.keep = false)
    (f : File) (shapes : List (List Nat)) (dtype : DType) (strict : Bool) (i₁ i₂ : List Entry) :
    m.entries f shapes dtype strict i₁ = m.entries f shapes dtype strict i₂ := by
  have h := fun index => readSlots_initial index dtype m.slots shapes i₁ i₂ hkeep
  simp only [NameMap.entries, h]

/-- The identity map of distinct names writes tensors of every dtype, with no file to write over
and no dtype asked for, and reads them back. -/
theorem NameMap.entries_write_pytorch {names : List String} (h : names.Nodup) {es : List Entry}
    (hlen : names.length = es.length) (dtype : DType) :
    ∃ f es', (NameMap.pytorch names).write es = .ok f ∧
      (NameMap.pytorch names).entries f (es.map (·.shape)) dtype (initial := es) = .ok es' ∧
      List.Forall₂ Entry.Renames es es' :=
  (NameMap.pytorch names).entries_write (NameMap.pytorch_plain h)
    (by simpa [NameMap.slots, NameMap.pytorch, Group.slots] using hlen) dtype

/-- Reading back the identity map's file of a model's state, with no file to write over and no dtype
asked for, gives the state, for every scalar type with a safetensors dtype whose words decode to the
scalars they encode. -/
theorem NameMap.read_file_pytorch {α : Type} [Storage α] [Checkpoint.Encoding α]
    {names : List String} (hnames : names.Nodup) {d : DType} (hd : dtypeFor α = .ok d)
    (hword : ∀ x : α, Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) =
      (.ok x : Except String α))
    {shapes : List Shape} {s : TensorPack α shapes} {f : File}
    (h : (NameMap.pytorch names).file s = .ok f) :
    (NameMap.pytorch names).read shapes f = .ok s := by
  have hread := (NameMap.pytorch names).read_file (NameMap.pytorch_plain hnames) hd hword h
  have hkeep : ∀ slot ∈ (NameMap.pytorch names).slots, slot.keep = false := by
    simp [NameMap.slots, NameMap.pytorch, Group.slots]
  unfold NameMap.read at hread ⊢
  simp only [bind, Except.bind, pure, Except.pure] at hread ⊢
  split at hread
  · cases hread
  · next es _ =>
    simp only [hd] at hread ⊢
    rw [entries_initial hkeep f shapes d true [] es]
    exact hread

end TorchLean.Checkpoint.Safetensors
