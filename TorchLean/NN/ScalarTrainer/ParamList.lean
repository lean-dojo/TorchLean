/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Parameters
public import TorchLean.NN.Session
public import TorchLean.Tensor.TensorPack
public import TorchLean.NN.StateRole

/-!
# Trainer Parameters

Mutable, shape-indexed parameter storage for the Torch-style trainer. A parameter value may keep a
CUDA mirror, and every read or write goes through a `Param` operation that names the copy it uses,
host or device.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- A dependent pack of mutable parameters indexed by their tensor shapes. -/
abbrev ParamList (α : Type) [Storage α] : List Shape → Type := Pack (Param α)

namespace ParamList

/-- Parameter storage in list order, retaining `none` at every frozen slot. -/
def optimizerStorage {α : Type} [Storage α] {ss : List Shape}
    (parameters : ParamList α ss) : Array (Option (Param.Cells α)) :=
  let rec
    /-- Append the storage of each remaining parameter to the array, `none` for a frozen one. -/
    collect : {shapes : List Shape} → ParamList α shapes →
        Array (Option (Param.Cells α)) →
        Array (Option (Param.Cells α))
      | [], .nil, storages => storages
      | _ :: _, .cons parameter rest, storages =>
          collect rest
            (storages.push (if parameter.requiresGrad then some parameter.cells else none))
  collect parameters #[]

/--
Map each trainable slot to the first trainable slot sharing all its mutable storage cells.

Frozen slots map to `none`, and indices count every slot of the list, frozen ones included.
Optimizer updates and checkpoint schemas share this alias map. Storage identity never inspects
tensor elements.

Each call rebuilds the reference index from the list, so a change in the alias layout shows at the
next call, and the index avoids pairwise identity checks among independent storages.
-/
def canonicalSlotIndices {α : Type} [Storage α] {ss : List Shape}
    (parameters : ParamList α ss) : IO (Array (Option Nat)) :=
  Param.Cells.canonicalIndices (optimizerStorage parameters)

/--
Allocate mutable parameters from a shape-indexed pack, such as tensors or initializers, and the
roles of the state tensors, one per parameter, every parameter trainable by default. `make` builds
each parameter from its entry and whether its role is trainable (`StateRole.requiresGrad`). For a
pack of tensors it defaults to `Param.create`, which holds the tensor; `ParamList.ofPlan` passes
`Init.Source.toParam`.
-/
def ofPack {α : Type} [Storage α] {F : Shape → Type} {ss : List Shape}
    (values : Pack F ss) (roles : StateRoles ss := .all .trainable)
    (make : {s : Shape} → F s → Bool → IO (Param α s) := by
      exact fun value flag => Param.create value (requiresGrad := flag)) :
    IO (ParamList α ss) :=
  let rec
    /-- Allocate the remaining parameters, each with the flag of its role. -/
    go : {shapes : List Shape} → Pack F shapes → StateRoles shapes → IO (ParamList α shapes)
      | [], .nil, .nil => pure .nil
      | _ :: _, .cons value rest, .cons role roles => do
          let param ← make value role.requiresGrad
          pure (.cons param (← go rest roles))
  go values roles

/-- Read the trainability mask in parameter order. -/
def requiresGradArray {α : Type} [Storage α] :
    {ss : List Shape} → ParamList α ss → Array Bool := fun parameters =>
  let rec
    /-- Append the flag of each remaining parameter to the array. -/
    collect : {shapes : List Shape} → ParamList α shapes → Array Bool → Array Bool
      | [], .nil, flags => flags
      | _ :: _, .cons parameter rest, flags => collect rest (flags.push parameter.requiresGrad)
  collect parameters #[]

/-- Read parameter values after synchronizing any current device values to the host. -/
def values {α : Type} [Storage α] [TensorTransfer α] :
    {ss : List Shape} → ParamList α ss → IO (TensorPack α ss)
  | [], .nil => pure .nil
  | shape :: shapes, .cons param params => do
      Param.syncToHost (α := α) (sh := shape) param
      pure (.cons (← Param.getHostValue param)
        (← values (α := α) (ss := shapes) params))

/-- A parameter's entries as binary64 values, row-major: the values `values` returns, read
as `Float` (`TensorTransfer.readFloatTensor`). A current device value is not copied to the host when
the scalar is binary32 or binary64: the buffer is read with `Buffer.toFloatArray`, and a
binary32 value goes through `Float.toFloat32` and back, as the host tensor's download and read
would take it, in one unboxed pass. -/
def flatValue {α : Type} [Storage α] [TensorTransfer α] {sh : Shape}
    (param : Param α sh) : IO FloatArray := do
  let dtype? := TensorTransfer.dtype? (α := α)
  let direct := (TensorTransfer.encoding? (α := α)).isNone &&
    (dtype? == some .float32 || dtype? == some .float64)
  if direct then
    if let .device buffer := ← param.residency.get then
      unless (LibTorch.Buffer.dtype buffer).isExactlyRepresentableIn
          (← TensorTransfer.dtype (α := α)) do
        throw <| IO.userError "torch: native buffer dtype does not match the requested scalar"
      let values := LibTorch.Buffer.toFloatArray buffer
      unless values.size = Shape.size sh do
        throw <| IO.userError <| s!"torch: cuda: bad buffer length (expected " ++
          s!"{Shape.size sh}, got {values.size})"
      if dtype? == some .float32 then
        -- A download widens every binary32 value exactly; only a NaN's word can change on the way
        -- back through `Float.toFloat32`, so only NaNs are rewritten.
        let mut out := values
        for k in [:out.size] do
          let x := out.get! k
          if x.isNaN then out := out.set! k x.toFloat32.toFloat
        return out
      return values
  Param.syncToHost (α := α) (sh := sh) param
  let value ← Param.getHostValue param
  match TensorTransfer.toFloatArray? (α := α) with
  | some flatten => pure (flatten value)
  | none =>
    pure ((← TensorTransfer.readFloatTensor value).to FloatArray)

/-- Every parameter's entries as binary64 values, row-major, handed to `visit` in list order
(`flatValue`), one parameter at a time, so that only one parameter's values are held: a
binary32 or binary64 parameter updated on a GPU is read from the device without building a host
tensor, and an alias is read once per slot. -/
def forFlatValues {α : Type} [Storage α] [TensorTransfer α] :
    {ss : List Shape} → ParamList α ss → (FloatArray → IO Unit) → IO Unit
  | [], .nil, _ => pure ()
  | shape :: shapes, .cons param params, visit => do
      visit (← flatValue (α := α) (sh := shape) param)
      forFlatValues (α := α) (ss := shapes) params visit

/-- Replace host parameter values from an ordered tensor pack. -/
def setValues {α : Type} [Storage α] :
    {ss : List Shape} → ParamList α ss → TensorPack α ss → IO Unit
  | [], .nil, .nil => pure ()
  | shape :: shapes, .cons param params, .cons value values => do
      Param.setHostValue (α := α) (sh := shape) param value
      setValues (α := α) (ss := shapes) params values

/-- The action that puts every entry of `parameters` whose `requiresGrad` `keep` accepts back as it
is now (`save`, `saveBuffers`). -/
private def saveIf {α : Type} [Storage α] (keep : Bool → Bool) :
    {ss : List Shape} → ParamList α ss → IO (IO Unit)
  | [], .nil => pure (pure ())
  | _ :: shapes, .cons param params => do
      let restore ← saveIf keep (α := α) (ss := shapes) params
      if keep param.requiresGrad then
        let residency := match ← param.residency.get with
          | .provider fetch _ => Param.Residency.provider fetch none
          | residency => residency
        pure do
          param.residency.set residency
          restore
      else pure restore

/-- The action that restores every entry of `parameters`, both the parameters that take a gradient
and the buffers, to its current residency: its host copy, device mirror, source or provider. A
forward's buffer update (`SomeParam.set`) and an update (`Param.setCUDAValue`,
`Param.setHostValue`) replace the residency and never write into the values it held, so the saved
residency keeps them and no tensor is copied. A provider is put back without the host copy that a
readback cached, since its owner can change the value it provides in the meantime; the next host
read fetches it again. The trainers save the entries before a step and put them back when the step
fails (`ScalarTrainer.saveStep`). -/
@[no_expose] def save {α : Type} [Storage α] {ss : List Shape} (parameters : ParamList α ss) :
    IO (IO Unit) :=
  saveIf (fun _ => true) parameters

/-- The action that restores every buffer of `parameters` (an entry that takes no gradient) to its
current residency, as `save` does for every entry; updates to the parameters that take a gradient
are kept.
The eager trainer saves the buffers of the parameters that a step records on before each forward,
since the forward can update them. -/
@[no_expose] def saveBuffers {α : Type} [Storage α] {ss : List Shape}
    (parameters : ParamList α ss) : IO (IO Unit) :=
  saveIf (!·) parameters

/--
Sum occurrence gradients at their canonical parameter slots, in list order.

Frozen slots contribute nothing. The first gradient at a slot is used unchanged, with no addition to
a zero, so a parameter with no aliases gets the same arithmetic as an ordinary update. Every shape
and index check happens here, before the caller mutates any parameter.
-/
def canonicalGradients {α : Type} [Storage α] [Add α] {ss : List Shape}
    (slots : Array (Option Nat)) (gradients : TensorPack α ss) :
    IO (Array (Option (SomeTensor α))) := do
  unless slots.size = ss.length do
    throw <| IO.userError "torch: canonical parameter map length mismatch"
  let rec
    /-- Add each remaining gradient into the sum at its canonical slot, given the index of the first
    remaining slot. -/
    collect : {shapes : List Shape} → TensorPack α shapes → Nat →
        Array (Option (SomeTensor α)) → IO (Array (Option (SomeTensor α)))
      | [], .nil, _, sums => pure sums
      | shape :: _, .cons gradient rest, index, sums => do
          let some slot := slots[index]?
            | throw <| IO.userError "torch: canonical parameter slot missing"
          let sums ← match slot with
            | none => pure sums
            | some canonical => do
                unless canonical ≤ index && slots[canonical]? == some (some canonical) do
                  throw <| IO.userError "torch: invalid canonical parameter slot"
                let some previous := sums[canonical]?
                  | throw <| IO.userError "torch: canonical gradient slot out of bounds"
                let combined ← match previous with
                  | none => pure (SomeTensor.ofTensor gradient)
                  | some previous =>
                      if h : previous.shape = shape then
                        pure <| SomeTensor.ofTensor <|
                          Tensor.zipWith (· + ·) (previous.cast h) gradient
                      else
                        throw <| IO.userError "torch: canonical gradient shape mismatch"
                pure (sums.set! canonical (some combined))
          collect rest (index + 1) sums
  collect gradients 0 (Array.replicate ss.length none)

/-- Read one canonical gradient, checking its runtime shape. -/
def canonicalGradient {α : Type} [Storage α] (shape : Shape)
    (sums : Array (Option (SomeTensor α))) (index : Nat) : IO (Tensor α shape) := do
  let some (some gradient) := sums[index]?
    | throw <| IO.userError "torch: canonical gradient missing"
  if h : gradient.shape = shape then
    pure (gradient.cast h)
  else
    throw <| IO.userError "torch: canonical gradient shape mismatch"

/-- Give each parameter of `copies` the CUDA value of its parameter in `parameters`
(`Param.getCUDAValue`), copied to CUDA device `device` without passing through the host
(`Buffer.toDevice`). -/
def copyTo {α : Type} [Storage α] [TensorTransfer α] (device : UInt32) :
    {ss : List Shape} → ParamList α ss → ParamList α ss → IO Unit
  | [], .nil, .nil => pure ()
  | _ :: _, .cons parameter rest, .cons copy copies => do
    let value ← Param.getCUDAValue parameter
    Param.setCUDAValue copy { value with buffer := value.buffer.toDevice device }
    copyTo device rest copies

/-- The CUDA devices of the parameters' CUDA values (`Param.getCUDAValue`), in parameter order. -/
def devices {α : Type} [Storage α] [TensorTransfer α] :
    {ss : List Shape} → ParamList α ss → IO (Array UInt32)
  | [], .nil => pure #[]
  | _ :: _, .cons parameter rest => do
    pure (#[(← Param.getCUDAValue parameter).buffer.device] ++ (← devices rest))

end ParamList
end TorchLean
