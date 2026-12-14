/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Transfer
public import TorchLean.NN.Session.Config

/-!
# Parameter Mirrors

A CUDA update makes the device value current (`Param.Residency.device`), and it is downloaded only
where host code needs the value, such as a parameter readback or a `use` on a CPU session. Writing a
host value drops the device copy, and the CUDA snapshots recorded from it stay valid.

A parameter can also read its value from a provider (`Param.setProvider`): an action of the
parameter's owner that produces the value as a device buffer each time it is needed, for a value
the owner keeps in another form. Such a parameter keeps no mirror of its own.

A device copy is a buffer of the CUDA tape, uploaded and downloaded by the conversions of
`TorchLean.NN.LibTorch.Transfer`, so this part of the session front end imports that module.
-/

public section

namespace TorchLean

/-- The host tensor of the device buffer `buffer` of a parameter of shape `sh`; `what` begins the
error of a buffer of another shape. -/
private def Param.download {α : Type} [Storage α] [TensorTransfer α] (sh : Shape)
    (buffer : LibTorch.SomeBuffer) (what : String) : IO (Tensor α sh) := do
  let value ← TensorTransfer.ofSomeBuffer (α := α) buffer
  if h : value.shape = sh then pure (value.cast h)
  else throw <| IO.userError s!"torch: {what} shape {value.shape}, not {sh}"

/--
Put the current value of a parameter on the host, when it is not there.

Training keeps parameters on the device. Public readback and a CPU session's `use` call this before
Lean code sees the host tensor. A device value is downloaded and kept as the host value's device
copy. Unconverted initial values (`Param.Residency.source`) are converted
(`TensorTransfer.ofFloatTensor`), as eager creation would have done. A provider's buffer is
downloaded and the host copy cached. A buffer of the wrong shape is an error; a parameter with no
value stays without one.
-/
def Param.syncToHost {α : Type} [Storage α] [TensorTransfer α] {sh : Shape}
    (p : Param α sh) : IO Unit := do
  let r ← p.residency.get
  if r.host?.isSome then return
  match r with
  | .source values => p.residency.set (r.synced (← TensorTransfer.ofFloatTensor values))
  | .device buffer =>
      p.residency.set
        (r.synced (← Param.download sh { shape := sh, buffer } "a CUDA parameter has"))
  | .provider fetch _ =>
      p.residency.set (r.synced (← Param.download sh (← fetch) "a parameter's provider returned"))
  | _ => pure ()

/-- Make `any` the current value of a parameter, on its device. The host value, the source and the
provider are dropped. A buffer of another shape is an error.

Replacing the residency drops only its previous references, so recorded snapshots stay valid.
Another scope must not force-release the incoming buffer afterwards, so an owned tape intermediate
needs a copy, or that scope must hand its release responsibility over.
-/
def Param.setCUDAValue {α : Type} [Storage α] {sh : Shape} (p : Param α sh)
    (any : LibTorch.SomeBuffer) : IO Unit := do
  unless any.shape == sh do
    throw <| IO.userError <|
      s!"torch: CUDA param update shape mismatch (expected {sh}, got {any.shape})"
  p.residency.modify (·.setDevice any.buffer)

/-- Make `v` the current value of a parameter, on the host. The device copy, the source and the
provider are dropped; CUDA snapshots recorded from the device copy stay valid. -/
def Param.setHostValue {α : Type} [Storage α] {sh : Shape}
    (p : Param α sh) (v : Tensor α sh) : IO Unit :=
  p.residency.modify (·.setHost v)

/-- Make `fetch` the provider of a parameter: from now on the parameter's value is the device
buffer `fetch` produces, of the parameter's shape and on the selected device. The value the
parameter held is dropped. The owner of the value calls this again after it changes the value,
which drops a host copy that a readback cached in between (`Param.syncToHost`). -/
def Param.setProvider {α : Type} [Storage α] {sh : Shape} (p : Param α sh)
    (fetch : IO LibTorch.SomeBuffer) : IO Unit :=
  p.residency.modify (·.setProvider fetch)

/-- The current value of a parameter as a device buffer. A host value without a device copy, or
the unconverted initial values (`Param.Residency.source`) straight from their binary64 entries,
are uploaded and the buffer kept; the native upload rounds the source to the buffer's dtype as it
would the host value's widened entries.

A parameter with a provider returns the provider's buffer and does not keep it: the owner keeps the
value, and the caller holds this copy as long as it uses it. A provider's buffer of the wrong shape
or length is an error, and so is a parameter with no value.

The returned buffer is shared with the parameter. A caller may keep it as a recorded snapshot,
because replacing the residency later drops only the parameter's reference.

`dtype? := some dtype` returns the value converted to `dtype` instead (`Buffer.cast`), such as the
value of a leaf of a mixed-precision session in its compute dtype (`Session.use`): a new buffer
of the entries rounded once to `dtype` when the value has another dtype, and the shared buffer
itself when it has `dtype`. The parameter's buffer keeps its dtype either way.
-/
def Param.getCUDAValue {α : Type} [Storage α] [TensorTransfer α] {sh : Shape}
    (p : Param α sh) (dtype? : Option LibTorch.DType := none) : IO LibTorch.SomeBuffer := do
  let rounded (value : LibTorch.SomeBuffer) : LibTorch.SomeBuffer := match dtype? with
    | some dtype => { value with buffer := LibTorch.Buffer.cast value.buffer dtype }
    | none => value
  let r ← p.residency.get
  let validate (what : String) (any : LibTorch.SomeBuffer) : IO LibTorch.SomeBuffer :=
    IO.ofExcept <| (LibTorch.SomeBuffer.validate any).mapError fun message =>
      IO.userError s!"torch: {what}: {message}"
  match r with
  | .host _ (some buffer) | .device buffer =>
      rounded <$> validate "a CUDA parameter" { shape := sh, buffer }
  | .provider fetch _ =>
      let fetched ← fetch
      unless fetched.shape == sh do
        throw <| IO.userError <|
          s!"torch: a parameter's provider returned shape {fetched.shape}, not {sh}"
      rounded <$> validate "a parameter's provider" fetched
  | .host value none =>
      let uploaded ← TensorTransfer.toSomeBuffer (α := α) (s := sh) value
      p.residency.set (r.uploaded uploaded.buffer)
      pure (rounded uploaded)
  | .source values =>
      let buffer ← LibTorch.Buffer.ofFloatArrayIO values.buffer (← TensorTransfer.dtype (α := α))
      p.residency.set (r.uploaded buffer)
      pure (rounded { shape := sh, buffer })
  | .empty => throw <| IO.userError "torch: this CUDA parameter has no value yet"

namespace SomeParam

variable {α : Type} [Storage α]

/-- Make `v` the current host value after checking its runtime shape (`Param.setHostValue`). -/
def set (p : SomeParam α) (v : SomeTensor α) : IO Unit := do
  if h : v.shape = p.shape then Param.setHostValue p.param (v.cast h)
  else
    throw <| IO.userError <|
      s!"torch: param update shape mismatch (expected {p.shape}, got {v.shape})"

/-- Make the buffer `v` the current device value (`Param.setCUDAValue`, which checks the shape).

The supplied buffer can be shared through Lean references, but no other owner may force-release
it while the parameter or a recorded snapshot uses it. Before a scope-owned tape intermediate is
installed, it needs a handle released on its own (`Buffer.copy`) or a transfer of that scope's
release responsibility.
-/
def setCUDA (p : SomeParam α) (v : LibTorch.SomeBuffer) : IO Unit :=
  Param.setCUDAValue p.param v

end SomeParam

/-! ## Transitions

Each write replaces the residency as a whole, whatever held the value before. -/

namespace Param.Residency

variable {α : Type} [Storage α] {s : Shape}

theorem host?_setHost (v : Tensor α s) (r : Residency α s) : (r.setHost v).host? = some v := rfl

theorem host?_setDevice (b : LibTorch.Buffer) (r : Residency α s) :
    (r.setDevice b).host? = none := rfl

theorem host?_setProvider (f : IO LibTorch.SomeBuffer) (r : Residency α s) :
    (r.setProvider f).host? = none := rfl

theorem host?_synced (v : Tensor α s) (r : Residency α s) : (r.synced v).host? = some v := by
  cases r <;> rfl

/-- An upload does not change the host value. -/
theorem host?_uploaded (b : LibTorch.Buffer) (r : Residency α s) :
    (r.uploaded b).host? = r.host? := by
  cases r <;> rfl

end Param.Residency

end TorchLean
