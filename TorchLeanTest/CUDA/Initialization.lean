/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.Gradient
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
import TorchLean.Tensor.Tactic.Init
public import Aesop.BuiltinRules

/-!
# Initial parameters on CPU and CUDA

A model starts from the same parameter bits on every device. The trainer, the Module API's
objectives and `nn.Module`, of a sequential or an indexed model, allocate the model's plan with
`ParamList.ofPlan`, which rounds each seeded `Float` value once to the scalar type, and on CUDA
fills zeros and ones on the device and uploads the other values (`Init.Source.toParam`). The checks
build models that use every seeded scheme, with tensors larger than one generation chunk,
instantiate them on the CPU and on CUDA through each API in every native format, and read every
CUDA parameter back from its device buffer. A `Trainer.open` session in each format must hold the
same values, so that each branch of `open` is checked to convert with its format's `ofFloatTensor`.

On CUDA the Module API keeps binary32 and binary64 initial values unconverted until first used
(`Param.Residency.source`) and uploads their binary64 entries directly. The device values above
check that against the CPU's rounding; `checkUploadParity` checks LibTorch's binary32 upload of raw
binary64 entries against the upload of the same entries rounded by `Float.toFloat32` first, word for
word, on hard values; `checkSaveBeforeUse` saves a binary32 objective before its first step.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Initialization
open TorchLean

open FloatLib.Floats.Native (Half BFloat16)
open TorchLeanTest.Harness.Gradient (packBits)

/-- Xavier, Kaiming, normal, uniform, zero and one initial values, on a leading batch axis. The
first weight has 76800 entries, more than one generation chunk. -/
def initializerModel : nn.Builder (nn.Sequential [4, 256] [4, 3]) :=
  nn.Sequential![
    nn.linear 256 300 (batchShape := [4]),
    nn.layerNorm (batchShape := [4]) (normalized := [300]),
    nn.op (.gelu .tanh),
    nn.linear 300 12 (batchShape := [4])
      (config := { weightInit? := some (.normal 0.0 0.02),
                   biasInit := .uniform (-0.1) 0.1 }),
    nn.linear 12 3 (batchShape := [4])
      (config := { weightInit? := some (.kaimingUniform 12) })]

/-- Cross-entropy along the classes of `initializerModel`'s output. -/
def classLoss : autograd.Model.Loss [4, 3] (.value [4, 3]) := .crossEntropy 1

/-- A table of 76800 standard normal entries looked up by four token indices. -/
def embeddingModel : nn.IndexedModel [4] [4, 256] (Fin 300) :=
  (nn.build 1 (nn.embedding 300 256)).toIndexedModel [4]

/-- The parameters as their device buffers hold them, uploading any that has no buffer yet as the
first training step would. -/
def deviceValues {α : Type} [Storage α] [TensorTransfer α] :
    {shapes : List Shape} → ParamList α shapes → IO (TensorPack α shapes)
  | [], .nil => pure .nil
  | shape :: _, .cons parameter rest => do
      let value ← Param.getCUDAValue parameter
      let tensor ← TensorTransfer.ofBuffer (α := α) (s := shape) value.buffer
      pure (.cons tensor (← deviceValues rest))

/-- Fail unless the CUDA bits of `label` are the CPU bits. -/
def same (label : String) (cpu cuda : Array UInt64) : IO Unit := do
  unless cpu.size == cuda.size do
    throw <| IO.userError s!"{label}: {cuda.size} CUDA parameters, {cpu.size} on the CPU"
  let differing := (cpu.zip cuda).foldl (fun n (x, y) => if x == y then n else n + 1) 0
  unless differing == 0 do
    throw <| IO.userError s!"{label}: {differing} of {cpu.size} initial parameters differ \
      between the CPU and CUDA"

/-- `nn.Module`, the Module API's objective, the trainer's runner, a `Trainer.open` session in
`precision`, and `nn.Module` of an indexed model on CUDA, against the same API on the CPU, in the
scalar `α`. -/
def check (α : Type) [Storage α] [Context α] [FromFloat α]
    [TensorTransfer α] (name : String) (precision : Precision) : IO Unit := do
  let built := nn.build 1 initializerModel
  let cpu ← nn.Module.instantiate built {} (α := α)
  let reference ← packBits (← cpu.state)
  let cuda ← nn.Module.instantiate built { backend := .maintained .cuda } (α := α)
  same s!"nn.Module {name}" reference
    (← packBits (← deviceValues cuda.stateRef))
  let objective ← TorchLean.nn.ObjectiveModule.instantiate
      (classLoss.toObjectiveDef built.toModel)
    { backend := .maintained .cuda } (α := α)
  same s!"Module objective {name}" reference
    (← packBits (← deviceValues (ScalarTrainer.state objective)))
  let runner ← TorchLean.Trainer.Runner.instantiate (indices := none) built classLoss
    { backend := .maintained .cuda } (α := α)
  let runnerObjective := TorchLean.Trainer.Runner.objectiveModule runner
  same s!"trainer {name}" reference
    (← packBits (← deviceValues (ScalarTrainer.state runnerObjective)))
  -- Adam settings every format can hold: bfloat16 rounds 0.999 to 1, binary16 rounds 1e-8 to 0.
  let optimizer := optim.adam { lr := 0.001, betas := (0.9, 0.95), eps := 1e-4 }
  let session ← (Trainer.create built { backend := .maintained .cuda, precision, optimizer }).open
  same s!"Trainer.open {name}" reference
    (← packBits (← session.state))
  let cpuIndexed ← nn.Module.create embeddingModel {} (α := α)
  let cudaIndexed ← nn.Module.create embeddingModel { backend := .maintained .cuda } (α := α)
  same s!"indexed nn.Module {name}" (← packBits (← cpuIndexed.state))
    (← packBits (← deviceValues cudaIndexed.stateRef))

/-- Signed zeros, the binary32 subnormal, normal and overflow boundaries with their ties, ties
between normal neighbours, infinities, and NaNs with payloads and signs, as binary64 values. -/
def hardValues : Array Float :=
  let p (e : Int) : Float := Float.scaleB 1 e
  #[0, -0.0, 1, -1, 0.1, -0.1, p (-149), p (-150), 3 * p (-151), p (-149) + p (-150),
    p (-126), p (-126) - p (-150), p (-126) - p (-151), 1 + p (-24), 1 + 3 * p (-24),
    -(1 + p (-24)), (2 - p (-23)) * p 127, (2 - p (-24)) * p 127, (2 - p (-25)) * p 127, 1e39,
    -1e39, (1 : Float) / 0, -(1 : Float) / 0, (0 : Float) / 0, Float.ofBits 0x7FF0000000000001,
    Float.ofBits 0xFFF4000000ABCDEF, Float.ofBits 0x7FF80000DEADBEEF,
    Float.ofBits 0xFFF8000000000000]

/-- LibTorch's binary32 upload of raw binary64 entries, as a deferred parameter uploads its initial
values, against the upload of the entries rounded by `Float.toFloat32` and widened, as an eagerly
converted parameter uploaded them: the device words must agree, at lengths with vector tails. -/
def checkUploadParity : IO Unit := do
  for n in [1, 3, 7, 8, 15, 16, 17, 31, 33, 100, 1000] do
    let values : FloatArray := ⟨(Array.range n).map fun k => hardValues[k % hardValues.size]!⟩
    let rounded : FloatArray := ⟨values.data.map fun x => x.toFloat32.toFloat⟩
    let direct ← TorchLean.LibTorch.Buffer.toBytesIO
      (← TorchLean.LibTorch.Buffer.ofFloatArrayIO values .float32) .float32
    let eager ← TorchLean.LibTorch.Buffer.toBytesIO
      (← TorchLean.LibTorch.Buffer.ofFloatArrayIO rounded .float32) .float32
    unless direct == eager do
      throw <| IO.userError s!"binary32 upload of {n} raw binary64 entries differs from the \
        upload of the entries rounded on the host"

/-- The parameters that still hold only their unconverted initial values. -/
def deferred {α : Type} [Storage α] : {shapes : List Shape} → ParamList α shapes → IO ℕ
  | [], .nil => pure 0
  | _ :: _, .cons parameter rest => do
      pure ((if (← parameter.residency.get) matches .source _ then 1 else 0) + (← deferred rest))

/-- A binary32 objective saved before its first step: on CUDA its trainable parameters hold only
their unconverted initial values, saving converts them, and the file must have the CPU objective's
bytes. -/
def checkSaveBeforeUse : IO Unit := IO.FS.withTempDir fun directory => do
  let definition := classLoss.toObjectiveDef (nn.build 1 initializerModel).toModel
  let cpu ← TorchLean.nn.ObjectiveModule.instantiate definition {} (α := Float32)
  let cuda ← TorchLean.nn.ObjectiveModule.instantiate definition { backend := .maintained .cuda }
    (α := Float32)
  let parameters := ScalarTrainer.state cuda
  unless 0 < (← deferred parameters) do
    throw <| IO.userError "binary32 objective on CUDA: no parameter kept its initial values"
  TorchLean.Checkpoint.State.save (← cpu.state) (directory / "cpu")
  TorchLean.Checkpoint.State.save (← cuda.state) (directory / "cuda")
  unless (← deferred parameters) == 0 do
    throw <| IO.userError "binary32 objective on CUDA: saving left initial values unconverted"
  unless (← IO.FS.readBinFile (directory / "cpu")) == (← IO.FS.readBinFile (directory / "cuda")) do
    throw <| IO.userError "binary32 objective saved before its first step: the CUDA file differs \
      from the CPU file"

/-- `ParamList.ofPlan` validates the runtime only before a fill on the device. Under a CUDA
configuration that a session rejects, with a loss scale of `0`, an empty plan, a frozen zero, a zero
with a supplied `cast?` and a trainable uniform tensor allocate, and a trainable zero is rejected
with the session's message. -/
def checkValidationAtFill : IO Unit := do
  let runtime : Session.Config := { backend := .maintained .cuda, lossScale := 0 }
  let zero : Init.Plan [[2]] := .cons (.scheme .zeros) .nil
  discard <| ParamList.ofPlan (α := Float32) (.nil : Init.Plan []) (runtime := runtime)
  discard <| ParamList.ofPlan (α := Float32) zero (.all .frozen) runtime
  discard <| ParamList.ofPlan zero (runtime := runtime) (cast? := some Float.toFloat32)
  discard <| ParamList.ofPlan (α := Float32) (.cons (.scheme (.uniform 0 1)) .nil : Init.Plan [[2]])
    (runtime := runtime)
  match ← (ParamList.ofPlan (α := Float32) zero (runtime := runtime)).toBaseIO with
  | .ok _ => throw <| IO.userError "ofPlan filled a zero on CUDA under a refused configuration"
  | .error e =>
      unless e.toString == "torch eager session: the loss scale must be finite and positive" do
        throw <| IO.userError s!"ofPlan refused a zero fill on CUDA with: {e}"

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA initial parameters ==="
  checkValidationAtFill
  checkUploadParity
  checkSaveBeforeUse
  check Float32 "binary32" .binary32
  check Float "binary64" .binary64
  check BFloat16 "bfloat16" .bfloat16
  check Half "binary16" .binary16
  IO.println "  CPU and CUDA initial parameters: same bits for nn.Module, objectives, the trainer, \
    Trainer.open and an indexed nn.Module, in binary32, binary64, bfloat16 and binary16; the \
    runtime is validated only before a device fill; binary32 uploads of raw and rounded binary64 \
    entries agree on hard values; a binary32 objective saved before its first step has the CPU \
    file's bytes"

end TorchLeanTest.CUDA.Initialization
