/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.ScalarTrainer.ParamList

/-!
# Auxiliary parameter sets

A training loop often keeps parameters besides those its optimizer trains: the target networks of
DQN, DDPG, TD3 and SAC, an exponential moving average of the weights, or another objective's
parameters that a loss reads without training them. The operations here keep such sets where the
trained parameters are, on the device on CUDA, so no step reads them back to the host or sends
them up as inputs:

- `ParamList.frozen` gives aliases of a live list: the same storage, so they read every update of
  the original in place, but no gradient and no optimizer update. An objective that holds them as
  state reads another objective's parameters without a copy.
- `ParamList.copy` makes a new frozen list with the current values: on CUDA a device copy of each
  value (`Buffer.copy`), on other runtimes the host value.
- `ParamList.update rule targets sources` replaces every target by `rule.step` of the target (in the
  parameter position) and its source (in the gradient position), for an entrywise rule without
  state tensors (`optim.Lanes.Rule`), such as Polyak averaging (`optim.Polyak.rule`). On CUDA it
  runs on device buffers in the flat batches of the optimizer step (`Session.entrywiseBatches`),
  so it costs one launch per operation of the rule for each batch and reads nothing back; on other
  runtimes it is `rule.step` on host tensors (`optim.Lanes.tensor`).

The device values have the bits of the host values where the buffer operations round as the host
operations do, the correspondence of `optim.Lanes.buffer` that `docs/TRUST_BOUNDARIES.md` lists and
`TorchLeanTest.CUDA.Auxiliary` tests.
-/

@[expose] public section

namespace TorchLean

namespace ParamList

/-- Aliases of `parameters`: each shares its parameter's storage, so it reads every later update
of it, and takes no gradient (`requiresGrad := false`), so no optimizer updates it through the
alias. -/
def frozen {α : Type} [Storage α] : {ss : List Shape} → ParamList α ss → ParamList α ss
  | [], .nil => .nil
  | _ :: _, .cons parameter rest => .cons { parameter with requiresGrad := false } (frozen rest)

/-- New frozen parameters with the current values of `parameters`. When `runtime` uses CUDA, each
copy is a device copy of its parameter's device value (`Param.getCUDAValue`, `Buffer.copy`), and no
value passes through the host; otherwise it is the parameter's host value (`Param.syncToHost`).
Later changes of either list do not reach the other. -/
def copy {α : Type} [Storage α] [TensorTransfer α] (runtime : Session.Config) :
    {ss : List Shape} → ParamList α ss → IO (ParamList α ss)
  | [], .nil => pure .nil
  | shape :: _, .cons parameter rest => do
      let duplicate ← Param.createDeferred (α := α) (shape := shape) none (name := parameter.name)
        (requiresGrad := false)
      if runtime.isCUDA then
        let value ← Param.getCUDAValue parameter
        Param.setCUDAValue duplicate { value with buffer := LibTorch.Buffer.copy value.buffer }
      else
        Param.syncToHost parameter
        Param.setHostValue duplicate (← Param.getHostValue parameter)
      pure (.cons duplicate (← copy runtime rest))

/-- The current device values of `parameters`, in order (`Param.getCUDAValue`). -/
def cudaValues {α : Type} [Storage α] [TensorTransfer α] :
    {ss : List Shape} → ParamList α ss → IO (Array LibTorch.SomeBuffer)
  | [], .nil => pure #[]
  | _ :: _, .cons parameter rest => do
      pure (#[← Param.getCUDAValue parameter] ++ (← cudaValues rest))

/-- Make `values[k]` the device value of the `k`-th parameter (`Param.setCUDAValue`), each buffer
checked to hold the parameter's number of entries first (`SomeBuffer.validate`). An array of
another length is an error before any parameter changes; a buffer of another size is an error at
its position, after the parameters before it changed. -/
def setCUDAValues {α : Type} [Storage α] {ss : List Shape} (parameters : ParamList α ss)
    (values : Array LibTorch.Buffer) : IO Unit := do
  unless values.size == ss.length do
    throw <| IO.userError s!"torch: {values.size} device values for {ss.length} parameters"
  let rec
    /-- Install the values from position `k` on. -/
    go : {ss : List Shape} → ParamList α ss → Nat → IO Unit
      | [], .nil, _ => pure ()
      | shape :: _, .cons parameter rest, k => do
          let some buffer := values[k]?
            | throw <| IO.userError "torch: internal device value index out of bounds"
          let checked ← IO.ofExcept (LibTorch.SomeBuffer.validate { shape, buffer })
          Param.setCUDAValue parameter checked
          go rest (k + 1)
  go parameters 0

/-- The host step of `update` at one position: the target becomes `rule.step` of `current`, the
target's value read before any target changed, and the source value `source` on host tensors
(`optim.Lanes.tensor`). A rule with state tensors is an error. -/
def hostStep {α : Type} [Storage α] [Context α] {shape : Shape}
    (rule : ∀ {T : Type}, optim.Lanes.Rule α T) (target : Param α shape)
    (current source : Tensor α shape) : IO Unit := do
  let step := rule (T := Tensor α shape)
  if h : step.slots = 0 then
    let noState : Fin step.slots → Tensor α shape := fun i => Fin.elim0 (Fin.cast h i)
    Param.setHostValue target (step.step (optim.Lanes.tensor shape) noState current source).2
  else
    throw <| IO.userError s!"torch: {step.name} keeps state tensors; ParamList.update takes a \
      rule without them"

/--
Replace every parameter `t` of `targets` by `(rule.step lanes _ t p).2`, `p` the parameter of
`sources` at the same position: the target in the parameter position and its source in the
gradient position of a rule without state tensors, such as `optim.Polyak.rule tau`, which gives
`p * tau + t * (1 - tau)`. Neither list's gradients or optimizer histories change, and `sources`
is only read.

When `runtime` uses CUDA, it runs on the parameters' device values (`Param.getCUDAValue`) with
`optim.Lanes.buffer`, in the flat batches of `Session.entrywiseBatches`: one launch per operation of
the rule for each batch, nothing read back to the host, every new value a buffer of its own. Every
target changes after every batch has been computed. `α` must then be a native dtype with a pure
conversion (`TensorTransfer.toFloatArray?`). On other runtimes it is the rule's step on host
tensors (`optim.Lanes.tensor`), every source and every target read before any target changes. So
on both runtimes every step reads the values from before the update: a parameter that is in both
lists is read at its old value, and a parameter at two target positions takes the step of its last
position, computed from its old value. A rule with state tensors is an error.
-/
def update {α : Type} [Storage α] [Context α] [TensorTransfer α] (runtime : Session.Config)
    (rule : ∀ {T : Type}, optim.Lanes.Rule α T) {ss : List Shape}
    (targets sources : ParamList α ss) : IO Unit := do
  let deviceRule := rule (T := LibTorch.Buffer)
  let operation := s!"{deviceRule.name} update"
  if runtime.isCUDA then
    let some flatten := TensorTransfer.toFloatArray? (α := α)
      | throw <| IO.userError s!"torch: {operation}: this scalar has no native dtype"
    let toFloat (x : α) : Float := (flatten (s := []) (Tensor.scalar x)).get! 0
    if h : deviceRule.slots = 0 then
      let values := (← cudaValues targets).map (·.buffer)
      let inputs := (← cudaValues sources).map (·.buffer)
      let noState : Fin deviceRule.slots → LibTorch.Buffer :=
        fun i => Fin.elim0 (Fin.cast h i)
      let updates ← Session.entrywiseBatches operation (optim.Lanes.buffer (α := α) toFloat)
        deviceRule values inputs (Array.replicate values.size noState)
      let mut next : Array LibTorch.Buffer := #[]
      for update in updates do
        let some (value, _) := update
          | throw <| IO.userError s!"torch: internal missing update during {operation}"
        next := next.push value
      setCUDAValues targets next
    else
      throw <| IO.userError s!"torch: {deviceRule.name} keeps state tensors; ParamList.update \
        takes a rule without them"
  else
    let rec
      /-- The host values of the parameters, read before any target changes. -/
      read : {ss : List Shape} → ParamList α ss → IO (TensorPack α ss)
        | [], .nil => pure .nil
        | _ :: _, .cons parameter parameters => do
            Param.syncToHost parameter
            pure (.cons (← Param.getHostValue parameter) (← read parameters))
    let rec
      /-- The host step at every remaining position. -/
      go : {ss : List Shape} → ParamList α ss → TensorPack α ss → TensorPack α ss → IO Unit
        | [], .nil, .nil, .nil => pure ()
        | _ :: _, .cons target targets, .cons current currents, .cons source sources => do
            hostStep rule target current source
            go targets currents sources
    let currents ← read targets
    go targets currents (← read sources)

end ParamList

end TorchLean
