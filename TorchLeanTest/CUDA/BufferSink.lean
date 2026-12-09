/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.BatchStep

/-!
# A sink for buffer updates

While a session has a sink (`Session.State.bufferSink`), a forward's buffer update is handed to
the sink as a `Session.BufferUpdate` and is not run. `deferred` is a batch step that sets a sink
for its samples, checks that no parameter or buffer changed while they were recorded, and runs the
collected updates in order after the last sample, each reading the buffers the one before it
wrote. It must train BatchNorm (`Steps.batchNormModel`) to the parameter, buffer and loss bits of
the trainer's own step, whose updates run during the forwards. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.BufferSink
open TorchLean

open TorchLean.LibTorch TorchLean.ScalarTrainer

variable {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ] [TorchLean.Context α]
  [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape}

/-- The binary64 words of every parameter, in order. -/
def words (parameters : ParamList α paramShapes) : IO (Array (Array UInt64)) := do
  let out ← IO.mkRef #[]
  ParamList.forFlatValues parameters fun values => out.modify (·.push (values.data.map (·.toBits)))
  out.get

/-- Run a buffer update a sink received: each value it reads is the current value of its
parameter, and each value it writes goes to its parameter. -/
def apply (update : Session.BufferUpdate α) : IO Unit :=
  update.run
    (fun position => do
      let some (some cells) := update.storages[position]? | pure none
      let parameter := Param.Cells.toParam cells
      Param.syncToHost parameter
      pure (some (SomeTensor.ofTensor (← Param.getHostValue parameter))))
    (fun position value => do
      let some (some cells) := update.storages[position]?
        | throw <| IO.userError "a buffer update wrote a value that is not a parameter"
      if h : value.shape = cells.shape then
        Param.setHostValue (Param.Cells.toParam cells) (value.cast h)
      else throw <| IO.userError "a buffer update wrote a value of another shape")

/-- The trainer's step with the buffer updates of its samples collected by a sink and run after
the last sample, in order. It fails if a parameter or buffer changed while the sink was set, or if
no update reached the sink. -/
def deferredRun (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (TorchLean.TensorPack α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) := do
  let updates ← IO.mkRef #[]
  BatchStep.stepWith context do
    let before ← words context.parameters
    context.session.bufferSink.set (some fun update => updates.modify (·.push update))
    let mean ← tryFinally
      (batchGradient context.session (context.record context.session context.parameters) batch
        streamBase wantLoss)
      (context.session.bufferSink.set none)
    unless (← words context.parameters) == before do
      throw <| IO.userError "a forward wrote buffers while the session had a sink"
    if (← updates.get).isEmpty then
      throw <| IO.userError "no buffer update reached the sink"
    for update in ← updates.get do
      apply update
    pure mean

@[inherit_doc deferredRun]
def deferred : BatchStep := .stateless deferredRun

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA buffer updates through a sink ==="
  let reference ← Steps.trainNormalized
  unless (← Steps.trainNormalized (step := deferred)) == reference do
    throw <| IO.userError "BatchNorm trained with its buffer updates run after each step's last \
      sample differs from training with them run during the forwards"
  IO.println "  BatchNorm with its buffer updates collected by a sink and run after the last \
    sample: buffers unchanged while the sink is set, then the trainer's parameter, buffer and \
    loss bits"

end TorchLeanTest.CUDA.BufferSink
