/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.BufferSink

/-!
# Parameter reads in buffer updates

A buffer update (`Ops.updateBuffers?`) can read the parameters of its layer. Under mixed precision a
trainable parameter has two values on the device: its master value, which the optimizer updates, and
the compute-format copy its recording uses. The update reads the master value whatever the host copy
holds, so training does not depend on whether the parameters were read back in between.
`checkMasterRead` trains a layer that multiplies its input by a trainable weight and copies the
weight into a buffer in its update, three steps in bfloat16 mixed precision: it must end with the
same bits whether or not the parameters are read back (`Trainer.Session.state`) after every step,
and the buffer must hold the weight's binary32 master value from before the last step (the value a
two-step run ends with, which bfloat16 cannot represent). `checkSinkReads` checks that an update
handed to a sink reads no parameter while its forward is recorded: a weight whose provider counts
its calls is fetched by its `use` alone, and by the update only when it runs and the sink's `read`
returns no value for the weight. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.BufferRead
open TorchLean

/-- A layer whose forward multiplies its input entry by entry by a trainable weight and whose
buffer update copies that weight into a buffer that takes no gradient. -/
def checkMasterRead.copying : nn.Layer [3] [3] :=
  { kind := "Copying"
    stateShapes := [[3], [3]]
    init := .cons (.tensor (Tensor.ofFn fun i => (i.val + 1).toFloat / 10))
      (.cons (.scheme .zeros) .nil)
    roles := .cons .trainable (.cons .buffer .nil)
    bufferEffect := .afterForward fun _ _ state _ => match state with
      | .cons weight (.cons _ .nil) => pure (.cons weight (.cons weight .nil))
    forward := fun _ {α} _ _ => fun {m} _ _ => fun weight _ x =>
      Ops.apply (m := m) (α := α) (.mul (s := [3])) (x, weight, ()) }

/-- `copying` before a linear layer, trained with Adam on CUDA under bfloat16 mixed precision: the
same bits whether or not the parameters are read back after every step, and the buffer holds the
weight's binary32 master value from before the last step. -/
def checkMasterRead : IO Unit := do
  let model : nn.Builder (nn.Sequential [3] [1]) :=
    nn.Sequential![
      (pure (nn.Sequential.fromLayer checkMasterRead.copying) :
        nn.Builder (nn.Sequential [3] [3])),
      nn.linear 3 1]
  -- Batch `b`: seven samples.
  let batch (b : ℕ) : Array (Sample.Supervised Float [3] [1]) :=
    (Array.range 7).map fun i =>
      let c (j : ℕ) : Float := (((b * 7 + i) * 37 + j * 11) % 17).toFloat / 8 - 1
      { input := Tensor.ofFn fun j => c j.val, target := Tensor.ofFn fun _ => c 3 * c 0 }
  -- `steps` steps, the parameters read back after every one when `observe`: the bits of every
  -- parameter at the end.
  let train (observe : Bool) (steps : ℕ) : IO (Array UInt64) := do
    let session ← (Trainer.create model
      { backend := .maintained .cuda, seed := 3, deterministic := true, objective := .mse
        optimizer := optim.adam { lr := 0.01 }, mixed := some .bfloat16 }).open
    for b in List.range steps do
      session.step (batch := true) (batch b)
      if observe then discard session.state
    pure (← session.state).bits
  let unread ← train false 3
  unless unread == (← train true 3) do
    throw <| IO.userError "under bfloat16 mixed precision a buffer update that reads a trainable \
      weight read another value when the parameters had been read back after each step: what \
      training computed depended on a readback"
  -- The state is the copying layer's weight (three entries), its buffer (three), then the linear
  -- layer's. The last step's update copied the weight's master value from before that step, the
  -- weight a run of two steps ends with, with the host copy stale in both runs.
  let weight := (← train false 2).extract 0 3
  unless unread.extract 3 6 == weight do
    throw <| IO.userError s!"under bfloat16 mixed precision the buffer holds \
      {(unread.extract 3 6).map Float.ofBits}, not the weight's master value \
      {weight.map Float.ofBits} from before the last step"
  -- A binary64 word bfloat16 holds has a binary32 rounding with sixteen low zero bits.
  unless weight.any fun w => (Float.ofBits w).toFloat32.toBits &&& 0xFFFF != 0 do
    throw <| IO.userError "the weight's master value is one bfloat16 holds: the check would not \
      tell the master from its bfloat16 copy"

/-- An update handed to a sink reads no parameter while its forward is recorded. A trainable weight
reads its value, three entries of 2, from a provider that counts its calls, and the update copies
the weight into a buffer that takes no gradient. The forward's `use` fetches the weight once and the
update reaching the sink fetches nothing. Run with a `read` that supplies every value, the update
fetches nothing and writes the supplied value; run with a `read` that returns none, it fetches the
weight then, through its storage, and writes 2. -/
def checkSinkReads : IO Unit := do
  let dtype ← TensorTransfer.dtype (α := Float)
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let fetches ← IO.mkRef 0
  let weight ← Param.createDeferred (α := Float) (shape := [3]) none
  Param.setProvider weight do
    fetches.modify (· + 1)
    pure { shape := [3], buffer := ← LibTorch.Buffer.fullIO 3 2 dtype }
  let buffer ← Param.create (α := Float) (Tensor.zeros [3]) (requiresGrad := false)
  let w ← session.use weight
  let b ← session.use buffer
  let x ← session.const (Tensor.zeros (α := Float) [3])
  let updates ← IO.mkRef (#[] : Array (Session.BufferUpdate Float))
  session.bufferSink.set (some fun update => updates.modify (·.push update))
  let some observe := Ops.updateBuffers? (m := SessionM Float) (α := Float)
    | throw <| IO.userError "the eager session has no buffer updates"
  let copy (_ : ∀ {β : Type}, IO β → SessionM Float β)
      (_ : ∀ {s : Shape}, TensorRef Float s → SessionM Float (Tensor Float s))
      (current : Pack (TensorRef Float) [[3], [3]]) (_ : TensorRef Float [3]) :
      SessionM Float (Pack (TensorRef Float) [[3], [3]]) :=
    match current with
    | .cons value (.cons _ .nil) => pure (.cons value (.cons value .nil))
  (observe (.cons .trainable (.cons .buffer .nil)) (.cons w (.cons b .nil)) x copy).run session
  session.bufferSink.set none
  let atForward ← fetches.get
  unless atForward == 1 do
    throw <| IO.userError s!"a buffer update handed to a sink read the weight at the forward: \
      {atForward} fetches of its provider, where its use makes one"
  let some update := (← updates.get)[0]?
    | throw <| IO.userError "no buffer update reached the sink"
  let written ← IO.mkRef (#[] : Array (ℕ × Array Float))
  let put (position : ℕ) (value : SomeTensor Float) : IO Unit :=
    written.modify (·.push (position, Tensor.foldl (fun out v => out.push v) #[] value.tensor))
  update.run (fun _ => pure (some (SomeTensor.ofTensor (Tensor.full [3] (5 : Float))))) put
  let supplied ← fetches.get
  unless supplied == 1 && (← written.get) == #[(1, #[5, 5, 5])] do
    throw <| IO.userError s!"an update whose sink supplied every value made {supplied - 1} \
      fetches of the weight and wrote {← written.get}"
  written.set #[]
  update.run (fun _ => pure none) put
  let read ← fetches.get
  unless read == 2 && (← written.get) == #[(1, #[2, 2, 2])] do
    throw <| IO.userError s!"an update whose sink gave no value made {read - 1} fetches of the \
      weight and wrote {← written.get}, not its current value 2 once"

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA buffer updates read a parameter's value ==="
  checkMasterRead
  IO.println "  a buffer update that copies a trainable weight under bfloat16 mixed precision: \
    the same bits whether or not the parameters are read back after every step, and the buffer \
    holds the weight's binary32 master value, which bfloat16 cannot hold"
  checkSinkReads
  IO.println "  a buffer update handed to a sink reads no parameter at its forward: the weight's \
    provider is fetched by its use alone, by the update only when the sink gives no value for it"

end TorchLeanTest.CUDA.BufferRead
