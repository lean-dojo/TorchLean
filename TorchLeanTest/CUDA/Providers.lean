/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.BatchStep
public import TorchLeanTest.Harness

/-!
# Parameters that read their value from a provider

A parameter with a provider (`Param.setProvider`) has no value of its own: each read asks its
owner for a device buffer. `checkProvider` checks the reads, the host copy a readback caches and a
new provider drops, the rejection of a buffer of another shape, and that a write clears the
provider.

`blocks` is a batch step that keeps every trainable matrix parameter of the trainer as two row
blocks, parameters of its own made once in its state. The trainer's parameters read the blocks
joined, through providers, so the trainer's recording, its loss and its state readback need no
change. The step slices the mean gradient into the blocks and updates them with the trainer's
optimizer on a session of its own, in the trainer's history (`StepContext.updateOn`,
`StepContext.history`), which then holds the blocks' moments. With Adam it
must train `Steps.mlp` to the parameter and loss bits of the trainer's own step. With a host
optimizer `updateOn` must fail and say so, and since the trainer's files hold a history by
parameter, not by block, its `checkpoint` rejects run checkpoints. The step rejects Muon and SOAP
(`StepContext.optimizer?`), which update a parameter as a matrix. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Providers
open TorchLean

open TorchLean.LibTorch TorchLean.ScalarTrainer
open TorchLeanTest.Harness (expect)

/-- Whether `action` fails with a message that contains `message`. -/
def failsWith {β : Type} (action : IO β) (message : String) : IO Bool := do
  match ← action.toBaseIO with
  | .ok _ => pure false
  | .error e => pure ((e.toString.splitOn message).length > 1)

/-! ## Reads and writes of one parameter -/

/-- A parameter with a provider reads the provider's buffer on the device and on the host, keeps
no mirror, sees the value of a new provider, rejects a buffer of another shape, and loses the
provider at a write. -/
def checkProvider : IO Unit := do
  let dtype ← TensorTransfer.dtype (α := Float)
  let filled (value : Float) : IO SomeBuffer := do
    pure { shape := [2, 2], buffer := ← Buffer.fullIO 4 value dtype }
  let host (p : Param Float [2, 2]) : IO (Array Float) := do
    Param.syncToHost p
    pure (TorchLean.Tensor.foldl (fun out v => out.push v) #[] (← Param.getHostValue p))
  let p ← Param.createDeferred (α := Float) (shape := [2, 2]) none
  Param.setProvider p (filled 3)
  let device ← Param.getCUDAValue p
  expect "the device read is not the \
    provider's buffer"
    ((← device.buffer.toFloatArrayIO).data == #[3, 3, 3, 3])
  expect "a device read cached the provider's buffer as the mirror"
    (← p.residency.get).buffer?.isNone
  expect "the host read is not the provider's value" ((← host p) == #[3, 3, 3, 3])
  expect "a host read cached a mirror" (← p.residency.get).buffer?.isNone
  Param.setProvider p (filled 5)
  expect "a new provider kept the host copy of the old one" ((← host p) == #[5, 5, 5, 5])
  let flat : SomeBuffer := { shape := [4], buffer := ← Buffer.fullIO 4 1 dtype }
  Param.setProvider p (pure flat)
  expect "a device read accepted a provider's buffer of another shape"
    (← failsWith (Param.getCUDAValue p) "provider returned shape")
  expect "a host read accepted a provider's buffer of another shape"
    (← failsWith (Param.syncToHost p) "provider returned shape")
  Param.setHostValue p (Tensor.full [2, 2] 7)
  expect "a host write kept the provider" !((← p.residency.get) matches .provider _ _)
  expect "the device read after a host write is not the written value"
    ((← (← Param.getCUDAValue p).buffer.toFloatArrayIO).data == #[7, 7, 7, 7])
  Param.setProvider p (filled 3)
  Param.setCUDAValue p (← filled 9)
  expect "a device write kept the provider" !((← p.residency.get) matches .provider _ _)
  expect "the host read after a device write is not the written value" ((← host p) == #[9, 9, 9, 9])

/-! ## A step that keeps matrix parameters as row blocks -/

variable {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ] [TorchLean.Context α]
  [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape}

/-- The shapes of the blocks a parameter of shape `shape` is kept as: its upper and lower rows
for a matrix of at least two rows, and otherwise the parameter itself. Their sizes add up to the
parameter's, in row-major order. -/
def blockShapes : Shape → List Shape
  | [rows, columns] =>
    if 2 ≤ rows then [[rows / 2, columns], [rows - rows / 2, columns]] else [[rows, columns]]
  | shape => [shape]

/-- A parameter of the step, with its shape. -/
abbrev Block (α : Type) [TorchLean.Storage α] := (shape : Shape) × Param α shape

/-- What `blocks` keeps between steps. -/
structure BlocksState (α : Type) [TorchLean.Storage α] where
  /-- The session the blocks are updated on. -/
  session : Session α
  /-- The blocks of each parameter of the trainer, in order; none for a parameter that takes no
  gradient, which stays the trainer's. -/
  blocks : Array (Array (Block α))
  /-- Make every trainable parameter of the trainer read its blocks, dropping any host copy. -/
  serve : IO Unit
  /-- The number of trainable parameters of the trainer that hold a device mirror. -/
  mirrors : IO ℕ

/-- The blocks joined in order, as a buffer of shape `shape`. -/
def joined (shape : Shape) (blocks : Array (Block α)) : IO SomeBuffer := do
  let mut whole? : Option (Buffer × ℕ) := none
  for block in blocks do
    let part ← Param.getCUDAValue block.2
    let count := Shape.size block.1
    whole? ← match whole? with
      | none => pure (some (part.buffer, count))
      | some (buffer, before) => do
        pure
            (some
            (← LibTorch.force (Buffer.concat buffer part.buffer before.toUInt32 count.toUInt32),
          before + count))
  match whole? with
  | some (buffer, _) => pure { shape := shape, buffer := buffer }
  | none => throw <| IO.userError "providers: a parameter without blocks"

/-- Split the value of every trainable parameter into blocks (`blockShapes`) and make the
parameter read them through a provider (`joined`). Returns the blocks by parameter, the action
that installs the providers again, and the count of the mirrors the parameters hold. -/
def keep : {shapes : List Shape} → ParamList α shapes →
    IO (Array (Array (Block α)) × IO Unit × IO ℕ)
  | [], .nil => pure (#[], pure (), pure 0)
  | shape :: _, .cons parameter rest => do
    let (others, serveOthers, otherMirrors) ← keep rest
    unless parameter.requiresGrad do
      return (#[#[]] ++ others, serveOthers, otherMirrors)
    let value ← Param.getCUDAValue parameter
    let total := (Shape.size shape).toUInt32
    let mut blocks : Array (Block α) := #[]
    let mut start := 0
    for piece in blockShapes shape do
      let block ← Param.createDeferred (α := α) (shape := piece) none
      let count := Shape.size piece
      Param.setCUDAValue block
        { shape := piece, buffer := ←
                            LibTorch.force
            (value.buffer.slice total start.toUInt32 count.toUInt32) }
      blocks := blocks.push ⟨piece, block⟩
      start := start + count
    let serve := Param.setProvider parameter (joined shape blocks)
    serve
    let mirrors : IO ℕ := do
      pure ((if (← parameter.residency.get).buffer?.isSome then 1 else 0) + (← otherMirrors))
    pure (#[blocks] ++ others, serve *> serveOthers, mirrors)

/-- The state of `blocks`: the blocks of the trainer's parameters, and a session with the
trainer's options to update them on. -/
def keptInit (session : Session α) (parameters : ParamList α paramShapes) : IO (BlocksState α) := do
  let (blocks, serve, mirrors) ← keep parameters
  pure { session := ← Session.create (α := α) session.options
         blocks, serve, mirrors }

/-- One batch step on the blocks. The samples are recorded with the trainer's parameters, which
read the blocks joined, and none of them may keep a mirror. Each block is then recorded as a leaf
of the step's session, in the same order at every step, with its part of the mean gradient, and
the trainer's optimizer updates the blocks, keeping their history in the trainer's. The trainer's
parameters read the new blocks from then on. -/
def blocksRun (kept : BlocksState α)
    (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) :=
  tryFinally
    (do
      context.check
      context.session.options.selectKernel
      let mean ← batchGradient context.session
        (context.record context.session context.parameters) batch streamBase wantLoss
      unless (← kept.mirrors) == 0 do
        throw <| IO.userError "providers: a parameter kept a mirror of its provider's value"
      kept.session.resetTape
      let mut gradients : LibTorch.Tape.SparseGradMap := {}
      for h : index in [0:kept.blocks.size] do
        let blocks := kept.blocks[index]
        unless blocks.isEmpty do
          -- The trainer's recording uses its parameters first: parameter `index` is leaf `index`.
          let some whole := mean.gradients.get? index
            | throw <| IO.userError s!"providers: no gradient for parameter {index}"
          let total := Buffer.size whole.buffer
          let mut start := 0
          for block in blocks do
            let leaf ← kept.session.use block.2 (compute := false)
            let count := Shape.size block.1
            gradients := gradients.insert leaf.id
              { shape := block.1, buffer := ←
                                    LibTorch.force
                  (whole.buffer.slice total start.toUInt32 count.toUInt32) }
            start := start + count
      -- The entrywise rules, Adam and AdamW act entry by entry, so the blocks get the bits of the
      -- whole parameter.
      match context.optimizer? with
      | some (.muon ..) | some (.soap ..) =>
        throw <| IO.userError
          "providers: Muon and SOAP act on a parameter as a matrix, not on its blocks"
      | _ => pure ()
      context.updateOn kept.session context.history gradients
      kept.session.resetTape
      kept.serve
      match mean.loss with
      | none => pure none
      | some total => some <$> context.readLoss total)
    (do
      kept.session.resetTape
      context.finish)

/-- The message of `blocks` for a run checkpoint. -/
def refusal : String := "this step keeps the optimizer history of its blocks, which a run \
  checkpoint does not hold"

@[inherit_doc blocksRun]
def blocks : BatchStep where
  State := fun α δ [TorchLean.Storage α] [TorchLean.Storage δ] _ _ _ => BlocksState α
  init := keptInit
  run := blocksRun
  settings := "row blocks"
  checkpoint := fun _ => throw <| IO.userError refusal
  -- The blocks' moments are in the trainer's history, which the trainer's reset drops.
  reset := fun _ => pure ()

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA parameters read from a provider ==="
  checkProvider
  let adam := optim.adam { lr := 0.01 }
  unless (← BatchStep.train adam blocks) == (← BatchStep.train adam .standard) do
    throw <| IO.userError "providers: training on row blocks differs from the trainer's step"
  -- AdaGrad updates on the device as an entrywise rule, so its blocks get the whole's bits too.
  let adagrad := optim.adagrad { lr := 0.01 }
  unless (← BatchStep.train adagrad blocks) == (← BatchStep.train adagrad .standard) do
    throw <| IO.userError "providers: AdaGrad on row blocks differs from the trainer's step"
  expect "the step on row blocks accepted Muon"
    (← failsWith (BatchStep.train (optim.muon { lr := 0.02 }) blocks) "as a matrix")
  IO.println "  a parameter's provider on device and host reads, shape refusal and writes; \
    matrix parameters kept as two row blocks and updated with the trainer's Adam and AdaGrad on \
    a session of the step: the trainer's parameter and loss bits; Muon refused"

end TorchLeanTest.CUDA.Providers
