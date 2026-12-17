/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Run
public import TorchLean.NN.Checkpoint.State
public import TorchLean.NN.Checkpoint.Blocks
public import TorchLean.NN.Sequential.Identity

/-!
# Run checkpoints

A run checkpoint holds everything the next steps of a training session depend on, for every
optimizer on every device: the model state, the optimizer state the backend holds (on CUDA
Adam's and AdamW's moments, Muon's momentum buffers and SOAP's moments, statistics and bases; the
random counter), the state of an optimizer that updates on the host, the step count that schedules
read, and the settings a continuation compares (`settings`).

The code is in two layers.

* Pure: a `Snapshot` is the data of a checkpoint, and `Snapshot.encode` and `Snapshot.decode`
  turn it into one byte string and back (`Checkpoint.Blocks`). `Snapshot.decode_encode`: every
  snapshot decodes from its bytes.
* Files: a `Store` is the eight actions a run directory is used through, and `save` and `load`
  are written once, for any monad with exceptions, over a store. `Store.io` is the store of a
  directory of the file system. Nothing else touches the files.

A generation is one file, `run-STEPS-NANOS`, and the file `current` holds the name of the
published one. `save` runs under the store's lock: it writes the new generation under a name that
is not the published one, then publishes it by replacing `current`, then removes the other
generations, sparing the previously published one and the one `current` names when it reads it
again. A load reads the generation
`current` names. So a save that stops anywhere leaves the old checkpoint or the new one, provided
the store's actions do what their descriptions say and no more: a read returns what is there, a
write or a removal touches the one generation it names, replacing `current` takes effect whole or
not at all, and the lock keeps every other save of the directory out until it is released. These
are properties of the store, which `save` assumes and does not check. Two sessions may save into
one directory: a load then reads the generation of the save that published last.
-/

@[expose] public section

namespace TorchLean
namespace Trainer
namespace RunCheckpoint

/-- The settings that a continuation compares with its own, as one string:

* the runtime configuration;
* the objective by its description (`autograd.Model.Loss.description`; a custom objective by the
  name its caller gave it) together with its target (`autograd.Model.Target`), so cross-entropy
  against class weights and cross-entropy against labels differ;
* the optimizer;
* the scalar `α` the run executes in (`Float` unless given), by its checkpoint format
  (`Checkpoint.Encoding.format`);
* the scheduler;
* the loss scale and every float of the optimizer and the scheduler by its bits, since `repr`
  rounds;
* the model, by a hash of its identity in `α` (`nn.Sequential.identity`, or `nn.Model.identity` for
  a model of index inputs);
* last, the settings of the batch step (`ScalarTrainer.BatchStep.settings`, empty for the
  trainer's own).

A custom objective is compared only by its name, and the identity omits what its text does not
capture, such as the computation of a buffer update: a continuation reproduces the run only if
those are the ones the run was saved with. A model without an identity (one that inspects a
scalar) has no settings.

The format tells the scalar types apart, and with them their arithmetic only under one `Context`
instance per type, which the settings assume: a run continued under another `Context α` of the same
format, one with another `exp` say, has the same settings and may take other steps. -/
def settings {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (scheduler : Option Schedule) (step : String := "") (α : Type := Float) [Storage α] [Context α]
    [Checkpoint.Encoding α] : Except String String := do
  let model ← match indices, trainer with
    | none, trainer => nn.Sequential.identity trainer.model α
    | some _, trainer => nn.Model.identity trainer.model α
  let runtime := trainer.runtime
  let base := runtime.toConfig
  let config := { base with showBackend := false }
  let objective := s!"{trainer.objective.description} against {repr target}"
  let view := optim.Config.toView runtime.optimizer
  let optimizerFloats : Array Float := match view with
    | .adam o => #[o.lr, o.betas.1, o.betas.2, o.eps] ++ o.coupledWeightDecay.toArray
    | .adamW o => #[o.lr, o.weightDecay, o.betas.1, o.betas.2, o.eps]
    | .sgd o => #[o.lr] ++ o.momentum.toArray ++ o.weightDecay.toArray
    | .adagrad o => #[o.lr, o.eps]
    | .rmsprop o => #[o.lr, o.alpha, o.eps]
    | .adadelta o => #[o.lr, o.rho, o.eps]
    | .muon o => #[o.lr, o.momentum]
    | .soap o => #[o.lr, o.betas.1, o.betas.2, o.eps, o.weightDecay] ++ o.shampooBeta?.toArray
  let schedulerFloats : Array Float := match scheduler with
    | none => #[]
    | some (.constant lr) => #[lr]
    | some (.step baseLr _ decayFactor) => #[baseLr, decayFactor]
    | some (.multiStep baseLr _ decayFactor) => #[baseLr, decayFactor]
    | some (.exponential baseLr decayFactor) => #[baseLr, decayFactor]
    | some (.linearWarmup startLr peakLr _) => #[startLr, peakLr]
    | some (.cosine baseLr minLr _ _) => #[baseLr, minLr]
    | some (.cyclic baseLr peakLr _ cycleDecay) => #[baseLr, peakLr, cycleDecay]
    | some (.oneCycle initialLr peakLr finalLr _ _ _) => #[initialLr, peakLr, finalLr]
    | some (.warmupCosine peakLr minLr _ _) => #[peakLr, minLr]
  let bits := (#[runtime.lossScale] ++ optimizerFloats ++ schedulerFloats).map (·.toBits)
  pure s!"{repr config}\n{objective}\n{repr view}\n{Checkpoint.Encoding.format (α := α)}\n\
    {repr scheduler}\n{bits}\nmodel {hash model}\n{step}"

/-! ## The data of a checkpoint -/

/-- What a run checkpoint holds, as plain data. -/
structure Snapshot where
  /-- The number of steps the run has completed. -/
  steps : ℕ
  /-- The settings of the run (`settings`), as UTF-8. -/
  settings : ByteArray
  /-- The model state: parameters and buffers (`stateBlock`). -/
  state : Checkpoint.Block
  /-- The optimizer state the backend holds, with the random counter. -/
  backend : List Checkpoint.Block
  /-- The state of an optimizer that updates on the host, one block per parameter. -/
  host : List Checkpoint.Block
  deriving DecidableEq

namespace Snapshot

/-- The blocks of a snapshot: a header with the step count, the number of backend blocks and the
settings; the model state; the backend's blocks; the host optimizer's. -/
def blocks (snapshot : Snapshot) : List Checkpoint.Block :=
  { words := [snapshot.steps, snapshot.backend.length], blobs := [snapshot.settings] } ::
    snapshot.state :: (snapshot.backend ++ snapshot.host)

/-- The snapshot with these blocks, `none` when they are not the blocks of one. -/
def ofBlocks : List Checkpoint.Block → Option Snapshot
  | { words := [steps, count], blobs := [settings] } :: state :: rest =>
    if count ≤ rest.length then
      some { steps, settings, state, backend := rest.take count, host := rest.drop count }
    else none
  | _ => none

/-- A snapshot is read back from its blocks. -/
theorem ofBlocks_blocks (snapshot : Snapshot) : ofBlocks snapshot.blocks = some snapshot := by
  simp [ofBlocks, blocks]

/-- The bytes of a snapshot. -/
def encode (snapshot : Snapshot) : ByteArray :=
  Checkpoint.Blocks.encode snapshot.blocks

/-- The snapshot that `bytes` encodes, `none` when they encode none. -/
def decode (bytes : ByteArray) : Option Snapshot :=
  (Checkpoint.Blocks.decode bytes).bind ofBlocks

/-- **Round trip.** Every snapshot decodes from its bytes: step count, settings, model state and
optimizer state, byte for byte. -/
theorem decode_encode (snapshot : Snapshot) : decode (encode snapshot) = some snapshot := by
  rw [decode, encode, Checkpoint.Blocks.decode_encode, Option.bind_some, ofBlocks_blocks]

end Snapshot

/-- The model state as a block: the number of tensors, each tensor's rank and dimensions, the
scalar format tag and the bytes of each tensor (`Checkpoint.tensorBytes`). -/
def stateBlock {α : Type} [Storage α] [Checkpoint.Encoding α] {shapes : List Shape}
    (state : TensorPack α shapes) : Except String Checkpoint.Block := do
  pure { words := shapes.length :: shapes.flatMap fun (shape : List ℕ) => shape.length :: shape
         blobs := (Checkpoint.Encoding.format (α := α)).toUTF8 ::
           (← Checkpoint.packBytes state) }

/-- The model state of layout `shapes` that `stateBlock` wrote. Another layout, another scalar
format and a malformed tensor are errors. -/
def stateOfBlock {α : Type} [Storage α] [Checkpoint.Encoding α] (shapes : List Shape)
    (block : Checkpoint.Block) : Except String (TensorPack α shapes) := do
  unless block.words ==
      shapes.length :: shapes.flatMap fun (shape : List ℕ) => shape.length :: shape do
    throw "run checkpoint: the model state has another layout"
  match block.blobs with
  | tag :: tensors =>
    unless tag == (Checkpoint.Encoding.format (α := α)).toUTF8 do
      throw "run checkpoint: the model state has another scalar format"
    Checkpoint.packOfBytes shapes tensors
  | [] => throw "run checkpoint: the model state has no scalar format"

/-! ## The files of a run directory -/

/-- The actions a run directory is used through, in a monad `m`, with generations named by `ν`.
`save` and `load` use a directory only through these. -/
structure Store (m : Type → Type) (ν : Type) where
  /-- Run the action with the directory's lock held, which no other save of the directory holds
  meanwhile. -/
  exclusive : m Unit → m Unit
  /-- The name the file `current` holds, `none` when nothing is published. -/
  current : m (Option ν)
  /-- A name for the generation of a save after `steps` steps. -/
  reserve : ℕ → m ν
  /-- Write the generation `name` with the given bytes. -/
  write : ν → ByteArray → m Unit
  /-- The bytes of the generation `name`. -/
  read : ν → m ByteArray
  /-- Replace `current` by `name`. -/
  publish : ν → m Unit
  /-- The names of the generations in the directory. -/
  list : m (List ν)
  /-- Remove the generation `name`. -/
  remove : ν → m Unit

section Protocol

variable {m : Type → Type} {ν : Type} [Monad m] [MonadExcept IO.Error m] [DecidableEq ν]

/-- Save `bytes` as the new generation of a run after `steps` steps and publish it, with the store's
lock held (`Store.exclusive`): write it under a reserved name, which must not be the published one;
replace `current`; then remove the other generations except two: the previous one, which a load
that chose it may still be reading, and the one `current` names when it is read again before the
removals, which another writer may have published. When `current` cannot be read again, nothing
is removed.

A save whose write fails tries to remove its generation. One whose replacement of `current`
fails tries to remove it only if `current` then reads as another name or as none: a replacement
can fail after taking effect, and when `current` cannot be read the generation stays, since
`current` may name it; a later save that completes tries to remove it. Failing to remove a
generation loses nothing. -/
def save (store : Store m ν) (steps : ℕ) (bytes : ByteArray) : m Unit := store.exclusive do
  let previous ← store.current
  let name ← store.reserve steps
  if previous = some name then
    throw <| IO.userError "run checkpoint: the name of the new generation is the published one"
  else
    tryCatch (store.write name bytes) fun error => do
      tryCatch (store.remove name) fun _ => pure ()
      throw error
    tryCatch (store.publish name) fun error => do
      let replaced ← tryCatch (do pure (decide ((← store.current) ≠ some name)))
        fun _ => pure false
      if replaced then tryCatch (store.remove name) fun _ => pure () else pure ()
      throw error
    let some published ← tryCatch (some <$> store.current) fun _ => pure none
      | pure ()
    (← store.list).forM fun old =>
      if old = name ∨ some old = previous ∨ some old = published then pure ()
      else tryCatch (store.remove old) fun _ => pure ()

/-- The bytes of the published generation, `none` when nothing is published. -/
def load (store : Store m ν) : m (Option ByteArray) := do
  match ← store.current with
  | none => pure none
  | some name => do
    let bytes ← store.read name
    pure (some bytes)

end Protocol

/-- Whether `name` names a generation: `run-…`, in the directory itself, and not the temporary
file of a write. -/
def isGeneration (name : String) : Bool :=
  name.startsWith "run-" && !name.contains '/' && (name.splitOn ".tmp-").length == 1

/-- The store of the directory `path` of the file system. A generation is the file
`run-STEPS-NANOS`, written through a temporary file that is synced to disk and renamed over it, the
directory synced after (`Checkpoint.writeAtomically`), and so is `current`, whose replacement is one
rename. The store creates the directory and the missing ones above it and, at every save, syncs the
parent of each directory of its path, existing or created, and through a symbolic link on it the
parents of the link's target, where it may read the parent (`Checkpoint.createDirAll`). The lock
is an exclusive lock on the file `lock` (`IO.FS.Handle.lock`), which excludes the saves of other
processes and of other stores of the directory in this one, and which the system releases when the
process ends.

What the directory holds, for the purposes of `save` and `load`, is the name in `current` and the
bytes of each file with a generation name (`isGeneration`). `write`, `read` and `publish` reject
every other name, so none of them touches `current` or a temporary file by a name given to it. A
temporary file is not a generation: a killed write leaves one behind, `list` returns it with the
generations, and `remove`, which takes those names and never `current`, deletes it. `current`
returns `none` only when the file does not exist; every other failure to read it is an error. -/
def Store.io (path : System.FilePath) : Store IO String where
  exclusive action := do
    Checkpoint.createDirAll path
    let handle ← IO.FS.Handle.mk (path / "lock") .append
    handle.lock
    try action finally handle.unlock
  current := do
    let text? ← try some <$> IO.FS.readFile (path / "current") catch
      | .noFileOrDirectory .. => pure none
      | error => throw error
    let some text := text? | return none
    let name := text.trimAscii.toString
    unless isGeneration name do
      throw <| IO.userError s!"run checkpoint: {path / "current"} names no run"
    pure (some name)
  reserve steps := do
    Checkpoint.createDirAll path
    pure s!"run-{steps}-{← IO.monoNanosNow}"
  write name bytes := do
    unless isGeneration name do
      throw <| IO.userError s!"run checkpoint: {name} names no generation"
    Checkpoint.writeAtomically (path / name) fun handle => handle.write bytes
  read name := do
    unless isGeneration name do
      throw <| IO.userError s!"run checkpoint: {name} names no generation"
    IO.FS.readBinFile (path / name)
  publish name := do
    unless isGeneration name do
      throw <| IO.userError s!"run checkpoint: {name} names no generation"
    Checkpoint.writeAtomically (path / "current") fun handle => handle.putStr s!"{name}\n"
  list := do
    pure <| (← path.readDir).toList.filterMap fun entry =>
      if entry.fileName.startsWith "run-" || entry.fileName.startsWith "current.tmp-" then
        some entry.fileName
      else none
  remove name := do
    unless (name.startsWith "run-" || name.startsWith "current.tmp-") && !name.contains '/' do
      throw <| IO.userError s!"run checkpoint: {name} is no file of a save"
    IO.FS.removeFile (path / name)

end RunCheckpoint
end Trainer
end TorchLean
