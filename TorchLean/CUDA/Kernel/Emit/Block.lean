/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Block
public import TorchLean.CUDA.Kernel.Emit.Thread

/-!
# CUDA emission for block programs

A block program (`Kernel.Block.Program`) is lowered to named statements
(`TorchLean.Kernel.CUDA.Statement`), each of its thread bodies by
`TorchLean.Kernel.CUDA.Thread.lower`, and rendered as one kernel. Its lanes are the threads of a
block, as many as the program's `lanes`, from 1 to 1024, which the source carries
(`Kernel.CUDA.Source.lanes`) to the launch. After the index guard of every kernel, a block guard
returns unless the logical thread count is the program's and `blockDim.x` is its lanes, so that a
block that reaches a barrier has all its lanes. The guard reads only `blockDim.x`: that the launch
is one-dimensional, with blocks of `lanes × 1 × 1` threads, is a contract of the launch, which the
native code meets with the source's lanes. The shared arrays are declared `__shared__` and named
after the inputs, shared array `a` as `input{inputs + a}`, which the compute statements read as
their operand `inputs + a`. A loop over the rounds runs the staging statements, the masked stores
into the shared arrays, a barrier, the compute statements, the copies of the new state, and a
second barrier; the masked output stores follow the loop. `render` writes this text for a program
with a certificate of direct reads (`Kernel.Block.Program.Fits`), and `denotes_source` gives it the
block-level semantics of its statements under that certificate alone; `source`, the launch builder
into a fresh output, is that text for a program with a certificate of a fresh output as well
(`Kernel.Block.Program.Owns`).
-/

@[expose] public section

namespace TorchLean.Kernel.CUDA.Block

open TorchLean.Kernel.CUDA TorchLean.Kernel

/-- The names of a stage's scope: the round counter, newest, then the thread index. -/
def stageNames (counter : Name .index) : Names [.index, .index] := Names.output.push counter

/-- A lowered block program: its statements and the names they leave their values in. -/
structure Lowered (α : Type) (n : Nat) where
  /-- The statements that compute the initial state. -/
  init : Statement α
  /-- The locals of the state. -/
  state : Fin n → Name .scalar
  /-- The round counter. -/
  counter : Name .index
  /-- The statements of the stage's body. -/
  stage : Statement α
  /-- The stage's writes: array, mask, slot and value names. -/
  writes : List (Nat × Name .predicate × Name .index × Name .scalar)
  /-- The statements of a step. -/
  step : Statement α
  /-- The locals of the next state a step leaves. -/
  next : Fin n → Name .scalar
  /-- The statements that compute the stores' masks and addresses. -/
  stores : Statement α
  /-- The stores: mask, address and value names. -/
  slots : List (Name .predicate × Name .index × Name .scalar)

/-- Lower a block program: the initial state into fresh locals, the round counter, the stage's
body and writes, the step from the state's locals, and the output stores. -/
def lowerProgram {α : Type} (p : Kernel.Block.Program α) : Allocate (Lowered α p.state) := do
  let (ic, state) ← Kernel.CUDA.Thread.lower Names.output p.init
  let counter ← fresh .index
  let (bc, values) ← Kernel.CUDA.Thread.lower (stageNames counter) p.stage.body
  let (wc, writes) ← Kernel.CUDA.Thread.lowerMasked (stageNames counter)
      p.stage.mask p.stage.address
    (List.finRange p.stage.writes)
  let (sc, next) ← Kernel.CUDA.Thread.lower
      (Kernel.CUDA.Thread.pushNames p.state state (stageNames counter))
    p.step
  let (oc, slots) ← Kernel.CUDA.Thread.lowerMasked Names.output p.mask p.address
      (List.finRange p.slots)
  return ⟨ic, state, counter, Statement.seq bc wc,
    writes.map fun x => (p.stage.array x.1, x.2.1, x.2.2, values x.1), sc, next, oc,
    slots.map fun x => (x.2.1, x.2.2, state (p.stateOf x.1))⟩

/-- The masked stores into the shared arrays, `if (mask) inputK[address] = value;` lines, shared
array `a` named `input{inputs + a}`. -/
def writeLines (inputs : Nat) : List (Nat × Name .predicate × Name .index × Name .scalar) → String
  | [] => ""
  | (a, mask, address, value) :: rest =>
      s!"if ({mask.render}) input{inputs + a}[{address.render}] = {value.render};\n" ++
        writeLines inputs rest

/-- The shared arrays' declarations, `__shared__ T inputK[n];` lines. -/
def sharedLines (scalar : String) (inputs : Nat) : List Nat → String
  | [] => ""
  | n :: rest => s!"__shared__ {scalar} input{inputs}[{indexLiteral n.toUInt64}];\n" ++
      sharedLines scalar (inputs + 1) rest

/-- The block guard: unless the logical thread count is `bound`, `blockDim.x` is `lanes` and the
inputs hold `need` scalars, every thread returns. -/
def guard (bound lanes : UInt64) (need : Array UInt64) : String :=
  s!"if (count != {indexLiteral bound} || blockDim.x != {indexLiteral lanes}" ++
    extentChecks need ++ ") return;\n"

/-- The rounds' loop: staging, shared stores, barrier, compute, copies, barrier. -/
def roundLoop (counter : Name .index) (rounds : UInt64) (stage writes step copies : String) :
    String :=
  s!"for (unsigned long long {counter.render} = 0ULL; {counter.render} < {indexLiteral rounds}; " ++
    s!"++{counter.render}) \{\n" ++ stage ++ writes ++ "__syncthreads();\n" ++ step ++ copies ++
    "__syncthreads();\n}\n"

end TorchLean.Kernel.CUDA.Block

namespace TorchLean.Kernel.Block

/-- **A certificate for direct reads.** With inputs of at least `need[i]` scalars, read through a
checked reader, every block below `blocks` runs without a failed read and is defined, for every
arithmetic, all input values and all shared contents. -/
def Program.Fits {α : Type} (p : Kernel.Block.Program α) (blocks : Nat)
    (need : Array UInt64) : Prop :=
  ∀ (arithmetic : Arithmetic α) (read : Reader α) (size : Nat → UInt64)
    (load : Nat → UInt64 → α),
    read.Checked need size load →
    ∀ block < blocks, ∀ junk, ∃ stores, p.runBlock arithmetic read block junk = pure stores

/-- **A certificate for a fresh output.** With inputs of at least `need[i]` scalars, read through a
checked reader, the blocks below `blocks` write the output indices below `count` once each, for all
shared contents: the addresses of their stores, block after block, are a permutation of
`List.range count`. A launcher that allocates `count` uninitialized scalars therefore leaves no
entry unwritten and no two lanes race on one. -/
def Program.Owns {α : Type} (p : Kernel.Block.Program α) (blocks count : Nat)
    (need : Array UInt64) : Prop :=
  ∀ (arithmetic : Arithmetic α) (read : Reader α) (size : Nat → UInt64)
    (load : Nat → UInt64 → α), read.Checked need size load →
    ∀ (junk : Nat → Shared α) (stores : Nat → List (UInt64 × α)),
      (∀ block < blocks, p.runBlock arithmetic read block (junk block) = pure (stores block)) →
      ((List.range blocks).flatMap fun block => (stores block).map fun entry =>
        entry.1.toNat).Perm (List.range count)

end TorchLean.Kernel.Block

namespace TorchLean.Kernel.CUDA.Block

open TorchLean.Kernel.CUDA TorchLean.Kernel

/-- Render a block program for `blocks` blocks with direct reads: `fits` proves that no read leaves
inputs of at least `need[i]` scalars. A block has from 1 to 1024 lanes, the threads a CUDA block
may have, and every write of the stage, masked or not, targets one of the shared arrays, so that the
text declares every array it writes. Scalars are native values with their exact encodings; the
source's `lanes` are the program's. This is the one renderer of block kernels. -/
def render (format : Format) (p : Kernel.Block.Program format.Value) (blocks : Nat)
    (need : Array UInt64) (_fits : Block.Program.Fits p blocks need) : Except String Source :=
  if p.inputs ≠ need.size ∨ p.lanes = 0 ∨ 1024 < p.lanes ∨ blocks * p.lanes ≥ 2 ^ 64 ∨
      p.rounds ≥ 2 ^ 64 ∨ p.shared.any (· ≥ 2 ^ 64) ∨
      (List.finRange p.stage.writes).any (fun w => p.shared.length ≤ p.stage.array w) then
    .error "block kernel: the inputs, the lanes, a thread, round or shared count, or a shared \
      write's array, do not fit"
  else do
    let l := ((lowerProgram p).run 0).1
    let bits := fun x => (Literal.ofValue format x).bits
    let init ← Statement.render (.native format bits) need.size l.init .direct
    let stage ← Statement.render (.native format bits) need.size l.stage .direct
    let step ← Statement.render (.native format bits) (need.size + p.shared.length) l.step .direct
    let stores ← Statement.render (.native format bits) need.size l.stores .direct
    let scalar := Format.typeName format
    let text := header scalar need.size ++
      guard (blocks * p.lanes).toUInt64 p.lanes.toUInt64 need ++
      sharedLines scalar need.size p.shared ++ init ++
      roundLoop l.counter p.rounds.toUInt64 stage (writeLines need.size l.writes) step
        (copyLines (List.ofFn fun i => (l.state i, l.next i))) ++
      stores ++ Kernel.CUDA.Thread.storeLines l.slots ++ "}\n"
    return { format, inputs := need.size, text, lanes := p.lanes }

/-- The launch builder of a block program into a fresh output of `count` scalars: the text of
`render`, for a program whose blocks also write every output index below `count` once (`owns`), so
that a launcher may allocate the output uninitialized. -/
def source (format : Format) (p : Kernel.Block.Program format.Value) (blocks : Nat)
    (need : Array UInt64) (fits : Block.Program.Fits p blocks need) (count : Nat)
    (_owns : Block.Program.Owns p blocks count need) : Except String Source :=
  render format p blocks need fits

/-- Rendered block source is launched with its program's lanes. -/
theorem source_lanes {format : Format} {p : Kernel.Block.Program format.Value} {blocks : Nat}
    {need : Array UInt64} {fits : Block.Program.Fits p blocks need} {generated : Source}
    (hSource : render format p blocks need fits = .ok generated) :
    generated.lanes = p.lanes := by
  unfold render at hSource
  split at hSource
  · cases hSource
  simp only [bind, Except.bind, pure, Except.pure] at hSource
  repeat (split at hSource; · cases hSource)
  cases hSource
  rfl

/-! ## Text semantics -/

open Kernel.Block in
/-- The writes the locals of a lane describe: each listed write whose mask holds, into shared
array `a` at its address. -/
def writesOf {α : Type} (writes : List (Nat × Name .predicate × Name .index × Name .scalar))
    (locals : Locals α) : List (Write α) :=
  writes.filterMap fun w =>
    if locals.get w.2.1 then some (w.1, locals.get w.2.2.1, locals.get w.2.2.2) else none

/-- The writes the items of a stage describe, into arrays `array`, values in the names `value`,
are the masked writes of their masks, addresses and values. -/
theorem writesOf_map {α ι : Type} (items : List (ι × Name .predicate × Name .index))
    (array : ι → Nat) (value : ι → Name .scalar) (locals : Locals α) :
    writesOf (items.map fun x => (array x.1, x.2.1, x.2.2, value x.1)) locals =
      Kernel.Thread.masked (Kernel.CUDA.Thread.maskedOf items locals)
        fun a i => (array i, a, locals.get (value i)) := by
  simp only [writesOf, Kernel.Thread.masked, Kernel.CUDA.Thread.maskedOf, List.filterMap_map]
  rfl

/-- The lengths the compute statements see: the inputs', then the shared arrays'. -/
def sharedSize (size : Nat → UInt64) (inputs : Nat) (sizes : List Nat) (operand : Nat) : UInt64 :=
  if operand < inputs then size operand else (sizes.getD (operand - inputs) 0).toUInt64

open Kernel.Block in
/-- The values the compute statements read: the inputs', then the shared arrays'. -/
def sharedLoad {α : Type} (load : Nat → UInt64 → α) (inputs : Nat) (shared : Shared α)
    (operand : Nat) (index : UInt64) : α :=
  if operand < inputs then load operand index else shared (operand - inputs) index

open Kernel.Block in
/-- One round of a block's lanes: every lane's staging statements with its round counter at `i`,
the writes they describe, in lane order, applied to the storage when they are disjoint (otherwise
undefined), then every lane's compute statements on that storage, and its copies. -/
def textRound {α : Type} (sizes : List Nat) (counter : Name .index)
    (stage : Locals α → ExceptT Error Option (Locals α))
    (writes : List (Nat × Name .predicate × Name .index × Name .scalar))
    (step : Shared α → Locals α → ExceptT Error Option (Locals α))
    (copies : List (Name .scalar × Name .scalar)) (i : UInt64)
    (now : Shared α × List (Locals α)) : ExceptT Error Option (Shared α × List (Locals α)) := do
  let staged ← now.2.mapM fun L => stage (L.set counter i)
  let ws := (staged.map (writesOf writes)).flatten
  if DisjointWrites sizes ws then
    let shared := apply now.1 ws
    let next ← staged.mapM (step shared)
    pure (shared, next.map fun L =>
      Statement.assignAll L (Statement.copying copies))
  else undefined

open Kernel.Block in
/-- Finite execution of the rounds' loop over all lanes, with its guard re-evaluated at every
round: a round that leaves the lanes' counters at one value `c` continues from `c + 1`; lanes
whose counters disagree would take different paths to the barriers, which is undefined. -/
inductive Rounds.Denotes {α : Type}
    (round : UInt64 → Shared α × List (Locals α) →
      ExceptT Error Option (Shared α × List (Locals α)))
    (counter : Name .index) (rounds : UInt64) :
    UInt64 → Shared α × List (Locals α) → Option (Except Error (Shared α × List (Locals α))) →
      Prop where
  /-- A false guard ends the loop with the storage and the lanes unchanged. -/
  | halt {i : UInt64} {now : Shared α × List (Locals α)} (h : ¬ i < rounds) :
      Rounds.Denotes round counter rounds i now (some (.ok now))
  /-- Undefined behavior in a round makes the loop undefined. -/
  | undefined {i : UInt64} {now : Shared α × List (Locals α)} (h : i < rounds)
      (hRound : (round i now).run = none) : Rounds.Denotes round counter rounds i now none
  /-- An error in a round stops the loop with that error. -/
  | error {i : UInt64} {now : Shared α × List (Locals α)} {error : Error} (h : i < rounds)
      (hRound : (round i now).run = some (.error error)) :
      Rounds.Denotes round counter rounds i now (some (.error error))
  /-- A round that leaves the lanes' counters at different values makes the loop undefined. -/
  | split {i : UInt64} {now after : Shared α × List (Locals α)} (h : i < rounds)
      (hRound : (round i now).run = some (.ok after))
      (hSplit : ∃ L ∈ after.2, ∃ L' ∈ after.2, L.get counter ≠ L'.get counter) :
      Rounds.Denotes round counter rounds i now none
  /-- A round that leaves every lane's counter at `c` continues from `c + 1`. -/
  | step {i c : UInt64} {now after : Shared α × List (Locals α)}
      {result : Option (Except Error (Shared α × List (Locals α)))} (h : i < rounds)
      (hRound : (round i now).run = some (.ok after))
      (hSame : ∀ L ∈ after.2, L.get counter = c)
      (hNext : Rounds.Denotes round counter rounds (c + 1) after result) :
      Rounds.Denotes round counter rounds i now result

open Kernel.Block in
/-- Execution of one block of a block kernel: the stores of its lanes, in lane order. Unless the
logical thread count is `bound`, blocks have `lanes` threads and `passes` lets the inputs through,
every thread returns before a barrier and nothing is stored; a block whose threads do not all pass
the index guard would reach the barriers with some threads gone, which is undefined. Otherwise
every lane runs the initial statements from its locals with the index set, the rounds (`rounds`),
then the store statements, and stores what its slots describe. The rounds' outcome is any that
`Rounds.Denotes` relates, so this is a relation on the text's executions. -/
inductive Run {α : Type} (passes : UInt64 → Bool) (bound lanes : UInt64) (sizes : List Nat)
    (init : Locals α → ExceptT Error Option (Locals α)) (counter : Name .index) (rounds : UInt64)
    (stage : Locals α → ExceptT Error Option (Locals α))
    (writes : List (Nat × Name .predicate × Name .index × Name .scalar))
    (step : Shared α → Locals α → ExceptT Error Option (Locals α))
    (copies : List (Name .scalar × Name .scalar))
    (stores : Locals α → ExceptT Error Option (Locals α))
    (slots : List (Name .predicate × Name .index × Name .scalar)) :
    UInt32 → UInt32 → UInt64 → (Nat → Locals α) → Shared α →
      Option (Except Error (List (UInt64 × α))) → Prop where
  /-- Every thread is past the logical thread count. -/
  | idle {block blockSize : UInt32} {count : UInt64} {locals : Nat → Locals α} {junk : Shared α}
      (h : ∀ ℓ < blockSize.toNat, block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64 ≥ count) :
      Run passes bound lanes sizes init counter rounds stage writes step copies stores slots block
        blockSize count locals junk (some (.ok []))
  /-- The block guard returns every thread the index guard let through. -/
  | refused {block blockSize : UInt32} {count : UInt64} {locals : Nat → Locals α}
      {junk : Shared α}
      (h : ¬ (count = bound ∧ blockSize.toNat = lanes.toNat ∧ passes count = true)) :
      Run passes bound lanes sizes init counter rounds stage writes step copies stores slots block
        blockSize count locals junk (some (.ok []))
  /-- Some threads, not all, are past the logical thread count. -/
  | ragged {block blockSize : UInt32} {count : UInt64} {locals : Nat → Locals α}
      {junk : Shared α}
      (hGuard : count = bound ∧ blockSize.toNat = lanes.toNat ∧ passes count = true)
      (h : ∃ ℓ < blockSize.toNat, block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64 ≥ count)
      (h' : ∃ ℓ < blockSize.toNat, block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64 < count) :
      Run passes bound lanes sizes init counter rounds stage writes step copies stores slots block
        blockSize count locals junk none
  /-- Every thread runs the program. -/
  | full {block blockSize : UInt32} {count : UInt64} {locals : Nat → Locals α}
      {junk : Shared α} {roundsResult : Option (Except Error (Shared α × List (Locals α)))}
      (hGuard : count = bound ∧ blockSize.toNat = lanes.toNat ∧ passes count = true)
      (h : ∀ ℓ < blockSize.toNat, block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64 < count)
      (hRounds : ∀ states, ((List.range blockSize.toNat).mapM fun ℓ =>
          init ((locals ℓ).set .index (block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64))).run =
          some (.ok states) →
        Rounds.Denotes (textRound sizes counter stage writes step copies) counter rounds 0
          (junk, states) roundsResult) :
      Run passes bound lanes sizes init counter rounds stage writes step copies stores slots block
        blockSize count locals junk (do
          let _ ← (List.range blockSize.toNat).mapM fun ℓ =>
            init ((locals ℓ).set .index (block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64))
          let final ← ExceptT.mk roundsResult
          let stored ← final.2.mapM stores
          pure (stored.flatMap (Kernel.CUDA.Thread.storesOf slots))).run

/-- **A block past the logical thread count stores nothing.** When every thread of a block is at
or past the logical thread count, the block's only outcome is the empty list of stores, for every
program, guard of at least one lane and shared contents. -/
theorem Run.idle_iff {α : Type} {passes : UInt64 → Bool} {bound lanes : UInt64} {sizes : List Nat}
    {init : Locals α → ExceptT Error Option (Locals α)} {counter : Name .index}
    {rounds : UInt64} {stage : Locals α → ExceptT Error Option (Locals α)}
    {writes : List (Nat × Name .predicate × Name .index × Name .scalar)}
    {step : Kernel.Block.Shared α → Locals α → ExceptT Error Option (Locals α)}
    {copies : List (Name .scalar × Name .scalar)}
    {stores : Locals α → ExceptT Error Option (Locals α)}
    {slots : List (Name .predicate × Name .index × Name .scalar)} {block blockSize : UInt32}
    {count : UInt64} {locals : Nat → Locals α} {junk : Kernel.Block.Shared α}
    {result : Option (Except Error (List (UInt64 × α)))} (hLanes : 0 < lanes.toNat)
    (h : ∀ ℓ < blockSize.toNat, block.toUInt64 * blockSize.toUInt64 + ℓ.toUInt64 ≥ count) :
    Run passes bound lanes sizes init counter rounds stage writes step copies stores slots block
        blockSize count locals junk result ↔ result = some (.ok []) := by
  constructor
  · intro hRun
    cases hRun with
    | idle _ => rfl
    | refused _ => rfl
    | ragged _ _ h' =>
        obtain ⟨ℓ, hℓ, hlt⟩ := h'
        exact absurd (h ℓ hℓ) (UInt64.not_le.mpr hlt)
    | full hGuard hlt _ =>
        have h0 : 0 < blockSize.toNat := by rw [hGuard.2.1]; exact hLanes
        exact absurd (h 0 h0) (UInt64.not_le.mpr (hlt 0 h0))
  · rintro rfl
    exact Run.idle h

/-- The shared arrays' declarations, `__shared__ T inputK[n];` lines for `K = first, first + 1, …`,
decoded to their lengths. -/
inductive SharedDecls.Denotes (format : Format) : Nat → String → List Nat → Prop
  /-- Empty text declares no arrays. -/
  | nil {first : Nat} : SharedDecls.Denotes format first "" []
  /-- One declaration of length `n` below `2 ^ 64`, then the rest. -/
  | cons {first : Nat} {typeText nText rest : String} {sizes : List Nat} (n : Nat)
      (ht : Format.parseType format typeText = some .scalar)
      (hn : Atom.parse format .index nText = some (.index n.toUInt64)) (hlt : n < 2 ^ 64)
      (hRest : SharedDecls.Denotes format (first + 1) rest sizes) :
      SharedDecls.Denotes format first
        (s!"__shared__ {typeText} input{first}[{nText}];\n" ++ rest) (n :: sizes)

/-- The masked stores into shared arrays, `if (mask) inputK[address] = value;` lines with
`K = inputs + a` for one of the `shared` arrays, decoded to the array `a` and the names. -/
inductive Writes.Denotes (inputs shared : Nat) :
    String → List (Nat × Name .predicate × Name .index × Name .scalar) → Prop
  /-- Empty text writes nothing. -/
  | nil : Writes.Denotes inputs shared "" []
  /-- One masked store into shared array `a`, then the rest. -/
  | cons {maskText addressText valueText rest : String}
      {writes : List (Nat × Name .predicate × Name .index × Name .scalar)} (a : Nat)
      (mask : Name .predicate) (address : Name .index) (value : Name .scalar) (hArray : a < shared)
      (hm : Name.parse .predicate maskText = some mask)
      (ha : Name.parse .index addressText = some address)
      (hv : Name.parse .scalar valueText = some value)
      (hRest : Writes.Denotes inputs shared rest writes) :
      Writes.Denotes inputs shared
        (s!"if ({maskText}) input{inputs + a}[{addressText}] = {valueText};\n" ++ rest)
        ((a, mask, address, value) :: writes)

/-- **The complete text of a block kernel**, with a decoded signature, guards, shared
declarations, initial statements, the rounds' loop with its staging statements, shared stores,
barriers, compute statements and copies, and the store statements and output stores. Its meaning
is the block-level relation `Run`: the compute statements' text has its meaning for every shared
contents, as operands after the inputs. As for `Kernel.CUDA.Source`, physical buffers, launch
coordinates and NVIDIA compilation remain external contracts. So do the launch's shape, which is
one-dimensional with blocks of `lanes × 1 × 1` threads for the guard's `lanes`; the shared arrays,
which belong to the block and keep their values between barriers; and the barriers:
`__syncthreads()` makes every thread of the block wait until all have reached it, with their shared
stores visible to all, which is what `textRound` executes. A shared slot no write has filled
reads its value in the storage the block starts with; that a program reads only slots it has
written is a theorem about the program (`Matmul.Staged.reads_apply_blockWrites`), not part of this
semantics. -/
inductive Denotes (format : Format) (arithmetic : Arithmetic format.Value) (inputs : Nat)
    (size : Nat → UInt64) (load : Nat → UInt64 → format.Value) :
    String → (UInt32 → UInt32 → UInt64 → (Nat → Locals format.Value) →
      Kernel.Block.Shared format.Value →
      Option (Except Error (List (UInt64 × format.Value))) → Prop) → Prop where
  /-- The entry point with decoded arguments, guards, shared declarations and statements denotes
  `Run` of their semantics. -/
  | kernel {arguments : List String}
      {boundText lanesText checksText sharedText initText counterText roundsText stageText
        writesText stepText copiesText storesText slotsText : String}
      {init stage stores : Locals format.Value → ExceptT Error Option (Locals format.Value)}
      {step : Kernel.Block.Shared format.Value → Locals format.Value →
        ExceptT Error Option (Locals format.Value)}
      (bound lanes : UInt64) (checks : List (Nat × UInt64)) (sizes : List Nat)
      (counter : Name .index)
      (rounds : UInt64) (writes : List (Nat × Name .predicate × Name .index × Name .scalar))
      (copies : List (Name .scalar × Name .scalar))
      (slots : List (Name .predicate × Name .index × Name .scalar))
      (hArguments : Arguments.Denotes format 0 inputs arguments)
      (hBound : Atom.parse format .index boundText = some (.index bound))
      (hLanes : Atom.parse format .index lanesText = some (.index lanes))
      (hChecks : Guard.Denotes format checksText checks)
      (hShared : SharedDecls.Denotes format inputs sharedText sizes)
      (hInit : Statement.Denotes format arithmetic inputs size load initText init)
      (hCounter : Name.parse .index counterText = some counter)
      (hRounds : Atom.parse format .index roundsText = some (.index rounds))
      (hStage : Statement.Denotes format arithmetic inputs size load stageText stage)
      (hWrites : Writes.Denotes inputs sizes.length writesText writes)
      (hStep : ∀ shared, Statement.Denotes format arithmetic (inputs + sizes.length)
        (sharedSize size inputs sizes) (sharedLoad load inputs shared) stepText (step shared))
      (hCopies : Copies.Denotes copiesText copies)
      (hStores : Statement.Denotes format arithmetic inputs size load storesText stores)
      (hSlots : Kernel.CUDA.Thread.Stores.Denotes slotsText slots) :
      Denotes format arithmetic inputs size load
        (s!"extern \"C\" __global__ void torchlean_kernel({", ".intercalate arguments}) \{\n" ++
          "unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + \
            threadIdx.x;\n" ++
          "if (index >= count) return;\n" ++
          (s!"if (count != {boundText} || blockDim.x != {lanesText}" ++ checksText ++
            ") return;\n") ++
          sharedText ++ initText ++
          (s!"for (unsigned long long {counterText} = 0ULL; {counterText} < {roundsText}; " ++
            s!"++{counterText}) \{\n" ++ stageText ++ writesText ++ "__syncthreads();\n" ++
            stepText ++ copiesText ++ "__syncthreads();\n}\n") ++
          storesText ++ slotsText ++ "}\n")
        (Run (fun _ => Guard.isSatisfied checks size) bound lanes sizes init
            counter rounds stage writes
          step copies stores slots)

/-- The emitted shared declarations decode to the arrays' lengths, in order, when every length is
below `2 ^ 64`. -/
theorem SharedDecls.denotes_sharedLines (format : Format) :
    (sizes : List Nat) → (first : Nat) → (∀ n ∈ sizes, n < 2 ^ 64) →
      SharedDecls.Denotes format first
        (sharedLines (Format.typeName format) first sizes) sizes
  | [], _, _ => SharedDecls.Denotes.nil
  | n :: rest, first, h => SharedDecls.Denotes.cons n (by cases format <;> rfl)
      (Atom.parse_indexLiteral format n.toUInt64) (h n List.mem_cons_self)
      (SharedDecls.denotes_sharedLines format rest (first + 1)
        fun m hm => h m (List.mem_cons_of_mem _ hm))

/-- The emitted shared stores decode to the writes they were rendered from, in order, when every
write goes to one of the `shared` arrays. -/
theorem Writes.denotes_writeLines (inputs shared : Nat) :
    (writes : List (Nat × Name .predicate × Name .index × Name .scalar)) →
      (∀ x ∈ writes, x.1 < shared) → Writes.Denotes inputs shared (writeLines inputs writes) writes
  | [], _ => Writes.Denotes.nil
  | (a, mask, address, value) :: rest, h => Writes.Denotes.cons a mask address value
      (h (a, mask, address, value) List.mem_cons_self) (Name.parse_render mask)
      (Name.parse_render address)
      (Name.parse_render value)
      (Writes.denotes_writeLines inputs shared rest fun x hx => h x (List.mem_cons_of_mem _ hx))

open Kernel.Block in
/-- The compute statements' reads, as the checked reader of their operands: the inputs, then the
shared arrays. -/
theorem reader_eq {α : Type} (read : Reader α) (inputs : Nat) (sizes : List Nat)
    (size : Nat → UInt64) (load : Nat → UInt64 → α) (shared : Shared α)
    (hSizes : ∀ n ∈ sizes, n < 2 ^ 64)
    (hRead : ∀ operand, operand < inputs → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index)) :
    ∀ operand, operand < inputs + sizes.length → ∀ index,
      reader read inputs sizes shared operand index =
        if index ≥ sharedSize size inputs sizes operand then
          .error (.bounds operand index (sharedSize size inputs sizes operand).toNat)
        else .ok (sharedLoad load inputs shared operand index) := by
  intro operand hop index
  unfold reader sharedSize sharedLoad
  by_cases hin : operand < inputs
  · simp only [hin, ↓reduceIte]
    exact hRead operand hin index
  · simp only [hin, ↓reduceIte]
    have hlt : operand - inputs < sizes.length := by omega
    rw [List.getElem?_eq_getElem hlt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt,
      Option.getD_some]
    have hn := hSizes _ (List.getElem_mem hlt)
    simp only
    rw [Nat.toNat_toUInt64_of_lt hn]
    by_cases hi : index.toNat < sizes[operand - inputs]
    · have : ¬ index ≥ (sizes[operand - inputs]).toUInt64 := by
        rw [ge_iff_le, UInt64.not_le, UInt64.lt_iff_toNat_lt, Nat.toNat_toUInt64_of_lt hn]; exact hi
      simp [hi, this]
    · have : index ≥ (sizes[operand - inputs]).toUInt64 := by
        rw [ge_iff_le, UInt64.le_iff_toNat_le, Nat.toNat_toUInt64_of_lt hn]; omega
      simp [hi, this]

/-- Lowering a block program lowers, in order and from consecutive allocations, its initial state,
the round counter, the stage's body, the stage's masks and addresses, the step under the state,
the counter and the thread index, and the stores' masks and addresses. -/
theorem run_lowerProgram {α : Type} (p : Kernel.Block.Program α) (first : Nat) :
    (lowerProgram p).run first =
      let ((ic, state), n₁) := (Kernel.CUDA.Thread.lower Names.output p.init).run first
      let ((bc, values), n₂) :=
          (Kernel.CUDA.Thread.lower (stageNames (.temporary n₁)) p.stage.body).run
        (n₁ + 1)
      let ((wc, writes), n₃) := (Kernel.CUDA.Thread.lowerMasked (stageNames (.temporary n₁))
        p.stage.mask p.stage.address (List.finRange p.stage.writes)).run n₂
      let ((sc, next), n₄) := (Kernel.CUDA.Thread.lower (Kernel.CUDA.Thread.pushNames p.state state
        (stageNames (.temporary n₁))) p.step).run n₃
      let ((oc, slots), n₅) :=
        (Kernel.CUDA.Thread.lowerMasked Names.output p.mask p.address (List.finRange p.slots)).run
            n₄
      (⟨ic, state, .temporary n₁, .seq bc wc,
        writes.map fun x => (p.stage.array x.1, x.2.1, x.2.2, values x.1), sc, next, oc,
        slots.map fun x => (x.2.1, x.2.2, state (p.stateOf x.1))⟩, n₅) :=
  rfl

/-- **The text of a block kernel has its named semantics.** Successfully rendered source denotes
the block-level relation `Run` of its lowered statements, run with direct reads: the compute
statements read the shared arrays as operands after the inputs (`Kernel.Block.reader`). It needs
no certificate of a fresh output, and holds for the text of `source`, which is that of `render`. -/
theorem denotes_source (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (p : Kernel.Block.Program format.Value) (blocks : Nat) (need : Array UInt64)
    (fits : Block.Program.Fits p blocks need)
    (hRead : ∀ operand, operand < need.size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {generated : Source} (hSource : render format p blocks need fits = .ok generated) :
    let l := ((lowerProgram p).run 0).1
    Denotes format arithmetic need.size size load generated.text
      (Run (fun _ => Guard.isSatisfied (need.toList.zipIdx.map fun (n, i) => (i, n)) size)
        (blocks * p.lanes).toUInt64 p.lanes.toUInt64 p.shared
        (Loads.direct.run (l.init.eval arithmetic read)) l.counter p.rounds.toUInt64
        (Loads.direct.run (l.stage.eval arithmetic read)) l.writes
        (fun shared => Loads.direct.run
          (l.step.eval arithmetic (Kernel.Block.reader read need.size p.shared shared)))
        (List.ofFn fun i => (l.state i, l.next i))
        (Loads.direct.run (l.stores.eval arithmetic read)) l.slots) := by
  unfold render at hSource
  split at hSource
  · cases hSource
  rename_i hBounds
  have hSizes : ∀ n ∈ p.shared, n < 2 ^ 64 := fun n hn => by
    have : ¬ p.shared.any (· ≥ 2 ^ 64) = true := fun h =>
      hBounds (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
    simp only [List.any_eq_true, decide_eq_true_eq, not_exists, not_and, not_le] at this
    exact this n hn
  have hArrays : ∀ w, p.stage.array w < p.shared.length := fun w => by
    have : ¬ (List.finRange p.stage.writes).any (fun w => p.shared.length ≤ p.stage.array w) =
        true := fun h => hBounds (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
    simp only [List.any_eq_true, List.mem_finRange, true_and, decide_eq_true_eq, not_exists,
      not_le] at this
    exact this w
  -- The statements' text semantics, piece by piece.
  have hInit := @Kernel.CUDA.Thread.denotes_lower format arithmetic read need.size .direct size load
    hRead _ _ p.init Names.output 0 (Names.output_before 0)
  have hInitBounds := Kernel.CUDA.Thread.lower_bounds p.init Names.output 0 (Names.output_before 0)
  simp only [StateT.run] at hSource ⊢
  rw [show lowerProgram p 0 = (lowerProgram p).run 0 from rfl, run_lowerProgram] at hSource ⊢
  generalize (Kernel.CUDA.Thread.lower Names.output p.init).run 0 =
      ir at hInit hInitBounds hSource ⊢
  rcases ir with ⟨⟨ic, state⟩, n₁⟩
  dsimp only at hInit hInitBounds hSource ⊢
  have hStageNames : ∀ {t : Ty} (v : Var [.index, .index] t),
      ((stageNames (.temporary n₁)).get v).Before (n₁ + 1) := fun v => by
    cases v with
    | zero => change n₁ < n₁ + 1; omega
    | succ v => cases v with | zero => trivial | succ v => nomatch v
  have hBody := @Kernel.CUDA.Thread.denotes_lower format arithmetic read need.size .direct size load
    hRead _ _ p.stage.body (stageNames (.temporary n₁)) (n₁ + 1) hStageNames
  have hBodyBounds := Kernel.CUDA.Thread.lower_bounds p.stage.body
      (stageNames (.temporary n₁)) (n₁ + 1)
    hStageNames
  generalize (Kernel.CUDA.Thread.lower (stageNames (.temporary n₁)) p.stage.body).run (n₁ + 1) = br
    at hBody hBodyBounds hSource ⊢
  rcases br with ⟨⟨bc, values⟩, n₂⟩
  dsimp only at hBody hBodyBounds hSource ⊢
  have hWritesText := @Kernel.CUDA.Thread.denotes_lowerMasked format arithmetic
      read need.size .direct
    size load hRead _ _ (stageNames (.temporary n₁)) p.stage.mask p.stage.address
    (List.finRange p.stage.writes) n₂ (fun v => Name.before_mono _ hBodyBounds.1 (hStageNames v))
  have hWritesBounds :=
      Kernel.CUDA.Thread.lowerMasked_bounds (stageNames (.temporary n₁)) p.stage.mask
    p.stage.address (List.finRange p.stage.writes) n₂
    (fun v => Name.before_mono _ hBodyBounds.1 (hStageNames v))
  simp only [StateT.run] at hWritesText hWritesBounds hSource ⊢
  generalize
      (Kernel.CUDA.Thread.lowerMasked (stageNames (.temporary n₁)) p.stage.mask p.stage.address
    (List.finRange p.stage.writes)) n₂ = wr at hWritesText hWritesBounds hSource ⊢
  rcases wr with ⟨⟨wc, ws⟩, n₃⟩
  dsimp only at hWritesText hWritesBounds hSource ⊢
  have hWritesIn : ∀ x ∈ ws.map (fun x => (p.stage.array x.1, x.2.1, x.2.2, values x.1)),
      x.1 < p.shared.length := fun x hx => by
    obtain ⟨y, -, rfl⟩ := List.mem_map.mp hx
    exact hArrays y.1
  have hStateNames : ∀ {t : Ty}
      (v : Var (Kernel.Thread.tuple .scalar p.state ++ [.index, .index]) t),
      ((Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))).get v).Before n₃ :=
    Kernel.CUDA.Thread.pushNames_before _ _ _ (fun i => by
        obtain ⟨k, hk, -, hk₂⟩ := hInitBounds.2.1
        rw [hk i]; change k + i.val < n₃; omega)
      (fun v => Name.before_mono _ (by omega) (hStageNames v))
  have hStep := fun shared => @Kernel.CUDA.Thread.denotes_lower format arithmetic
    (Kernel.Block.reader read need.size p.shared shared) (need.size + p.shared.length) .direct
    (sharedSize size need.size p.shared) (sharedLoad load need.size shared)
    (reader_eq read need.size p.shared size load shared hSizes hRead) _ _ p.step
    (Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))) n₃ hStateNames
  have hStepBounds := Kernel.CUDA.Thread.lower_bounds p.step
    (Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))) n₃ hStateNames
  simp only [StateT.run] at hStep hStepBounds hSource ⊢
  generalize (Kernel.CUDA.Thread.lower (Kernel.CUDA.Thread.pushNames p.state state
    (stageNames (.temporary n₁))) p.step) n₃ = sr at hStep hStepBounds hSource ⊢
  rcases sr with ⟨⟨sc, next⟩, n₄⟩
  dsimp only at hStep hStepBounds hSource ⊢
  have hStores := @Kernel.CUDA.Thread.denotes_lowerMasked format arithmetic read
      need.size .direct size
    load hRead _ _ Names.output p.mask p.address (List.finRange p.slots) n₄
    (Names.output_before n₄)
  simp only [StateT.run] at hStores hSource ⊢
  generalize (Kernel.CUDA.Thread.lowerMasked Names.output p.mask p.address (List.finRange p.slots))
      n₄ =
    or at hStores hSource ⊢
  rcases or with ⟨⟨oc, os⟩, n₅⟩
  dsimp only at hStores hSource ⊢
  -- Split on the rendering of the init, stage, step and store statements.
  cases hRi : Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) need.size
      ic .direct with
  | error e => simp [hRi, bind, Except.bind] at hSource
  | ok initText =>
  cases hRs : Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) need.size
      (.seq bc wc) .direct with
  | error e => simp [hRi, hRs, bind, Except.bind] at hSource
  | ok stageText =>
  cases hRt : Statement.render (.native format (fun x => (Literal.ofValue format x).bits))
      (need.size + p.shared.length) sc .direct with
  | error e => simp [hRi, hRs, hRt, bind, Except.bind] at hSource
  | ok stepText =>
  cases hRo : Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) need.size
      oc .direct with
  | error e => simp [hRi, hRs, hRt, hRo, bind, Except.bind] at hSource
  | ok storesText =>
  simp only [hRi, hRs, hRt, hRo, bind, Except.bind, pure, Except.pure, Except.ok.injEq]
    at hSource
  subst hSource
  have hStageText : Statement.Denotes format arithmetic need.size size load stageText
      (Loads.direct.run ((Statement.seq bc wc).eval arithmetic read)) :=
    Statement.denotes_render_seq format arithmetic read need.size .direct size load bc wc
      hBody hWritesText hRs
  have hDenotes := Denotes.kernel (format := format) (arithmetic := arithmetic)
    (size := size) (load := load) (bound := (blocks * p.lanes).toUInt64)
    (lanes := p.lanes.toUInt64)
    (checks := need.toList.zipIdx.map fun (n, i) => (i, n)) (sizes := p.shared)
    (counter := .temporary n₁) (rounds := p.rounds.toUInt64)
    (writes := ws.map fun x => (p.stage.array x.1, x.2.1, x.2.2, values x.1))
    (copies := List.ofFn fun i => (state i, next i))
    (slots := os.map fun x => (x.2.1, x.2.2, state (p.stateOf x.1)))
    (Arguments.denotes_range format need.size) (Atom.parse_indexLiteral format _)
    (Atom.parse_indexLiteral format _) (Guard.denotes_extentChecks format need)
    (SharedDecls.denotes_sharedLines format _ _ hSizes)
    (hInit hRi) (Name.parse_render _) (Atom.parse_indexLiteral format _) hStageText
    (Writes.denotes_writeLines need.size p.shared.length _ hWritesIn)
    (fun shared => hStep shared hRt)
    (Copies.denotes_copyLines _) (hStores hRo) (Kernel.CUDA.Thread.Stores.denotes_storeLines _)
  unfold header guard roundLoop
  simpa only [String.append_assoc] using hDenotes

/-! ## The named statements run the block program -/

section Eval

open Kernel.Block

/-- A `mapM` over the images `L x` of a list whose steps all run successfully with `g x` runs
successfully with the mapped list: `List.mapM_eq_pure` in `ExceptT Error Option`. -/
theorem mapM_map_run_ok {β δ γ : Type} (L : β → δ) (f : δ → ExceptT Error Option γ)
    (g : β → γ) (l : List β) (h : ∀ x ∈ l, (f (L x)).run = some (.ok (g x))) :
    ((l.map L).mapM f).run = some (.ok (l.map g)) := by
  rw [List.mapM_map]
  exact congrArg ExceptT.run (List.mapM_eq_pure (f ∘ L) g l h)

/-- What a lane's locals hold between rounds: its thread index, and its state in the state's
locals. -/
def LaneInvariant {α : Type} {n : Nat} (state : Fin n → Name .scalar)
    (index : UInt64) (S : Fin n → α)
    (L : Locals α) : Prop :=
  L.get .index = index ∧ ∀ i, L.get (state i) = S i

/-- The text's thread index, `blockIdx.x * blockDim.x + threadIdx.x` at a block of `lanes`
threads, is the program's. -/
theorem thread_eq {lanes b : Nat} (hl : lanes < 2 ^ 32) (hb : b < 2 ^ 32) (ℓ : Nat) :
    b.toUInt32.toUInt64 * lanes.toUInt32.toUInt64 + ℓ.toUInt64 = thread lanes b ℓ := by
  have hcast : ∀ n : Nat, n < 2 ^ 32 → n.toUInt32.toUInt64 = n.toUInt64 := fun n hn => by
    rw [Nat.toUInt32_eq, Nat.toUInt64_eq]
    exact UInt32.toUInt64_ofNat' (by omega) |>.trans rfl
  rw [hcast b hb, hcast lanes hl]
  simp only [thread, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- **The named statements of a block kernel run its program.** When every lane's initial state,
writes, steps and stores succeed in the block program, with states `S r ℓ`, writes `W r ℓ` and
stores `out ℓ`, and each round's writes are disjoint, then a block below the thread count whose
threads all pass the guards stores `out 0, out 1, …`, in lane order, from any locals and any
shared contents: the text's execution (`Run`) of the lowered statements, with direct reads, has
that outcome and no other. -/
theorem run_full {α : Type} (p : Kernel.Block.Program α) (arithmetic : Arithmetic α)
    (read : Reader α) (b : Nat)
    (S : Nat → Nat → Fin p.state → α) (W : Nat → Nat → List (Write α))
    (out : Nat → List (UInt64 × α))
    (hinit : ∀ ℓ < p.lanes,
      p.init.eval arithmetic read (Env.output (thread p.lanes b ℓ)) = .ok (S 0 ℓ))
    (hW : ∀ r < p.rounds, ∀ ℓ < p.lanes,
      p.stage.run arithmetic read r.toUInt64 (thread p.lanes b ℓ) = .ok (W r ℓ))
    (hd : ∀ r < p.rounds, DisjointWrites p.shared ((List.range p.lanes).map (W r)).flatten)
    (hS : ∀ r < p.rounds, ∀ shared, ∀ ℓ < p.lanes, p.step.eval arithmetic
      (reader read p.inputs p.shared (apply shared ((List.range p.lanes).map (W r)).flatten))
      (Env.slots (t := .scalar) p.state (S r ℓ)
        (Env.stage r.toUInt64 (thread p.lanes b ℓ))) =
        .ok (S (r + 1) ℓ))
    (hstores : ∀ ℓ < p.lanes,
      p.stores arithmetic read (thread p.lanes b ℓ) (S p.rounds ℓ) = .ok (out ℓ))
    (hR : p.rounds < 2 ^ 64) (hb : b < 2 ^ 32) (hl0 : 0 < p.lanes) (hl : p.lanes < 2 ^ 32)
    {passes : UInt64 → Bool} {bound count : UInt64} {locals : Nat → Locals α} {junk : Shared α}
    (hguard : count = bound ∧ passes count = true)
    (hlanes : ∀ ℓ < p.lanes, (b * p.lanes + ℓ).toUInt64 < count)
    {result : Option (Except Error (List (UInt64 × α)))} :
    Run passes bound p.lanes.toUInt64 p.shared
      (Loads.direct.run (((lowerProgram p).run 0).1.init.eval arithmetic read))
      ((lowerProgram p).run 0).1.counter p.rounds.toUInt64
      (Loads.direct.run (((lowerProgram p).run 0).1.stage.eval arithmetic read))
      ((lowerProgram p).run 0).1.writes
      (fun shared => Loads.direct.run (((lowerProgram p).run 0).1.step.eval arithmetic
        (reader read p.inputs p.shared shared)))
      (List.ofFn fun i => (((lowerProgram p).run 0).1.state i, ((lowerProgram p).run 0).1.next i))
      (Loads.direct.run (((lowerProgram p).run 0).1.stores.eval arithmetic read))
      ((lowerProgram p).run 0).1.slots b.toUInt32 p.lanes.toUInt32 count locals junk result ↔
    result = some (.ok ((List.range p.lanes).map out).flatten) := by
  have hindex := thread_eq hl hb
  have hsize : p.lanes.toUInt32.toNat = p.lanes := by
    rw [Nat.toUInt32_eq, UInt32.toNat_ofNat']; exact Nat.mod_eq_of_lt hl
  have hsame : p.lanes.toUInt32.toNat = p.lanes.toUInt64.toNat := by
    rw [hsize, Nat.toUInt64_eq, UInt64.toNat_ofNat']; exact (Nat.mod_eq_of_lt (by omega)).symm
  -- The lowered statements and the names they use.
  rw [run_lowerProgram]
  have hInitEval := fun (L : Locals α) (w : UInt64) (hw : L.get .index = w) =>
    Kernel.CUDA.Thread.eval_lower p.init Names.output 0 L (Env.output w) (Names.output_before 0)
      (Names.output_scope hw) arithmetic read
  have hInitBounds := Kernel.CUDA.Thread.lower_bounds p.init Names.output 0 (Names.output_before 0)
  generalize (Kernel.CUDA.Thread.lower Names.output p.init).run 0 = ir
    at hInitEval hInitBounds ⊢
  rcases ir with ⟨⟨ic, state⟩, n₁⟩
  dsimp only at hInitEval hInitBounds ⊢
  have hStageNames : ∀ {t : Ty} (v : Var [.index, .index] t),
      ((stageNames (.temporary n₁)).get v).Before (n₁ + 1) := fun v => by
    cases v with
    | zero => change n₁ < n₁ + 1; omega
    | succ v => cases v with | zero => trivial | succ v => nomatch v
  have hBodyEval := fun (L : Locals α) (env : Env α [.index, .index])
      (hs : ∀ {t : Ty} (v : Var [.index, .index] t),
        L.get ((stageNames (.temporary n₁)).get v) = env.get v) =>
    Kernel.CUDA.Thread.eval_lower p.stage.body (stageNames (.temporary n₁)) (n₁ + 1)
        L env hStageNames hs
      arithmetic read
  have hBodyBounds := Kernel.CUDA.Thread.lower_bounds p.stage.body
      (stageNames (.temporary n₁)) (n₁ + 1)
    hStageNames
  generalize (Kernel.CUDA.Thread.lower (stageNames (.temporary n₁)) p.stage.body).run (n₁ + 1) = br
    at hBodyEval hBodyBounds ⊢
  rcases br with ⟨⟨bc, values⟩, n₂⟩
  dsimp only at hBodyEval hBodyBounds ⊢
  have hNames₂ : ∀ {t : Ty} (v : Var [.index, .index] t),
      ((stageNames (.temporary n₁)).get v).Before n₂ :=
    fun v => Name.before_mono _ hBodyBounds.1 (hStageNames v)
  have hWritesEval := fun (env : Env α [.index, .index]) (L : Locals α)
      (hs : ∀ {t : Ty} (v : Var [.index, .index] t),
        L.get ((stageNames (.temporary n₁)).get v) = env.get v) =>
    Kernel.CUDA.Thread.eval_lowerMasked (stageNames (.temporary n₁)) p.stage.mask p.stage.address
      arithmetic read env (List.finRange p.stage.writes) n₂ L hNames₂ hs
  have hWritesBounds :=
      Kernel.CUDA.Thread.lowerMasked_bounds (stageNames (.temporary n₁)) p.stage.mask
    p.stage.address (List.finRange p.stage.writes) n₂ hNames₂
  simp only [StateT.run] at hWritesEval hWritesBounds ⊢
  generalize
      (Kernel.CUDA.Thread.lowerMasked (stageNames (.temporary n₁)) p.stage.mask p.stage.address
    (List.finRange p.stage.writes)) n₂ = wr at hWritesEval hWritesBounds ⊢
  rcases wr with ⟨⟨wc, ws⟩, n₃⟩
  dsimp only at hWritesEval hWritesBounds ⊢
  set writes := ws.map fun x => (p.stage.array x.1, x.2.1, x.2.2, values x.1) with hwrites
  obtain ⟨k, hk, -, hkn⟩ := hInitBounds.2.1
  have hStateNames : ∀ {t : Ty}
      (v : Var (Kernel.Thread.tuple .scalar p.state ++ [.index, .index]) t),
      ((Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))).get v).Before n₃ :=
    Kernel.CUDA.Thread.pushNames_before _ _ _ (fun i => by rw [hk]; change k + i.val < n₃; omega)
      (fun v => Name.before_mono _ (by omega) (hStageNames v))
  have hStepEval := fun (rd : Reader α) (L : Locals α)
      (env : Env α (Kernel.Thread.tuple .scalar p.state ++ [.index, .index]))
      (hs : ∀ {t : Ty} (v : Var (Kernel.Thread.tuple .scalar p.state ++ [.index, .index]) t),
        L.get ((Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))).get v) =
          env.get v) =>
    Kernel.CUDA.Thread.eval_lower p.step (Kernel.CUDA.Thread.pushNames p.state state
      (stageNames (.temporary n₁))) n₃ L env hStateNames hs arithmetic rd
  have hStepBounds := Kernel.CUDA.Thread.lower_bounds p.step
    (Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))) n₃ hStateNames
  simp only [StateT.run] at hStepEval hStepBounds ⊢
  generalize (Kernel.CUDA.Thread.lower (Kernel.CUDA.Thread.pushNames p.state state
    (stageNames (.temporary n₁))) p.step) n₃ = sr at hStepEval hStepBounds ⊢
  rcases sr with ⟨⟨sc, next⟩, n₄⟩
  dsimp only at hStepEval hStepBounds ⊢
  have hStoresEval := fun (w : UInt64) (L : Locals α) (hw : L.get .index = w) =>
    Kernel.CUDA.Thread.eval_lowerMasked Names.output p.mask p.address arithmetic read (Env.output w)
      (List.finRange p.slots) n₄ L (Names.output_before n₄) (Names.output_scope hw)
  have hStoresBounds := Kernel.CUDA.Thread.lowerMasked_bounds Names.output p.mask p.address
    (List.finRange p.slots) n₄ (Names.output_before n₄)
  simp only [StateT.run] at hStoresEval hStoresBounds ⊢
  generalize (Kernel.CUDA.Thread.lowerMasked Names.output p.mask p.address (List.finRange p.slots))
      n₄ =
    or at hStoresEval hStoresBounds ⊢
  rcases or with ⟨⟨oc, os⟩, n₅⟩
  dsimp only at hStoresEval hStoresBounds ⊢
  set slots := os.map fun x => (x.2.1, x.2.2, state (p.stateOf x.1)) with hslots
  obtain ⟨k', hk', hk'₁, -⟩ := hStepBounds.2.1
  -- Every lane's initial statements.
  have hInitLane : ∀ ℓ, ∃ L : Locals α, ℓ < p.lanes →
      (Loads.direct.run (ic.eval arithmetic read)
          ((locals ℓ).set .index (thread p.lanes b ℓ))).run = some (.ok L) ∧
        LaneInvariant state (thread p.lanes b ℓ) (S 0 ℓ) L := by
    intro ℓ
    by_cases hℓ : ℓ < p.lanes
    · have h := hInitEval ((locals ℓ).set .index (thread p.lanes b ℓ)) (thread p.lanes b ℓ)
        (Locals.get_set _ _ _)
      rw [hinit ℓ hℓ] at h
      obtain ⟨after, hEval, hValues⟩ := exists_eq_ok_of_map _ _ _ h
      have hFrame := Statement.eval_frame arithmetic read ic 0 hInitBounds.2.2 _ after hEval
      refine ⟨after, fun _ => ⟨?_, ?_, fun i => ?_⟩⟩
      · show ExceptT.run (ExceptT.mk (Loads.direct.observe _)) = _
        rw [hEval, Loads.observe_ok]; rfl
      · rw [hFrame .index .index trivial]; exact Locals.get_set _ _ _
      · exact congrFun hValues i
    · exact ⟨locals ℓ, fun h => absurd h hℓ⟩
  choose L₀ hL₀ using hInitLane
  -- The copies ending a round.
  have hcopies : ∀ B : Locals α,
      let C := Statement.assignAll B
        (Statement.copying (List.ofFn fun i => (state i, next i)))
      (∀ i, C.get (state i) = B.get (next i)) ∧ C.get (.temporary n₁ : Name .index) =
        B.get (.temporary n₁ : Name .index) ∧ C.get .index = B.get .index := by
    intro B
    have hcopy : Statement.copying (List.ofFn fun i => (state i, next i)) =
        List.ofFn fun i => ((.temporary (k + i.val) : Name .scalar), (Atom.var (next i) :
          Atom α Name .scalar)) := by
      simp only [Statement.copying, List.map_ofFn, Function.comp_def, hk]
    have hOutside : ∀ i,
        Kernel.CUDA.Atom.Outside k p.state (Atom.var (next i) : Atom α Name .scalar) :=
      fun i => by
        change Kernel.CUDA.Name.Outside k p.state (next i)
        rw [hk']; simp only [Kernel.CUDA.Name.Outside]; omega
    dsimp only
    rw [hcopy]
    refine ⟨fun i => ?_, ?_, ?_⟩
    · rw [hk i]
      exact Kernel.CUDA.Thread.get_assignAll_self p.state k B _ hOutside i
    · exact Kernel.CUDA.Thread.get_assignAll_outside p.state k B _ _ (by
        simp only [Kernel.CUDA.Name.Outside]; omega)
    · exact Kernel.CUDA.Thread.get_assignAll_outside p.state k B _ _ trivial
  -- A lane's round.
  have hRoundLane : ∀ r < p.rounds, ∀ ℓ < p.lanes, ∀ L : Locals α,
      LaneInvariant state (thread p.lanes b ℓ) (S r ℓ) L → ∀ shared : Shared α,
      ∃ A B : Locals α,
        (Loads.direct.run ((Statement.seq bc wc).eval arithmetic read)
          (L.set (.temporary n₁ : Name .index) r.toUInt64)).run = some (.ok A) ∧
        writesOf writes A = W r ℓ ∧
        (Loads.direct.run (sc.eval arithmetic (reader read p.inputs p.shared
          (apply shared ((List.range p.lanes).map (W r)).flatten))) A).run = some (.ok B) ∧
        LaneInvariant state (thread p.lanes b ℓ) (S (r + 1) ℓ) (Statement.assignAll B
          (Statement.copying (List.ofFn fun i => (state i, next i)))) ∧
        (Statement.assignAll B (Statement.copying
          (List.ofFn fun i => (state i, next i)))).get (.temporary n₁ : Name .index) =
          r.toUInt64 := by
    intro r hr ℓ hℓ L hL shared
    obtain ⟨hLi, hLs⟩ := hL
    let L' := L.set (.temporary n₁ : Name .index) r.toUInt64
    let env : Env α [.index, .index] := Env.stage r.toUInt64 (thread p.lanes b ℓ)
    have hCounter' : L'.get (.temporary n₁ : Name .index) = r.toUInt64 := Locals.get_set _ _ _
    have hIndex' : L'.get .index = thread p.lanes b ℓ := by
      rw [Locals.get_set_of_ne _ _ _ _ (Name.index_ne_temporary _)]; exact hLi
    have hState' : ∀ i, L'.get (state i) = S r ℓ i := fun i => by
      rw [Locals.get_set_of_ne _ _ _ _ (by
        rw [hk i]; intro h
        have := (Name.temporary_render_eq h).2
        omega)]
      exact hLs i
    have hScope₁ : ∀ {t : Ty} (v : Var [.index, .index] t),
        L'.get ((stageNames (.temporary n₁)).get v) = env.get v := fun v => by
      cases v with
      | zero => exact hCounter'
      | succ v => cases v with | zero => exact hIndex' | succ v => nomatch v
    -- The stage's body and writes, from the program's.
    have hStage := hW r hr ℓ hℓ
    unfold Kernel.Block.Stage.run at hStage
    cases hvals : p.stage.body.eval arithmetic read env with
    | error e => simp [env, hvals, bind, Except.bind] at hStage
    | ok vals =>
    have hb₁ := hBodyEval L' env hScope₁
    rw [hvals] at hb₁
    obtain ⟨after₁, hEval₁, hValues₁⟩ := exists_eq_ok_of_map _ _ _ hb₁
    have hFrame₁ := Statement.eval_frame arithmetic read bc (n₁ + 1) hBodyBounds.2.2 L' after₁
        hEval₁
    have hw := hWritesEval env after₁
      (fun v => by rw [hFrame₁ _ _ (hStageNames v)]; exact hScope₁ v)
    simp only [env, hvals, bind, Except.bind] at hStage
    rw [show Env.stage r.toUInt64 (thread p.lanes b ℓ) = env from rfl] at hStage
    cases hX : Kernel.Thread.evalMasked arithmetic read env p.stage.mask p.stage.address
        (List.finRange p.stage.writes) with
    | error e => simp [hX] at hStage
    | ok xs =>
    simp only [hX, pure, Except.pure, Except.ok.injEq] at hStage
    rw [hX] at hw
    obtain ⟨after₂, hEval₂, hxs⟩ := exists_eq_ok_of_map _ _ _ hw
    have hFrame₂ := Statement.eval_frame arithmetic read wc n₂ hWritesBounds.2 after₁ after₂ hEval₂
    have hWrites₂ : writesOf writes after₂ = W r ℓ := by
      rw [hwrites, writesOf_map, hxs, ← hStage]
      congr 1
      funext a w
      obtain ⟨m, hm, -, hm₂⟩ := hBodyBounds.2.1
      rw [hFrame₂ _ _ (by rw [hm w]; change m + w.val < n₂; omega), ← congrFun hValues₁ w]
    have hStageRun : ((Statement.seq bc wc).eval arithmetic read L').run = some (.ok after₂) := by
      show ((bc.eval arithmetic read L' >>= fun a => wc.eval arithmetic read a) :
        ExceptT Error Option _).run = _
      simp only [ExceptT.run_bind, hEval₁]
      exact hEval₂
    -- What the stage leaves: the counter, the index and the state.
    have hKeep : ∀ {t : Ty} (name : Name t), name.Before (n₁ + 1) →
        after₂.get name = L'.get name := fun name h => by
      rw [hFrame₂ _ _ (Name.before_mono _ hBodyBounds.1 h), hFrame₁ _ _ h]
    have hStateA : ∀ i, after₂.get (state i) = S r ℓ i := fun i => by
      rw [hKeep _ (by rw [hk i]; change k + i.val < n₁ + 1; omega)]; exact hState' i
    have hCounterA : after₂.get (.temporary n₁ : Name .index) = r.toUInt64 := by
      rw [hKeep _ (by change n₁ < n₁ + 1; omega)]; exact hCounter'
    have hIndexA : after₂.get .index = thread p.lanes b ℓ := by
      rw [hKeep (Name.index) trivial]; exact hIndex'
    -- The step, from the program's.
    let rd := reader read p.inputs p.shared (apply shared ((List.range p.lanes).map (W r)).flatten)
    have hScope₂ : ∀ {t : Ty}
        (v : Var (Kernel.Thread.tuple .scalar p.state ++ [.index, .index]) t),
        after₂.get ((Kernel.CUDA.Thread.pushNames p.state state (stageNames (.temporary n₁))).get v)
            =
          (Env.slots p.state (S r ℓ) env).get v := fun v =>
      Kernel.CUDA.Thread.pushNames_scope state (stageNames (.temporary n₁)) (S r ℓ) env
        after₂ hStateA (fun v => by
          cases v with
          | zero => exact hCounterA
          | succ v => cases v with | zero => exact hIndexA | succ v => nomatch v) v
    have hs := hStepEval rd after₂ _ hScope₂
    rw [hS r hr shared ℓ hℓ] at hs
    obtain ⟨after₃, hEval₃, hNext₃⟩ := exists_eq_ok_of_map _ _ _ hs
    have hFrame₃ := Statement.eval_frame arithmetic rd sc n₃ hStepBounds.2.2 after₂ after₃ hEval₃
    obtain ⟨hC₁, hC₂, hC₃⟩ := hcopies after₃
    refine ⟨after₂, after₃, ?_, hWrites₂, ?_, ⟨?_, fun i => ?_⟩, ?_⟩
    · show ExceptT.run (ExceptT.mk (Loads.direct.observe _)) = _
      rw [hStageRun, Loads.observe_ok]; rfl
    · show ExceptT.run (ExceptT.mk (Loads.direct.observe _)) = _
      rw [hEval₃, Loads.observe_ok]; rfl
    · rw [hC₃, hFrame₃ _ Name.index trivial]; exact hIndexA
    · rw [hC₁ i]; exact congrFun hNext₃ i
    · rw [hC₂, hFrame₃ _ _ (by change n₁ < n₃; omega)]; exact hCounterA
  -- A round of all p.lanes.
  let copies := List.ofFn fun i => (state i, next i)
  let round := textRound p.shared (.temporary n₁) (Loads.direct.run
    ((Statement.seq bc wc).eval arithmetic read)) writes (fun shared => Loads.direct.run
      (sc.eval arithmetic (reader read p.inputs p.shared shared))) copies
  have hRoundAll : ∀ r < p.rounds, ∀ Lr : Nat → Locals α,
      (∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S r ℓ) (Lr ℓ)) →
      ∀ shared : Shared α,
      ∃ C : Nat → Locals α, (round r.toUInt64 (shared, (List.range p.lanes).map Lr)).run =
          some (.ok (apply shared ((List.range p.lanes).map (W r)).flatten,
            (List.range p.lanes).map C)) ∧
        ∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S (r + 1) ℓ) (C ℓ) ∧
          (C ℓ).get (.temporary n₁ : Name .index) = r.toUInt64 := by
    intro r hr Lr hLr shared
    have hlane : ∀ ℓ, ∃ A B : Locals α, ℓ < p.lanes →
        (Loads.direct.run ((Statement.seq bc wc).eval arithmetic read)
          ((Lr ℓ).set (.temporary n₁ : Name .index) r.toUInt64)).run = some (.ok A) ∧
        writesOf writes A = W r ℓ ∧
        (Loads.direct.run (sc.eval arithmetic (reader read p.inputs p.shared
          (apply shared ((List.range p.lanes).map (W r)).flatten))) A).run = some (.ok B) ∧
        LaneInvariant state (thread p.lanes b ℓ) (S (r + 1) ℓ) (Statement.assignAll B
          (Statement.copying copies)) ∧
        (Statement.assignAll B (Statement.copying copies)).get
          (.temporary n₁ : Name .index) = r.toUInt64 := by
      intro ℓ
      by_cases hℓ : ℓ < p.lanes
      · obtain ⟨A, B, h⟩ := hRoundLane r hr ℓ hℓ (Lr ℓ) (hLr ℓ hℓ) shared
        exact ⟨A, B, fun _ => h⟩
      · exact ⟨Lr ℓ, Lr ℓ, fun h => absurd h hℓ⟩
    choose A B hAB using hlane
    refine ⟨fun ℓ => Statement.assignAll (B ℓ) (Statement.copying copies),
      ?_, fun ℓ hℓ => ⟨(hAB ℓ hℓ).2.2.2.1, (hAB ℓ hℓ).2.2.2.2⟩⟩
    have hstaged := mapM_map_run_ok Lr (fun L => Loads.direct.run
      ((Statement.seq bc wc).eval arithmetic read) (L.set (.temporary n₁ : Name .index)
        r.toUInt64)) A (List.range p.lanes) fun ℓ hℓ => (hAB ℓ (List.mem_range.mp hℓ)).1
    have hws : (((List.range p.lanes).map A).map (writesOf writes)).flatten =
        ((List.range p.lanes).map (W r)).flatten := by
      rw [List.map_map]
      congr 1
      exact List.map_congr_left fun ℓ hℓ => (hAB ℓ (List.mem_range.mp hℓ)).2.1
    have hnext := mapM_map_run_ok A (Loads.direct.run (sc.eval arithmetic (reader read p.inputs
      p.shared (apply shared ((List.range p.lanes).map (W r)).flatten)))) B (List.range p.lanes)
      fun ℓ hℓ => (hAB ℓ (List.mem_range.mp hℓ)).2.2.1
    show (do
      let staged ← ((List.range p.lanes).map Lr).mapM fun L =>
        Loads.direct.run ((Statement.seq bc wc).eval arithmetic read)
          (L.set (.temporary n₁ : Name .index) r.toUInt64)
      let ws := (staged.map (writesOf writes)).flatten
      if DisjointWrites p.shared ws then
        let shared' := apply shared ws
        let next' ← staged.mapM (fun L => Loads.direct.run
          (sc.eval arithmetic (reader read p.inputs p.shared shared')) L)
        pure (shared', next'.map fun L =>
          Statement.assignAll L (Statement.copying copies))
      else undefined : ExceptT Error Option _).run = _
    rw [ExceptT.run_bind, hstaged]
    show (if DisjointWrites p.shared
        (((List.range p.lanes).map A).map (writesOf writes)).flatten then _
      else undefined : ExceptT Error Option _).run = _
    rw [hws, ite_eq_left (hd r hr), ExceptT.run_bind, hnext]
    show some (Except.ok (_, ((List.range p.lanes).map B).map _)) = _
    rw [List.map_map]
    rfl
  -- The rounds' loop.
  have hToUInt : ∀ r, r ≤ p.rounds → r.toUInt64.toNat = r := fun r hr =>
    Nat.toNat_toUInt64_of_lt (by omega)
  have hLoop : ∀ j r, r + j = p.rounds → ∀ (Lr : Nat → Locals α) (shared : Shared α),
      (∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S r ℓ) (Lr ℓ)) →
      ∀ res, Rounds.Denotes round (.temporary n₁) p.rounds.toUInt64 r.toUInt64
        (shared, (List.range p.lanes).map Lr) res →
      ∃ (shared' : Shared α) (LR : Nat → Locals α),
        res = some (.ok (shared', (List.range p.lanes).map LR)) ∧
        ∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S p.rounds ℓ) (LR ℓ) := by
    intro j
    induction j with
    | zero =>
      intro r hr Lr shared hLr res hres
      rw [Nat.add_zero] at hr
      subst hr
      cases hres with
      | halt _ => exact ⟨shared, Lr, rfl, hLr⟩
      | undefined h _ => exact absurd h (Nat.lt_irrefl _ |> fun h' => by
          rw [UInt64.lt_iff_toNat_lt]; omega)
      | error h _ => exact absurd h (by rw [UInt64.lt_iff_toNat_lt]; omega)
      | split h _ _ => exact absurd h (by rw [UInt64.lt_iff_toNat_lt]; omega)
      | step h _ _ _ => exact absurd h (by rw [UInt64.lt_iff_toNat_lt]; omega)
    | succ j ih =>
      intro r hr Lr shared hLr res hres
      have hr' : r < p.rounds := by omega
      obtain ⟨C, hC, hCs⟩ := hRoundAll r hr' Lr hLr shared
      have hlt : r.toUInt64 < p.rounds.toUInt64 := by
        rw [UInt64.lt_iff_toNat_lt, hToUInt r (by omega), hToUInt _ (Nat.le_refl _)]; exact hr'
      cases hres with
      | halt h => exact absurd hlt h
      | undefined _ h => rw [hC] at h; cases h
      | error _ h => rw [hC] at h; cases h
      | split _ h hsplit =>
        rw [hC] at h
        injection h with h
        injection h with h
        subst h
        obtain ⟨L, hL, L', hL', hne⟩ := hsplit
        obtain ⟨ℓ, hℓ, rfl⟩ := List.mem_map.mp hL
        obtain ⟨ℓ', hℓ', rfl⟩ := List.mem_map.mp hL'
        exact absurd ((hCs ℓ (List.mem_range.mp hℓ)).2.trans
          (hCs ℓ' (List.mem_range.mp hℓ')).2.symm) hne
      | step _ h hsame hnext =>
        rename_i c after result
        rw [hC] at h
        injection h with h
        injection h with h
        subst h
        have hc : c = r.toUInt64 := by
          rw [← hsame (C 0) (List.mem_map.mpr ⟨0, List.mem_range.mpr hl0, rfl⟩)]
          exact (hCs 0 hl0).2
        subst hc
        have hsucc : r.toUInt64 + 1 = (r + 1).toUInt64 := by
          simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_one]
        rw [hsucc] at hnext
        exact ih (r + 1) (by omega) C _ (fun ℓ hℓ => (hCs ℓ hℓ).1) _ hnext
  -- The rounds from `r` on have an outcome.
  have hLoopEx : ∀ j r, r + j = p.rounds → ∀ (Lr : Nat → Locals α) (shared : Shared α),
      (∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S r ℓ) (Lr ℓ)) →
      ∃ (shared' : Shared α) (LR : Nat → Locals α),
        Rounds.Denotes round (.temporary n₁) p.rounds.toUInt64 r.toUInt64
          (shared, (List.range p.lanes).map Lr)
          (some (.ok (shared', (List.range p.lanes).map LR))) ∧
        ∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S p.rounds ℓ) (LR ℓ) := by
    intro j
    induction j with
    | zero =>
      intro r hr Lr shared hLr
      rw [Nat.add_zero] at hr
      subst hr
      exact ⟨shared, Lr, .halt fun h => Nat.lt_irrefl _ (UInt64.lt_iff_toNat_lt.mp h), hLr⟩
    | succ j ih =>
      intro r hr Lr shared hLr
      have hr' : r < p.rounds := by omega
      obtain ⟨C, hC, hCs⟩ := hRoundAll r hr' Lr hLr shared
      have hlt : r.toUInt64 < p.rounds.toUInt64 := by
        rw [UInt64.lt_iff_toNat_lt, hToUInt r (by omega), hToUInt _ (Nat.le_refl _)]; exact hr'
      obtain ⟨shared', LR, hDer, hLR⟩ := ih (r + 1) (by omega) C _ (fun ℓ hℓ => (hCs ℓ hℓ).1)
      have hsucc : r.toUInt64 + 1 = (r + 1).toUInt64 := by
        simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_one]
      rw [← hsucc] at hDer
      refine ⟨shared', LR, Rounds.Denotes.step (c := r.toUInt64) hlt hC (fun L hL => ?_) hDer,
        hLR⟩
      obtain ⟨ℓ, hℓ, rfl⟩ := List.mem_map.mp hL
      exact (hCs ℓ (List.mem_range.mp hℓ)).2
  -- The initial statements of all p.lanes, the rounds, and the stores.
  have hInitAll : ((List.range p.lanes.toUInt32.toNat).mapM fun ℓ =>
      Loads.direct.run (ic.eval arithmetic read) ((locals ℓ).set .index
        (b.toUInt32.toUInt64 * p.lanes.toUInt32.toUInt64 + ℓ.toUInt64))).run =
      some (.ok ((List.range p.lanes).map L₀)) := by
    rw [hsize]
    have h := mapM_map_run_ok id (fun ℓ => Loads.direct.run (ic.eval arithmetic read)
      ((locals ℓ).set .index (b.toUInt32.toUInt64 * p.lanes.toUInt32.toUInt64 + ℓ.toUInt64))) L₀
      (List.range p.lanes) fun ℓ hℓ => by rw [hindex]; exact (hL₀ ℓ (List.mem_range.mp hℓ)).1
    rwa [List.map_id] at h
  -- The stores after the rounds.
  have hFinish : ∀ (shR : Shared α) (LR : Nat → Locals α),
      (∀ ℓ < p.lanes, LaneInvariant state (thread p.lanes b ℓ) (S p.rounds ℓ) (LR ℓ)) →
      (do
        let _ ← (List.range p.lanes.toUInt32.toNat).mapM fun ℓ =>
          Loads.direct.run (ic.eval arithmetic read) ((locals ℓ).set .index
            (b.toUInt32.toUInt64 * p.lanes.toUInt32.toUInt64 + ℓ.toUInt64))
        let final ← ExceptT.mk (some (.ok (shR, (List.range p.lanes).map LR)))
        let stored ← final.2.mapM (Loads.direct.run (oc.eval arithmetic read))
        pure (stored.flatMap (Kernel.CUDA.Thread.storesOf slots)) : ExceptT Error Option _).run =
        some (.ok ((List.range p.lanes).map out).flatten) := by
    intro shR LR hLR
    have hStoreLane : ∀ ℓ, ∃ D : Locals α, ℓ < p.lanes →
        (Loads.direct.run (oc.eval arithmetic read) (LR ℓ)).run = some (.ok D) ∧
          Kernel.CUDA.Thread.storesOf slots D = out ℓ := by
      intro ℓ
      by_cases hℓ : ℓ < p.lanes
      · obtain ⟨hi, hs⟩ := hLR ℓ hℓ
        have h := hStoresEval (thread p.lanes b ℓ) (LR ℓ) hi
        have hst := hstores ℓ hℓ
        unfold Kernel.Block.Program.stores at hst
        cases hX : Kernel.Thread.evalMasked arithmetic read (Env.output (thread p.lanes b ℓ)) p.mask
            p.address (List.finRange p.slots) with
        | error e => simp [hX, bind, Except.bind] at hst
        | ok xs =>
        simp only [hX, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hst
        rw [hX] at h
        obtain ⟨D, hD, hxs⟩ := exists_eq_ok_of_map _ _ _ h
        have hFrameD := Statement.eval_frame arithmetic read oc n₄ hStoresBounds.2 (LR ℓ) D hD
        refine ⟨D, fun _ => ⟨?_, ?_⟩⟩
        · show ExceptT.run (ExceptT.mk (Loads.direct.observe _)) = _
          rw [hD, Loads.observe_ok]; rfl
        · rw [hslots, Kernel.CUDA.Thread.storesOf_map
            (value := fun σ => state (p.stateOf σ)), hxs, ← hst]
          congr 1
          funext a σ
          rw [hFrameD _ _ (by rw [hk (p.stateOf σ)]; change k + (p.stateOf σ).val < n₄; omega), hs]
      · exact ⟨LR ℓ, fun h => absurd h hℓ⟩
    choose D hD using hStoreLane
    have hStoresAll := mapM_map_run_ok LR (Loads.direct.run (oc.eval arithmetic read)) D
      (List.range p.lanes) fun ℓ hℓ => (hD ℓ (List.mem_range.mp hℓ)).1
    rw [ExceptT.run_bind, hInitAll]
    simp only [ExceptT.run_bind, ExceptT.run_mk, Option.bind_eq_bind, Option.bind_some]
    rw [hStoresAll]
    show some (Except.ok (List.flatMap (Kernel.CUDA.Thread.storesOf slots)
      (List.map D (List.range p.lanes)))) = _
    rw [List.flatMap_def, List.map_map]
    congr 3
    exact List.map_congr_left fun ℓ hℓ => (hD ℓ (List.mem_range.mp hℓ)).2
  constructor
  · intro hRun
    cases hRun with
    | idle h => exact absurd (h 0 (by rw [hsize]; exact hl0)) (by
        rw [hindex]; exact UInt64.not_le.mpr (hlanes 0 hl0))
    | refused h => exact absurd ⟨hguard.1, hsame, hguard.2⟩ h
    | ragged _ h =>
        obtain ⟨ℓ, hℓ, h⟩ := h
        rw [hsize] at hℓ
        exact absurd h (by rw [hindex]; exact UInt64.not_le.mpr (hlanes ℓ hℓ))
    | full _ _ hRounds =>
        obtain ⟨shR, LR, hres, hLR⟩ := hLoop p.rounds 0 (Nat.zero_add _) L₀ junk
          (fun ℓ hℓ => (hL₀ ℓ hℓ).2) _ (hRounds _ hInitAll)
        subst hres
        exact hFinish shR LR hLR
  · rintro rfl
    obtain ⟨shR, LR, hDer, hLR⟩ := hLoopEx p.rounds 0 (Nat.zero_add _) L₀ junk
      (fun ℓ hℓ => (hL₀ ℓ hℓ).2)
    rw [← hFinish shR LR hLR]
    exact Run.full ⟨hguard.1, hsame, hguard.2⟩
      (fun ℓ hℓ => by rw [hindex]; exact hlanes ℓ (by rwa [hsize] at hℓ))
      (fun states hstates => by
        rw [hInitAll] at hstates
        cases hstates
        exact hDer)

end Eval

end TorchLean.Kernel.CUDA.Block
