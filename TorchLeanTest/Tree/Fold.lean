/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.CUDA.Tree.Run
public import TorchLeanExamples.Tree.Folds
public import TorchLeanTest.Tree.Arena
import all TorchLean.CUDA.Tree.Run

/-!
# Folds over tree arenas on the device

The checks run the folds of `TorchLeanExamples.Tree.Folds` over binary trees, rose trees and
arithmetic terms on the device, one row kernel per level, in binary64, binary32, binary16 and
configured 12-bit, 17-bit, 65-bit and 256-bit formats, and compare each result with the host
schedule and with the reference function bit for bit. Lean's `Float` and `Float32` hold
a single NaN, so for them any two NaNs are the same result. Most scalars have exponents near zero,
so that most sums and products stay finite, and spines of special values bring in zeros,
subnormals, infinities and NaNs.

`Step.runDevice` must finish on the device with the results of the host schedule, or give up when
a read fails on the host, and `Fold.run` must give the host results in both cases, failures
included: a missing weight, an empty weight array, a variable past the end of its environment or
at `2 ^ 64 - 1`, child rows past the next level or at `2 ^ 63` and `2 ^ 64 - 1`, and rose lists
that run past the next level, start at `2 ^ 63` or `2 ^ 64 - 1` or count that many children. An
arena whose rows share a child gets the result of the tree it decodes to. A row that fails but
that no root reaches, under a level with no rows or not, does not change any root's result. With two
devices visible, a fold started with the other device selected runs on the arena's device. The
private native fold, reached through `import all`, rejects input blocks that are not one per input
of the kernel or that end in a partial word.
-/
@[expose] public section

namespace TorchLeanTest.Tree.Fold
open TorchLean

open Kernel TorchLeanExamples.Tree.Folds TorchLeanExamples.Tree.Types Arena
open TorchLean.Random (splitmix64)
open TorchLeanTest.Harness (expect refuses)

variable {α : Type}

/-- Whether a scalar is a NaN, read from its encoding. -/
def isNaN [Scalar α] (x : α) : Bool :=
  let (e, f) := fieldWidths (Scalar.precision α)
  bits x / 2 ^ f % 2 ^ e == 2 ^ e - 1 && bits x % 2 ^ f != 0

/-- Whether two results are the same failure or scalars with the same encoding. Two NaNs of a
native format are the same, since Lean's `Float` and `Float32` hold one NaN, so a NaN result in a
native format pins less than its encoding would. The configured formats compare every bit. -/
def same [Scalar α] : Except Error α → Except Error α → Bool
  | .ok x, .ok y =>
    bits x == bits y || (Scalar.precision α matches .native _) && isNaN x && isNaN y
  | .error e, .error e' => e == e'
  | _, _ => false

/-- Whether two arrays of results have the same size and, entry by entry, the same results. -/
def isSameResultArray [Scalar α] (xs ys : Array (Except Error α)) : Bool :=
  xs.size == ys.size && (xs.zip ys).all fun (x, y) => same x y

/-- A scalar with the sign and fraction of `scalarOf w` and a pseudorandom exponent from `-4` to
`3`. -/
def moderate [Scalar α] (w : UInt64) : α :=
  let (e, f) := fieldWidths (Scalar.precision α)
  let x := bits (scalarOf w : α)
  let exponent := 2 ^ (e - 1) - 5 + (splitmix64 w).toNat % 8
  Numeric.Word.ofNatBits (x / 2 ^ (e + f) % 2 * 2 ^ (e + f) + exponent * 2 ^ f + x % 2 ^ f)

/-- The special encodings of the format of `α` as scalars. -/
def specialScalars [Scalar α] : List α :=
  let (e, f) := fieldWidths (Scalar.precision α)
  (specials e f).map Numeric.Word.ofNatBits

/-- The reader that fails on every read. -/
def failing : Reader α := fun op _ => .error (.missingInput op)

/-- The binary trees of the checks: a leaf, a perfect tree, a deep caterpillar, a pseudorandom
tree and a spine of special encodings. -/
def btrees [Scalar α] : List (String × BTree α) :=
  [("leaf", .leaf), ("perfect 12", .perfect (moderate 7) 12),
    ("caterpillar 2000", .caterpillar (moderate 9) 2000),
    ("random 20000", .random moderate 20000 1), ("specials", spine specialScalars)]

/-- The rose trees of the checks: a single node, a pseudorandom tree, a node with 300 children
and a node whose children hold the special encodings. -/
def roses [Scalar α] : List (String × Rose α) :=
  [("single", .node (moderate 1) []), ("random 20000", .random moderate 20000 2),
    ("wide", .node (moderate 2) ((List.range 300).map fun i => .node (moderate i.toUInt64) [])),
    ("specials", .node (moderate 3) (specialScalars.map (.node · [])))]

/-- The terms of the checks over an environment of 64 variables: a literal, a variable,
pseudorandom terms, a chain of 2000 sums of variables, sums and products of the special encodings,
and sums of negations of them. -/
def terms [Scalar α] : List (String × Term α) :=
  [("literal", .lit (moderate 4)), ("variable", .var 63),
    ("random 3000", .random moderate 64 3000 3), ("random 30000", .random moderate 64 30000 4),
    ("chain 2000", (List.range 2000).foldl (fun t i => .add t (.var (i % 64).toUInt64)) (.var 0)),
    ("special sums", specialScalars.foldl (fun t x => .add t (.lit x)) (.lit (moderate 5))),
    ("special products", specialScalars.foldl (fun t x => .mul (.lit x) t) (.var 1)),
    ("special negations", specialScalars.foldl (fun t x => .add (.neg t) (.neg (.lit x))) (.var 2))]

/-- The environment of the terms: 64 scalars. -/
def environment [Scalar α] : Array α := (Array.range 64).map fun i => moderate (i + 1000).toUInt64

/-- The arena of a term. -/
def arenaT [Inhabited α] (t : Term α) : Tree.Arena α :=
  Tree.Arena.encode (σ := Term.sig) (T := fun _ => Term α) (s := 0) t

/-- The arena of a batch of terms, one per row of level zero. -/
def batchT [Inhabited α] (ts : List (Term α)) : Tree.Arena α :=
  Tree.Arena.ofValues (σ := Term.sig) (T := fun _ => Term α) (ts.map (⟨0, ·⟩))

/-- Checks a fold of an arena on the device against the host. The host schedule must succeed
when `succeeds` holds and fail otherwise, `Step.runDevice` must give its results or give up with
it, and `Fold.run` must give the results of `Step.results`, which must be `expected` if given. -/
@[noinline, nospecialize] def checkRun {σ : Tree.Sig} {T : Fin σ.sorts → Type} [σ.Inductive α T]
    [Scalar α] [Inhabited α] (label : String) (F : Tree.Fold σ α T) (a : Tree.Arena α)
    (inputs : Array (Array α))
    (succeeds : Bool) (expected : Option (Array (Except Error α)) := none)
    (native : F.arithmetic = Scalar.arithmetic := by rfl) : IO Unit := do
  let read := Reader.ofArrays inputs
  let host := F.schedule read a.levels.toList
  expect s!"{label}: the host schedule {if succeeds then "fails" else "succeeds"}"
    (host.isSome == succeeds)
  let d ← Tree.Arena.upload σ a
  let device ← F.runDevice d inputs native
  expect s!"{label}: the device {if succeeds then "gave up" else "finished"}"
    (device.isSome == succeeds)
  if let (some vs, some ws) := (device, host) then
    expect s!"{label}: the device results differ from the host schedule"
      (isSameResultArray (vs.map .ok) (ws.map .ok))
  expect s!"{label}: the results of run differ from the host results"
    (isSameResultArray (← F.run d inputs native) (F.results read a 0))
  if let some rs := expected then
    expect s!"{label}: the results differ from the reference"
        (isSameResultArray (F.results read a 0) rs)

/-- The device checks for scalars of one type, each against the reference function: the binary
tree folds with and without a weight, batches, the rose tree sum, and terms over the environment
and past its end. -/
@[noinline, nospecialize] def checkDeviceFolds [Scalar α] [Inhabited α] (label : String) :
    IO Unit := do
  let zero : α := Numeric.Word.ofNatBits 0
  let A : Arithmetic α := Scalar.arithmetic
  let w : α := moderate 3
  for (name, t) in btrees (α := α) do
    let a := arenaOfBTree t
    checkRun s!"{label} {name} sum" (BTree.sumFold zero) a #[] true
      (some #[.ok (BTree.sum A zero t)])
    checkRun s!"{label} {name} weighted sum" (BTree.weightedSumFold zero) a #[#[w]] true
      (some #[BTree.weightedSum A zero (Reader.ofArrays #[#[w]]) t])
    checkRun s!"{label} {name} weighted sum without a weight" (BTree.weightedSumFold zero) a #[]
      (t matches .leaf) (some #[BTree.weightedSum A zero (Reader.ofArrays #[]) t])
  let ts : List (BTree α) := [.leaf, .perfect (moderate 5) 4, .random moderate 300 23]
  checkRun s!"{label} batch" (BTree.sumFold zero) (batchB ts) #[] true
    (some (ts.toArray.map (.ok <| BTree.sum A zero ·)))
  checkRun s!"{label} empty batch" (BTree.sumFold zero) (batchB ([] : List (BTree α))) #[] true
    (some #[])
  for (name, t) in roses (α := α) do
    checkRun s!"{label} rose {name}" Rose.sumFold (arenaR t) #[] true
      (some #[.ok (Rose.sum A t)])
  let env := #[environment (α := α)]
  for (name, t) in terms (α := α) do
    checkRun s!"{label} term {name}" Term.evalFold (arenaT t) env true
      (some #[Term.eval A (Reader.ofArrays env) t])
  let past : List (Term α) := [.random moderate 64 300 6, .random moderate 100 3000 5]
  checkRun s!"{label} terms past the environment" Term.evalFold (batchT past) env false
    (some (past.toArray.map (Term.eval A (Reader.ofArrays env))))
  let bare : List (Term α) := [.lit (moderate 6), .add (.var 0) (.lit (moderate 7))]
  checkRun s!"{label} terms without an environment" (Term.evalFold (α := α)) (batchT bare) #[]
    false (some (bare.toArray.map (Term.eval A (Reader.ofArrays #[]))))

/-- With two devices visible, checks that a fold over an arena on the device that is not selected
runs on the arena's device and gives the host's result, and that the arena downloads. -/
def checkDevices : IO Unit := do
  if (← LibTorch.deviceCount) < 2 then
    IO.println "  tree folds: one device visible, the fold on another device is not checked"
    return
  let first ← LibTorch.currentDevice
  let tree := BTree.perfect (1.5 : Float) 6
  let a := arenaOfBTree tree
  let d ← Tree.Arena.upload BTree.sig a
  let other ← LibTorch.withDevice (if first == 0 then 1 else 0) do
    (BTree.sumFold (0.0 : Float)).runDevice d #[]
  let here ← (BTree.sumFold (0.0 : Float)).runDevice d #[]
  expect "a fold run from another device than the arena's differs" (other.isSome && other == here)
  expect "another device: the arena does not download" (decodeB (← d.download) == decodeB a)
  IO.println "  tree folds: a fold selected from another device runs on the arena's device"

/-- Checks that the native fold of the weighted sum, whose kernel reads one input, rejects no
block, two blocks and a block of three bytes, and folds with one block of a weight. -/
@[no_expose] def checkNativeInputs : IO Unit := do
  let p := Scalar.precision Float
  let F := BTree.weightedSumFold (0.0 : Float)
  let source ← IO.ofExcept F.source
  let d ← Tree.Arena.upload BTree.sig (arenaOfBTree (BTree.perfect (1.5 : Float) 2))
  let fold (blocks : Array ByteArray) :=
    Tree.Arena.Handle.fold d.handle p.tag p.descriptor 8 d.indexSlots.toUInt64
      d.scalarSlots.toUInt64 source 1 blocks
  let weight := bytesLE 8 #[(2.0 : Float).toBits.toNat]
  refuses "native fold without the input block" "not one per input of the kernel" (fold #[])
  refuses "native fold with an extra input block" "not one per input of the kernel"
    (fold #[weight, weight])
  refuses "native fold with a partial word" "partial word" (fold #[⟨#[0, 0, 0]⟩])
  let some bytes ← fold #[weight]
    | throw <| IO.userError "native fold with one input block: a read failed"
  expect "native fold with one input block: not the fold of the arrays"
    (some (Bytes.wordFromLE bytes 0 8) == ((← F.runDevice d #[#[2.0]]).bind (·[0]?)).map
      (·.toBits.toNat))

/-- The device checks: an arena with a child row past the next level and one whose rows share a
child fold as on the host, a failing row that no root reaches and a level without rows leave the
root its result, the folds run in seven formats, a fold started with another device selected runs
on the arena's device, and the native fold rejects input blocks that are not one per input of its
kernel. -/
def runCUDA : IO Unit := do
  checkNativeInputs
  let leaves := level #[0, 0] #[#[0, 0], #[0, 0]] #[#[0, 0]]
  checkRun "child past the next level" (BTree.sumFold (0.0 : Float))
    ⟨#[level #[1] #[#[0], #[2]] #[#[1.5]], leaves]⟩ #[] false
  checkRun "shared child" (BTree.sumFold (0.0 : Float))
    ⟨#[level #[1] #[#[0], #[0]] #[#[1.5]], level #[1] #[#[0], #[1]] #[#[2.5]], leaves]⟩ #[] true
    (some #[.ok 6.5])
  -- Term rows: a literal root, a level without rows, and a variable that no root reaches.
  let root := level #[0] #[#[0], #[0]] #[#[7.0]]
  let lost := level #[1] #[#[0], #[0]] #[#[0.0]]
  let empty := level #[] #[#[], #[]] #[#[]]
  checkRun "unreachable failing row" Term.evalFold ⟨#[root, lost]⟩ #[] false
    (some #[.ok 7.0])
  checkRun "failing row under an empty level" Term.evalFold ⟨#[root, empty, lost]⟩ #[] false
    (some #[.ok 7.0])
  checkRun "empty level" Term.evalFold ⟨#[root, empty, root]⟩ #[] true
    (some #[.ok 7.0])
  checkRun "child at 2 ^ 64 - 1" (BTree.sumFold (0.0 : Float))
    ⟨#[level #[1] #[#[0], #[0xFFFFFFFFFFFFFFFF]] #[#[1.5]], leaves]⟩ #[] false
    (some #[.error (.bounds 0 0xFFFFFFFFFFFFFFFF 2)])
  checkRun "child at 2 ^ 63" (BTree.sumFold (0.0 : Float))
    ⟨#[level #[1] #[#[0x8000000000000000], #[0]] #[#[1.5]], leaves]⟩ #[] false
    (some #[.error (.bounds 0 0x8000000000000000 2)])
  -- Rose rows: a list from row `first` of `count` children over three leaves.
  let roseLeaves := level #[0, 0, 0] #[#[0, 0, 0], #[0, 0, 0]] #[#[10.0, 20.0, 30.0]]
  let lists : List (String × UInt64 × UInt64 × Except Error Float) := [
    ("to the end", 1, 2, .ok 51.0), ("one past the end", 1, 3, .error (.bounds 0 3 3)),
    ("from 2 ^ 64 - 1", 0xFFFFFFFFFFFFFFFF, 2, .error (.bounds 0 0xFFFFFFFFFFFFFFFF 3)),
    ("from 2 ^ 63", 0x8000000000000000, 1, .error (.bounds 0 0x8000000000000000 3)),
    ("of 2 ^ 64 - 1 children", 1, 0xFFFFFFFFFFFFFFFF, .error (.bounds 0 3 3)),
    ("of 2 ^ 63 children", 0, 0x8000000000000000, .error (.bounds 0 3 3))]
  for (name, first, count, result) in lists do
    checkRun s!"rose list {name}" Rose.sumFold
      ⟨#[level #[0] #[#[first], #[count]] #[#[1.0]], roseLeaves]⟩ #[] (result matches .ok _)
      (some #[result])
  let huge : Term Float := .add (.var 0xFFFFFFFFFFFFFFFF) (.lit 1.0)
  checkRun "variable 2 ^ 64 - 1" Term.evalFold (arenaT huge) #[environment] false
    (some #[.error (.bounds 0 0xFFFFFFFFFFFFFFFF 64)])
  checkRun "empty weight array" (BTree.weightedSumFold (0.0 : Float))
      (arenaOfBTree (.perfect 1.5 3))
    #[#[]] false (some #[.error (.bounds 0 0 0)])
  checkRun "empty weight array, unread" (BTree.weightedSumFold (0.0 : Float))
      (arenaOfBTree .leaf) #[#[]]
    true (some #[.ok 0.0])
  checkDevices
  checkDeviceFolds (α := Float) "binary64"
  checkDeviceFolds (α := Float32) "binary32"
  checkDeviceFolds (α := FloatLib.Floats.ExecFloat.Binary 5 10) "binary16"
  checkDeviceFolds (α := FloatLib.Floats.ExecFloat.Binary 5 6) "12-bit"
  checkDeviceFolds (α := FloatLib.Floats.ExecFloat.Binary 5 11) "17-bit"
  checkDeviceFolds (α := FloatLib.Floats.ExecFloat.Binary 11 53) "65-bit"
  checkDeviceFolds (α := FloatLib.Floats.ExecFloat.Binary 15 240) "256-bit"
  IO.println "  tree folds: device folds match the host schedule, failures through the host"

end TorchLeanTest.Tree.Fold
