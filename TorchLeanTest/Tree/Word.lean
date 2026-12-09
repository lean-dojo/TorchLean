/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLeanTest.Tree.Unfold

/-!
# Scalars stored as bit patterns

The checks store binary64 and binary32 values as `Raw Float` and `Raw Float32`, which keep every
bit of a value, NaN payloads included, and compare scalars by their full bit pattern. The inputs
are the special values of each format and 1000 pseudorandom bit patterns. The balanced trees of
ranges of these inputs, built by `Unfold.build` and by `Unfold.buildDevice`, must hold every input
bit for bit.
-/

@[expose] public section

namespace TorchLeanTest.Tree.Word
open TorchLean

open Kernel TorchLeanExamples.Tree.Folds TorchLeanExamples.Tree.Types TorchLeanExamples.Tree.Unfolds
    Arena Fold Hylo Unfold
open TorchLean.Random (splitmix64)
open TorchLeanTest.Harness (expect)

variable {α : Type}

/-- Whether two results are the same failure or scalars with the same bit pattern. -/
def sameBits [Numeric.Word α] : Except Error α → Except Error α → Bool
  | .ok x, .ok y => bits x == bits y
  | .error e, .error e' => e == e'
  | _, _ => false

/-- The input bit patterns in a format with `e` exponent and `f` fraction bits: its special values
and 1000 pseudorandom patterns. -/
def words (e f : Nat) : List Nat :=
  specials e f ++ (List.range 1000).map fun k => (splitmix64 k.toUInt64).toNat % 2 ^ (1 + e + f)

/-- Checks the balanced trees of ranges of an input made of `words`: the arena of `Unfold.build`
holds the trees of the input values bit for bit, and with `device` so does the arena of
`Unfold.buildDevice`. -/
@[noinline, nospecialize] def checkUnfoldWords [Scalar α] [Inhabited α] (device : Bool)
    (label : String) : IO Unit := do
  let (e, f) := fieldWidths (Scalar.precision α)
  let xs : Array α := ((words e f).map Numeric.Word.ofNatBits).toArray
  let n := xs.size
  let ranges : Array (Nat × Nat) := #[(0, n), (0, 13), (4, 9), (n - 1, n)]
  let r : Tree.Arena.Level α :=
    roots ranges.size #[ranges.map (·.1.toUInt64), ranges.map (·.2.toUInt64)] #[]
  let trees := ranges.toList.map fun (lo, hi) => balanced ((xs.toList.drop lo).take (hi - lo))
  let expected : Tree.Arena α :=
    Tree.Arena.ofValues (σ := BTree.sig) (T := fun _ => BTree α) (trees.map (⟨0, ·⟩))
  let some a := ofRangeUnfold.build (Reader.ofArrays #[xs]) (2 ^ 20) r
    | throw <| IO.userError s!"{label}: the build failed"
  expect s!"{label}: the built arena is not the arena of the input words"
    (sameLevels a.levels.toList expected.levels.toList (eq := fun x y => bits x == bits y))
  if device then
    let some d ← ofRangeUnfold.buildDevice (2 ^ 20) r #[xs]
      | throw <| IO.userError s!"{label}: the device build failed"
    expect s!"{label}: the device arena is not the host build"
      (sameLevels (← d.download).levels.toList a.levels.toList (eq := fun x y => bits x == bits y))

/-- The device checks: unfolds preserve the input bit patterns. -/
def runCUDA : IO Unit := do
  checkUnfoldWords (α := Raw Float) true "binary64 words"
  checkUnfoldWords (α := Raw Float32) true "binary32 words"
  IO.println "  tree words: device unfolds of binary64 and binary32 encodings match the host \
    bit for bit, NaN payloads included"

end TorchLeanTest.Tree.Word
