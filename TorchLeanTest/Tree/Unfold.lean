/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLeanExamples.Tree.Unfolds
public import TorchLeanTest.Tree.Hylo

/-!
# Unfolds

The checks run the unfolds of `TorchLeanExamples.Tree.Unfolds` from batches of seeds and compare
every value with an independent construction by its full encoding. The balanced tree of a range
is built from the list of its entries by halving the list, and the binomial tree of order `k + 1`
by linking two binomial trees of order `k` (Vuillemin 1978): the root of one gets the other as its
first child. The input of the ranges starts with the special values of the format, so the nodes
hold zeros, subnormals, infinities and NaNs, which must be preserved bit for bit.

`Unfold.build` must give the arena of the expected values at a capacity of exactly their number of
nodes, and fail one row below it, and the values decoded from the arena and the results of
`Unfold.results` must be the expected values. A range past the end of its input, or without an
input, fails with its first missing entry, and the other ranges of its batch keep their values. An
empty batch builds an arena without levels. The sums and the weighted sums of the balanced trees and
the sums of the binomial trees, as folds over the built arena, must be those of the expected values,
and so must the weighted sums without the weight, which fail on every tree with a node.

On the device, `Unfold.buildDevice` must build the same arena as `Unfold.build` at the capacity
`min capacity Expansion.deviceCapacity`, bit for bit, or fail when the host does, and `Unfold.run`
must return the expected values, failures included. The folds run over the arena that
`Unfold.buildDevice` keeps in device memory: `Step.runDevice` must return the folds of the expected
values there, or give up when one of them fails, and `Fold.run` must return the folds of the
expected values. The checks run in binary64, binary32, binary16 and configured 12-bit, 17-bit,
65-bit and 256-bit formats, and in binary64 also for a range of `2 ^ 17` entries and a binomial tree
of order 17. Node kernels that read the input at every node, leaves included, must give up on the
last level when its last leaf reads past the end of the input and produce the host columns
otherwise; the same holds for node columns that hold only tags.
-/

@[expose] public section

namespace TorchLeanTest.Tree.Unfold
open TorchLean

open Kernel TorchLeanExamples.Tree.Folds TorchLeanExamples.Tree.Types
    TorchLeanExamples.Tree.Unfolds Arena Fold Hylo
open TorchLeanTest.Harness (expect)

variable {α : Type}

/-- The balanced binary tree of a list: its middle entry at the root, the tree of the entries
before it on the left and the tree of the entries after it on the right. -/
def balanced (xs : List α) : BTree α :=
  if h : xs.length / 2 < xs.length then
    .node (balanced (xs.take (xs.length / 2))) xs[xs.length / 2]
      (balanced (xs.drop (xs.length / 2 + 1)))
  else .leaf
termination_by xs.length
decreasing_by
  all_goals
    simp only [List.length_take, List.length_drop]
    omega

/-- The binomial tree of order `k` in arithmetic `A` with the scalar `x` at its root, by linking:
the tree of order `k + 1` is the tree of order `k` whose root gets the tree of order `k` of the
scalar `x * c` as its first child. -/
def linkedBinomial (A : Arithmetic α) (c : α) : Nat → α → Rose α
  | 0, x => .node x []
  | k + 1, x =>
    match linkedBinomial A c k x with
    | .node y cs => .node y (linkedBinomial A c k (A.binary .mul x c) :: cs)

/-- Whether two arrays of values have the same size and, entry by entry, the same failure or
values of the same sort with the same arena, the scalars by their encodings. -/
def isSameResultArray [Scalar α] [Inhabited α] {σ : Tree.Sig}
    {T : Fin σ.sorts → Type} [σ.Inductive α T]
    (xs ys : Array (Except Error (Σ i, T i))) : Bool :=
  xs.size == ys.size && (xs.zip ys).all fun
    | (.ok x, .ok y) => x.1 == y.1 &&
      sameLevels (Tree.Arena.ofValues (σ := σ) (T := T) [x]).levels.toList
        (Tree.Arena.ofValues (σ := σ) (T := T) [y]).levels.toList
    | (.error e, .error e') => e == e'
    | _ => false

/-- Checks an unfold from the seeds `roots` with the arrays `inputs` as the inputs, at the
capacity `capacity`. `Unfold.build` must succeed when `builds` holds and fail otherwise, with the
arena of `expected` when it succeeds, and the decoded values and `Unfold.results` must be
`expected`. With `device`, the build is at the capacity `min capacity Expansion.deviceCapacity`,
`Unfold.buildDevice` must give its arena bit for bit or fail with it, and `Unfold.run` must give
`expected`. -/
@[noinline, nospecialize] def checkUnfold {σ : Tree.Sig} {T : Fin σ.sorts → Type} [σ.Inductive α T]
    [Scalar α] [Inhabited α] {m s : Nat} (device : Bool) (label : String)
    (U : Tree.Unfold σ α T m s)
    (capacity : Nat) (roots : Tree.Arena.Level α) (inputs : Array (Array α)) (builds : Bool)
    (expected : Array (Except Error (Σ i, T i)))
    (native : U.arithmetic = Scalar.arithmetic := by rfl) : IO Unit := do
  let read := Reader.ofArrays inputs
  let bound := if device then min capacity Tree.Expansion.deviceCapacity else capacity
  let host := U.build read bound roots
  expect s!"{label}: the build {if builds then "failed" else "finished"}"
    (host.isSome == builds)
  if let some a := host then
    let some xs := expected.mapM Except.toOption
      | throw <| IO.userError s!"{label}: the build finished with a failing value"
    expect s!"{label}: the built arena is not the arena of the expected values"
      (sameLevels a.levels.toList
        (Tree.Arena.ofValues (σ := σ) (T := T) xs.toList).levels.toList)
    expect s!"{label}: the decoded values differ from the expected values"
      (isSameResultArray (U.decodeRoots read roots a) expected)
  expect s!"{label}: the results differ from the expected values"
    (isSameResultArray (U.results read capacity roots) expected)
  if device then
    let built ← U.buildDevice capacity roots inputs native
    expect s!"{label}: the device build {if builds then "failed" else "finished"}"
      (built.isSome == builds)
    if let (some a, some d) := (host, built) then
      expect s!"{label}: the device arena differs from the host build"
        (sameLevels a.levels.toList (← d.download).levels.toList)
    expect s!"{label}: the values of run differ from the expected values"
      (isSameResultArray (← U.run capacity roots inputs native) expected)

/-- Checks a fold over the arena of an unfold from the seeds `roots` with the arrays `inputs` as
the inputs: over the arena of `Unfold.build` the fold with the arrays `foldInputs` must give
`expected`, and with `device` so must `Fold.run` over the arena of `Unfold.buildDevice` in device
memory, and `Step.runDevice` there, which must give up exactly when a result of `expected`
fails. -/
@[noinline, nospecialize] def checkFused {σ : Tree.Sig} {T : Fin σ.sorts → Type} [σ.Inductive α T]
    [Scalar α] [Inhabited α] {m s : Nat} (device : Bool) (label : String)
    (U : Tree.Unfold σ α T m s) (F : Tree.Fold σ α T) (hs : U.arithmetic = F.arithmetic)
    (capacity : Nat) (roots : Tree.Arena.Level α)
    (inputs foldInputs : Array (Array α)) (expected : Array (Except Error α))
    (native : F.arithmetic = Scalar.arithmetic := by rfl) : IO Unit := do
  let some a := U.build (Reader.ofArrays inputs) capacity roots
    | throw <| IO.userError s!"{label}: the build failed"
  expect s!"{label}: the fold over the built arena differs from the expected results"
    (Fold.isSameResultArray (F.results (Reader.ofArrays foldInputs) a 0) expected)
  if device then
    let some d ← U.buildDevice capacity roots inputs (hs.trans native)
      | throw <| IO.userError s!"{label}: the device build failed"
    let folds := expected.all (· matches .ok _)
    let results ← F.runDevice d foldInputs native
    expect s!"{label}: the fold over the device arena {if folds then "gave up" else "finished"}"
      (results.isSome == folds)
    if let some vs := results then
      expect s!"{label}: the fold over the device arena differs from the expected results"
        (Fold.isSameResultArray (vs.map .ok) expected)
    expect s!"{label}: the results of run over the device arena differ from the expected results"
      (Fold.isSameResultArray (← F.run d foldInputs native) expected)

/-- The values of some trees, of sort `0`. -/
def values {T : Type} (ts : Array T) : Array (Except Error (Σ _ : Fin 1, T)) :=
  ts.map fun t => .ok ⟨0, t⟩

/-- The checks for scalars of one type, with `device` also on the device: balanced trees of
ranges of an input at the capacity of their nodes and one row below it, past the end of the input
and without one, binomial trees at the capacity of their nodes and one row below it, an empty
batch, and folds over the built arenas, one of them failing. -/
@[noinline, nospecialize] def checkAll [Scalar α] [Inhabited α] (device : Bool) (label : String) :
    IO Unit := do
  let A : Arithmetic α := Scalar.arithmetic
  let zero : α := Numeric.Word.ofNatBits 0
  let xs : Array α :=
    (specialScalars ++ (List.range 10000).map fun k => moderate (k + 77).toUInt64).toArray
  let n := xs.size
  let ranges : Array (Nat × Nat) :=
    #[(0, n), (0, 1), (5, 5), (9, 3), (1, n - 1), (17, 1000), (n - 1, n)]
  let rangeRoots (rs : Array (Nat × Nat)) : Tree.Arena.Level α :=
    roots rs.size #[rs.map (·.1.toUInt64), rs.map (·.2.toUInt64)] #[]
  let slice (lo hi : Nat) : BTree α := balanced ((xs.toList.drop lo).take (hi - lo))
  let trees := ranges.map fun (lo, hi) => slice lo hi
  let nodes := (ranges.map fun (lo, hi) => 2 * (hi - lo) + 1).foldl (· + ·) 0
  checkUnfold device s!"{label} balanced trees" ofRangeUnfold nodes (rangeRoots ranges) #[xs] true
    (values trees)
  checkUnfold device s!"{label} balanced trees below capacity" ofRangeUnfold (nodes - 1)
    (rangeRoots ranges) #[xs] false (values trees)
  checkUnfold device s!"{label} range past the end" ofRangeUnfold (2 ^ 20)
    (rangeRoots #[(0, 10), (n - 2, n + 3)]) #[xs] false
    #[.ok ⟨0, slice 0 10⟩, .error (.bounds 0 n.toUInt64 n)]
  checkUnfold device s!"{label} range without an input" ofRangeUnfold (2 ^ 20)
    (rangeRoots #[(4, 4), (0, 3)]) #[] false #[.ok ⟨0, .leaf⟩, .error (.bounds 0 0 0)]
  checkUnfold device s!"{label} empty batch" ofRangeUnfold 0 (rangeRoots #[]) #[xs] true #[]
  let c : α := moderate 11
  let orders : Array Nat := #[0, 1, 2, 5, 10, 12]
  let seeds : Array α := orders.map fun k => moderate (k + 900).toUInt64
  let binomialRoots := roots orders.size #[orders.map (·.toUInt64)] #[seeds]
  let rows := (orders.map (2 ^ ·)).foldl (· + ·) 0
  let roses := (orders.zip seeds).map fun (k, x) => linkedBinomial A c k x
  checkUnfold device s!"{label} binomial trees" (binomialUnfold c) rows binomialRoots #[] true
    (values roses)
  checkUnfold device s!"{label} binomial trees below capacity" (binomialUnfold c) (rows - 1)
    binomialRoots #[] false (values roses)
  checkFused device s!"{label} sums of balanced trees" ofRangeUnfold (BTree.sumFold zero) rfl
    (2 ^ 20) (rangeRoots ranges) #[xs] #[] (trees.map fun t => .ok (BTree.sum A zero t))
  let w : α := moderate 3
  checkFused device s!"{label} weighted sums of balanced trees" ofRangeUnfold
    (BTree.weightedSumFold zero) rfl (2 ^ 20) (rangeRoots ranges) #[xs] #[#[w]]
    (trees.map (BTree.weightedSum A zero (Reader.ofArrays #[#[w]])))
  checkFused device s!"{label} weighted sums of balanced trees without the weight" ofRangeUnfold
    (BTree.weightedSumFold zero) rfl (2 ^ 20) (rangeRoots ranges) #[xs] #[]
    (trees.map (BTree.weightedSum A zero (Reader.ofArrays #[])))
  checkFused device s!"{label} sums of binomial trees" (binomialUnfold c) Rose.sumFold rfl
    (2 ^ 20) binomialRoots #[] #[] (roses.map fun t => .ok (Rose.sum A t))

/-- The device check of node kernels on the last level, for the balanced trees of ranges of an
input whose every node, leaves included, holds the entry at the start of its range. On the range
`[n - 7, n)` of an input of `n` entries all the leaves are on the last level and the last one reads
entry `n`, so `Expansion.buildNodes` must give up as the host does, and on `[n - 8, n - 1)` it must
give an arena of the slots of the nodes whose columns are the host node columns bit for bit. With
node columns of tags alone both ranges must give the host tags. -/
@[noinline, nospecialize] def checkLastLevel [Scalar α] [Inhabited α] (label : String) :
    IO Unit := do
  let U := ofRangeUnfold (α := α)
  let xs : Array α := (Array.range 100).map fun k => moderate (k + 1).toUInt64
  let n := xs.size
  let read := Reader.ofArrays #[xs]
  let first : Expr α (Tree.rowScope 2 0) .scalar := .load 0 (.var (Tree.rowScope.indexVar 0))
  for (lo, hi, builds) in [(n - 7, n, false), (n - 8, n - 1, true)] do
    let r := roots 1 #[#[lo.toUInt64], #[hi.toUInt64]] #[]
    let range := s!"{label} [{lo}, {hi})"
    let levels := U.expand read (2 ^ 10) r
    let host := levels.bind fun ls => ls.mapM fun level => do
      let tag ← U.column read level U.tag
      let index ← (Array.finRange BTree.sig.indexSlots).mapM fun i =>
        U.column read level (U.nodeIndex i)
      let x ← U.column read level first
      return (⟨tag, index, #[x]⟩ : Tree.Arena.Level α)
    expect s!"{range}: the host nodes {if builds then "failed" else "were built"}"
      (host.isSome == builds)
    let built ← U.buildNodes (b := 1) (2 ^ 10) r #[xs] U.tag U.nodeIndex fun _ => first
    expect s!"{range}: the device nodes {if builds then "failed" else "were built"}"
      (built.isSome == builds)
    if let (some hs, some d) := (host, built) then
      expect s!"{range}: the device nodes do not have the slots of the nodes"
        (d.indexSlots == BTree.sig.indexSlots && d.scalarSlots == 1)
      let a ← d.download
      expect s!"{range}: the device nodes differ from the host" (sameLevels a.levels.toList hs)
    let tags := levels.bind fun ls => ls.mapM fun level =>
      (U.column read level U.tag).map fun tag => (⟨tag, #[], #[]⟩ : Tree.Arena.Level α)
    let some ts := tags | throw <| IO.userError s!"{range}: the host tags failed"
    let some d ← U.buildNodes (a := 0) (b := 0) (2 ^ 10) r #[xs] U.tag
        (fun i => i.elim0) (fun i => i.elim0)
      | throw <| IO.userError s!"{range}: the device tags failed"
    let a ← d.download
    expect s!"{range}: the device tags differ from the host" (sameLevels a.levels.toList ts)

/-- The device checks: the cases of `checkAll` in seven formats, node kernels on the last level,
and in binary64 a balanced tree of `2 ^ 17` entries, a binomial tree of order 17 and their sums. -/
def runCUDA : IO Unit := do
  checkAll (α := Float) true "binary64"
  checkAll (α := Float32) true "binary32"
  checkAll (α := FloatLib.Floats.ExecFloat.Binary 5 10) true "binary16"
  checkAll (α := FloatLib.Floats.ExecFloat.Binary 5 6) true "12-bit"
  checkAll (α := FloatLib.Floats.ExecFloat.Binary 5 11) true "17-bit"
  checkAll (α := FloatLib.Floats.ExecFloat.Binary 11 53) true "65-bit"
  checkAll (α := FloatLib.Floats.ExecFloat.Binary 15 240) true "256-bit"
  checkLastLevel (α := Float) "binary64 last level"
  checkLastLevel (α := FloatLib.Floats.ExecFloat.Binary 5 6) "12-bit last level"
  let A : Arithmetic Float := Scalar.arithmetic
  let n := 2 ^ 17
  let xs : Array Float := (Array.range n).map fun k => (k % 7).toFloat
  let t := balanced xs.toList
  let big : Tree.Arena.Level Float := roots 1 #[#[0], #[n.toUInt64]] #[]
  checkUnfold true "binary64 balanced tree of 2 ^ 17 entries" ofRangeUnfold (2 * n + 1) big #[xs]
    true (values #[t])
  checkFused true "binary64 sum of a balanced tree of 2 ^ 17 entries" ofRangeUnfold
    (BTree.sumFold 0.0) rfl (2 * n + 1) big #[xs] #[] #[.ok (BTree.sum A 0.0 t)]
  let r := linkedBinomial A 1.0 17 0.5
  let order : Tree.Arena.Level Float := roots 1 #[#[17]] #[#[0.5]]
  checkUnfold true "binary64 binomial tree of order 17" (binomialUnfold 1.0) (2 ^ 17) order #[]
    true (values #[r])
  checkFused true "binary64 sum of a binomial tree of order 17" (binomialUnfold 1.0) Rose.sumFold
    rfl (2 ^ 17) order #[] #[] #[.ok (2 ^ 16 : Float)]
  IO.println "  tree unfolds: device arenas match the host builds bit for bit, and folds over them \
    in device memory the folds of the values"

end TorchLeanTest.Tree.Unfold
