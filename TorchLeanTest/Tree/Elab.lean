/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Tree.Elab
public import TorchLeanTest.Tree.Fold

/-!
# Folds from recursive functions

The checks compile functions with `Fold.of` and compare each fold with the function it comes
from, by the bit patterns of the results. Over binary trees the functions compute sizes, sums,
heights, counts, weighted sums and guarded sums, with `let`, `if` on comparisons in both
directions, `if` chains and `if`s nested in both branches, six independent `if`s in one body, a
dependent `if`, a `match` on a `Bool`, a fixed leading argument that is closed, captured from a
parameter or holds a comparison, a `match` in the body, a definition by cases without recursion,
`Except` without a reader, binders named like the ones the elaborator makes, reads of two
inputs, and reads of input `300` and of input `2100`, in binary64, binary32 and binary16. Over a
derived type whose constructors interleave index, child and scalar fields and over the terms of
the examples, which have negations, they are evaluators that read their variables from an input,
and one of them skips an operand. The inputs hold every entry that a function reads, some of
them, or none.

On the device the schedule must finish exactly when the function has a result on the value of
every row of the arena, with the results of the host schedule, and `Fold.run` must give the
result of the function, failures included. The fold of 301 inputs, whose kernel takes more than
the 4096 bytes of parameters of kernels before CUDA 12.1, must run on the device as well, and the
device must reject the fold of 2101 inputs, whose kernel parameters exceed the 32764 bytes of
kernel parameter space. The fold of the evaluator of terms must also agree with the examples'
evaluator in the arithmetic of `Float`.
-/

@[expose] public section

namespace TorchLeanTest.Tree.Elab
open TorchLean

open Kernel TorchLean.Tree TorchLeanExamples.Tree.Types Arena FloatLib.Floats
open Fold (checkRun environment moderate same)
open TorchLeanTest.Harness (expect)

variable {α : Type}

/-! ### Binary trees -/

/-- The number of nodes of a tree. -/
def size : BTree Float → Float
  | .leaf => 0
  | .node l _ r => size l + 1 + size r

/-- The fold of `size`. -/
def sizeFold := Fold.of size

/-- The sum of the scalars of a tree. -/
def sum : BTree Float → Float
  | .leaf => 0
  | .node l x r => sum l + x + sum r

/-- The fold of `sum`. -/
def sumFold := Fold.of sum

/-- The height of a tree, with the heights of the children bound by `let`. -/
def height : BTree Float → Float
  | .leaf => 0
  | .node l _ r =>
    let a := height l
    let b := height r
    if a < b then b + 1 else a + 1

/-- The fold of `height`. -/
def heightFold := Fold.of height

/-- The height of a tree, with the recursive calls in the comparison and its branches. -/
def heightInBranches : BTree Float → Float
  | .leaf => 0
  | .node l _ r => if heightInBranches l < heightInBranches r then heightInBranches r + 1 else
      heightInBranches l + 1

/-- The fold of `heightInBranches`. -/
def heightFold' := Fold.of heightInBranches

/-- The number of nodes of a tree, with the match in the body. -/
def nodes (t : BTree Float) : Float :=
  match t with
  | .leaf => 0
  | .node l _ r => nodes l + 1 + nodes r

/-- The fold of `nodes`, given in eta-expanded form. -/
def nodesFold := Fold.of fun t => nodes t

/-- The number of scalars of a tree above `0.5`. -/
def countAbove : BTree Float → Float
  | .leaf => 0
  | .node l x r => countAbove l + (if x > 0.5 then 1 else 0) + countAbove r

/-- The fold of `countAbove`. -/
def countAboveFold := Fold.of countAbove

/-- A function with the fixed leading argument `c`. -/
def scaled (c : Float) : BTree Float → Float
  | .leaf => c
  | .node l x r => scaled c l * c + x - scaled c r

/-- The fold of `scaled 1.5`. -/
def scaledFold := Fold.of (scaled 1.5)

/-- A function with divisions, subtractions and a comparison of the results of the children. -/
def mixed : BTree Float → Float
  | .leaf => 1
  | .node l x r =>
    let a := mixed l
    let b := mixed r
    if a < b then a / (b + 1) - x else (a - b) * 0.5

/-- The fold of `mixed`. -/
def mixedFold := Fold.of mixed

/-- A chain of `if`s: the class of the scalar at each node. -/
def classes : BTree Float → Float
  | .leaf => 0
  | .node l x r => classes l + (if x < 0.25 then 1 else if x < 0.75 then 2 else 3) + classes r

/-- The fold of `classes`. -/
def classesFold := Fold.of classes

/-- `if`s nested in both branches. -/
def quadrants : BTree Float → Float
  | .leaf => 0
  | .node l x r =>
    quadrants l + (if x < 1 then (if x < 0.5 then 1 else 2) else (if x < 2 then 3 else 4)) +
      quadrants r

/-- The fold of `quadrants`. -/
def quadrantsFold := Fold.of quadrants

/-- Six independent `if`s in one body: the number of thresholds below the scalar. -/
def thresholds : BTree Float → Float
  | .leaf => 0
  | .node l x r =>
    thresholds l + (if x > 0.1 then 1 else 0) + (if x > 0.2 then 1 else 0) +
      (if x ≥ 0.3 then 1 else 0) + (if x ≥ 0.4 then 1 else 0) + (if 0.5 ≤ x then 1 else 0) +
      (if 0.6 < x then 1 else 0) + thresholds r

/-- The fold of `thresholds`. -/
def thresholdsFold := Fold.of thresholds

/-- The height of a tree with `≥` on the results of the children, which appear in the condition
and in both branches. -/
def taller : BTree Float → Float
  | .leaf => 0
  | .node l _ r => if taller l ≥ taller r then taller l + 1 else taller r + 1

/-- The fold of `taller`. -/
def tallerFold := Fold.of taller

/-- A dependent `if` whose branches do not use the proof. -/
def dependent : BTree Float → Float
  | .leaf => 0
  | .node l x r => dependent l + (if _h : x < 0.5 then 1 else 0) + dependent r

/-- The fold of `dependent`. -/
def dependentFold := Fold.of dependent

/-- A `match` on a `Bool`. -/
def matched : BTree Float → Float
  | .leaf => 0
  | .node l x r => matched l + (match decide (x < 0.5) with | true => 1 | false => 0) + matched r

/-- The fold of `matched`. -/
def matchedFold := Fold.of matched

/-- The number of scalars below `c`, with the fixed leading argument `c` in the comparison. -/
def below (c : Float) : BTree Float → Float
  | .leaf => 0
  | .node l x r => TorchLeanTest.Tree.Elab.below c l + (if x < c then 1 else 0) +
      TorchLeanTest.Tree.Elab.below c r

/-- The fold of `below` at a fixed argument that holds a comparison. -/
def belowFold := Fold.of
    (TorchLeanTest.Tree.Elab.below (if (1 : Float) > 0 then 0.5 else 0.3))

/-- The fold of `scaled c` for a captured parameter `c`. -/
def scaledOf (c : Float) := Fold.of (scaled c)

/-- The scalar at the root, a definition by cases without recursion. -/
def root : BTree Float → Float
  | .leaf => 7
  | .node _ x _ => x

/-- The fold of `root`. -/
def rootFold := Fold.of root

/-- A sum in `Except` without a reader. -/
def sumExcept : BTree Float → Except Error Float
  | .leaf => .ok 0
  | .node l x r => do
    let a ← sumExcept l
    let b ← sumExcept r
    return a + x + b

/-- The fold of `sumExcept`. -/
def sumExceptFold := Fold.of sumExcept

/-- A sum with binders named like the ones the elaborator makes, one of them shadowing a child
by its result. -/
def named : BTree Float → Float
  | .leaf => 0
  | .node l x r =>
    let l_result := named l
    let l := x * 2
    let tag := named r
    l_result + l + tag

/-- The fold of `named`. -/
def namedFold := Fold.of named

/-- The sum of the scalars of a tree weighted by entry `0` of input `0`, which it reads between
the children. -/
def weighted (read : Reader Float) : BTree Float → Except Error Float
  | .leaf => .ok 0
  | .node l x r => do
    let a ← weighted read l
    let w ← read 0 0
    let b ← weighted read r
    return a + x * w + b

/-- The fold of `weighted`. -/
def weightedFold := Fold.of weighted

/-- A function that reads entry `0` of input `1` at the leaves, and at a node whose scalar is
below `0.25` reads entry `7` of input `0` in place of the right child, so that whether it fails
depends on the scalars. -/
def guarded (read : Reader Float) : BTree Float → Except Error Float
  | .leaf => read 1 0
  | .node l x r => do
    let a ← guarded read l
    if x < 0.25 then
      let w ← read 0 7
      return a * w
    else
      let b ← guarded read r
      return a - b + x

/-- The fold of `guarded`. -/
def guardedFold := Fold.of guarded

/-- The sum of the scalars of a tree and of entry `0` of input `300` at every leaf. -/
def wide (read : Reader Float) : BTree Float → Except Error Float
  | .leaf => read 300 0
  | .node l x r => do return (← wide read l) + x + (← wide read r)

/-- The fold of `wide`, of 301 inputs. -/
def wideFold := Fold.of wide

/-- The sum of the scalars of a tree and of entry `0` of input `2100` at every leaf. -/
def vast (read : Reader Float) : BTree Float → Except Error Float
  | .leaf => read 2100 0
  | .node l x r => do return (← vast read l) + x + (← vast read r)

/-- The fold of `vast`, of 2101 inputs. -/
def vastFold := Fold.of vast

/-! ### Binary trees in other formats -/

/-- The sum of the scalars of a tree in binary32. -/
def sum32 : BTree Float32 → Float32
  | .leaf => 0
  | .node l x r => sum32 l + x + sum32 r

/-- The fold of `sum32`. -/
def sum32Fold := Fold.of sum32

/-- The weighted sum of `weighted` in binary32. -/
def weighted32 (read : Reader Float32) : BTree Float32 → Except Error Float32
  | .leaf => .ok 0
  | .node l x r => do
    let a ← weighted32 read l
    let w ← read 0 0
    let b ← weighted32 read r
    return a + x * w + b

/-- The fold of `weighted32`. -/
def weighted32Fold := Fold.of weighted32

/-- The sum of the squares of the scalars of a tree in binary16. -/
def sumSquares16 : BTree (ExecFloat.Binary 5 10) → ExecFloat.Binary 5 10
  | .leaf => 0
  | .node l x r => sumSquares16 l + x * x + sumSquares16 r

/-- The fold of `sumSquares16`. -/
def sumSquares16Fold := Fold.of sumSquares16

/-- A height in binary16 that adds a quarter of the scalar on one branch. -/
def height16 : BTree (ExecFloat.Binary 5 10) → ExecFloat.Binary 5 10
  | .leaf => 0
  | .node l x r =>
    let a := height16 l
    let b := height16 r
    if a < b then b + 1 else a + x / 4

/-- The fold of `height16`. -/
def height16Fold := Fold.of height16

/-- A function in binary16 that reads entry `1` of input `0` at the leaves. -/
def weighted16 (read : Reader (ExecFloat.Binary 5 10)) :
    BTree (ExecFloat.Binary 5 10) → Except Error (ExecFloat.Binary 5 10)
  | .leaf => read 0 1
  | .node l x r => do
    let a ← weighted16 read l
    let b ← weighted16 read r
    return a - x * b

/-- The fold of `weighted16`. -/
def weighted16Fold := Fold.of weighted16

/-- A height in binary32 with an `if` chain, `≥` on the results of the children and `>` on the
scalar. -/
def height32 : BTree Float32 → Float32
  | .leaf => 0
  | .node l x r =>
    let a := height32 l
    let b := height32 r
    if a ≥ b then a + 1.5 else if x > 0.25 then b + 1 else b

/-- The fold of `height32`. -/
def height32Fold := Fold.of height32

/-- A function in binary16 with an `if` chain, `≤`, `>`, negation and division by a literal. -/
def signed16 : BTree (ExecFloat.Binary 5 10) → ExecFloat.Binary 5 10
  | .leaf => 1
  | .node l x r =>
    let a := signed16 l
    let b := signed16 r
    if a ≤ b then -(a / 2) + x else if x > 0 then b else -b

/-- The fold of `signed16`. -/
def signed16Fold := Fold.of signed16

/-! ### Interleaved fields -/

/-- A type whose constructors interleave index, child and scalar fields. -/
inductive InterleavedTree where
  | tip (i : UInt64) (x : Float)
  | fork (i : UInt64) (a : InterleavedTree) (x : Float) (j : UInt64)
      (b : InterleavedTree) (y : Float)
  deriving Tree.Sig.Inductive

namespace InterleavedTree

/-- A weight that compares the index fields and uses every scalar. -/
def weight : InterleavedTree → Float
  | .tip i x => if i < 2 then x else -x
  | .fork i a x j b y => if i ≤ j then a.weight + x - b.weight * y else a.weight * y + b.weight + x

/-- The fold of `InterleavedTree.weight`. -/
def weightFold := Fold.of weight

/-- A value of each shape: tips below and above the threshold, forks in both orders. -/
def values : List (String × InterleavedTree) :=
  [("tip", .tip 1 2.5), ("tip above", .tip 5 2.5),
    ("fork", .fork 1 (.tip 0 1) 0.5 3 (.tip 7 2) 1.5),
    ("fork reversed", .fork 4 (.fork 1 (.tip 0 1) 0.5 3 (.tip 7 2) 1.5) 0.25 2 (.tip 1 3) 2)]

end InterleavedTree

/-! ### Terms -/

/-- The value of a term of the examples over `Float`, written as a recursive function. -/
def termEval (read : Reader Float) : Term Float → Except Error Float
  | .lit x => pure x
  | .var v => read 0 v
  | .add a b => do
    let x ← termEval read a
    let y ← termEval read b
    pure (x + y)
  | .mul a b => do
    let x ← termEval read a
    let y ← termEval read b
    pure (x * y)
  | .neg a => do
    let x ← termEval read a
    pure (-x)

/-- The fold of `termEval`. -/
def termEvalFold := Fold.of termEval

/-- The value of a term that skips the right operand of a sum whose left operand is negative, so
that a failing right operand only matters when the left one is not. -/
def short (read : Reader Float) : Term Float → Except Error Float
  | .lit x => .ok x
  | .var i => read 0 i
  | .add a b => do
    let x ← short read a
    if x < 0 then return x else return x + (← short read b)
  | .mul a b => do
    let x ← short read a
    let y ← short read b
    return x * y
  | .neg a => do return -(← short read a)

/-- The fold of `short`. -/
def shortFold := Fold.of short

/-- A chain of `n` sums, each of half the chain below and a negated variable. -/
def chain : Nat → Term Float
  | 0 => .var 3
  | n + 1 => .add (.mul (.lit 0.5) (chain n)) (.neg (.var (n.toUInt64 % 11)))

/-- The term of depth `3 * n` whose subterms at depth `3 * k` are two copies of the one below,
the second times a variable. -/
def balanced : Nat → Term Float
  | 0 => .lit 1.25
  | n + 1 =>
    .add (.mul (.lit 0.5) (balanced n)) (.neg (.mul (.var (n.toUInt64 % 7)) (balanced n)))

/-- The terms of the checks besides `Fold.terms`, with variables below `11`: a literal, a
variable, small sums and negations, a chain of 1000 sums, a term of depth 36, and pseudorandom
terms of 200 sums and products, alone and negated. -/
def expressions : List (String × Term Float) :=
  [("literal", .lit 2.5), ("variable", .var 4), ("negated sum", .neg (.add (.var 1) (.lit 3))),
    ("sum of a negation", .add (.neg (.lit 1)) (.var 1)), ("chain 1000", chain 1000),
    ("balanced 12", balanced 12)] ++
  (List.range 6).map fun i =>
    let t : Term Float := .random moderate 6 200 i.toUInt64
    (s!"random {i}", if i % 2 = 0 then t else .neg t)

/-! ### Checks -/

/-- Whether a function has a result on the value of every row of an arena, read as sort `s`,
which is when the schedule of its fold finishes. -/
def allRows {σ : Tree.Sig} {T : Fin σ.sorts → Type} [σ.Inductive α T] (s : Fin σ.sorts)
    (f : T s → Except Error α) (a : Tree.Arena α) : Bool :=
  a.levels.toList.zipIdx.all fun (level, r) => (List.range level.tag.size).all fun k =>
    (a.decodeAt T a.levels.size r k s).any (f · |>.toBool)

/-- Checks a fold against its function on named values of sort `s`, under each array of inputs.
On the host the fold must give the result of the function. With `device`, the checks of
`Fold.checkRun` must pass, with the schedule finishing exactly when the function has a result on
the value of every row. -/
@[noinline, nospecialize] def check {σ : Tree.Sig} {T : Fin σ.sorts → Type} [σ.Inductive α T]
    [Scalar α] [Inhabited α] (label : String) (device : Bool)
    (F : Tree.Fold σ α T) (s : Fin σ.sorts)
    (f : Reader α → T s → Except Error α) (values : List (String × T s))
    (inputs : List (Array (Array α)))
    (native : F.arithmetic = Scalar.arithmetic := by rfl) : IO Unit := do
  for (name, t) in values do
    let a := Tree.Arena.encode (σ := σ) (T := T) t
    for xs in inputs do
      let read := Reader.ofArrays xs
      let label := s!"{label} {name} with {xs.size} inputs"
      if device then
        checkRun label F a xs (allRows s (f read) a) (some #[f read t]) native
      else
        expect s!"{label}: the fold differs from its function" (same (F.eval read a) (f read t))

/-- The inputs of the binary tree functions: none, a weight alone, a weight and entry `0` of
input `1`, and every entry that they read. -/
def treeInputs : List (Array (Array Float)) :=
  [#[], #[#[0.75]], #[#[0.75], #[2.0]], #[(Array.range 8).map (·.toFloat * 0.5), #[2.0]]]

/-- The inputs of a function that reads input `n`: none, and `0.25` in input `n` after `n`
empty inputs. -/
def lastInputs (n : Nat) : List (Array (Array Float)) :=
  [#[], (Array.replicate n #[]).push #[0.25]]

/-- The environments of the terms: none, the first four variables, and all of them. -/
def environments : List (Array (Array Float)) :=
  [#[], #[(environment (α := Float)).extract 0 4], #[environment]]

/-- The binary trees of the checks: `Fold.btrees` on the host. On the device the caterpillar has
200 nodes, not 2000: `allRows` decodes the subtree of every row, which is quadratic in the depth,
and `Fold.checkDeviceFolds` already runs the caterpillar of 2000 on the device. -/
def btreesOn [Scalar α] (device : Bool) : List (String × BTree α) :=
  if device then
    [("leaf", .leaf), ("perfect 12", .perfect (moderate 7) 12),
      ("caterpillar 200", .caterpillar (moderate 9) 200),
      ("random 20000", .random moderate 20000 1), ("specials", spine Fold.specialScalars)]
  else Fold.btrees

/-- Checks the fold of every function against the function, on the host or on the device. -/
def checkAll (device : Bool) : IO Unit := do
  let trees := btreesOn (α := Float) device
  check "size" device sizeFold 0 (fun _ t => .ok (size t)) trees [#[]]
  check "sum" device sumFold 0 (fun _ t => .ok (sum t)) trees [#[]]
  check "height" device heightFold 0 (fun _ t => .ok (height t)) trees [#[]]
  check "height'" device heightFold' 0 (fun _ t => .ok (heightInBranches t)) trees [#[]]
  check "nodes" device nodesFold 0 (fun _ t => .ok (nodes t)) trees [#[]]
  check "countAbove" device countAboveFold 0 (fun _ t => .ok (countAbove t)) trees [#[]]
  check "scaled" device scaledFold 0 (fun _ t => .ok (scaled 1.5 t)) trees [#[]]
  check "mixed" device mixedFold 0 (fun _ t => .ok (mixed t)) trees [#[]]
  check "classes" device classesFold 0 (fun _ t => .ok (classes t)) trees [#[]]
  check "quadrants" device quadrantsFold 0 (fun _ t => .ok (quadrants t)) trees [#[]]
  check "thresholds" device thresholdsFold 0 (fun _ t => .ok (thresholds t)) trees [#[]]
  check "taller" device tallerFold 0 (fun _ t => .ok (taller t)) trees [#[]]
  check "dependent" device dependentFold 0 (fun _ t => .ok (dependent t)) trees [#[]]
  check "matched" device matchedFold 0 (fun _ t => .ok (matched t)) trees [#[]]
  check "below" device belowFold 0
      (fun _ t => .ok (TorchLeanTest.Tree.Elab.below 0.5 t)) trees [#[]]
  check "scaledOf" device (scaledOf 2.5) 0 (fun _ t => .ok (scaled 2.5 t)) trees [#[]]
  check "root" device rootFold 0 (fun _ t => .ok (root t)) trees [#[]]
  check "checked" device sumExceptFold 0 (fun _ t => sumExcept t) trees [#[]]
  check "named" device namedFold 0 (fun _ t => .ok (named t)) trees [#[]]
  check "weighted" device weightedFold 0 weighted trees treeInputs
  check "guarded" device guardedFold 0 guarded trees treeInputs
  check "wide" device wideFold 0 wide trees (lastInputs 300)
  let w : Float32 := moderate 3
  check "sum32" device sum32Fold 0 (fun _ t => .ok (sum32 t)) (btreesOn device) [#[]]
  check "weighted32" device weighted32Fold 0 weighted32 (btreesOn device) [#[], #[#[w]]]
  let v : ExecFloat.Binary 5 10 := moderate 4
  check "sumSquares16" device sumSquares16Fold 0 (fun _ t => .ok (sumSquares16 t))
    (btreesOn device) [#[]]
  check "height16" device height16Fold 0 (fun _ t => .ok (height16 t)) (btreesOn device) [#[]]
  check "weighted16" device weighted16Fold 0 weighted16 (btreesOn device)
    [#[], #[#[v]], #[#[v, moderate 5]]]
  check "height32" device height32Fold 0 (fun _ t => .ok (height32 t)) (btreesOn device) [#[]]
  check "signed16" device signed16Fold 0 (fun _ t => .ok (signed16 t)) (btreesOn device) [#[]]
  check "weight" device InterleavedTree.weightFold 0 (fun _ t => .ok (InterleavedTree.weight t))
      InterleavedTree.values [#[]]
  check "termEval" device termEvalFold 0
    (TorchLeanExamples.Tree.Folds.Term.eval Scalar.arithmetic) (expressions ++ Fold.terms)
    environments
  check "short" device shortFold 0 short expressions environments

/-- Checks that the device rejects `vastFold`, whose kernel takes the 2101 inputs as 4202
arguments of a word, more than the 32764 bytes of parameters of a kernel: the compile of its
step must fail by the parameter space. -/
def checkVast : IO Unit := do
  let d ← Tree.Arena.upload BTree.sig (arenaOfBTree (BTree.perfect (0.5 : Float) 3))
  let inputs := (Array.replicate 2100 #[]).push #[0.25]
  let refused ← try
      let _ ← vastFold.runDevice d inputs
      pure none
    catch e => pure (some (toString e))
  expect "vast: the device ran a kernel of 2101 inputs" refused.isSome
  if let some message := refused then
    expect s!"vast: the device refused it otherwise than by the parameter space: {message}"
      ((message.splitOn "parameter space").length > 1)

/-- The device checks: the fold of every function against the function, on the device, and the
rejection of a fold of more inputs than the parameters of a kernel hold. -/
def runCUDA : IO Unit := do
  checkAll true
  checkVast
  IO.println "  folds from functions: device folds match their functions, and the device \
    refuses a fold of 2101 inputs"

end TorchLeanTest.Tree.Elab
