/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Table
public import TorchLean.Tensor.ConfiguredBinary.Elementary
public import TorchLeanTest.Tree.Word

/-!
# Unary functions in kernels as checked tables

`run` builds lookup tables for unary functions: FloatLib's correctly rounded `exp`, `expm1`, `log`
and `logp1` in the configured formats e4m3, e5m2, 12-bit, binary16 and bfloat16 and in the 8-bit
formats without infinities e4m3fn and e4m3fnuz; TorchLean's correctly rounded `tan`, negation,
`0 - x`, the identity and a constant in the 8-bit formats; and the reciprocal in e4m3 and e5m2.
`Table.make` evaluates the function at every bit pattern of the format, signed zeros, infinities
and NaN payloads included, and returns a table only if its lookup agrees with the function at
every one (`Table.Of`). `Table.Of.evalAt_kernel` proves that the table's kernel computes the
function at every entry when its second and third inputs hold the table's keys and values. The
device results are compared with the table lookups (`Table.eval`), which equal the function by
`Table.Of.eval_eq`.

The device checks run the kernel of every table over all the bit patterns of its format with
`Table.Of.runDevice`. Two kernels use tables inside larger expressions, `log1p (exp x)` with two
tables and `x * exp x`, and run with `Launch.runBytes` at every bit pattern of the 12-bit format,
binary16 and bfloat16. The results must match the functions bit for bit, and every result word
must fit the width of its format. The `exp` table in the 12-bit format and binary16 also runs over
the first 1, 255 and 257 inputs and over all but one, so that the input ends inside a block of
threads, and over no input. The launch fails without the table's keys, and when an argument is
read past its input; with neither keys nor values, the NaN and zero inputs still give `exp`. The
fold `BTree.tableFold` of that table runs on the device over the trees of the fold checks, with
the table and without it.
-/

@[expose] public section

namespace TorchLeanTest.Tree.Table
open TorchLean

open Kernel TorchLeanExamples.Tree.Folds TorchLeanExamples.Tree.Types FloatLib.Floats
    FloatLib.Floats.Formats.BinaryInterchange Arena Word
open TorchLeanTest.Harness (expect refuses)

variable {α : Type}

/-- Every scalar of type `α`, in the order of their bit patterns. -/
def allWords [Numeric.Word α] : Array α :=
  Array.ofFn fun i : Fin (2 ^ Numeric.Word.width (α := α)) => Numeric.Word.ofNatBits i.val

section Functions

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

/-- FloatLib's correctly rounded `exp`, `expm1`, `log` and `logp1` in a configured format,
by name. -/
def correctlyRoundedFunctions : List (String × (ExecFloat (Configured.Family format code plan) →
    ExecFloat (Configured.Family format code plan))) :=
  [("exp", (ExecFloat.Binary.CorrectlyRounded.exp · {})),
    ("expm1", (ExecFloat.Binary.CorrectlyRounded.expm1 · {})),
    ("log", (ExecFloat.Binary.CorrectlyRounded.log · {})),
    ("log1p", (ExecFloat.Binary.CorrectlyRounded.logp1 · {}))]

/-- The functions of `correctlyRoundedFunctions` and TorchLean's correctly rounded tangent. -/
def withTan : List (String × (ExecFloat (Configured.Family format code plan) →
    ExecFloat (Configured.Family format code plan))) :=
  correctlyRoundedFunctions ++ [("tan", Context.tan)]

end Functions

/-- Negation, `0 - x`, the identity and the constant `one` in the arithmetic of `α`, by name. Their
tables must also be right at the NaNs and zeros, which a table handles without a lookup: there
they return the negated input, `zero` minus the input, the input itself and one fixed scalar. -/
def arithmeticFunctions [Scalar α] (one : α) : List (String × (α → α)) :=
  let A : Arithmetic α := Scalar.arithmetic
  [("neg", A.neg), ("0-x", A.binary .sub (Numeric.Word.ofNatBits 0)), ("id", id),
    ("one", fun _ => one)]

/-- The functions of `arithmeticFunctions` and the reciprocal, `one` divided by the input. -/
def withReciprocal [Scalar α] (one : α) : List (String × (α → α)) :=
  arithmeticFunctions one ++ [("1/x", (Scalar.arithmetic (α := α)).binary .div one)]

/-- The table of `f`, or an error naming `label` and `name`. -/
def tableOf [Scalar α] (label name : String) (f : α → α) :
    IO (Table.Of (Scalar.arithmetic (α := α)) f) :=
  match Table.make Scalar.arithmetic f with
  | some T => pure T
  | none => throw <| IO.userError s!"{label} {name}: Table.make found no table"

/-- A function, its name and its checked table. -/
structure Tabled (α : Type) [Scalar α] where
  /-- The name of the function. -/
  name : String
  /-- The function. -/
  f : α → α
  /-- The table of `f`. -/
  T : Table.Of (Scalar.arithmetic (α := α)) f

/-- The function named `name` among `ts`, with its table, or an error naming `label`. -/
def named [Scalar α] (label name : String) (ts : List (Tabled α)) : IO (Tabled α) :=
  match ts.find? (·.name == name) with
  | some F => pure F
  | none => throw <| IO.userError s!"{label}: no table of {name}"

/-- The value of the table `T` of `f` at `x`, which is `f x` by `Table.Of.eval_eq`. -/
def lookup [Scalar α] {f : α → α} (T : Table.Of (Scalar.arithmetic (α := α)) f) (x : α) : α :=
  match h : T.table.eval Scalar.arithmetic x with
  | .ok y => y
  | .error _ => nomatch h.symm.trans (T.eval_eq x)

/-- The positions `i` below `xs.size` where `ys i` is not `ref xs[i]` bit for bit. The checks pass
the lookup `T.table.eval A` of a table `T` of `f`, which gives `f` by `Table.Of.eval_eq`. -/
def mismatches [Numeric.Word α] [Inhabited α] (ref : α → Except Error α) (xs : Array α)
    (ys : Nat → Except Error α) : List Nat :=
  (List.range xs.size).filter fun i => !sameBits (ys i) (ref xs[i]!)

/-- Fails unless `wrong`, the positions where a result differs, is empty. -/
def ensureNone (label : String) (wrong : List Nat) : IO Unit :=
  expect s!"{label}: wrong at {wrong.length} words, the first at position {wrong.head?.getD 0}"
    wrong.isEmpty

/-- The kernel of `g (f x)` at entry `i` of input `0`, with the table of `f` read from inputs `1`
and `2` and the table of `g` from inputs `3` and `4`. -/
def composite (F G : Table α) : Expr α [.index] .scalar :=
  G.apply 3 4 (F.apply 1 2 (.load 0 (.var .zero)))

/-- The kernel of `x * f x` at entry `i` of input `0`, with the table of `f` read from inputs `1`
and `2`. -/
def timesSelf (F : Table α) : Expr α [.index] .scalar :=
  .letIn (.load 0 (.var .zero)) (.binary .mul (.var .zero) (F.apply 1 2 (.var .zero)))

/-- Require a checked table for every function of `fs`, and return the functions with their tables.
`Table.make` checks every bit pattern of `α`, and the returned `Table.Of` carries the proof from
which `Table.Of.evalAt_kernel` derives the kernel's correctness. -/
@[noinline, nospecialize] def checkTables [Scalar α] (label : String)
    (fs : List (String × (α → α))) : IO (List (Tabled α)) :=
  fs.mapM fun (name, f) => do
    let T ← tableOf label name f
    pure ({ name, f, T } : Tabled α)

/-- The binary trees of one node, one for each bit pattern of `α`. -/
def singles [Numeric.Word α] : List (BTree α) :=
  (allWords (α := α)).toList.map fun x => .node .leaf x .leaf

/-- The tables that `run` makes, by format, for `runCUDA`. -/
structure Tables where
  /-- The tables in e4m3. -/
  e4m3 : List (Tabled (ExecFloat.Binary 4 3))
  /-- The tables in e5m2. -/
  e5m2 : List (Tabled (ExecFloat.Binary 5 2))
  /-- The tables in e4m3fn. -/
  e4m3fn : List (Tabled (ExecFloat.Binary 4 3 .finiteMaxNaN))
  /-- The tables in e4m3fnuz. -/
  e4m3fnuz : List (Tabled (ExecFloat.Binary 4 3 .finiteUnsignedZero))
  /-- The tables in the 12-bit format. -/
  twelve : List (Tabled (ExecFloat.Binary 5 6))
  /-- The tables in binary16. -/
  binary16 : List (Tabled (ExecFloat.Binary 5 10))
  /-- The tables in bfloat16. -/
  bfloat16 : List (Tabled (ExecFloat.Binary 8 7))

/-- The tables of the correctly rounded functions in seven formats, of the tangent and the
functions of `arithmeticFunctions` in the four 8-bit formats and of the reciprocal in two, for
`runCUDA`. -/
def run : IO Tables := do
  let e4m3 ← checkTables (α := ExecFloat.Binary 4 3) "e4m3"
    (withTan ++ withReciprocal (Numeric.Word.ofNatBits 0x38))
  let e5m2 ← checkTables (α := ExecFloat.Binary 5 2) "e5m2"
    (withTan ++ withReciprocal (Numeric.Word.ofNatBits 0x3C))
  let e4m3fn ← checkTables (α := ExecFloat.Binary 4 3 .finiteMaxNaN) "e4m3fn"
    (withTan ++ arithmeticFunctions (Numeric.Word.ofNatBits 0x38))
  let e4m3fnuz ← checkTables (α := ExecFloat.Binary 4 3 .finiteUnsignedZero) "e4m3fnuz"
    (withTan ++ arithmeticFunctions (Numeric.Word.ofNatBits 0x40))
  let twelve ← checkTables (α := ExecFloat.Binary 5 6) "12-bit" correctlyRoundedFunctions
  let binary16 ← checkTables (α := ExecFloat.Binary 5 10) "binary16" correctlyRoundedFunctions
  let bfloat16 ← checkTables (α := ExecFloat.Binary 8 7) "bfloat16" correctlyRoundedFunctions
  pure { e4m3, e5m2, e4m3fn, e4m3fnuz, twelve, binary16, bfloat16 }

/-- The words of `xs` as a kernel input. -/
def inputWords [Scalar α] (xs : Array α) : ByteArray :=
  Bytes.pushWords .empty (Scalar.precision α).bytes bits xs

/-- The words of the output of `expr` at `count` indices over the words `inputs`, computed on the
device by its launch from host bytes. -/
@[noinline, nospecialize] def runWords [Scalar α] (expr : Expr α [.index] .scalar)
    (inputs : Array ByteArray) (count : UInt64) : IO ByteArray := do
  (← IO.ofExcept (Launch.ofScalar inferInstance inputs.size expr)).runBytes inputs count

/-- The scalars of the words of a kernel output, and a size failure past its end. -/
def outputScalars [Scalar α] (out : ByteArray) (i : Nat) : Except Error α :=
  let width := (Scalar.precision α).bytes
  if (i + 1) * width ≤ out.size then
    .ok (Numeric.Word.ofNatBits (Bytes.wordFromLE out (i * width) width))
  else .error (.size out.size)

/-- Whether every word of a kernel output, in the storage of `α`, is below `2 ^ width`. -/
def isWordWidthValid [Scalar α] (out : ByteArray) : Bool :=
  let width := (Scalar.precision α).bytes
  (List.range (out.size / width)).all fun i =>
    Bytes.wordFromLE out (i * width) width < 2 ^ Numeric.Word.width (α := α)

/-- Checks the table of each function of `ts` on the device: `Table.Of.runDevice` over every bit
pattern of `α` agrees bit for bit with the table lookup, which equals the function. -/
@[noinline, nospecialize] def checkDeviceTables [Scalar α] [Inhabited α] (label : String)
    (ts : List (Tabled α)) : IO Unit := do
  let A : Arithmetic α := Scalar.arithmetic
  let xs : Array α := allWords
  for F in ts do
    let ys ← F.T.runDevice xs
    expect s!"{label} {F.name}: the device returned {ys.size} results" (ys.size == xs.size)
    ensureNone s!"{label} {F.name}: the device kernel"
      (mismatches (F.T.table.eval A) xs fun i => .ok ys[i]!)

/-- Checks the kernels `composite` and `timesSelf` with the tables `F` of `f` and `G` of `g` on
the device at every bit pattern of `α`, against `g (f x)` and `x * f x` computed with the table
lookups, and that the words of their results fit the width of `α`. -/
@[noinline, nospecialize] def checkDeviceKernels [Scalar α] [Inhabited α] (label : String)
    {f g : α → α} (F : Table.Of (Scalar.arithmetic (α := α)) f)
    (G : Table.Of (Scalar.arithmetic (α := α)) g) : IO Unit := do
  let A : Arithmetic α := Scalar.arithmetic
  let xs : Array α := allWords
  let inputs := #[inputWords xs, inputWords F.table.keys, inputWords F.table.values,
    inputWords G.table.keys, inputWords G.table.values]
  let size := xs.size * (Scalar.precision α).bytes
  let out ← runWords (composite F.table G.table) inputs xs.size.toUInt64
  expect s!"{label}: the device returned {out.size} bytes" (out.size == size)
  expect s!"{label}: a word of two tables is wider than the format" (isWordWidthValid (α := α) out)
  ensureNone s!"{label}: two tables in one device kernel"
    (mismatches (fun x => (F.table.eval A x).bind (G.table.eval A)) xs (outputScalars out))
  let out ← runWords (timesSelf F.table) inputs xs.size.toUInt64
  expect s!"{label}: the device returned {out.size} bytes" (out.size == size)
  expect s!"{label}: a word of x * f x is wider than the format" (isWordWidthValid (α := α) out)
  ensureNone s!"{label}: a table inside arithmetic on the device"
    (mismatches (fun x => (F.table.eval A x).map (A.binary .mul x)) xs (outputScalars out))

/-- Checks the table `T` of `f` on the device at the edges of a launch. Over the first 1, 255 and
257 scalars of `α` and all but one (lengths that end inside a block of threads), and over none, the
kernel agrees with the lookup of `T` at each entry. The launch fails without the keys and when an
argument is read past its input. At the NaNs and zeros the kernel gives `f` even without keys and
values, and every result word fits the width of `α`. -/
@[noinline, nospecialize] def checkDeviceEdges [Scalar α] [Inhabited α] (label : String)
    {f : α → α} (T : Table.Of (Scalar.arithmetic (α := α)) f) : IO Unit := do
  let A : Arithmetic α := Scalar.arithmetic
  let xs : Array α := allWords
  for n in [1, 255, 257, xs.size - 1] do
    let ys ← T.runDevice (xs.extract 0 n)
    expect s!"{label}: the device returned {ys.size} results for {n} words" (ys.size == n)
    ensureNone s!"{label}: the device kernel over {n} words"
      (mismatches (T.table.eval A) (xs.extract 0 n) fun i => .ok ys[i]!)
  expect s!"{label}: the device returned results for no words" (← T.runDevice #[]).isEmpty
  let n := xs.size.toUInt64
  let keys := inputWords T.table.keys
  let values := inputWords T.table.values
  refuses s!"{label}: a table without keys" "input 1 index"
    (runWords T.table.kernel #[inputWords xs, .empty, values] n)
  let past := T.table.apply 1 2 (.load 0 (.indexBinary .add (.var .zero) (.index 1)))
  refuses s!"{label}: an argument past the input" "input 0 index"
    (runWords past #[inputWords xs, keys, values] n)
  let skips := xs.filter fun x => !A.compare .eq x x || A.compare .eq x T.table.zero
  let out ← runWords T.table.kernel #[inputWords skips, .empty, .empty]
    skips.size.toUInt64
  ensureNone s!"{label}: NaNs and zeros without the table on the device"
    (mismatches (T.table.eval A) skips (outputScalars out))
  let out ← runWords T.table.kernel #[inputWords xs, keys, values] n
  expect s!"{label}: a result word is wider than the format" (isWordWidthValid (α := α) out)

/-- Checks the fold `BTree.tableFold` of the table `T` of `f` on the device over the trees of the
fold checks, with the table and without it, and over the batch of the trees of one node, against
the sums of the trees mapped by `f`, through the lookup of `T`, and, without the table, against
`BTree.tableSum`. -/
@[noinline, nospecialize] def checkDeviceTreeTables [Scalar α] [Inhabited α] (label : String)
    {f : α → α} (T : Table.Of (Scalar.arithmetic (α := α)) f) : IO Unit := do
  let A : Arithmetic α := Scalar.arithmetic
  let zero : α := Numeric.Word.ofNatBits 0
  let F := BTree.tableFold zero T.table
  let inputs := #[T.table.keys, T.table.values]
  for (name, t) in Fold.btrees (α := α) do
    Fold.checkRun s!"{label} {name} with a table" F (arenaOfBTree t) inputs true
      (some #[.ok (BTree.sum A zero (t.map (lookup T)))])
    Fold.checkRun s!"{label} {name} without the table" F (arenaOfBTree t) #[] (t matches .leaf)
      (some #[BTree.tableSum A zero T.table (Reader.ofArrays #[]) t])
  let ts := singles (α := α)
  Fold.checkRun s!"{label} trees of one node" F (batchB ts) inputs true
    (some (ts.toArray.map fun t => .ok (BTree.sum A zero (t.map (lookup T)))))

/-- The device checks, with the tables that `run` made: the tables of the correctly rounded
functions in seven formats, of the tangent and the functions of `arithmeticFunctions` in the four
8-bit formats and of the reciprocal in two, the composite kernels, the edges of a launch and the
folds of tables over trees, bit for bit. -/
def runCUDA (tables : Tables) : IO Unit := do
  checkDeviceTables "e4m3" tables.e4m3
  checkDeviceTables "e5m2" tables.e5m2
  checkDeviceTables "e4m3fn" tables.e4m3fn
  checkDeviceTables "e4m3fnuz" tables.e4m3fnuz
  checkDeviceTables "12-bit" tables.twelve
  checkDeviceTables "binary16" tables.binary16
  checkDeviceTables "bfloat16" tables.bfloat16
  checkDeviceKernels "12-bit" (← named "12-bit" "exp" tables.twelve).T
    (← named "12-bit" "log1p" tables.twelve).T
  checkDeviceKernels "binary16" (← named "binary16" "exp" tables.binary16).T
    (← named "binary16" "log1p" tables.binary16).T
  checkDeviceKernels "bfloat16" (← named "bfloat16" "exp" tables.bfloat16).T
    (← named "bfloat16" "log1p" tables.bfloat16).T
  checkDeviceEdges "12-bit" (← named "12-bit" "exp" tables.twelve).T
  checkDeviceEdges "binary16" (← named "binary16" "exp" tables.binary16).T
  checkDeviceTreeTables "12-bit" (← named "12-bit" "exp" tables.twelve).T
  checkDeviceTreeTables "binary16" (← named "binary16" "exp" tables.binary16).T
  IO.println "  tables: device kernel tables of exp, expm1, log and log1p in seven formats, of \
    tan, negation, 0 - x, the identity and a constant in four and of the reciprocal in two give \
    the functions bit for bit at every word, at the edges of a launch and in folds over trees"

end TorchLeanTest.Tree.Table
