/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.Verify.Reveal.Command
public import TorchLean.Verify.Reveal.Run
meta import TorchLean.Verify.Reveal.Run

/-!
# Revealing the order of a kernel from the command line

`torchlean reveal_order` reveals the tree that a kernel adds its entries in, at several counts, and
prints one record per count (`TorchLean.Reveal.Record`): the columns of `Record.header`, with the
tree, the name of a known order when it is one, and the nodes of more than two children.

    torchlean reveal_order --lean foldl --counts 1-64,100
    torchlean reveal_order --cuda sum --dtype float32 --deterministic on --device "NVIDIA A100"
    torchlean reveal_order --cuda matmul --dtype float16 --rows 64 --cols 64 --row 0
    torchlean reveal_order --counts 1-64 --exec python3 TorchLeanExamples/Reveal/kernel.py \
      --library numpy --op sum --dtype float32

The kernels are examples of the three kinds of `TorchLean.Reveal.Kernel`:

- `--lean F`: a fold compiled from Lean over `Float` (`--dtype binary64`) or `Float32`
  (`--dtype binary32`): `foldl` and `foldr` of an array, `list-sum`, and the folds of
  `ReduceOrder.pairwise` and `ReduceOrder.blocked W` (`pairwise`, `blocked-W`). Other formats have
  no fold here and are rejected.
- `--cuda K`: a kernel of the CUDA runtime that the FFI calls (`-Kcuda=true`), one call per probe:
  `sum`, the flat sum `Buffer.reduceSum`; `sum-rows`, the sums of the rows of a `--rows` by `n`
  buffer (`Buffer.reduceSumAxis`), with the probe in row `--row` and zeros in the others, read at
  that row's sum; and `matmul`, the product of such a buffer with a matrix of ones of `--cols`
  columns (`Buffer.bmm`), read at the first entry of the row. Every probe is read at the same
  result of a call of the same shape, so a record is that of one result; another row is another
  record. `--deterministic`, `--reproducible` and `--tf32` set the runtime's controls for the run,
  and every control the run changes is restored after it. The runtime reports a warn-only
  deterministic mode as off, so after a run with `--deterministic on` such a mode is restored as
  off. A `matmul` record also stores `CUBLAS_WORKSPACE_CONFIG` (`-` when unset), which ATen's
  deterministic product needs, as `kernel.py` does. `--device` sets the device name stored in the
  record, as given, next to the compute capability that the runtime reports.
- `--exec PROGRAM ARGS`: a program that follows the process protocol of `TorchLean.Reveal.Run`. The
  rest of the command line is the program's. `TorchLeanExamples/Reveal/kernel.py` is one, with
  sums and products of NumPy and PyTorch.

`--counts` lists the counts (default `1-64,100,127,128,129,256,1000,1024,4096`) and `--max-probes`
bounds the probes of one count. The exit status is 1 when a count has no record.

To reveal your own kernel, write it as one of these three, or follow the protocol in a program of
your own and pass it to `--exec`. To check the order of your kernel whenever your file is built,
write `#reveal_order k at counts matches o`. The end of this file reveals a left fold and prints
its record; `matches .leftFold` after its counts would make it such a check.
-/

public section

namespace TorchLeanExamples.Reveal.Order

open TorchLean TorchLean.Reveal TorchLean.LibTorch
open TorchLean.Tensor (ReduceOrder)

/-- The options parsed from the command line. -/
structure Options where
  /-- The counts of entries. -/
  counts : List Nat := [List.range' 1 64, [100, 127, 128, 129, 256, 1000, 1024, 4096]].flatten
  /-- The bound on the probes of one count. -/
  maxProbes : Nat := defaultMaxProbes
  /-- A fold in Lean, by name. -/
  lean : Option String := none
  /-- A kernel of the CUDA runtime, by name. -/
  cuda : Option String := none
  /-- The format of the entries. -/
  dtype : Option String := none
  /-- The name of the device, for the record. -/
  device : Option String := none
  /-- The runtime's deterministic algorithms. -/
  deterministic : Bool := false
  /-- The runtime's reproducible matrix product. -/
  reproducible : Bool := false
  /-- Whether binary32 products may use TF32. -/
  tf32 : Bool := false
  /-- The rows of a call of a kernel of several rows. -/
  rows : Nat := 64
  /-- The row that holds the probe and whose result is read. -/
  row : Nat := 0
  /-- The columns of the right factor of a product. -/
  cols : Nat := 64
  /-- A program and its arguments. -/
  exec : List String := []

private def parseBool : String → Except String Bool
  | "on" | "true" | "1" => pure true
  | "off" | "false" | "0" => pure false
  | v => throw s!"expected on or off, got {v}"

private def parseNat (key v : String) : Except String Nat :=
  match v.toNat? with
  | some k => pure k
  | none => throw s!"{key} takes a number, got {v}"

/-- The options of a command line. -/
def parseArgs : List String → Options → Except String Options
  | [], o => pure o
  | "--exec" :: rest, o => if rest.isEmpty then throw "--exec takes a program"
      else pure { o with exec := rest }
  | "--counts" :: v :: rest, o => match parseCounts? v with
    | some counts => parseArgs rest { o with counts }
    | none => throw s!"--counts takes counts such as 1-64,100, got {v}"
  | "--max-probes" :: v :: rest, o => do
    parseArgs rest { o with maxProbes := ← parseNat "--max-probes" v }
  | "--lean" :: v :: rest, o => parseArgs rest { o with lean := some v }
  | "--cuda" :: v :: rest, o => parseArgs rest { o with cuda := some v }
  | "--dtype" :: v :: rest, o => parseArgs rest { o with dtype := some v }
  | "--device" :: v :: rest, o => parseArgs rest { o with device := some v }
  | "--deterministic" :: v :: rest, o => do
    parseArgs rest { o with deterministic := ← parseBool v }
  | "--reproducible" :: v :: rest, o => do
    parseArgs rest { o with reproducible := ← parseBool v }
  | "--tf32" :: v :: rest, o => do parseArgs rest { o with tf32 := ← parseBool v }
  | "--rows" :: v :: rest, o => do parseArgs rest { o with rows := ← parseNat "--rows" v }
  | "--row" :: v :: rest, o => do parseArgs rest { o with row := ← parseNat "--row" v }
  | "--cols" :: v :: rest, o => do parseArgs rest { o with cols := ← parseNat "--cols" v }
  | a :: _, _ => throw s!"unknown argument {a}"

/-! ## Folds in Lean -/

/-- The fold named `name` over a carrier with addition and zero. -/
def leanFold? {α : Type} [Add α] [OfNat α 0] (name : String) :
    Option ((n : Nat) → (Fin n → α) → α) :=
  match name with
  | "foldl" => some fun _ x => (Array.ofFn x).foldl (· + ·) 0
  | "foldr" => some fun _ x => (Array.ofFn x).foldr (· + ·) 0
  | "list-sum" => some fun _ x => (List.ofFn x).foldr (· + ·) 0
  | "pairwise" => some fun n x => ReduceOrder.pairwise.fold n (· + ·) 0 x
  | _ =>
    match (name.dropPrefix? "blocked-").bind (·.toString.toNat?) with
    | some w => some fun n x => (ReduceOrder.blocked w).fold n (· + ·) 0 x
    | none => none

/-- The canonical name, `binary64`, `binary32`, `binary16` or `bfloat16`, of a format name that
`Params.ofName?` accepts. Records store the format under this name. -/
def formatName? (name : String) : Option String :=
  (Params.ofName? name).bind fun p =>
    ["binary64", "binary32", "binary16", "bfloat16"].find? (Params.ofName? · = some p)

/-- Prints the records of the Lean fold `name` in `dtype`, binary64 (`Float`) or binary32
(`Float32`). -/
def runLean (o : Options) (name : String) : IO Bool := do
  let dtype := o.dtype.getD "binary64"
  let some format := formatName? dtype | throw <| IO.userError s!"no format named {dtype}"
  let info : Info := { implementation := name, library := "lean", version := Lean.versionString
                       device := "cpu", dtype := format }
  let noFold := IO.userError s!"no fold named {name}"
  match format with
  | "binary64" =>
    let some f := leanFold? (α := Float) name | throw noFold
    (Kernel.ofFn info (float .binary64) f).report o.counts o.maxProbes
  | "binary32" =>
    let some f := leanFold? (α := Float32) name | throw noFold
    (Kernel.ofFn info (float32 .binary32) f).report o.counts o.maxProbes
  | _ =>
    let e := s!"the Lean folds run in binary64 (Float) or binary32 (Float32), not in {format}"
    throw <| IO.userError e

/-! ## Kernels of the CUDA runtime -/

/-- The runtime's dtype of a format, given by its canonical name from `formatName?`. -/
def dtype? : String → Option DType
  | "binary32" => some .float32
  | "binary64" => some .float64
  | "binary16" => some .float16
  | "bfloat16" => some .bfloat16
  | _ => none

/-- The host array of `rows` rows of `n` entries: the probe `x` in row `row` and zeros in the
others. -/
def rowArray {n : Nat} (rows row : Nat) (x : Fin n → Float) : FloatArray := Id.run do
  let mut a := FloatArray.emptyWithCapacity (rows * n)
  for r in [0:rows] do
    if r = row then
      for i in List.finRange n do
        a := a.push (x i)
    else
      for _ in [0:n] do
        a := a.push 0
  return a

/-- Uploads `a` in `dtype`, runs `f` on the buffer and downloads its result, releasing both, also
when `f` or the download fails. -/
def onDevice (dtype : DType) (a : FloatArray) (f : Buffer → IO Buffer) : IO FloatArray := do
  let input ← Buffer.ofFloatArrayIO a dtype
  try
    let output ← f input
    try Buffer.toFloatArrayIO output
    finally discard <| Buffer.releaseIO output
  finally discard <| Buffer.releaseIO input

/-- Entry `i` of `a`, or a NaN, which no probe reads as a count, when `a` has no entry `i`. -/
def entry (a : FloatArray) (i : Nat) : Float :=
  a[i]?.getD (0 / 0)

/-- The CUDA kernel `name` in `dtype` with the options' shape, called once per probe
(`Kernel.ofCalls` at batch 1) and read at one result. A call is given the count and the host array
of `rowArray`, the probe in the options' row; the flat sum takes one row. -/
def cudaKernel (o : Options) (name : String) (info : Info) (dtype : DType) (probe : Probe Float) :
    Option (Kernel Float) :=
  let (rows, row) := if name = "sum" then (1, 0) else (o.rows, o.row)
  let calls (result : Nat) (call : Nat × FloatArray → IO FloatArray) :=
    Kernel.ofCalls info probe 1 (fun n xs => (n, rowArray rows row (xs.headD fun _ => 0))) call
      fun c => [entry c result]
  match name with
  | "sum" => some <| calls 0 fun (_, a) => onDevice dtype a fun b => pure (Buffer.reduceSum b)
  | "sum-rows" => some <| calls o.row fun (n, a) => onDevice dtype a fun b =>
      pure (Buffer.reduceSumAxis b #[o.rows, n] 1)
  | "matmul" => some <| calls (o.row * o.cols) fun (n, a) => do
      let ones ← Buffer.ofFloatArrayIO ⟨Array.replicate (n * o.cols) 1⟩ dtype
      try
        onDevice dtype a fun b =>
          pure (Buffer.bmm o.reproducible b ones 1 o.rows.toUInt32 n.toUInt32 o.cols.toUInt32)
      finally discard <| Buffer.releaseIO ones
  | _ => none

/-- Prints the records of the CUDA kernel `name`, with the runtime's controls set as the options
ask. Deterministic mode, cuDNN benchmarking, which deterministic mode turns off, and the matrix
product's precision are restored after the run, also when it fails. -/
def runCuda (o : Options) (name : String) : IO Bool := do
  requireNativeRuntime
  let dtypeName := o.dtype.getD "binary32"
  let some format := formatName? dtypeName | throw <| IO.userError s!"no format named {dtypeName}"
  let some dtype := dtype? format | throw <| IO.userError s!"no CUDA dtype for {format}"
  let some p := Params.ofName? format | throw <| IO.userError s!"no parameters for {format}"
  if name ≠ "sum" ∧ o.rows ≤ o.row then
    throw <| IO.userError s!"the row {o.row} is not one of the {o.rows} rows"
  if name = "matmul" ∧ o.cols = 0 then
    throw <| IO.userError "the column 0 is not one of the 0 columns"
  let (major, minor) ← getDeviceCapability (← currentDevice)
  let capability := s!"cuda capability {major}.{minor}"
  let onOff (b : Bool) := if b then "on" else "off"
  let workspace := (← IO.getEnv "CUBLAS_WORKSPACE_CONFIG").getD "-"
  let shape := if name = "sum" then [] else
    [("rows", toString o.rows), ("row", toString o.row)] ++
      if name = "matmul" then [("cols", toString o.cols), ("column", "0")] else []
  let info : Info :=
    { implementation := name, library := s!"libtorch {← platform}", version := ← version
      device := (o.device.map (s!"{·} ({capability})")).getD capability, dtype := format
      settings := [("deterministic", onOff o.deterministic)] ++
        (if name = "matmul" then
          [("reproducible", onOff o.reproducible), ("tf32", onOff o.tf32),
            ("workspace", workspace)] else []) ++ shape }
  let some k := cudaKernel o name info dtype (float p)
    | throw <| IO.userError s!"no CUDA kernel named {name}"
  let deterministic ← getDeterministic
  let benchmark ← getCuDNNBenchmark
  let precision ← getMatmulPrecision
  try
    if o.deterministic ≠ deterministic then setDeterministic o.deterministic
    if name = "matmul" then setMatmulPrecision (if o.tf32 then .tf32 else .ieee)
    k.report o.counts o.maxProbes
  finally
    try setMatmulPrecision precision
    finally
      try if o.deterministic ≠ deterministic then setDeterministic deterministic
      finally setCuDNNBenchmark benchmark

/-! ## Kernels in other programs -/

/-- Prints the records of the program `cmd` with `args`. -/
def runExec (o : Options) (cmd : String) (args : List String) : IO Bool := do
  let params ← match o.dtype with
    | none => pure none
    | some name => match Params.ofName? name with
      | some p => pure (some p)
      | none => throw <| IO.userError s!"no format named {name}"
  Kernel.withProcess cmd args.toArray (params := params) fun k =>
    k.report o.counts o.maxProbes

/-- The usage line. -/
def usage : String :=
  "usage: torchlean reveal_order [--counts 1-64,100] [--max-probes N] [--dtype D] \
    (--lean foldl|foldr|list-sum|pairwise|blocked-W | --cuda sum|sum-rows|matmul \
    [--deterministic on|off] [--reproducible on|off] [--tf32 on|off] [--rows R] [--row R] \
    [--cols C] [--device NAME] | --exec PROGRAM ARGS...)"

/-- The entry point of `torchlean reveal_order`. -/
def main (args : List String) : IO UInt32 := do
  match parseArgs args {} with
  | .error e =>
    IO.eprintln e
    IO.eprintln usage
    return 2
  | .ok o =>
    let ok ← match o.lean, o.cuda, o.exec with
      | some name, none, [] => runLean o name
      | none, some name, [] => runCuda o name
      | none, none, cmd :: args => runExec o cmd args
      | _, _, _ =>
        IO.eprintln usage
        return 2
    return if ok then 0 else 1

/-! ## An order revealed at every build

`#reveal_order` (`TorchLean.Reveal.Command`) reveals the left fold of binary64 values over 100
entries when this file is built and prints its record; `matches .leftFold` after the counts would
fail the build unless its tree is that of `ReduceOrder.leftFold`. -/

#reveal_order Kernel.ofFn
    { implementation := "foldl", library := "lean", version := Lean.versionString,
      device := "cpu", dtype := "binary64" }
    (float .binary64) (fun n x => (List.finRange n).foldl (· + x ·) 0)
  at 100

end TorchLeanExamples.Reveal.Order
