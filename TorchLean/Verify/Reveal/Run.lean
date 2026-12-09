/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Native
public import TorchLean.Verify.Reveal.Probe
public import TorchLean.Verify.Reveal.Record

/-!
# Revealing the tree of a kernel that runs

`TorchLean.Reveal.Probe` reveals a tree from any function that runs a kernel on a list of input
vectors. This module runs such functions on native values and writes what they reveal as records
(`TorchLean.Reveal.Record`).

## Example

```lean
import TorchLean.Verify.Reveal.Run

open TorchLean.Reveal
open TorchLean.Tensor (ReduceOrder)

/-- The pairwise sum of `Float` values, as a kernel to reveal. -/
def pairs : Kernel Float :=
  Kernel.ofFn
    { implementation := "pairwise", library := "lean", version := Lean.versionString,
      device := "cpu", dtype := "binary64" }
    (float .binary64) fun n x => ReduceOrder.pairwise.fold n (· + ·) 0 x

-- The header, then one record per count.
#eval pairs.print [1, 2, 3, 4, 8]
```

## Contents

- `Kernel α`: what is run (`Info`), the probe of its format, and `run n xs`, which runs the kernel
  on each vector of `xs` over `n` entries and returns one result per vector.
- `Kernel.ofFn`: a function in Lean, such as a fold over `Float`.
- `Kernel.ofCalls`: a kernel of several inputs or several results, called on batches of probes.
  `place` puts a batch of probe vectors into the inputs of one call, with the other inputs fixed,
  `call` runs it, and `pick` takes from its results the ones that add the probe vectors.
- `Kernel.withProcess`: a kernel in another program, which communicates over its standard input and
  output (the protocol below), so that it can be written in any language.
- `Kernel.reveal k n`: the record of `k` over `n` entries, or why there is none. It rejects a
  record unless every probe counts the units of its run outside the meet of its two entries in the
  revealed tree, a node of more than two children counting as one meet (`Probe.check`). On a
  binary tree that is the count of a fold in the tree whose step obeys the probe laws. A record
  with a wider node is checked against that node, not against the binary tree it writes for it.
  `Kernel.report k counts` prints the records of several counts in the text of `Record.render`,
  and `Kernel.expect k counts o` fails unless each is the tree of the order `o`.
- `parseCounts?`: counts written as `1-64,100,128`.

## The process protocol

The program writes one line first: tab-separated `key=value` fields that describe it. The keys
`implementation`, `library`, `version`, `device` and `dtype` give the fields of `Info`, and every
other key is a setting. Then it answers requests until the last one. A request is the number of
vectors `k` and their length `n`, as two little-endian 64-bit unsigned integers, followed by the
`k * n` entries as little-endian binary64 values, one vector after another. The program converts
them to its dtype, runs the kernel on each vector and writes the `k` results as little-endian
binary64 values. The probe values are exact in the dtype. A request of `k = 0` and `n = 0` is the
last, after which the program exits.

## Revealing the tree of your own kernel

For a function in Lean, `Kernel.ofFn info (float .binary64) fun n x => ...` after
`open TorchLean.Reveal`, as in the example, and then `#reveal_order` (`TorchLean.Reveal.Command`) or
`Kernel.report`. For a kernel in a library that Lean calls, write `Kernel.ofCalls` with the call.
For a kernel in another language, write a program that follows the protocol and pass its command
line to `Kernel.withProcess`. A kernel of several inputs takes the probe in the input it adds over:
for a dot product the probe as `x` and ones as `y`, for a matrix product the probe as the first row
of the left factor, zeros in its other rows, and ones as the right factor. The result that adds the
probe is then the first entry of the product. Read every probe at the same entry of a call of the
same shape: a kernel may add the entries of different results, or of calls of different shapes, in
different orders.

## Trust

A record from a native kernel is evidence, not proof: see `TorchLean.Reveal.Probe` and
`TorchLean.Reveal.Record`. The tree is that of the kernel on the probe inputs, on the build and
device of the run, with the settings that `Info` lists. A kernel may choose its order by the shape
of a call, the dtype, the device or the load of the device, so a record holds for what it records.
-/

@[expose] public section

namespace TorchLean.Reveal

/-- A kernel to reveal: what it is, the probe of its format, and `run n xs`, which runs it on each
vector of `xs` over `n` entries and returns one result per vector, in order. -/
structure Kernel (α : Type) where
  /-- What is run. -/
  info : Info
  /-- The probe values in the kernel's format. -/
  probe : Probe α
  /-- The kernel on a list of vectors of `n` entries: one result per vector, and none for an empty
  list. -/
  run : (n : Nat) → List (Fin n → α) → IO (List α)

/-- The lists of `max size 1` consecutive elements of `xs`, the last one shorter. -/
def batches {β : Type} (size : Nat) (xs : List β) : List (List β) :=
  if _h : xs = [] then [] else xs.take (max size 1) :: batches size (xs.drop (max size 1))
termination_by xs.length
decreasing_by
  have : xs.length ≠ 0 := by simpa using _h
  simp only [List.length_drop]
  omega

/-- The default limit on the probes of one reveal. -/
def defaultMaxProbes : Nat := 1000000

namespace Kernel

variable {α : Type}

/-- A kernel in Lean: `f n x` is the result on a vector `x` of `n` entries. -/
def ofFn (info : Info) (probe : Probe α) (f : (n : Nat) → (Fin n → α) → α) : Kernel α where
  info := info
  probe := probe
  run n xs := pure (xs.map (f n))

/-- A kernel of several inputs or several results, called on batches of at most `batch` probes.
`place n xs` gives the inputs of one call for the probe vectors `xs`, `call` runs the kernel on
them, and `pick` gives the results that add the vectors of `xs`, in order. A result list longer
than the batch is cut to it, so a call may be of a fixed shape with unused rows. A kernel may add
the entries of different results in different orders, so a batch above one reveals one tree only
when every result that `pick` reads adds in the same order; `batch := 1` and one fixed result read
from each call measure a single result. -/
def ofCalls {σ τ : Type} (info : Info) (probe : Probe α) (batch : Nat)
    (place : (n : Nat) → List (Fin n → α) → σ) (call : σ → IO τ) (pick : τ → List α) :
    Kernel α where
  info := info
  probe := probe
  run n xs := do
    let mut outs : Array α := #[]
    for group in batches batch xs do
      outs := outs ++ (pick (← call (place n group))).take group.length
    return outs.toList

/-- The record of `k` over `n` entries, or why there is none: the probe results were not those of
a tree, a probe did not count the units outside the meet that the revealed tree gives its two
entries (`Probe.check`), the kernel failed, or the reveal would take more than `maxProbes` probes.
Over no entry or one entry there is no pair to probe, so the record, with no tree or the one leaf,
is given by the count, not observed. Over no entry the kernel is not called; over one entry
`k.run 1 []` is called once, with no vector, and must return no result (the kernels of this module
do so without running anything). -/
def reveal (k : Kernel α) (n : Nat) (maxProbes : Nat := defaultMaxProbes) :
    IO (Except String Record) := do
  if k.probe.chunk = 0 then return .error "the probe has runs of no entries (chunk 0)"
  let used ← IO.mkRef 0
  let seen ← IO.mkRef (#[] : Array (Fin n × List (Fin n) × List α))
  let run (xs : List (Fin n → α)) : IO (List α) := do
    let total := (← used.get) + xs.length
    if maxProbes < total then
      throw (IO.userError s!"the reveal takes more than {maxProbes} probes")
    used.set total
    k.run n xs
  let labels : Labels IO (Fin n) := fun i ks => do
    let outs ← ExceptT.lift (run (k.probe.probes i ks))
    seen.modify (·.push (i, ks, outs))
    k.probe.labels (fun _ => pure outs) i ks
  try
    match ← (Reveal.reveal labels (List.finRange n)).run with
    | .error e => return .error e
    | .ok none => return .ok (Record.ofReveal k.info n none)
    | .ok (some (t, wide)) =>
      return (k.probe.check t wide (← seen.get)).map fun _ =>
        Record.ofReveal k.info n (some (t, wide))
  catch e => return .error (toString e)

/-- Prints the header and one record line per count, and on the standard error why a count has
no record. It returns whether every count has one. -/
def report (k : Kernel α) (counts : List Nat) (maxProbes : Nat := defaultMaxProbes)
    (header : Bool := true) : IO Bool := do
  if header then IO.println Record.header
  let mut ok := true
  for n in counts do
    match ← k.reveal n maxProbes with
    | .ok r => IO.println r.render
    | .error e =>
      IO.eprintln s!"{k.info.implementation} over {n} entries: {e}"
      ok := false
  return ok

/-- `report`, failing at the end if a count has no record. -/
def print (k : Kernel α) (counts : List Nat) (maxProbes : Nat := defaultMaxProbes) : IO Unit := do
  unless ← k.report counts maxProbes do
    throw <| IO.userError s!"{k.info.implementation}: a count has no record"

/-- Fails unless the tree of `k` over each of `counts` is that of the order `o`
(`Record.isTreeOf`), with a message that names the first count where it is not. A record with a
node of more than two children is the tree of no order. -/
def expect (k : Kernel α) (counts : List Nat) (o : TorchLean.Tensor.ReduceOrder)
    (maxProbes : Nat := defaultMaxProbes) : IO Unit := do
  for n in counts do
    match ← k.reveal n maxProbes with
    | .ok r =>
      unless r.isTreeOf o do
        throw <| IO.userError s!"{k.info.implementation} over {n} entries: the tree is not that \
          of the order, it is {r.render}"
    | .error e => throw <| IO.userError s!"{k.info.implementation} over {n} entries: {e}"

end Kernel

/-- Counts written as numbers and ranges `a-b` with `a ≤ b`, separated by commas, such as
`1-64,100,128`; `none` for any other text. -/
def parseCounts? (s : String) : Option (List Nat) := do
  let parts ← (s.splitOn ",").mapM fun part =>
    match part.splitOn "-" with
    | [a] => return [← a.toNat?]
    | [a, b] => do
      let a ← a.toNat?
      let b ← b.toNat?
      guard (a ≤ b)
      return List.range' a (b + 1 - a)
    | _ => none
  return parts.flatten

end TorchLean.Reveal

end

/-! ## Kernels in other programs

The functions are public and their bodies are not exposed, so that the helpers of the protocol
stay private. -/

public section

namespace TorchLean.Reveal

/-- `Info` from the first line of a program: tab-separated `key=value` fields. -/
def Info.ofHeader (line : String) : Info :=
  let line := (line.replace "\n" "").replace "\r" ""
  let fields := (line.splitOn "\t").filterMap fun f =>
    match f.splitOn "=" with
    | k :: v => if k.isEmpty then none else some (k, "=".intercalate v)
    | [] => none
  let get (key : String) := ((fields.find? (·.1 = key)).map (·.2)).getD "-"
  let known := ["implementation", "library", "version", "device", "dtype"]
  { implementation := get "implementation", library := get "library", version := get "version"
    device := get "device", dtype := get "dtype"
    settings := fields.filter fun (k, _) => k ∉ known }

/-- `b` with the little-endian bytes of `x` appended. -/
private def pushWord (b : ByteArray) (x : UInt64) : ByteArray := Id.run do
  let mut b := b
  for i in [0:8] do
    b := b.push (x >>> (8 * i).toUInt64).toUInt8
  return b

/-- The little-endian word of the bytes of `b` from `o`. -/
private def Kernel.withProcess.word (b : ByteArray) (o : Nat) : UInt64 := Id.run do
  let mut x : UInt64 := 0
  for i in [0:8] do
    x := x ||| (b.get! (o + i)).toUInt64 <<< (8 * i).toUInt64
  return x

/-- Reads `k` bytes, failing if the stream ends first. -/
private partial def Kernel.withProcess.readBytes (h : IO.FS.Handle) (k : Nat)
    (acc : ByteArray := .empty) : IO ByteArray := do
  if k ≤ acc.size then return acc
  let more ← h.read (k - acc.size).toUSize
  if more.isEmpty then
    throw (IO.userError s!"the program stopped after {acc.size} of {k} bytes")
  readBytes h k (acc ++ more)

/-- One request: the vectors `xs` over `n` entries. -/
private def Kernel.withProcess.request {n : Nat} (xs : List (Fin n → Float)) :
    ByteArray := Id.run do
  let mut b := pushWord (pushWord (ByteArray.emptyWithCapacity (16 + 8 * n * xs.length))
    xs.length.toUInt64) n.toUInt64
  for x in xs do
    for i in List.finRange n do
      b := pushWord b (x i).toBits
  return b

/-- The entries of one request, at most. A batch of probes is sent in requests of this size. -/
def requestEntries : Nat := 2 ^ 20

/-- Runs `f` on the kernel of the program `cmd` with `args`, which follows the process protocol of
this module, and ends the program: with the last request when `f` returns, and by killing it when
the program or `f` fails, with that failure as the error, so the program is waited for in every
case. The probe has the parameters `params`, or those of the program's dtype (`Params.ofName?`).
The program's standard error is the caller's.

    Kernel.withProcess "python3" #["kernel.py", "--op", "sum"] fun k => k.print [1, 2, 100] -/
def Kernel.withProcess {β : Type} (cmd : String) (args : Array String) (f : Kernel Float → IO β)
    (params : Option Params := none) : IO β := do
  let child ← IO.Process.spawn { cmd, args, stdin := .piped, stdout := .piped }
  let (stdin, child) ← child.takeStdin
  -- After a failure the program is killed and waited for, and the failure is the one reported.
  let fail {γ : Type} (e : IO.Error) : IO γ := do
    discard <| child.kill.toBaseIO
    discard <| child.wait.toBaseIO
    throw e
  -- A program that stopped reading, as one that ended after `f` returned, fails the last request
  -- and is waited for as after a failure.
  let finish : IO Unit := do
    try
      stdin.write (pushWord (pushWord .empty 0) 0)
      stdin.flush
    catch e => fail e
    let code ← child.wait
    unless code = 0 do throw (IO.userError s!"{cmd} exited with {code}")
  let line ← try child.stdout.getLine catch e => fail e
  if line.isEmpty then fail (IO.userError s!"{cmd} wrote no first line")
  let info := Info.ofHeader line
  let some p := params <|> Params.ofName? info.dtype
    | fail (IO.userError s!"no probe parameters for the dtype {info.dtype} of {cmd}")
  let k : Kernel Float := { info, probe := float p, run := fun n xs => do
    let mut outs : Array Float := #[]
    for group in batches (requestEntries / max n 1) xs do
      stdin.write (withProcess.request group)
      stdin.flush
      let bytes ← withProcess.readBytes child.stdout (8 * group.length)
      outs := outs ++ (List.range group.length).map fun r =>
        Float.ofBits (withProcess.word bytes (8 * r))
    return outs.toList }
  let b ← try f k catch e => fail e
  finish
  return b

end TorchLean.Reveal

end
