/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Run
public meta import Lean.Elab.Command

/-!
# The `#reveal_order` command

`#reveal_order k at 1-64, 100` reveals the tree of the kernel `k` (a `TorchLean.Reveal.Kernel`) over
each of the counts and prints the header and one record per count, as `Kernel.print` does.
`#reveal_order k at 1-64 matches o` instead fails unless the tree at each of the counts is that of
the order `o` (`Kernel.expect`), so a file can state the order its kernel adds in and be checked
whenever it is built. A count is a number or a range `a-b` with `a ≤ b`.

## Example

A left fold over `Float` reveals the tree of `ReduceOrder.leftFold` at each count given, here 1 to
16 and 100:

```lean
import TorchLean.Verify.Reveal.Command

open TorchLean.Reveal in
#reveal_order Kernel.ofFn
    { implementation := "foldl", library := "lean", version := Lean.versionString,
      device := "cpu", dtype := "binary64" }
    (float .binary64) (fun n x => (List.finRange n).foldl (· + x ·) 0)
  at 1-16, 100 matches .leftFold
```

In a `module` file, `#eval` runs its term as meta code, so the file imports the modules of the
kernel and of `TorchLean.Reveal.Run` with `meta import` too, as `TorchLeanExamples.Reveal.Order`
does for this example.

## How it runs

The command is a macro over `#eval`, which runs the kernel in Lean's interpreter: a kernel in `IO`
and one in another program (`Kernel.withProcess`) run as they would in an executable, but a kernel
that calls the LibTorch bridge through the FFI has no native code loaded at elaboration and is
revealed by the executable, `torchlean reveal_order`. The ranges are turned into `List.range'`
terms, so a long range costs no long list in the syntax. Each count is revealed with at most
`defaultMaxProbes` (one million) probes: a count that would take more has no record, and the
command fails.

## Trust

The command checks a record of a run, not a theorem: see `TorchLean.Reveal.Record`. For a kernel
written as a fold in Lean, `reveal_fold` proves which tree the reconstruction returns in FloatLib's
model of the format; that the fold's results then pass `Probe.check` is checked by the run, not
proved.
-/

public meta section

open Lean

namespace TorchLean.Reveal

/-- A count of entries, or the counts `a` to `b` written `a-b`. -/
syntax revealCount := num ("-" num)?

/-- `#reveal_order k at counts` prints the records of the kernel `k` over each count;
`#reveal_order k at counts matches o` fails unless each tree is that of the order `o`. -/
syntax (name := revealOrderStx)
  "#reveal_order " term " at " revealCount,+ (" matches " term)? : command

/-- The counts as one `List Nat` term: a list of one count, or `List.range'` for a range. -/
def countsTerm (cs : Array (TSyntax ``revealCount)) : MacroM Term := do
  let parts ← cs.mapM fun c => do
    if let `(revealCount| $a:num - $b:num) := c then
      if b.getNat < a.getNat then
        Macro.throwErrorAt c s!"the range {a.getNat}-{b.getNat} has no counts"
      `(List.range' $a ($b + 1 - $a))
    else if let `(revealCount| $a:num) := c then
      `([$a])
    else Macro.throwUnsupported
  parts.foldrM (fun p acc => `($p ++ $acc)) (← `(([] : List Nat)))

macro_rules
  | `(#reveal_order $k at $cs,* matches $o) => do
    `(#eval TorchLean.Reveal.Kernel.expect $k $(← countsTerm cs.getElems) $o)

macro_rules
  | `(#reveal_order $k at $cs,*) => do
    `(#eval TorchLean.Reveal.Kernel.print $k $(← countsTerm cs.getElems))

end TorchLean.Reveal
