/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.JSON
public import TorchLean.Verify.VNNLib

/-!
# VNN-COMP suite files

The benchmark-independent part of the VNN-COMP artifact boundary. An instance pairs an input box
with an unsafe output region, a `TorchLean.VNNLib.Property` over `Float`, and `loadSuite` reads
instances from the compact `vnnlib_suite_v0_1` JSON export. Model-specific checkers such as
MNIST-FC build the graph and its row bounds, and `TorchLean.VNNLib.Property.refutedBy` tests the
property with them.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.VNNComp.VNNLib
open TorchLean

open Lean
open Lean.Json
open CROWN

/--
One exported VNN-COMP instance. Its `property` is a disjunction whose terms are conjunctions
$\mathrm{mat}\,y\leq\mathrm{rhs}$ over the network output vector `y`.
-/
structure Instance where
  /-- Instance id copied from the exported suite JSON. -/
  id : Nat
  /-- Ordered input endpoints, decoded at the artifact boundary. -/
  inputBox : FlatBox Float
  /-- Unsafe output-region specification. -/
  property : TorchLean.VNNLib.Property Float

/--
Load a suite in the compact JSON format `vnnlib_suite_v0_1`.

Each entry of `instances` has an `id`, finite input endpoints `input_lo` and `input_hi` of equal
length with `input_lo ≤ input_hi`, and a `spec` array of terms with a rectangular `mat` and one
`rhs` entry per row.
-/
def loadSuite (path : String) : IO (Array Instance) := do
  let top ← IO.ofExcept <| Json.object "top-level" (← Json.readFile path)
  let format ← IO.ofExcept <|
    Json.field "top-level" "format" top >>= Json.string "top-level.format"
  IO.ofExcept <| Json.expectFormat format "vnnlib_suite_v0_1"
  let instArr ← IO.ofExcept <|
    Json.field "top-level" "instances" top >>= Json.array "top-level.instances"
  let mut out : Array Instance := #[]
  for ex in instArr do
    let exo ← IO.ofExcept <| Json.object "instance" ex
    let id ← IO.ofExcept <|
      Json.field "instance" "id" exo >>=
        Json.nat "instance.id" (policy := { decimalPlaces := false, digitString := true })
    let lo ← IO.ofExcept <|
      Json.field "instance" "input_lo" exo >>=
        Json.finiteFloats "instance.input_lo"
    let hi ← IO.ofExcept <|
      Json.field "instance" "input_hi" exo >>=
        Json.finiteFloats "instance.input_hi"
    let inputDim := lo.size
    let lo ← Tensor.requireArray "input_lo" [inputDim] lo
    let hi ← Tensor.requireArray "input_hi" [inputDim] hi
    if !Box.isOrdered lo hi then
      throw <| IO.userError s!"instance {id}: input box endpoints are mismatched or reversed"
    let specArr ← IO.ofExcept <|
      Json.field "instance" "spec" exo >>= Json.array "instance.spec"
    let mut specOut : TorchLean.VNNLib.Property Float := #[]
    for t in specArr do
      let termObj ← IO.ofExcept <| Json.object "spec term" t
      let matJ ← IO.ofExcept <| Json.field "spec term" "mat" termObj
      let mat ← IO.ofExcept <| Json.finiteFloatMatrix "spec term.mat" matJ
      let rhs ← IO.ofExcept <|
        Json.field "spec term" "rhs" termObj >>=
          Json.finiteFloats "spec term.rhs"
      let rows := mat.size
      let cols := (mat[0]?).map Array.size |>.getD 0
      let some mat := Tensor.ofRows? rows cols mat
        | throw <| IO.userError "spec term.mat: ragged coefficient matrix"
      let rhs ← Tensor.requireArray "spec term.rhs" [rows] rhs
      specOut := specOut.push { rows, cols, mat, rhs }
    out := out.push { id := id, inputBox := ⟨inputDim, lo, hi⟩, property := specOut }
  pure out

end TorchLeanExamples.Verification.VNNComp.VNNLib
