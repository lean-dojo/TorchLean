/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded

/-!
# Jaxpr capture documents

`python/torchlean/jaxpr.py` lowers a JAX computation, captured as a closed Jaxpr, to a capture
document whose `"frontend"` field is `"jaxpr"`. The document holds an artifact in the
`torchlean.ir` format, the example arguments and the reference outputs that JAX computed. The
importer partially evaluates the Jaxpr at capture time: a `cond` whose branch index is known there
keeps only that branch, and a `while` loop whose iterations the capture can decide is unrolled.
When a `cond` or `while` that contributes to the outputs remains, or a loop runs past the
importer's unrolling budget, the artifact is a flow artifact (`TorchLean.IR.FlowArtifact`): basic
blocks joined by structured control flow. Otherwise it is a straight-line artifact, and the
document also records for each step the XLA computation and the JAX primitive it came from, which
`TorchLean.Verify.Capture` reads to compare the artifact with XLA's execution.

`load` checks the frontend marker and loads the document with `TorchLean.IR.loadFlow`, and
`load_ok` proves that the program of each block of the flow it returns passes
`Program.check .reference` and its payload passes `Payload.check`. An artifact without control flow
is the flow of its one block.

The Python adapter and XLA lie outside the proof boundary. A loaded program is a checked IR program:
it passes the IR's structural check and its payload matches it, but nothing proves that it is a
correct translation of its JAX source.
-/

@[expose] public section

namespace TorchLean.JAX

open Lean

/-- Check that a document's frontend marker is `jaxpr`. -/
def checkFrontend (document : Json) : Except String Unit := do
  let frontend ← (← document.getObjVal? "frontend").getStr?
  unless frontend == "jaxpr" do
    throw s!"Jaxpr import: expected frontend `jaxpr`, got `{frontend}`"

/-- The flow of programs and payloads of a Jaxpr capture document under the reference runtime,
and the fuel of its loops (`IR.loadFlow`), once its frontend marker is checked. -/
def load (document : Json) :
    Except String (IR.Flow (IR.Program × IR.Program.Payload .reference) × Nat) := do
  checkFrontend document
  IR.loadFlow document

/-- The program of each block of a loaded Jaxpr document passes `Program.check .reference`, and its
payload passes `Payload.check`. -/
theorem load_ok {document : Json} {flow : IR.Flow (IR.Program × IR.Program.Payload .reference)}
    {fuel : Nat} (h : load document = .ok (flow, fuel)) :
    ∀ b ∈ flow.blocks, b.1.check .reference = .ok () ∧ b.2.check b.1 = .ok () := by
  obtain ⟨_, -, h⟩ := Except.bind_eq_ok_iff.1 h
  exact (IR.loadFlow_ok h).1

end TorchLean.JAX
