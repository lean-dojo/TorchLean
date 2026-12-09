/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.Session.Apply
public import TorchLeanTest.Harness

/-!
# A visitor of the reverse sweep

While a session has a sweep visitor (`Session.State.sweepVisitor`), `Session.paramGradsCUDA` runs
it with the id of each node just before the node's pullback. On a recording of four nodes that
all receive a cotangent, the visitor must see every id once, in decreasing order, the gradient
must have the bits of a sweep without a visitor, and a visitor that fails must stop the sweep
with its error and leave the session usable. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Sweep
open TorchLean

open TorchLean.LibTorch

/-- Record `tanh (p * p) * (p * p)` for the scalar parameter `p` on a fresh tape of `session` and
return the binary64 word of its gradient in `p`. -/
def gradient (session : Session Float) (p : Param Float Shape.scalar) : IO UInt64 := do
  session.resetTape
  try
    let leaf ← session.use p
    let (square, ()) ← session.apply "mul" .mul (leaf, leaf, ())
    let (squashed, ()) ← session.apply "tanh" (.tanh (s := Shape.scalar)) (square, ())
    let (out, ()) ← session.apply "mul" .mul (squashed, square, ())
    let gradients ← session.paramGradsCUDA out
    try
      let some gradient := gradients.get? leaf.id
        | throw <| IO.userError "sweep: no gradient for the parameter"
      pure ((← LibTorch.Buffer.toFloatArrayIO gradient.buffer).get! 0).toBits
    finally
      LibTorch.Tape.releaseSparseGrads gradients
  finally
    session.resetTape

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA reverse sweep with a visitor ==="
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let p ← Param.create (Tensor.scalar 0.75)
  let reference ← gradient session p
  let seen ← IO.mkRef #[]
  session.sweepVisitor.set (some fun id => seen.modify (·.push id))
  let visited ← gradient session p
  unless (← seen.get) == #[3, 2, 1, 0] do
    throw <| IO.userError s!"sweep: the visitor saw the nodes {← seen.get}, not 3, 2, 1, 0"
  unless visited == reference do
    throw <| IO.userError "sweep: the gradient of a visited sweep has other bits"
  session.sweepVisitor.set (some fun id => do
    if id == 2 then throw <| IO.userError "stop at node 2")
  let stopped ← Harness.failure (gradient session p)
  unless stopped == some "stop at node 2" do
    throw <| IO.userError s!"sweep: a failing visitor gave {stopped}"
  session.sweepVisitor.set none
  unless (← gradient session p) == reference do
    throw <| IO.userError "sweep: the gradient after a stopped sweep has other bits"
  IO.println "  a visitor sees every node once, in decreasing order, before its pullback; the \
    gradient bits are those of a sweep without one; a failing visitor stops the sweep"

end TorchLeanTest.CUDA.Sweep
