/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Optimizer
public import TorchLeanTest.Harness.CUDA

/-!
# Operators with only data ports on a CUDA session

An operator whose ports are all frozen, index, Boolean or integer data has an entry on the CUDA
tape: the comparisons, predicates and Boolean operators at the scalar element on the device
(`LibTorch.OpKernel.booleanEntry`, their output a node of the tape), the bitwise operators and
`argmax` through `LibTorch.OpKernel.dataOnly?`, on the host, their outputs host data, so a CUDA
session runs them (without an entry it fails with `no admissible kernel capsule for op gt on device
cuda`). An output is read back with `Session.getData` (`outputOf`).

The checks run each such operator on a CUDA session and on a CPU session, on binary64 operands with
NaNs, infinities, signed zeros and equal entries, and compare the outputs entry by entry with each
other and with the values Lean's `Float` gives. The architecture check is a hinge unit written with
a comparison and a selection, `y = Σ select (w x > 0) (w x) 0` (the form of the `relu` forward rule
of `IR.Tangent.rule`): on CUDA its value and the gradient with respect to `w` have the bits of the
CPU session's, and the gradient is `x` where `w x > 0` and elsewhere `0 * x`, the product's
pullback of the zero cotangent the selection sends (`-0` where `x < 0`). An operator with a value
port and no entry (`Op.fmax`) still has none. These are runtime checks of the exercised operators
and shapes.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.DataOnly
open TorchLean

/-- The operands: NaN, both infinities, both zeros, equal and unequal finite entries. -/
def lhs : Array Float := #[0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0, 0.0, -0.0, 2.5, -1.0, 3.0]

/-- The second operands, paired entry by entry with `lhs`. -/
def rhs : Array Float := #[1.0, 1.0 / 0.0, 2.0, -0.0, 0.0, 2.5, 4.0, 0.0 / 0.0]

/-- The shape of the operands. -/
abbrev s : Shape := [8]

/-- The axis of `s`. -/
def axis : Fin s.rank := ⟨0, by decide⟩

/-- A tensor of `s` from eight entries. -/
def ofArray {β : Type} [Storage β] [Inhabited β] (xs : Array β) : Tensor β s :=
  Tensor.ofFlatFn fun i => xs[i.val]!

/-- The host entries of a data output: its host data, or the node it names read back. -/
def outputOf (session : Session Float) (p : Port) {β : Type} [Storage β] {t : Shape}
    (h : p.Carrier Float = Tensor β t) : Port.FrozenArg (TensorRef β) (Tensor β ·) t →
      IO (Tensor β t)
  | .data x => pure x
  | .ref r => do return cast h (← session.getData p r.id r.identity?)

/-- Fail with `label` unless the two arrays are equal. -/
def expectEq {β : Type} [BEq β] [Repr β] (label : String) (got want : Array β) : IO Unit :=
  unless got == want do
    throw <| IO.userError s!"{label}: got {repr got}, expected {repr want}"

/-- The Boolean output of the two-input operator `op` on a session. -/
def compareOn (session : Session Float) (label : String)
    (op : Op [.frozen s, .frozen s] [.bool s]) : IO (Array Bool) := do
  let (mask, ()) ← session.apply label op (.data (ofArray lhs), .data (ofArray rhs), ())
  pure (← outputOf session (.bool s) rfl mask).toArray

/-- The Boolean output of the one-input predicate `op` on a session. -/
def predicateOn (session : Session Float) (label : String)
    (op : Op [.frozen s] [.bool s]) : IO (Array Bool) := do
  let (mask, ()) ← session.apply label op (.data (ofArray lhs), ())
  pure (← outputOf session (.bool s) rfl mask).toArray

/-- The comparisons and predicates on both sessions, against `Float`'s own. -/
def checkComparisons (cuda cpu : Session Float) : IO Unit := do
  let pairs := lhs.zip rhs
  let comparisons : List (String × Op [.frozen s, .frozen s] [.bool s] × (Float → Float → Bool)) :=
    [("eq", Op.eq, (· == ·)), ("ne", Op.ne, fun x y => !(x == y)), ("lt", Op.lt, (· < ·)),
      ("le", Op.le, (· ≤ ·)), ("gt", Op.gt, (· > ·)), ("ge", Op.ge, (· ≥ ·))]
  for (label, op, f) in comparisons do
    let want := pairs.map fun (x, y) => f x y
    expectEq s!"{label} on CUDA" (← compareOn cuda label op) want
    expectEq s!"{label} on the CPU" (← compareOn cpu label op) want
  let predicates : List (String × Op [.frozen s] [.bool s] × (Float → Bool)) :=
    [("isNaN", Op.isNaN, Float.isNaN), ("isInf", Op.isInf, Float.isInf),
      ("isFinite", Op.isFinite, Float.isFinite)]
  for (label, op, f) in predicates do
    let want := lhs.map f
    expectEq s!"{label} on CUDA" (← predicateOn cuda label op) want
    expectEq s!"{label} on the CPU" (← predicateOn cpu label op) want

/-- The Boolean operators, a bitwise operator on 8-bit words and `argmax` on both sessions. -/
def checkData (cuda cpu : Session Float) : IO Unit := do
  let a : Array Bool := #[true, true, false, false, true, false, true, false]
  let b : Array Bool := #[true, false, true, false, false, false, true, true]
  let logical : List (String × Op [.bool s, .bool s] [.bool s] × (Bool → Bool → Bool)) :=
    [("logicalAnd", Op.logicalAnd, (· && ·)), ("logicalOr", Op.logicalOr, (· || ·)),
      ("logicalXor", Op.logicalXor, fun x y => x != y)]
  for session in [cuda, cpu] do
    for (label, op, f) in logical do
      let (out, ()) ← session.apply label op (.data (ofArray a), .data (ofArray b), ())
      expectEq label (← outputOf session (.bool s) rfl out).toArray
        ((a.zip b).map fun (x, y) => f x y)
    let (out, ()) ← session.apply "logicalNot" (Op.logicalNot (s := s)) (.data (ofArray a), ())
    expectEq "logicalNot" (← outputOf session (.bool s) rfl out).toArray (a.map (!·))
    let u : Array (BitVec 8) := #[0xF0, 0x0F, 0xFF, 0x00, 0xAA, 0x55, 0x3C, 0x81]
    let v : Array (BitVec 8) := #[0xFF, 0xFF, 0x0F, 0xFF, 0x0F, 0xF0, 0x18, 0x01]
    let (out, ()) ← session.apply "bitwiseAnd" (Op.bitwiseAnd (signed := false) (s := s))
      (.data (ofArray u), .data (ofArray v), ())
    expectEq "bitwiseAnd" (← outputOf session (.integer false 8 s) rfl out).toArray
      ((u.zip v).map fun (x, y) => x &&& y)
    let finite : Array Float := #[0.5, -2.0, 7.25, 3.0, 7.25, -9.0, 1.0, 0.0]
    let (out, ()) ← session.apply "argmax"
      (Op.argmax (s := s) axis true (by decide)) (.data (ofArray finite), ())
    let indices ← outputOf session (.index [s.extent axis] (s.reduce [axis] true)) rfl out
    expectEq "argmax" (indices.toArray.map fun t => Port.IndexTuple.components [8] t) #[[2]]

/-- The hinge unit `Σ select (w x > 0) (w x) 0` on a session: its value and the gradient with
respect to `w`. The comparison reads the recorded product at its node, and the selection reads the
comparison's output at its node. -/
def hingeOn (session : Session Float) (w x : Array Float) : IO (Array Float × Array Float) := do
  session.resetTape
  let wRef ← session.input (ofArray w) (requiresGrad := true)
  let xRef ← session.input (ofArray x)
  let (z, ()) ← session.apply "mul" (Op.mul (s := s)) (wRef, xRef, ())
  let zeros ← session.input (ofArray (Array.replicate 8 0.0))
  let (positive, ()) ← session.apply "gt" (Op.gt (s := s))
    (.ref z, .data (ofArray (Array.replicate 8 0.0)), ())
  let (y, ()) ← session.apply "select" (Op.select (s := s)) (positive, z, zeros, ())
  let (total, ()) ← session.apply "sum"
    (Op.reduce (s := s) .sum [axis] false (by intro h; simp at h) .leftFold) (y, ())
  let grads ← session.backwardDenseAll total (Tensor.scalar 1)
  pure ((← session.getValue y).toArray, (← Session.grad grads wRef).toArray)

/-- The hinge unit on CUDA has the bits of the CPU session's value and gradient, and the gradient
is `x` where `w x > 0` and `0 * x` elsewhere. -/
def checkHinge (cuda cpu : Session Float) : IO Unit := do
  let w : Array Float := #[1.0, -2.0, 0.5, 3.0, -0.25, 0.0, 2.0, -1.0]
  let x : Array Float := #[0.5, 1.5, -4.0, 2.0, -8.0, 1.0, 0.25, -3.0]
  let (yCuda, gCuda) ← hingeOn cuda w x
  let (yCpu, gCpu) ← hingeOn cpu w x
  let bits (xs : Array Float) := xs.map Float.toBits
  expectEq "hinge value, CUDA against the CPU" (bits yCuda) (bits yCpu)
  expectEq "hinge gradient, CUDA against the CPU" (bits gCuda) (bits gCpu)
  let want := (w.zip x).map fun (wi, xi) => if wi * xi > 0 then xi else 0.0 * xi
  expectEq "hinge gradient" (bits gCuda) (bits want)

/-- Every check of this file. -/
def run : IO Unit := do
  let cuda ← Session.create (α := Float) { backend := .maintained .cuda }
  let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
  checkComparisons cuda cpu
  IO.println "data-only operators (comparisons, predicates) on CUDA match the CPU: ok"
  checkData cuda cpu
  IO.println "data-only operators (Boolean, bitwise, argmax) on CUDA match the CPU: ok"
  checkHinge cuda cpu
  IO.println "hinge unit by comparison and selection on CUDA: bits of the CPU: ok"
  unless (LibTorch.OpKernel.ofOp (Op.fmax (s := s))).isNone do
    throw <| IO.userError "fmax, which has value ports, gained a data-only entry"

end TorchLeanTest.CUDA.DataOnly
