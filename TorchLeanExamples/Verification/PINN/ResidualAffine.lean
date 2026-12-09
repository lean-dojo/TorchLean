/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.ExecCROWN

/-!
# Affine Bounds for PDE Residuals

Affine relaxations for assembling PDE residual bounds: CROWN bounds on the network output `u(x)`,
from the box of every node (`crownOutputBoundsNodewise`) or from one objective
(`crownUBoundsBackward`), on the network's graph of registered operators. The output must have one
entry; its bounds are that entry's, read exactly.

References:
- CROWN / DeepPoly-style affine bounds: `https://arxiv.org/abs/1811.00866`
- alpha,beta-CROWN (context): `https://arxiv.org/abs/2103.06624`
-/

@[expose] public section


namespace TorchLeanExamples.Verification.PINN.ResidualAffine
open TorchLean

open CROWN
open Graph
open TorchLean.Tensor

/-- CROWN bounds for the scalar output `u` of the graph `G` with payload `P` from the box `xB` at
its input: the output's box in full CROWN (`Op.IntervalTable.crown`: each node's box within its
backward affine bounds on the input box) over the table `T` built from `xB`, read as a scalar
(`FlatBox.toScalarBox`). None when there is no box or the output has more than one entry. -/
def crownOutputBoundsNodewise {G : IR.Graph} {P : IR.Payload Float} {xB : FlatBox Float}
    (T : Op.IntervalTable G P xB) : Option (Float × Float) :=
  let result : Except String (Box Float .scalar) := do
    BoundRun.outputBox G (← T.crown).boxes >>= FlatBox.toScalarBox
  match result with
  | .ok outB => some (outB.lo.item, outB.hi.item)
  | .error _ => none

/-- Objective-dependent (backward/dual) CROWN bounds for the scalar output `u` of the graph `G`
with payload `P` from the box `xB` at its input, over the table `T` built from `xB`: the objective
`1` on graph output `0`, whose interval box must have one entry (`FlatBox.toScalarBox`). None when
there is no box or the output has more than one entry. -/
def crownUBoundsBackward {G : IR.Graph} {P : IR.Payload Float} {xB : FlatBox Float}
    (T : Op.IntervalTable G P xB) : Option (Float × Float) :=
  let result : Except String (Box Float .scalar) := do
    let _ ← BoundRun.outputBox G T.boxes >>= FlatBox.toScalarBox
    Op.backwardObjectiveBox? T ⟨1, Tensor.full [1] 1.0⟩ >>= FlatBox.toScalarBox
  match result with
  | .ok outB => some (outB.lo.item, outB.hi.item)
  | .error _ => none


end TorchLeanExamples.Verification.PINN.ResidualAffine
