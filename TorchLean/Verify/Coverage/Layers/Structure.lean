/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Elementwise.Arithmetic -- shake: keep
public import TorchLean.Verify.Coverage.TensorOperations.Movement -- shake: keep
public import TorchLean.Verify.Coverage.TensorOperations.Reduction -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the data movement, fill and cast operators of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the coverage of the arithmetic of the operator table (`Elementwise/Arithmetic.lean`) and
of the general data movement and reductions (`TensorOperations/Movement.lean`,
`TensorOperations/Reduction.lean`), so that a route with the statement of a route there records that
theorem instead of declaring another.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers :=
    Op.gather, Op.reshape, Op.permute, Op.broadcast, Op.fullLike, Op.embedding,
        Op.flip, Op.broadcastedIota,
    Op.cast

end TorchLean
