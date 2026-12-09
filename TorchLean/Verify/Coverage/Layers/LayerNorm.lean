/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NormalizedRows.LayerNorm -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NormalizedRows.BatchNorm -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NormalizedRows.Rounded -- shake: keep
public import TorchLean.Verify.Coverage.TensorComposites.Normalization -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the layer and batch-statistics normalizations of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

`#roundoff_propagation` declares the absolute propagation theorems of `TorchLean.Tensor.abs` and
`TorchLean.Tensor.detach`, each an error bound under real bounds on its inputs. The mixed ones that
the tangents and gradients apply are those that
`TorchLean.Verify.Coverage.TensorComposites.Normalization` declares, which has their statements.

This is the one coverage module that imports the rules of the modules under
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NormalizedRows`: no other module analyzes a program
that reads `Normalization.normalizedRows`, and each `roundoff` session normalizes every registered
rule.

`Op.batchNorm` is analyzed with the rules of the native absolute value and largest magnitude
(`Roundoff/Rules/NativeAbs.lean`, `Roundoff/Rules/NativeMaxAbs.lean`) in scope, which read the
native safeguard of its forward; `Op.layerNorm` is analyzed without them, as its native forward
exceeds the heartbeat budget under them.
-/

public section

namespace TorchLean

-- Both layers broadcast tensors of shape `[rows]` at the shape `[rows, cols].eraseIdx 1`.
-- Unfolding `List.eraseIdx` in implicit arguments lets the rules read them at either shape.
attribute [local implicit_reducible] List.eraseIdx

-- The arm of `Op.layerNorm` reshapes its parameters of the normalized shape to the vectors the
-- callees take. Reading a reshaped parameter at the source coordinate keeps the callees' reads of
-- the parameter, where unfolding `Tensor.reshape` leaves a tensor no rule reads.
attribute [local roundoff_read] Tensor.reshape_apply

-- `Op.batchNorm` is analyzed here, beside `Op.layerNorm`, because the tangents and gradients of
-- both read `Normalization.normalizedRows`, whose propagation theorems a namespace may declare only
-- once; its command finds those that the command of `Op.layerNorm` declares.
#roundoff_coverage
  layers := Op.layerNorm

section

open scoped TorchLean.Roundoff.NativeMagnitude

#roundoff_coverage
  layers := Op.batchNorm

end

#roundoff_propagation
  absolute := Tensor.abs, Tensor.detach

end TorchLean
