/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the likelihood losses of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. `TorchLean.Verify.Coverage.Losses.CrossEntropy` covers `Op.crossEntropy` of
logits, whose routes take most of the time, in a module of its own that builds in parallel with
this one, and this module its probabilities form. `Op.poissonNLLLoss`, `Op.binaryCrossEntropy` and
`Op.crossEntropy` of probabilities have their routes once at `.mean` and once at `.sum`, since the
command takes their reduction through the constructors of `Loss.Reduction`. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.
-/

public section

namespace TorchLean

#roundoff_coverage
  losses := Op.poissonNLLLoss, Op.binaryCrossEntropy, Op.binaryCrossEntropyWithLogits,
    Op.crossEntropy (input := .probabilities)

end TorchLean
