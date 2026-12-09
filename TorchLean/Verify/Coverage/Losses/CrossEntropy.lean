/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the cross-entropy loss of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. `Op.crossEntropy` of logits has its routes once at `.mean` and once at
`.sum`, since the command takes its reduction through the constructors of `Loss.Reduction`. Its
probabilities form and the other likelihood losses are covered in
`TorchLean.Verify.Coverage.Losses.Likelihood`. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.
-/

public section

namespace TorchLean

#roundoff_coverage
  losses := Op.crossEntropy (input := .logits)

end TorchLean
