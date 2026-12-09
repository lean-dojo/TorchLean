/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ImportedReads -- shake: keep
public import TorchLean.Tensor.Layers.Embedding
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Layers.MoE
public import TorchLean.Tensor.Layers.PositionalEncoding
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeSoftmax -- shake: keep

/-!
# Roundoff coverage of softmax, log-softmax and log-sum-exp

`#roundoff_coverage` runs `roundoff` on the value of softmax (with and without a mask, by either
schedule), log-softmax and log-sum-exp along any axes and of their JVP and VJPs, at a coordinate of
the result. Shapes, axes, block sizes and every other parameter are variables, so each theorem holds
at every axis and rank. Each route is analyzed for the configured scalar of an arbitrary format, for
native `Float32` and for the rounded reals `Rounded .binary32`. Softmax has one route per mask and
schedule constructor, and log-softmax one per normalizer. The online schedule folds a triple of
running values over its blocks, which `roundoff` does not analyze.
`TorchLean.Verify.RuntimeApprox.OnlineSoftmax` bounds the online softmax weights by hand for every
scalar with its error laws (`ErrorLaws.onlineWeight_error`), and the configured and rounded routes
read its instances. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.

It imports the restatement of `TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ImportedReads`, which
reads an imported entry of a producer stuck on its length at the successor length, as the native
log-softmax tangent needs. For the native tangent of a multi-head attention its analysis exceeds the
heartbeat budget, and each `roundoff` session tries every registered restatement, so only this
module and the coverage module of the softmax layers import it.

It imports the rules of the native softmax pullback (`Roundoff/Rules/NativeSoftmax.lean`), which
read the native value of `Tensor.softmaxBackward`, privately, so that the modules that import this
one neither load nor apply them.
-/

public section

namespace TorchLean

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

#roundoff_coverage
  softmax :=
    Tensor.softmax, Tensor.softmaxBackward, Tensor.logSoftmax, Tensor.logSoftmaxJVP,
    Tensor.logSoftmaxBackward, Tensor.logsumexp

end TorchLean
