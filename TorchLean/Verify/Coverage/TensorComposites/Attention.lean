/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Tensor.Layers.Embedding
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Layers.MoE
public import TorchLean.Tensor.Layers.PositionalEncoding

/-!
# Roundoff coverage of the general attention

`#roundoff_coverage` runs `roundoff` on the value of attention by either schedule, its VJP and its
JVP, at a coordinate of the result. Shapes, axes, block sizes and every other parameter are
variables, so each theorem holds at every axis and rank. Each route is analyzed for the configured
scalar of an arbitrary format, for native `Float32` and for the rounded reals `Rounded .binary32`.
Attention has one route per schedule, with its mask and multiplier as variables. The online schedule
folds a triple of running values over its blocks, which `roundoff` does not analyze.
`TorchLean.Verify.RuntimeApprox.OnlineSoftmax` bounds the online attention average by hand for
every scalar with its error laws (`ErrorLaws.onlineAverage_error`), and the configured and rounded
routes read its instances. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>`
after the declaration it bounds.
-/

public section

namespace TorchLean

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

#roundoff_coverage
  attention := Tensor.scaledDotProductAttention, Tensor.scaledDotProductAttentionBackward,
      Tensor.scaledDotProductAttentionJVP

end TorchLean
