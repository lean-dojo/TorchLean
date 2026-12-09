/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay

/-!
# Rounding error of softmax and its pullback with replay

`roundoff` bounds softmax and its pullback in every IEEE format through the absolute forms of the
theorems of `TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay`. The pullback is taken at any
stored weights, upstream gradient and anchor, and both of its branches are analyzed: the ordinary
arithmetic where its flag check passes, and the exact-rational replay otherwise.
-/

public section

namespace TorchLean.Roundoff.SoftmaxReplay

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Tensor

section Configured

variable {format : FloatFormat}

local notation "Value" => ExecFloat.Binary format.expWidth format.fracWidth
  format.encoding format.exponentBias format.expWidth_ge_two format.fracWidth_pos
  format.exponentBias_pos format.exponentBias_le_maxFinite

/-- `roundoff` reads softmax through the normalization rule and composes it with the error of the
pivot-shifted exponentials, against the exact softmax of the stored logits. -/
roundoff theorem softmax_forward_error :=
  fun {n : Nat} (input : Tensor Value [n + 1]) (index : Fin (n + 1))
    (_hformat : format.isIEEE = true) =>
    ExecFloat.Binary.toReal ((Softmax.vec input).getScalar index)

/-- `roundoff` analyzes both branches of the pullback: the ordinary arithmetic under its flag
check, and the replay through its rule. -/
roundoff theorem softmax_vecBackward_error :=
  fun {n : Nat} (weights gradient : Tensor Value [n]) (anchor : Value) (index : Fin n)
    (_hformat : format.isIEEE = true) =>
    ExecFloat.Binary.toReal
      ((Softmax.vecBackward weights gradient anchor).getScalar index)

end Configured

end TorchLean.Roundoff.SoftmaxReplay
