/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Broadcast -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Composite -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Convolution -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Literal -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Movement -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.OnlineSoftmax -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Ordering -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Power -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Products -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Reduction -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Softmax -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Tensor -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay -- shake: keep
public import TorchLean.Tensor.Layers.Normalization.LayerNorm
import Mathlib.Util.TermReduce -- shake: keep

/-!
# Normalized rows of rounded reals for `roundoff`

The rounded reals are analyzed in absolute mode only. Reading their rows by the definition of
`Normalization.normalizedRows` analyzes the statistics of a row at every entry read, over the
heartbeat budget in the JVP and the backward of the input of layer and batch normalization. We
register absolute bounds on the entries of rounded rows, which `roundoff` infers through
`val_normalizedRows_fst_rounded` and `val_normalizedRows_snd_rounded`. These two state an entry by
the definition of `Normalization.normalizedRows` and are rules of this module only, so every other
analysis reads the rows through the bounds.

- `abs_val_normalizedRows_true_fst_sub_le_rounded` and
  `abs_val_normalizedRows_true_snd_sub_le_rounded`: a normalized value and an inverse standard
  deviation of recentered rows (layer normalization).
- `abs_val_normalizedRows_false_fst_sub_le_rounded` and
  `abs_val_normalizedRows_false_snd_sub_le_rounded`: the same for rows that are not recentered
  (batch normalization).

The configured scalars have their bounds in
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NormalizedRows.LayerNorm` and
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NormalizedRows.BatchNorm`.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics TorchLean

-- `normalizedRows` broadcasts tensors of shape `[rows]` at the shape `[rows, cols].eraseIdx 1`.
-- Unfolding `List.eraseIdx` in implicit arguments lets the rules read them at either shape.
attribute [local implicit_reducible] List.eraseIdx

/-- Entry `c` of `(Normalization.normalizedRows x epsilon recenter).1` of rounded reals has the
value of entry `c` of the first component of the definition of `Normalization.normalizedRows`. -/
theorem val_normalizedRows_fst_rounded {format : FloatFormat} [Storage (Rounded format)]
    {rows cols : Nat} (x : Tensor (Rounded format) [rows, cols]) (epsilon : Rounded format)
    (recenter : Bool) (c : Shape.Coord [rows, cols]) :
    (Tensor.get (Normalization.normalizedRows x epsilon recenter).1 c).val =
      (Tensor.get (delta% Normalization.normalizedRows x epsilon recenter).1 c).val :=
  rfl

/-- Entry `o` of `(Normalization.normalizedRows x epsilon recenter).2` of rounded reals has the
value of entry `o` of the second component of the definition of `Normalization.normalizedRows`. -/
theorem val_normalizedRows_snd_rounded {format : FloatFormat} [Storage (Rounded format)]
    {rows cols : Nat} (x : Tensor (Rounded format) [rows, cols]) (epsilon : Rounded format)
    (recenter : Bool) (o : Shape.Coord [rows]) :
    (Tensor.get (Normalization.normalizedRows x epsilon recenter).2 o).val =
      (Tensor.get (delta% Normalization.normalizedRows x epsilon recenter).2 o).val :=
  rfl

attribute [local roundoff_rule] val_normalizedRows_fst_rounded val_normalizedRows_snd_rounded

/-- If each entry of the rounded reals `x` is within `xError c` of `xReference c`, then under the
inferred conditions entry `c` of `(Normalization.normalizedRows x epsilon true).1` is within
the inferred error of the same computation in real arithmetic on `xReference`. -/
roundoff theorem abs_val_normalizedRows_true_fst_sub_le_rounded := fun {format : FloatFormat}
    [Storage (Rounded format)] {rows cols : Nat} (x : Tensor (Rounded format) [rows, cols])
    (xReference xError : Shape.Coord [rows, cols] → ℝ)
    (hx : ∀ c, |(x c).val - xReference c| ≤ xError c) (epsilon : Rounded format)
    (c : Shape.Coord [rows, cols]) =>
  ((Normalization.normalizedRows x epsilon true).1 c).val

/-- If each entry of the rounded reals `x` is within `xError c` of `xReference c`, then under the
inferred conditions entry `o` of `(Normalization.normalizedRows x epsilon true).2` is within
the inferred error of the same computation in real arithmetic on `xReference`. -/
roundoff theorem abs_val_normalizedRows_true_snd_sub_le_rounded := fun {format : FloatFormat}
    [Storage (Rounded format)] {rows cols : Nat} (x : Tensor (Rounded format) [rows, cols])
    (xReference xError : Shape.Coord [rows, cols] → ℝ)
    (hx : ∀ c, |(x c).val - xReference c| ≤ xError c) (epsilon : Rounded format)
    (o : Shape.Coord [rows]) =>
  ((Normalization.normalizedRows x epsilon true).2 o).val

/-- If each entry of the rounded reals `x` is within `xError c` of `xReference c`, then under the
inferred conditions entry `c` of `(Normalization.normalizedRows x epsilon false).1` is within
the inferred error of the same computation in real arithmetic on `xReference`. -/
roundoff theorem abs_val_normalizedRows_false_fst_sub_le_rounded := fun {format : FloatFormat}
    [Storage (Rounded format)] {rows cols : Nat} (x : Tensor (Rounded format) [rows, cols])
    (xReference xError : Shape.Coord [rows, cols] → ℝ)
    (hx : ∀ c, |(x c).val - xReference c| ≤ xError c) (epsilon : Rounded format)
    (c : Shape.Coord [rows, cols]) =>
  ((Normalization.normalizedRows x epsilon false).1 c).val

/-- If each entry of the rounded reals `x` is within `xError c` of `xReference c`, then under the
inferred conditions entry `o` of `(Normalization.normalizedRows x epsilon false).2` is within
the inferred error of the same computation in real arithmetic on `xReference`. -/
roundoff theorem abs_val_normalizedRows_false_snd_sub_le_rounded := fun {format : FloatFormat}
    [Storage (Rounded format)] {rows cols : Nat} (x : Tensor (Rounded format) [rows, cols])
    (xReference xError : Shape.Coord [rows, cols] → ℝ)
    (hx : ∀ c, |(x c).val - xReference c| ≤ xError c) (epsilon : Rounded format)
    (o : Shape.Coord [rows]) =>
  ((Normalization.normalizedRows x epsilon false).2 o).val

attribute [roundoff_rule] abs_val_normalizedRows_true_fst_sub_le_rounded
  abs_val_normalizedRows_true_snd_sub_le_rounded abs_val_normalizedRows_false_fst_sub_le_rounded
  abs_val_normalizedRows_false_snd_sub_le_rounded

end TorchLean.Roundoff
