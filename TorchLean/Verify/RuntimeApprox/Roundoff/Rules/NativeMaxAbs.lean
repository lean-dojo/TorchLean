/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeAbs
public import FloatLib.Tactic.Roundoff.Extension

/-!
# The native largest magnitude for `roundoff`

Core's `max` of `Float32` values of finite import is finite, with the real `max` of the imports
(`isFinite_and_toReal_ofFloat32_max`). `Tensor.maxAbs` of `Float32` values of finite import
therefore has the real value of the left fold of the real `max` over the absolute real values of
the imports of the entries, from `0` (`toReal_ofFloat32_maxAbs`, the native instance of
`obs_maxAbs`, at every shape and storage). As a `roundoff_rule` it lets the analysis read the scale
of the native cosine loss (`Loss.Cosine.normFactors`) and of the native RMS normalization
(`Tensor.rmsNorm`), which also takes the native absolute value of its safeguard. It is registered
`scoped` in `TorchLean.Roundoff.NativeMagnitude`, with the rules of the native absolute value
(`Roundoff/Rules/NativeAbs.lean`): the coverage modules of `Op.cosineLoss`, `Tensor.cosineLoss` and
`Tensor.rmsNorm` import this module and open the namespace, and `Layers/LayerNorm.lean`, which
imports that of `Tensor.rmsNorm`, opens it for `Op.batchNorm` alone, since the native forward of
`Op.layerNorm` exceeds the heartbeat budget under those rules.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toReal isFinite ofFloat32)

/-- Core's `max` of native values of finite import is finite, with the real `max` of the imports. -/
theorem isFinite_and_toReal_ofFloat32_max {a b : Float32}
    (ha : isFinite (ofFloat32 a : Binary32) = true)
    (hb : isFinite (ofFloat32 b : Binary32) = true) :
    isFinite (ofFloat32 (max a b) : Binary32) = true ∧
      toReal (ofFloat32 (max a b) : Binary32) =
        max (toReal (ofFloat32 a : Binary32)) (toReal (ofFloat32 b : Binary32)) :=
  ⟨isFinite_ofFloat32_maximum ha hb, (toReal_ofFloat32_maximum ha hb).trans (toReal_maximum ha hb)⟩

/-- `Tensor.maxAbs` of native values of finite import has the real value of the left fold of the
real `max` over the absolute real values of the imports of the entries, from `0`
(`obs_maxAbs`). It is stated at every storage of `Float32`, which a program generic in its scalar
takes as an argument. -/
theorem toReal_ofFloat32_maxAbs {_ : Storage Float32} {shape : Shape}
    (input : Tensor Float32 shape)
    (finite : ∀ coordinate, isFinite (ofFloat32 (input coordinate) : Binary32) = true) :
    toReal (ofFloat32 (Tensor.maxAbs input) : Binary32) =
      input.foldl (fun (largest : ℝ) value => max largest |toReal (ofFloat32 value : Binary32)|)
        0 := by
  rw [obs_maxAbs (fun x : Float32 => toReal (ofFloat32 x : Binary32))
    (fun x => |toReal (ofFloat32 x : Binary32)|) (fun x => isFinite (ofFloat32 x : Binary32) = true)
    input (by rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero)
    (fun _ hx => (beq_eq_decide_toReal_eq_ofFloat32 hx hx).trans (decide_eq_true rfl))
    (fun _ hx => ⟨isFinite_ofFloat32_abs_of_import hx, toReal_ofFloat32_abs_of_import hx⟩)
    (fun _ _ ha hb => isFinite_and_toReal_ofFloat32_max ha hb) finite, ofFloat32_zero,
    ExecFloat.Binary.toReal_zero]

namespace NativeMagnitude

attribute [scoped roundoff_rule] toReal_ofFloat32_maxAbs

end NativeMagnitude

end TorchLean.Roundoff
